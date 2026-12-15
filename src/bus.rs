//! The bus: one way to call an operation and one stream of events, both on the context.
//!
//! Every front end (the TUI in process, the web server, the MCP server) drives the
//! operations the same way: `Ctx::call(caller, call_id, op, arguments)` runs a sync op on the
//! calling thread or queues a job op on the job manager (a transport that runs calls on
//! threads of their own uses its two halves, `Ctx::open_call` on the thread that read the
//! request and `Call::run` on the worker), and everything that happens
//! meanwhile is published on one ordered stream that any number of subscribers read
//! (`Bus::subscribe`; over MCP the op `events`). Events are deltas; the state ops
//! (`run_state`, `chat_state`, `job_status`) are the truth, and what a subscriber that fell
//! behind re-reads after a `gap`.
//!
//! | Topic | Kinds |
//! |---|---|
//! | `call:<call_id>` | `started {op, client}`, `loading {model_id}`, `progress {done, total, label}`, `item {..}`, `finished {ok, error?}` |
//! | `run:<run_id>` | `primed`, `token`, `marker`, `done`, `state`, `flag`, `closed` |
//! | `chat:<session_id>` | `prime`, `primed`, `token`, `shift`, `done`, `changed` |
//! | `job:<job_id>` | `state {state, waiting_on?}`, `loading {model_id}`, `progress {done, total, label}`, `partial {index, item}`, `item {..}` |
//! | `resources` | `changed`, `warning` |
//! | `settings` | `changed {keys, scope}` |
//! | `models` | `rescanned {count}` |
//!
//! The caller of the op running on a thread (which front end, which client, whether it may
//! save settings) is kept in a thread-local frame that `Ctx::call` pushes and the job
//! manager re-enters on a job's thread, so an op reads it with `bus::caller()` and needs no
//! extra argument. A thread an op spawns does not inherit the frame: capture
//! `CallFrame::current()` and `enter` it there.
//!
//! Nothing here prints: stdout belongs to the MCP transport.

use crate::ops::{self, guard, Ctx, JobCtl, OpDef, OpKind};
use crate::resources::{Overrides, SessionScope};
use anyhow::Result;
use serde::Serialize;
use serde_json::{json, Value};
use std::cell::RefCell;
use std::collections::{BTreeMap, HashMap, HashSet, VecDeque};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, Weak};
use std::time::{Duration, Instant};

/// Events the ring keeps. A subscriber further behind than this gets one `gap` event.
pub const RING: usize = 65_536;

/// The topic of the `gap` event a subscription yields when it fell behind the ring.
pub const GAP_TOPIC: &str = "bus";
/// The kind of that event; its data is `{from, to}`, the sequence numbers that were lost.
pub const GAP_KIND: &str = "gap";

// ---- the caller ----------------------------------------------------------------------------

/// Who makes a call: the door it came through and the client behind that door.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Caller {
    /// `"tui"`, `"web"`, `"mcp"` or `"cli"`: recorded as the `source` of a flag.
    pub origin: &'static str,
    /// One TUI, one browser window, one MCP connection. Runs and memory-guard scopes belong
    /// to a client and go with it (`Ctx::drop_client`).
    pub client: String,
    /// The memory-guard scope label of this call (`"arena"`, `"lab"`, `"shared"`); `None` is
    /// the client's own scope.
    pub scope: Option<String>,
    /// The user's own front end (TUI, web): may save settings and set "this app" keys.
    pub interactive: bool,
    /// Authenticated identity, RBAC role, scopes, execution budget, and filesystem sandbox.
    pub principal: crate::auth::Principal,
}

impl Caller {
    pub fn new(origin: &'static str, client: impl Into<String>, interactive: bool) -> Self {
        Self {
            origin,
            client: client.into(),
            scope: None,
            interactive,
            principal: crate::auth::Principal::local_admin(),
        }
    }

    /// Attaches an authenticated principal to this caller (used by `tachibana serve`,
    /// Streamable HTTP `/mcp`, and authenticated cluster/agent clients).
    pub fn with_principal(mut self, principal: crate::auth::Principal) -> Self {
        self.principal = principal;
        self
    }

    /// The TUI: interactive.
    pub fn tui(client: impl Into<String>) -> Self {
        Self::new("tui", client, true)
    }

    /// One browser window of the web UI: interactive.
    pub fn web(client: impl Into<String>) -> Self {
        Self::new("web", client, true)
    }

    /// The MCP connection of this process: not interactive, one scope, labelled as before
    /// the bus (`mcp connection`).
    pub fn mcp() -> Self {
        Self::new("mcp", MCP_CLIENT, false)
    }

    /// The CLI: not interactive. (`tachibana <op>` runs an op inline with `ops::run_op` and
    /// names itself with `Ctx::set_origin`; this is for a CLI path that goes through the bus.)
    pub fn cli() -> Self {
        Self::new("cli", "cli", false)
    }

    /// The same caller under a named memory-guard scope.
    pub fn in_scope(mut self, label: impl Into<String>) -> Self {
        self.scope = Some(label.into());
        self
    }

    /// The label of this caller's memory-guard scope as `resources` shows it: the scope
    /// name, else the client.
    pub fn scope_label(&self) -> &str {
        self.scope.as_deref().unwrap_or(&self.client)
    }
}

/// The client name of the MCP connection, which is also the label of its memory-guard scope.
pub const MCP_CLIENT: &str = "mcp connection";

/// The call an op runs in: pushed by `Ctx::call`, re-entered by the job manager on the
/// job's thread, and by any thread an op spawns that must still know its caller.
#[derive(Clone)]
pub struct CallFrame {
    pub caller: Caller,
    pub call_id: String,
    /// Where `publish_to_call` publishes: `call:<call_id>`, or on a job's thread the job's
    /// own topic.
    topic: String,
    bus: Arc<Bus>,
}

thread_local! {
    static CALLS: RefCell<Vec<CallFrame>> = const { RefCell::new(Vec::new()) };
}

/// Pops its frame when dropped.
pub struct CallGuard {
    _private: (),
}

impl Drop for CallGuard {
    fn drop(&mut self) {
        CALLS.with(|c| {
            c.borrow_mut().pop();
        });
    }
}

impl CallFrame {
    pub fn new(bus: &Arc<Bus>, caller: &Caller, call_id: impl Into<String>) -> Self {
        let call_id = call_id.into();
        Self { caller: caller.clone(), topic: call_topic(&call_id), call_id, bus: bus.clone() }
    }

    /// The same call, for a thread that works on something with a topic of its own (a job,
    /// a run): the caller stays, what the thread publishes about its work goes to `topic`.
    pub fn on_topic(&self, topic: impl Into<String>) -> Self {
        Self { topic: topic.into(), ..self.clone() }
    }

    /// The frame of the call running on this thread (none outside `Ctx::call`).
    pub fn current() -> Option<CallFrame> {
        CALLS.with(|c| c.borrow().last().cloned())
    }

    /// Makes this the call in force on this thread until the guard is dropped.
    pub fn enter(&self) -> CallGuard {
        CALLS.with(|c| c.borrow_mut().push(self.clone()));
        CallGuard { _private: () }
    }

    pub fn bus(&self) -> &Arc<Bus> {
        &self.bus
    }

    /// The topic this frame publishes on: `call:<call_id>` unless `on_topic` named another.
    pub fn topic(&self) -> &str {
        &self.topic
    }
}

/// The caller of the op running on this thread; `None` for a direct `ops::run_op`.
pub fn caller() -> Option<Caller> {
    CALLS.with(|c| c.borrow().last().map(|f| f.caller.clone()))
}

/// The door the op running on this thread was called through, when it came through the bus.
pub fn origin() -> Option<&'static str> {
    CALLS.with(|c| c.borrow().last().map(|f| f.caller.origin))
}

/// Whether the op running on this thread was called by the user's own front end (TUI,
/// web). False for MCP, the CLI and a direct `ops::run_op`.
pub fn interactive() -> bool {
    CALLS.with(|c| c.borrow().last().map(|f| f.caller.interactive).unwrap_or(false))
}

/// The bus of the call running on this thread: for code that has no `Ctx` in reach (the
/// memory guard's warning path).
pub fn current() -> Option<Arc<Bus>> {
    CALLS.with(|c| c.borrow().last().map(|f| f.bus.clone()))
}

/// Publishes on the topic of the call (or job, or run) working on this thread; nothing
/// outside one. `Ctx::load_with` says `loading {model_id}` this way.
pub fn publish_to_call(kind: &'static str, data: Value) {
    if let Some(f) = CallFrame::current() {
        f.bus.publish(f.topic(), kind, data);
    }
}

pub fn call_topic(call_id: &str) -> String {
    format!("call:{call_id}")
}

pub fn job_topic(job_id: &str) -> String {
    format!("job:{job_id}")
}

pub fn run_topic(run_id: &str) -> String {
    format!("run:{run_id}")
}

pub fn chat_topic(session_id: &str) -> String {
    format!("chat:{session_id}")
}

pub const TOPIC_RESOURCES: &str = "resources";
pub const TOPIC_SETTINGS: &str = "settings";
pub const TOPIC_MODELS: &str = "models";

/// Ops whose calls publish nothing on `call:`: reading the stream must not write to it, or
/// every poll would wake the next one.
const QUIET_OPS: [&str; 1] = ["events"];

// ---- errors, as every transport names them ---------------------------------------------------

/// The four ways a call ends without a result. Each transport renders them in its own
/// envelope; the kind and the text are the same through every door.
pub fn error_kind(e: &anyhow::Error) -> &'static str {
    if guard::refusal(e).is_some() {
        "resource_refused"
    } else if ops::is_forbidden(e) {
        "forbidden"
    } else if ops::is_bad_args(e) {
        "bad_args"
    } else if ops::is_cancelled(e) {
        "cancelled"
    } else {
        "failed"
    }
}

/// `{kind, message, assessment?}`: an error as the web envelope and the `finished` event
/// carry it. `message` is the text the CLI and MCP print, without their own prefix.
pub fn error_json(e: &anyhow::Error) -> Value {
    let mut v = json!({"kind": error_kind(e), "message": format!("{e:#}")});
    if let Some(a) = guard::refusal(e) {
        v["assessment"] = json!(a);
    }
    v
}

/// An op's argument schema as a door shows it: the registry's (`ops::op_schema`), and for a
/// job op the door's own `wait_ms`, which `Ctx::call` takes off before the job is queued.
pub fn call_schema(op: &OpDef) -> Value {
    let mut schema = ops::op_schema(op);
    if op.kind == OpKind::Job {
        if let Some(p) = schema.get_mut("properties").and_then(|p| p.as_object_mut()) {
            p.insert("wait_ms".into(), json!({"type": "integer", "minimum": 0, "maximum": ops::jobs::MAX_WAIT_MS, "default": 0, "description": "Wait up to this long for the job to finish before returning its status (default 0)."}));
        }
    }
    schema
}

// ---- the clock ---------------------------------------------------------------------------

/// The time the bus stamps events with and paces by. Injectable, so that tests and pinned
/// frames do not depend on real time.
pub trait Clock: Send + Sync {
    /// Time since this clock started. Never goes back.
    fn now(&self) -> Duration;

    /// `Some` for a clock that only moves when it is told to. Nothing sleeps on such a
    /// clock: paced events are delivered inside `ManualClock::advance`.
    fn manual(&self) -> Option<&ManualClock> {
        None
    }
}

/// Real time, from the moment the clock was made.
pub struct SystemClock {
    start: Instant,
}

impl SystemClock {
    pub fn new() -> Self {
        Self { start: Instant::now() }
    }
}

impl Default for SystemClock {
    fn default() -> Self {
        Self::new()
    }
}

impl Clock for SystemClock {
    fn now(&self) -> Duration {
        self.start.elapsed()
    }
}

/// A clock for tests: it stands still until `advance`, which delivers, on the calling
/// thread and in order, every paced event of the buses on this clock that became due.
#[derive(Default)]
pub struct ManualClock {
    now: Mutex<Duration>,
    buses: Mutex<Vec<Weak<Shared>>>,
}

impl ManualClock {
    pub fn new() -> Arc<Self> {
        Arc::new(Self::default())
    }

    /// Moves the clock forward and delivers what became due. `Duration::ZERO` delivers what
    /// is due already (a paced event is never delivered by the thread that queued it).
    /// Returns how many events were delivered.
    pub fn advance(&self, by: Duration) -> usize {
        {
            let mut now = self.now.lock().unwrap_or_else(|p| p.into_inner());
            *now += by;
        }
        let buses: Vec<Arc<Shared>> = {
            let mut list = self.buses.lock().unwrap_or_else(|p| p.into_inner());
            list.retain(|w| w.strong_count() > 0);
            list.iter().filter_map(|w| w.upgrade()).collect()
        };
        buses.iter().map(|b| b.deliver_due()).sum()
    }

    fn attach(&self, bus: &Arc<Shared>) {
        self.buses.lock().unwrap_or_else(|p| p.into_inner()).push(Arc::downgrade(bus));
    }
}

impl Clock for ManualClock {
    fn now(&self) -> Duration {
        *self.now.lock().unwrap_or_else(|p| p.into_inner())
    }

    fn manual(&self) -> Option<&ManualClock> {
        Some(self)
    }
}

// ---- events ------------------------------------------------------------------------------

/// One event of the stream.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Event {
    /// Grows by one per event of this bus, from 1.
    pub seq: u64,
    pub topic: String,
    pub kind: &'static str,
    /// Milliseconds on the bus clock (since the context was opened) when it was published.
    pub at_ms: u64,
    pub data: Value,
    /// Owning principal ID (stamped automatically from the active CallFrame; never serialized
    /// on the wire, used for tenant isolation on SSE and `events` streams).
    #[serde(skip_serializing)]
    pub owner: Option<String>,
}

impl Event {
    /// Reads an event back from its JSON form (`{seq, topic, kind, at_ms, data}`): for a
    /// door that receives events over a transport.
    pub fn from_json(v: &Value) -> Option<Event> {
        Some(Event {
            seq: v.get("seq")?.as_u64()?,
            topic: v.get("topic")?.as_str()?.to_string(),
            kind: intern(v.get("kind")?.as_str()?),
            at_ms: v.get("at_ms").and_then(|x| x.as_u64()).unwrap_or(0),
            data: v.get("data").cloned().unwrap_or(Value::Null),
            owner: None,
        })
    }

    pub fn is_gap(&self) -> bool {
        self.kind == GAP_KIND && self.topic == GAP_TOPIC
    }
}

/// Whether `ev` may be delivered to `principal_id`.
///
/// Admins observe the full bus. Non-admin principals observe:
/// - gap notifications,
/// - shared system topics (`models`, `resources`, `settings`) when unowned or owned by them,
/// - any tenant-scoped topic (`call:`, `run:`, `chat:`, `job:`, `harness:`, `workflow:`,
///   `script:`, `schedule:`, etc.) ONLY when stamped with their own `principal_id`.
pub fn event_visible_to(ev: &Event, principal_id: &str, is_admin: bool) -> bool {
    if is_admin || ev.is_gap() {
        return true;
    }
    if matches!(ev.topic.as_str(), TOPIC_MODELS | TOPIC_RESOURCES | TOPIC_SETTINGS | GAP_TOPIC) {
        return ev.owner.as_deref().map(|o| o == principal_id).unwrap_or(true);
    }
    ev.owner.as_deref() == Some(principal_id)
}

fn current_owner() -> Option<String> {
    CALLS.with(|c| c.borrow().last().map(|f| f.caller.principal.id.clone()))
}

const MAX_INTERNED_KINDS: usize = 4096;
const MAX_DRAINED_LANES: usize = 256;
const DRAINED_LANE_TTL: Duration = Duration::from_secs(60);

/// A `&'static str` for an event kind that arrived as text. Capped at `MAX_INTERNED_KINDS`
/// distinct entries so untrusted topics/kinds cannot leak heap strings unboundedly.
pub fn intern(kind: &str) -> &'static str {
    static KINDS: Mutex<Option<HashSet<&'static str>>> = Mutex::new(None);
    let mut g = KINDS.lock().unwrap_or_else(|p| p.into_inner());
    let set = g.get_or_insert_with(HashSet::new);
    if let Some(k) = set.get(kind) {
        return k;
    }
    if set.len() >= MAX_INTERNED_KINDS {
        return "custom";
    }
    let k: &'static str = Box::leak(kind.to_string().into_boxed_str());
    set.insert(k);
    k
}

/// Whether `topic` is wanted by a subscriber that named `topics`: a topic matches by
/// prefix (`"run:"` is every run), and no topics at all is everything.
pub fn topic_matches(topics: &[String], topic: &str) -> bool {
    topics.is_empty() || topics.iter().any(|t| topic.starts_with(t.as_str()))
}

struct Ring {
    events: VecDeque<Event>,
    capacity: usize,
    /// The sequence number of the last event published (0: none yet).
    last: u64,
}

impl Ring {
    /// The sequence number of the oldest event still held (`last + 1` when empty).
    fn first(&self) -> u64 {
        self.events.front().map(|e| e.seq).unwrap_or(self.last + 1)
    }
}

/// What `then` of a paced event is called with: the event as it was published.
pub type Then = Box<dyn FnOnce(&Event) + Send>;

struct Timed {
    lane: String,
    topic: String,
    kind: &'static str,
    data: Value,
    owner: Option<String>,
    /// The member of `data` that is written when the event is published: how many events
    /// of its kind are still queued on its lane behind it (`Bus::publish_at_counted`).
    left: Option<&'static str>,
    then: Option<Then>,
}

#[derive(Default)]
struct PacerState {
    /// (due, order of queueing) -> the event. Within a lane due times never decrease, so
    /// this is also the lane's own order.
    queue: BTreeMap<(Duration, u64), Timed>,
    next_order: u64,
    /// lane -> the due time of the last event queued on it.
    last_due: HashMap<String, Duration>,
    thread: bool,
}

/// What the subscriptions, the pacer thread and a manual clock share.
struct Shared {
    clock: Arc<dyn Clock>,
    ring: Mutex<Ring>,
    wake: Condvar,
    pacer: Mutex<PacerState>,
    pacer_wake: Condvar,
    /// Held while due events are delivered, so two deliverers never interleave a lane.
    delivering: Mutex<()>,
    stop: AtomicBool,
}

thread_local! {
    /// This thread is inside `deliver_due` (a `then` hook must not deliver again).
    static DELIVERING: RefCell<bool> = const { RefCell::new(false) };
}

fn prune_last_due(p: &mut PacerState, now: Duration, keep_lane: Option<&str>) {
    if p.last_due.is_empty() {
        return;
    }
    let active: HashSet<&str> = p.queue.values().map(|t| t.lane.as_str()).collect();
    p.last_due.retain(|lane, due| {
        keep_lane == Some(lane.as_str())
            || active.contains(lane.as_str())
            || now.saturating_sub(*due) < DRAINED_LANE_TTL
    });
    if p.last_due.len() > MAX_DRAINED_LANES {
        let mut drained: Vec<(Duration, String)> = p
            .last_due
            .iter()
            .filter(|(lane, _)| keep_lane != Some(lane.as_str()) && !active.contains(lane.as_str()))
            .map(|(lane, due)| (*due, lane.clone()))
            .collect();
        drained.sort_by_key(|(due, _)| *due);
        let to_drop = p.last_due.len().saturating_sub(MAX_DRAINED_LANES);
        for (_, lane) in drained.into_iter().take(to_drop) {
            p.last_due.remove(&lane);
        }
    }
}

impl Shared {
    fn publish(&self, topic: &str, kind: &'static str, data: Value) -> Event {
        self.publish_owned(topic, kind, data, current_owner())
    }

    fn publish_owned(&self, topic: &str, kind: &'static str, data: Value, owner: Option<String>) -> Event {
        let at_ms = self.clock.now().as_millis() as u64;
        let ev = {
            let mut ring = self.ring.lock().unwrap_or_else(|p| p.into_inner());
            ring.last += 1;
            let ev = Event { seq: ring.last, topic: topic.to_string(), kind, at_ms, data, owner };
            if ring.events.len() >= ring.capacity {
                ring.events.pop_front();
            }
            ring.events.push_back(ev.clone());
            ev
        };
        self.wake.notify_all();
        ev
    }

    /// Publishes, in order, every paced event that is due now. Returns how many.
    fn deliver_due(&self) -> usize {
        if DELIVERING.with(|d| *d.borrow()) {
            return 0;
        }
        struct DeliveringGuard;
        impl Drop for DeliveringGuard {
            fn drop(&mut self) {
                DELIVERING.with(|d| *d.borrow_mut() = false);
            }
        }
        let _one = self.delivering.lock().unwrap_or_else(|p| p.into_inner());
        DELIVERING.with(|d| *d.borrow_mut() = true);
        let _delivering_guard = DeliveringGuard;
        let mut n = 0;
        loop {
            let next = {
                let mut p = self.pacer.lock().unwrap_or_else(|p| p.into_inner());
                let now = self.clock.now();
                match p.queue.first_key_value() {
                    Some((key, _)) if key.0 <= now => {
                        let key = *key;
                        let mut next = p.queue.remove(&key);
                        // what is only known now: how many of its kind wait behind it
                        if let Some((t, name)) = next.as_mut().and_then(|t| t.left.map(|name| (t, name))) {
                            let left = p.queue.values().filter(|x| x.lane == t.lane && x.kind == t.kind).count();
                            if let Some(o) = t.data.as_object_mut() {
                                o.insert(name.to_string(), json!(left));
                            }
                        }
                        prune_last_due(&mut p, now, None);
                        next
                    }
                    _ => None,
                }
            };
            let Some(t) = next else { break };
            let ev = self.publish_owned(&t.topic, t.kind, t.data, t.owner);
            if let Some(then) = t.then {
                let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| then(&ev)));
            }
            n += 1;
        }
        if n > 0 {
            // whoever waits for a lane to empty (`Bus::wait_lane`)
            self.pacer_wake.notify_all();
        }
        n
    }
}

/// The pacer thread of a bus on a real clock: sleeps until the next due time, delivers.
fn pacer_thread(shared: Arc<Shared>) {
    struct ThreadGuard(Arc<Shared>);
    impl Drop for ThreadGuard {
        fn drop(&mut self) {
            let mut p = self.0.pacer.lock().unwrap_or_else(|p| p.into_inner());
            p.thread = false;
        }
    }
    let _thread_guard = ThreadGuard(shared.clone());
    loop {
        {
            let mut p = shared.pacer.lock().unwrap_or_else(|p| p.into_inner());
            loop {
                if shared.stop.load(Ordering::SeqCst) {
                    return;
                }
                let now = shared.clock.now();
                let wait = match p.queue.first_key_value() {
                    Some((key, _)) if key.0 <= now => break,
                    Some((key, _)) => key.0 - now,
                    None => Duration::from_secs(3600),
                };
                p = shared.pacer_wake.wait_timeout(p, wait).unwrap_or_else(|p| p.into_inner()).0;
            }
        }
        shared.deliver_due();
    }
}

// ---- subscriptions -----------------------------------------------------------------------

/// One reader of the stream: the topics it wants and the sequence number it has.
pub struct Subscription {
    shared: Arc<Shared>,
    topics: Vec<String>,
    cursor: u64,
    /// A cursor from another life of the bus (ahead of it): reported once as a gap.
    stale: Option<(u64, u64)>,
}

impl Subscription {
    /// The next wanted event, in order; `None` when `wait` ran out first. A subscriber that
    /// fell behind the ring gets one `gap` event (`GAP_TOPIC`, `GAP_KIND`, `{from, to}`) and
    /// then the events that are still held: it re-reads state with the state ops.
    pub fn next(&mut self, wait: Duration) -> Option<Event> {
        let deadline = Instant::now() + wait;
        let mut ring = self.shared.ring.lock().unwrap_or_else(|p| p.into_inner());
        loop {
            if let Some((from, to)) = self.stale.take() {
                return Some(self.gap(from, to, ring.last));
            }
            let first = ring.first();
            if self.cursor + 1 < first {
                let (from, to) = (self.cursor + 1, first - 1);
                self.cursor = to;
                return Some(self.gap(from, to, to));
            }
            while self.cursor < ring.last {
                let at = (self.cursor + 1 - first) as usize;
                self.cursor += 1;
                let ev = &ring.events[at];
                if topic_matches(&self.topics, &ev.topic) {
                    return Some(ev.clone());
                }
            }
            let now = Instant::now();
            if now >= deadline {
                return None;
            }
            ring = self.shared.wake.wait_timeout(ring, deadline - now).unwrap_or_else(|p| p.into_inner()).0;
        }
    }

    fn gap(&self, from: u64, to: u64, seq: u64) -> Event {
        Event { seq, topic: GAP_TOPIC.to_string(), kind: GAP_KIND, at_ms: self.shared.clock.now().as_millis() as u64, data: json!({"from": from, "to": to}), owner: None }
    }

    /// The sequence number this subscription has read up to: what a later `subscribe`
    /// passes as `after` to go on from here.
    pub fn cursor(&self) -> u64 {
        self.cursor
    }

    pub fn topics(&self) -> &[String] {
        &self.topics
    }
}

// ---- the bus -----------------------------------------------------------------------------

/// A call in flight, as `Bus::calls` lists it.
#[derive(Debug, Clone, Serialize)]
pub struct CallInfo {
    pub call_id: String,
    pub op: &'static str,
    pub origin: &'static str,
    pub client: String,
    pub principal_id: String,
    /// Milliseconds on the bus clock when the call started.
    pub started_ms: u64,
}

struct InFlight {
    info: CallInfo,
    ctl: Arc<JobCtl>,
}

/// The event stream of one context, the calls in flight on it, and the memory-guard scopes
/// of its clients.
pub struct Bus {
    shared: Arc<Shared>,
    calls: Mutex<Vec<InFlight>>,
    /// (client, scope label or "") -> the scope, made on first use.
    scopes: Mutex<Vec<((String, String), SessionScope)>>,
    next_call: AtomicU64,
}

impl Drop for Bus {
    fn drop(&mut self) {
        // under the pacer's lock, so the thread is either about to read the flag or already
        // waiting for the wake-up that follows
        {
            let _p = self.shared.pacer.lock().unwrap_or_else(|p| p.into_inner());
            self.shared.stop.store(true, Ordering::SeqCst);
        }
        self.shared.pacer_wake.notify_all();
    }
}

impl Bus {
    /// A bus on `clock`, keeping the last `RING` events.
    pub fn new(clock: Arc<dyn Clock>) -> Arc<Bus> {
        Self::with_ring(clock, RING)
    }

    /// As `new`, with another ring size (tests overrun a small one).
    pub fn with_ring(clock: Arc<dyn Clock>, capacity: usize) -> Arc<Bus> {
        let shared = Arc::new(Shared {
            clock,
            ring: Mutex::new(Ring { events: VecDeque::new(), capacity: capacity.max(1), last: 0 }),
            wake: Condvar::new(),
            pacer: Mutex::new(PacerState::default()),
            pacer_wake: Condvar::new(),
            delivering: Mutex::new(()),
            stop: AtomicBool::new(false),
        });
        if let Some(m) = shared.clock.manual() {
            m.attach(&shared);
        }
        Arc::new(Bus { shared, calls: Mutex::new(Vec::new()), scopes: Mutex::new(Vec::new()), next_call: AtomicU64::new(1) })
    }

    pub fn clock(&self) -> &Arc<dyn Clock> {
        &self.shared.clock
    }

    /// Publishes one event now and returns its sequence number.
    pub fn publish(&self, topic: &str, kind: &'static str, data: Value) -> u64 {
        self.shared.publish(topic, kind, data).seq
    }

    /// The sequence number of the last event published (0: none yet).
    pub fn last_seq(&self) -> u64 {
        self.shared.ring.lock().unwrap_or_else(|p| p.into_inner()).last
    }

    /// A reader of the events after `after` (left out: from now) on `topics` (prefixes;
    /// none: everything).
    pub fn subscribe(&self, after: Option<u64>, topics: &[String]) -> Subscription {
        let last = self.last_seq();
        let (cursor, stale) = match after {
            None => (last, None),
            // a cursor this bus never issued: the reader's state is from another life
            Some(a) if a > last => (last, Some((1, a))),
            Some(a) => (a, None),
        };
        Subscription { shared: self.shared.clone(), topics: topics.to_vec(), cursor, stale }
    }

    // ---- calls in flight ----

    /// A call id nobody else of this bus has: combines a monotonic counter with 48 bits of
    /// CSPRNG entropy on live clocks so call IDs cannot be guessed across tenants (deterministic
    /// on `ManualClock` for reproducible test fixtures).
    pub fn new_call_id(&self, client: &str) -> String {
        let n = self.next_call.fetch_add(1, Ordering::Relaxed);
        if self.shared.clock.manual().is_some() {
            format!("{client}#{n}")
        } else {
            format!("{client}#{n}-{}", crate::auth::random_hex(6))
        }
    }

    fn register(&self, info: CallInfo, ctl: &Arc<JobCtl>) {
        self.calls.lock().unwrap_or_else(|p| p.into_inner()).push(InFlight { info, ctl: ctl.clone() });
    }

    fn unregister(&self, ctl: &Arc<JobCtl>) {
        self.calls.lock().unwrap_or_else(|p| p.into_inner()).retain(|c| !Arc::ptr_eq(&c.ctl, ctl));
    }

    /// Sets the cancel flag of the call in flight with this id. False when there is none
    /// (it has ended, or never was). A job is cancelled with the op `job_cancel`.
    pub fn cancel(&self, call_id: &str) -> bool {
        let calls = self.calls.lock().unwrap_or_else(|p| p.into_inner());
        let mut any = false;
        for c in calls.iter().filter(|c| c.info.call_id == call_id) {
            c.ctl.cancel.store(true, Ordering::SeqCst);
            any = true;
        }
        any
    }

    /// Ownership-checked cancel for multi-tenant network endpoints.
    /// Returns `Ok(true)` if cancelled, `Ok(false)` if not found, or `Err` if owned by
    /// another principal and the caller is not an admin.
    pub fn cancel_for_principal(
        &self,
        call_id: &str,
        principal_id: &str,
        is_admin: bool,
    ) -> std::result::Result<bool, &'static str> {
        let calls = self.calls.lock().unwrap_or_else(|p| p.into_inner());
        let mut found = false;
        let mut allowed = false;
        for c in calls.iter().filter(|c| c.info.call_id == call_id) {
            found = true;
            if is_admin || c.info.principal_id == principal_id {
                c.ctl.cancel.store(true, Ordering::SeqCst);
                allowed = true;
            }
        }
        if found && !allowed {
            return Err("cannot cancel a call belonging to another principal");
        }
        Ok(allowed)
    }

    /// Cancels every call in flight (shutdown). Returns how many.
    pub fn cancel_all(&self) -> usize {
        let calls = self.calls.lock().unwrap_or_else(|p| p.into_inner());
        for c in calls.iter() {
            c.ctl.cancel.store(true, Ordering::SeqCst);
        }
        calls.len()
    }

    /// Cancels the calls in flight of one client (it went away). Returns how many.
    pub fn cancel_client(&self, client: &str) -> usize {
        let calls = self.calls.lock().unwrap_or_else(|p| p.into_inner());
        let mut n = 0;
        for c in calls.iter().filter(|c| c.info.client == client) {
            c.ctl.cancel.store(true, Ordering::SeqCst);
            n += 1;
        }
        n
    }

    /// The calls in flight, oldest first.
    pub fn calls(&self) -> Vec<CallInfo> {
        self.calls.lock().unwrap_or_else(|p| p.into_inner()).iter().map(|c| c.info.clone()).collect()
    }

    // ---- memory-guard scopes ----

    /// The memory-guard scope of (`caller.client`, `caller.scope`), made with `make` on
    /// first use and kept until `drop_client`.
    pub fn scope(&self, caller: &Caller, make: impl FnOnce(&str) -> SessionScope) -> SessionScope {
        let key = (caller.client.clone(), caller.scope.clone().unwrap_or_default());
        let mut scopes = self.scopes.lock().unwrap_or_else(|p| p.into_inner());
        if let Some((_, s)) = scopes.iter().find(|(k, _)| *k == key) {
            return s.clone();
        }
        let s = make(caller.scope_label());
        scopes.push((key, s.clone()));
        s
    }

    /// The scopes a client has now: (label or "", scope).
    pub fn scopes_of(&self, client: &str) -> Vec<(String, SessionScope)> {
        self.scopes.lock().unwrap_or_else(|p| p.into_inner()).iter().filter(|((c, _), _)| c == client).map(|((_, l), s)| (l.clone(), s.clone())).collect()
    }

    /// Forgets a client's scopes, clearing their policies first (a job that still holds
    /// one runs on under the policies of the wider scopes). Returns how many.
    pub fn drop_scopes(&self, client: &str) -> usize {
        let mut scopes = self.scopes.lock().unwrap_or_else(|p| p.into_inner());
        let before = scopes.len();
        scopes.retain(|((c, _), s)| {
            if c == client {
                s.set_policy(None);
            }
            c != client
        });
        before - scopes.len()
    }

    // ---- pacing ----

    /// Queues an event to be published at `due` (bus clock) on `lane`, after everything
    /// queued on that lane before it. `then` runs right after it is published, on the
    /// publishing thread, before the next event of any lane (in chat: a token's tags run
    /// when the token is shown). Returns the due time used (never before the lane's last).
    ///
    /// A queued event is never published by the thread that queues it: on a real clock the
    /// pacer thread of this bus does it, on a manual clock `ManualClock::advance`.
    pub fn publish_at(&self, due: Duration, lane: &str, topic: &str, kind: &'static str, data: Value, then: Option<Then>) -> Duration {
        self.queue_at(due, lane, topic, kind, data, None, then)
    }

    /// As `publish_at`, and the event says how many of its kind are still queued behind
    /// it on its lane at the moment it is published: `data` (an object) gains the member
    /// `left` with that count. A paced token is written when it is sampled and shown
    /// later; how many still wait is known only then (a run's `token.pending`).
    pub fn publish_at_counted(&self, due: Duration, lane: &str, topic: &str, kind: &'static str, data: Value, left: &'static str, then: Option<Then>) -> Duration {
        self.queue_at(due, lane, topic, kind, data, Some(left), then)
    }

    fn queue_at_locked(
        shared: &Arc<Shared>,
        p: &mut PacerState,
        due: Duration,
        lane: &str,
        topic: &str,
        kind: &'static str,
        data: Value,
        left: Option<&'static str>,
        then: Option<Then>,
    ) -> Duration {
        let now = shared.clock.now();
        prune_last_due(p, now, Some(lane));
        let due = p.last_due.get(lane).map(|l| due.max(*l)).unwrap_or(due);
        p.last_due.insert(lane.to_string(), due);
        let order = p.next_order;
        p.next_order += 1;
        p.queue.insert(
            (due, order),
            Timed {
                lane: lane.to_string(),
                topic: topic.to_string(),
                kind,
                data,
                owner: current_owner(),
                left,
                then,
            },
        );
        if shared.clock.manual().is_none() && !p.thread {
            p.thread = true;
            let s = shared.clone();
            if std::thread::Builder::new()
                .name("bus pacer".into())
                .spawn(move || pacer_thread(s))
                .is_err()
            {
                p.thread = false;
            }
        }
        due
    }

    fn queue_at(&self, due: Duration, lane: &str, topic: &str, kind: &'static str, data: Value, left: Option<&'static str>, then: Option<Then>) -> Duration {
        let due = {
            let mut p = self.shared.pacer.lock().unwrap_or_else(|p| p.into_inner());
            Self::queue_at_locked(&self.shared, &mut p, due, lane, topic, kind, data, left, then)
        };
        self.shared.pacer_wake.notify_all();
        due
    }

    /// Queues an event `gap` after the previous one of its lane, or now when the lane is
    /// idle: event `i` is due at `max(arrival_i, due_(i-1) + gap)`. A token stream paced at
    /// `tps` tokens a second uses `gap = 1 / tps`.
    pub fn pace(&self, lane: &str, gap: Duration, topic: &str, kind: &'static str, data: Value, then: Option<Then>) -> Duration {
        let due = {
            let mut p = self.shared.pacer.lock().unwrap_or_else(|p| p.into_inner());
            let now = self.shared.clock.now();
            let due = p.last_due.get(lane).map(|l| (*l + gap).max(now)).unwrap_or(now);
            Self::queue_at_locked(&self.shared, &mut p, due, lane, topic, kind, data, None, then)
        };
        self.shared.pacer_wake.notify_all();
        due
    }

    /// How many events of a lane are queued and not yet published.
    pub fn pending(&self, lane: &str) -> usize {
        self.shared.pacer.lock().unwrap_or_else(|p| p.into_inner()).queue.values().filter(|t| t.lane == lane).count()
    }

    /// Drops what is queued on a lane and not yet due (a stop, a retune, a close), without
    /// running the hooks. Returns how many events were dropped. The lane starts afresh.
    pub fn drop_pending(&self, lane: &str) -> usize {
        // wait for a delivery in progress, so "dropped" and "published" never overlap
        let _one = (!DELIVERING.with(|d| *d.borrow())).then(|| self.shared.delivering.lock().unwrap_or_else(|p| p.into_inner()));
        let mut p = self.shared.pacer.lock().unwrap_or_else(|p| p.into_inner());
        let before = p.queue.len();
        p.queue.retain(|_, t| t.lane != lane);
        p.last_due.remove(lane);
        before - p.queue.len()
    }

    /// Re-times what is queued on a lane (a live change of the pace): the first event is
    /// due now, each next one `gap` after the one before. `Duration::ZERO` shows everything
    /// queued at once (pacing switched off). Returns how many events were re-timed.
    pub fn repace(&self, lane: &str, gap: Duration) -> usize {
        let n = {
            let _one = (!DELIVERING.with(|d| *d.borrow())).then(|| self.shared.delivering.lock().unwrap_or_else(|p| p.into_inner()));
            let mut p = self.shared.pacer.lock().unwrap_or_else(|p| p.into_inner());
            let keys: Vec<(Duration, u64)> = p.queue.iter().filter(|(_, t)| t.lane == lane).map(|(k, _)| *k).collect();
            let mut due = self.shared.clock.now();
            for (i, key) in keys.iter().enumerate() {
                if i > 0 {
                    due += gap;
                }
                if let Some(t) = p.queue.remove(key) {
                    p.queue.insert((due, key.1), t);
                }
            }
            if !keys.is_empty() {
                p.last_due.insert(lane.to_string(), due);
            }
            keys.len()
        };
        self.shared.pacer_wake.notify_all();
        n
    }

    /// Blocks until nothing is queued on a lane any more (everything was published, hooks
    /// included, or dropped), or `wait` of real time has passed. Returns how many events are
    /// still queued (0: the lane is empty). An op that paces a reply and answers with what
    /// the reply did (a chat turn, whose tags run as its tokens are shown) waits here; it
    /// must not hold a lock that a `then` hook of the lane takes.
    pub fn wait_lane(&self, lane: &str, wait: Duration) -> usize {
        let deadline = Instant::now() + wait;
        {
            let mut p = self.shared.pacer.lock().unwrap_or_else(|p| p.into_inner());
            loop {
                let left = p.queue.values().filter(|t| t.lane == lane).count();
                if left == 0 {
                    break;
                }
                let now = Instant::now();
                if now >= deadline {
                    return left;
                }
                p = self.shared.pacer_wake.wait_timeout(p, (deadline - now).min(Duration::from_millis(50))).unwrap_or_else(|p| p.into_inner()).0;
            }
        }
        // the last event may be out of the queue and its hook still running
        if !DELIVERING.with(|d| *d.borrow()) {
            drop(self.shared.delivering.lock().unwrap_or_else(|p| p.into_inner()));
        }
        0
    }

    /// Publishes every paced event that is due now, on this thread. The pacer thread and
    /// `ManualClock::advance` call it; a test on a manual clock may too.
    pub fn deliver_due(&self) -> usize {
        self.shared.deliver_due()
    }
}

// ---- the one door ------------------------------------------------------------------------

/// A call that is open and has not run yet: registered on the bus under its call id, so it
/// can be cancelled from this moment on. A transport that runs calls on threads of their
/// own opens the call on the thread that read the request and runs it on the worker
/// (`Ctx::open_call`, then `Call::run`), so a cancel that arrives right behind the request
/// always finds it. Dropping it, run or not, takes the call off the bus; a call whose op
/// panicked is `finished` like any other, with the error saying so.
pub struct Call {
    ctx: Arc<Ctx>,
    def: &'static OpDef,
    caller: Caller,
    call_id: String,
    ctl: Arc<JobCtl>,
    /// Nothing is published on `call:` for it (`QUIET_OPS`).
    quiet: bool,
    /// `started` was published and `finished` was not yet.
    running: bool,
}

impl Call {
    pub fn call_id(&self) -> &str {
        &self.call_id
    }

    /// The op's definition in the registry.
    pub fn op(&self) -> &'static OpDef {
        self.def
    }

    /// Whether the call was cancelled already (`Bus::cancel`).
    pub fn cancelled(&self) -> bool {
        self.ctl.cancelled()
    }

    /// Runs the call on this thread: the caller's frame in force, `started` and `finished`
    /// on `call:<call_id>`, a sync op inline, a job op queued and its status returned.
    pub fn run(mut self, arguments: Value) -> Result<Value> {
        let topic = call_topic(&self.call_id);
        let frame = CallFrame::new(&self.ctx.bus, &self.caller, self.call_id.clone());
        let _frame = frame.enter();
        let t0 = Instant::now();
        let (_, node_name, _) = self.ctx.cluster.local_identity();
        if let Err(e) = self.ctx.auth.authorize_call(&self.caller.principal, self.def, &arguments, &self.ctx.root) {
            self.ctx.auth.record_audit(
                &self.caller.principal,
                self.caller.origin,
                self.def.name,
                false,
                Some(format!("{e:#}")),
                Some(t0.elapsed().as_millis() as u64),
                Some(node_name),
            );
            self.ctx.bus.unregister(&self.ctl);
            return Err(e);
        }
        let scope = self.ctx.scope_of(&self.caller);
        self.ctl.set_overrides(Overrides::session(&scope));
        if !self.quiet {
            self.ctx.bus.publish(&topic, "started", json!({"op": self.def.name, "client": self.caller.client}));
            self.running = true;
        }
        let r = match self.def.kind {
            OpKind::Sync => ops::run_op(&self.ctx, self.def.name, arguments, &self.ctl),
            OpKind::Job => self.ctx.call_job(self.def, arguments, &self.ctl, &scope),
        };
        let dur_ms = t0.elapsed().as_millis() as u64;
        self.ctx.auth.record_wall_ms(&self.caller.principal, dur_ms);
        if !self.quiet {
            self.ctx.auth.record_audit(
                &self.caller.principal,
                self.caller.origin,
                self.def.name,
                r.is_ok(),
                r.as_ref().err().map(|e| format!("{e:#}")),
                Some(dur_ms),
                Some(node_name),
            );
        }
        // off the bus before it is said to have finished: `cancel` of a finished call is false
        self.ctx.bus.unregister(&self.ctl);
        if self.running {
            self.running = false;
            let data = match &r {
                Ok(_) => json!({"ok": true}),
                Err(e) => json!({"ok": false, "error": error_json(e)}),
            };
            self.ctx.bus.publish(&topic, "finished", data);
        }
        r
    }
}

impl Drop for Call {
    fn drop(&mut self) {
        self.ctx.bus.unregister(&self.ctl);
        if self.running {
            // the op unwound past `run`
            self.ctx.bus.publish(&call_topic(&self.call_id), "finished", json!({"ok": false, "error": {"kind": "failed", "message": format!("the operation panicked ({} did not finish)", self.def.name)}}));
        }
    }
}

impl Ctx {
    /// The one door. Looks the op up, gives the call a control that publishes on
    /// `call:<call_id>` and can be cancelled with `Bus::cancel(call_id)`, and puts the
    /// caller (origin, client, memory-guard scope) in force for it. A sync op then runs on
    /// the calling thread and its result is returned. A job op is queued on the job manager
    /// and its `job_status` returned at once, or after `wait_ms` (an argument of the door,
    /// taken off here); it then publishes on `job:<job_id>`.
    ///
    /// Errors keep their kinds (`bus::error_kind`): wrong arguments, a refusal of the
    /// memory guard with its assessment, a cancel, anything else.
    pub fn call(self: &Arc<Self>, caller: &Caller, call_id: &str, op: &str, arguments: Value) -> Result<Value> {
        self.open_call(caller, call_id, op)?.run(arguments)
    }

    /// The first half of `call`, for a transport that hands the call to another thread:
    /// the op is looked up, the caller's scope made, and the call registered on the bus, on
    /// this thread and before this returns. An op that does not exist is a `BadArgs`.
    pub fn open_call(self: &Arc<Self>, caller: &Caller, call_id: &str, op: &str) -> Result<Call> {
        let def = ops::find_op(op).ok_or_else(|| ops::bad(format!("unknown operation {op:?}")))?;
        let quiet = QUIET_OPS.contains(&def.name);
        let mut ctl = JobCtl::new(call_id);
        if !quiet {
            ctl = ctl.on_bus(&self.bus, call_topic(call_id));
        }
        let ctl = Arc::new(ctl);
        self.bus.register(CallInfo { call_id: call_id.to_string(), op: def.name, origin: caller.origin, client: caller.client.clone(), principal_id: caller.principal.id.clone(), started_ms: self.bus.clock().now().as_millis() as u64 }, &ctl);
        Ok(Call { ctx: self.clone(), def, caller: caller.clone(), call_id: call_id.to_string(), ctl, quiet, running: false })
    }

    /// A job op through the door: queued, and its status returned, optionally after a wait.
    fn call_job(self: &Arc<Self>, op: &'static OpDef, mut arguments: Value, ctl: &JobCtl, scope: &SessionScope) -> Result<Value> {
        let wait_ms = match arguments.as_object_mut().and_then(|o| o.remove("wait_ms")) {
            None | Some(Value::Null) => 0,
            Some(v) => v.as_u64().filter(|w| *w <= ops::jobs::MAX_WAIT_MS).ok_or_else(|| ops::bad(format!("wait_ms must be an integer 0..={}", ops::jobs::MAX_WAIT_MS)))?,
        };
        if op.name == "eval" && arguments.get("out_dir").and_then(|v| v.as_str()).is_none() {
            return Err(ops::bad("out_dir is required: the job writes <out_dir>/<job_id>/{status.json, result.json, report.md}"));
        }
        // an output directory that is the models root is the call's own usage error: no job is made
        guard::check_outputs(self, op, &arguments)?;
        // a context with settings fills the arguments left out now, so the job's memory is
        // planned from what it will really run with
        self.prefill(op, &mut arguments);
        let job = self.jobs.submit_in(self, op, arguments, Some(scope.clone()));
        // refused at submit (it could never fit): an error of the call, as for a sync op
        if let (true, Some(r)) = (job.state().finished(), job.refusal()) {
            if let Ok(a) = serde_json::from_value(r["assessment"].clone()) {
                return Err(guard::refused(a));
            }
        }
        let deadline = Instant::now() + Duration::from_millis(wait_ms);
        while wait_ms > 0 && !job.state().finished() && Instant::now() < deadline && !ctl.cancelled() {
            self.jobs.wait(&job, Duration::from_millis(100));
        }
        Ok(self.finish("job_status", job.status(true, true), &[]))
    }

    /// The memory-guard scope of a caller: one per (client, scope label), made on first
    /// use. An MCP connection has one; the TUI one per view that has a guard dialog.
    pub fn scope_of(&self, caller: &Caller) -> SessionScope {
        self.bus.scope(caller, |label| self.governor.session(label))
    }

    /// A client went away (a browser window closed, the TUI left): its calls in flight are
    /// cancelled, its runs closed and its memory-guard scopes dropped with their policies.
    /// Chat sessions are not tied to a client: a front end releases or closes its own.
    pub fn drop_client(&self, client: &str) {
        self.bus.cancel_client(client);
        self.runs.drop_client(self, client);
        self.chats.release_client(self, client);
        self.bus.drop_scopes(client);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn manual(capacity: usize) -> (Arc<ManualClock>, Arc<Bus>) {
        let clock = ManualClock::new();
        let bus = Bus::with_ring(clock.clone(), capacity);
        (clock, bus)
    }

    fn all(sub: &mut Subscription) -> Vec<Event> {
        let mut out = Vec::new();
        while let Some(e) = sub.next(Duration::ZERO) {
            out.push(e);
        }
        out
    }

    fn ms(n: u64) -> Duration {
        Duration::from_millis(n)
    }

    #[test]
    fn the_ring_keeps_order_and_a_sequence_that_only_grows() {
        let (clock, bus) = manual(8);
        let mut from_start = bus.subscribe(Some(0), &[]);
        assert_eq!(bus.last_seq(), 0);
        assert!(from_start.next(Duration::ZERO).is_none());
        for i in 0..5u64 {
            clock.advance(ms(10));
            assert_eq!(bus.publish("run:a", "token", json!({"index": i})), i + 1);
        }
        let got = all(&mut from_start);
        assert_eq!(got.iter().map(|e| e.seq).collect::<Vec<_>>(), [1, 2, 3, 4, 5]);
        assert_eq!(got.iter().map(|e| e.at_ms).collect::<Vec<_>>(), [10, 20, 30, 40, 50]);
        assert_eq!(got[3], Event { seq: 4, topic: "run:a".into(), kind: "token", at_ms: 40, data: json!({"index": 3}), owner: None });
        assert_eq!(from_start.cursor(), 5);
        // from now: nothing of the past; from a cursor: what came after it
        assert!(bus.subscribe(None, &[]).next(Duration::ZERO).is_none());
        assert_eq!(all(&mut bus.subscribe(Some(3), &[])).iter().map(|e| e.seq).collect::<Vec<_>>(), [4, 5]);
        // an event round-trips through its JSON form
        let v = serde_json::to_value(&got[3]).unwrap();
        assert_eq!(v, json!({"seq": 4, "topic": "run:a", "kind": "token", "at_ms": 40, "data": {"index": 3}}));
        assert_eq!(Event::from_json(&v).unwrap(), got[3]);
        assert!(std::ptr::eq(intern("token"), intern("token")));
    }

    #[test]
    fn a_subscriber_behind_the_ring_gets_one_gap_then_what_is_left() {
        let (_clock, bus) = manual(4);
        let mut slow = bus.subscribe(None, &["run:".to_string()]);
        let mut kept_up = bus.subscribe(None, &[]);
        for i in 0..3 {
            bus.publish("run:a", "token", json!(i));
        }
        assert_eq!(all(&mut kept_up).len(), 3);
        for i in 3..10 {
            bus.publish("run:a", "token", json!(i));
        }
        // the ring holds 7..=10; the slow reader had nothing: 1..=6 are lost to it
        let got = all(&mut slow);
        assert!(got[0].is_gap());
        assert_eq!((got[0].topic.as_str(), got[0].kind, &got[0].data), (GAP_TOPIC, GAP_KIND, &json!({"from": 1, "to": 6})));
        assert_eq!(got[1..].iter().map(|e| e.seq).collect::<Vec<_>>(), [7, 8, 9, 10]);
        assert_eq!(got.iter().filter(|e| e.is_gap()).count(), 1);
        // the reader that had 1..=3 lost 4..=6, whatever its topics are
        let got = all(&mut kept_up);
        assert_eq!(got[0].data, json!({"from": 4, "to": 6}));
        assert_eq!(got.len(), 5);
        // nothing lost, no gap: exactly at the edge of the ring
        assert!(!all(&mut bus.subscribe(Some(6), &[]))[0].is_gap());
        assert!(all(&mut bus.subscribe(Some(5), &[]))[0].is_gap());
        // a cursor ahead of the bus is from another life: one gap over everything
        let got = all(&mut bus.subscribe(Some(99), &[]));
        assert_eq!(got.len(), 1);
        assert_eq!(got[0].data, json!({"from": 1, "to": 99}));
    }

    #[test]
    fn topics_match_by_prefix() {
        let (_clock, bus) = manual(64);
        let topics = |t: &[&str]| t.iter().map(|s| s.to_string()).collect::<Vec<_>>();
        let mut every_run = bus.subscribe(None, &topics(&["run:"]));
        let mut one_run = bus.subscribe(None, &topics(&["run:a"]));
        let mut two = bus.subscribe(None, &topics(&["job:", "resources"]));
        let mut everything = bus.subscribe(None, &[]);
        for (topic, kind) in [("run:a", "token"), ("run:b", "token"), ("job:eval-1", "progress"), ("resources", "changed"), ("chat:c1", "token"), ("run:ab", "done")] {
            bus.publish(topic, kind, json!({}));
        }
        let names = |s: &mut Subscription| all(s).into_iter().map(|e| e.topic).collect::<Vec<_>>();
        assert_eq!(names(&mut every_run), ["run:a", "run:b", "run:ab"]);
        assert_eq!(names(&mut one_run), ["run:a", "run:ab"], "a prefix, not a whole word: name the topic in full with its id");
        assert_eq!(names(&mut two), ["job:eval-1", "resources"]);
        assert_eq!(names(&mut everything).len(), 6);
        // the cursor moves past what was not wanted
        assert_eq!((every_run.cursor(), one_run.cursor(), two.cursor()), (6, 6, 6));
        assert!(topic_matches(&[], "anything") && topic_matches(&topics(&["call:"]), "call:7") && !topic_matches(&topics(&["call:"]), "job:7"));
        assert_eq!((call_topic("7"), job_topic("j"), run_topic("r"), chat_topic("c")), ("call:7".to_string(), "job:j".to_string(), "run:r".to_string(), "chat:c".to_string()));
    }

    #[test]
    fn a_waiting_subscriber_is_woken_by_a_publish() {
        let bus = Bus::new(Arc::new(SystemClock::new()));
        let mut sub = bus.subscribe(None, &["run:".to_string()]);
        let t0 = Instant::now();
        assert!(sub.next(ms(30)).is_none());
        assert!(t0.elapsed() >= ms(30));
        let b2 = bus.clone();
        let h = std::thread::spawn(move || {
            std::thread::sleep(ms(40));
            b2.publish("job:x", "state", json!({}));
            b2.publish("run:a", "token", json!({"index": 0}));
        });
        let t0 = Instant::now();
        let e = sub.next(Duration::from_secs(20)).expect("woken by the publish");
        assert!(t0.elapsed() < Duration::from_secs(10));
        assert_eq!((e.topic.as_str(), e.seq), ("run:a", 2));
        h.join().unwrap();
    }

    #[test]
    fn the_manual_clock_delivers_paced_events_at_their_due_time_and_never_before() {
        let (clock, bus) = manual(64);
        let mut sub = bus.subscribe(None, &[]);
        let gap = ms(25);
        // four tokens arrive at once at t = 100: due at 100, 125, 150, 175
        clock.advance(ms(100));
        let dues: Vec<Duration> = (0..4u64).map(|i| bus.pace("run:r/0", gap, "run:r", "token", json!({"index": i}), None)).collect();
        assert_eq!(dues, [ms(100), ms(125), ms(150), ms(175)]);
        // nothing is published by the thread that queued it, even what is due already
        assert!(sub.next(Duration::ZERO).is_none());
        assert_eq!(bus.pending("run:r/0"), 4);
        assert_eq!(clock.advance(Duration::ZERO), 1);
        assert_eq!(all(&mut sub).iter().map(|e| (e.data["index"].as_u64().unwrap(), e.at_ms)).collect::<Vec<_>>(), [(0, 100)]);
        assert_eq!(clock.advance(ms(24)), 0, "not before its due time");
        assert_eq!(clock.advance(ms(1)), 1);
        assert_eq!(clock.advance(ms(60)), 2, "all of them after");
        assert_eq!(all(&mut sub).iter().map(|e| e.data["index"].as_u64().unwrap()).collect::<Vec<_>>(), [1, 2, 3]);
        assert_eq!(bus.pending("run:r/0"), 0);
        // a token that arrives late is due on arrival: max(arrival, previous due + gap)
        clock.advance(ms(1000));
        assert_eq!(bus.pace("run:r/0", gap, "run:r", "token", json!({"index": 4}), None), ms(1185));
        assert_eq!(bus.pace("run:r/0", gap, "run:r", "token", json!({"index": 5}), None), ms(1210));
        // an unpaced publish goes out at once, ahead of what is queued
        bus.publish("run:r", "state", json!({"state": "running"}));
        clock.advance(ms(25));
        assert_eq!(all(&mut sub).iter().map(|e| e.kind).collect::<Vec<_>>(), ["state", "token", "token"]);
    }

    #[test]
    fn a_stop_drops_what_was_not_due_and_lanes_do_not_disturb_each_other() {
        let (clock, bus) = manual(64);
        let mut sub = bus.subscribe(None, &[]);
        for i in 0..5u64 {
            bus.pace("run:r/0", ms(10), "run:r", "token", json!({"side": 0, "index": i}), None);
            bus.pace("run:r/1", ms(20), "run:r", "token", json!({"side": 1, "index": i}), None);
        }
        // t = 25: side 0 has shown 0, 1, 2 (0, 10, 20); side 1 has shown 0, 1 (0, 20)
        clock.advance(ms(25));
        let shown = all(&mut sub);
        assert_eq!(shown.iter().map(|e| (e.data["side"].as_u64().unwrap(), e.data["index"].as_u64().unwrap())).collect::<Vec<_>>(), [(0, 0), (1, 0), (0, 1), (1, 1), (0, 2)], "in due order, and in queueing order at the same instant");
        assert_eq!((bus.pending("run:r/0"), bus.pending("run:r/1")), (2, 3));
        // a stop of side 0 drops its two; side 1 goes on
        assert_eq!(bus.drop_pending("run:r/0"), 2);
        assert_eq!(bus.drop_pending("run:r/0"), 0);
        clock.advance(ms(1000));
        assert!(all(&mut sub).iter().all(|e| e.data["side"] == 1));
        // the lane starts afresh: the next event is due on arrival, not after the dropped ones
        assert_eq!(bus.pace("run:r/0", ms(10), "run:r", "token", json!({}), None), ms(1025));
    }

    #[test]
    fn a_live_change_of_pace_retimes_what_is_queued() {
        let (clock, bus) = manual(64);
        let mut sub = bus.subscribe(None, &[]);
        for i in 0..6u64 {
            bus.pace("chat:c", ms(100), "chat:c", "token", json!({"index": i}), None);
        }
        clock.advance(ms(100));
        assert_eq!(all(&mut sub).len(), 2);
        // four left at 200, 300, 400, 500; faster: now (100), 110, 120, 130
        assert_eq!(bus.repace("chat:c", ms(10)), 4);
        assert_eq!(clock.advance(ms(15)), 2);
        // and what is queued afterwards follows the lane: 130 + its own gap
        assert_eq!(bus.pace("chat:c", ms(10), "chat:c", "token", json!({"index": 6}), None), ms(140));
        // pacing switched off: everything queued is shown at once
        assert_eq!(bus.repace("chat:c", Duration::ZERO), 3);
        assert_eq!(clock.advance(Duration::ZERO), 3);
        assert_eq!(all(&mut sub).iter().map(|e| e.data["index"].as_u64().unwrap()).collect::<Vec<_>>(), [2, 3, 4, 5, 6]);
        assert_eq!(bus.repace("chat:c", ms(10)), 0);
    }

    #[test]
    fn the_hook_of_a_paced_event_runs_when_it_is_published_and_not_when_it_is_dropped() {
        let (clock, bus) = manual(64);
        let ran: Arc<Mutex<Vec<(u64, u64)>>> = Arc::new(Mutex::new(Vec::new()));
        for i in 0..4u64 {
            let (ran, bus2) = (ran.clone(), Arc::downgrade(&bus));
            let then: Then = Box::new(move |ev: &Event| {
                ran.lock().unwrap().push((i, ev.seq));
                // a hook may publish and queue (a tag that changes the mood): it runs with
                // no lock of the bus held
                if let Some(bus) = bus2.upgrade() {
                    bus.publish("chat:c", "changed", json!({"what": "mood"}));
                    assert_eq!(bus.deliver_due(), 0, "a hook does not deliver: the delivery it runs in goes on");
                }
            });
            bus.pace("chat:c", ms(10), "chat:c", "token", json!({"index": i}), Some(then));
        }
        let mut sub = bus.subscribe(Some(0), &[]);
        clock.advance(ms(10));
        assert_eq!(*ran.lock().unwrap(), [(0, 1), (1, 3)]);
        assert_eq!(all(&mut sub).iter().map(|e| e.kind).collect::<Vec<_>>(), ["token", "changed", "token", "changed"]);
        assert_eq!(bus.drop_pending("chat:c"), 2);
        clock.advance(ms(1000));
        assert_eq!(ran.lock().unwrap().len(), 2, "the tags of a dropped token never run");
    }

    #[test]
    fn a_lane_can_be_waited_for() {
        let (clock, bus) = manual(64);
        assert_eq!(bus.wait_lane("chat:c", Duration::ZERO), 0, "an idle lane is empty");
        let ran = Arc::new(Mutex::new(0u32));
        for i in 0..3u64 {
            let ran = ran.clone();
            bus.pace("chat:c", ms(10), "chat:c", "token", json!({"index": i}), Some(Box::new(move |_: &Event| *ran.lock().unwrap() += 1)));
        }
        // nothing moves the clock: the wait runs out and says what is left
        assert_eq!(bus.wait_lane("chat:c", ms(20)), 3);
        let (b2, r2) = (bus.clone(), ran.clone());
        let waiter = std::thread::spawn(move || {
            let left = b2.wait_lane("chat:c", Duration::from_secs(30));
            (left, *r2.lock().unwrap())
        });
        clock.advance(ms(10));
        std::thread::sleep(ms(30));
        assert!(!waiter.is_finished(), "one token is still queued");
        clock.advance(ms(10));
        assert_eq!(waiter.join().unwrap(), (0, 3), "empty, and every hook has run");
        // a dropped lane is empty too
        bus.pace("chat:c", ms(10), "chat:c", "token", json!({}), None);
        bus.pace("chat:c", ms(10), "chat:c", "token", json!({}), None);
        assert_eq!(bus.drop_pending("chat:c"), 2);
        assert_eq!(bus.wait_lane("chat:c", Duration::ZERO), 0);
    }

    #[test]
    fn a_real_clock_paces_on_its_own_thread() {
        let bus = Bus::new(Arc::new(SystemClock::new()));
        let mut sub = bus.subscribe(None, &[]);
        let t0 = Instant::now();
        for i in 0..4u64 {
            bus.pace("run:r/0", ms(40), "run:r", "token", json!({"index": i}), None);
        }
        let mut at = Vec::new();
        while at.len() < 4 {
            let e = sub.next(Duration::from_secs(20)).expect("the pacer thread delivers");
            at.push((e.data["index"].as_u64().unwrap(), t0.elapsed()));
        }
        assert_eq!(at.iter().map(|x| x.0).collect::<Vec<_>>(), [0, 1, 2, 3]);
        // never early; how late depends on the machine, so only the floor is checked
        for (i, t) in &at {
            assert!(*t + ms(2) >= ms(40) * (*i as u32), "token {i} at {t:?}");
        }
        // the thread ends with the bus
        let shared = Arc::downgrade(&bus.shared);
        drop(sub);
        drop(bus);
        let t0 = Instant::now();
        while shared.strong_count() > 0 && t0.elapsed() < Duration::from_secs(10) {
            std::thread::sleep(ms(5));
        }
        assert_eq!(shared.strong_count(), 0, "the pacer thread let go of the bus");
    }

    #[test]
    fn calls_in_flight_are_listed_and_cancelled_by_id() {
        let (_clock, bus) = manual(8);
        let info = |id: &str, client: &str| CallInfo { call_id: id.into(), op: "generate", origin: "web", client: client.into(), principal_id: format!("usr_{client}"), started_ms: 0 };
        let (a, b, c) = (Arc::new(JobCtl::new("1")), Arc::new(JobCtl::new("2")), Arc::new(JobCtl::new("3")));
        bus.register(info("1", "w1"), &a);
        bus.register(info("2", "w1"), &b);
        bus.register(info("3", "w2"), &c);
        assert_eq!(bus.calls().iter().map(|c| c.call_id.as_str()).collect::<Vec<_>>(), ["1", "2", "3"]);
        assert!(bus.cancel("2") && !bus.cancel("nope"));
        assert_eq!((a.cancelled(), b.cancelled(), c.cancelled()), (false, true, false));
        bus.unregister(&b);
        assert!(!bus.cancel("2"), "a call that has ended is not there to cancel");
        assert_eq!(bus.cancel_client("w2"), 1);
        assert_eq!((a.cancelled(), c.cancelled()), (false, true));
        assert_eq!(bus.cancel_all(), 2);
        assert!(a.cancelled());
        let (x, y) = (bus.new_call_id("w1"), bus.new_call_id("w1"));
        assert!(x != y && x.starts_with("w1#"));
    }

    #[test]
    fn a_control_on_the_bus_publishes_items_rows_and_coalesced_progress() {
        let (_clock, bus) = manual(4096);
        let mut sub = bus.subscribe(None, &[]);
        // a call's control: every emit and every partial is an `item`
        let call = JobCtl::new("7").on_bus(&bus, call_topic("7"));
        assert_eq!(call.topic(), Some("call:7"));
        call.emit(&json!({"id": 1}));
        call.partial(&json!({"row": 0}));
        // a job's control: a partial is `partial {index, item}`, an emit an `item`
        let job = JobCtl::new("j").on_bus(&bus, job_topic("j"));
        job.partial(&json!({"row": 0}));
        job.partial(&json!({"row": 1}));
        job.emit(&json!({"id": 2}));
        job.publish("state", json!({"state": "running"}));
        let got: Vec<(String, &str, Value)> = all(&mut sub).into_iter().map(|e| (e.topic, e.kind, e.data)).collect();
        assert_eq!(
            got,
            [
                ("call:7".to_string(), "item", json!({"id": 1})),
                ("call:7".to_string(), "item", json!({"row": 0})),
                ("job:j".to_string(), "partial", json!({"index": 0, "item": {"row": 0}})),
                ("job:j".to_string(), "partial", json!({"index": 1, "item": {"row": 1}})),
                ("job:j".to_string(), "item", json!({"id": 2})),
                ("job:j".to_string(), "state", json!({"state": "running"})),
            ]
        );
        assert_eq!(job.snapshot().partial.len(), 2, "the rows are kept for job_status as before");
        // progress: one event per label and per step of the total, by count and not by time
        job.set_total(100_000);
        for done in 0..=100_000 {
            job.progress(done, "scoring");
        }
        let progress = all(&mut sub);
        assert_eq!(progress.len(), ops::PROGRESS_STEPS + 1);
        assert_eq!((&progress[0].data, &progress.last().unwrap().data), (&json!({"done": 0, "total": 100_000, "label": "scoring"}), &json!({"done": 100_000, "total": 100_000, "label": "scoring"})));
        job.progress(100_000, "scoring");
        job.progress(100_000, "done");
        assert_eq!(all(&mut sub).iter().map(|e| e.data["label"].as_str().unwrap().to_string()).collect::<Vec<_>>(), ["done"], "the same again says nothing, a new label does");
        // a small total: every step is said (the tokens of one generation)
        let small = JobCtl::new("8").on_bus(&bus, call_topic("8"));
        small.set_total(6);
        (1..=6).for_each(|i| small.progress(i, "generating"));
        assert_eq!(all(&mut sub).len(), 6);
        // no total: when the count doubles
        let open = JobCtl::new("9").on_bus(&bus, call_topic("9"));
        (0..=64).for_each(|i| open.progress(i, "reading"));
        assert_eq!(all(&mut sub).iter().map(|e| e.data["done"].as_u64().unwrap()).collect::<Vec<_>>(), [0, 1, 2, 4, 8, 16, 32, 64]);
        // a control made by hand publishes nothing, and has no topic
        let plain = JobCtl::new("p");
        plain.progress(1, "x");
        plain.emit(&json!(1));
        plain.publish("state", json!({}));
        assert!(plain.topic().is_none() && all(&mut sub).is_empty());
    }

    #[test]
    fn a_scope_is_made_once_per_client_and_label_and_goes_with_the_client() {
        use crate::resources::{FixedProbe, Governor, GovernorConfig, Policy};
        let governor = Governor::new(Arc::new(FixedProbe::machine(64 << 30, 32 << 30, 8)), GovernorConfig::default(), None);
        let (_clock, bus) = manual(8);
        let made = std::cell::Cell::new(0);
        let scope = |c: &Caller| {
            bus.scope(c, |label| {
                made.set(made.get() + 1);
                governor.session(label)
            })
        };
        let tui = Caller::tui("tui");
        let (own, arena, lab) = (scope(&tui), scope(&tui.clone().in_scope("arena")), scope(&tui.clone().in_scope("lab")));
        assert_eq!((own.label(), arena.label(), lab.label()), ("tui", "arena", "lab"));
        assert_eq!(scope(&tui.clone().in_scope("arena")).id(), arena.id());
        assert_eq!(scope(&Caller::mcp()).label(), "mcp connection");
        let window = scope(&Caller::web("w1").in_scope("arena"));
        assert!(window.id() != arena.id(), "the same label under another client is another scope");
        assert_eq!(made.get(), 5);
        // "this session" in one scope does not reach another
        arena.set_policy(Some(Policy::Off));
        assert_eq!((arena.policy(), lab.policy(), window.policy()), (Some(Policy::Off), None, None));
        assert_eq!(bus.scopes_of("tui").len(), 3);
        // a client that goes takes its scopes, and their policies, with it
        assert_eq!(bus.drop_scopes("tui"), 3);
        assert_eq!(arena.policy(), None);
        assert!(bus.scopes_of("tui").is_empty() && bus.scopes_of("w1").len() == 1);
        assert!(scope(&tui.clone().in_scope("arena")).id() != arena.id());
    }

    #[test]
    fn the_caller_frame_is_per_thread_and_nests() {
        let (_clock, bus) = manual(8);
        assert!(caller().is_none() && origin().is_none() && !interactive() && current().is_none());
        let outer = CallFrame::new(&bus, &Caller::web("w1").in_scope("arena"), "c1");
        {
            let _g = outer.enter();
            assert_eq!((origin(), interactive()), (Some("web"), true));
            assert_eq!(caller().unwrap().scope.as_deref(), Some("arena"));
            {
                let _h = CallFrame::new(&bus, &Caller::mcp(), "c2").enter();
                assert_eq!((origin(), interactive(), CallFrame::current().unwrap().call_id), (Some("mcp"), false, "c2".to_string()));
            }
            assert_eq!(CallFrame::current().unwrap().topic(), "call:c1");
            // another thread has no frame until it enters one
            let frame = CallFrame::current().unwrap();
            std::thread::spawn(move || {
                assert!(caller().is_none());
                let _g = frame.enter();
                assert_eq!(caller().unwrap().client, "w1");
                publish_to_call("loading", json!({"model_id": "m"}));
            })
            .join()
            .unwrap();
        }
        assert!(caller().is_none());
        let e = bus.subscribe(Some(0), &[]).next(Duration::ZERO).unwrap();
        assert_eq!((e.topic.as_str(), e.kind), ("call:c1", "loading"));
    }

    #[test]
    fn errors_have_the_same_kind_and_text_for_every_transport() {
        let cancelled = anyhow::Error::new(ops::Cancelled);
        assert_eq!(error_json(&ops::bad("no such model")), json!({"kind": "bad_args", "message": "no such model"}));
        assert_eq!(error_json(&cancelled), json!({"kind": "cancelled", "message": "cancelled"}));
        assert_eq!(error_json(&anyhow::anyhow!("disk full").context("writing the report")), json!({"kind": "failed", "message": "writing the report: disk full"}));
        let pending = ops::pending("run_start", "B1").unwrap_err();
        assert_eq!(error_json(&pending), json!({"kind": "failed", "message": "run_start: not implemented yet (package B1)"}));
        assert!(ops::is_pending(&pending) && !ops::is_pending(&cancelled));
    }
}
