//! Runs: a generation that outlives the call that started it. One run is one prompt on any
//! number of sides (the playground: one; the arena: several, in lockstep on one thread from
//! one seed, `gen::run`), streamed on the bus topic `run:<run_id>`, stoppable with what was
//! shown kept, retunable in mid-stream, and flaggable from what it holds. The ops over it
//! are in `ops::session_ops`.
//!
//! What is here is the worker and the state the terminal UI kept for its playground and
//! its arena, behind the bus:
//!
//! - **The worker.** One thread per run calls `gen::run` (or `lora_ops::run_lockstep` when
//!   a side runs under an adapter) with one `gen::Side` per side: a MoE always with an
//!   explicit top-k, a dense model with none. It holds the models and one session
//!   reservation per side while it runs and gives them back when it ends.
//! - **Shown, not sampled.** A token belongs to a run once it was published. Without
//!   pacing that is when it is sampled. With pacing each side has a lane on the bus
//!   (`run:<run_id>/<side>`), a token is queued for `max(arrival, the one before) + 1 /
//!   n64_tps`, and it is counted in the hook the bus runs when it publishes it, so a stop
//!   keeps exactly what subscribers saw. A side's `done` goes down the same lane.
//! - **Stop, retune, close** halt the worker first (its later events are ignored), then
//!   drop what is queued, then wait for the worker; nothing of the bus is called while the
//!   run's lock is held, which is what keeps the hooks free of deadlocks.
//! - **Retune** (one-sided runs) continues from what is on screen under another precision
//!   or top-k: what was sampled and not shown is dropped, a marker is appended, and a new
//!   worker primes from the prompt plus the shown tokens with the seed
//!   `(seed + generated) * 0x9E3779B97F4A7C15` and the tokens that are left.
//! - **The plan** of an arena run (`plan`): a slot left on auto follows the defaults, two
//!   auto slots of one model are told apart (a MoE by top-k, any other model by precision),
//!   and a default top-k that a model does not have falls back to the model's own.
//! - **The comparison** (`Run::state_json`): the pair table and the summary of all sides
//!   over the shown tokens.
//!
//! Nothing here is called by a front end: a run is started, read and ended through the ops,
//! and its tokens arrive on the bus. What is public is what the context needs (`RunTable`).
//!
//! A run belongs to the client of the call that started it (`bus::caller()`; a direct
//! `ops::run_op` has none and owns its runs as the client `""`). `RunTable::drop_client`
//! closes a client's runs; dropping the table, with its context, closes all of them.

use crate::bus::{self, Bus, CallFrame};
use crate::flag::{self, GenerationInput, GenerationRecord};
use crate::gen::{self, GenEvent, GenParams, Side, StopReason};
use crate::model::{Model, QuantMode};
use crate::ops::{self, bad, guard, lora_ops, Ctx, SessionHold};
use crate::registry::{Entry, Support};
use crate::sample::{SampleParams, TokenStat};
use crate::tok::{Tokenizer, Utf8Stream};
use anyhow::{anyhow, Result};
use serde_json::{json, Value};
use std::collections::{HashMap, HashSet};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard};
use std::time::{Duration, Instant};

/// The tag a flag carries when precision or top-k changed while its output was streaming:
/// the token statistics are then from more than one setting.
pub const RETUNE_TAG: &str = "live_retune";

/// What multiplies `seed + generated` for the seed of a retuned continuation.
pub const RETUNE_SEED_MUL: u64 = 0x9E3779B97F4A7C15;

// ---- what a side runs ----------------------------------------------------------------------

/// A, B, … Z, AA, AB, …: the letter of a side of an arena run.
pub(crate) fn side_label(i: usize) -> String {
    let mut n = i;
    let mut s = String::new();
    loop {
        s.insert(0, (b'A' + (n % 26) as u8) as char);
        if n < 26 {
            break;
        }
        n = n / 26 - 1;
    }
    s
}

/// `N64-QAT k=4`, `FP32`: a variant as a pane's title says it.
pub(crate) fn variant_label(quant: QuantMode, top_k: Option<usize>) -> String {
    match top_k {
        Some(k) => format!("{} k={k}", quant.label()),
        None => quant.label().to_string(),
    }
}

/// `{quant, top_k, label}`: `top_k` is the top-k a MoE runs with, null for a dense model.
pub(crate) fn variant_json(quant: QuantMode, top_k: Option<usize>) -> Value {
    json!({"quant": ops::quant_name(quant), "top_k": top_k, "label": variant_label(quant, top_k)})
}

/// `(is a MoE, experts, experts active by default)` of a model, from its config.
fn moe_of(e: &Entry) -> (bool, usize, usize) {
    e.cfg.as_ref().map(|c| (c.is_moe(), c.n_experts, c.n_experts_active)).unwrap_or((false, 0, 0))
}

/// The top-k a side runs with: the one asked for, else the model's own; none for a dense
/// model. One outside `1..=n_experts` is a usage error.
pub(crate) fn side_top_k(e: &Entry, asked: Option<usize>) -> Result<Option<usize>> {
    let (moe, n_experts, native) = moe_of(e);
    if !moe {
        return Ok(None);
    }
    match asked {
        Some(k) if k == 0 || k > n_experts => Err(bad(format!("top_k {k} outside 1..={n_experts} for {}", e.id))),
        Some(k) => Ok(Some(k)),
        None => Ok(Some(native)),
    }
}

/// One side as it was asked for.
pub(crate) struct WantedSide {
    pub(crate) model: String,
    pub(crate) variant: Option<ops::VariantArg>,
    pub(crate) adapter: Option<String>,
    pub(crate) adapter_scale: Option<f64>,
}

/// One side as it runs.
#[derive(Clone)]
pub(crate) struct SideSpec {
    pub(crate) entry: Entry,
    pub(crate) quant: QuantMode,
    /// What `gen::Side::top_k` gets: `Some` for a MoE, always.
    pub(crate) top_k: Option<usize>,
    pub(crate) adapter: Option<lora_ops::Active>,
}

/// The models of a run and the session reservation of each side: held while a worker runs,
/// dropped when the run ends.
pub(crate) struct Resources {
    models: Vec<Arc<Model>>,
    _holds: Vec<SessionHold>,
}

/// The label of a side's session reservation, as `resources` lists it.
fn hold_label(sides: usize, i: usize, id: &str) -> String {
    if sides > 1 {
        format!("arena pane {} on {id}", side_label(i))
    } else {
        format!("playground on {id}")
    }
}

fn open_once(ctx: &Ctx, wanted: &[WantedSide]) -> Result<(Vec<SideSpec>, Resources)> {
    let (mut specs, mut models, mut holds) = (Vec::new(), Vec::new(), Vec::new());
    for (i, w) in wanted.iter().enumerate() {
        let entry = ctx.resolve(&w.model)?;
        let model = ctx.load(&entry)?;
        let quant = ops::parse_quant(w.variant.as_ref().and_then(|v| v.quant.as_deref()))?;
        let top_k = side_top_k(&entry, w.variant.as_ref().and_then(|v| v.top_k))?;
        let adapter = lora_ops::activate(ctx, w.adapter.as_deref(), w.adapter_scale, &model, &entry.id)?;
        // one session per side at the model's own context length (what `gen::run`
        // allocates), asked for before anything is generated: a refusal starts nothing
        holds.push(ctx.hold_sessions(&model, 0, 1, &hold_label(wanted.len(), i, &entry.id))?);
        models.push(model);
        specs.push(SideSpec { entry, quant, top_k, adapter });
    }
    Ok((specs, Resources { models, _holds: holds }))
}

/// Loads the models of the sides and takes their session reservations, under the memory
/// guard in force on this thread. When the guard refuses, the cached models nobody holds
/// are released and it is tried once more; a refusal that remains is the caller's error.
pub(crate) fn open_sides(ctx: &Ctx, wanted: &[WantedSide]) -> Result<(Vec<SideSpec>, Resources)> {
    match open_once(ctx, wanted) {
        Err(e) if guard::refusal(&e).is_some() => {
            ctx.unload(None);
            open_once(ctx, wanted)
        }
        other => other,
    }
}

/// As `open_sides`, for sides that are resolved already (a retune of a run whose worker
/// has ended and given its models back).
fn reopen(ctx: &Ctx, specs: &[SideSpec]) -> Result<Resources> {
    let once = || -> Result<Resources> {
        let (mut models, mut holds) = (Vec::new(), Vec::new());
        for (i, s) in specs.iter().enumerate() {
            let model = ctx.load(&s.entry)?;
            holds.push(ctx.hold_sessions(&model, 0, 1, &hold_label(specs.len(), i, &s.entry.id))?);
            models.push(model);
        }
        Ok(Resources { models, _holds: holds })
    };
    match once() {
        Err(e) if guard::refusal(&e).is_some() => {
            ctx.unload(None);
            once()
        }
        other => other,
    }
}

// ---- the plan of an arena run --------------------------------------------------------------

/// One slot of the arena: a model, with precision and top-k given or left on auto.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Slot {
    pub(crate) model: String,
    /// `None`: auto (the plan's default; for a second auto slot of one model, the other).
    pub(crate) quant: Option<QuantMode>,
    /// `None`: auto (the plan's default, else the model's own).
    pub(crate) top_k: Option<usize>,
    pub(crate) adapter: Option<String>,
    pub(crate) adapter_scale: Option<f64>,
}

impl Slot {
    pub(crate) fn auto(model: &str) -> Self {
        Self { model: model.to_string(), quant: None, top_k: None, adapter: None, adapter_scale: None }
    }

    fn is_auto(&self) -> bool {
        self.quant.is_none() && self.top_k.is_none()
    }
}

/// What a slot left on auto resolves to: the strip's precision and top-k.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Defaults {
    pub(crate) quant: QuantMode,
    pub(crate) top_k: Option<usize>,
}

/// One slot resolved into a side.
pub(crate) struct PlanSide {
    pub(crate) slot: usize,
    pub(crate) entry: Entry,
    pub(crate) quant: QuantMode,
    pub(crate) top_k: Option<usize>,
    /// The slot has a setting of its own (precision or top-k).
    pub(crate) own: bool,
    /// `explicit` (the slot's own setting), `default` (the plan's defaults), `twin` (told
    /// apart from another auto slot of the same model), `fallback` (the default top-k is
    /// not one the model has: the model's own).
    pub(crate) resolved: &'static str,
}

pub(crate) struct Plan {
    pub(crate) sides: Vec<PlanSide>,
    /// Slots that cannot run: `(slot, why)`.
    pub(crate) problems: Vec<(usize, String)>,
}

/// The top-k values two or more auto slots of one MoE are given, in slot order.
const TWIN_TOP_K: [usize; 6] = [2, 4, 1, 3, 6, 8];

/// Resolves the slots of an arena into what each runs. Slots left on auto that share a
/// model are told apart, so the comparison says something: a MoE with four experts or more
/// runs k=2, k=4, …; any other model runs FP32, then N64-QAT. A slot's own top-k outside
/// `1..=n_experts` is a usage error; a default one outside it falls back to the model's
/// own, and the side says so. A slot whose model is missing or unsupported is a problem.
pub(crate) fn plan(slots: &[Slot], defaults: &Defaults, entry: &dyn Fn(&str) -> Result<Entry>) -> Result<Plan> {
    let mut out = Plan { sides: Vec::new(), problems: Vec::new() };
    for (i, s) in slots.iter().enumerate() {
        let e = match entry(&s.model) {
            Ok(e) => e,
            Err(err) => {
                out.problems.push((i, format!("{err:#}")));
                continue;
            }
        };
        if let Support::Unsupported(why) = &e.support {
            out.problems.push((i, format!("{} is unsupported: {why}", e.id)));
            continue;
        }
        if s.adapter.is_none() && s.adapter_scale.is_some() {
            out.problems.push((i, "adapter_scale needs an adapter".to_string()));
            continue;
        }
        let (moe, n_experts, native) = moe_of(&e);
        let caps = e.precision();
        let supports_fp32 = caps.as_ref().map(|c| c.supports_fp32).unwrap_or(true);
        let can_twin_quant = caps.as_ref().map(|c| c.can_compare_fp32_same_model).unwrap_or(true);

        if matches!(s.quant, Some(QuantMode::FP32)) && !supports_fp32 {
            let scheme = caps.as_ref().map(|c| c.quant_scheme.as_str()).unwrap_or("QAT");
            out.problems.push((
                i,
                format!(
                    "{} is a quantized QAT checkpoint ({scheme}) and cannot run at full FP32 precision; pair with an FP32 model to compare quantization",
                    e.id
                ),
            ));
            continue;
        }

        let mut quant = s.quant.unwrap_or(defaults.quant);
        let mut resolved = if s.is_auto() { "default" } else { "explicit" };
        if s.quant.is_none() && quant == QuantMode::FP32 && !supports_fp32 {
            quant = QuantMode::N64;
            resolved = "native";
        }
        let mut top_k = None;
        if moe {
            top_k = match (s.top_k, defaults.top_k) {
                (Some(k), _) if k == 0 || k > n_experts => return Err(bad(format!("slots[{i}]: top_k {k} outside 1..={n_experts} for {}", e.id))),
                (Some(k), _) => Some(k),
                (None, Some(k)) if k <= n_experts => Some(k),
                (None, Some(_)) => {
                    resolved = "fallback";
                    Some(native)
                }
                (None, None) => Some(native),
            };
        }
        if s.is_auto() {
            let twins = slots.iter().filter(|o| o.is_auto() && o.model == s.model).count();
            let nth = slots[..i].iter().filter(|o| o.is_auto() && o.model == s.model).count();
            if twins >= 2 {
                if moe && n_experts >= 4 {
                    let ks: Vec<usize> = TWIN_TOP_K.into_iter().filter(|k| *k <= n_experts).collect();
                    top_k = Some(ks[nth % ks.len()]);
                    resolved = "twin";
                } else if can_twin_quant {
                    quant = if nth % 2 == 0 { QuantMode::FP32 } else { QuantMode::N64 };
                    resolved = "twin";
                }
            }
        }
        out.sides.push(PlanSide { slot: i, entry: e, quant, top_k, own: !s.is_auto(), resolved });
    }
    Ok(out)
}

/// The slots an arena opens with: the models it was last run with that can still be run
/// (`last_used`), filled up to two with the first runnable models. One runnable model
/// gives two slots of it; none gives none.
pub(crate) fn default_slots(runnable: &[String], last_used: &[String]) -> Vec<Slot> {
    let mut slots: Vec<Slot> = last_used.iter().filter(|id| runnable.contains(id)).map(|id| Slot::auto(id)).collect();
    while slots.len() < 2 && !runnable.is_empty() {
        slots.push(Slot::auto(&runnable[slots.len().min(runnable.len() - 1)]));
    }
    slots
}

/// The estimate the ask-first budget of the arena goes by: twice the size of
/// `model.safetensors` (FP32 plus the dequantized QAT copy) for each distinct model that
/// is not loaded yet. Returns the total and the models counted, `(id, bytes)`.
pub(crate) fn ask_first_estimate(models: &[(String, PathBuf, bool)]) -> (u64, Vec<(String, u64)>) {
    let mut seen: HashSet<&str> = HashSet::new();
    let (mut need, mut items) = (0u64, Vec::new());
    for (id, dir, loaded) in models {
        if *loaded || !seen.insert(id.as_str()) {
            continue;
        }
        let size = std::fs::metadata(dir.join("model.safetensors")).map(|x| x.len()).unwrap_or(0);
        let bytes = size.saturating_mul(2);
        items.push((id.clone(), bytes));
        need = need.saturating_add(bytes);
    }
    (need, items)
}

// ---- a run ---------------------------------------------------------------------------------

/// A piece of streamed output.
#[derive(Clone)]
pub(crate) struct Tok {
    pub(crate) text: String,
    pub(crate) stat: TokenStat,
    /// A control special (`<|end|>`), shown faint.
    pub(crate) special: bool,
    /// Not a model token: the mark of a retune (`[N64-QAT]`, `[k=2]`).
    pub(crate) marker: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum RunState {
    /// A worker is generating, or sampled tokens are still to be shown.
    Running,
    /// Every side ended by itself and everything was shown.
    Finished,
    /// Stopped by its caller: what was shown is kept.
    Stopped,
    /// The worker failed; `error` says how.
    Failed,
}

impl RunState {
    pub(crate) fn name(self) -> &'static str {
        match self {
            RunState::Running => "running",
            RunState::Finished => "finished",
            RunState::Stopped => "stopped",
            RunState::Failed => "failed",
        }
    }
}

/// How a run samples: the arguments of `run_start`, resolved.
#[derive(Debug, Clone)]
pub(crate) struct RunParams {
    pub(crate) temperature: f32,
    pub(crate) top_p: f32,
    pub(crate) max_tokens: usize,
    pub(crate) seed: u64,
    pub(crate) stop: Vec<u32>,
    /// `eos+end` or `none`.
    pub(crate) stop_name: &'static str,
    pub(crate) chat: bool,
    pub(crate) pace: bool,
}

struct SideState {
    spec: SideSpec,
    lane: String,
    /// What was shown, in order, with the marks of retunes.
    toks: Vec<Tok>,
    /// The decoder of what was sampled (ahead of `toks` while tokens are queued).
    utf8: Utf8Stream,
    prev: Option<u32>,
    /// Tokens sampled, queued on the lane and not shown yet.
    queued: usize,
    /// This side's events go down its lane (it has been paced).
    laned: bool,
    /// The due time of the last event queued on the lane.
    last_due: Option<Duration>,
    mac_tps: f64,
    gen_seconds: f64,
    /// `(prompt tokens fed, seconds, tokens dropped from the head)`.
    prime: Option<(usize, f64, usize)>,
    done: Option<StopReason>,
    /// `good` / `bad`, or `winner`, once flagged.
    flagged: Option<&'static str>,
}

impl SideState {
    fn new(spec: SideSpec, lane: String, prompt: &[u32]) -> Self {
        Self { spec, lane, toks: Vec::new(), utf8: Utf8Stream::default(), prev: prompt.last().copied(), queued: 0, laned: false, last_due: None, mac_tps: 0.0, gen_seconds: 0.0, prime: None, done: None, flagged: None }
    }

    fn gen_count(&self) -> usize {
        self.toks.iter().filter(|t| !t.marker).count()
    }

    fn gen_ids(&self) -> Vec<u32> {
        self.toks.iter().filter(|t| !t.marker).map(|t| t.stat.id).collect()
    }

    fn shown(&self) -> Vec<&Tok> {
        self.toks.iter().filter(|t| !t.marker).collect()
    }

    /// After what was queued is dropped: the decoder goes back to the last shown token.
    fn rewind(&mut self, prompt: &[u32]) {
        self.queued = 0;
        self.last_due = None;
        self.utf8 = Utf8Stream::default();
        self.prev = self.toks.iter().rev().find(|t| !t.marker).map(|t| t.stat.id).or(prompt.last().copied());
    }

    /// The time between two tokens shown at this model's N64 speed; none for a model
    /// without one, which is never paced.
    fn gap(&self, pace: bool) -> Option<Duration> {
        match self.spec.entry.n64_tps {
            Some(tps) if pace && tps > 0.0 => Some(Duration::from_secs_f64(1.0 / tps)),
            _ => None,
        }
    }
}

struct Worker {
    cancel: Arc<AtomicBool>,
    thread: std::thread::JoinHandle<()>,
}

struct Inner {
    state: RunState,
    error: Option<String>,
    /// The prompt as fed (`chat` wraps it) and its tokens.
    prompt_text: String,
    prompt: Vec<u32>,
    /// The prompt split into `(text, is a control special)`.
    prefix: Vec<(String, bool)>,
    params: RunParams,
    retuned: bool,
    started_utc: String,
    sides: Vec<SideState>,
    flags: Vec<Value>,
    /// The worker whose events count. A stop, a retune and a close move it on, and what
    /// the worker before says afterwards is ignored.
    epoch: u64,
    worker: Option<Worker>,
    /// A worker is alive: it holds the models of the sides until it has returned.
    live: bool,
    /// What the worker holds; given back when the run ends.
    held: Option<Resources>,
    closed: bool,
}

/// One run.
pub struct Run {
    pub run_id: String,
    /// The client that started it (`bus::Caller::client`; `""` for a direct `ops::run_op`).
    pub client: String,
    /// The order the runs of a context were started in.
    seq: u64,
    topic: String,
    bus: Arc<Bus>,
    tok: Arc<Tokenizer>,
    /// One of stop, retune, close and flag at a time.
    gate: Mutex<()>,
    inner: Mutex<Inner>,
    changed: Condvar,
}

fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|p| p.into_inner())
}

/// The prompt as a pane shows it: pieces joined into runs of text and of control specials.
pub(crate) fn prefix_of(tok: &Tokenizer, ids: &[u32]) -> Vec<(String, bool)> {
    let mut out: Vec<(String, bool)> = Vec::new();
    let mut utf8 = Utf8Stream::default();
    let mut prev = None;
    for &id in ids {
        if id == tok.bos && prev.is_none() {
            prev = Some(id);
            continue;
        }
        let special = tok.is_special(id) && tok.is_control(id);
        let text = utf8.push(tok.decode_token(prev, id));
        prev = Some(id);
        match out.last_mut() {
            Some((s, sp)) if *sp == special => s.push_str(&text),
            _ => out.push((text, special)),
        }
    }
    out
}

fn prefix_json(prefix: &[(String, bool)]) -> Value {
    Value::Array(prefix.iter().map(|(text, special)| json!({"text": text, "special": special})).collect())
}

fn token_json(side: usize, index: usize, t: &Tok, gen_seconds: f64, mac_tps: f64) -> Value {
    json!({"side": side, "index": index, "id": t.stat.id, "piece": t.text, "special": t.special, "logprob": t.stat.logprob, "entropy": t.stat.entropy, "rank": t.stat.rank, "gen_seconds": gen_seconds, "mac_tps": mac_tps})
}

fn done_json(side: usize, reason: StopReason, generated: usize, gen_seconds: f64) -> Value {
    json!({"side": side, "reason": reason.label(), "generated": generated, "gen_seconds": gen_seconds})
}

/// What a retune changes, and the mark it leaves in the output.
pub(crate) struct Retuned {
    pub(crate) marker: Option<String>,
    pub(crate) continued: bool,
    pub(crate) generated: usize,
    /// Tokens that were sampled and not shown, and are gone.
    pub(crate) dropped: usize,
    pub(crate) variant: Value,
}

impl Run {
    fn publish(&self, kind: &'static str, data: Value) {
        self.bus.publish(&self.topic, kind, data);
    }

    /// The models of the sides, in order (for a result's provenance).
    pub(crate) fn entries(&self) -> Vec<Entry> {
        lock(&self.inner).sides.iter().map(|s| s.spec.entry.clone()).collect()
    }

    pub(crate) fn sides(&self) -> usize {
        lock(&self.inner).sides.len()
    }

    // ---- the worker ----

    /// One event of the worker of `epoch`. Runs on the worker's thread.
    fn on_event(self: &Arc<Self>, epoch: u64, ev: GenEvent) {
        let mut g = lock(&self.inner);
        if g.epoch != epoch {
            return;
        }
        let g = &mut *g;
        match ev {
            GenEvent::Primed { side, prompt_tokens, dropped, seconds } => {
                let Some(s) = g.sides.get_mut(side) else { return };
                s.prime = Some((prompt_tokens, seconds, dropped));
                self.publish("primed", json!({"side": side, "prompt_tokens": prompt_tokens, "dropped": dropped, "seconds": seconds, "prefix": prefix_json(&g.prefix)}));
            }
            GenEvent::Token { side, index, stat, gen_seconds } => {
                let pace = g.params.pace;
                let Some(s) = g.sides.get_mut(side) else { return };
                let special = self.tok.is_special(stat.id) && self.tok.is_control(stat.id);
                let text = s.utf8.push(self.tok.decode_token(s.prev, stat.id));
                s.prev = Some(stat.id);
                s.gen_seconds = gen_seconds;
                if gen_seconds > 0.0 {
                    s.mac_tps = (index + 1) as f64 / gen_seconds;
                }
                let t = Tok { text, stat, special, marker: false };
                let mut data = token_json(side, s.gen_count() + s.queued, &t, gen_seconds, s.mac_tps);
                let gap = s.gap(pace);
                if gap.is_none() && !s.laned {
                    s.toks.push(t);
                    // (shown as it is sampled: nothing waits behind it)
                    data["pending"] = json!(0);
                    self.publish("token", data);
                    return;
                }
                // shown one token time after it could have been started on: after the one
                // before it, or after it was sampled, whichever is later
                s.laned = true;
                let now = self.bus.clock().now();
                let due = s.last_due.map(|l| l.max(now)).unwrap_or(now) + gap.unwrap_or(Duration::ZERO);
                s.queued += 1;
                let run = Arc::downgrade(self);
                let then: bus::Then = Box::new(move |_| {
                    if let Some(run) = run.upgrade() {
                        let mut g = lock(&run.inner);
                        if let Some(s) = g.sides.get_mut(side) {
                            s.toks.push(t);
                            s.queued = s.queued.saturating_sub(1);
                        }
                    }
                });
                // (`pending`: the tokens of this side still waiting behind the pace when this
                // one is shown, which the bus counts as it publishes it)
                s.last_due = Some(self.bus.publish_at_counted(due, &s.lane, &self.topic, "token", data, "pending", Some(then)));
            }
            GenEvent::Done { side, reason, gen_seconds, .. } => {
                let Some(s) = g.sides.get_mut(side) else { return };
                s.gen_seconds = gen_seconds;
                if !s.laned {
                    s.done = Some(reason);
                    self.publish("done", done_json(side, reason, s.gen_count(), gen_seconds));
                    self.settle(g);
                    return;
                }
                // behind the tokens of the lane, or it would overtake them
                let now = self.bus.clock().now();
                let due = s.last_due.map(|l| l.max(now)).unwrap_or(now);
                let data = done_json(side, reason, s.gen_count() + s.queued, gen_seconds);
                let run = Arc::downgrade(self);
                let then: bus::Then = Box::new(move |_| {
                    if let Some(run) = run.upgrade() {
                        let mut g = lock(&run.inner);
                        let g = &mut *g;
                        if let Some(s) = g.sides.get_mut(side) {
                            s.done = Some(reason);
                        }
                        run.settle(g);
                    }
                });
                s.last_due = Some(self.bus.publish_at(due, &s.lane, &self.topic, "done", data, Some(then)));
            }
        }
    }

    /// The run has finished when every side said so, everything was shown, and its worker
    /// has returned and given the models and reservations back: a caller that reads
    /// `finished` finds the books as they were before the run.
    fn settle(&self, g: &mut Inner) {
        if g.state == RunState::Running && !g.live && g.sides.iter().all(|s| s.done.is_some()) {
            g.state = RunState::Finished;
            self.publish("state", json!({"state": g.state.name()}));
            self.changed.notify_all();
        }
    }

    /// The worker of `epoch` has returned. One that was not superseded gives the models
    /// and reservations back; one that failed ends the run.
    fn worker_ended(&self, epoch: u64, error: Option<String>) {
        let mut g = lock(&self.inner);
        if g.epoch != epoch {
            return;
        }
        let g = &mut *g;
        g.live = false;
        drop(g.held.take());
        match error {
            Some(error) => {
                for (i, s) in g.sides.iter_mut().enumerate() {
                    if s.done.is_none() && !s.laned {
                        s.done = Some(StopReason::Cancelled);
                        self.publish("done", done_json(i, StopReason::Cancelled, s.gen_count(), s.gen_seconds));
                    }
                }
                if g.state == RunState::Running {
                    g.state = RunState::Failed;
                    g.error = Some(error);
                    self.publish("state", json!({"state": g.state.name(), "error": g.error}));
                }
            }
            None => self.settle(g),
        }
        self.changed.notify_all();
    }

    /// Starts the worker of the current epoch on `prompt` (the run's own prompt, or after a
    /// retune the prompt plus what was shown) for `max_tokens` more tokens from `seed`.
    fn spawn(self: &Arc<Self>, g: &mut Inner, prompt: Vec<u32>, max_tokens: usize, seed: u64) -> Result<()> {
        // (a client that went away between the start of its run and this moment took the run with it)
        if g.closed {
            return Err(anyhow!("the run was closed before it started"));
        }
        let Some(held) = g.held.as_ref() else { return Err(anyhow!("the run holds no models")) };
        let sides: Vec<lora_ops::AdaptedSide> = g.sides.iter().zip(&held.models).map(|(s, m)| lora_ops::AdaptedSide { model: m.clone(), quant: s.spec.quant, top_k: s.spec.top_k, adapter: s.spec.adapter.clone() }).collect();
        let params = GenParams { sample: SampleParams { temperature: g.params.temperature, top_p: g.params.top_p }, max_tokens, seed, stop: g.params.stop.clone() };
        let cancel = Arc::new(AtomicBool::new(false));
        let (run, epoch, stop, frame) = (self.clone(), g.epoch, cancel.clone(), CallFrame::current());
        let thread = std::thread::Builder::new().name(format!("run {}", self.run_id)).spawn(move || {
            // the thread of a run is not the thread of the call that started it: it works
            // under that call's caller, and what it says about its work goes to the run
            let _frame = frame.as_ref().map(|f| f.on_topic(run.topic.clone()).enter());
            let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| -> Result<()> {
                if sides.iter().all(|s| s.adapter.is_none()) {
                    let plain: Vec<Side> = sides.iter().map(|s| Side { model: s.model.clone(), quant: s.quant, top_k: s.top_k }).collect();
                    gen::run(&plain, &prompt, &params, &stop, |ev| run.on_event(epoch, ev));
                    Ok(())
                } else {
                    // `gen::Side` carries no adapter: adapted sides run through the same loop in lora_ops
                    lora_ops::run_lockstep(&sides, &prompt, &params, &stop, |ev| run.on_event(epoch, ev))
                }
            }));
            let error = match outcome {
                Ok(Ok(())) => None,
                Ok(Err(e)) => Some(format!("{e:#}")),
                Err(_) => Some("the worker of the run panicked".to_string()),
            };
            drop(sides);
            run.worker_ended(epoch, error);
        })?;
        g.worker = Some(Worker { cancel, thread });
        g.live = true;
        Ok(())
    }

    /// Halts the worker (what it says from now on is ignored), drops what is queued on the
    /// lanes and waits for the worker. Nothing of the run is published after this returns
    /// but by the caller. The run's lock is not held while the bus drops and the worker is
    /// waited for: a hook of the lane and the worker both take it.
    fn quiesce(&self) {
        let (worker, lanes) = {
            let mut g = lock(&self.inner);
            g.epoch += 1;
            let worker = g.worker.take();
            if let Some(w) = &worker {
                w.cancel.store(true, Ordering::SeqCst);
            }
            (worker, g.sides.iter().map(|s| s.lane.clone()).collect::<Vec<_>>())
        };
        for lane in &lanes {
            self.bus.drop_pending(lane);
        }
        if let Some(w) = worker {
            let _ = w.thread.join();
        }
        lock(&self.inner).live = false;
    }

    /// After `quiesce`, for a run that is not continued: every side that had not ended is
    /// `stopped` with what was shown, and the models and reservations are given back. A
    /// run whose sides had all ended by themselves has finished.
    fn end_stopped(&self) {
        let mut g = lock(&self.inner);
        let g = &mut *g;
        drop(g.held.take());
        let mut cut = false;
        for (i, s) in g.sides.iter_mut().enumerate() {
            if s.done.is_none() {
                cut = true;
                s.rewind(&g.prompt);
                s.done = Some(StopReason::Cancelled);
                self.publish("done", done_json(i, StopReason::Cancelled, s.gen_count(), s.gen_seconds));
            }
        }
        if g.state == RunState::Running {
            g.state = if cut { RunState::Stopped } else { RunState::Finished };
            self.publish("state", json!({"state": g.state.name()}));
        }
        self.changed.notify_all();
    }

    /// Stops the run and keeps what was shown. Nothing happens to a run that has ended.
    pub(crate) fn stop(&self) {
        let _one = lock(&self.gate);
        if lock(&self.inner).state != RunState::Running {
            return;
        }
        self.quiesce();
        self.end_stopped();
    }

    /// Stops the run if it runs, says `closed` on its topic and gives everything back. The
    /// table forgets it (`RunTable::close`).
    pub(crate) fn close(&self) {
        let _one = lock(&self.gate);
        if lock(&self.inner).closed {
            return;
        }
        self.quiesce();
        self.end_stopped();
        lock(&self.inner).closed = true;
        self.publish("closed", json!({}));
    }

    /// Switches pacing on or off for what follows; switched off, what is queued is shown
    /// at once. Returns whether anything changed.
    pub(crate) fn set_pace(&self, pace: bool) -> bool {
        let _one = lock(&self.gate);
        let lanes: Vec<String> = {
            let mut g = lock(&self.inner);
            if g.params.pace == pace {
                return false;
            }
            g.params.pace = pace;
            if pace {
                return true;
            }
            let now = self.bus.clock().now();
            g.sides.iter_mut().filter(|s| s.laned).map(|s| {
                s.last_due = Some(now);
                s.lane.clone()
            }).collect()
        };
        for lane in &lanes {
            self.bus.repace(lane, Duration::ZERO);
        }
        true
    }

    /// Continues a one-sided run under another precision or top-k from what is on screen:
    /// tokens sampled and not shown are dropped (they were made under the old setting), a
    /// marker is appended, and a new worker primes from the prompt plus the shown tokens,
    /// since the cached keys and values were built by the old weights or routing. `quant`
    /// and `top_k` left out stay as the run has them. A run that has ended, and a variant
    /// that is the run's own, change nothing.
    pub(crate) fn retune(self: &Arc<Self>, ctx: &Ctx, quant: Option<QuantMode>, top_k: Option<usize>) -> Result<Retuned> {
        let _one = lock(&self.gate);
        let (spec, running, released) = {
            let g = lock(&self.inner);
            if g.sides.len() != 1 {
                return Err(bad(format!("run_retune: variant changes a one-sided run, and {} has {} sides", self.run_id, g.sides.len())));
            }
            (g.sides[0].spec.clone(), g.state == RunState::Running, g.held.is_none())
        };
        let new_quant = quant.unwrap_or(spec.quant);
        let new_k = match top_k {
            Some(k) => side_top_k(&spec.entry, Some(k))?,
            None => spec.top_k,
        };
        let variant = variant_json(new_quant, new_k);
        if !running || (new_quant == spec.quant && new_k == spec.top_k) {
            let g = lock(&self.inner);
            return Ok(Retuned { marker: None, continued: false, generated: g.sides[0].gen_count(), dropped: 0, variant: variant_json(g.sides[0].spec.quant, g.sides[0].spec.top_k) });
        }
        let marker = match (new_quant != spec.quant, new_k != spec.top_k) {
            (true, true) => format!("[{}]", variant_label(new_quant, new_k)),
            (false, true) => format!("[k={}]", new_k.unwrap_or(0)),
            _ => format!("[{}]", new_quant.label()),
        };
        // a worker that has ended gave its models back (a paced run still showing what it
        // sampled): they are asked for again before anything is dropped, so a refusal of the
        // memory guard leaves the run as it was
        let mut fresh = if released { Some(reopen(ctx, std::slice::from_ref(&spec))?) } else { None };
        self.quiesce();
        let need = {
            let g = lock(&self.inner);
            g.state == RunState::Running && g.sides[0].done.is_none() && g.held.is_none() && fresh.is_none()
        };
        if need {
            // (the worker ended by itself between the two looks)
            match reopen(ctx, std::slice::from_ref(&spec)) {
                Ok(r) => fresh = Some(r),
                Err(e) => {
                    self.end_stopped();
                    return Err(e);
                }
            }
        }
        let mut g = lock(&self.inner);
        let g = &mut *g;
        if g.state != RunState::Running || g.sides[0].done.is_some() {
            // it ended by itself before the retune reached it
            drop(g.held.take());
            self.settle(g);
            self.changed.notify_all();
            return Ok(Retuned { marker: None, continued: false, generated: g.sides[0].gen_count(), dropped: 0, variant: variant_json(g.sides[0].spec.quant, g.sides[0].spec.top_k) });
        }
        if g.held.is_none() {
            g.held = fresh.take();
        }
        let s = &mut g.sides[0];
        let dropped = s.queued;
        s.rewind(&g.prompt);
        let generated = s.gen_count();
        let remaining = g.params.max_tokens.saturating_sub(generated);
        let mut context = g.prompt.clone();
        context.extend(s.gen_ids());
        s.toks.push(Tok { text: marker.clone(), stat: TokenStat::default(), special: true, marker: true });
        s.spec.quant = new_quant;
        s.spec.top_k = new_k;
        s.flagged = None;
        s.done = None;
        g.retuned = true;
        self.publish("marker", json!({"side": 0, "text": marker, "variant": variant}));
        if remaining == 0 {
            let s = &mut g.sides[0];
            s.done = Some(StopReason::MaxTokens);
            self.publish("done", done_json(0, StopReason::MaxTokens, generated, s.gen_seconds));
            drop(g.held.take());
            self.settle(g);
            self.changed.notify_all();
            return Ok(Retuned { marker: Some(marker), continued: false, generated, dropped, variant });
        }
        let seed = g.params.seed.wrapping_add(generated as u64).wrapping_mul(RETUNE_SEED_MUL);
        if let Err(e) = self.spawn(g, context, remaining, seed) {
            let s = &mut g.sides[0];
            s.done = Some(StopReason::Cancelled);
            self.publish("done", done_json(0, StopReason::Cancelled, generated, s.gen_seconds));
            g.state = RunState::Failed;
            g.error = Some(format!("{e:#}"));
            self.publish("state", json!({"state": g.state.name(), "error": g.error}));
            drop(g.held.take());
            self.changed.notify_all();
            return Err(e);
        }
        Ok(Retuned { marker: Some(marker), continued: true, generated, dropped, variant })
    }

    /// Blocks until the run has ended or `wait` has passed, or `cancelled` says to give up.
    pub(crate) fn wait(&self, wait: Duration, cancelled: &dyn Fn() -> bool) {
        let deadline = Instant::now() + wait;
        let mut g = lock(&self.inner);
        while g.state == RunState::Running && !cancelled() {
            let now = Instant::now();
            if now >= deadline {
                break;
            }
            g = self.changed.wait_timeout(g, (deadline - now).min(Duration::from_millis(50))).unwrap_or_else(|p| p.into_inner()).0;
        }
    }

    // ---- reading ----

    /// One line of `run_state {}`: the run without its text.
    pub(crate) fn summary_json(&self) -> Value {
        let g = lock(&self.inner);
        let sides: Vec<Value> = g.sides.iter().enumerate().map(|(i, s)| json!({"side": i, "model_id": s.spec.entry.id, "variant": variant_json(s.spec.quant, s.spec.top_k)})).collect();
        json!({"run_id": self.run_id, "state": g.state.name(), "sides": sides, "started_utc": g.started_utc})
    }

    /// What `run_start` answers.
    pub(crate) fn started_json(&self) -> Value {
        let g = lock(&self.inner);
        let sides: Vec<Value> = g.sides.iter().enumerate().map(|(i, s)| json!({"side": i, "model_id": s.spec.entry.id, "variant": variant_json(s.spec.quant, s.spec.top_k), "n64_tps": s.spec.entry.n64_tps})).collect();
        json!({"run_id": self.run_id, "state": RunState::Running.name(), "seed": g.params.seed, "prompt": g.prompt_text, "prompt_tokens": g.prompt.len(), "sides": sides})
    }

    /// The truth about the run: what every side has shown, with the comparison of the
    /// sides `pair` names when one is asked for. A side that is out of range is a usage
    /// error.
    pub(crate) fn state_json(&self, tokens: bool, pair: Option<(usize, usize)>) -> Result<Value> {
        let g = lock(&self.inner);
        let sides: Vec<Value> = g
            .sides
            .iter()
            .enumerate()
            .map(|(i, s)| {
                let mut v = json!({
                    "side": i,
                    "model_id": s.spec.entry.id,
                    "variant": variant_json(s.spec.quant, s.spec.top_k),
                    "prefix": prefix_json(&g.prefix),
                    "text": s.toks.iter().filter(|t| !t.marker).map(|t| t.text.as_str()).collect::<String>(),
                    "generated": s.gen_count(),
                    "pending": s.queued,
                    "mac_tps": s.mac_tps,
                    "n64_tps": s.spec.entry.n64_tps,
                    "prime": s.prime.map(|(prompt_tokens, seconds, dropped)| json!({"prompt_tokens": prompt_tokens, "dropped": dropped, "ms": seconds * 1e3})),
                });
                if tokens {
                    v["tokens"] = Value::Array(s.toks.iter().map(|t| if t.marker { json!({"marker": t.text}) } else { json!({"id": t.stat.id, "piece": t.text, "special": t.special, "logprob": t.stat.logprob, "entropy": t.stat.entropy, "rank": t.stat.rank}) }).collect());
                }
                if let Some(reason) = s.done {
                    v["stop_reason"] = json!(reason.label());
                }
                if let Some(flagged) = s.flagged {
                    v["flagged"] = json!(flagged);
                }
                if let Some(a) = &s.spec.adapter {
                    v["adapter"] = a.json();
                }
                v
            })
            .collect();
        let p = &g.params;
        let mut out = json!({
            "run_id": self.run_id,
            "state": g.state.name(),
            "seed": p.seed,
            "prompt": g.prompt_text,
            "params": {"temperature": p.temperature, "top_p": p.top_p, "max_tokens": p.max_tokens, "stop": p.stop_name, "chat": p.chat, "pace": p.pace},
            "retuned": g.retuned,
            "started_utc": g.started_utc,
            "sides": sides,
            "flags": g.flags,
        });
        if let Some(error) = &g.error {
            out["error"] = json!(error);
        }
        if let Some((a, b)) = pair {
            let n = g.sides.len();
            if a >= n || b >= n {
                return Err(bad(format!("compare: the run has {n} side{} (0..{n}), not a side {}", if n == 1 { "" } else { "s" }, a.max(b))));
            }
            out["compare"] = compare_json(&g.sides, a, b);
        }
        Ok(out)
    }

    // ---- flags ----

    /// The record of what side `i` generated: the prompt, every shown token with its
    /// statistics, how it was run and how it ended.
    fn generation(&self, ctx: &Ctx, g: &Inner, i: usize) -> Result<GenerationRecord> {
        let s = g.sides.get(i).ok_or_else(|| bad(format!("the run has no side {i}")))?;
        let reason = match s.done {
            Some(r) if g.state != RunState::Running && s.queued == 0 => r,
            _ => return Err(anyhow!("the generation is still running: wait for it or stop it first")),
        };
        let stats: Vec<TokenStat> = s.toks.iter().filter(|t| !t.marker).map(|t| t.stat).collect();
        let stop = match reason {
            StopReason::StopToken => stats.last().filter(|t| g.params.stop.contains(&t.id)).map(|t| format!("token:{}", t.id)).unwrap_or_else(|| "stop_token".into()),
            StopReason::MaxTokens => "max_tokens".into(),
            StopReason::ContextFull => "context_full".into(),
            StopReason::Cancelled => "cancelled".into(),
        };
        Ok(flag::generation_record(
            &ctx.tok,
            &GenerationInput {
                model: ops::flag_ops::model_ref(ctx, &s.spec.entry),
                // the output is the adapter's as much as the model's: the record says so
                adapter: s.spec.adapter.as_ref().map(|a| a.run()).as_ref(),
                quant: s.spec.quant.label(),
                top_k: s.spec.top_k,
                temperature: g.params.temperature,
                top_p: g.params.top_p,
                max_new: g.params.max_tokens,
                seed: g.params.seed,
                prompt_ids: &g.prompt,
                tokens: &stats,
                stop_ids: &g.params.stop,
                stop: Some(stop),
                tok_per_s: s.mac_tps,
            },
        ))
    }

    /// Flags one side good or bad and appends the record to the ledger. A run that was
    /// retuned carries the tag `live_retune`.
    pub(crate) fn flag_side(&self, ctx: &Ctx, side: usize, mut verdict: flag::Verdict, ledger: &std::path::Path) -> Result<flag::FlagReceipt> {
        let _one = lock(&self.gate);
        let (generation, retuned) = {
            let g = lock(&self.inner);
            (self.generation(ctx, &g, side)?, g.retuned)
        };
        if retuned {
            verdict.tags.push(RETUNE_TAG.into());
        }
        let label = verdict.label.label();
        let receipt = flag::flag_generation_to(ledger, &flag::GenerationFlagRequest { generation, verdict, source: ctx.origin().to_string() }).map_err(|e| anyhow!("flag not written: {e}"))?;
        let mut g = lock(&self.inner);
        g.sides[side].flagged = Some(label);
        g.flags.push(json!({"side": side, "label": label, "flag_id": receipt.flag.id}));
        self.publish("flag", json!({"side": side, "label": label, "flag_ids": [receipt.flag.id]}));
        Ok(receipt)
    }

    /// Records that side `winner` was picked: one preference against each other side.
    pub(crate) fn flag_winner(&self, ctx: &Ctx, winner: usize, tags: Vec<String>, note: Option<String>, ledger: &std::path::Path) -> Result<flag::FlagReceipt> {
        let _one = lock(&self.gate);
        let slots = {
            let g = lock(&self.inner);
            let n = g.sides.len();
            if n < 2 {
                return Err(bad("run_flag: a winner needs at least two sides"));
            }
            if winner >= n {
                return Err(bad(format!("run_flag: winner {winner} is not one of the {n} sides")));
            }
            (0..n).map(|i| self.generation(ctx, &g, i)).collect::<Result<Vec<_>>>()?
        };
        let receipt = flag::flag_arena_to(ledger, &flag::ArenaFlagRequest { slots, winner, tags, note, source: ctx.origin().to_string() }).map_err(|e| anyhow!("flag not written: {e}"))?;
        let mut g = lock(&self.inner);
        for (i, s) in g.sides.iter_mut().enumerate() {
            s.flagged = (i == winner).then_some("winner");
        }
        g.flags.push(json!({"winner": winner, "flag_id": receipt.flag.id}));
        self.publish("flag", json!({"winner": winner, "flag_ids": [receipt.flag.id]}));
        Ok(receipt)
    }
}

/// The comparison of the sides of a run over what each has shown: the pair table of sides
/// `a` and `b` token by token, the summary of every side, and for every two sides the
/// share of positions, over their common length, where they emitted the same token (null
/// while either has nothing).
fn compare_json(sides: &[SideState], a: usize, b: usize) -> Value {
    let toks: Vec<Vec<&Tok>> = sides.iter().map(|s| s.shown()).collect();
    let summary: Vec<Value> = sides
        .iter()
        .enumerate()
        .map(|(i, s)| {
            let t = &toks[i];
            let len = t.len().max(1) as f64;
            let lp = t.iter().map(|x| x.stat.logprob as f64).sum::<f64>() / len;
            let h = t.iter().map(|x| x.stat.entropy as f64).sum::<f64>() / len;
            let common = t.len().min(toks[0].len());
            json!({
                "side": i,
                "n": t.len(),
                "mean_logprob": lp,
                "ppl": (-lp).exp(),
                "mean_entropy": h,
                "mac_tps": s.mac_tps,
                "n64_tps": s.spec.entry.n64_tps,
                "differs_at": (0..common).find(|&x| t[x].stat.id != toks[0][x].stat.id),
            })
        })
        .collect();
    let agreement: Vec<Vec<Option<f64>>> = (0..sides.len())
        .map(|i| {
            (0..sides.len())
                .map(|j| {
                    let common = toks[i].len().min(toks[j].len());
                    (common > 0).then(|| (0..common).filter(|&x| toks[i][x].stat.id == toks[j][x].stat.id).count() as f64 / common as f64)
                })
                .collect()
        })
        .collect();
    let (ta, tb) = (&toks[a], &toks[b]);
    let cell = |t: &Tok| json!({"id": t.stat.id, "piece": t.text, "special": t.special, "logprob": t.stat.logprob, "entropy": t.stat.entropy});
    let rows: Vec<Value> = (0..ta.len().max(tb.len()))
        .map(|i| {
            let mut row = json!({"index": i});
            if let Some(t) = ta.get(i) {
                row["a"] = cell(t);
            }
            if let Some(t) = tb.get(i) {
                row["b"] = cell(t);
            }
            if let (Some(x), Some(y)) = (ta.get(i), tb.get(i)) {
                row["delta"] = json!(y.stat.logprob - x.stat.logprob);
            }
            row
        })
        .collect();
    let common = ta.len().min(tb.len());
    let pair = json!({
        "a": a,
        "b": b,
        "common": common,
        "same_tokens": (0..common).filter(|&i| ta[i].stat.id == tb[i].stat.id).count(),
        "first_difference": (0..common).find(|&i| ta[i].stat.id != tb[i].stat.id),
        "rows": rows,
    });
    json!({"pair": pair, "summary": summary, "agreement": agreement})
}

// ---- the runs of a context -----------------------------------------------------------------

/// The runs of a context, by id. A field of `Ctx` (`ctx.runs`).
#[derive(Default)]
pub struct RunTable {
    runs: Mutex<HashMap<String, Arc<Run>>>,
    next: AtomicU64,
}

impl RunTable {
    /// How many runs the table holds (running or kept after they ended).
    pub fn len(&self) -> usize {
        lock(&self.runs).len()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// The runs of one client, oldest first: what `run_state {}` lists.
    pub fn of_client(&self, client: &str) -> Vec<Arc<Run>> {
        let mut runs: Vec<Arc<Run>> = lock(&self.runs).values().filter(|r| r.client == client).cloned().collect();
        runs.sort_by_key(|r| r.seq);
        runs
    }

    pub(crate) fn get(&self, run_id: &str) -> Option<Arc<Run>> {
        lock(&self.runs).get(run_id).cloned()
    }

    /// The run with this id; an id the table does not hold is an error saying so.
    pub(crate) fn find(&self, run_id: &str) -> Result<Arc<Run>> {
        self.get(run_id).ok_or_else(|| anyhow!("no run {run_id:?} (it was closed, or never started)"))
    }

    /// Starts a run for `client` on sides that are loaded and reserved (`open_sides`): it
    /// is in the table, `state {state: "running"}` is on its topic and its worker is going
    /// when this returns.
    pub(crate) fn start(&self, ctx: &Ctx, client: &str, specs: Vec<SideSpec>, held: Resources, prompt_text: String, params: RunParams) -> Result<Arc<Run>> {
        let seq = self.next.fetch_add(1, Ordering::Relaxed) + 1;
        // `run-<counter>-<4 hex>`
        let run_id = format!("run-{seq}-{:04x}", ops::draw_seed() & 0xffff);
        let prompt = ctx.tok.encode(&prompt_text, true, false);
        let sides: Vec<SideState> = specs.into_iter().enumerate().map(|(i, spec)| SideState::new(spec, format!("{}/{i}", bus::run_topic(&run_id)), &prompt)).collect();
        let (max_tokens, seed) = (params.max_tokens, params.seed);
        let inner = Inner {
            state: RunState::Running,
            error: None,
            prefix: prefix_of(&ctx.tok, &prompt),
            prompt_text,
            prompt: prompt.clone(),
            params,
            retuned: false,
            started_utc: crate::eval::utc_now().0,
            sides,
            flags: Vec::new(),
            epoch: 1,
            worker: None,
            live: false,
            held: Some(held),
            closed: false,
        };
        let run = Arc::new(Run { topic: bus::run_topic(&run_id), run_id: run_id.clone(), client: client.to_string(), seq, bus: ctx.bus.clone(), tok: ctx.tok.clone(), gate: Mutex::new(()), inner: Mutex::new(inner), changed: Condvar::new() });
        lock(&self.runs).insert(run_id.clone(), run.clone());
        run.publish("state", json!({"state": RunState::Running.name()}));
        let spawned = {
            let mut g = lock(&run.inner);
            run.spawn(&mut g, prompt, max_tokens, seed)
        };
        if let Err(e) = spawned {
            lock(&self.runs).remove(&run_id);
            run.close();
            return Err(e);
        }
        Ok(run)
    }

    /// Closes a run and forgets it. False when the table does not hold it.
    pub(crate) fn close(&self, run_id: &str) -> bool {
        let run = lock(&self.runs).remove(run_id);
        match run {
            Some(run) => {
                run.close();
                true
            }
            None => false,
        }
    }

    /// Closes every run of a client that went away (`Ctx::drop_client`): stops the worker,
    /// drops what is not yet shown, publishes `closed` on each run's topic and gives the
    /// models and reservations back.
    pub fn drop_client(&self, _ctx: &Ctx, client: &str) {
        let gone: Vec<Arc<Run>> = {
            let mut runs = lock(&self.runs);
            let ids: Vec<String> = runs.values().filter(|r| r.client == client).map(|r| r.run_id.clone()).collect();
            ids.iter().filter_map(|id| runs.remove(id)).collect()
        };
        for run in gone {
            run.close();
        }
    }

    /// Closes every run: the context is shutting down. Returns how many there were. When
    /// this returns no worker of a run is alive and no reservation of a run is held.
    pub fn shutdown(&self) -> usize {
        let all: Vec<Arc<Run>> = lock(&self.runs).drain().map(|(_, r)| r).collect();
        for run in &all {
            run.close();
        }
        all.len()
    }
}

impl Drop for RunTable {
    /// A context that goes takes its runs with it: no worker outlives it.
    fn drop(&mut self) {
        self.shutdown();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn entry(id: &str, moe: Option<(usize, usize)>) -> Entry {
        let (n_experts, active) = moe.unwrap_or((0, 0));
        let cfg: crate::config::ModelConfig = serde_json::from_value(json!({"arch_type": if moe.is_some() { "rdram-moe" } else { "gqa" }, "dim": 8, "n_layers": 1, "n_heads": 1, "n_kv_heads": 1, "vocab_size": 16, "n_experts": n_experts, "n_experts_active": active})).unwrap();
        Entry { id: id.into(), dir: PathBuf::from(id), display_name: id.into(), family: String::new(), stage: String::new(), n64_tps: None, rdram_mb: None, val_ce: None, plain_lain_ce: None, notes: String::new(), params: None, fp_counterpart: None, target_label: None, memory_unit: None, cfg: Some(cfg), support: Support::Ok }
    }

    #[test]
    fn qat_only_models_refuse_explicit_fp32_and_never_fabricate_fp32_twins() {
        let mut qat_entry = entry("qat-dense", None);
        qat_entry.cfg.as_mut().unwrap().qat_q4 = true;
        qat_entry.cfg.as_mut().unwrap().ternary_scalefree = true;
        let find = |id: &str| match id {
            "qat-dense" => Ok(qat_entry.clone()),
            _ => anyhow::bail!("missing"),
        };

        // Explicit FP32 on a QAT-only model is rejected as a plan problem
        let p_bad = plan(&[Slot { quant: Some(QuantMode::FP32), ..Slot::auto("qat-dense") }], &Defaults { quant: QuantMode::N64, top_k: None }, &find).unwrap();
        assert!(p_bad.sides.is_empty());
        assert_eq!(p_bad.problems.len(), 1);
        assert!(p_bad.problems[0].1.contains("cannot run at full FP32 precision"));

        // Auto slots clamp FP32 default to native N64 and never fabricate a bogus FP32 twin
        let p_auto = plan(&[Slot::auto("qat-dense"), Slot::auto("qat-dense")], &Defaults { quant: QuantMode::FP32, top_k: None }, &find).unwrap();
        assert!(p_auto.problems.is_empty());
        assert_eq!(p_auto.sides.len(), 2);
        assert!(p_auto.sides.iter().all(|s| s.quant == QuantMode::N64));
        assert!(p_auto.sides.iter().all(|s| s.resolved == "native"));
    }

    #[test]
    fn sides_are_lettered_like_spreadsheet_columns() {
        assert_eq!([0, 1, 25, 26, 27, 52].map(side_label), ["A", "B", "Z", "AA", "AB", "BA"]);
    }

    #[test]
    fn default_slots_fill_up_to_two() {
        let ids = |s: Vec<Slot>| s.into_iter().map(|s| s.model).collect::<Vec<_>>();
        let runnable = vec!["a".to_string(), "b".to_string(), "c".to_string()];
        assert_eq!(ids(default_slots(&runnable, &[])), ["a", "b"]);
        assert_eq!(ids(default_slots(&runnable[..1], &[])), ["a", "a"]);
        assert!(default_slots(&[], &["a".to_string()]).is_empty());
        assert_eq!(ids(default_slots(&runnable, &["c".to_string(), "gone".to_string()])), ["c", "b"]);
        assert_eq!(ids(default_slots(&runnable, &["c".to_string(), "a".to_string(), "b".to_string()])), ["c", "a", "b"]);
    }

    #[test]
    fn the_ask_first_estimate_counts_a_model_once_and_not_a_loaded_one() {
        let dir = std::env::temp_dir().join(format!("tachibana-runs-unit-{}", std::process::id()));
        for (name, bytes) in [("a", 100usize), ("b", 30)] {
            std::fs::create_dir_all(dir.join(name)).unwrap();
            std::fs::write(dir.join(name).join("model.safetensors"), vec![0u8; bytes]).unwrap();
        }
        let m = |id: &str, loaded: bool| (id.to_string(), dir.join(id), loaded);
        assert_eq!(ask_first_estimate(&[m("a", false), m("a", false), m("b", false)]), (260, vec![("a".to_string(), 200), ("b".to_string(), 60)]));
        assert_eq!(ask_first_estimate(&[m("a", true), m("b", false), m("gone", false)]), (60, vec![("b".to_string(), 60), ("gone".to_string(), 0)]));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn the_plan_follows_the_defaults_and_tells_twins_apart() {
        let find = |id: &str| -> Result<Entry> {
            match id {
                "dense" => Ok(entry("dense", None)),
                "moe" => Ok(entry("moe", Some((4, 2)))),
                "small" => Ok(entry("small", Some((2, 1)))),
                other => Err(bad(format!("no model {other:?}"))),
            }
        };
        let d = Defaults { quant: QuantMode::N64, top_k: None };
        let got = |p: &Plan| p.sides.iter().map(|s| (variant_label(s.quant, s.top_k), s.own, s.resolved)).collect::<Vec<_>>();
        // auto follows the defaults; a MoE runs its own top-k
        let p = plan(&[Slot::auto("dense"), Slot::auto("moe")], &d, &find).unwrap();
        assert_eq!(got(&p), [("N64-QAT".to_string(), false, "default"), ("N64-QAT k=2".to_string(), false, "default")]);
        // twins: a MoE of four experts by top-k, anything else by precision
        let p = plan(&[Slot::auto("moe"), Slot::auto("moe"), Slot::auto("moe"), Slot::auto("dense"), Slot::auto("dense"), Slot::auto("small"), Slot::auto("small")], &d, &find).unwrap();
        assert_eq!(got(&p).iter().map(|x| x.0.as_str()).collect::<Vec<_>>(), ["N64-QAT k=2", "N64-QAT k=4", "N64-QAT k=1", "FP32", "N64-QAT", "FP32 k=1", "N64-QAT k=1"]);
        assert!(p.sides.iter().all(|s| s.resolved == "twin" && !s.own));
        // a slot with a setting of its own is not a twin
        let own = Slot { quant: Some(QuantMode::FP32), ..Slot::auto("moe") };
        let p = plan(&[own, Slot::auto("moe")], &Defaults { quant: QuantMode::N64, top_k: Some(4) }, &find).unwrap();
        assert_eq!(got(&p), [("FP32 k=4".to_string(), true, "explicit"), ("N64-QAT k=4".to_string(), false, "default")]);
        // a default top-k a model does not have falls back to the model's own; the slot's own is a usage error
        let p = plan(&[Slot::auto("small"), Slot::auto("dense")], &Defaults { quant: QuantMode::FP32, top_k: Some(4) }, &find).unwrap();
        assert_eq!(got(&p), [("FP32 k=1".to_string(), false, "fallback"), ("FP32".to_string(), false, "default")]);
        let e = plan(&[Slot { top_k: Some(9), ..Slot::auto("moe") }], &d, &find).err().unwrap();
        assert!(ops::is_bad_args(&e) && format!("{e}").contains("top_k 9 outside 1..=4"), "{e}");
        // a missing model is a problem of its slot, and the others are still resolved
        let p = plan(&[Slot::auto("nope"), Slot::auto("dense")], &d, &find).unwrap();
        assert_eq!((p.problems.len(), p.problems[0].0, p.sides.len(), p.sides[0].slot), (1, 0, 1, 1));
    }
}
