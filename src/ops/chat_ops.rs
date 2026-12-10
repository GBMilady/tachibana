//! Chat: the `chat_script` job and the interactive session ops `chat_open`, `chat_send`,
//! `chat_state`, `chat_edit`, `chat_close`. A session may run under a Cart-LoRA adapter
//! (`chat_open {adapter}`, `chat_edit {op: "set_adapter"}`); every turn it generates then
//! says so, with whether the reference checked such a run.
//!
//! **A reply is streamed.** A generated turn (`chat_send`, `chat_edit {op: "regenerate"}`)
//! publishes on the session's topic of the bus, `chat:<session_id>`:
//!
//! | Kind | Data | When |
//! |---|---|---|
//! | `changed` | `{what: "turn", turn, open?, raw?, visible?}` | a turn was added (`open`: its reply is being generated, and starts as `raw` / `visible`: the prefill, if any) |
//! | `prime` | `{done, total, reused}` | every 32 prompt positions computed |
//! | `primed` | `{reused, fed, seconds}` | the prompt is in the KV cache |
//! | `token` | `{index, id, piece, special, logprob, entropy, rank, gen_seconds, mac_tps}` | a token of the reply is shown; `piece` is what it adds to the raw reply |
//! | `text` | `{index, visible, tags, queued, mood?, changed?}` | right behind its `token`: what showing it did (the visible text it added once its tags ran; `changed`: memory, bond or mood moved), and how many tokens are still `queued` behind the pace now (0 for an unpaced reply). It is here and not in `token` because a paced `token` is written when it is sampled, and `text` when it is shown |
//! | `shift` | `{shifts}` | the rolling window dropped positions |
//! | `done` | `{turn, stop, generated, ctx_used, gen_seconds, shifts, visible, raw}` | the turn is closed (`visible`, `raw`: what closing it added) |
//! | `changed` | `{what}` | an edit (`what` is the edit op), a flag (`flag`), a close (`close`) |
//!
//! `turn` is the turn's position in the log, from 0, as `chat_flag` takes it. The reply of
//! an open turn is what its opening `changed` carries, then the `piece` of every `token`
//! (raw) and the `visible` of every `text`, then what `done` adds to each.
//!
//! **Shown, not sampled.** A token belongs to the reply once it was published: then it
//! joins the transcript and its tags run (`Conversation::reveal`). Without pacing that is
//! when it is sampled. With pacing (`chat_send {pace}`, `set_sampling {pace}`) tokens queue
//! on the session's lane of the bus and are shown at the model's N64 speed, by the chat
//! view's rule: one token per `1 / n64_tps`, the first no sooner than that after the turn
//! began, a token that arrives late at once, and a stop token, which is not shown, taking
//! its turn before `done`. A cancel of the call drops what is queued: those tokens were
//! never shown and their tags never run; the turn closes as `stopped` with what was shown.
//!
//! **Who waits for a reply in flight.** A session has a turn gate (the lock of its KV
//! cache). A turn holds it from beginning to end, and so does every op that takes the
//! conversation as a whole: another `chat_send`, `chat_flag`, `chat_save`, and the edits of
//! `IDLE_EDITS`. They wait for the reply. `chat_state` and the other edits (identity, bond,
//! mood, memories, episodes, tools, the configuration, sampling) lock the session for a
//! moment only and act during a reply, as the State panel of the chat view does. Nothing
//! of the bus that waits for a delivery is called with the session locked: the hook that
//! shows a paced token takes the session from the delivering thread.

use super::{args, bad, draw_seed, guard, lora_ops, resolve_variant, variant_json, variant_schema, Cancelled, Ctx, JobCtl, SessionHold, VariantArg};
use crate::agent::{Kind, FLAG_LOCKED, FLAG_MODEL, FLAG_PINNED, MAX_ENTRIES, MAX_EPISODES, MOODS};
use crate::bus::{self, Bus};
use crate::chat::{self, CardMode, ChatConfig, ChatEvent, Conversation, History, KvMode, KvState, RunParams, Stop, StopMode, Turn, N_SPECIALS, STREAM_SHIFT_STRIDE, STREAM_SINK_TOKENS};
use crate::flag::{self, ChatFlagRequest, FlagRecord, Label, Scope, Verdict};
use crate::model::{Model, QuantMode};
use crate::registry::{self, Entry};
use crate::resources::SessionScope;
use crate::sample::{SampleParams, TokenStat};
use crate::tok::{Tokenizer, Utf8Stream};
use anyhow::{anyhow, Context, Result};
use serde::Deserialize;
use serde_json::{json, Value};
use std::collections::HashMap;
use std::hash::{Hash, Hasher};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};
use std::time::Duration;


// ---- config as JSON ----------------------------------------------------------------------

pub fn history_name(h: History) -> String {
    match h {
        History::Fit => "fit".into(),
        History::All => "all".into(),
        History::Turns(n) => n.to_string(),
    }
}

pub fn parse_history(s: &str) -> Result<History> {
    match s {
        "fit" => Ok(History::Fit),
        "all" => Ok(History::All),
        n => Ok(History::Turns(n.parse().map_err(|_| bad("history: a number, \"fit\" or \"all\""))?)),
    }
}

/// A `ChatConfig` as JSON; `apply_config` accepts the same names.
pub fn config_json(c: &ChatConfig) -> Value {
    json!({
        "ctx_cap": c.ctx_cap,
        "kv_mode": c.kv_mode.label(),
        "history": history_name(c.history),
        "reply_cap": c.reply_cap,
        "reply_budget": c.reply_budget(),
        "stop": c.stop.label(),
        "card": c.card.label(),
        "episodes": c.episodes,
        "heuristics": c.heuristics,
        "exec_tags": c.exec_tags,
        "sim_tools": c.sim_tools,
        "auto_episode": c.auto_episode,
        "system": c.system,
        "prefill": c.prefill,
    })
}

pub fn config_schema() -> Value {
    config_schema_for("Chat settings; every field optional. Defaults: ctx_cap = the model's seq_len, kv_mode stream, history fit, reply_cap 128, stop eos+end, card verbose, everything else on, no system text, no prefill.")
}

/// The chat config object, described as `description` says (the fields are the same).
fn config_schema_for(description: &str) -> Value {
    json!({
        "type": "object",
        "description": description,
        "properties": {
            "ctx_cap": {"type": "integer", "minimum": 64, "maximum": 65536, "description": "Context cap in tokens. Above the model's seq_len is a what-if the N64 runtime cannot run."},
            "kv_mode": {"type": "string", "enum": ["reset", "prefix", "stream"], "description": "How the KV cache is kept between turns: reset (refill every turn), prefix (reuse the common prefix), stream (keep feeding, folding when full)."},
            "history": {"description": "Past turns in the prompt: \"fit\", \"all\" (stream folds; cuts the card) or a number.", "type": ["string", "integer"]},
            "reply_cap": {"type": "integer", "minimum": 1, "description": "New tokens at most per reply."},
            "stop": {"type": "string", "enum": ["eos", "eos+end", "eos+end+roles"], "description": "Tokens that end a reply."},
            "card": {"type": "string", "enum": ["verbose", "compact", "off"], "description": "Memory card placed in the system turn."},
            "episodes": {"type": "boolean", "description": "Include |E: episode recall in the card."},
            "heuristics": {"type": "boolean", "description": "Path A: extract name / likes / notes from user turns."},
            "exec_tags": {"type": "boolean", "description": "Path B: execute and strip <mem:…> <rel:…> <mood:…> <ep:…> in replies."},
            "sim_tools": {"type": "boolean", "description": "Record <tool:key=val> as tool state (chat_memory.c prints it verbatim)."},
            "auto_episode": {"type": "boolean", "description": "Add the extractive episode at the end of a turn without <ep:…>."},
            "system": {"type": "string", "description": "Free text placed before the card in the system turn."},
            "prefill": {"type": "string", "description": "Text Lain's reply starts with."}
        },
        "additionalProperties": false
    })
}

/// Applies the fields of a JSON object to a `ChatConfig`. An unknown name is a `BadArgs`.
pub fn apply_config(c: &mut ChatConfig, v: &Value) -> Result<()> {
    let obj = v.as_object().ok_or_else(|| bad("config must be an object"))?;
    for (k, v) in obj {
        let s = || v.as_str().ok_or_else(|| bad(format!("config.{k} must be a string")));
        let b = || v.as_bool().ok_or_else(|| bad(format!("config.{k} must be true or false")));
        let n = || v.as_u64().map(|x| x as usize).ok_or_else(|| bad(format!("config.{k} must be a non-negative integer")));
        match k.as_str() {
            "ctx_cap" => {
                let x = n()?;
                if !(64..=65536).contains(&x) {
                    return Err(bad("config.ctx_cap must be 64..=65536"));
                }
                c.ctx_cap = x;
            }
            "kv_mode" => c.kv_mode = KvMode::parse(s()?).ok_or_else(|| bad("config.kv_mode: \"reset\", \"prefix\" or \"stream\""))?,
            "history" => c.history = if let Some(x) = v.as_u64() { History::Turns(x as usize) } else { parse_history(s()?)? },
            "reply_cap" => {
                let x = n()?;
                if x == 0 {
                    return Err(bad("config.reply_cap must be positive"));
                }
                c.reply_cap = x;
            }
            "stop" => {
                let name = s()?;
                c.stop = StopMode::ALL.into_iter().find(|m| m.label() == name).ok_or_else(|| bad("config.stop: \"eos\", \"eos+end\" or \"eos+end+roles\""))?;
            }
            "card" => c.card = CardMode::parse(s()?).ok_or_else(|| bad("config.card: \"verbose\", \"compact\" or \"off\""))?,
            "episodes" => c.episodes = b()?,
            "heuristics" => c.heuristics = b()?,
            "exec_tags" => c.exec_tags = b()?,
            "sim_tools" => c.sim_tools = b()?,
            "auto_episode" => c.auto_episode = b()?,
            "system" => c.system = s()?.to_string(),
            "prefill" => c.prefill = s()?.to_string(),
            "reply_budget" => {} // derived; accepted so a config read back can be re-applied
            other => return Err(bad(format!("unknown config field {other:?}"))),
        }
    }
    Ok(())
}

// ---- sessions ----------------------------------------------------------------------------

/// One conversation: agent memory, transcript, and the KV session that persists across turns.
pub struct ChatSession {
    pub entry: Entry,
    pub quant: QuantMode,
    pub top_k: Option<usize>,
    pub conv: Conversation,
    /// The KV cache that persists across turns, behind the session's turn gate: whoever
    /// holds this lock is the only one generating on the session, and the conversation is
    /// idle for everyone else who takes it (`gate`). A turn holds it from its first token to
    /// its last; the session itself is locked only for a moment at a time meanwhile.
    kv: Gate,
    pub sample: SampleParams,
    /// `Some` = the same seed every turn; `None` = one drawn per turn.
    pub seed: Option<u64>,
    /// Keeps the model loaded (and out of reach of cache eviction) while the session lives.
    model: Arc<Model>,
    /// The governor reservation for this session's KV cache, held until the session is
    /// closed or released (`chat_edit {op: "release"}`); `None` after a release, and for a
    /// session opened without one (`chat_open {reserve: false}`), until the next generated
    /// turn asks for it.
    hold: Option<SessionHold>,
    /// The session's own memory-guard scope (`chat_open {mem_guard}`, `resources_policy`).
    pub scope: SessionScope,
    /// The LNLR adapter generated turns run under, with its intensity; `None` is the base
    /// model. Holding it keeps the adapter loaded (`adapter_unload` reports it in use).
    pub adapter: Option<lora_ops::Active>,
    /// The client of the call that opened the session (`bus::Caller::client`; empty for a
    /// direct `ops::run_op`): when that client goes away, the session's KV cache is
    /// released (`ChatTable::release_client`).
    client: String,
    /// Replies are paced at the model's N64 speed unless a turn says otherwise
    /// (`set_sampling {pace}`; `chat_send {pace}` is for its own turn).
    pace: bool,
    /// The reply in flight.
    live: Option<Live>,
    /// Generated turns begun on this session: tells a reply in flight from those before it.
    turns_run: u64,
    /// What turns of the conversation were flagged as (`good`, `bad`, `pair`), by content
    /// (`turn_key`), so a mark stays with its turn and goes when the turn does.
    marks: HashMap<u64, &'static str>,
    /// After `script_reply` replaced a reply: the turn that replaced it, by content, and
    /// the record that pairs the two (the replaced reply rejected, the replacement chosen).
    /// Written only when asked for (`chat_flag {scope: "replaced"}`).
    replaced: Option<(u64, Box<FlagRecord>)>,
}

/// The reply in flight on a session.
struct Live {
    /// Which generated turn of the session this is (`ChatSession::turns_run`).
    id: u64,
    seed: u64,
    /// The call that runs it, when it came through the bus: its cancel is the stop.
    call_id: Option<String>,
    /// This reply is paced at the model's N64 speed.
    pace: bool,
    /// Priming progress, until the prompt is primed: `(done, total, reused)`.
    prime: Option<(usize, usize, usize)>,
    /// Tokens the engine has sampled, a stop token among them, and its rate.
    sampled: usize,
    mac_tps: f64,
    /// Tokens of the reply sampled so far: the index of the next one.
    next: usize,
    /// Tokens sampled, queued on the lane and not shown yet.
    queued: usize,
    /// The decoder of what was sampled (ahead of the reply while tokens are queued).
    utf8: Utf8Stream,
    /// The events of this turn go down the lane: it has been paced.
    laned: bool,
    /// When the turn began on the bus clock, until its first token is published or
    /// queued: a paced reply shows nothing sooner than one token time after this.
    credit_from: Option<Duration>,
    /// Of what was shown: the engine's time at the last token, and the window rolls.
    shown_seconds: f64,
    shifts_shown: usize,
}

/// Where a session publishes: its topic of the bus, which is also the lane its paced
/// events queue on.
#[derive(Clone)]
struct Stream {
    bus: Arc<Bus>,
    topic: String,
}

impl Stream {
    fn of(ctx: &Ctx, session_id: &str) -> Self {
        Self { bus: ctx.bus.clone(), topic: bus::chat_topic(session_id) }
    }

    fn publish(&self, kind: &'static str, data: Value) {
        self.bus.publish(&self.topic, kind, data);
    }
}

/// Identifies a turn by its content, so that what was recorded about it (a flag mark, the
/// reply it replaced) follows it and does not outlive it.
fn turn_key(t: &Turn) -> u64 {
    let mut h = std::collections::hash_map::DefaultHasher::new();
    (t.stats.prompt_tokens, t.stats.seed, &t.user, &t.raw).hash(&mut h);
    h.finish()
}

/// The time between two tokens shown at `n64_tps`; none for a model without an N64
/// speed, which is never paced.
fn token_gap(pace: bool, n64_tps: Option<f64>) -> Option<Duration> {
    match n64_tps {
        Some(tps) if pace && tps > 0.0 => Some(Duration::from_secs_f64(1.0 / tps)),
        _ => None,
    }
}

impl ChatSession {
    fn new(entry: Entry, model: Arc<Model>, variant: (QuantMode, Option<usize>), conv: Conversation, sample: SampleParams, seed: Option<u64>, hold: Option<SessionHold>, scope: SessionScope, adapter: Option<lora_ops::Active>) -> Self {
        Self { entry, quant: variant.0, top_k: variant.1, conv, kv: Gate::default(), sample, seed, model, hold, scope, adapter, client: bus::caller().map(|c| c.client).unwrap_or_default(), pace: false, live: None, turns_run: 0, marks: HashMap::new(), replaced: None }
    }

    /// The KV cache of a session that released it is asked for again, at the context cap,
    /// before it generates. A refusal of the memory guard is the caller's error.
    fn reserve(&mut self, ctx: &Ctx) -> Result<()> {
        if self.hold.is_none() {
            self.hold = Some(ctx.hold_sessions(&self.model, self.conv.cfg.ctx_cap, 1, &hold_label(&self.entry.id))?);
        }
        Ok(())
    }

    /// Gives the KV cache (the caller holds the gate and hands it in) and its reservation
    /// back and keeps everything else: the transcript, the memory, the model. The cache it
    /// really allocated is freed now and credited with the governor (the OS number shows
    /// it only at its next sample). The next generated turn reserves again and re-primes.
    fn release(&mut self, ctx: &Ctx, kv: &mut Option<KvState>) {
        let mark = ctx.governor.mark_release();
        let fitted = self.hold.as_ref().map(|h| h.fitted()).unwrap_or(false);
        let kv_bytes = kv.take().filter(|_| fitted).map(|k| k.session.resident_bytes() as u64).unwrap_or(0);
        self.hold = None;
        ctx.governor.credit_released(mark, kv_bytes);
    }

    /// Records what turn `index` of the log was flagged as. A refused turn has no reply
    /// and takes no mark.
    pub(super) fn mark(&mut self, index: usize, label: &'static str) {
        if let Some(t) = self.conv.turns.get(index).filter(|t| t.notice.is_none()) {
            self.marks.insert(turn_key(t), label);
        }
    }

    /// The turn that replaced a reply (`script_reply`), while it is still the last turn
    /// and the pair has not been recorded: its index in the log.
    fn replaced_turn(&self) -> Option<usize> {
        let (key, _) = self.replaced.as_ref()?;
        let last = self.conv.turns.last()?;
        (!last.open && turn_key(last) == *key).then(|| self.conv.turns.len() - 1)
    }

    /// Takes the record of the reply that `script_reply` replaced, with the index of the
    /// turn that replaced it. `None` when there is none, or the conversation has moved on.
    pub(super) fn take_replaced(&mut self) -> Option<(usize, FlagRecord)> {
        let turn = self.replaced_turn()?;
        self.replaced.take().map(|(_, rec)| (turn, *rec))
    }

    /// Puts back a record that `take_replaced` took and that could not be written.
    pub(super) fn put_replaced(&mut self, turn: usize, rec: FlagRecord) {
        if let Some(t) = self.conv.turns.get(turn) {
            self.replaced = Some((turn_key(t), Box::new(rec)));
        }
    }
}

/// The turn gate of a session, and what it guards: the KV cache.
pub(super) type Gate = Arc<Mutex<Option<KvState>>>;

/// Locks, whatever a panic left behind: a session stays usable after one.
pub(super) fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|p| p.into_inner())
}

/// The turn gate of a session. Lock it before the session to have the conversation idle:
/// that waits for a reply in flight, and no turn starts while it is held. An op that only
/// reads the state, or changes what a reply in flight does not own (identity, bond, mood,
/// memories, the configuration), locks the session alone and does not wait.
pub(super) fn gate(session: &Mutex<ChatSession>) -> Gate {
    lock(session).kv.clone()
}

#[derive(Default)]
pub struct ChatTable {
    sessions: Mutex<HashMap<String, Arc<Mutex<ChatSession>>>>,
    next: AtomicU64,
}

impl ChatTable {
    pub(super) fn get(&self, id: &str) -> Result<Arc<Mutex<ChatSession>>> {
        self.sessions.lock().unwrap().get(id).cloned().ok_or_else(|| anyhow!("no chat session {id:?} (closed, or from another server process); open one with chat_open"))
    }
    pub fn len(&self) -> usize {
        self.sessions.lock().unwrap().len()
    }
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
    /// A client went away: the KV cache and the reservation of every session it opened
    /// are given back, as `chat_edit {op: "release"}` does; the conversations stay, and a
    /// session that is used again reserves again. A reply still in flight on one of them
    /// is waited for (the caller has cancelled the client's calls first). Returns how
    /// many sessions were released.
    pub fn release_client(&self, ctx: &Ctx, client: &str) -> usize {
        let sessions: Vec<(String, Arc<Mutex<ChatSession>>)> = self.sessions.lock().unwrap().iter().map(|(id, s)| (id.clone(), s.clone())).collect();
        let mut released = 0;
        for (id, session) in sessions {
            if lock(&session).client != client {
                continue;
            }
            let gate = gate(&session);
            let mut kv = lock(&gate);
            let mut s = lock(&session);
            if s.hold.is_none() {
                continue;
            }
            s.release(ctx, &mut kv);
            drop(s);
            Stream::of(ctx, &id).publish("changed", json!({"what": "release"}));
            released += 1;
        }
        if released > 0 {
            // what was waiting for memory may fit now
            ctx.jobs.wake();
        }
        released
    }

    /// A chat session's own memory-guard scope.
    pub fn scope(&self, id: &str) -> Result<SessionScope> {
        let session = self.get(id)?;
        let scope = lock(&session).scope.clone();
        Ok(scope)
    }
}

/// The adapter arguments of an op that opens a session.
#[derive(Default)]
struct AdapterArgs<'a> {
    adapter: Option<&'a str>,
    scale: Option<f64>,
}

fn open_session(ctx: &Ctx, model: &str, variant: &Option<VariantArg>, config: &Option<Value>, temperature: Option<f32>, top_p: Option<f32>, seed: Option<u64>, ad: AdapterArgs, reserve: bool) -> Result<(ChatSession, Arc<Model>)> {
    let (entry, model) = ctx.model(model)?;
    let (quant, top_k) = resolve_variant(&model, variant)?;
    let mut cfg = ChatConfig::for_model(&model.cfg);
    if let Some(c) = config {
        apply_config(&mut cfg, c)?;
    }
    // an adapter that does not fit the model is refused before anything is reserved
    let adapter = lora_ops::activate(ctx, ad.adapter, ad.scale, &model, &entry.id)?;
    // the session's KV cache at its context cap, reserved from open to close; a session
    // opened without it (`reserve: false`) asks at its first generated turn, as one that
    // released it does
    let hold = if reserve { Some(ctx.hold_sessions(&model, cfg.ctx_cap, 1, &hold_label(&entry.id))?) } else { None };
    let scope = ctx.governor.session(hold_label(&entry.id));
    let sample = SampleParams { temperature: temperature.unwrap_or(0.7), top_p: top_p.unwrap_or(0.9) };
    Ok((ChatSession::new(entry, model.clone(), (quant, top_k), Conversation::new(cfg), sample, seed, hold, scope, adapter), model))
}

/// The label of a session's KV reservation, as `resources` lists it.
fn hold_label(id: &str) -> String {
    format!("chat on {id}")
}

/// How often a turn that waits for its lane looks at its call's cancel flag.
const LANE_POLL: Duration = Duration::from_millis(20);

/// What the engine said when it ended a reply.
struct Ended {
    stop: Stop,
    shifts: usize,
    ctx_used: usize,
    gen_seconds: f64,
}

/// A token of the reply in flight is shown: it joins the reply and its tags run, and what
/// that did is published as `text` (the visible text it added, the mood it set, whether
/// memory, bond or mood moved). The caller holds the session.
fn show(s: &mut ChatSession, tok: &Tokenizer, stream: Option<&Stream>, index: usize, stat: &TokenStat, gen_seconds: f64) {
    let (visible, tags) = s.conv.turns.last().map(|t| (t.visible.len(), t.tags)).unwrap_or_default();
    let (mood, log) = (s.conv.mood, s.conv.log.len());
    s.conv.reveal(tok, stat);
    if let Some(l) = s.live.as_mut() {
        l.shown_seconds = gen_seconds;
    }
    let (Some(stream), Some(t)) = (stream, s.conv.turns.last()) else { return };
    // (`queued`: the tokens sampled and still waiting behind the pace, now that this one is shown)
    let queued = s.live.as_ref().map(|l| l.queued).unwrap_or(0);
    let mut data = json!({"index": index, "visible": t.visible.get(visible..).unwrap_or_default(), "tags": t.tags, "queued": queued});
    if s.conv.mood != mood {
        data["mood"] = json!(s.conv.mood_name());
    }
    if s.conv.mood != mood || s.conv.log.len() != log || t.tags != tags {
        data["changed"] = json!(true);
    }
    stream.publish("text", data);
}

/// The hook of a paced token: the bus runs it right after it published the token, and
/// that is when the token is shown. A token of a turn that is over is not shown any more.
fn show_later(session: &Arc<Mutex<ChatSession>>, id: u64, stat: TokenStat, index: usize, gen_seconds: f64, stream: &Stream, tok: &Arc<Tokenizer>) -> bus::Then {
    let (session, stream, tok) = (Arc::downgrade(session), stream.clone(), tok.clone());
    Box::new(move |_| {
        let Some(session) = session.upgrade() else { return };
        let mut held = lock(&session);
        let s = &mut *held;
        match s.live.as_mut() {
            Some(l) if l.id == id => l.queued = l.queued.saturating_sub(1),
            _ => return,
        }
        show(s, &tok, Some(&stream), index, &stat, gen_seconds);
    })
}

/// One user turn, generated (cancellable through `ctl`) or with a scripted Lain reply.
/// A refused turn is recorded on the transcript with its notice, not returned as an error.
///
/// The caller holds the session's turn gate and hands its KV cache in (`kv`). The session
/// itself is locked only for a moment at a time: to begin the turn, for each thing the
/// engine reports, for each token shown, and to close it. With a `stream` the turn
/// publishes there, and `pace` (left out: as the session is set) shows its tokens at the
/// model's N64 speed; this returns when the whole reply has been shown, or the call was
/// cancelled and what was not shown has been dropped. `Err` is of a session that had
/// released its KV cache: the memory guard refusing the reservation, or a call that was
/// cancelled before it began; nothing has been started then.
fn run_turn(ctx: &Ctx, session: &Arc<Mutex<ChatSession>>, kv: &mut Option<KvState>, stream: Option<&Stream>, user: &str, scripted: Option<&str>, seed: u64, pace: Option<bool>, ctl: &JobCtl) -> Result<()> {
    let publish = |kind: &'static str, data: Value| {
        if let Some(st) = stream {
            st.publish(kind, data);
        }
    };
    // the lane starts every turn afresh: nothing is queued on it now, and what this turn
    // queues is timed from its own beginning, not from the last event of the turn before
    if let Some(st) = stream {
        st.bus.drop_pending(&st.topic);
    }
    // A generated turn runs on the model as it is on disk now. A session keeps its model
    // loaded, so an export that replaced the weights since its last turn would go unnoticed
    // (and the turn would record the hash of weights it did not run on): the model is
    // asked for again, off the session's lock, and when it is another one the session
    // moves to it. Its KV cache was computed under the old weights and starts empty; its
    // reservation is made again for the new model, below. An unchanged export is the
    // cached model, so this is one look at the file's time per turn.
    if scripted.is_none() {
        let reference = lock(session).entry.id.clone();
        let (entry, fresh) = ctx.model(&reference)?;
        let mut held = lock(session);
        if !Arc::ptr_eq(&fresh, &held.model) {
            if let Some(ad) = &held.adapter {
                lora_ops::check_compatible(ad, &fresh, &entry.id)?;
            }
            held.model = fresh;
            held.entry = entry;
            held.hold = None;
            *kv = None;
        }
    }
    let (prep, p, model, adapter, id, n64_tps) = {
        let mut held = lock(session);
        let s = &mut *held;
        if let Some(reply) = scripted {
            // nothing is generated, so no adapter acts on a scripted turn
            let _ = s.conv.scripted_turn(&ctx.tok, user, reply);
            publish("changed", json!({"what": "turn", "turn": s.conv.turns.len().saturating_sub(1)}));
            return Ok(());
        }
        // a call that was cancelled before it began does not take a released session's
        // cache back for a reply it will not generate (its client may be gone)
        if s.hold.is_none() && ctl.cancelled() {
            return Err(anyhow::Error::new(Cancelled));
        }
        s.reserve(ctx)?;
        let Ok(prep) = s.conv.begin_user_turn(&ctx.tok, user) else {
            publish("changed", json!({"what": "turn", "turn": s.conv.turns.len().saturating_sub(1)}));
            return Ok(());
        };
        let ChatSession { conv, quant, top_k, sample, entry, adapter, model, .. } = s;
        conv.set_run_adapter(adapter.as_ref().map(|a| a.run()));
        // what the turn ran under, with the hashes that pin the model: a flag on it needs both
        conv.set_run_info(chat::RunInfo {
            model_id: model.id.clone(),
            weights_sha256: ctx.weights_hash(entry).ok().map(|h| h.sha256),
            tokenizer_sha256: Some(ctx.tok_hash.sha256.clone()),
            quant: quant.label().to_string(),
            top_k: model.cfg.is_moe().then(|| top_k.unwrap_or(model.native_top_k())),
            temperature: sample.temperature,
            top_p: sample.top_p,
            max_new: prep.max_new,
        });
        let p = RunParams { quant: *quant, top_k: *top_k, kv_mode: conv.cfg.kv_mode, ctx_cap: conv.cfg.ctx_cap, max_new: prep.max_new, stop: conv.cfg.stop.ids(), sample: *sample, seed };
        let (model, adapter) = (model.clone(), adapter.clone());
        s.turns_run += 1;
        s.live = Some(Live {
            id: s.turns_run,
            seed,
            call_id: bus::CallFrame::current().map(|f| f.call_id),
            pace: pace.unwrap_or(s.pace),
            prime: Some((0, prep.tokens.len(), 0)),
            sampled: 0,
            mac_tps: 0.0,
            next: 0,
            queued: 0,
            utf8: Utf8Stream::default(),
            laned: false,
            credit_from: stream.map(|st| st.bus.clock().now()),
            shown_seconds: 0.0,
            shifts_shown: 0,
        });
        // (a prefill is in the reply before its first token: the stream starts from it)
        let (raw, visible) = s.conv.turns.last().map(|t| (t.raw.as_str(), t.visible.as_str())).unwrap_or_default();
        publish("changed", json!({"what": "turn", "turn": s.conv.turns.len() - 1, "open": true, "raw": raw, "visible": visible}));
        (prep, p, model, adapter, s.turns_run, s.entry.n64_tps)
    };
    let mut ended: Option<Ended> = None;
    let ran = chat::run_turn_adapted(kv, &model, &p, adapter.as_ref().map(|a| (a.adapter(), a.scale)), &prep.tokens, &ctl.cancel, |ev| {
        let mut held = lock(session);
        let s = &mut *held;
        match ev {
            ChatEvent::Prime { done, total, reused } => {
                if let Some(l) = s.live.as_mut() {
                    l.prime = Some((done, total, reused));
                }
                publish("prime", json!({"done": done, "total": total, "reused": reused}));
            }
            ChatEvent::Primed { reused, fed, seconds } => {
                s.conv.set_prime(reused, fed, seconds, seed);
                if let Some(l) = s.live.as_mut() {
                    l.prime = None;
                }
                publish("primed", json!({"reused": reused, "fed": fed, "seconds": seconds}));
            }
            ChatEvent::Token { stat, gen_seconds } => {
                let Some(l) = s.live.as_mut() else { return };
                l.sampled += 1;
                if gen_seconds > 0.0 {
                    l.mac_tps = l.sampled as f64 / gen_seconds;
                }
                // a stop token ends the reply; it is not part of it
                if p.stop.contains(&stat.id) {
                    return;
                }
                let index = l.next;
                l.next += 1;
                let piece = l.utf8.push(ctx.tok.decode_token(None, stat.id));
                let special = ctx.tok.is_special(stat.id) && ctx.tok.is_control(stat.id);
                let data = json!({"index": index, "id": stat.id, "piece": piece, "special": special, "logprob": stat.logprob, "entropy": stat.entropy, "rank": stat.rank, "gen_seconds": gen_seconds, "mac_tps": l.mac_tps});
                let gap = token_gap(l.pace, n64_tps);
                match stream {
                    // paced, or behind tokens that were: shown when the bus publishes it
                    Some(st) if gap.is_some() || l.laned => {
                        l.laned = true;
                        l.queued += 1;
                        let gap = gap.unwrap_or(Duration::ZERO);
                        let hook = show_later(session, id, stat, index, gen_seconds, st, &ctx.tok);
                        match l.credit_from.take() {
                            // the first token of a paced reply: one token time after the turn began, or now
                            Some(began) => st.bus.publish_at((began + gap).max(st.bus.clock().now()), &st.topic, &st.topic, "token", data, Some(hook)),
                            // one token time after the one before, or now
                            None => st.bus.pace(&st.topic, gap, &st.topic, "token", data, Some(hook)),
                        };
                    }
                    _ => {
                        l.credit_from = None;
                        publish("token", data);
                        show(s, &ctx.tok, stream, index, &stat, gen_seconds);
                    }
                }
            }
            ChatEvent::Shift { shifts } => {
                let Some(l) = s.live.as_mut() else { return };
                match stream {
                    // behind the token that rolled the window, or it would overtake it
                    Some(st) if l.laned => {
                        let session = Arc::downgrade(session);
                        let hook: bus::Then = Box::new(move |_| {
                            if let Some(session) = session.upgrade() {
                                if let Some(l) = lock(&session).live.as_mut().filter(|l| l.id == id) {
                                    l.shifts_shown = shifts;
                                }
                            }
                        });
                        st.bus.pace(&st.topic, Duration::ZERO, &st.topic, "shift", json!({"shifts": shifts}), Some(hook));
                    }
                    _ => {
                        l.shifts_shown = shifts;
                        publish("shift", json!({"shifts": shifts}));
                    }
                }
            }
            ChatEvent::Done { stop, shifts, ctx_used, gen_seconds, .. } => ended = Some(Ended { stop, shifts, ctx_used, gen_seconds }),
        }
    });
    // What was sampled is shown before the turn closes. A cancel of the call stops that:
    // what is still queued is dropped, never shown, and its tags never run. (The session
    // is not locked here: the hooks of the lane take it.)
    let mut stopped = !matches!(&ended, Some(e) if e.stop != Stop::Cancelled);
    if let Some(st) = stream {
        let laned = lock(session).live.as_ref().map(|l| l.laned).unwrap_or(false);
        while laned && !stopped && st.bus.wait_lane(&st.topic, LANE_POLL) > 0 {
            stopped = ctl.cancelled();
        }
        if stopped {
            st.bus.drop_pending(&st.topic);
        }
    }
    let (done, slot, credit_from) = {
        let mut held = lock(session);
        let s = &mut *held;
        // the adapter was checked against the model when it was attached and when the model
        // was switched, so this cannot fail; if it ever does the turn is closed empty and says why
        if let Err(reason) = &ran {
            let n = s.conv.turns.len();
            s.conv.log.push(format!("#{n} adapter_incompatible: {reason}; nothing was generated"));
        }
        let live = s.live.take();
        let (queued, shifts_shown, shown_seconds) = live.as_ref().map(|l| (l.queued, l.shifts_shown, l.shown_seconds)).unwrap_or_default();
        let stop = match &ended {
            Some(e) if !stopped => {
                s.conv.set_done(e.shifts, e.ctx_used, e.gen_seconds);
                e.stop
            }
            // stopped with everything shown: the turn is what the engine did
            Some(e) if queued == 0 => {
                s.conv.set_done(e.shifts, e.ctx_used, e.gen_seconds);
                Stop::Cancelled
            }
            // stopped with tokens dropped: the turn is what was shown, so the positions
            // the engine filled for the dropped tokens (and the window rolls they caused)
            // are taken back, and its time is that of the last token shown
            Some(e) => {
                let rolled = STREAM_SHIFT_STRIDE * e.shifts.saturating_sub(shifts_shown);
                let unstepped = usize::from(e.stop == Stop::ContextFull);
                s.conv.set_done(shifts_shown, (e.ctx_used + rolled + unstepped).saturating_sub(queued), shown_seconds);
                Stop::Cancelled
            }
            None => Stop::Cancelled,
        };
        let (visible, raw) = s.conv.turns.last().map(|t| (t.visible.len(), t.raw.len())).unwrap_or_default();
        s.conv.finish_turn(stop);
        let turn = s.conv.turns.len().saturating_sub(1);
        let done = match s.conv.turns.last() {
            Some(t) => json!({
                "turn": turn,
                "stop": t.stop.map(|x| x.label(&ctx.tok)),
                "generated": t.stats.generated,
                "ctx_used": t.stats.ctx_used,
                "gen_seconds": t.stats.gen_seconds,
                "shifts": t.stats.shifts,
                "visible": t.visible.get(visible..).unwrap_or_default(),
                "raw": t.raw.get(raw..).unwrap_or_default(),
            }),
            None => json!({"turn": turn}),
        };
        // a stop token is not shown, but the console took a token time to produce it: a
        // paced reply ends that much after its last token
        let slot = live.as_ref().and_then(|l| token_gap(l.pace, n64_tps)).filter(|_| matches!(stop, Stop::Token(_)));
        (done, slot, live.and_then(|l| l.credit_from))
    };
    match (stream, slot) {
        (Some(st), Some(gap)) => {
            match credit_from {
                Some(began) => st.bus.publish_at((began + gap).max(st.bus.clock().now()), &st.topic, &st.topic, "done", done.clone(), None),
                None => st.bus.pace(&st.topic, gap, &st.topic, "done", done.clone(), None),
            };
            while st.bus.wait_lane(&st.topic, LANE_POLL) > 0 {
                // cancelled in its last token time: the turn is closed, and says so now
                if ctl.cancelled() {
                    if st.bus.drop_pending(&st.topic) > 0 {
                        st.publish("done", done);
                    }
                    break;
                }
            }
        }
        (Some(st), None) => st.publish("done", done),
        (None, _) => {}
    }
    Ok(())
}

fn turn_json(ctx: &Ctx, index: usize, t: &Turn, n64_tps: Option<f64>, events: &[String]) -> Value {
    let st = &t.stats;
    let mut v = json!({
        "index": index,
        "user": t.user,
        "visible": t.visible,
        "raw": t.raw,
        "mood": t.mood.map(|m| MOODS[m.min(MOODS.len() - 1)]),
        "card": t.card,
        "stop": t.stop.map(|s| s.label(&ctx.tok)),
        "scripted": t.stop == Some(Stop::Scripted),
        // (its reply is being generated: no front end has to read that from `stop` and `notice`)
        "open": t.open,
        "stats": {
            "ctx_used": st.ctx_used,
            "ctx_cap": st.ctx_cap,
            "prompt_tokens": st.prompt_tokens,
            "reused": st.reused,
            "fed": st.fed,
            "generated": st.generated,
            "shifts": st.shifts,
            "gen_tps": st.gen_tps(),
            "seed": st.seed,
            "turns_in_context": t.turns_in_context,
            "turns_dropped": t.turns_dropped,
            "card_dropped": t.card_dropped,
            "tags": t.tags,
            "role_tokens": t.role_tokens,
            "mood_first": t.mood_first,
            "mean_logprob": st.mean_logprob(),
            "mean_entropy": st.mean_entropy(),
        },
        "events": events,
    });
    if let Some(n) = &t.notice {
        v["notice"] = json!(n);
    }
    // a turn generated under an adapter says which, and whether the reference checked it
    if let Some(a) = &t.capture.adapter {
        v["adapter"] = lora_ops::run_json(a);
    }
    if let Some((kept, cut)) = t.folded {
        v["stats"]["folded"] = json!({"kept_tail": kept, "cut": cut});
    }
    if let Some(tps) = n64_tps.filter(|x| *x > 0.0) {
        // estimates: prefill of the fed tokens and the reply, both at the model's n64_tps
        v["n64_est"] = json!({"ttft_s": st.fed as f64 / tps, "reply_s": st.generated as f64 / tps});
    }
    v
}

/// What `chat_state` shows of a conversation: one that a session holds, or one that has
/// no session yet (`chat_state` without `session_id`), which is the same answer with
/// nothing run, nothing loaded and nothing reserved.
struct Shown<'a> {
    conv: &'a mut Conversation,
    model_id: Option<&'a str>,
    variant: Value,
    sample: SampleParams,
    seed: Option<u64>,
    /// The model's configuration, when it is known (a model the registry cannot read has none).
    cfg: Option<&'a crate::config::ModelConfig>,
    n64_tps: Option<f64>,
    adapter: Value,
    /// What only a session has: its reservation, its pace, its flag marks, a replaced
    /// reply, the reply in flight.
    reserved_bytes: u64,
    pace: bool,
    flags: Vec<Value>,
    replaced: Option<usize>,
    reply: Option<Value>,
}

/// A session's state. `draft` is the text of the message being written: the card is the
/// one the next turn would carry for it (left out: for an empty message). `include` adds
/// the larger parts.
fn state_json(ctx: &Ctx, s: &mut ChatSession, model: &Model, include: &[String], draft: Option<&str>) -> Value {
    let flags: Vec<Value> = s.conv.turns.iter().enumerate().filter(|(_, t)| t.notice.is_none() && !t.open).filter_map(|(i, t)| s.marks.get(&turn_key(t)).map(|label| json!({"turn": i, "label": label}))).collect();
    let replaced = s.replaced_turn();
    let reply = s.live.as_ref().map(|l| {
        json!({
            "turn": s.conv.turns.len().saturating_sub(1),
            "seed": l.seed,
            "call_id": l.call_id,
            "pace": l.pace,
            "prime": l.prime.map(|(done, total, reused)| json!({"done": done, "total": total, "reused": reused})),
            "queued": l.queued,
            "mac_tps": l.mac_tps,
        })
    });
    let shown = Shown {
        model_id: Some(&s.entry.id),
        variant: variant_json(model, s.quant, s.top_k),
        sample: s.sample,
        seed: s.seed,
        cfg: Some(&model.cfg),
        n64_tps: s.entry.n64_tps,
        adapter: json!(s.adapter.as_ref().map(|a| a.json())),
        reserved_bytes: s.hold.as_ref().map(|h| h.bytes()).unwrap_or(0),
        pace: s.pace,
        flags,
        replaced,
        reply,
        conv: &mut s.conv,
    };
    shown_json(ctx, shown, include, draft)
}

/// The state of a conversation, with a session or without one (`Shown`).
fn shown_json(ctx: &Ctx, s: Shown, include: &[String], draft: Option<&str>) -> Value {
    let next_card = s.conv.card_for(draft.unwrap_or(""));
    let m = &s.conv.memory;
    let memory: Vec<Value> = m
        .entries
        .iter()
        .enumerate()
        .map(|(i, en)| {
            json!({
                "index": i, "kind": en.kind.name(), "key": en.key, "text": en.text,
                "importance": en.importance, "valence": en.valence,
                "pinned": en.flags & FLAG_PINNED != 0, "model": en.flags & FLAG_MODEL != 0, "locked": en.flags & FLAG_LOCKED != 0,
                "created_boot": en.created_boot, "recalled_boot": en.recalled_boot, "recall_count": en.recall_count,
            })
        })
        .collect();
    let episodes: Vec<Value> = m.episodes.iter().rev().map(|ep| json!({"turn_id": ep.turn_id, "boot": ep.boot, "valence": ep.valence, "model_emitted": ep.flags & 2 != 0, "summary": ep.summary})).collect();
    let tools: Vec<Value> = m.tools.iter().map(|(k, v)| json!({"key": k, "value": v})).collect();
    let counts = |c: &[u32]| -> Value {
        let mut o = serde_json::Map::new();
        for (i, &n) in c.iter().enumerate() {
            if n > 0 {
                o.insert(String::from_utf8_lossy(&ctx.tok.pieces[i].text).into_owned(), json!(n));
            }
        }
        Value::Object(o)
    };
    let seq_len = s.cfg.map(|c| c.seq_len);
    let mut v = json!({
        "model_id": s.model_id,
        "variant": s.variant,
        "temperature": s.sample.temperature,
        "top_p": s.sample.top_p,
        "seed": s.seed,
        "config": config_json(&s.conv.cfg),
        "seq_len": seq_len,
        "beyond_seq_len": seq_len.map(|n| s.conv.cfg.ctx_cap > n).unwrap_or(false),
        "user_name": m.user_name,
        "user_nick": m.user_nick,
        "bond": {"tier": m.tier().name(), "affinity": m.affinity, "trust": m.trust, "playfulness": m.playfulness, "wired_sync": m.wired_sync},
        "mood": s.conv.mood_name(),
        "boot": m.current_boot,
        "memory": memory,
        "episodes": episodes,
        "tools": tools,
        "tools_note": "simulated: chat_memory.c does not execute <tool:> yet; the N64 prints it verbatim",
        "next_card": next_card,
        "specials_emitted": counts(&s.conv.emitted),
        "specials_in_last_prompt": counts(&s.conv.in_prompt),
        "turns": s.conv.turns.len(),
        "transcript_tokens": s.conv.transcript_tokens(&ctx.tok),
        "mood_first_rate": s.conv.mood_first_rate(),
        "n64_kv_bytes_at_cap": s.cfg.map(|c| chat::n64_kv_bytes(c, s.conv.cfg.ctx_cap)),
        "adapter": s.adapter,
    });
    for inc in include {
        match inc.as_str() {
            "last_prompt" => v["last_prompt"] = json!({"ids": s.conv.last_prompt, "text": ctx.tok.decode(&s.conv.last_prompt)}),
            "log" => v["log"] = json!(s.conv.log),
            "transcript" => v["transcript"] = Value::Array(s.conv.turns.iter().enumerate().map(|(i, t)| turn_json(ctx, i + 1, t, s.n64_tps, &[])).collect()),
            "panel" => v["panel"] = panel_json(ctx, &s, v["next_card"].clone()),
            _ => {}
        }
    }
    v
}

/// The `panel` block of `chat_state`: what the State panel of a chat view shows beyond the
/// state itself, computed here so that no front end computes it again. Turn numbers are
/// positions in the log from 0, as `chat_flag` takes them.
///
/// - `tier_score`: `2 * affinity + trust`, what the bond tier is read from.
/// - `mood_index` of `moods_total`: the expression, from 0 (`set_mood` takes the same
///   index, or a `step` from it).
/// - `new_boot {from, to, label}`: the boot the conversation is in and the one `new_boot`
///   would begin, with the row's words (`boot 3 → 4`).
/// - `card`: the card for the draft (`next_card`).
/// - `ctx {used, cap, filled}`, `last_turn`, `n64_kv_bytes_now`, `n64_kv_bytes_at_cap`: of
///   the last turn that was run (a turn the composer refused is not one); null before the
///   first. `used` is the KV positions in use when it ended (while it runs, or when the
///   engine reported none: prompt + generated), at most `cap`, its own context cap;
///   `filled` is their ratio, which a fold can take above 1.
/// - `reserved_bytes`: what the session's KV cache has on the memory governor's books
///   (0 after `release`, for a session opened with `reserve: false` until its first
///   generated turn, and for a conversation that has no session).
/// - `specials`: the 32 Lain tokens with how often the model emitted each and how often
///   each is in the last prompt.
/// - `window`: the turns that were in the model's context for the latest prompt (what a
///   flag of scope `window` covers).
/// - `flags`: what turns of this conversation were flagged as (`good`, `bad`, or `pair`
///   for a replaced reply recorded with `chat_flag {scope: "replaced"}`).
/// - `replaced {turn}`: the last turn replaced a reply (`script_reply`) and the pair can
///   still be recorded.
/// - `reply`: the reply in flight (its turn, seed, call, priming progress, tokens queued
///   behind the pace, the engine's rate), absent when none is.
/// - `pace`, `n64_tps`, `last_seed`, `role_tokens`, `caps {memory, episodes}`.
fn panel_json(ctx: &Ctx, s: &Shown, card: Value) -> Value {
    let conv = &*s.conv;
    let m = &conv.memory;
    let n64_tps = s.n64_tps.filter(|t| *t > 0.0);
    let specials: Vec<Value> = (0..N_SPECIALS.min(ctx.tok.vocab_size()))
        .map(|id| json!({"id": id, "text": String::from_utf8_lossy(&ctx.tok.pieces[id].text), "emitted": conv.emitted[id], "in_last_prompt": conv.in_prompt[id]}))
        .collect();
    let next_boot = m.current_boot.wrapping_add(1);
    let mut p = json!({
        "tier_score": m.affinity as i32 * 2 + m.trust as i32,
        "mood_index": conv.mood,
        "moods_total": MOODS.len(),
        "new_boot": {"from": m.current_boot, "to": next_boot, "label": format!("boot {} → {}", m.current_boot, next_boot)},
        "card": card,
        "ctx": null,
        "last_turn": null,
        "n64_kv_bytes_now": null,
        "n64_kv_bytes_at_cap": null,
        "reserved_bytes": s.reserved_bytes,
        "n64_tps": n64_tps,
        "pace": s.pace,
        "last_seed": conv.turns.iter().rev().find(|t| t.notice.is_none()).map(|t| t.stats.seed),
        "role_tokens": conv.turns.iter().map(|t| t.role_tokens).sum::<usize>(),
        "caps": {"memory": MAX_ENTRIES, "episodes": MAX_EPISODES},
        "specials": specials,
        "window": flag::window_indices(conv, &ctx.tok),
        "flags": s.flags,
    });
    if let Some((i, t)) = conv.turns.iter().enumerate().rev().find(|(_, t)| t.notice.is_none()) {
        let st = &t.stats;
        let cap = st.ctx_cap.max(1);
        let used = if st.ctx_used > 0 { st.ctx_used } else { st.prompt_tokens + st.generated };
        p["ctx"] = json!({"used": used.min(cap), "cap": cap, "filled": used as f64 / cap as f64});
        let scripted = t.stop == Some(Stop::Scripted);
        let mut last = json!({
            "turn": i,
            "prompt_tokens": st.prompt_tokens,
            "reused": st.reused,
            "fed": st.fed,
            "generated": st.generated,
            "shifts": st.shifts,
            "turns_in_context": t.turns_in_context,
            "turns_dropped": t.turns_dropped,
            "card_dropped": t.card_dropped,
            "scripted": scripted,
            "open": t.open,
        });
        if st.generated > 0 && !scripted {
            last["mean_logprob"] = json!(st.mean_logprob());
            last["mean_entropy"] = json!(st.mean_entropy());
        }
        if let Some((kept, cut)) = t.folded {
            last["folded"] = json!({"sinks": STREAM_SINK_TOKENS, "kept_tail": kept, "cut": cut});
        }
        if let Some(tps) = n64_tps {
            // estimates: prefill of the fed tokens and the reply, both at the model's n64_tps
            last["n64_est"] = json!({"ttft_s": st.fed as f64 / tps, "reply_s": st.generated as f64 / tps});
        }
        p["last_turn"] = last;
        if let Some(cfg) = s.cfg {
            p["n64_kv_bytes_now"] = json!(chat::n64_kv_bytes(cfg, used.min(cap)));
            p["n64_kv_bytes_at_cap"] = json!(chat::n64_kv_bytes(cfg, cap));
        }
    }
    if let Some(turn) = s.replaced {
        p["replaced"] = json!({"turn": turn});
    }
    if let Some(reply) = &s.reply {
        p["reply"] = reply.clone();
    }
    p
}

fn last_turn(ctx: &Ctx, s: &ChatSession, log_start: usize) -> Result<Value> {
    let index = s.conv.turns.len();
    let t = s.conv.turns.last().ok_or_else(|| anyhow!("the turn was not recorded"))?;
    let events = &s.conv.log[log_start.min(s.conv.log.len())..];
    Ok(turn_json(ctx, index, t, s.entry.n64_tps, events))
}

// ---- chat_script (job) -------------------------------------------------------------------

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct Step {
    user: String,
    #[serde(default)]
    scripted_reply: Option<String>,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct ChatScriptArgs {
    model: String,
    #[serde(default)]
    variant: Option<VariantArg>,
    #[serde(default)]
    config: Option<Value>,
    #[serde(default)]
    steps: Option<Vec<Step>>,
    #[serde(default)]
    script_path: Option<String>,
    #[serde(default)]
    temperature: Option<f32>,
    #[serde(default)]
    top_p: Option<f32>,
    #[serde(default)]
    seed: Option<u64>,
}

fn sampling_props(o: &mut serde_json::Map<String, Value>) {
    o.insert("temperature".into(), json!({"type": "number", "minimum": 0, "default": 0.7, "description": "Default 0.7."}));
    o.insert("top_p".into(), json!({"type": "number", "default": 0.9, "description": "Default 0.9."}));
    o.insert("seed".into(), json!({"type": "integer", "minimum": 0, "description": "The same seed for every turn. Left out, a seed is drawn per turn and returned in that turn's stats."}));
}

pub fn chat_script_schema() -> Value {
    let mut p = serde_json::Map::new();
    p.insert("model".into(), json!({"type": "string", "description": "A model ID or a model directory."}));
    p.insert("variant".into(), variant_schema());
    p.insert("config".into(), config_schema());
    p.insert(
        "steps".into(),
        json!({
            "type": "array",
            "description": "The turns, in order.",
            "items": {
                "type": "object",
                "properties": {
                    "user": {"type": "string", "description": "The user's message."},
                    "scripted_reply": {"type": "string", "description": "Lain's reply for this turn, processed exactly as model output (tags executed); nothing is generated."}
                },
                "required": ["user"],
                "additionalProperties": false
            }
        }),
    );
    p.insert("script_path".into(), json!({"type": "string", "description": "Instead of steps: a file whose lines start with '>' (user message) or '<' (scripted Lain reply to the message before it); '#' comments."}));
    sampling_props(&mut p);
    json!({"type": "object", "properties": p, "required": ["model"], "additionalProperties": false})
}

fn parse_script(path: &str) -> Result<Vec<Step>> {
    let p = registry::expand_home(path);
    let raw = std::fs::read_to_string(&p).with_context(|| format!("reading {}", p.display()))?;
    let mut steps: Vec<Step> = Vec::new();
    for (n, line) in raw.lines().enumerate() {
        let line = line.trim_end();
        if let Some(u) = line.strip_prefix('>') {
            steps.push(Step { user: u.trim_start().to_string(), scripted_reply: None });
        } else if let Some(l) = line.strip_prefix('<') {
            // a reply line starts with "< "; Lain's own text may begin with a tag
            let l = l.strip_prefix(' ').unwrap_or(l);
            match steps.last_mut() {
                Some(Step { scripted_reply: r @ None, .. }) => *r = Some(l.to_string()),
                _ => return Err(bad(format!("{path}:{}: a \"<\" reply needs a \">\" message before it", n + 1))),
            }
        } else if !line.trim().is_empty() && !line.starts_with('#') {
            return Err(bad(format!("{path}:{}: lines start with \">\", \"<\" or \"#\"", n + 1)));
        }
    }
    Ok(steps)
}

pub fn chat_script(ctx: &Ctx, a: Value, ctl: &JobCtl) -> Result<Value> {
    let a: ChatScriptArgs = args(a)?;
    let steps = match (a.steps, &a.script_path) {
        (Some(s), None) => s,
        (None, Some(p)) => parse_script(p)?,
        (Some(_), Some(_)) => return Err(bad("give steps or script_path, not both")),
        (None, None) => return Err(bad("give steps or script_path")),
    };
    if steps.is_empty() {
        return Err(bad("no steps"));
    }
    let (s, model) = open_session(ctx, &a.model, &a.variant, &a.config, a.temperature, a.top_p, a.seed, AdapterArgs::default(), true)?;
    // a session of this job alone: nobody else can reach it, and it runs its turns as an
    // interactive one does
    let (session, mut kv) = (Arc::new(Mutex::new(s)), None);
    ctl.set_total(steps.len());
    let mut turns = Vec::new();
    let (mut fed, mut reused, mut generated) = (0usize, 0usize, 0usize);
    for (i, step) in steps.iter().enumerate() {
        ctl.check()?;
        ctl.progress(i, &format!("turn {} of {}", i + 1, steps.len()));
        let (log_start, seed) = {
            let s = lock(&session);
            (s.conv.log.len(), s.seed.unwrap_or_else(draw_seed))
        };
        run_turn(ctx, &session, &mut kv, None, &step.user, step.scripted_reply.as_deref(), seed, None, ctl)?;
        if ctl.cancelled() {
            return Err(anyhow::Error::new(Cancelled));
        }
        let s = lock(&session);
        let t = last_turn(ctx, &s, log_start)?;
        if let Some(turn) = s.conv.turns.last() {
            fed += turn.stats.fed;
            reused += turn.stats.reused;
            generated += turn.stats.generated;
        }
        ctl.partial(&t);
        turns.push(t);
    }
    ctl.progress(steps.len(), "done");
    let mut s = lock(&session);
    let state = state_json(ctx, &mut s, &model, &["log".to_string()], None);
    let out = json!({
        "model_id": s.entry.id,
        "variant": variant_json(&model, s.quant, s.top_k),
        "turns": turns,
        "state": state,
        "totals": {"fed": fed, "reused": reused, "generated": generated},
    });
    Ok(ctx.finish("chat_script", out, &[&s.entry]))
}

// ---- interactive sessions ----------------------------------------------------------------

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct ChatOpenArgs {
    model: String,
    #[serde(default)]
    variant: Option<VariantArg>,
    #[serde(default)]
    config: Option<Value>,
    #[serde(default)]
    temperature: Option<f32>,
    #[serde(default)]
    top_p: Option<f32>,
    #[serde(default)]
    seed: Option<u64>,
    #[serde(default)]
    adapter: Option<String>,
    #[serde(default)]
    adapter_scale: Option<f64>,
    #[serde(default)]
    reserve: Option<bool>,
}

pub fn chat_open_schema() -> Value {
    let mut p = serde_json::Map::new();
    p.insert("model".into(), json!({"type": "string", "description": "A model ID or a model directory."}));
    p.insert("variant".into(), variant_schema());
    p.insert("config".into(), config_schema());
    sampling_props(&mut p);
    p.insert("adapter".into(), json!({"type": "string", "description": "Run the session's generated turns under a Cart-LoRA adapter: the path of an LNLR image or a LoRA state dict (see adapter_load; loaded here if it is not yet). The session keeps it loaded until it is closed or the adapter is changed with chat_edit {op: \"set_adapter\"}. Each generated turn then carries `adapter` {…, reference_checked}. chat_save does not write it."}));
    p.insert("adapter_scale".into(), lora_ops::adapter_scale_prop());
    p.insert("reserve".into(), json!({"type": "boolean", "default": true, "description": "Reserve the session's KV cache with the memory governor now (default true: a session that cannot fit is refused here). false: open the conversation without it, as after chat_edit {op: \"release\"}: the model is loaded, nothing is reserved (`panel.reserved_bytes` 0), and the first generated turn asks for the reservation. For a front end that edits a conversation's state (a name, the bond, a memory) before its first message."}));
    json!({"type": "object", "properties": p, "required": ["model"], "additionalProperties": false})
}

pub fn chat_open(ctx: &Ctx, a: Value, _ctl: &JobCtl) -> Result<Value> {
    let a: ChatOpenArgs = args(a)?;
    // no cap on sessions: the governor reservation taken in open_session is the only brake
    let (s, model) = open_session(ctx, &a.model, &a.variant, &a.config, a.temperature, a.top_p, a.seed, AdapterArgs { adapter: a.adapter.as_deref(), scale: a.adapter_scale }, a.reserve.unwrap_or(true))?;
    let id = format!("chat-{}-{:04x}", ctx.chats.next.fetch_add(1, Ordering::Relaxed) + 1, draw_seed() & 0xffff);
    let mut out = json!({
        "session_id": id,
        "model_id": s.entry.id,
        "variant": variant_json(&model, s.quant, s.top_k),
        "config": config_json(&s.conv.cfg),
        "seq_len": model.capacity(),
        "beyond_seq_len": s.conv.cfg.ctx_cap > model.capacity(),
    });
    if let Some(ad) = &s.adapter {
        out["adapter"] = ad.json();
    }
    let entry = s.entry.clone();
    // a mem_guard on chat_open is the session's own policy until chat_close
    s.scope.set_policy(guard::current().invocation);
    ctx.chats.sessions.lock().unwrap().insert(id, Arc::new(Mutex::new(s)));
    Ok(ctx.finish("chat_open", out, &[&entry]))
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct ChatSendArgs {
    session_id: String,
    user: String,
    #[serde(default)]
    scripted_reply: Option<String>,
    #[serde(default)]
    seed: Option<u64>,
    #[serde(default)]
    pace: Option<bool>,
}

pub fn chat_send_schema() -> Value {
    json!({
        "type": "object",
        "properties": {
            "session_id": {"type": "string", "description": "A chat session from chat_open or chat_load."},
            "user": {"type": "string", "description": "The user's message."},
            "scripted_reply": {"type": "string", "description": "Lain's reply, processed exactly as model output (e.g. \"<mood:blush>h-hi...<mem:name=Kirt>\"); nothing is generated."},
            "seed": {"type": "integer", "minimum": 0, "description": "Seed for this turn only."},
            "pace": {"type": "boolean", "description": "Pace this reply at the model's N64 speed (its n64_tps): each token is published on the session's event topic chat:<session_id>, and its tags run, when the console would have produced it, and the call answers when the whole reply has been shown. A cancel of the call drops what was not shown yet: the turn closes as stopped with what was. Left out: as the session is set (chat_edit {op: \"set_sampling\", args: {pace}}), which starts unpaced. A model without an N64 speed is never paced; a scripted reply is not generated and not paced."}
        },
        "required": ["session_id", "user"],
        "additionalProperties": false
    })
}

pub fn chat_send(ctx: &Ctx, a: Value, ctl: &JobCtl) -> Result<Value> {
    let a: ChatSendArgs = args(a)?;
    let session = ctx.chats.get(&a.session_id)?;
    // one turn at a time: a reply in flight on this session is waited for
    let gate = gate(&session);
    let mut kv = lock(&gate);
    let (scope, log_start, seed) = {
        let s = lock(&session);
        (s.scope.clone(), s.conv.log.len(), a.seed.or(s.seed).unwrap_or_else(draw_seed))
    };
    let _scope = guard::enter_session(&scope);
    run_turn(ctx, &session, &mut kv, Some(&Stream::of(ctx, &a.session_id)), &a.user, a.scripted_reply.as_deref(), seed, a.pace, ctl)?;
    let s = lock(&session);
    let out = last_turn(ctx, &s, log_start)?;
    Ok(ctx.finish("chat_send", out, &[&s.entry]))
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct ChatStateArgs {
    #[serde(default)]
    session_id: Option<String>,
    #[serde(default)]
    include: Vec<String>,
    #[serde(default)]
    draft: Option<String>,
    #[serde(default)]
    model: Option<String>,
    #[serde(default)]
    config: Option<Value>,
}

pub fn chat_state_schema() -> Value {
    json!({
        "type": "object",
        "properties": {
            "session_id": {"type": "string", "description": "A chat session from chat_open or chat_load. Left out: the state of a conversation that has no session yet, as chat_open {model, config} would open it (the same fields, `session_id` null, no turns, an empty memory): nothing is opened, no model is loaded and nothing is reserved, so a front end can show a conversation before its first message."},
            "include": {"type": "array", "items": {"type": "string", "enum": ["last_prompt", "log", "transcript", "panel"]}, "default": [], "description": "Larger parts to add: the last prompt as fed, the state-change log, every turn, and `panel`: what the State panel of a chat view shows beyond the state (the mood's index, the boot a new boot would begin, the card for the draft, the context in use at the last turn and that turn's figures, the N64 KV bytes now and at the cap, the bytes reserved, the 32 Lain tokens with their counts, the turns in the latest prompt, which turns were flagged, a replaced reply that can still be recorded, and the reply in flight)."},
            "draft": {"type": "string", "description": "The message being written: `next_card` (and `panel.card`) is then the memory card the next turn would carry for it. Left out: the card for an empty message."},
            "model": {"type": "string", "description": "Without session_id: the model the conversation would be opened on (a model ID or a model directory); its context length is the default context cap, and `seq_len`, `n64_kv_bytes_at_cap` and `panel.n64_tps` are its own. Left out: no model (`model_id` and `seq_len` null, a context cap of 512 unless `config` sets one)."},
            "config": config_schema_for("Without session_id: the chat settings the conversation would be opened with, as chat_open takes them; what is left out comes from this run's settings and then the defaults, exactly as for chat_open.")
        },
        "additionalProperties": false
    })
}

pub fn chat_state(ctx: &Ctx, a: Value, _ctl: &JobCtl) -> Result<Value> {
    let a: ChatStateArgs = args(a)?;
    if let Some(bad_inc) = a.include.iter().find(|i| !matches!(i.as_str(), "last_prompt" | "log" | "transcript" | "panel")) {
        return Err(bad(format!("include: unknown part {bad_inc:?}")));
    }
    let Some(id) = a.session_id.as_deref() else { return blank_state(ctx, &a) };
    if a.model.is_some() || a.config.is_some() {
        return Err(bad("model and config describe a conversation that has no session yet: leave them out with session_id (the session has its own; chat_edit changes them)"));
    }
    let session = ctx.chats.get(id)?;
    let mut s = lock(&session);
    let model = s.model.clone();
    // (read at once, also while a reply is in flight: its turn is then `open`)
    let mut out = state_json(ctx, &mut s, &model, &a.include, a.draft.as_deref());
    out["session_id"] = json!(id);
    Ok(ctx.finish("chat_state", out, &[&s.entry]))
}

/// `chat_state` without a session: the conversation `chat_open {model, config}` would
/// open, before it is opened. The arguments `chat_open` would be called with are filled
/// from this run's settings as that call's would be (`Settings::fill`), so the
/// configuration, the sampling values and the seed shown are the ones the session will
/// start with. The model is looked up in the registry, never loaded; nothing is reserved,
/// and no weights are hashed (the result has no `provenance`).
fn blank_state(ctx: &Ctx, a: &ChatStateArgs) -> Result<Value> {
    let mut open = json!({});
    if let Some(model) = &a.model {
        open["model"] = json!(model);
    }
    if let Some(config) = &a.config {
        if !config.is_object() {
            return Err(bad("config must be an object"));
        }
        open["config"] = config.clone();
    }
    if let Some(op) = super::find_op("chat_open") {
        ctx.read_settings(|st| st.fill(op, &mut open));
    }
    let entry = match open.get("model").and_then(|m| m.as_str()) {
        Some(model) => Some(ctx.resolve(model)?),
        None => None,
    };
    let model_cfg = entry.as_ref().and_then(|e| e.cfg.as_ref());
    let mut cfg = match model_cfg {
        Some(c) => ChatConfig::for_model(c),
        None => chat::session::base_config(512),
    };
    if let Some(c) = open.get("config") {
        apply_config(&mut cfg, c)?;
    }
    let number = |name: &str, default: f32| open.get(name).and_then(|v| v.as_f64()).map(|x| x as f32).unwrap_or(default);
    let mut conv = Conversation::new(cfg);
    let shown = Shown {
        conv: &mut conv,
        model_id: entry.as_ref().map(|e| e.id.as_str()),
        // (which precision and top-k is the session's to resolve, on the loaded model)
        variant: Value::Null,
        sample: SampleParams { temperature: number("temperature", 0.7), top_p: number("top_p", 0.9) },
        seed: open.get("seed").and_then(|v| v.as_u64()),
        cfg: model_cfg,
        n64_tps: entry.as_ref().and_then(|e| e.n64_tps),
        adapter: Value::Null,
        reserved_bytes: 0,
        pace: false,
        flags: Vec::new(),
        replaced: None,
        reply: None,
    };
    let mut out = shown_json(ctx, shown, &a.include, a.draft.as_deref());
    out["session_id"] = Value::Null;
    Ok(ctx.finish("chat_state", out, &[]))
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct ChatEditArgs {
    session_id: String,
    op: String,
    #[serde(default)]
    args: Option<Value>,
}

/// The edits that take the conversation as a whole (its turns, its KV cache, its model):
/// they have it idle, so they wait for a reply in flight. Every other edit acts at once.
const IDLE_EDITS: [&str; 9] = ["undo", "regenerate", "script_reply", "clear_turns", "new_boot", "clear_memory", "set_model", "set_adapter", "release"];

pub const EDIT_OPS: [&str; 22] = [
    "undo", "regenerate", "clear_turns", "new_boot", "clear_memory", "set_name", "set_nick", "adjust_rel", "set_rel", "set_mood", "upsert_memory", "forget", "delete_memory", "pin", "set_config", "set_sampling", "set_model", "set_adapter", "script_reply",
    "delete_episode", "delete_tool", "release",
];

/// The `args` of `chat_edit`: every argument of every edit op (each op reads its own; the
/// description of `op` lists them), the chat config fields of `set_config` among them.
fn edit_args_schema() -> Value {
    let mut props = serde_json::Map::new();
    let int = |d: &str| json!({"type": "integer", "description": d});
    props.insert("name".into(), json!({"type": ["string", "null"], "description": "set_name: the user's name, or null for none (unknown again)."}));
    props.insert("nick".into(), json!({"type": ["string", "null"], "description": "set_nick: Lain's nickname for the user, or null for none."}));
    props.insert("aff".into(), int("adjust_rel: change of affinity."));
    props.insert("play".into(), int("adjust_rel: change of playfulness."));
    props.insert("wired".into(), int("adjust_rel: change of wired sync."));
    props.insert("trust".into(), int("adjust_rel: change of trust. set_rel: trust, -100..=100."));
    props.insert("affinity".into(), int("set_rel: affinity, -100..=100."));
    props.insert("playfulness".into(), int("set_rel: playfulness, -100..=100."));
    props.insert("wired_sync".into(), int("set_rel: wired sync, 0..=100."));
    props.insert("mood".into(), json!({"type": ["string", "integer"], "description": "set_mood: one of the 26 expression names, or its index."}));
    props.insert("step".into(), json!({"type": "integer", "description": "set_mood, instead of `mood`: move the expression this many places along the list of 26, which wraps (1: the next one, -1: the one before)."}));
    props.insert("line".into(), json!({"type": "string", "description": "upsert_memory, instead of `kind`, `key` and `text`: the entry as one line, `kind:key=text` (for example `like:n64=likes the N64`), as a front end's \"add a memory\" row takes it."}));
    props.insert("kind".into(), json!({"type": "string", "enum": ["fact", "like", "dislike", "episode", "bond", "note"], "description": "upsert_memory: what the entry is."}));
    props.insert("key".into(), json!({"type": "string", "description": "upsert_memory: the entry's key (default: derived). forget: the key to forget. delete_tool: the key of the tool state to drop."}));
    props.insert("text".into(), json!({"type": "string", "description": "upsert_memory: the memory text. script_reply: Lain's reply, processed exactly as model output (e.g. \"<mood:blush>h-hi...<mem:name=Kirt>\")."}));
    props.insert("importance".into(), json!({"type": "integer", "default": 7, "description": "upsert_memory: 1..=10."}));
    props.insert("valence".into(), json!({"type": "integer", "default": 0, "description": "upsert_memory: -10..=10."}));
    props.insert("pinned".into(), json!({"type": "boolean", "default": false, "description": "upsert_memory: pin the entry."}));
    props.insert("index".into(), json!({"type": "integer", "minimum": 0, "description": "delete_memory, pin: the entry's index in `memory`. delete_episode: the episode's index in `episodes` (0 is the newest)."}));
    props.insert("temperature".into(), json!({"type": "number", "description": "set_sampling: sampling temperature."}));
    props.insert("top_p".into(), json!({"type": "number", "description": "set_sampling: nucleus mass."}));
    props.insert("seed".into(), json!({"type": ["integer", "null"], "minimum": 0, "description": "set_sampling: the same seed every turn, or null for one drawn per turn."}));
    props.insert("pace".into(), json!({"type": "boolean", "description": "set_sampling: pace replies at the model's N64 speed from now on (see chat_send's `pace`); a reply in flight follows at once (switched off, what it has queued is shown now). regenerate: for that reply only."}));
    props.insert("model".into(), json!({"type": "string", "description": "set_model: a model ID or directory."}));
    props.insert("variant".into(), variant_schema());
    props.insert("adapter".into(), lora_ops::adapter_prop_nullable("set_adapter: the Cart-LoRA adapter generated turns run under from now on (a path, see adapter_load; loaded if it is not yet), or null for the base model. Left out, the adapter stays and only `adapter_scale` changes."));
    props.insert("adapter_scale".into(), json!({"type": "number", "minimum": 0, "maximum": 2, "description": "set_adapter: the adapter's runtime intensity, 0..=2 (default 1 for a newly set adapter)."}));
    // set_config: the chat config fields. Raising ctx_cap asks the memory governor for the
    // extra bytes; lowering it gives them back.
    if let Some(cfg) = config_schema().get("properties").and_then(|p| p.as_object()) {
        for (k, v) in cfg {
            let mut v = v.clone();
            let d = v.get("description").and_then(|d| d.as_str()).unwrap_or("").to_string();
            v["description"] = json!(format!("set_config: {d}"));
            props.insert(k.clone(), v);
        }
    }
    json!({"type": "object", "description": "Arguments of the edit op; each op reads its own, as listed under `op`. set_config takes the chat config fields; a raised ctx_cap is admitted by the memory governor like any reservation (mem_guard and the session's policy apply) and a lowered one releases.", "properties": props})
}

pub fn chat_edit_schema() -> Value {
    json!({
        "type": "object",
        "properties": {
            "session_id": {"type": "string", "description": "A chat session from chat_open or chat_load."},
            "op": {
                "type": "string",
                "enum": EDIT_OPS,
                "description": "undo (drop the last turn, restore memory; the result's `undone.user` is its message); regenerate {pace?} (undo + rerun the last message, streamed like chat_send); clear_turns; new_boot (power cycle: transcript and KV gone, memory kept, boot + 1); clear_memory; set_name {name}; set_nick {nick}; adjust_rel {aff?, trust?, play?, wired?} deltas; set_rel {affinity?, trust?, playfulness?, wired_sync?} absolute; set_mood {mood} or {step}; upsert_memory {kind, key?, text, importance?, valence?, pinned?} or {line, importance?, valence?, pinned?}; forget {key}; delete_memory {index}; pin {index} toggles; set_config {…chat config fields}; set_sampling {temperature?, top_p?, seed?, pace?}; set_model {model, variant?} (refused with adapter_incompatible when the session's adapter does not fit the new model); set_adapter {adapter?, adapter_scale?} (a path, or null for the base model; a change of adapter or of intensity empties the KV cache, so the next turn re-primes); script_reply {text} (replace the last reply with a text of yours in one step: the state from before that turn is restored and the text is processed exactly as model output; the result has the `turn`, and `replaced {turn}` when the reply it replaced can be recorded as a pair with chat_flag {scope: \"replaced\"}); delete_episode {index}; delete_tool {key}; release (give the KV cache and its memory reservation back and keep the conversation: the next generated turn asks for the reservation again and re-primes). undo, regenerate, script_reply, clear_turns, new_boot, clear_memory, set_model, set_adapter and release wait for a reply in flight; the others act at once, also during one."
            },
            "args": edit_args_schema()
        },
        "required": ["session_id", "op"],
        "additionalProperties": false
    })
}

pub fn chat_edit(ctx: &Ctx, a: Value, ctl: &JobCtl) -> Result<Value> {
    let a: ChatEditArgs = args(a)?;
    let session = ctx.chats.get(&a.session_id)?;
    let stream = Stream::of(ctx, &a.session_id);
    // an edit that takes the conversation as a whole (its turns, its KV cache, its model)
    // has it idle: it waits for a reply in flight. The others act at once, also during one.
    let gate = gate(&session);
    let mut kv = IDLE_EDITS.contains(&a.op.as_str()).then(|| lock(&gate));
    let ea = a.args.clone().unwrap_or_else(|| json!({}));
    if !ea.is_object() {
        return Err(bad("args must be an object"));
    }
    let str_arg = |k: &str| ea.get(k).and_then(|v| v.as_str()).map(str::to_string).ok_or_else(|| bad(format!("{}: args.{k} (string) is required", a.op)));
    let int_arg = |k: &str| -> Result<Option<i64>> {
        match ea.get(k) {
            None | Some(Value::Null) => Ok(None),
            Some(v) => v.as_i64().map(Some).ok_or_else(|| bad(format!("{}: args.{k} must be an integer", a.op))),
        }
    };
    let index_arg = || ea.get("index").and_then(|v| v.as_u64()).map(|v| v as usize).ok_or_else(|| bad(format!("{}: args.index (integer) is required", a.op)));
    let pace_arg = || -> Result<Option<bool>> {
        match ea.get("pace") {
            None => Ok(None),
            Some(v) => v.as_bool().map(Some).ok_or_else(|| bad(format!("{}: args.pace must be true or false", a.op))),
        }
    };
    let mut turn = None;
    if a.op == "regenerate" {
        // undo, then the last message again: the session is free while the reply is generated
        let pace = pace_arg()?;
        let (user, log_start, seed, scope) = {
            let mut s = lock(&session);
            // (what would keep the reply from being generated comes before the turn is taken back)
            if !s.conv.turns.is_empty() {
                if s.hold.is_none() && ctl.cancelled() {
                    return Err(anyhow::Error::new(Cancelled));
                }
                s.reserve(ctx)?;
            }
            let user = s.conv.undo().ok_or_else(|| anyhow!("nothing to regenerate"))?;
            (user, s.conv.log.len(), s.seed.unwrap_or_else(draw_seed), s.scope.clone())
        };
        let _scope = guard::enter_session(&scope);
        if let Some(kv) = kv.as_mut() {
            run_turn(ctx, &session, kv, Some(&stream), &user, None, seed, pace, ctl)?;
        }
        turn = Some(last_turn(ctx, &lock(&session), log_start)?);
    }
    // what an edit adds to the state it answers with, and what it leaves to do once the
    // session is unlocked again
    let mut extra: Vec<(&str, Value)> = Vec::new();
    let (mut show_queued, mut released) = (false, false);
    let mut held = lock(&session);
    let s = &mut *held;
    let _scope = guard::enter_session(&s.scope);
    let mut model = s.model.clone();
    match a.op.as_str() {
        "undo" => {
            let user = s.conv.undo().ok_or_else(|| anyhow!("nothing to undo"))?;
            extra.push(("undone", json!({"user": user})));
        }
        // (done above, with the session unlocked)
        "regenerate" => {}
        "script_reply" => {
            let text = str_arg("text")?;
            if text.is_empty() {
                return Err(bad("script_reply: args.text is Lain's reply, e.g. \"<mood:blush>h-hi...<mem:name=Kirt>\""));
            }
            if s.conv.turns.is_empty() {
                return Err(anyhow!("script_reply: send a user message first"));
            }
            // a reply is being replaced: the pair (that reply rejected, this text chosen)
            // is made now, from the turn as it still is, and written only when asked for
            let pair = replaced_record(ctx, s, &text);
            s.replaced = None;
            // (a prompt that no longer fits is said on the turn, as for any turn)
            let _ = s.conv.script_reply(&ctx.tok, &text);
            if let Some(t) = s.conv.turns.last() {
                let log_start = s.conv.log.len().saturating_sub(t.capture.events.len());
                turn = Some(last_turn(ctx, s, log_start)?);
                if let Some(rec) = pair.filter(|_| t.notice.is_none()) {
                    s.replaced = Some((turn_key(t), Box::new(rec)));
                    extra.push(("replaced", json!({"turn": s.conv.turns.len() - 1})));
                }
            }
        }
        "clear_turns" => {
            s.conv.clear_turns();
            if let Some(kv) = kv.as_mut() {
                **kv = None;
            }
        }
        "new_boot" => {
            s.conv.new_boot();
            if let Some(kv) = kv.as_mut() {
                **kv = None;
            }
        }
        "release" => {
            if let Some(kv) = kv.as_mut() {
                s.release(ctx, kv);
            }
            released = true;
        }
        "clear_memory" => {
            let boot = s.conv.memory.current_boot;
            s.conv.memory.clear(boot);
            s.conv.mood = 0;
        }
        "set_name" => match ea.get("name") {
            Some(Value::Null) => s.conv.memory.user_name.clear(),
            _ => s.conv.memory.set_name(&str_arg("name")?),
        },
        "set_nick" => match ea.get("nick") {
            Some(Value::Null) => s.conv.memory.user_nick.clear(),
            _ => s.conv.memory.set_nick(&str_arg("nick")?),
        },
        "adjust_rel" => {
            let d = |k: &str| int_arg(k).map(|v| v.unwrap_or(0) as i32);
            s.conv.memory.adjust_rel(d("aff")?, d("trust")?, d("play")?, d("wired")?);
        }
        "set_rel" => {
            // absolute values, clamped as the C does
            let m = &mut s.conv.memory;
            if let Some(x) = int_arg("affinity")? {
                m.affinity = x.clamp(-100, 100) as i16;
            }
            if let Some(x) = int_arg("trust")? {
                m.trust = x.clamp(-100, 100) as i16;
            }
            if let Some(x) = int_arg("playfulness")? {
                m.playfulness = x.clamp(-100, 100) as i16;
            }
            if let Some(x) = int_arg("wired_sync")? {
                m.wired_sync = x.clamp(0, 100) as u8;
            }
        }
        "set_mood" => {
            // a step from the expression as it is (the list wraps), or the expression itself
            let step = int_arg("step")?;
            s.conv.mood = match (ea.get("mood"), step) {
                (Some(_), Some(_)) => return Err(bad("set_mood: give args.mood or args.step, not both")),
                (None, Some(d)) => (s.conv.mood as i64 + d.rem_euclid(MOODS.len() as i64)).rem_euclid(MOODS.len() as i64) as usize,
                (None, None) => return Err(bad("set_mood: args.mood is required")),
                (Some(v), None) => match (v.as_str(), v.as_u64()) {
                    (Some(name), _) => MOODS.iter().position(|n| n.eq_ignore_ascii_case(name)).ok_or_else(|| bad(format!("unknown mood {name:?}; one of: {}", MOODS.join(", "))))?,
                    (_, Some(i)) if (i as usize) < MOODS.len() => i as usize,
                    _ => return Err(bad("set_mood: args.mood is one of the 26 expression names or an index")),
                },
            };
        }
        "upsert_memory" => {
            let (kind, key, text) = match ea.get("line") {
                // the entry as one line: `kind:key=text`
                Some(line) => {
                    if ["kind", "key", "text"].iter().any(|k| ea.get(*k).is_some()) {
                        return Err(bad("upsert_memory: give args.line or args.kind, args.key and args.text, not both"));
                    }
                    let usage = || bad("upsert_memory: args.line is kind:key=text with kind in fact, like, dislike, episode, bond, note");
                    let line = line.as_str().ok_or_else(usage)?;
                    let (kind, rest) = line.split_once(':').ok_or_else(usage)?;
                    let (key, text) = rest.split_once('=').ok_or_else(usage)?;
                    (Kind::parse(kind.trim()).ok_or_else(usage)?, key.trim().to_string(), text.trim().to_string())
                }
                None => {
                    let kind = ea.get("kind").and_then(|v| v.as_str()).and_then(Kind::parse).ok_or_else(|| bad("upsert_memory: args.kind is fact, like, dislike, episode, bond or note"))?;
                    (kind, ea.get("key").and_then(|v| v.as_str()).unwrap_or("").to_string(), str_arg("text")?)
                }
            };
            let importance = int_arg("importance")?.unwrap_or(7) as i32;
            let valence = int_arg("valence")?.unwrap_or(0) as i32;
            let flags = if ea.get("pinned").and_then(|v| v.as_bool()).unwrap_or(false) { FLAG_PINNED } else { 0 };
            if s.conv.memory.upsert(kind, &key, &text, importance, valence, flags) < 0 {
                return Err(anyhow!("upsert_memory rejected (empty text, slur guard, or every slot locked)"));
            }
        }
        "forget" => {
            if !s.conv.memory.forget_key(&str_arg("key")?) {
                return Err(anyhow!("forget: no unlocked memory with that key"));
            }
        }
        "delete_memory" => {
            if !s.conv.memory.delete_index(index_arg()?) {
                return Err(anyhow!("delete_memory: no such entry"));
            }
        }
        "pin" => {
            if !s.conv.memory.toggle_pin(index_arg()?) {
                return Err(anyhow!("pin: no such entry"));
            }
        }
        "delete_episode" => {
            // `episodes` lists the newest first
            let (i, n) = (index_arg()?, s.conv.memory.episodes.len());
            if i >= n {
                return Err(anyhow!("delete_episode: no such episode"));
            }
            s.conv.memory.episodes.remove(n - 1 - i);
        }
        "delete_tool" => {
            let key = str_arg("key")?;
            let at = s.conv.memory.tools.iter().position(|(k, _)| *k == key).ok_or_else(|| anyhow!("delete_tool: no tool state with that key"))?;
            s.conv.memory.tools.remove(at);
        }
        "set_config" => {
            // checked on a copy: a change of the context cap goes through the governor
            // first, and a refusal leaves the session as it was
            let mut cfg = s.conv.cfg.clone();
            apply_config(&mut cfg, &ea)?;
            if cfg.ctx_cap != s.conv.cfg.ctx_cap {
                let label = hold_label(&s.entry.id);
                match s.hold.as_mut() {
                    Some(hold) => ctx.resize_session(hold, &model, cfg.ctx_cap, &label)?,
                    // released: nothing to resize, but a cap that could not be reserved is
                    // refused now and not at the next turn
                    None if cfg.ctx_cap > s.conv.cfg.ctx_cap => drop(ctx.hold_sessions(&model, cfg.ctx_cap, 1, &label)?),
                    None => {}
                }
            }
            s.conv.cfg = cfg;
        }
        "set_sampling" => {
            if let Some(v) = ea.get("temperature") {
                s.sample.temperature = v.as_f64().ok_or_else(|| bad("set_sampling: temperature must be a number"))? as f32;
            }
            if let Some(v) = ea.get("top_p") {
                s.sample.top_p = v.as_f64().ok_or_else(|| bad("set_sampling: top_p must be a number"))? as f32;
            }
            if let Some(v) = ea.get("seed") {
                s.seed = if v.is_null() { None } else { Some(v.as_u64().ok_or_else(|| bad("set_sampling: seed must be a non-negative integer or null"))?) };
            }
            if let Some(on) = pace_arg()? {
                s.pace = on;
                // a reply in flight follows: switched on, its next token is shown as it
                // comes and the ones after it at the pace; switched off, what it has
                // queued is shown now (below, once the session is unlocked)
                if let Some(l) = s.live.as_mut().filter(|l| l.pace != on) {
                    l.pace = on;
                    l.credit_from = None;
                    show_queued = !on && l.laned;
                }
            }
        }
        "set_model" => {
            let variant: Option<VariantArg> = match ea.get("variant") {
                None | Some(Value::Null) => None,
                Some(v) => Some(serde_json::from_value(v.clone()).map_err(|e| bad(format!("set_model: variant: {e}")))?),
            };
            let (entry, m) = ctx.model(&str_arg("model")?)?;
            let (quant, top_k) = resolve_variant(&m, &variant)?;
            // the session's adapter must fit the new model too; refused, nothing changes
            if let Some(ad) = &s.adapter {
                lora_ops::check_compatible(ad, &m, &entry.id)?;
            }
            // the new model's KV cache is reserved before the old reservation is let go
            // (a released session has none, and asks at its next turn). The same model
            // again, for another variant of it, keeps the reservation it has: the cache
            // is the same size, and a second one would stand on the books beside it for
            // that moment (and could be refused for it)
            if s.hold.is_some() && !Arc::ptr_eq(&m, &s.model) {
                s.hold = Some(ctx.hold_sessions(&m, s.conv.cfg.ctx_cap, 1, &hold_label(&entry.id))?);
            }
            s.model = m.clone();
            s.entry = entry;
            s.quant = quant;
            s.top_k = top_k;
            model = m;
        }
        "set_adapter" => {
            let scale = match ea.get("adapter_scale") {
                None | Some(Value::Null) => None,
                Some(v) => Some(v.as_f64().ok_or_else(|| bad("set_adapter: args.adapter_scale must be a number"))?),
            };
            let next = match ea.get("adapter") {
                // only the intensity changes
                None => match (&s.adapter, scale) {
                    (Some(cur), Some(_)) => Some(lora_ops::Active { handle: cur.handle.clone(), scale: lora_ops::parse_scale(scale)? }),
                    (None, Some(_)) => return Err(bad("set_adapter: adapter_scale needs an adapter (the session has none)")),
                    (_, None) => return Err(bad("set_adapter: give args.adapter (a path, or null for the base model) and / or args.adapter_scale")),
                },
                Some(Value::Null) => {
                    if scale.is_some() {
                        return Err(bad("set_adapter: adapter_scale needs an adapter"));
                    }
                    None
                }
                Some(Value::String(path)) => lora_ops::activate(ctx, Some(path), scale, &model, &s.entry.id)?,
                Some(_) => return Err(bad("set_adapter: args.adapter must be a path or null")),
            };
            // The KV cache was computed under the adapter and intensity in force until now:
            // `chat::run_turn_adapted` starts the next turn from an empty cache when either
            // differs. The transcript, the memory and the reservation stay.
            s.adapter = next;
        }
        other => return Err(bad(format!("unknown chat_edit op {other:?}; one of: {}", EDIT_OPS.join(", ")))),
    }
    let mut out = state_json(ctx, s, &model, &[], None);
    out["session_id"] = json!(a.session_id);
    if let Some(t) = turn {
        out["turn"] = t;
    }
    for (key, value) in extra {
        out[key] = value;
    }
    let out = ctx.finish("chat_edit", out, &[&s.entry]);
    drop(held);
    if show_queued {
        ctx.bus.repace(&stream.topic, Duration::ZERO);
    }
    if released {
        // what was waiting for memory may fit now
        ctx.jobs.wake();
    }
    stream.publish("changed", json!({"what": a.op}));
    Ok(out)
}

/// Before `script_reply` replaces the last reply: the record that pairs it (rejected) with
/// `replacement` (chosen), a flag of scope `reply`, label `bad`, with the replacement as the
/// corrected reply. `None` when there is no reply to replace: no turn, a turn the composer
/// refused, an empty reply, or the same text.
fn replaced_record(ctx: &Ctx, s: &ChatSession, replacement: &str) -> Option<FlagRecord> {
    let last = s.conv.turns.last()?;
    if last.open || last.notice.is_some() || last.raw.trim().is_empty() || last.raw.trim() == replacement.trim() {
        return None;
    }
    let verdict = Verdict { corrected_reply: Some(replacement.to_string()), ..Verdict::new(Label::Bad) };
    flag::flag_chat(&s.conv, &ctx.tok, &ChatFlagRequest { scope: Scope::Reply, turn: None, verdict, source: ctx.origin().to_string(), model: None }).ok()
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct ChatCloseArgs {
    session_id: String,
}

pub fn chat_close_schema() -> Value {
    json!({"type": "object", "properties": {"session_id": {"type": "string", "description": "The chat session to close."}}, "required": ["session_id"], "additionalProperties": false})
}

pub fn chat_close(ctx: &Ctx, a: Value, _ctl: &JobCtl) -> Result<Value> {
    let a: ChatCloseArgs = args(a)?;
    let removed = ctx.chats.sessions.lock().unwrap().remove(&a.session_id);
    let closed = removed.is_some();
    // Its reservation is released when the last holder of the session lets go. When that is
    // here, the KV cache it really allocated is freed now and credited with the governor:
    // the OS number shows it only at its next sample.
    if let Some(session) = removed {
        let mark = ctx.governor.mark_release();
        if let Ok(s) = Arc::try_unwrap(session) {
            let s = s.into_inner().unwrap_or_else(|p| p.into_inner());
            let fitted = s.hold.as_ref().map(|h| h.fitted()).unwrap_or(false);
            let kv_bytes = if fitted { lock(&s.kv).as_ref().map(|k| k.session.resident_bytes() as u64).unwrap_or(0) } else { 0 };
            drop(s);
            ctx.governor.credit_released(mark, kv_bytes);
        }
    }
    ctx.jobs.wake();
    if closed {
        Stream::of(ctx, &a.session_id).publish("changed", json!({"what": "close"}));
    }
    Ok(ctx.finish("chat_close", json!({"session_id": a.session_id, "closed": closed}), &[]))
}

// ---- session save / load -----------------------------------------------------------------

pub fn chat_save_schema() -> Value {
    json!({
        "type": "object",
        "properties": {
            "session_id": {"type": "string", "description": "A chat session from chat_open or chat_load."},
            "path": {"type": "string", "description": "The file to write (lain-eval/chat-session/v1, docs/chat-lab.md)."},
            "note": {"type": "string", "description": "Free text kept in the file."}
        },
        "required": ["session_id", "path"],
        "additionalProperties": false
    })
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct ChatSaveArgs {
    session_id: String,
    path: String,
    #[serde(default)]
    note: Option<String>,
}

/// `chat_save`: the session as `chat::session::SessionFile`.
pub fn chat_save(ctx: &Ctx, a: Value, _ctl: &JobCtl) -> Result<Value> {
    let a: ChatSaveArgs = args(a)?;
    let session = ctx.chats.get(&a.session_id)?;
    // a reply in flight is waited for: the file holds whole turns
    let gate = gate(&session);
    let _idle = lock(&gate);
    let s = lock(&session);
    let mut file = s.conv.to_session().map_err(|e| anyhow!("{e}"))?;
    file.note = a.note.unwrap_or_default();
    let path = registry::expand_home(&a.path);
    if let Some(dir) = path.parent() {
        std::fs::create_dir_all(dir).with_context(|| format!("creating {}", dir.display()))?;
    }
    file.save(&path).map_err(|e| anyhow!("{e}"))?;
    let mut out = json!({"session_id": a.session_id, "path": path.display().to_string(), "file_schema": file.schema, "turns": file.turns.len(), "model_id": s.entry.id});
    // The session-file format is frozen and has no adapter field: say what was left out
    // rather than let a reloaded session pass for the same run.
    let adapted_turns = s.conv.turns.iter().filter(|t| t.capture.adapter.is_some()).count();
    if s.adapter.is_some() || adapted_turns > 0 {
        out["adapter_saved"] = json!(false);
        out["adapter_left_out"] = json!({
            "session_adapter": s.adapter.as_ref().map(|ad| ad.json()),
            "turns_generated_under_an_adapter": adapted_turns,
            "note": "The chat session file (lain-eval/chat-session/v1) has no adapter field, so the adapter was not written: chat_load reopens this conversation on the base model (set the adapter again with chat_edit {op: \"set_adapter\"}), and a restored turn no longer says which adapter generated it beyond its log line `#N adapter: ...` (name, payload format, intensity, file SHA-256), which chat_flag reads back when the file is flagged.",
        });
    }
    Ok(ctx.finish("chat_save", out, &[&s.entry]))
}

pub fn chat_load_schema() -> Value {
    let mut p = serde_json::Map::new();
    p.insert("path".into(), json!({"type": "string", "description": "A file written by chat_save."}));
    p.insert("model".into(), json!({"type": "string", "description": "A model ID or a model directory to continue the conversation on."}));
    p.insert("variant".into(), variant_schema());
    sampling_props(&mut p);
    json!({"type": "object", "properties": p, "required": ["path", "model"], "additionalProperties": false})
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct ChatLoadArgs {
    path: String,
    model: String,
    #[serde(default)]
    variant: Option<VariantArg>,
    #[serde(default)]
    temperature: Option<f32>,
    #[serde(default)]
    top_p: Option<f32>,
    #[serde(default)]
    seed: Option<u64>,
}

/// `chat_load`: a new session whose config, memory, transcript and counters come from the
/// file. The KV cache starts empty (the next turn primes it).
pub fn chat_load(ctx: &Ctx, a: Value, _ctl: &JobCtl) -> Result<Value> {
    let a: ChatLoadArgs = args(a)?;
    let path = registry::expand_home(&a.path);
    let file = chat::session::SessionFile::load(&path).map_err(|e| anyhow!("{}: {e}", path.display()))?;
    let conv = Conversation::from_session(&file).map_err(|e| anyhow!("{}: {e}", path.display()))?;
    let (entry, model) = ctx.model(&a.model)?;
    let (quant, top_k) = resolve_variant(&model, &a.variant)?;
    let hold = ctx.hold_sessions(&model, conv.cfg.ctx_cap, 1, &hold_label(&entry.id))?;
    let scope = ctx.governor.session(hold_label(&entry.id));
    scope.set_policy(guard::current().invocation);
    // a session file carries no adapter (see chat_save): the session starts on the base model
    let sample = SampleParams { temperature: a.temperature.unwrap_or(0.7), top_p: a.top_p.unwrap_or(0.9) };
    let s = ChatSession::new(entry.clone(), model.clone(), (quant, top_k), conv, sample, a.seed, Some(hold), scope, None);
    let id = format!("chat-{}-{:04x}", ctx.chats.next.fetch_add(1, Ordering::Relaxed) + 1, draw_seed() & 0xffff);
    let out = json!({
        "session_id": id,
        "model_id": entry.id,
        "variant": variant_json(&model, s.quant, s.top_k),
        "config": config_json(&s.conv.cfg),
        "seq_len": model.capacity(),
        "beyond_seq_len": s.conv.cfg.ctx_cap > model.capacity(),
        "turns": s.conv.turns.len(),
        "loaded_from": path.display().to_string(),
        "note": file.note,
    });
    ctx.chats.sessions.lock().unwrap().insert(id, Arc::new(Mutex::new(s)));
    Ok(ctx.finish("chat_load", out, &[&entry]))
}
