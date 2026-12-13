//! Chat on the bus: a reply streamed and paced on `chat:<session_id>`, the State panel's
//! rows as `chat_state {include: ["panel"]}`, the edits a chat view makes as `chat_edit`
//! ops (`script_reply`, `release`, ...), and the flag of a replaced reply.
//!
//! Each behaviour is one test body, run through every door (`chat_tests!` below: in
//! process and over MCP, and over the web once that door exists). What a body compares a
//! session with is `TuiChat`: the terminal UI's own chat (its worker, `on_chat`, the reveal
//! loop of `chat_tick`, `chat_stop`, `flag_offer_prepare`, the computed rows of `side_rows`)
//! written out here from the library's parts, so that a conversation through the ops is
//! held against what the terminal UI produces for the same model, messages, seeds and
//! settings. `the_tui_chat_is_what_was_written_out_here` keeps that copy honest for as
//! long as the terminal UI has a chat worker of its own.
//!
//! Hermetic and independent of the machine: the fixture root; the memory guard pinned (a
//! fixed probe in process, `TACHIBANA_MEM_GUARD=off` for the spawned binary); a fixed seed
//! for every generated turn; files only under each door's temporary directory; the test of
//! pacing that asserts exact times runs on a manual clock.

mod common;

use common::doors::{self, as_read, scrub, scrub_events, Door, InProcess, Mcp, Outcome};
use serde_json::{json, Value};
use std::collections::VecDeque;
use std::sync::atomic::AtomicBool;
use std::sync::{Arc, OnceLock};
use std::time::{Duration, Instant};
use tachibana::agent::{MAX_ENTRIES, MAX_EPISODES, MOODS};
use tachibana::bus::{self, Caller, Clock, Event, ManualClock};
use tachibana::chat::{self, ChatConfig, ChatEvent, Conversation, KvState, RunParams, Stop, N_SPECIALS};
use tachibana::flag::{self, ChatFlagRequest, FlagRecord, Label, Scope, Verdict};
use tachibana::model::{Model, QuantMode};
use tachibana::ops::{self, Ctx};
use tachibana::resources::{self, FixedProbe, Governor, GovernorConfig};
use tachibana::sample::{SampleParams, TokenStat};
use tachibana::settings::{self, Settings};
use tachibana::tok::Utf8Stream;

const GIB: u64 = 1 << 30;
const MODEL: &str = "tiny-dense";
/// The fixture model's N64 speed (`n64_tps` of its entry): the pace of a paced reply.
const N64_TPS: f64 = 30.0;
/// A seed whose reply to the second message of `pacing_on_a_manual_clock` ends with a stop
/// token (most replies of the fixture model run to their cap).
const STOPS: u64 = 17;
/// A reply with every kind of tag the protocol has.
const TAGGED: &str = "<mood:blush>h-hi...<mem:name=Kirt><mem:like:n64=likes N64><rel:aff=+5,trust=+2><tool:outfit=cyberia>";

// ---- contexts that do not depend on the machine ------------------------------------------------

/// A machine with room for everything, whatever the real one has free.
fn roomy() -> (Arc<FixedProbe>, Governor) {
    let probe = Arc::new(FixedProbe::machine(64 * GIB, 32 * GIB, 8));
    let cfg = GovernorConfig { headroom_bytes: Some(0), safety_factor: 1.0, worker_overhead_bytes: 0, probe_ttl_ms: 0, ..Default::default() };
    (probe.clone(), Governor::new(probe, cfg, None))
}

/// The context of the user's own front end (built-in settings, every scope readable, the
/// fixture root named on the command line), on `governor` and, when given, a manual clock.
fn ctx_on(governor: Governor, clock: Option<Arc<ManualClock>>) -> Arc<Ctx> {
    let ctx = match clock {
        Some(clock) => Ctx::open_with_clock(doors::root(), governor, clock),
        None => Ctx::open_with(doors::root(), governor),
    }
    .expect("the fixture root opens");
    let mut s = Settings::builtin();
    s.capture_env(&|_| None);
    s.outrank(settings::key::MODELS_ROOT, json!(doors::root().to_str().unwrap()), settings::Source::CommandLine);
    ctx.set_settings(s);
    ctx
}

fn in_process(tag: &str) -> InProcess {
    InProcess::on(ctx_on(roomy().1, None), Caller::tui(doors::IN_PROCESS_CLIENT), doors::door_dir("in-process", tag))
}

/// The spawned binary with the memory guard switched off, the documented way: no load of a
/// test waits for or is refused by what the machine has free.
fn mcp(tag: &str) -> Mcp {
    Mcp::start(tag, &[], &[(resources::ENV_GUARD, "off")])
}

/// Each behaviour once per door, on contexts whose memory guard cannot refuse.
macro_rules! chat_tests {
    ($($name:ident => $body:path),* $(,)?) => {
        $(
            mod $name {
                #[allow(unused_imports)]
                use super::*;
                #[test]
                fn in_process() {
                    let mut door = super::in_process(stringify!($name));
                    $body(&mut door);
                }
                #[test]
                fn mcp() {
                    let mut door = super::mcp(stringify!($name));
                    $body(&mut door);
                }
                $crate::web_door_test!($name, $body);
            }
        )*
    };
}

// ---- what the terminal UI's chat does ----------------------------------------------------------

/// The context the reference side of every comparison runs on.
fn reference() -> &'static Arc<Ctx> {
    static CTX: OnceLock<Arc<Ctx>> = OnceLock::new();
    CTX.get_or_init(|| ctx_on(roomy().1, None))
}

/// What `ChatUi::done` keeps of the worker's last word.
struct Finished {
    stop: Stop,
    shifts: usize,
    ctx_used: usize,
    gen_seconds: f64,
}

/// The chat of the terminal UI, as far as a conversation goes: `ChatUi` and the parts of
/// `App` its chat reads (the model, the precision, the sampling, the pace switch).
struct TuiChat {
    model: Arc<Model>,
    conv: Conversation,
    kv: Option<KvState>,
    pending: VecDeque<TokenStat>,
    reveal_credit: f64,
    done: Option<Finished>,
    turn_seed: u64,
    turn_n64_tps: Option<f64>,
    turn_stop_ids: Vec<u32>,
    n64_pace: bool,
}

impl TuiChat {
    /// A chat on `model` whose conversation starts with `config` over the model's defaults,
    /// as `chat_open {config}` and the chat view's settings both make one.
    fn new(model: &str, config: Value) -> Self {
        let (entry, model) = reference().model(model).unwrap();
        let mut cfg = ChatConfig::for_model(&model.cfg);
        ops::chat_ops::apply_config(&mut cfg, &config).unwrap();
        Self { model, conv: Conversation::new(cfg), kv: None, pending: VecDeque::new(), reveal_credit: 0.0, done: None, turn_seed: 0, turn_n64_tps: entry.n64_tps, turn_stop_ids: Vec::new(), n64_pace: false }
    }

    /// `App::chat_start`, and the worker thread it spawns: the turn begins, and
    /// `chat::run_turn` runs on the composed prompt. Returns what the worker sent, in order
    /// (`Msg::Chat`); empty when the composer refused the turn.
    fn start(&mut self, msg: &str, seed: u64) -> Vec<ChatEvent> {
        let tok = &reference().tok;
        let Ok(prep) = self.conv.begin_user_turn(tok, msg) else { return Vec::new() };
        let cfg = &self.conv.cfg;
        let params = RunParams { quant: QuantMode::N64, top_k: None, kv_mode: cfg.kv_mode, ctx_cap: cfg.ctx_cap, max_new: prep.max_new, stop: cfg.stop.ids(), sample: SampleParams { temperature: 0.7, top_p: 0.9 }, seed };
        self.pending.clear();
        self.done = None;
        self.reveal_credit = 0.0;
        self.turn_seed = seed;
        self.turn_stop_ids = params.stop.clone();
        let mut sent = Vec::new();
        chat::run_turn(&mut self.kv, &self.model, &params, &prep.tokens, &AtomicBool::new(false), |ev| sent.push(ev));
        sent
    }

    /// `App::on_chat`.
    fn on_chat(&mut self, ev: ChatEvent) {
        match ev {
            ChatEvent::Primed { reused, fed, seconds } => self.conv.set_prime(reused, fed, seconds, self.turn_seed),
            ChatEvent::Token { stat, .. } => self.pending.push_back(stat),
            ChatEvent::Done { stop, shifts, ctx_used, gen_seconds, .. } => self.done = Some(Finished { stop, shifts, ctx_used, gen_seconds }),
            ChatEvent::Prime { .. } | ChatEvent::Shift { .. } => {}
        }
    }

    /// `App::chat_tick`: reveals queued tokens and closes the turn once the worker is done
    /// and the queue is empty.
    fn tick(&mut self, dt: f64) {
        if !self.conv.busy() {
            self.reveal_credit = 0.0;
            return;
        }
        let tok = &reference().tok;
        match (self.n64_pace, self.turn_n64_tps) {
            (true, Some(tps)) if tps > 0.0 => {
                self.reveal_credit += dt * tps;
                if self.pending.is_empty() {
                    self.reveal_credit = self.reveal_credit.min(1.0);
                }
            }
            _ => self.reveal_credit = f64::INFINITY,
        }
        while self.reveal_credit >= 1.0 {
            let Some(stat) = self.pending.pop_front() else { break };
            if self.turn_stop_ids.contains(&stat.id) {
                continue; // the stop token ends the reply; it is not part of it
            }
            self.conv.reveal(tok, &stat);
            if self.reveal_credit.is_finite() {
                self.reveal_credit -= 1.0;
            }
        }
        if self.pending.is_empty() {
            if let Some(d) = self.done.take() {
                self.conv.set_done(d.shifts, d.ctx_used, d.gen_seconds);
                self.conv.finish_turn(d.stop);
            }
        }
    }

    /// `App::chat_stop` (`chat_close_turn`): the open turn closes with what has been shown;
    /// queued tokens are dropped, so their tags never run.
    fn stop(&mut self) {
        self.pending.clear();
        self.done = None;
        self.reveal_credit = 0.0;
        if self.conv.busy() {
            self.conv.finish_turn(Stop::Cancelled);
        }
    }

    /// One whole turn with pacing off: everything the worker sent is shown at the next tick.
    fn turn(&mut self, msg: &str, seed: u64) {
        for ev in self.start(msg, seed) {
            self.on_chat(ev);
        }
        self.tick(0.0);
        assert!(!self.conv.busy());
    }

    /// A turn that is stopped when `shown` tokens of its reply have been revealed.
    fn turn_stopped_at(&mut self, msg: &str, seed: u64, shown: usize) {
        for ev in self.start(msg, seed) {
            self.on_chat(ev);
        }
        let tok = &reference().tok;
        while self.conv.turns.last().unwrap().stats.generated < shown {
            let stat = self.pending.pop_front().expect("the reply is longer than what was shown");
            assert!(!self.turn_stop_ids.contains(&stat.id));
            self.conv.reveal(tok, &stat);
        }
        self.stop();
    }

    /// `App::chat_send` with a reply typed by the user (`Conversation::scripted_turn`, what
    /// `chat_send {scripted_reply}` runs too).
    fn scripted(&mut self, msg: &str, reply: &str) {
        let _ = self.conv.scripted_turn(&reference().tok, msg, reply);
    }

    /// `App::flag_offer_prepare`: before Ctrl-Y replaces the last reply, the record that
    /// pairs the original (rejected) with `replacement` (chosen).
    fn offer(&self, replacement: &str) -> Option<FlagRecord> {
        let last = self.conv.turns.last()?;
        if last.open || last.notice.is_some() || last.raw.trim().is_empty() || last.raw.trim() == replacement.trim() {
            return None;
        }
        let verdict = Verdict { corrected_reply: Some(replacement.to_string()), ..Verdict::new(Label::Bad) };
        flag::flag_chat(&self.conv, &reference().tok, &ChatFlagRequest { scope: Scope::Reply, turn: None, verdict, source: "tui".into(), model: None }).ok()
    }

    /// `App::chat_script`: the text becomes Lain's reply to the last user message.
    fn script(&mut self, text: &str) -> Option<FlagRecord> {
        self.stop();
        let offer = self.offer(text);
        self.conv.script_reply(&reference().tok, text).unwrap();
        offer
    }

    fn last(&self) -> &chat::Turn {
        self.conv.turns.last().expect("a turn")
    }

    /// The tokens of the last reply as a session publishes them: the piece is what the
    /// token adds to the raw reply.
    fn tokens(&self) -> Vec<Value> {
        let tok = &reference().tok;
        let mut utf8 = Utf8Stream::default();
        (self.last().capture.tokens.iter().enumerate())
            .map(|(i, t)| as_read(&json!({"index": i, "id": t.id, "piece": utf8.push(tok.decode_token(None, t.id)), "special": tok.is_special(t.id) && tok.is_control(t.id), "logprob": t.logprob, "entropy": t.entropy, "rank": t.rank})))
            .collect()
    }
}

/// The parts of the terminal UI's chat that `TuiChat` writes out, each as it stands in
/// `src/tui`. While the terminal UI has a chat worker of its own, a change to any of them
/// fails here, so the copy above (and the library's, in `src/ops/chat_ops.rs`) cannot
/// drift from it unseen. When the terminal UI has become a client of the chat ops, its
/// worker is gone and so is the need for the comparison.
#[test]
fn the_tui_chat_is_what_was_written_out_here() {
    let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("src/tui");
    let mut source = String::new();
    for f in std::fs::read_dir(&dir).expect("src/tui").flatten() {
        if f.path().extension().map(|e| e == "rs").unwrap_or(false) {
            source.push_str(&std::fs::read_to_string(f.path()).unwrap());
        }
    }
    if !source.contains("fn chat_tick(") {
        println!("the terminal UI has no chat worker of its own any more: it runs through the chat ops, and there is nothing left to hold the transcription against");
        return;
    }
    let flat = |s: &str| s.split_whitespace().collect::<Vec<_>>().join(" ");
    let source = flat(&source);
    let parts: [(&str, &str); 22] = [
        ("chat_start: the turn begins", "let prep = match self.chat.conv.begin_user_turn(&tok, &msg) {"),
        ("chat_start: the credit of a turn starts at nothing", "c.reveal_credit = 0.0; c.arrived = 0;"),
        ("chat_start: the worker", "chat::run_turn(&mut kv, &model, &params, &prep.tokens, &cancel, |ev| {"),
        ("chat_start: the reservation's label", "let label = format!(\"chat on {}\", model.id);"),
        ("on_chat: primed", "self.chat.conv.set_prime(reused, fed, seconds, seed);"),
        ("on_chat: a token is queued", "self.chat.pending.push_back(stat);"),
        ("on_chat: tok/s", "self.chat.mac_tps = self.chat.arrived as f64 / gen_seconds;"),
        ("chat_tick: the pace", "c.reveal_credit += dt * tps; if c.pending.is_empty() { c.reveal_credit = c.reveal_credit.min(1.0); }"),
        ("chat_tick: no pace", "_ => c.reveal_credit = f64::INFINITY,"),
        ("chat_tick: one token per credit, a stop token for nothing", "while c.reveal_credit >= 1.0 { let Some(stat) = c.pending.pop_front() else { break }; if c.turn_stop_ids.contains(&stat.id) { continue;"),
        ("chat_tick: a token is shown", "c.conv.reveal(&tok, &stat); if c.reveal_credit.is_finite() { c.reveal_credit -= 1.0; }"),
        ("chat_tick: the turn closes when the queue is empty", "if c.pending.is_empty() { if let Some(d) = c.done.take() { c.conv.set_done(d.shifts, d.ctx_used, d.gen_seconds); c.conv.finish_turn(d.stop);"),
        ("chat_close_turn: a stop keeps what was shown", "self.chat.pending.clear(); self.chat.done = None; self.chat.prime = None; self.chat.reveal_credit = 0.0; if self.chat.conv.busy() { self.chat.conv.finish_turn(Stop::Cancelled); }"),
        ("chat_script: the reply is replaced", "match self.chat.conv.script_reply(&tok, &text) {"),
        ("flag_offer_prepare: when there is a reply to replace", "if last.open || last.notice.is_some() || last.raw.trim().is_empty() || last.raw.trim() == replacement.trim() { return None; }"),
        ("flag_offer_prepare: the pair", "let verdict = Verdict { corrected_reply: Some(replacement.to_string()), ..Verdict::new(Label::Bad) };"),
        ("turn_key: a mark follows its turn", "(t.stats.prompt_tokens, t.stats.seed, &t.user, &t.raw).hash(&mut h);"),
        ("side_rows: the tier", "m.affinity as i32 * 2 + m.trust as i32"),
        ("side_rows: the card for the draft", "let card = app.chat.conv.card_for(&query);"),
        ("side_rows: the context in use", "let used = if s.ctx_used > 0 { s.ctx_used } else { s.prompt_tokens + s.generated };"),
        ("side_rows: the N64 KV cache", "let now = chat::n64_kv_bytes(mc, used.min(cap)) as f64 / 1024.0; let full = chat::n64_kv_bytes(mc, cap) as f64 / 1024.0;"),
        ("side_rows: the N64 estimates", "format!(\"first token {:.1} s, reply {:.1} s\", s.fed as f64 / tps, s.generated as f64 / tps)"),
    ];
    for (what, part) in parts {
        assert!(source.contains(&flat(part)), "the terminal UI's chat changed ({what}): bring `TuiChat` in tests/chat_bus.rs and the library's copy in src/ops/chat_ops.rs in line with it. Not found: {part}");
    }
}

// ---- helpers of the bodies ---------------------------------------------------------------------

fn ok(d: &mut dyn Door, op: &str, args: Value) -> Value {
    let what = format!("{} {op} {args}", d.name());
    d.call(op, args).ok(&what)
}

/// Opens a session on the fixture model with a fixed seed.
fn open(d: &mut dyn Door, config: Value) -> String {
    ok(d, "chat_open", json!({"model": MODEL, "config": config, "seed": 3}))["session_id"].as_str().expect("session_id").to_string()
}

fn send(d: &mut dyn Door, id: &str, user: &str, more: Value) -> Value {
    let mut args = json!({"session_id": id, "user": user});
    for (k, v) in more.as_object().unwrap() {
        args[k] = v.clone();
    }
    ok(d, "chat_send", args)
}

fn edit(d: &mut dyn Door, id: &str, op: &str, args: Value) -> Value {
    ok(d, "chat_edit", json!({"session_id": id, "op": op, "args": args}))
}

fn state(d: &mut dyn Door, id: &str, include: &[&str]) -> Value {
    ok(d, "chat_state", json!({"session_id": id, "include": include}))
}

/// The events of a session that this door has not handed out yet, up to the first that `until` holds for.
fn stream(d: &mut dyn Door, id: &str, until: &dyn Fn(&Event) -> bool) -> Vec<Event> {
    d.events(&[&bus::chat_topic(id)], until)
}

fn done(e: &Event) -> bool {
    e.kind == "done"
}

/// A result without what `Ctx::finish` wraps it in (schema, tool, time, provenance).
fn bare(result: &Value) -> Value {
    let mut v = result.clone();
    for k in ["schema", "tool", "generated_utc", "provenance"] {
        v.as_object_mut().unwrap().remove(k);
    }
    v
}

fn kinds(events: &[Event]) -> Vec<&'static str> {
    events.iter().map(|e| e.kind).collect()
}

fn of<'a>(events: &'a [Event], kind: &str) -> Vec<&'a Event> {
    events.iter().filter(|e| e.kind == kind).collect()
}

/// The `token` events as comparable rows: without what measures time.
fn token_rows(events: &[Event]) -> Vec<Value> {
    of(events, "token")
        .iter()
        .map(|e| {
            let mut t = e.data.clone();
            for k in ["gen_seconds", "mac_tps"] {
                assert!(t[k].is_number(), "a token carries {k}: {t}");
                t.as_object_mut().unwrap().remove(k);
            }
            t
        })
        .collect()
}

/// What a stream says a reply is: what the turn opened with (a prefill), the pieces of its
/// tokens and what closing it added; and the same of the visible text, which its tokens
/// added as their tags ran.
fn streamed_text(events: &[Event]) -> (String, String) {
    let opening = events.iter().rev().find(|e| e.kind == "changed" && e.data["open"] == true).map(|e| e.data.clone()).unwrap_or_default();
    let closing = of(events, "done").last().map(|e| e.data.clone()).unwrap_or_default();
    let raw: String = opening["raw"].as_str().into_iter().chain(of(events, "token").iter().map(|e| e.data["piece"].as_str().unwrap())).chain(closing["raw"].as_str()).collect();
    let visible: String = opening["visible"].as_str().into_iter().chain(of(events, "text").iter().map(|e| e.data["visible"].as_str().unwrap())).chain(closing["visible"].as_str()).collect();
    (raw, visible)
}

/// A turn as `chat_send` returns it against the turn the terminal UI's chat has for the
/// same conversation: its text, what it did, and every figure that does not measure time.
fn same_turn(d: &dyn Door, got: &Value, want: &TuiChat) {
    let (t, tok) = (want.last(), &reference().tok);
    let st = &t.stats;
    let what = format!("{}: {got}", d.name());
    assert_eq!((got["index"].as_u64(), got["user"].as_str(), got["visible"].as_str(), got["raw"].as_str()), (Some(want.conv.turns.len() as u64), Some(t.user.as_str()), Some(t.visible.as_str()), Some(t.raw.as_str())), "{what}");
    assert_eq!(got["mood"], json!(t.mood.map(|m| MOODS[m])), "{what}");
    assert_eq!(got["stop"], json!(t.stop.map(|s| s.label(tok))), "{what}");
    assert_eq!(got["card"], json!(t.card), "{what}");
    assert_eq!(got["notice"], json!(t.notice), "{what}");
    let figures = json!({"ctx_used": st.ctx_used, "ctx_cap": st.ctx_cap, "prompt_tokens": st.prompt_tokens, "reused": st.reused, "fed": st.fed, "generated": st.generated, "shifts": st.shifts, "seed": st.seed, "turns_in_context": t.turns_in_context, "turns_dropped": t.turns_dropped, "card_dropped": t.card_dropped, "tags": t.tags, "role_tokens": t.role_tokens, "mood_first": t.mood_first});
    for (k, v) in figures.as_object().unwrap() {
        assert_eq!(&got["stats"][k], v, "stats.{k}: {what}");
    }
    let close = |a: f64, b: f64| (a - b).abs() <= 1e-6 * (1.0 + b.abs());
    assert!(close(got["stats"]["mean_logprob"].as_f64().unwrap(), st.mean_logprob()) && close(got["stats"]["mean_entropy"].as_f64().unwrap(), st.mean_entropy()), "{what}");
}

/// The agent's state as `chat_state` returns it against the terminal UI's conversation.
fn same_memory(d: &dyn Door, got: &Value, want: &Conversation) {
    let m = &want.memory;
    let what = format!("{}: {got}", d.name());
    assert_eq!((got["user_name"].as_str(), got["user_nick"].as_str(), got["mood"].as_str(), got["turns"].as_u64()), (Some(m.user_name.as_str()), Some(m.user_nick.as_str()), Some(want.mood_name()), Some(want.turns.len() as u64)), "{what}");
    assert_eq!(got["bond"], json!({"tier": m.tier().name(), "affinity": m.affinity, "trust": m.trust, "playfulness": m.playfulness, "wired_sync": m.wired_sync}), "{what}");
    let entries: Vec<Value> = m.entries.iter().map(|e| json!([e.kind.name(), e.key, e.text])).collect();
    let got_entries: Vec<Value> = got["memory"].as_array().unwrap().iter().map(|e| json!([e["kind"], e["key"], e["text"]])).collect();
    assert_eq!(got_entries, entries, "{what}");
    let episodes: Vec<&str> = m.episodes.iter().rev().map(|e| e.summary.as_str()).collect();
    assert_eq!(got["episodes"].as_array().unwrap().iter().map(|e| e["summary"].as_str().unwrap()).collect::<Vec<_>>(), episodes, "{what}");
    assert_eq!(got["tools"], Value::Array(m.tools.iter().map(|(k, v)| json!({"key": k, "value": v})).collect()), "{what}");
}

/// Waits, for a minute at most, until `holds` does: for what another thread is about to do.
fn settles(what: &str, holds: impl Fn() -> bool) {
    let t0 = Instant::now();
    while !holds() {
        assert!(t0.elapsed() < Duration::from_secs(60), "{what}");
        std::thread::sleep(Duration::from_millis(1));
    }
}

/// The time between two tokens of a reply paced at the fixture model's N64 speed, as the
/// core makes it.
fn gap() -> Duration {
    Duration::from_secs_f64(1.0 / N64_TPS)
}

// ---- a reply streams, and is paced -------------------------------------------------------------

/// A generated turn publishes on `chat:<session_id>`: the turn, the priming, every token
/// as it is shown with what showing it did, and `done` once the turn is closed. The tokens,
/// the text and the figures are those of the terminal UI's chat for the same conversation.
/// With `pace`, no token is shown before its time at the model's N64 speed; a cancel of the
/// call drops what was not shown and keeps what was; switching the pace off in mid-reply
/// shows the rest at once.
fn chat_streams_and_paces(d: &mut dyn Door) {
    // (the longest reply the fixture model's context allows: about two seconds when paced)
    let config = json!({"reply_cap": 64});
    let id = open(d, config.clone());
    let mut tui = TuiChat::new(MODEL, config.clone());
    // (a second copy of the conversation, to know how long a reply would have been)
    let mut whole = TuiChat::new(MODEL, config);
    let topic = bus::chat_topic(&id);

    // without pacing: shown as sampled
    let turn = send(d, &id, "hello there", json!({"seed": 11}));
    let events = stream(d, &id, &done);
    tui.turn("hello there", 11);
    whole.turn("hello there", 11);
    same_turn(d, &turn, &tui);
    let n = tui.last().stats.generated;
    assert!(n > 0);
    assert!(events.iter().all(|e| e.topic == topic));
    let k = kinds(&events);
    assert_eq!((k[0], &events[0].data), ("changed", &json!({"what": "turn", "turn": 0, "open": true, "raw": "", "visible": ""})), "{}", d.name());
    let primed = k.iter().position(|x| *x == "primed").expect("primed");
    assert!(k[1..primed].iter().all(|x| *x == "prime"), "{k:?}");
    assert_eq!((events[primed].data["reused"].as_u64(), events[primed].data["fed"].as_u64()), (Some(0), Some(tui.last().stats.fed as u64)));
    // every token, then right behind it what showing it did
    let body: Vec<&str> = (0..n).flat_map(|_| ["token", "text"]).chain(["done"]).collect();
    assert_eq!(&k[primed + 1..], &body[..], "{}", d.name());
    assert_eq!(token_rows(&events), tui.tokens(), "{}", d.name());
    for (i, e) in of(&events, "text").iter().enumerate() {
        assert_eq!(e.data["index"], json!(i));
    }
    assert_eq!(streamed_text(&events), (tui.last().raw.clone(), tui.last().visible.clone()), "{}: the deltas of the stream are the reply", d.name());
    let closing = &events.last().unwrap().data;
    assert_eq!((&closing["turn"], &closing["stop"], &closing["generated"], &closing["ctx_used"], &closing["shifts"]), (&json!(0), &turn["stop"], &json!(n), &turn["stats"]["ctx_used"], &json!(0)), "{}", d.name());
    // when `done` is out the turn is closed: the state is the truth the events are deltas of
    let st = state(d, &id, &["transcript", "panel"]);
    let mut listed = bare(&turn);
    listed["events"] = json!([]);
    assert_eq!(scrub(&st["transcript"][0], d.dir(), &d.client()), scrub(&listed, d.dir(), &d.client()), "{}", d.name());
    assert!(st["panel"].get("reply").is_none(), "no reply is in flight: {}", st["panel"]);

    // paced: the same reply, no token before its time
    let paced = send(d, &id, "tell me about the wired", json!({"seed": 12, "pace": true}));
    let events = stream(d, &id, &done);
    tui.turn("tell me about the wired", 12);
    whole.turn("tell me about the wired", 12);
    same_turn(d, &paced, &tui);
    assert_eq!(token_rows(&events), tui.tokens(), "{}", d.name());
    assert_eq!(streamed_text(&events), (tui.last().raw.clone(), tui.last().visible.clone()));
    let n = tui.last().stats.generated;
    let (began, gap_ms) = (events[0].at_ms, gap().as_secs_f64() * 1e3);
    assert_eq!(events[0].data, json!({"what": "turn", "turn": 1, "open": true, "raw": "", "visible": ""}));
    for (i, e) in of(&events, "token").iter().enumerate() {
        // (the stream's clock counts whole milliseconds: one of them is allowed for)
        assert!(e.at_ms as f64 + 1.0 >= began as f64 + (i + 1) as f64 * gap_ms, "{}: token {i} of the paced reply was shown at {} ms, the turn began at {began} ms", d.name(), e.at_ms);
    }
    let slots = if matches!(tui.last().stop, Some(Stop::Token(_))) { n + 1 } else { n };
    assert!(events.last().unwrap().at_ms as f64 + 1.0 >= began as f64 + slots as f64 * gap_ms, "{}: a paced reply does not end before its last token time", d.name());
    assert_eq!(kinds(&events).iter().filter(|k| **k == "text").count(), n);

    // a stop in mid-reply: what was shown is the turn, what was queued is gone
    let call = d.begin("chat_send", json!({"session_id": id, "user": "are you still awake?", "seed": 13, "pace": true}));
    let mut events = stream(d, &id, &|e| e.kind == "text" && e.data["index"] == 1);
    // (while it runs, the state answers at once and says what is in flight)
    let during = state(d, &id, &["panel", "transcript"]);
    let reply = &during["panel"]["reply"];
    assert_eq!((&reply["turn"], &reply["seed"], &reply["pace"], &reply["prime"]), (&json!(2), &json!(13), &json!(true), &Value::Null), "{}: {reply}", d.name());
    assert!(during["transcript"][2]["stop"].is_null() && during["turns"] == 3, "the turn is open: {}", during["transcript"][2]);
    d.cancel(&call);
    let out = d.end(&call);
    events.extend(stream(d, &id, &done));
    let shown = of(&events, "token").len();
    whole.turn("are you still awake?", 13);
    let n = whole.last().stats.generated;
    assert!(n >= 48, "the fixture reply of this seed is long enough to be stopped in mid-stream: {n}");
    assert!(shown >= 2 && shown < n, "{}: {shown} of the reply's {n} tokens were shown before the stop", d.name());
    tui.turn_stopped_at("are you still awake?", 13, shown);
    assert_eq!(kinds(&events).last(), Some(&"done"));
    let closing = &events.last().unwrap().data;
    assert_eq!((&closing["stop"], &closing["generated"], &closing["turn"]), (&json!("stopped"), &json!(shown), &json!(2)), "{}", d.name());
    assert_eq!(of(&events, "text").len(), shown, "every token shown ran its tags, and no other");
    assert_eq!(token_rows(&events), tui.tokens(), "{}", d.name());
    assert_eq!(streamed_text(&events), (tui.last().raw.clone(), tui.last().visible.clone()));
    // (a cancelled call answers where the transport lets it: in process with the turn)
    match out {
        Outcome::Ok(turn) => same_turn(d, &{ let mut t = turn; t["stats"]["ctx_used"] = json!(tui.last().stats.ctx_used); t }, &tui),
        Outcome::Cancelled => assert_eq!(d.name(), "mcp"),
        other => panic!("{}: {other:?}", d.name()),
    }
    let st = state(d, &id, &["transcript"]);
    let stopped = &st["transcript"][2];
    assert_eq!((stopped["stop"].as_str(), stopped["raw"].as_str(), stopped["visible"].as_str(), stopped["stats"]["generated"].as_u64()), (Some("stopped"), Some(tui.last().raw.as_str()), Some(tui.last().visible.as_str()), Some(shown as u64)), "{}", d.name());
    // what the engine did for the tokens that were dropped is not the turn's: the context
    // in use is the prompt and what was shown
    assert_eq!(stopped["stats"]["ctx_used"], json!(tui.last().stats.prompt_tokens + shown), "{}", d.name());
    same_memory(d, &st, &tui.conv);

    // and the conversation goes on from what was shown
    let next = send(d, &id, "what do you remember?", json!({"seed": 14}));
    let events = stream(d, &id, &done);
    tui.turn("what do you remember?", 14);
    same_turn(d, &next, &tui);
    assert_eq!(token_rows(&events), tui.tokens(), "{}", d.name());

    // the pace of the session, and switching it off under a reply in flight
    let set = edit(d, &id, "set_sampling", json!({"pace": true}));
    assert!(set.get("panel").is_none() && set.get("pace").is_none(), "an edit answers with the state as before: {set}");
    assert_eq!(state(d, &id, &["panel"])["panel"]["pace"], true);
    stream(d, &id, &|e| e.kind == "changed" && e.data["what"] == "set_sampling");
    let call = d.begin("chat_send", json!({"session_id": id, "user": "go on", "seed": 15}));
    let mut events = stream(d, &id, &|e| e.kind == "text" && e.data["index"] == 0);
    let t0 = Instant::now();
    edit(d, &id, "set_sampling", json!({"pace": false}));
    let turn = d.end(&call).ok("the reply whose pace was switched off");
    let rest = t0.elapsed();
    events.extend(stream(d, &id, &done));
    tui.turn("go on", 15);
    same_turn(d, &turn, &tui);
    assert_eq!(token_rows(&events), tui.tokens(), "{}", d.name());
    let n = tui.last().stats.generated;
    assert!(n >= 48 && rest < gap() * n as u32 / 2, "{}: {n} tokens were shown in {rest:?} once the pace was off (paced: {:?})", d.name(), gap() * n as u32);
    assert_eq!(state(d, &id, &["panel"])["panel"]["pace"], false);
    assert_eq!(ok(d, "chat_close", json!({"session_id": id}))["closed"], true);
    let last = stream(d, &id, &|e| e.kind == "changed" && e.data["what"] == "close");
    assert!(of(&last, "token").is_empty());
}

/// Exact times, on a manual clock: a paced token is published at its time and not one
/// nanosecond before, by the chat view's rule (one token per `1 / n64_tps`, counted from the
/// beginning of the turn; a stop token takes its time before `done`), which is when the
/// terminal UI's tick reveals it; its tags run then; a stop drops the rest for good; and
/// switching the pace off shows what is queued at the next delivery.
#[test]
fn pacing_on_a_manual_clock() {
    let clock = ManualClock::new();
    let ctx = ctx_on(roomy().1, Some(clock.clone()));
    let mut d = InProcess::on(ctx.clone(), Caller::tui(doors::IN_PROCESS_CLIENT), doors::door_dir("in-process", "manual"));
    let config = json!({"reply_cap": 12});
    let id = open(&mut d, config.clone());
    let (topic, gap) = (bus::chat_topic(&id), gap());
    let mut tui = TuiChat::new(MODEL, config);
    let mut sub = ctx.bus.subscribe(Some(0), &[topic.clone()]);
    let drain = |sub: &mut bus::Subscription| -> Vec<Event> { std::iter::from_fn(|| sub.next(Duration::ZERO)).collect() };
    let generated = |d: &mut InProcess| state(d, &id, &["transcript"])["transcript"].as_array().unwrap().last().unwrap()["stats"]["generated"].as_u64().unwrap() as usize;

    // a scripted turn first, so that the paced reply has tags of the conversation to keep
    send(&mut d, &id, "hello", json!({"scripted_reply": TAGGED}));
    tui.scripted("hello", TAGGED);
    assert_eq!(drain(&mut sub).iter().map(|e| e.data.clone()).collect::<Vec<_>>(), [json!({"what": "turn", "turn": 0})]);

    // the reference: what the terminal UI's worker sends for this turn, all of it at once
    // (the clock does not move while the engine works), and when its tick shows each token
    let sent = tui.start("tell me about the wired", STOPS);
    tui.n64_pace = true;
    for ev in sent {
        tui.on_chat(ev);
    }
    let n = tui.pending.iter().filter(|s| !tui.turn_stop_ids.contains(&s.id)).count();
    assert!(n >= 6 && matches!(tui.done.as_ref().map(|f| f.stop), Some(Stop::Token(_))), "the fixture reply of this seed ends with a stop token after {n} tokens");
    let dt = 0.000_25;
    let (mut shown_at, mut closed_at, mut t) = (Vec::new(), None, 0.0);
    while closed_at.is_none() {
        t += dt;
        tui.tick(dt);
        while shown_at.len() < tui.last().stats.generated {
            shown_at.push(t);
        }
        if !tui.conv.busy() {
            closed_at = Some(t);
        }
        assert!(t < 10.0);
    }

    // the turn begins at 7 ms on the clock
    clock.advance(Duration::from_millis(7));
    let began = Duration::from_millis(7);
    let call = d.begin("chat_send", json!({"session_id": id, "user": "tell me about the wired", "seed": STOPS, "pace": true}));
    settles("the engine has sampled the reply and queued it", || ctx.bus.pending(&topic) == n);
    let before = drain(&mut sub);
    let k = kinds(&before);
    assert!(k[0] == "changed" && k[k.len() - 1] == "primed" && k[1..k.len() - 1].iter().all(|x| *x == "prime"), "nothing of the reply is shown yet: {k:?}");
    assert_eq!(before[0].at_ms, 7);
    let panel = state(&mut d, &id, &["panel"])["panel"].clone();
    assert_eq!((&panel["reply"]["queued"], &panel["reply"]["turn"], &panel["last_turn"]["generated"], &panel["last_turn"]["open"]), (&json!(n), &json!(1), &json!(0), &json!(true)), "{panel}");
    let mut events = before;
    for i in 0..n {
        // one nanosecond before its time: nothing
        let due = began + gap * (i as u32 + 1);
        clock.advance(due - Duration::from_nanos(1) - clock.now());
        assert!(drain(&mut sub).is_empty(), "token {i} was shown before {due:?}");
        assert_eq!(generated(&mut d), i);
        // at its time: the token, and its tags have run
        clock.advance(Duration::from_nanos(1));
        let now = drain(&mut sub);
        assert_eq!(kinds(&now), ["token", "text"], "token {i} at {due:?}");
        assert_eq!((&now[0].data["index"], &now[1].data["index"], now[0].at_ms), (&json!(i), &json!(i), due.as_millis() as u64));
        assert_eq!(generated(&mut d), i + 1, "a token is part of the reply when it is shown");
        // which is when the terminal UI's tick shows it
        assert!((shown_at[i] - (due - began).as_secs_f64()).abs() <= dt + 1e-6, "token {i}: the tick shows it at {} s, the core at {:?}", shown_at[i], due - began);
        events.extend(now);
    }
    // the stop token is not shown, and takes its time: the turn is closed (the state says
    // so) and `done` waits for the end of that time, as the terminal UI's tick does
    let last_due = began + gap * n as u32;
    settles("the turn has closed and queued its end", || ctx.bus.pending(&topic) == 1);
    assert!(drain(&mut sub).is_empty());
    clock.advance(gap - Duration::from_nanos(1));
    assert!(drain(&mut sub).is_empty(), "the reply ended before the stop token's time");
    assert!(!state(&mut d, &id, &["transcript"])["transcript"][1]["stop"].is_null(), "the turn is closed before `done` says so");
    clock.advance(Duration::from_nanos(1));
    assert!((closed_at.unwrap() - (last_due + gap - began).as_secs_f64()).abs() <= dt + 1e-6, "the tick closes the turn at {} s", closed_at.unwrap());
    let turn = d.end(&call).ok("the paced turn");
    let end = drain(&mut sub);
    assert_eq!((kinds(&end), end[0].at_ms), (vec!["done"], (last_due + gap).as_millis() as u64));
    events.extend(end);
    same_turn(&d, &turn, &tui);
    assert_eq!(token_rows(&events), tui.tokens());
    assert_eq!(streamed_text(&events), (tui.last().raw.clone(), tui.last().visible.clone()));
    let st = state(&mut d, &id, &[]);
    same_memory(&d, &st, &tui.conv);

    // a stop: three tokens shown, the rest dropped for good
    tui.n64_pace = false;
    let call = d.begin("chat_send", json!({"session_id": id, "user": "are you still awake?", "seed": 22, "pace": true}));
    let mut probe = TuiChat::new(MODEL, json!({"reply_cap": 12}));
    probe.scripted("hello", TAGGED);
    probe.turn("tell me about the wired", STOPS);
    probe.turn("are you still awake?", 22);
    let full = probe.last().stats.generated;
    assert!(full >= 6);
    settles("the reply is queued", || ctx.bus.pending(&topic) == full);
    drain(&mut sub);
    clock.advance(gap * 3);
    assert_eq!(kinds(&drain(&mut sub)), ["token", "text", "token", "text", "token", "text"]);
    d.cancel(&call);
    let turn = d.end(&call).ok("a stopped turn answers with what was shown");
    tui.turn_stopped_at("are you still awake?", 22, 3);
    same_turn(&d, &{ let mut t = turn.clone(); t["stats"]["ctx_used"] = json!(tui.last().stats.ctx_used); t }, &tui);
    assert_eq!((turn["stop"].as_str(), turn["stats"]["generated"].as_u64(), turn["stats"]["ctx_used"].as_u64()), (Some("stopped"), Some(3), Some(tui.last().stats.prompt_tokens as u64 + 3)));
    let end = drain(&mut sub);
    assert_eq!((kinds(&end), &end[0].data["stop"], &end[0].data["generated"]), (vec!["done"], &json!("stopped"), &json!(3)));
    assert_eq!(ctx.bus.pending(&topic), 0);
    clock.advance(Duration::from_secs(60));
    assert!(drain(&mut sub).is_empty(), "a dropped token is never shown");
    assert_eq!(generated(&mut d), 3);
    let st = state(&mut d, &id, &[]);
    same_memory(&d, &st, &tui.conv);

    // a reply that ends at its cap, not with a stop token: `done` is right behind its last
    // token, with no time of its own
    let call = d.begin("chat_send", json!({"session_id": id, "user": "what do you remember?", "seed": 25, "pace": true}));
    let sent = tui.start("what do you remember?", 25);
    for ev in sent {
        tui.on_chat(ev);
    }
    let n = tui.pending.len();
    assert!(matches!(tui.done.as_ref().map(|f| f.stop), Some(Stop::MaxTokens)) && n >= 6, "the fixture reply of this seed runs to its cap");
    tui.tick(0.0);
    settles("the reply is queued", || ctx.bus.pending(&topic) == n);
    drain(&mut sub);
    let t0 = clock.now();
    clock.advance(gap * n as u32);
    let turn = d.end(&call).ok("the paced turn that ran to its cap");
    let shown = drain(&mut sub);
    assert_eq!((of(&shown, "token").len(), kinds(&shown).last(), shown.last().unwrap().at_ms), (n, Some(&"done"), (t0 + gap * n as u32).as_millis() as u64));
    same_turn(&d, &turn, &tui);

    // the pace switched off under a reply: what is queued is shown at the next delivery,
    // and what the session is set to is what a turn without `pace` runs at
    edit(&mut d, &id, "set_sampling", json!({"pace": true}));
    drain(&mut sub);
    let call = d.begin("chat_send", json!({"session_id": id, "user": "go on", "seed": 23}));
    tui.turn("go on", 23);
    let n = tui.last().stats.generated;
    assert!(n >= 4);
    settles("the reply is queued", || ctx.bus.pending(&topic) == n);
    clock.advance(gap);
    let k = kinds(&drain(&mut sub));
    assert_eq!((k[0], &k[k.len() - 3..]), ("changed", &["primed", "token", "text"][..]), "{k:?}");
    edit(&mut d, &id, "set_sampling", json!({"pace": false}));
    clock.advance(Duration::ZERO);
    let turn = d.end(&call).ok("the reply whose pace was switched off");
    let rest = drain(&mut sub);
    assert_eq!(of(&rest, "token").len(), n - 1, "{:?}", kinds(&rest));
    assert_eq!(kinds(&rest).last(), Some(&"done"));
    assert!(rest.iter().any(|e| e.kind == "changed" && e.data["what"] == "set_sampling"));
    same_turn(&d, &turn, &tui);
    // a turn that says `pace: false` is not paced, whatever the session is set to
    edit(&mut d, &id, "set_sampling", json!({"pace": true}));
    let turn = send(&mut d, &id, "and then?", json!({"seed": 24, "pace": false}));
    tui.turn("and then?", 24);
    same_turn(&d, &turn, &tui);
}

/// A reply that outgrows the context rolls the window (`shift`), each roll right behind
/// the token that caused it, paced or not. Stopped with rolls and tokens still queued, the
/// turn is what was shown: its figures are those of that moment, not of what the engine
/// went on to do, and the conversation goes on as the terminal UI's does.
#[test]
fn the_rolling_window_is_streamed_and_survives_a_stop() {
    let clock = ManualClock::new();
    let ctx = ctx_on(roomy().1, Some(clock.clone()));
    let mut d = InProcess::on(ctx.clone(), Caller::tui(doors::IN_PROCESS_CLIENT), doors::door_dir("in-process", "window"));
    let config = json!({"reply_cap": 64});
    let id = open(&mut d, config.clone());
    let (topic, gap) = (bus::chat_topic(&id), gap());
    let (mut tui, mut whole) = (TuiChat::new(MODEL, config.clone()), TuiChat::new(MODEL, config));
    // a message long enough that the prompt and the reply do not fit the context together
    let long = "the wired is everywhere and nowhere at once. ".repeat(5);

    // not paced
    let turn = send(&mut d, &id, &long, json!({"seed": 91}));
    let events = stream(&mut d, &id, &done);
    tui.turn(&long, 91);
    whole.turn(&long, 91);
    same_turn(&d, &turn, &tui);
    let rolls = tui.last().stats.shifts;
    assert!(rolls >= 3 && turn["notice"].is_null(), "the fixture turn rolls its window: {}", turn["stats"]);
    assert_eq!(of(&events, "shift").iter().map(|e| e.data.clone()).collect::<Vec<_>>(), (1..=rolls).map(|n| json!({"shifts": n})).collect::<Vec<_>>());
    assert_eq!(events.last().unwrap().data["shifts"], json!(rolls));
    let k = kinds(&events);
    for (i, kind) in k.iter().enumerate().filter(|(_, kind)| **kind == "shift") {
        assert_eq!((k[i - 2], k[i - 1], *kind), ("token", "text", "shift"), "a roll is right behind the token that caused it");
    }
    assert_eq!(token_rows(&events), tui.tokens());

    // paced, and stopped when two rolls have been shown and more are queued
    whole.turn(&long, 92);
    let (n, all) = (whole.last().stats.generated, whole.last().stats.shifts);
    assert!(all >= 4, "{all}");
    let call = d.begin("chat_send", json!({"session_id": id, "user": long, "seed": 92, "pace": true}));
    settles("the reply and its rolls are queued", || ctx.bus.pending(&topic) == n + all);
    let mut sub = ctx.bus.subscribe(Some(ctx.bus.last_seq()), &[topic.clone()]);
    let mut seen: Vec<Event> = Vec::new();
    while of(&seen, "shift").len() < 2 {
        clock.advance(gap);
        seen.extend(std::iter::from_fn(|| sub.next(Duration::ZERO)));
    }
    let shown = of(&seen, "token").len();
    assert!(shown < n && kinds(&seen).last() == Some(&"shift"), "{:?}", kinds(&seen));
    d.cancel(&call);
    let turn = d.end(&call).ok("the stopped turn");
    tui.turn_stopped_at(&long, 92, shown);
    let st = &turn["stats"];
    assert_eq!((turn["stop"].as_str(), st["generated"].as_u64(), st["shifts"].as_u64()), (Some("stopped"), Some(shown as u64), Some(2)), "{st}");
    // the positions in use when the last token shown had been computed: the prompt, the
    // tokens shown, less what the two rolls shown dropped
    assert_eq!(st["ctx_used"], json!(tui.last().stats.prompt_tokens + shown - 2 * chat::STREAM_SHIFT_STRIDE), "{st}");
    assert_eq!((turn["raw"].as_str(), turn["visible"].as_str()), (Some(tui.last().raw.as_str()), Some(tui.last().visible.as_str())));
    clock.advance(Duration::from_secs(60));
    let end: Vec<Event> = std::iter::from_fn(|| sub.next(Duration::ZERO)).collect();
    assert_eq!((kinds(&end), &end[0].data["shifts"], &end[0].data["generated"]), (vec!["done"], &json!(2), &json!(shown)));

    // the next turn finds a KV cache that ran ahead of the transcript, and replies as the
    // terminal UI's chat does after its stop
    let next = send(&mut d, &id, "and then?", json!({"seed": 93}));
    tui.turn("and then?", 93);
    same_turn(&d, &next, &tui);
    let st = state(&mut d, &id, &[]);
    same_memory(&d, &st, &tui.conv);
}

/// A tag of the reply runs when the token that completes it is shown, not when it is
/// sampled: until then the memory is as it was, and a stop before then means the tag never
/// runs. (The fixture model writes a name tag when its reply is started with one: the
/// prefill `<mem:name=` and this seed give `<mem:name=…>` a few tokens in.)
#[test]
fn a_tag_runs_when_its_last_token_is_shown() {
    let config = json!({"reply_cap": 32, "prefill": "<mem:name="});
    let (message, seed) = ("hello there", 119);
    // when the terminal UI's chat has the name: after how many tokens shown
    let mut tui = TuiChat::new(MODEL, config.clone());
    let sent = tui.start(message, seed);
    for ev in sent {
        tui.on_chat(ev);
    }
    assert!(tui.pending.iter().all(|s| !tui.turn_stop_ids.contains(&s.id)), "the fixture reply of this seed runs to its cap");
    let n = tui.pending.len();
    let mut closes = None;
    while let Some(stat) = tui.pending.pop_front() {
        tui.conv.reveal(&reference().tok, &stat);
        if closes.is_none() && !tui.conv.memory.user_name.is_empty() {
            closes = Some(tui.last().stats.generated);
        }
    }
    let k = closes.expect("the fixture reply of this seed completes a name tag") - 1;
    let name = tui.conv.memory.user_name.clone();
    assert!(k >= 1 && k + 4 < n && tui.last().tags == 1, "the tag closes with token {k} of {n}");

    let clock = ManualClock::new();
    let ctx = ctx_on(roomy().1, Some(clock.clone()));
    let mut d = InProcess::on(ctx.clone(), Caller::tui(doors::IN_PROCESS_CLIENT), doors::door_dir("in-process", "tag"));
    let gap = gap();
    let named = |d: &mut InProcess, id: &str| state(d, id, &[])["user_name"].as_str().unwrap().to_string();

    // shown to the end: the name appears with token k, and the stream says that it did
    let id = open(&mut d, config.clone());
    let topic = bus::chat_topic(&id);
    let mut sub = ctx.bus.subscribe(Some(0), &[topic.clone()]);
    let call = d.begin("chat_send", json!({"session_id": id, "user": message, "seed": seed, "pace": true}));
    settles("the reply is queued", || ctx.bus.pending(&topic) == n);
    assert_eq!(state(&mut d, &id, &["transcript"])["transcript"][0]["raw"], "<mem:name=", "the reply starts as its prefill");
    clock.advance(gap * k as u32);
    let mut events: Vec<Event> = std::iter::from_fn(|| sub.next(Duration::ZERO)).collect();
    assert_eq!((of(&events, "token").len(), named(&mut d, &id).as_str()), (k, ""), "every token of the tag but the last is shown, and nothing has run");
    assert!(of(&events, "text").iter().all(|e| e.data.get("changed").is_none() && e.data["tags"] == 0));
    assert_eq!(events[0].data, json!({"what": "turn", "turn": 0, "open": true, "raw": "<mem:name=", "visible": ""}));
    clock.advance(gap);
    let now: Vec<Event> = std::iter::from_fn(|| sub.next(Duration::ZERO)).collect();
    assert_eq!((kinds(&now), &now[1].data["index"], &now[1].data["changed"], &now[1].data["tags"]), (vec!["token", "text"], &json!(k), &json!(true), &json!(1)));
    assert_eq!(named(&mut d, &id), name, "the tag ran when its last token was shown");
    events.extend(now);
    clock.advance(gap * (n - k) as u32);
    let turn = d.end(&call).ok("the paced turn");
    events.extend(std::iter::from_fn(|| sub.next(Duration::ZERO)));
    tui.tick(0.0);
    same_turn(&d, &turn, &tui);
    assert_eq!(streamed_text(&events), (tui.last().raw.clone(), tui.last().visible.clone()), "with a prefill too, the stream is the reply");

    // stopped one token short of it: the tag never runs
    let id = open(&mut d, config.clone());
    let topic = bus::chat_topic(&id);
    let mut sub = ctx.bus.subscribe(Some(ctx.bus.last_seq()), &[topic.clone()]);
    let call = d.begin("chat_send", json!({"session_id": id, "user": message, "seed": seed, "pace": true}));
    settles("the reply is queued", || ctx.bus.pending(&topic) == n);
    clock.advance(gap * k as u32);
    d.cancel(&call);
    let turn = d.end(&call).ok("the stopped turn");
    clock.advance(Duration::from_secs(60));
    // the tag that was left open is shown as the text it is when the turn closes: `done`
    // carries what closing the turn added
    let events: Vec<Event> = std::iter::from_fn(|| sub.next(Duration::ZERO)).collect();
    let closing = &events.last().unwrap().data;
    assert!(closing["visible"].as_str().unwrap().starts_with("<mem:name="), "{closing}");
    assert_eq!(streamed_text(&events), (turn["raw"].as_str().unwrap().to_string(), turn["visible"].as_str().unwrap().to_string()));
    let mut stopped = TuiChat::new(MODEL, config);
    stopped.turn_stopped_at(message, seed, k);
    assert!(stopped.conv.memory.user_name.is_empty());
    assert_eq!((turn["stats"]["generated"].as_u64(), turn["stats"]["tags"].as_i64(), turn["stop"].as_str(), named(&mut d, &id).as_str()), (Some(k as u64), Some(stopped.last().tags as i64), Some("stopped"), ""), "{turn}");
    assert_eq!((turn["raw"].as_str(), turn["visible"].as_str()), (Some(stopped.last().raw.as_str()), Some(stopped.last().visible.as_str())));
    let st = state(&mut d, &id, &["log"]);
    same_memory(&d, &st, &stopped.conv);
    assert_eq!(st["log"], json!(stopped.conv.log));
}

// ---- a reply in flight and the panel -----------------------------------------------------------

/// While a reply is shown, the State panel is read and edited at once (`chat_state`, the
/// edits of identity, bond, mood, memory and configuration), and what takes the
/// conversation as a whole waits for it: here an undo, sent while the reply runs, undoes
/// that reply's turn once it has been stopped.
fn a_reply_in_flight_does_not_hold_the_panel(d: &mut dyn Door) {
    let id = open(d, json!({"reply_cap": 64}));
    let call = d.begin("chat_send", json!({"session_id": id, "user": "hello there", "seed": 11, "pace": true}));
    stream(d, &id, &|e| e.kind == "text" && e.data["index"] == 0);
    // (64 tokens at 30 a second: about two seconds to go)
    let named = edit(d, &id, "set_name", json!({"name": "Kirt"}));
    assert_eq!((named["user_name"].as_str(), named["turns"].as_u64()), (Some("Kirt"), Some(1)));
    edit(d, &id, "adjust_rel", json!({"aff": 10}));
    edit(d, &id, "set_config", json!({"card": "compact"}));
    let st = state(d, &id, &["panel", "transcript"]);
    assert_eq!((st["user_name"].as_str(), st["bond"]["affinity"].as_i64(), st["config"]["card"].as_str()), (Some("Kirt"), Some(10), Some("compact")));
    assert!(st["panel"]["reply"].is_object() && st["transcript"][0]["stop"].is_null(), "the edits were made while the reply was still being shown: {}", st["panel"]);
    // an undo waits for the reply; the stop lets it through
    let undo = d.begin("chat_edit", json!({"session_id": id, "op": "undo"}));
    d.cancel(&call);
    d.end(&call);
    let undone = d.end(&undo).ok("undo");
    assert_eq!((undone["undone"]["user"].as_str(), undone["turns"].as_u64()), (Some("hello there"), Some(0)));
    let events = stream(d, &id, &|e| e.kind == "changed" && e.data["what"] == "undo");
    let k = kinds(&events);
    assert_eq!(k.iter().rposition(|x| *x == "done"), Some(k.len() - 2), "the undo came after the reply had ended: {k:?}");
    assert_eq!(events[k.len() - 2].data["stop"], "stopped");
    // the edits made meanwhile are still there: an undo restores the memory to before the
    // turn, and they are not of the turn
    let st = state(d, &id, &[]);
    assert_eq!((st["config"]["card"].as_str(), st["turns"].as_u64()), (Some("compact"), Some(0)));
}

/// `chat_state {include: ["panel"]}` has every row the State panel of the chat view
/// computes, with the terminal UI's values: the tier's score, the mood's number, the card
/// for the draft, the context in use at the last turn that ran and that turn's figures,
/// the N64 estimates and KV bytes, the bytes reserved, the token counts, the flag marks.
fn the_panel_has_every_row(d: &mut dyn Door) {
    let config = json!({"reply_cap": 8});
    let id = open(d, config.clone());
    let mut tui = TuiChat::new(MODEL, config);
    let model = reference().model(MODEL).unwrap().1;
    let tok = &reference().tok;

    // before the first turn: nothing of a last turn
    let st = ok(d, "chat_state", json!({"session_id": id, "include": ["panel"]}));
    let p = &st["panel"];
    let mut keys: Vec<&str> = p.as_object().unwrap().keys().map(|k| k.as_str()).collect();
    keys.sort();
    assert_eq!(keys, ["caps", "card", "ctx", "flags", "last_seed", "last_turn", "mood_index", "moods_total", "n64_kv_bytes_at_cap", "n64_kv_bytes_now", "n64_tps", "new_boot", "pace", "reserved_bytes", "role_tokens", "specials", "tier_score", "window"], "{}", d.name());
    assert_eq!((&p["ctx"], &p["last_turn"], &p["n64_kv_bytes_now"], &p["n64_kv_bytes_at_cap"], &p["last_seed"]), (&Value::Null, &Value::Null, &Value::Null, &Value::Null, &Value::Null));
    assert_eq!((&p["flags"], &p["window"], &p["pace"], p["n64_tps"].as_f64()), (&json!([]), &json!([]), &json!(false), Some(N64_TPS)));
    // without `include: ["panel"]` and `draft` the state is what it was
    assert!(ok(d, "chat_state", json!({"session_id": id})).get("panel").is_none());

    send(d, &id, "hello there, i like the n64", json!({"scripted_reply": TAGGED}));
    tui.scripted("hello there, i like the n64", TAGGED);
    send(d, &id, "tell me about the wired", json!({"seed": 31}));
    tui.turn("tell me about the wired", 31);
    edit(d, &id, "set_mood", json!({"mood": "smile"}));
    tui.conv.mood = MOODS.iter().position(|m| *m == "smile").unwrap();

    let draft = "do you remember what i like?";
    let st = ok(d, "chat_state", json!({"session_id": id, "include": ["panel", "transcript"], "draft": draft}));
    let p = &st["panel"];
    let conv = &mut tui.conv;
    let card = conv.card_for(draft);
    let m = &conv.memory;
    // Identity, bond, mood
    assert_eq!((p["tier_score"].as_i64(), p["mood_index"].as_u64(), p["moods_total"].as_u64()), (Some(m.affinity as i64 * 2 + m.trust as i64), Some(conv.mood as u64), Some(MOODS.len() as u64)), "{}", d.name());
    assert_eq!(st["mood"], MOODS[conv.mood]);
    // Context: the card for what is being written, the meter, the last turn
    assert_eq!((p["card"].as_str(), st["next_card"].as_str()), (Some(card.as_str()), Some(card.as_str())), "{}", d.name());
    assert_eq!(ok(d, "chat_state", json!({"session_id": id}))["next_card"], json!(tui.conv.card_for("")));
    let conv = &tui.conv;
    let (i, t) = conv.turns.iter().enumerate().rev().find(|(_, t)| t.notice.is_none()).unwrap();
    let s = &t.stats;
    let cap = s.ctx_cap.max(1);
    let used = if s.ctx_used > 0 { s.ctx_used } else { s.prompt_tokens + s.generated };
    assert_eq!(p["ctx"], as_read(&json!({"used": used.min(cap), "cap": cap, "filled": used as f64 / cap as f64})), "{}", d.name());
    let last = &p["last_turn"];
    assert_eq!((&last["turn"], &last["prompt_tokens"], &last["reused"], &last["fed"], &last["generated"], &last["shifts"]), (&json!(i), &json!(s.prompt_tokens), &json!(s.reused), &json!(s.fed), &json!(s.generated), &json!(s.shifts)), "{}", d.name());
    assert_eq!((&last["turns_in_context"], &last["turns_dropped"], &last["card_dropped"], &last["scripted"], &last["open"]), (&json!(t.turns_in_context), &json!(t.turns_dropped), &json!(false), &json!(false), &json!(false)));
    let close = |a: &Value, b: f64| (a.as_f64().unwrap() - b).abs() <= 1e-6 * (1.0 + b.abs());
    assert!(close(&last["mean_logprob"], s.mean_logprob()) && close(&last["mean_entropy"], s.mean_entropy()), "{last}");
    assert!(close(&last["n64_est"]["ttft_s"], s.fed as f64 / N64_TPS) && close(&last["n64_est"]["reply_s"], s.generated as f64 / N64_TPS), "{last}");
    assert_eq!((p["n64_kv_bytes_now"].as_u64(), p["n64_kv_bytes_at_cap"].as_u64()), (Some(chat::n64_kv_bytes(&model.cfg, used.min(cap)) as u64), Some(chat::n64_kv_bytes(&model.cfg, cap) as u64)));
    assert_eq!(p["last_seed"], json!(31));
    // what the session's KV cache has on the governor's books: the session at its cap
    let session = resources::estimate_session(&model.cfg, conv.cfg.ctx_cap).total_bytes;
    assert_eq!(p["reserved_bytes"], json!(session), "{}", d.name());
    // Memory, Episodes, Tools are the state's own lists, with their caps
    assert_eq!(p["caps"], json!({"memory": MAX_ENTRIES, "episodes": MAX_EPISODES}));
    same_memory(d, &st, conv);
    // Session: the figures of the whole conversation
    assert_eq!((st["transcript_tokens"].as_u64(), p["role_tokens"].as_u64()), (Some(conv.transcript_tokens(tok) as u64), Some(conv.turns.iter().map(|t| t.role_tokens as u64).sum())));
    assert_eq!(st["mood_first_rate"], as_read(&json!(conv.mood_first_rate())));
    // Tokens: the 32 Lain tokens, in the prompt and emitted
    let specials: Vec<Value> = (0..N_SPECIALS).map(|id| json!({"id": id, "text": String::from_utf8_lossy(&tok.pieces[id].text), "emitted": conv.emitted[id], "in_last_prompt": conv.in_prompt[id]})).collect();
    assert_eq!(p["specials"], Value::Array(specials), "{}", d.name());
    assert!(conv.in_prompt.iter().any(|n| *n > 0));
    // what a flag of scope `window` covers
    assert_eq!(p["window"], json!(flag::window_indices(conv, tok)));
    assert_eq!(p["window"].as_array().unwrap().last(), Some(&json!(1)));

    // flag marks: what the turns of this conversation were flagged as
    let ledger = d.dir().join("ledger").to_str().unwrap().to_string();
    ok(d, "chat_flag", json!({"session_id": id, "scope": "reply", "turn": 0, "label": "good", "ledger": ledger}));
    assert_eq!(state(d, &id, &["panel"])["panel"]["flags"], json!([{"turn": 0, "label": "good"}]));
    ok(d, "chat_flag", json!({"session_id": id, "scope": "conversation", "label": "bad", "ledger": ledger}));
    assert_eq!(state(d, &id, &["panel"])["panel"]["flags"], json!([{"turn": 0, "label": "bad"}, {"turn": 1, "label": "bad"}]));
    // a mark goes with its turn
    edit(d, &id, "undo", json!({}));
    assert_eq!(state(d, &id, &["panel"])["panel"]["flags"], json!([{"turn": 0, "label": "bad"}]));
    tui.conv.undo();

    // a turn the composer refused is not the last turn of the panel, and the cap of the
    // meter is the cap that turn ran under, not the session's cap now
    edit(d, &id, "set_config", json!({"ctx_cap": 64, "kv_mode": "reset"}));
    let long = "the wired ".repeat(60);
    let refused = send(d, &id, &long, json!({"seed": 32}));
    assert!(refused["notice"].is_string(), "{refused}");
    let st = state(d, &id, &["panel"]);
    let p = &st["panel"];
    let first = &tui.conv.turns[0].stats;
    assert_eq!((&p["last_turn"]["turn"], &p["last_turn"]["scripted"], &p["ctx"]["cap"]), (&json!(0), &json!(true), &json!(first.ctx_cap)), "{}", d.name());
    assert!(p["last_turn"].get("mean_logprob").is_none(), "a scripted turn has no log-probability: {}", p["last_turn"]);
    assert_eq!(p["n64_kv_bytes_at_cap"], json!(chat::n64_kv_bytes(&model.cfg, first.ctx_cap)));
    assert_eq!(st["n64_kv_bytes_at_cap"], json!(chat::n64_kv_bytes(&model.cfg, 64)), "the state's own figure is for the session's cap");
    assert_eq!(p["reserved_bytes"], json!(resources::estimate_session(&model.cfg, 64).total_bytes));
    ops::chat_ops::apply_config(&mut tui.conv.cfg, &json!({"ctx_cap": 64, "kv_mode": "reset"})).unwrap();
    assert!(tui.start(&long, 32).is_empty() && tui.last().notice.is_some());
    assert_eq!(p["window"], json!(flag::window_indices(&tui.conv, tok)));
    assert_eq!(p["window"], json!([0]));
}

// ---- the edits of a chat view ------------------------------------------------------------------

/// `chat_edit {op: "script_reply"}` replaces the last reply in one step: the state is what
/// an undo followed by a scripted send leaves, and what the terminal UI's Ctrl-Y leaves,
/// and nobody sees the conversation without its turn in between (one `changed` event, no
/// other). The other edits a chat view makes and `chat_edit` lacked: the user's message
/// back from an undo, a name and a nickname cleared, an episode and a tool state deleted.
fn scripted_reply_is_atomic(d: &mut dyn Door) {
    let config = json!({"reply_cap": 8});
    let (a, b) = (open(d, config.clone()), open(d, config.clone()));
    let mut tui = TuiChat::new(MODEL, config);
    for id in [&a, &b] {
        send(d, id, "hello there", json!({"seed": 41}));
        stream(d, id, &done);
    }
    tui.turn("hello there", 41);
    let before = state(d, &a, &["transcript"]);

    // one call ...
    let replaced = edit(d, &a, "script_reply", json!({"text": TAGGED}));
    // ... against two
    let undone = edit(d, &b, "undo", json!({}));
    assert_eq!(undone["undone"], json!({"user": "hello there"}));
    let sent = send(d, &b, "hello there", json!({"scripted_reply": TAGGED}));
    let offer = tui.script(TAGGED);
    assert!(offer.is_some());

    let clean = |d: &dyn Door, v: &Value| {
        let mut v = scrub(&bare(v), d.dir(), &d.client());
        v.as_object_mut().unwrap().remove("replaced");
        if let Some(p) = v.get_mut("panel").and_then(|p| p.as_object_mut()) {
            p.remove("replaced");
        }
        v
    };
    assert_eq!(clean(d, &replaced["turn"]), clean(d, &sent), "{}: the turn of the one call is the turn of the scripted send", d.name());
    assert_eq!(replaced["replaced"], json!({"turn": 0}));
    assert_eq!(replaced["turn"]["scripted"], true);
    same_turn(d, &replaced["turn"], &tui);
    let (sa, sb) = (ok(d, "chat_state", json!({"session_id": a, "include": ["transcript", "log", "panel", "last_prompt"]})), ok(d, "chat_state", json!({"session_id": b, "include": ["transcript", "log", "panel", "last_prompt"]})));
    assert_eq!(clean(d, &sa), clean(d, &sb), "{}: the state after the one call is the state after the two", d.name());
    same_memory(d, &sa, &tui.conv);
    assert_eq!((sa["panel"]["replaced"].clone(), sb["panel"].get("replaced")), (json!({"turn": 0}), None));
    assert_eq!(sa["user_name"], "Kirt");
    assert_ne!(before["transcript"][0]["raw"], sa["transcript"][0]["raw"]);
    // one event for the one call: nothing in between to be seen
    let events = stream(d, &a, &|e| e.kind == "changed" && e.data["what"] == "script_reply");
    assert_eq!(kinds(&events), ["changed"], "{}", d.name());
    let events = stream(d, &b, &|e| e.kind == "changed" && e.data["what"] == "turn");
    assert_eq!(events.iter().map(|e| e.data.clone()).collect::<Vec<_>>(), [json!({"what": "undo"}), json!({"what": "turn", "turn": 0})]);

    // what it refuses
    let err = |d: &mut dyn Door, id: &str, args: Value| d.call("chat_edit", json!({"session_id": id, "op": "script_reply", "args": args}));
    assert!(matches!(err(d, &a, json!({})), Outcome::BadArgs(_)));
    assert!(matches!(err(d, &a, json!({"text": ""})), Outcome::BadArgs(_)));
    let empty = open(d, json!({}));
    assert!(matches!(err(d, &empty, json!({"text": "hi."})), Outcome::Failed(m) if m.contains("send a user message first")));
    // the same text again replaces nothing that could be a pair
    let again = edit(d, &a, "script_reply", json!({"text": TAGGED}));
    assert!(again.get("replaced").is_none() && state(d, &a, &["panel"])["panel"].get("replaced").is_none());

    // the other edits of the State panel
    let st = edit(d, &a, "set_name", json!({"name": null}));
    assert_eq!(st["user_name"], "");
    edit(d, &a, "set_nick", json!({"nick": "navi"}));
    assert_eq!(edit(d, &a, "set_nick", json!({"nick": null}))["user_nick"], "");
    assert!(matches!(d.call("chat_edit", json!({"session_id": a, "op": "set_name"})), Outcome::BadArgs(_)), "a name left out is still a usage error");
    let st = state(d, &a, &[]);
    let (episodes, tools) = (st["episodes"].as_array().unwrap().clone(), st["tools"].as_array().unwrap().clone());
    assert!(!episodes.is_empty() && tools == [json!({"key": "outfit", "value": "cyberia"})], "{st}");
    send(d, &a, "one more", json!({"scripted_reply": "<mood:smile>ok.<ep:talked about the wired>"}));
    let st = state(d, &a, &[]);
    let listed: Vec<Value> = st["episodes"].as_array().unwrap().iter().map(|e| e["summary"].clone()).collect();
    assert!(listed.len() >= 2 && listed[0] == "talked about the wired", "{listed:?}");
    // the newest is index 0
    let st = edit(d, &a, "delete_episode", json!({"index": 0}));
    assert_eq!(st["episodes"].as_array().unwrap().iter().map(|e| e["summary"].clone()).collect::<Vec<_>>(), listed[1..]);
    assert!(matches!(d.call("chat_edit", json!({"session_id": a, "op": "delete_episode", "args": {"index": 99}})), Outcome::Failed(_)));
    assert_eq!(edit(d, &a, "delete_tool", json!({"key": "outfit"}))["tools"], json!([]));
    assert!(matches!(d.call("chat_edit", json!({"session_id": a, "op": "delete_tool", "args": {"key": "outfit"}})), Outcome::Failed(_)));
    assert!(matches!(d.call("chat_edit", json!({"session_id": a, "op": "delete_tool"})), Outcome::BadArgs(_)));

    // regenerate streams like a send, and is the terminal UI's undo and send again
    let id = open(d, json!({"reply_cap": 8}));
    let mut tui = TuiChat::new(MODEL, json!({"reply_cap": 8}));
    send(d, &id, "hello there", json!({"seed": 41}));
    stream(d, &id, &done);
    edit(d, &id, "set_sampling", json!({"seed": 42}));
    stream(d, &id, &|e| e.kind == "changed");
    let again = edit(d, &id, "regenerate", json!({}));
    tui.turn("hello there", 41);
    let user = tui.conv.undo().unwrap();
    tui.turn(&user, 42);
    same_turn(d, &again["turn"], &tui);
    let events = stream(d, &id, &|e| e.kind == "changed" && e.data["what"] == "regenerate");
    assert_eq!(token_rows(&events), tui.tokens(), "{}", d.name());
    assert_eq!((kinds(&events)[0], kinds(&events)[events.len() - 2]), ("changed", "done"));
}

/// `chat_edit {op: "release"}` gives the KV cache and its reservation back and keeps the
/// conversation: the transcript and the memory stay, the next generated turn asks for the
/// reservation again, primes the whole prompt, and replies what a session that kept its
/// cache replies.
fn release_keeps_the_conversation(d: &mut dyn Door) {
    let config = json!({"reply_cap": 8});
    let (a, b) = (open(d, config.clone()), open(d, config));
    for id in [&a, &b] {
        send(d, id, "hello there", json!({"scripted_reply": TAGGED}));
        send(d, id, "tell me about the wired", json!({"seed": 51}));
    }
    let books = |d: &mut dyn Door| ok(d, "resources", json!({}))["status"]["reserved_bytes"].as_u64().unwrap();
    let before = state(d, &a, &["transcript", "panel", "log"]);
    let reserved = before["panel"]["reserved_bytes"].as_u64().unwrap();
    let held = books(d);
    assert!(reserved > 0 && held >= 2 * reserved, "{}: {held} on the books, {reserved} of them this session's", d.name());

    let released = edit(d, &a, "release", json!({}));
    assert_eq!(books(d), held - reserved, "{}: the session's reservation went back", d.name());
    let after = state(d, &a, &["transcript", "panel", "log"]);
    assert_eq!(after["panel"]["reserved_bytes"], 0);
    let same = |x: &Value, y: &Value| {
        let (mut x, mut y) = (scrub(x, d.dir(), &d.client()), scrub(y, d.dir(), &d.client()));
        for v in [&mut x, &mut y] {
            v["panel"].as_object_mut().unwrap().remove("reserved_bytes");
        }
        assert_eq!(x, y, "{}: the conversation is as it was", d.name());
    };
    same(&before, &after);
    assert_eq!((released["turns"].as_u64(), released["user_name"].as_str()), (Some(2), Some("Kirt")));
    // again: nothing to give back, nothing wrong
    edit(d, &a, "release", json!({}));
    assert_eq!(books(d), held - reserved);
    // a scripted turn generates nothing and asks for nothing
    send(d, &a, "one more", json!({"scripted_reply": "<mood:smile>ok."}));
    send(d, &b, "one more", json!({"scripted_reply": "<mood:smile>ok."}));
    assert_eq!(books(d), held - reserved);

    // the next generated turn: the reservation is back, the prompt is primed whole, and
    // the reply is the one of the session that kept its cache
    let (ta, tb) = (send(d, &a, "what do you remember?", json!({"seed": 52})), send(d, &b, "what do you remember?", json!({"seed": 52})));
    assert_eq!(books(d), held, "{}", d.name());
    assert_eq!(state(d, &a, &["panel"])["panel"]["reserved_bytes"], reserved);
    assert_eq!((ta["stats"]["reused"].as_u64(), ta["stats"]["fed"].as_u64()), (Some(0), ta["stats"]["prompt_tokens"].as_u64()), "the released session primes its whole prompt: {}", ta["stats"]);
    assert!(tb["stats"]["reused"].as_u64().unwrap() > 0, "the other one reuses its cache: {}", tb["stats"]);
    for k in ["visible", "raw", "stop", "mood"] {
        assert_eq!(ta[k], tb[k], "{}: {k}", d.name());
    }
    assert_eq!(ta["stats"]["generated"], tb["stats"]["generated"]);
    let events = stream(d, &a, &|e| e.kind == "done" && e.data["turn"] == 3);
    let whats: Vec<&Value> = of(&events, "changed").iter().map(|e| &e.data["what"]).collect();
    assert_eq!(whats.iter().filter(|w| **w == "release").count(), 2, "{whats:?}");
    // a model switched while released asks at the next turn, not before
    edit(d, &a, "release", json!({}));
    edit(d, &a, "set_model", json!({"model": "tiny-moe"}));
    assert_eq!(state(d, &a, &["panel"])["panel"]["reserved_bytes"], 0);
    let t = send(d, &a, "and now?", json!({"seed": 53}));
    assert!(t["stats"]["generated"].as_u64().unwrap() > 0 && state(d, &a, &["panel"])["panel"]["reserved_bytes"].as_u64().unwrap() > 0);
}

/// A session that released its KV cache asks for it again before it generates, under the
/// memory guard: on a machine without the room the turn is refused and nothing has
/// changed, a regenerate keeps the turn it would have replaced, and a context cap that
/// could not be reserved is refused when it is set.
#[test]
fn a_released_session_can_be_refused_its_cache() {
    // (no credit for bytes just freed: what is available is what the probe says)
    let probe = Arc::new(FixedProbe::machine(64 * GIB, 32 * GIB, 8));
    let governor = Governor::new(probe.clone(), GovernorConfig { headroom_bytes: Some(0), safety_factor: 1.0, worker_overhead_bytes: 0, probe_ttl_ms: 0, credit_ttl_ms: 0, ..Default::default() }, None);
    let ctx = ctx_on(governor.clone(), None);
    let mut d = InProcess::on(ctx.clone(), Caller::tui("starved"), doors::door_dir("in-process", "starved"));
    let id = open(&mut d, json!({"reply_cap": 8}));
    send(&mut d, &id, "hello there", json!({"seed": 61}));
    let base = governor.reserved_bytes();
    let session = state(&mut d, &id, &["panel"])["panel"]["reserved_bytes"].as_u64().unwrap();
    edit(&mut d, &id, "release", json!({}));
    assert_eq!(governor.reserved_bytes(), base - session);
    let before = state(&mut d, &id, &["transcript"]);
    // one byte less free than the session's cache needs
    probe.update(|i| i.available_bytes = Some(session - 1));
    let refused = d.call("chat_send", json!({"session_id": id, "user": "tell me about the wired", "seed": 62}));
    assert!(matches!(&refused, Outcome::Refused(a) if a["shortfall_bytes"].as_u64().unwrap() > 0), "{refused:?}");
    assert!(matches!(d.call("chat_edit", json!({"session_id": id, "op": "regenerate"})), Outcome::Refused(_)));
    assert!(matches!(d.call("chat_edit", json!({"session_id": id, "op": "set_config", "args": {"ctx_cap": 4096}})), Outcome::Refused(_)));
    let after = state(&mut d, &id, &["transcript"]);
    assert_eq!(scrub(&before, d.dir(), "starved"), scrub(&after, d.dir(), "starved"), "a refused turn starts nothing and takes nothing back");
    assert_eq!(governor.reserved_bytes(), base - session);
    // a scripted turn and a lower cap need no room
    send(&mut d, &id, "hello again", json!({"scripted_reply": "<mood:smile>hi."}));
    edit(&mut d, &id, "set_config", json!({"ctx_cap": 64}));
    // with room again the turn runs, and the session is on the books at its cap
    probe.update(|i| i.available_bytes = Some(32 * GIB));
    let turn = send(&mut d, &id, "tell me about the wired", json!({"seed": 62}));
    assert!(turn["notice"].is_null() && turn["stats"]["generated"].as_u64().unwrap() > 0, "{turn}");
    let model = ctx.model(MODEL).unwrap().1;
    assert_eq!(governor.reserved_bytes(), base - session + resources::estimate_session(&model.cfg, 64).total_bytes);
    ok(&mut d, "chat_close", json!({"session_id": id}));
    assert_eq!(governor.reserved_bytes(), base - session);
}

/// A send that is cancelled before the engine has done anything, on a session that holds
/// its cache, answers as it always did: Ok, with the turn recorded as stopped and empty.
/// The stream says the same. (Nothing is queued here: the stop is the engine's own.)
#[test]
fn a_send_cancelled_at_once_is_a_stopped_empty_turn() {
    let ctx = ctx_on(roomy().1, None);
    let caller = Caller::tui("early");
    let mut d = InProcess::on(ctx.clone(), caller.clone(), doors::door_dir("in-process", "early"));
    for pace in [false, true] {
        let id = open(&mut d, json!({"reply_cap": 8}));
        let call = ctx.open_call(&caller, &format!("early-{pace}"), "chat_send").unwrap();
        assert!(ctx.bus.cancel(&format!("early-{pace}")));
        let turn = Outcome::of(call.run(json!({"session_id": id, "user": "hello there", "seed": 61, "pace": pace}))).ok("a cancelled send answers");
        assert_eq!((turn["stop"].as_str(), turn["stats"]["generated"].as_u64(), turn["raw"].as_str(), turn["user"].as_str(), turn["index"].as_u64()), (Some("stopped"), Some(0), Some(""), Some("hello there"), Some(1)), "{turn}");
        let events = stream(&mut d, &id, &done);
        assert_eq!(kinds(&events), ["changed", "done"], "pace {pace}");
        let closing = &events[1].data;
        assert_eq!((&closing["stop"], &closing["generated"], &closing["turn"], &closing["visible"], &closing["raw"]), (&json!("stopped"), &json!(0), &json!(0), &json!(""), &json!("")));
        let st = state(&mut d, &id, &["transcript", "panel"]);
        assert_eq!((st["turns"].as_u64(), st["transcript"][0]["stop"].as_str(), st["panel"].get("reply")), (Some(1), Some("stopped"), None));
        // and the session is as usable as before
        assert!(send(&mut d, &id, "hello again", json!({"seed": 62}))["stats"]["generated"].as_u64().unwrap() > 0);
    }
}

/// When a client goes away, the sessions it opened give their KV caches back and keep
/// their conversations; another client's sessions, and one opened without a client, stay
/// as they are. (`Ctx::drop_client` is to call this; until it does, the table is asked.)
#[test]
fn a_client_that_goes_releases_its_chats() {
    let (_, governor) = roomy();
    let ctx = ctx_on(governor.clone(), None);
    let mut mine = InProcess::on(ctx.clone(), Caller::tui("window-a"), doors::door_dir("in-process", "gone-a"));
    let mut theirs = InProcess::on(ctx.clone(), Caller::tui("window-b"), doors::door_dir("in-process", "gone-b"));
    let (a, a2, b) = (open(&mut mine, json!({"reply_cap": 8})), open(&mut mine, json!({"reply_cap": 8})), open(&mut theirs, json!({"reply_cap": 8})));
    let bare = ops::run_op(&ctx, "chat_open", json!({"model": MODEL, "seed": 3}), &ops::JobCtl::new("bare")).unwrap()["session_id"].as_str().unwrap().to_string();
    send(&mut mine, &a, "hello there", json!({"seed": 61}));
    stream(&mut mine, &a, &done);
    send(&mut theirs, &b, "hello there", json!({"seed": 61}));
    let reserved = |d: &mut InProcess, id: &str| state(d, id, &["panel"])["panel"]["reserved_bytes"].as_u64().unwrap();
    let (held, each) = (governor.reserved_bytes(), reserved(&mut mine, &a));
    // a reply of the client is in flight when it goes: its call is cancelled, then its chats are released
    let call = mine.begin("chat_send", json!({"session_id": a, "user": "tell me about the wired", "seed": 62, "pace": true}));
    stream(&mut mine, &a, &|e| e.kind == "text" && e.data["index"] == 1);
    ctx.bus.cancel_client("window-a");
    assert_eq!(ctx.chats.release_client(&ctx, "window-a"), 2);
    assert_eq!(mine.end(&call).ok("the stopped turn")["stop"], "stopped");
    assert_eq!(governor.reserved_bytes(), held - 2 * each);
    assert_eq!((reserved(&mut mine, &a), reserved(&mut mine, &a2), reserved(&mut theirs, &b), reserved(&mut theirs, &bare)), (0, 0, each, each));
    let events = stream(&mut mine, &a, &|e| e.kind == "changed" && e.data["what"] == "release");
    assert_eq!(kinds(&events)[events.len() - 2], "done", "the reply had ended before the cache went");
    // the conversation is there, and goes on
    assert_eq!(state(&mut mine, &a, &[])["turns"], 2);
    assert!(send(&mut mine, &a, "and now?", json!({"seed": 63}))["stats"]["generated"].as_u64().unwrap() > 0);
    assert_eq!((ctx.chats.release_client(&ctx, "window-a"), ctx.chats.release_client(&ctx, "nobody")), (1, 0));
    // a call of the client that was cancelled before it began does not take the cache
    // back: it does nothing
    let late = ctx.open_call(&Caller::tui("window-a"), "late", "chat_send").unwrap();
    ctx.bus.cancel_client("window-a");
    let out = Outcome::of(late.run(json!({"session_id": a, "user": "too late", "seed": 64})));
    assert_eq!((out, reserved(&mut mine, &a), state(&mut mine, &a, &[])["turns"].as_u64()), (Outcome::Cancelled, 0, Some(3)));
    assert_eq!(governor.reserved_bytes(), held - 2 * each);
}

// ---- the replaced reply ------------------------------------------------------------------------

/// After `script_reply` replaced a reply, `chat_flag {scope: "replaced"}` records the pair:
/// the reply that was replaced as the rejected one, the replacement as its corrected
/// reply; the record is the one the terminal UI's F3 writes. It is written once, while the
/// replacement is the last turn, takes nothing of a verdict, and leaves a mark.
fn the_replaced_reply_can_be_flagged(d: &mut dyn Door) {
    let config = json!({"reply_cap": 8});
    let id = open(d, config.clone());
    let mut tui = TuiChat::new(MODEL, config);
    let ledger = d.dir().join("ledger").to_str().unwrap().to_string();
    let original = send(d, &id, "tell me about the wired", json!({"seed": 71}));
    let events = stream(d, &id, &done);
    tui.turn("tell me about the wired", 71);
    let flag_it = |d: &mut dyn Door, more: Value| {
        let mut args = json!({"session_id": id, "scope": "replaced", "label": "bad", "ledger": ledger});
        for (k, v) in more.as_object().unwrap() {
            args[k] = v.clone();
        }
        d.call("chat_flag", args)
    };
    // nothing was replaced yet
    assert!(matches!(flag_it(d, json!({})), Outcome::Failed(m) if m.contains("no replaced reply")));

    let text = "<mood:idle>the wired is where everyone is connected.";
    let replaced = edit(d, &id, "script_reply", json!({"text": text}));
    assert_eq!((replaced["replaced"].clone(), state(d, &id, &["panel"])["panel"]["replaced"].clone()), (json!({"turn": 0}), json!({"turn": 0})));
    let want = tui.script(text).expect("the terminal UI offers the pair");

    // it takes a session, the label and the ledger, and nothing of a verdict
    for more in [json!({"tags": ["loop"]}), json!({"note": "n"}), json!({"rating": 2}), json!({"corrected_reply": "x"}), json!({"turn": 0}), json!({"label": "good"}), json!({"session_file": "s.json", "session_id": null})] {
        assert!(matches!(flag_it(d, more.clone()), Outcome::BadArgs(_)), "{}: {more}", d.name());
    }
    assert!(matches!(d.call("chat_flag", json!({"scope": "replaced", "label": "bad", "ledger": ledger})), Outcome::BadArgs(_)));
    assert!(matches!(d.call("chat_flag", json!({"session_id": id, "scope": "replaced", "label": "bad"})), Outcome::BadArgs(_)));
    assert_eq!(state(d, &id, &["panel"])["panel"]["replaced"], json!({"turn": 0}), "a refused call leaves the pair to be recorded");

    let receipt = flag_it(d, json!({})).ok("the pair");
    let summary = &receipt["report"]["flag"];
    assert_eq!((receipt["schema"].as_str(), receipt["report"]["records"].as_u64()), (Some("lain-eval/chat_flag/v1"), Some(1)));
    assert_eq!((summary["kind"].as_str(), summary["scope"].as_str(), summary["label"].as_str(), summary["corrected"].as_bool(), summary["turns"].as_u64(), summary["source"].as_str()), (Some("chat"), Some("reply"), Some("bad"), Some(true), Some(1), Some(d.origin())), "{}: {summary}", d.name());
    let got = ok(d, "flags_get", json!({"ledger": ledger, "id": summary["id"]}))["report"].clone();
    // the record of the terminal UI, but for who wrote it, when, and the hashes that pin
    // the model (an op fills them in when the turn runs, the terminal UI when it flags)
    let mut want = serde_json::to_value(&want).unwrap();
    let mut got_cmp = got.clone();
    for v in [&mut want, &mut got_cmp] {
        for k in ["id", "created_utc", "source", "model"] {
            v.as_object_mut().unwrap().remove(k);
        }
        let t = v["turns"][0].as_object_mut().unwrap();
        t.remove("run");
        let stats = t["stats"].as_object_mut().unwrap();
        stats.retain(|k, _| !k.ends_with("_seconds"));
    }
    assert_eq!(as_read(&got_cmp), as_read(&want), "{}", d.name());
    // the replaced reply is the rejected one, as it was generated; the replacement is the correction
    let t = &got["turns"][0];
    assert_eq!((t["raw"].as_str(), t["user"].as_str(), got["corrected_reply"].as_str(), got["target"].as_u64()), (original["raw"].as_str(), Some("tell me about the wired"), Some(text), Some(0)));
    assert_eq!(t["tokens"].as_array().unwrap().iter().map(|x| x["id"].clone()).collect::<Vec<_>>(), token_rows(&events).iter().map(|x| x["id"].clone()).collect::<Vec<_>>());
    assert_eq!(got["model"]["id"], MODEL);
    assert!(got["model"]["weights_sha256"].is_string() && t["run"]["weights_sha256"].is_string());

    // it leaves a mark, and is written once
    let p = state(d, &id, &["panel"])["panel"].clone();
    assert_eq!((p["flags"].clone(), p.get("replaced")), (json!([{"turn": 0, "label": "pair"}]), None));
    assert!(matches!(flag_it(d, json!({})), Outcome::Failed(m) if m.contains("no replaced reply")));
    let events = stream(d, &id, &|e| e.kind == "changed" && e.data["what"] == "flag");
    assert_eq!(of(&events, "changed").iter().map(|e| e.data["what"].as_str().unwrap()).collect::<Vec<_>>(), ["script_reply", "flag"]);
    // the pair exports as a preference: the correction chosen, the replaced reply rejected
    let out_dir = d.dir().join("export").to_str().unwrap().to_string();
    let export = ok(d, "flags_export", json!({"ledger": ledger, "out_dir": out_dir}));
    assert_eq!(export["report"]["pairs"], 1, "{}", export["report"]);

    // once the conversation has moved on, the replaced reply is no longer the last turn's
    send(d, &id, "and you?", json!({"seed": 72}));
    edit(d, &id, "script_reply", json!({"text": "<mood:smile>i am here."}));
    assert_eq!(state(d, &id, &["panel"])["panel"]["replaced"], json!({"turn": 1}));
    send(d, &id, "ok", json!({"scripted_reply": "<mood:smile>ok."}));
    assert!(state(d, &id, &["panel"])["panel"].get("replaced").is_none());
    assert!(matches!(flag_it(d, json!({})), Outcome::Failed(m) if m.contains("no replaced reply")));
    assert_eq!(ok(d, "flags_list", json!({"ledger": ledger}))["report"]["records"], 1);
    // a scope that is none of the four is still a usage error
    assert!(matches!(d.call("chat_flag", json!({"session_id": id, "scope": "page", "label": "bad", "ledger": ledger})), Outcome::BadArgs(m) if m.contains("\"replaced\"")));
}

/// A session keeps its model loaded, so nothing but the turn itself can notice that the
/// model was exported again: the next generated turn runs on the weights that are on disk
/// then, from an empty KV cache, as a session opened after the export does.
#[test]
fn a_model_exported_again_runs_on_the_next_turn() {
    fn copy_tree(from: &std::path::Path, to: &std::path::Path) {
        std::fs::create_dir_all(to).unwrap();
        for e in std::fs::read_dir(from).unwrap().flatten() {
            let (src, dst) = (e.path(), to.join(e.file_name()));
            if e.file_type().unwrap().is_dir() {
                copy_tree(&src, &dst);
            } else {
                std::fs::copy(&src, &dst).unwrap();
            }
        }
    }
    // the export: every weight of the token embedding changes sign, and the file is newer
    fn reexport(dir: &std::path::Path) {
        let path = dir.join("model.safetensors");
        let mut bytes = std::fs::read(&path).unwrap();
        let n = u64::from_le_bytes(bytes[..8].try_into().unwrap()) as usize;
        let header: Value = serde_json::from_slice(&bytes[8..8 + n]).unwrap();
        let t = &header["tok_emb.weight"];
        let (from, to) = (t["data_offsets"][0].as_u64().unwrap() as usize, t["data_offsets"][1].as_u64().unwrap() as usize);
        for i in (8 + n + from..8 + n + to).step_by(4) {
            bytes[i + 3] ^= 0x80;
        }
        std::fs::write(&path, &bytes).unwrap();
        std::fs::File::options().write(true).open(&path).unwrap().set_modified(std::time::SystemTime::now() + Duration::from_secs(60)).unwrap();
    }
    let dir = doors::door_dir("in-process", "reexport");
    let root = dir.join("root");
    copy_tree(&doors::root(), &root);
    let on_root = |client: &'static str| {
        let ctx = Ctx::open_with(root.clone(), roomy().1).expect("the copied root opens");
        ctx.set_settings(Settings::builtin());
        InProcess::on(ctx, Caller::tui(client), doors::door_dir("in-process", client))
    };
    let reply = |d: &mut dyn Door, id: &str| {
        let t = state(d, id, &["transcript"])["transcript"].as_array().and_then(|t| t.last().cloned()).expect("a turn");
        t["raw"].as_str().expect("the reply").to_string()
    };
    let mut d = on_root("reexport-a");
    let id = open(&mut d, json!({"reply_cap": 12}));
    send(&mut d, &id, "hello lain", json!({"seed": 71}));
    let old = reply(&mut d, &id);
    // the same turn again on the same weights is the same reply
    edit(&mut d, &id, "undo", json!({}));
    send(&mut d, &id, "hello lain", json!({"seed": 71}));
    assert_eq!(reply(&mut d, &id), old, "same seed, same weights: the same reply");
    let reserved = d.ctx.governor.reserved_bytes();

    edit(&mut d, &id, "undo", json!({}));
    reexport(&root.join("models").join(MODEL));
    send(&mut d, &id, "hello lain", json!({"seed": 71}));
    let new = reply(&mut d, &id);
    assert_ne!(new, old, "the turn after the export ran on the old weights");
    assert_eq!(d.ctx.loaded().len(), 1, "the context holds the new export only");
    assert_eq!(d.ctx.governor.reserved_bytes(), reserved, "one model and one cache are reserved, as before the export");
    // a session opened after the export says the same: the cache did not carry over
    let mut fresh = on_root("reexport-b");
    let other = open(&mut fresh, json!({"reply_cap": 12}));
    send(&mut fresh, &other, "hello lain", json!({"seed": 71}));
    assert_eq!(reply(&mut fresh, &other), new);
}

// ---- what the front ends asked of the core -----------------------------------------------------

/// `chat_state` without a session answers for the conversation `chat_open` would open:
/// the same state, with nothing opened, no model loaded and nothing reserved. A session
/// opened with `reserve: false` has no reservation until its first generated turn. A turn
/// says whether it is open.
fn a_conversation_before_its_session(d: &mut dyn Door) {
    let config = json!({"reply_cap": 8});
    let parts = ["panel", "transcript", "log", "last_prompt"];
    let draft = "i like the n64";
    let blank = ok(d, "chat_state", json!({"model": MODEL, "config": config, "include": parts, "draft": draft}));
    assert_eq!((&blank["session_id"], &blank["model_id"], &blank["turns"], &blank["variant"]), (&Value::Null, &json!(MODEL), &json!(0), &Value::Null), "{}: {blank}", d.name());
    assert_eq!((&blank["config"]["reply_cap"], &blank["panel"]["reserved_bytes"], &blank["transcript"], &blank["panel"]["last_turn"]), (&json!(8), &json!(0), &json!([]), &Value::Null), "{}", d.name());
    assert!(blank.get("provenance").is_none(), "{}: no weights are hashed for a conversation that is not open", d.name());
    assert_eq!(ok(d, "models_loaded", json!({}))["count"], 0, "{}: the model was looked up, not loaded", d.name());
    assert_eq!(ok(d, "resources", json!({}))["status"]["reserved_bytes"], 0, "{}: nothing is reserved", d.name());
    assert_eq!(ok(d, "chat_state", json!({}))["model_id"], Value::Null, "{}: no model named, none assumed", d.name());

    // the session `chat_open` opens is that conversation; without a reservation when asked so
    let id = ok(d, "chat_open", json!({"model": MODEL, "config": config, "reserve": false}))["session_id"].as_str().unwrap().to_string();
    let opened = ok(d, "chat_state", json!({"session_id": id, "include": parts, "draft": draft}));
    let comparable = |v: &Value| {
        let mut v = scrub(v, d.dir(), &d.client());
        for k in ["session_id", "variant", "provenance"] {
            v.as_object_mut().unwrap().remove(k);
        }
        v
    };
    assert_eq!(comparable(&blank), comparable(&opened), "{}: the state before the session is the state of the session", d.name());
    assert_eq!(opened["panel"]["reserved_bytes"], 0, "{}: reserve false", d.name());
    let other = open(d, config.clone());
    let reserved = state(d, &other, &["panel"])["panel"]["reserved_bytes"].as_u64().unwrap();
    assert!(reserved > 0, "{}: a session opened as before holds its cache from the start", d.name());
    assert!(matches!(d.call("chat_state", json!({"session_id": id, "model": MODEL})), Outcome::BadArgs(_)), "{}: a session has its own model", d.name());
    assert!(matches!(d.call("chat_open", json!({"model": MODEL, "reserve": "no"})), Outcome::BadArgs(_)), "{}", d.name());

    // an edit before the first message reserves nothing; the first generated turn does
    edit(d, &id, "set_name", json!({"name": "Kirt"}));
    assert_eq!(state(d, &id, &["panel"])["panel"]["reserved_bytes"], 0);
    let turn = send(d, &id, "hello there", json!({"seed": 71}));
    assert_eq!(state(d, &id, &["panel"])["panel"]["reserved_bytes"], reserved, "{}", d.name());
    assert_eq!(turn["open"], false, "{}: {turn}", d.name());
    assert_eq!(state(d, &id, &["transcript"])["transcript"][0]["open"], false, "{}", d.name());

    // what a session would start with comes from the settings as it does for chat_open
    ok(d, "settings_set", json!({"values": {"chat.reply_cap": 24, "sampling.temperature": 0.3}, "scope": "session"}));
    let blank = ok(d, "chat_state", json!({"model": MODEL}));
    let opened = ok(d, "chat_open", json!({"model": MODEL, "reserve": false}));
    assert_eq!(blank["config"], opened["config"], "{}", d.name());
    assert_eq!(blank["config"]["reply_cap"], 24, "{}: {}", d.name(), blank["config"]);
    let opened = state(d, opened["session_id"].as_str().unwrap(), &[]);
    assert_eq!((&blank["temperature"], &blank["top_p"], &blank["seed"]), (&opened["temperature"], &opened["top_p"], &opened["seed"]), "{}", d.name());
    assert_eq!(ok(d, "chat_state", json!({"model": MODEL, "config": {"reply_cap": 9}}))["config"]["reply_cap"], 9, "{}: what the caller names holds", d.name());
}

/// The edits a State panel makes without arithmetic of its own: a step of the expression,
/// a memory typed as one line, the boot a new boot begins; and a change of the variant
/// alone keeps the session's reservation as it is.
fn edits_by_step_and_by_line(d: &mut dyn Door) {
    let id = open(d, json!({"reply_cap": 8}));
    let n = MOODS.len();
    let st = edit(d, &id, "set_mood", json!({"step": 1}));
    assert_eq!(st["mood"], MOODS[1], "{}", d.name());
    let st = edit(d, &id, "set_mood", json!({"step": -2}));
    assert_eq!(st["mood"], MOODS[n - 1], "{}: the list wraps", d.name());
    let st = edit(d, &id, "set_mood", json!({"step": 2 * n as i64 + 3}));
    assert_eq!(st["mood"], MOODS[2], "{}", d.name());
    assert_eq!(state(d, &id, &["panel"])["panel"]["mood_index"], 2);
    for wrong in [json!({"step": 1, "mood": "smile"}), json!({"step": "one"}), json!({})] {
        assert!(matches!(d.call("chat_edit", json!({"session_id": id, "op": "set_mood", "args": wrong})), Outcome::BadArgs(_)), "{}: {wrong}", d.name());
    }
    assert_eq!(edit(d, &id, "set_mood", json!({"mood": "smile"}))["mood"], "smile");

    let st = edit(d, &id, "upsert_memory", json!({"line": " like : n64 = likes the N64 ", "importance": 8}));
    let entry = &st["memory"][0];
    assert_eq!((&entry["kind"], &entry["key"], &entry["text"], &entry["importance"]), (&json!("like"), &json!("n64"), &json!("likes the N64"), &json!(8)), "{}: {entry}", d.name());
    for wrong in [json!({"line": "like n64"}), json!({"line": "like:n64"}), json!({"line": "hobby:n64=x"}), json!({"line": 3}), json!({"line": "like:n64=x", "kind": "like"})] {
        assert!(matches!(d.call("chat_edit", json!({"session_id": id, "op": "upsert_memory", "args": wrong})), Outcome::BadArgs(_)), "{}: {wrong}", d.name());
    }
    assert_eq!(state(d, &id, &[])["memory"].as_array().unwrap().len(), 1);

    let boot = st["boot"].as_u64().unwrap();
    let panel = state(d, &id, &["panel"])["panel"].clone();
    assert_eq!(panel["new_boot"], json!({"from": boot, "to": boot + 1, "label": format!("boot {boot} → {}", boot + 1)}), "{}", d.name());
    edit(d, &id, "new_boot", json!({}));
    assert_eq!(state(d, &id, &["panel"])["panel"]["new_boot"]["from"], boot + 1);

    // another variant of the same model: the reservation is the one it had
    let books = |d: &mut dyn Door| ok(d, "resources", json!({}))["status"]["reserved_bytes"].as_u64().unwrap();
    let (held, reserved) = (books(d), panel["reserved_bytes"].as_u64().unwrap());
    let st = edit(d, &id, "set_model", json!({"model": MODEL, "variant": {"quant": "fp32"}}));
    assert_eq!(st["variant"]["quant"], "fp32", "{}: {}", d.name(), st["variant"]);
    assert_eq!((books(d), state(d, &id, &["panel"])["panel"]["reserved_bytes"].as_u64()), (held, Some(reserved)), "{}", d.name());
}

/// A change of the variant alone asks the memory guard for nothing: on a machine with no
/// room for a second cache the session keeps its reservation and the edit is made. (It
/// was refused: the new cache was asked for while the old one was still on the books.)
#[test]
fn a_variant_change_asks_for_no_second_cache() {
    let probe = Arc::new(FixedProbe::machine(64 * GIB, 32 * GIB, 8));
    let governor = Governor::new(probe.clone(), GovernorConfig { headroom_bytes: Some(0), safety_factor: 1.0, worker_overhead_bytes: 0, probe_ttl_ms: 0, credit_ttl_ms: 0, ..Default::default() }, None);
    let ctx = ctx_on(governor.clone(), None);
    let mut d = InProcess::on(ctx.clone(), Caller::tui("variant"), doors::door_dir("in-process", "variant"));
    let id = open(&mut d, json!({"reply_cap": 8}));
    let held = governor.reserved_bytes();
    // nothing is free any more
    probe.update(|i| i.available_bytes = Some(0));
    let st = edit(&mut d, &id, "set_model", json!({"model": MODEL, "variant": {"quant": "fp32"}}));
    assert_eq!(st["variant"]["quant"], "fp32");
    assert_eq!(governor.reserved_bytes(), held);
    // another model does ask, and a refusal leaves the session as it was
    assert!(matches!(d.call("chat_edit", json!({"session_id": id, "op": "set_model", "args": {"model": "tiny-moe"}})), Outcome::Refused(_)));
    assert_eq!((governor.reserved_bytes(), state(&mut d, &id, &[])["model_id"].as_str()), (held, Some(MODEL)));
}

/// On a manual clock: every `text` says how many tokens still wait behind the pace when
/// its token is shown, and the turn is `open` in the transcript until it is closed.
#[test]
fn what_still_waits_is_said_as_each_token_is_shown() {
    let clock = ManualClock::new();
    let ctx = ctx_on(roomy().1, Some(clock.clone()));
    let mut d = InProcess::on(ctx.clone(), Caller::tui(doors::IN_PROCESS_CLIENT), doors::door_dir("in-process", "queued"));
    let config = json!({"reply_cap": 12});
    let id = open(&mut d, config.clone());
    let (topic, gap) = (bus::chat_topic(&id), gap());
    // how many tokens the reply has, from the same engine
    let mut tui = TuiChat::new(MODEL, config);
    let sent = tui.start("tell me about the wired", 5);
    tui.n64_pace = true;
    for ev in sent {
        tui.on_chat(ev);
    }
    let n = tui.pending.iter().filter(|s| !tui.turn_stop_ids.contains(&s.id)).count();
    assert!(n >= 4, "the fixture reply has {n} tokens");
    let mut sub = ctx.bus.subscribe(Some(0), &[topic.clone()]);
    let drain = |sub: &mut bus::Subscription| -> Vec<Event> { std::iter::from_fn(|| sub.next(Duration::ZERO)).collect() };
    let call = d.begin("chat_send", json!({"session_id": id, "user": "tell me about the wired", "seed": 5, "pace": true}));
    settles("the engine has sampled the reply and queued it", || ctx.bus.pending(&topic) >= n);
    drain(&mut sub);
    assert_eq!(state(&mut d, &id, &["transcript"])["transcript"][0]["open"], true);
    for i in 0..n {
        clock.advance(gap);
        let now = drain(&mut sub);
        let text = now.iter().find(|e| e.kind == "text").unwrap_or_else(|| panic!("token {i} is shown with its text: {:?}", kinds(&now)));
        assert_eq!((&text.data["index"], &text.data["queued"]), (&json!(i), &json!(n - 1 - i)), "{}", text.data);
    }
    // the end of the turn (a stop token takes its time first)
    settles("the turn has ended", || {
        clock.advance(gap);
        !ctx.bus.calls().iter().any(|c| c.call_id == call)
    });
    let turn = d.end(&call).ok("the paced send answers");
    assert_eq!(turn["open"], false, "{turn}");
    // an unpaced reply shows each token as it is sampled: nothing waits
    send(&mut d, &id, "and now?", json!({"seed": 6, "pace": false}));
    let texts: Vec<Value> = drain(&mut sub).iter().filter(|e| e.kind == "text").map(|e| e.data["queued"].clone()).collect();
    assert!(!texts.is_empty() && texts.iter().all(|q| *q == 0), "{texts:?}");
}

chat_tests! {
    chat_streams_and_paces => chat_streams_and_paces,
    a_reply_in_flight_does_not_hold_the_panel => a_reply_in_flight_does_not_hold_the_panel,
    the_panel_has_every_row => the_panel_has_every_row,
    scripted_reply_is_atomic => scripted_reply_is_atomic,
    release_keeps_the_conversation => release_keeps_the_conversation,
    the_replaced_reply_can_be_flagged => the_replaced_reply_can_be_flagged,
    a_conversation_before_its_session => a_conversation_before_its_session,
    edits_by_step_and_by_line => edits_by_step_and_by_line,
}

// ---- every door ----------------------------------------------------------------------------------

/// One conversation with a fixed seed through everything this package added, behind each
/// door: the same results and the same events in the same order, after the scrub; and the
/// same results from `ops::run_op` with nothing of the bus in between. (The known-good
/// rows of the registry hold none of these arguments, so the comparison of every op
/// through every door does not see them: this one does.)
#[test]
fn a_chat_is_the_same_through_every_door() {
    // every call of the conversation, as its outcome; the session's id comes back with them
    let script = |call: &mut dyn FnMut(&str, Value) -> Outcome, dir: &std::path::Path| -> (String, Vec<Value>) {
        let ledger = dir.join("ledger").to_str().unwrap().to_string();
        let id = call("chat_open", json!({"model": MODEL, "config": {"reply_cap": 8}, "seed": 3})).ok("chat_open")["session_id"].as_str().unwrap().to_string();
        let calls = [
            ("chat_send", json!({"user": "hello there, i like the n64", "scripted_reply": TAGGED})),
            ("chat_send", json!({"user": "tell me about the wired", "seed": 81})),
            ("chat_state", json!({"include": ["panel", "transcript", "log"], "draft": "do you remember what i like?"})),
            ("chat_send", json!({"user": "are you still awake?", "seed": 82, "pace": true})),
            ("chat_edit", json!({"op": "set_name", "args": {"name": null}})),
            ("chat_edit", json!({"op": "set_nick", "args": {"nick": null}})),
            ("chat_edit", json!({"op": "script_reply", "args": {"text": "<mood:smile>always.<ep:asked if i was awake>"}})),
            ("chat_flag", json!({"scope": "replaced", "label": "bad", "ledger": ledger})),
            ("chat_flag", json!({"scope": "replaced", "label": "bad", "ledger": ledger})),
            ("chat_flag", json!({"scope": "replaced", "label": "good", "ledger": ledger})),
            ("chat_flag", json!({"scope": "reply", "turn": 1, "label": "good", "ledger": ledger})),
            ("chat_state", json!({"include": ["panel"]})),
            ("chat_edit", json!({"op": "delete_episode", "args": {"index": 0}})),
            ("chat_edit", json!({"op": "delete_tool", "args": {"key": "outfit"}})),
            ("chat_edit", json!({"op": "delete_tool", "args": {"key": "outfit"}})),
            ("chat_edit", json!({"op": "undo"})),
            ("chat_edit", json!({"op": "set_sampling", "args": {"seed": 83, "pace": true}})),
            ("chat_edit", json!({"op": "regenerate"})),
            ("chat_edit", json!({"op": "regenerate", "args": {"pace": false}})),
            ("chat_edit", json!({"op": "release"})),
            ("chat_state", json!({"include": ["panel", "transcript"]})),
            ("chat_send", json!({"user": "and now?", "seed": 84, "pace": false})),
            ("chat_edit", json!({"op": "script_reply"})),
            ("chat_state", json!({"include": ["panel", "nothing"]})),
            ("chat_close", json!({})),
        ];
        let out = calls
            .into_iter()
            .map(|(op, mut args)| {
                args["session_id"] = json!(id);
                let outcome = call(op, args.clone()).to_json();
                json!({"op": op, "args": args, "outcome": outcome})
            })
            .collect();
        (id, out)
    };
    let mut doors: Vec<Box<dyn Door>> = vec![Box::new(in_process("same")), Box::new(mcp("same"))];
    doors.extend(common::door_web::open("same"));
    let mut all: Vec<(&'static str, Vec<Value>, Vec<Value>)> = Vec::new();
    for mut d in doors {
        let (dir, client) = (d.dir().to_path_buf(), d.client());
        let (id, results) = script(&mut |op, args| d.call(op, args), &dir);
        let events = stream(d.as_mut(), &id, &|e| e.kind == "changed" && e.data["what"] == "close");
        all.push((d.name(), results.iter().map(|v| scrub(v, &dir, &client)).collect(), scrub_events(&events, &dir, &client)));
    }
    let (first, results, events) = &all[0];
    assert!(events.iter().filter(|e| e["kind"] == "token").count() > 20 && results.len() == 25);
    assert!(results.iter().filter(|r| r["outcome"].get("ok").is_none()).count() == 5, "the script holds its refusals too");
    for (name, r, e) in &all[1..] {
        for (i, (x, y)) in r.iter().zip(results).enumerate() {
            assert_eq!(x, y, "call {i} through {name} and through {first}: {}", doors::first_diff(x, y, "").unwrap_or_default());
        }
        for (i, (x, y)) in e.iter().zip(events).enumerate() {
            assert_eq!(x, y, "event {i} through {name} and through {first}");
        }
        assert_eq!(e.len(), events.len(), "{name} and {first}");
    }
    // and with no door: `ops::run_op` on a context of its own, under a session scope of its
    // own, as the comparison of every op has its fourth side
    let ctx = ctx_on(roomy().1, None);
    let (dir, scope) = (doors::door_dir("bare", "same"), ctx.governor.session(doors::BARE_CLIENT));
    let (_, bare) = script(&mut |op, args| Outcome::of(ops::run_op(&ctx, op, args, &ops::JobCtl::new(ops::new_job_id(op)).in_session(&scope))), &dir);
    for (i, (x, y)) in bare.iter().map(|v| scrub(v, &dir, doors::BARE_CLIENT)).zip(results).enumerate() {
        assert_eq!(&x, y, "call {i} through ops::run_op and through {first}: {}", doors::first_diff(&x, y, "").unwrap_or_default());
    }
    let _ = std::fs::remove_dir_all(&dir);
}
