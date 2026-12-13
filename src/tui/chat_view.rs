//! The chat view: a multi-turn Lain-at-NAVI conversation. The work column holds the
//! transcript and the message section; the State panel (the agent memory, the context, the
//! session's settings, the Lain token set) is a side column from 100 columns and a popup
//! below; the token palette floats over both.
//!
//! The conversation is the core's: a chat session of the bus (`chat_open`, `chat_send`,
//! `chat_state`, `chat_edit`, `chat_flag`). The view keeps what it was last told of it (the
//! state, the turns) and the reply in flight as the events of the session's topic build it;
//! it strips no tag, runs no clock and counts no context. The session is opened by the
//! first thing that needs one, a message or an edit of the State panel: entering the view
//! loads no model and reserves nothing.
//!
//! One call that generates is in flight at most. Whatever would take the conversation as
//! a whole while a reply is being shown (another message, undo, regenerate, a reply of the
//! user's own, a new conversation, another model) stops the reply first: the cancel of its
//! call, waited for, so the core has closed the turn with what was shown before the next
//! call is made.

use super::client::Reply;
use super::flag_view::{mark_role, mark_spans, Mark, MARK_OFFER};
use super::mouse::{Hit, InputBox, Overlay, Scroll, Tip};
use super::theme::{fg, on, Role};
use super::ui::{column_rule, fit, wrap, wrap_words};
use super::{glyph, inspector, keymap, widgets, App, Cols, Focus, JobKind, LineEdit, View};
use crossterm::event::{KeyCode, KeyEvent, KeyModifiers};
use ratatui::layout::Rect;
use ratatui::style::{Modifier, Style};
use ratatui::text::{Line, Span};
use ratatui::widgets::Paragraph;
use ratatui::Frame;
use serde_json::{json, Value};
use std::cell::OnceCell;
use std::path::{Path, PathBuf};
use std::time::Duration;
use tachibana::agent::{MAX_ENTRIES, MAX_EPISODES};
use tachibana::bus::{self, Event};
use tachibana::chat::{CardMode, ChatConfig, Conversation, History, KvMode, StopMode, CTX_PRESETS, REPLY_PRESETS, STREAM_SINK_TOKENS};
use tachibana::config::ModelConfig;
use tachibana::ops::chat_ops::{apply_config, config_json};
use tachibana::resources::{self, OVERRIDE_FIELD};
use tachibana::settings::key;
use tachibana::tok::Utf8Stream;
use unicode_width::UnicodeWidthStr;

/// An editable or actionable row of the State panel.
#[derive(Debug, Clone, PartialEq)]
pub enum Field {
    CtxCap,
    KvMode,
    History,
    ReplyCap,
    StopMode,
    Card,
    Episodes,
    Heuristics,
    TagExec,
    ToolSim,
    AutoEpisode,
    SeedMode,
    Seed,
    Prefill,
    System,
    RawView,
    NewBoot,
    ClearMemory,
    /// The flag ledger directory (Enter edits it).
    FlagLedger,
    Name,
    Nick,
    Aff,
    Trust,
    Play,
    Wired,
    Mood,
    AddMem,
    Mem(usize),
    /// Episode by reverse index (0 = newest).
    Ep(usize),
    Tool(usize),
    /// A section header of the State panel: Enter or a click folds / unfolds it.
    Section(usize),
}

/// Sections of the State panel, in their default order.
pub const SECTIONS: usize = 9;
pub const SEC_SESSION: usize = 5;

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum RowKind {
    /// A section's header. Its value is empty, or says what a folded section holds.
    Header,
    /// A value that can be edited, stepped or run.
    Field,
    /// A value that is only reported.
    Info,
    /// Words of explanation.
    Dim,
    /// A placeholder: nothing there yet, or a token that was not used.
    Faint,
    /// The memory card as it will be fed.
    Card,
    /// A warning: drawn with `!`.
    Warn,
}

pub struct Row {
    pub field: Option<Field>,
    pub kind: RowKind,
    pub label: String,
    pub value: String,
    /// A bar before the value: the part of it that is filled (the context in use).
    pub bar: Option<f64>,
    /// The setting a new conversation takes this value from (`settings::key`): what the
    /// row's balloon explains.
    pub setting: Option<&'static str>,
    /// What the row's balloon says beyond the row itself (the rest of the last turn's
    /// figures behind `last turn`).
    pub more: Option<String>,
}

/// The figures of a turn that its stats row shows, as the core gives them.
#[derive(Debug, Clone, Default)]
pub struct Stats {
    pub prompt_tokens: usize,
    pub generated: usize,
    /// Tokens a second of the engine here; 0 when it measured none.
    pub gen_tps: f64,
    pub seed: u64,
    /// The other figures `transcript` has of a turn. The view draws none of them (the State
    /// panel has the last turn's from `panel`): the tests read them here.
    #[cfg(test)]
    pub reused: usize,
    #[cfg(test)]
    pub fed: usize,
    #[cfg(test)]
    pub ctx_cap: usize,
    #[cfg(test)]
    logp: f64,
    #[cfg(test)]
    entropy: f64,
}

#[cfg(test)]
impl Stats {
    pub fn mean_logprob(&self) -> f64 {
        self.logp
    }
    pub fn mean_entropy(&self) -> f64 {
        self.entropy
    }
}

/// A turn of the transcript as the view shows it: what `chat_state`'s `transcript` says of
/// it, or, for the reply in flight, what the events of the session have added so far.
#[derive(Debug, Clone, Default)]
pub struct Turn {
    pub user: String,
    pub visible: String,
    pub raw: String,
    /// The expression in front of the reply, by name.
    pub mood: Option<String>,
    /// Why the reply ended, in the core's words; none while it is open.
    pub stop: Option<String>,
    pub scripted: bool,
    /// The turn was not run: why.
    pub notice: Option<String>,
    pub open: bool,
    pub role_tokens: usize,
    pub tags: usize,
    pub stats: Stats,
    #[cfg(test)]
    pub turns_in_context: usize,
    #[cfg(test)]
    pub mood_first: bool,
    #[cfg(test)]
    pub card: String,
}

fn count(v: &Value) -> usize {
    v.as_u64().unwrap_or(0) as usize
}

fn str_of(v: &Value) -> String {
    v.as_str().unwrap_or_default().to_string()
}

#[cfg(test)]
fn str_of_card(t: &Value) -> String {
    t["card"].as_str().unwrap_or_default().to_string()
}

impl Turn {
    /// A turn of `chat_state`'s `transcript`.
    fn of(t: &Value) -> Turn {
        let s = &t["stats"];
        let (stop, notice) = (t["stop"].as_str().map(String::from), t["notice"].as_str().map(String::from));
        Turn {
            user: str_of(&t["user"]),
            visible: str_of(&t["visible"]),
            raw: str_of(&t["raw"]),
            mood: t["mood"].as_str().map(String::from),
            open: stop.is_none() && notice.is_none(),
            stop,
            scripted: t["scripted"] == true,
            notice,
            role_tokens: count(&s["role_tokens"]),
            tags: count(&s["tags"]),
            stats: Stats {
                prompt_tokens: count(&s["prompt_tokens"]),
                generated: count(&s["generated"]),
                gen_tps: s["gen_tps"].as_f64().unwrap_or(0.0),
                seed: s["seed"].as_u64().unwrap_or(0),
                #[cfg(test)]
                reused: count(&s["reused"]),
                #[cfg(test)]
                fed: count(&s["fed"]),
                #[cfg(test)]
                ctx_cap: count(&s["ctx_cap"]),
                #[cfg(test)]
                logp: s["mean_logprob"].as_f64().unwrap_or(0.0),
                #[cfg(test)]
                entropy: s["mean_entropy"].as_f64().unwrap_or(0.0),
            },
            #[cfg(test)]
            turns_in_context: count(&s["turns_in_context"]),
            #[cfg(test)]
            mood_first: s["mood_first"] == true,
            #[cfg(test)]
            card: str_of_card(t),
        }
    }
}

/// The agent memory as the State panel lists it (`chat_state`).
#[derive(Debug, Clone, Default)]
pub struct Memory {
    pub user_name: String,
    pub user_nick: String,
    pub tier: String,
    pub affinity: i64,
    pub trust: i64,
    pub playfulness: i64,
    pub wired_sync: i64,
    pub current_boot: u64,
    /// `{index, kind, key, text, importance, valence, pinned, model, locked}` each.
    pub entries: Vec<Value>,
    /// The newest first: `{turn_id, summary, model_emitted}` each.
    pub episodes: Vec<Value>,
    /// `{key, value}` each.
    pub tools: Vec<Value>,
}

impl Memory {
    fn of(v: &Value) -> Memory {
        let b = &v["bond"];
        let list = |k: &str| v[k].as_array().cloned().unwrap_or_default();
        Memory {
            user_name: str_of(&v["user_name"]),
            user_nick: str_of(&v["user_nick"]),
            tier: str_of(&b["tier"]),
            affinity: b["affinity"].as_i64().unwrap_or(0),
            trust: b["trust"].as_i64().unwrap_or(0),
            playfulness: b["playfulness"].as_i64().unwrap_or(0),
            wired_sync: b["wired_sync"].as_i64().unwrap_or(0),
            current_boot: v["boot"].as_u64().unwrap_or(0),
            entries: list("memory"),
            episodes: list("episodes"),
            tools: list("tools"),
        }
    }
}

/// The conversation as the view holds it. `cfg` is the configuration the conversation is
/// to have: the shell writes it while nothing was said yet (the settings), the State panel
/// edits it, and the view brings the session in line with it before every turn. The turns
/// and the memory are what the core last said.
pub struct Conv {
    pub cfg: ChatConfig,
    pub turns: Vec<Turn>,
    pub memory: Memory,
    /// A reply of this view is being generated or shown.
    live: bool,
    /// Scripted exchanges a test put here directly, until the session has them.
    #[cfg(test)]
    scripted: Vec<(String, String)>,
}

impl Conv {
    pub fn busy(&self) -> bool {
        self.live
    }

    /// A scripted exchange, for the tests that fill a conversation without the keys: kept
    /// here and handed to the session (`chat_send {scripted_reply}`) by the next thing the
    /// view does. The turn counts at once.
    #[cfg(test)]
    pub fn scripted_turn<T>(&mut self, _tok: &T, user: &str, reply: &str) -> Result<(), String> {
        self.scripted.push((user.to_string(), reply.to_string()));
        self.turns.push(Turn { user: user.to_string(), scripted: true, stop: Some("scripted".into()), ..Default::default() });
        Ok(())
    }
}

/// Tokens of the reply in flight that the core has sampled and not shown yet (N64 pacing).
#[derive(Default)]
pub struct Queued(usize);

impl Queued {
    pub fn len(&self) -> usize {
        self.0
    }
}

/// A turn the view has asked for and the core has not begun yet.
#[derive(Clone)]
enum Go {
    Send(String),
    Regenerate,
}

/// What the session was last given, so that only a difference is sent.
#[derive(Default)]
struct Sent {
    /// The model: its id and its directory.
    model: Option<(String, PathBuf)>,
    variant: Value,
    /// The configuration (`cfg_args`).
    cfg: Value,
    /// Temperature, top-p and the seed (null: one drawn per turn).
    sampling: Value,
    /// The call that gave it carried one "run anyway" of the memory dialog.
    forced: bool,
}

pub struct ChatUi {
    pub conv: Conv,
    /// The session's state as `chat_state {include: ["panel", "transcript", "log"]}` last
    /// gave it; before there is a session, the state of a conversation nothing was said in.
    pub(super) state: Value,
    session: Option<String>,
    sent: Sent,
    /// The session holds no KV cache (it was released) until its next generated turn.
    released: bool,
    /// The model was not asked for since the last release: an export written meanwhile
    /// is not the one the session has.
    stale_model: bool,
    /// The KV cache is to be released once no reply is in flight.
    release_wanted: bool,
    /// The call that opens the session or switches its model, while it loads.
    prep: Option<String>,
    /// What that call was given: the session has it once the call has answered.
    opening: Option<Sent>,
    /// The call that generates the reply in flight.
    call: Option<String>,
    /// The turn that starts once `prep` has answered.
    go: Option<Go>,
    /// One "run anyway" of the memory dialog, for the calls of the turn being started.
    forced: bool,
    /// The reply in flight is paced at N64 speed.
    paced: bool,
    /// The turn the events of the session are building.
    stream: Option<usize>,
    /// A turn shown before the core has begun it, and the turn it stands in for (a
    /// regenerated reply).
    provisional: Option<(usize, Option<Turn>)>,
    /// Events of the session up to this one are in the state already.
    floor: u64,
    /// The state is to be read again; `dirty_panel`: all of it but the turns.
    dirty: bool,
    dirty_panel: bool,
    /// The message the state's card was made for.
    draft: String,
    /// What the blank state was made from.
    blank_key: String,
    /// `describe {what: ["tokens"]}`: the specials and the moods of the palette.
    tokens: OnceCell<Value>,
    /// The last prompt as fed (`chat_state {include: ["last_prompt"]}`), for the context view.
    last_prompt: Vec<u32>,
    pub input: LineEdit,
    /// Inline editor of the State panel.
    pub edit: LineEdit,
    pub editing: Option<Field>,
    pub side_sel: usize,
    pub(super) side_scroll: usize,
    /// Keep the selected row of the State panel in view. The wheel clears it so the list can be
    /// scrolled away from the selection; moving the selection sets it again.
    pub(super) side_follow: bool,
    /// Folded sections of the State panel (by default-order index). Session starts folded:
    /// its settings rarely change, and their defaults are in the Settings tab.
    pub collapsed: [bool; SECTIONS],
    /// Show the Session section first.
    pub session_top: bool,
    pub raw_view: bool,
    pub ctx_view: bool,
    pub scroll_back: usize,
    pub palette_sel: usize,
    /// Tokens generated but not shown yet.
    pub pending: Queued,
    /// Priming progress: (done, total, reused).
    pub prime: Option<(usize, usize, usize)>,
    pub mac_tps: f64,
}

impl ChatUi {
    pub fn new(cfg: Option<&ModelConfig>) -> Self {
        let cfg = match cfg {
            Some(c) => ChatConfig::for_model(c),
            None => ChatConfig {
                system: String::new(),
                card: CardMode::Verbose,
                episodes: true,
                heuristics: true,
                exec_tags: true,
                sim_tools: true,
                auto_episode: true,
                kv_mode: KvMode::Stream,
                ctx_cap: 512,
                reply_cap: 128,
                history: History::Fit,
                stop: StopMode::EosEnd,
                prefill: String::new(),
            },
        };
        Self {
            conv: Conv {
                cfg,
                turns: Vec::new(),
                memory: Memory::default(),
                live: false,
                #[cfg(test)]
                scripted: Vec::new(),
            },
            state: Value::Null,
            session: None,
            sent: Sent::default(),
            released: false,
            stale_model: false,
            release_wanted: false,
            prep: None,
            opening: None,
            call: None,
            go: None,
            forced: false,
            paced: false,
            stream: None,
            provisional: None,
            floor: 0,
            dirty: false,
            dirty_panel: false,
            draft: String::new(),
            blank_key: String::new(),
            tokens: OnceCell::new(),
            last_prompt: Vec::new(),
            input: LineEdit::default(),
            edit: LineEdit::default(),
            editing: None,
            side_sel: 0,
            side_scroll: 0,
            side_follow: true,
            // the session's settings and the three reference sections after them (token
            // counts, what is not simulated, the log) start folded: the panel opens on what
            // changes from turn to turn, without a scrollbar
            collapsed: std::array::from_fn(|i| i >= SEC_SESSION),
            session_top: false,
            raw_view: false,
            ctx_view: false,
            scroll_back: 0,
            palette_sel: 0,
            pending: Queued::default(),
            prime: None,
            mac_tps: 0.0,
        }
    }

    /// The model directory the session's KV cache belongs to; none while it holds none.
    pub(super) fn session_dir(&self) -> Option<&Path> {
        match &self.sent.model {
            Some((_, dir)) if self.session.is_some() && !self.released => Some(dir.as_path()),
            _ => None,
        }
    }

    /// Bytes the session has reserved with the governor (0: no session, or released).
    pub fn reserved_bytes(&self) -> u64 {
        self.state["panel"]["reserved_bytes"].as_u64().unwrap_or(0)
    }
}

fn cycle<T: PartialEq + Copy>(all: &[T], cur: T, d: i32) -> T {
    let i = all.iter().position(|x| *x == cur).unwrap_or(0) as i32;
    all[(i + d).rem_euclid(all.len() as i32) as usize]
}

fn on_off(b: bool) -> String {
    if b { "on".into() } else { "off".into() }
}

/// A configuration as the arguments of `chat_open {config}` and `set_config` (what
/// `config_json` gives, less the figure the core derives).
fn cfg_args(c: &ChatConfig) -> Value {
    let mut v = config_json(c);
    if let Some(o) = v.as_object_mut() {
        o.remove("reply_budget");
    }
    v
}

/// The fields of `want` that `have` does not have so.
fn difference(want: &Value, have: &Value) -> Value {
    let mut d = serde_json::Map::new();
    for (k, v) in want.as_object().into_iter().flatten() {
        if have.get(k) != Some(v) {
            d.insert(k.clone(), v.clone());
        }
    }
    Value::Object(d)
}

/// The refusal of the memory guard as the memory dialog takes it.
fn refusal(e: &anyhow::Error) -> Value {
    let a = bus::error_json(e)["assessment"].clone();
    json!({"error": "resource_refused", "message": a["message"], "assessment": a})
}

/// The edits of `chat_edit` that take the conversation as a whole: they wait for a reply in
/// flight, so the view stops it first.
const WHOLE: [&str; 6] = ["undo", "script_reply", "clear_turns", "new_boot", "clear_memory", "release"];

/// The token palette: the specials, then one ready-made `<mood:…>` per expression
/// (`describe {what: ["tokens"]}`).
fn palette_items(app: &App) -> Vec<(String, String)> {
    let t = app.chat_tokens();
    let mut v: Vec<(String, String)> = t["specials"].as_array().into_iter().flatten().map(|s| (format!("{:>2}  {}", s["id"].as_u64().unwrap_or(0), s["text"].as_str().unwrap_or_default()), str_of(&s["text"]))).collect();
    for (i, m) in t["moods"].as_array().into_iter().flatten().filter_map(|m| m.as_str()).enumerate() {
        v.push((format!("mood {i:>2}  <mood:{m}>"), format!("<mood:{m}>")));
    }
    v
}

impl App {
    /// The specials and the moods (`describe {what: ["tokens"]}`), asked once.
    fn chat_tokens(&self) -> &Value {
        self.chat.tokens.get_or_init(|| match self.client.call(None, "describe", json!({"what": ["tokens"]})) {
            Ok(v) => v["tokens"].clone(),
            Err(_) => Value::Null,
        })
    }

    /// What the session is to run as: the selected model (its id, its directory) and the
    /// variant the strip says.
    fn chat_want(&self) -> Option<(String, PathBuf, Value)> {
        let e = self.selected()?;
        let mut variant = json!({"quant": if self.qat { "n64" } else { "fp32" }});
        if let Some(k) = self.eff_k(e) {
            variant["top_k"] = json!(k);
        }
        Some((e.id.clone(), e.dir.clone(), variant))
    }

    /// The sampling values the strip says: a fixed seed, or null for one drawn per turn.
    fn chat_sampling(&self) -> Value {
        let seed = if self.seed_random[View::Chat.index()] { Value::Null } else { json!(self.seed) };
        json!({"temperature": self.temperature, "top_p": self.top_p, "seed": seed})
    }

    /// The arguments of `chat_open` for the conversation as the view holds it, and what
    /// the session then has.
    fn chat_open_args(&self, force: bool) -> Option<(Value, Sent)> {
        let (id, dir, variant) = self.chat_want()?;
        let (cfg, sampling) = (cfg_args(&self.chat.conv.cfg), self.chat_sampling());
        let mut a = json!({"model": id, "variant": variant, "config": cfg, "temperature": sampling["temperature"], "top_p": sampling["top_p"]});
        if !sampling["seed"].is_null() {
            a["seed"] = sampling["seed"].clone();
        }
        if force {
            a[OVERRIDE_FIELD] = json!("off");
        }
        Some((a, Sent { model: Some((id, dir)), variant, cfg, sampling, forced: force }))
    }

    /// The session is open: the view keeps its id and what it was opened with.
    fn chat_opened(&mut self, answer: &Value, sent: Sent) {
        let Some(id) = answer["session_id"].as_str() else { return };
        let forced = sent.forced;
        self.chat.session = Some(id.to_string());
        self.chat.sent = sent;
        self.chat.released = false;
        self.chat.stale_model = false;
        if forced {
            // "this run" was for the call: the session keeps no policy of its own from it
            let _ = self.client.call(None, "resources_policy", json!({"scope": "session", "session_id": id, "policy": "clear"}));
        }
    }

    /// The session's id, opening the session when there is none yet: for an edit of the
    /// State panel, which the core makes. The call loads the model if nothing has yet, on
    /// this thread: the edit that asked is made on the session in the same breath. None,
    /// with the reason on the status line, when it cannot be opened now.
    fn chat_session(&mut self) -> Option<String> {
        if let Some(id) = &self.chat.session {
            return Some(id.clone());
        }
        if self.chat.prep.is_some() {
            self.status = "the model is still loading".into();
            return None;
        }
        let Some((args, sent)) = self.chat_open_args(self.mem_exit_ok) else {
            self.status = "no model selected".into();
            return None;
        };
        match self.client.call(None, "chat_open", args) {
            Ok(v) => {
                self.chat_opened(&v, sent);
                // an edit needs the conversation, not its KV cache: nothing is reserved
                // for one before the first turn
                self.chat_release_now();
                self.chat.session.clone()
            }
            Err(e) => {
                self.status = format!("failed: {e:#}");
                None
            }
        }
    }

    /// Brings the session's configuration and sampling in line with what the view holds
    /// (the State panel, the strip, the settings): only what differs is sent.
    fn chat_push(&mut self, force: bool) -> anyhow::Result<()> {
        let Some(id) = self.chat.session.clone() else { return Ok(()) };
        let cfg = cfg_args(&self.chat.conv.cfg);
        let d = difference(&cfg, &self.chat.sent.cfg);
        if d.as_object().map(|o| !o.is_empty()).unwrap_or(false) {
            let mut a = json!({"session_id": id, "op": "set_config", "args": d});
            if force {
                a[OVERRIDE_FIELD] = json!("off");
            }
            self.client.call(None, "chat_edit", a)?;
            self.chat.sent.cfg = cfg;
        }
        let sampling = self.chat_sampling();
        let d = difference(&sampling, &self.chat.sent.sampling);
        if d.as_object().map(|o| !o.is_empty()).unwrap_or(false) {
            self.client.call(None, "chat_edit", json!({"session_id": id, "op": "set_sampling", "args": d}))?;
            self.chat.sent.sampling = sampling;
        }
        Ok(())
    }

    /// The next step towards the turn the view has asked for: the session is opened, or
    /// its model switched (either loads a model, so it runs on a thread of its own and
    /// `chat_reply` goes on from its answer), then the configuration and the sampling
    /// values are brought in line, then the turn is sent.
    fn chat_step(&mut self) {
        if self.chat.prep.is_some() || self.chat.call.is_some() {
            return;
        }
        let Some(go) = self.chat.go.clone() else { return };
        let force = self.chat.forced;
        let Some((id, dir, variant)) = self.chat_want() else {
            self.chat_fail(anyhow::anyhow!("no model selected"));
            return;
        };
        let Some(session) = self.chat.session.clone() else {
            if let Some((args, sent)) = self.chat_open_args(force) {
                self.chat.opening = Some(sent);
                self.chat.prep = Some(self.client.spawn(Some(View::Chat), None, "chat_open", args));
            }
            return;
        };
        // another model or variant; and after a release the model is asked for again, so
        // that an export written meanwhile is the one that runs
        let same = self.chat.sent.model.as_ref().map(|m| m.0 == id).unwrap_or(false) && self.chat.sent.variant == variant;
        if !same || self.chat.stale_model {
            // (a session that holds its cache gives it back first: `set_model` would
            // reserve the new one beside it, and the turn primes from scratch either way)
            if !self.chat.released {
                self.chat_release_now();
            }
            let mut a = json!({"session_id": session, "op": "set_model", "args": {"model": id, "variant": variant}});
            if force {
                a[OVERRIDE_FIELD] = json!("off");
            }
            self.chat.opening = Some(Sent { model: Some((id, dir)), variant, ..Default::default() });
            self.chat.prep = Some(self.client.spawn(Some(View::Chat), None, "chat_edit", a));
            return;
        }
        if let Err(e) = self.chat_push(force) {
            self.chat_fail(e);
            return;
        }
        let pace = self.n64_pace;
        let (op, mut args) = match go {
            Go::Send(user) => ("chat_send", json!({"session_id": session, "user": user, "pace": pace})),
            Go::Regenerate => ("chat_edit", json!({"session_id": session, "op": "regenerate", "args": {"pace": pace}})),
        };
        if force {
            args[OVERRIDE_FIELD] = json!("off");
        }
        self.chat.go = None;
        self.chat.forced = false;
        self.chat.paced = pace;
        self.chat.released = false;
        self.chat.call = Some(self.client.spawn(Some(View::Chat), None, op, args));
    }

    /// Starts a turn: the message is on screen at once, the core begins it when the
    /// session is ready. A reply in flight is stopped first (the new call waits for it).
    fn chat_begin(&mut self, go: Go) {
        self.chat_stop();
        self.chat_settle();
        let c = &mut self.chat;
        c.scroll_back = 0;
        c.ctx_view = false;
        match &go {
            Go::Send(user) => {
                c.provisional = Some((c.conv.turns.len(), None));
                c.conv.turns.push(Turn { user: user.clone(), open: true, ..Default::default() });
            }
            Go::Regenerate => {
                if let Some(last) = c.conv.turns.last_mut() {
                    let was = std::mem::replace(last, Turn { user: last.user.clone(), open: true, ..Default::default() });
                    c.provisional = Some((c.conv.turns.len() - 1, Some(was)));
                }
            }
        }
        c.prime = None;
        c.mac_tps = 0.0;
        c.pending = Queued(0);
        c.conv.live = true;
        c.go = Some(go);
        // (as the loads of the view always were: past the check after "until exit")
        self.chat.forced = std::mem::take(&mut self.mem_run_ok) || self.mem_exit_ok;
        self.new_job(JobKind::Chat);
        self.chat_step();
    }

    /// Stops what the view has going and keeps what was shown. A reply in flight is the
    /// cancel of its call: the core closes the turn as stopped with what it had shown,
    /// within a token, and this waits for that, so that whatever the view does next (an
    /// edit, the next message) comes after the stopped turn and finds it closed. A turn
    /// the core had not begun yet (its model was still loading) is not made at all: its
    /// message goes back to the box, and is returned.
    fn chat_cancel(&mut self) -> Option<String> {
        let mut unsent = None;
        if let Some(call) = self.chat.call.take() {
            // (`cancel` says whether the call is still there; the bound is for a call that
            // does not hear it: the edit behind this would then wait at the session itself)
            let asked = std::time::Instant::now();
            while self.client.cancel(&call) && asked.elapsed() < Duration::from_secs(10) {
                std::thread::sleep(Duration::from_millis(1));
            }
            let c = &mut self.chat;
            c.provisional = None;
            c.stream = None;
            c.conv.live = false;
            // everything the call published is behind this, and in the state read now
            c.floor = self.ctx.bus.last_seq();
            self.chat_sync();
        } else if let Some(go) = self.chat.go.take() {
            let c = &mut self.chat;
            match c.provisional.take() {
                Some((i, Some(was))) if i < c.conv.turns.len() => c.conv.turns[i] = was,
                Some((i, None)) => c.conv.turns.truncate(i),
                _ => {}
            }
            if let Go::Send(user) = go {
                if c.input.text.is_empty() {
                    c.input.set(&user);
                }
                unsent = Some(user);
            }
        }
        let c = &mut self.chat;
        for t in c.conv.turns.iter_mut() {
            t.open = false;
        }
        c.conv.live = false;
        c.forced = false;
        c.prime = None;
        c.pending = Queued(0);
        unsent
    }

    /// While the model of a turn is being loaded the session cannot be asked for anything
    /// that takes the conversation as a whole: said on the status line. True when so.
    fn chat_loading(&mut self) -> bool {
        if self.chat.prep.is_some() {
            self.status = "the model is still loading".into();
        }
        self.chat.prep.is_some()
    }

    /// A call of a turn failed before the turn was begun (the model did not load, the
    /// memory guard refused the session): the turn is taken back and its message is in
    /// the box again; a refusal opens the memory dialog.
    fn chat_fail(&mut self, e: anyhow::Error) {
        if self.job.as_ref().map(|j| j.kind == JobKind::Chat).unwrap_or(false) {
            self.job = None;
        }
        self.chat.opening = None;
        self.chat.call = None;
        let c = &mut self.chat;
        match c.provisional.take() {
            Some((i, Some(was))) if i < c.conv.turns.len() => c.conv.turns[i] = was,
            Some((i, None)) if i < c.conv.turns.len() => {
                let user = c.conv.turns[i].user.clone();
                c.conv.turns.truncate(i);
                c.input.set(&user);
            }
            _ => {}
        }
        self.chat_cancel();
        self.chat.dirty = self.chat.session.is_some();
        match bus::error_kind(&e) {
            "resource_refused" => self.mem_refused(false, refusal(&e)),
            "cancelled" => {}
            _ => self.status = format!("failed: {e:#}"),
        }
    }

    /// A progress line of the reply (`loading …`, `priming …`). A warning of the memory
    /// guard that was raised in this turn outlasts it.
    fn chat_progress(&mut self, line: String) {
        let job = self.job.as_ref().map(|j| j.id);
        let warned = self.mem_notice.as_ref().map(|(shown, of)| *shown == self.status && *of == job).unwrap_or(false);
        if !warned {
            self.status = line;
        }
    }

    /// SEAM (the shell calls it for every event of the bus). The events of the session's
    /// topic build the reply in flight, from the `changed` that opens its turn to its
    /// `done`; any other change means: read the state again. True when the view changed
    /// what it shows.
    pub(super) fn chat_event(&mut self, ev: &Event) -> bool {
        if ev.is_gap() {
            // events were lost: the state says what is shown now
            self.chat.stream = None;
            self.chat.dirty = self.chat.session.is_some();
            return self.chat.dirty;
        }
        if ev.kind == "loading" {
            let mine = [&self.chat.prep, &self.chat.call].into_iter().flatten().any(|c| ev.topic == bus::call_topic(c));
            if mine {
                self.chat_progress(format!("loading {} …", ev.data["model_id"].as_str().unwrap_or_default()));
            }
            return mine;
        }
        let Some(id) = self.chat.session.as_deref() else { return false };
        if ev.topic != bus::chat_topic(id) || ev.seq <= self.chat.floor {
            return false;
        }
        let (d, live) = (&ev.data, self.chat.call.is_some());
        let n = |k: &str| count(&d[k]);
        match ev.kind {
            "changed" if d["what"] == "turn" && d["open"] == true => {
                let i = n("turn");
                let c = &mut self.chat;
                // the turn as it starts: the message that was sent, and the prefill
                let user = match c.provisional.take() {
                    Some((p, _)) if p == i => c.conv.turns.get(i).map(|t| t.user.clone()),
                    _ => None,
                };
                c.dirty = true;
                c.conv.turns.truncate(i);
                if c.conv.turns.len() == i {
                    c.conv.turns.push(Turn { user: user.unwrap_or_default(), raw: str_of(&d["raw"]), visible: str_of(&d["visible"]), open: true, ..Default::default() });
                    c.stream = Some(i);
                } else {
                    c.stream = None;
                }
                c.mac_tps = 0.0;
            }
            "changed" => self.chat.dirty = true,
            "prime" => {
                self.chat.prime = Some((n("done"), n("total"), n("reused")));
                if live {
                    self.chat_progress(format!("priming {}/{} (reused {})", n("done"), n("total"), n("reused")));
                }
            }
            "primed" => {
                self.chat.prime = None;
                if live {
                    self.chat_progress(format!("primed: {} reused + {} fed in {:.0} ms", n("reused"), n("fed"), d["seconds"].as_f64().unwrap_or(0.0) * 1e3));
                }
            }
            "token" => {
                let c = &mut self.chat;
                if let Some(t) = c.stream.and_then(|i| c.conv.turns.get_mut(i)) {
                    t.raw.push_str(d["piece"].as_str().unwrap_or_default());
                }
                c.mac_tps = d["mac_tps"].as_f64().unwrap_or(c.mac_tps);
                // how many more wait behind the pace is the core's to say
                c.dirty_panel |= c.paced;
            }
            "text" => {
                let c = &mut self.chat;
                if let Some(t) = c.stream.and_then(|i| c.conv.turns.get_mut(i)) {
                    t.visible.push_str(d["visible"].as_str().unwrap_or_default());
                    t.tags = n("tags");
                    if let Some(m) = d["mood"].as_str() {
                        t.mood = Some(m.to_string());
                    }
                }
                c.dirty_panel |= d["changed"] == true;
            }
            "shift" => {
                if live {
                    self.chat_progress(format!("StreamingLLM window rolled ({}x8 tokens dropped after the 4 sinks)", n("shifts")));
                }
            }
            "done" => {
                let c = &mut self.chat;
                if let Some(t) = c.stream.take().filter(|i| *i == n("turn")).and_then(|i| c.conv.turns.get_mut(i)) {
                    t.raw.push_str(d["raw"].as_str().unwrap_or_default());
                    t.visible.push_str(d["visible"].as_str().unwrap_or_default());
                    t.stop = d["stop"].as_str().map(String::from);
                    t.open = false;
                }
                c.prime = None;
                c.pending = Queued(0);
                c.dirty = true;
            }
            _ => return false,
        }
        true
    }

    /// SEAM (the shell calls it with the answer of a call this view made with
    /// `self.client.spawn(Some(View::Chat), ..)`): the session is open or has its model,
    /// and the turn goes on; or the reply has been shown to its end.
    pub(super) fn chat_reply(&mut self, reply: Reply) {
        let id = Some(reply.call_id.as_str());
        if self.chat.prep.as_deref() == id {
            self.chat.prep = None;
            match (reply.result, self.chat.opening.take()) {
                (Ok(v), Some(sent)) => {
                    if self.chat.session.is_none() {
                        self.chat_opened(&v, sent);
                    } else {
                        // the model was switched: the configuration and the sampling stay as sent
                        self.chat.sent.model = sent.model;
                        self.chat.sent.variant = sent.variant;
                        self.chat.stale_model = false;
                        self.chat.dirty = true;
                    }
                    self.chat_step();
                    if self.chat.release_wanted && self.chat.call.is_none() {
                        self.chat_release_now();
                    }
                }
                (Ok(_), None) => {}
                (Err(e), _) => self.chat_fail(e),
            }
        } else if self.chat.call.as_deref() == id {
            self.chat.call = None;
            match reply.result {
                Ok(v) => self.chat_ended(&v),
                Err(e) => self.chat_fail(e),
            }
        } else if self.chat.session.is_some() {
            // the answer of a call that was stopped: what it left is in the state
            self.chat.dirty = true;
        }
    }

    /// The reply has been shown to its end and its call has answered: the turn's figures
    /// are in the state.
    fn chat_ended(&mut self, answer: &Value) {
        if self.job.as_ref().map(|j| j.kind == JobKind::Chat).unwrap_or(false) {
            self.job = None;
        }
        let c = &mut self.chat;
        c.conv.live = false;
        c.stream = None;
        c.provisional = None;
        // everything the call published is behind this, and in the state read below
        c.floor = self.ctx.bus.last_seq();
        self.chat_sync();
        // (`chat_send` answers with the turn, `regenerate` with the state and the turn in it)
        let turn = if answer["turn"].is_object() { &answer["turn"] } else { answer };
        if let Some(seed) = turn["stats"]["seed"].as_u64().filter(|_| self.seed_random[View::Chat.index()]) {
            // the seed the core drew: the State panel's "last used"
            self.seed = seed;
        }
        self.status = match (turn["notice"].as_str(), turn["stop"].as_str()) {
            (Some(notice), _) => notice.to_string(),
            (None, stop) => format!("reply finished: {}", stop.unwrap_or_default()),
        };
        if self.chat.release_wanted {
            self.chat_release_now();
        }
    }

    /// The session's id, if the conversation has one (the flag dialog's calls).
    pub(super) fn chat_session_id(&self) -> Option<String> {
        self.chat.session.clone()
    }

    /// The state is read again now (a flag was written: the marks are the session's).
    pub(super) fn chat_resync(&mut self) {
        self.chat.floor = self.ctx.bus.last_seq();
        self.chat_sync();
    }

    /// SEAM (the shell calls it when this view's job is taken off before it ended: stopped
    /// by the user or superseded): the reply in flight is stopped.
    pub(super) fn chat_halt(&mut self) {
        self.chat_cancel();
    }

    /// Reads the session's state again: everything the State panel shows, and the turns.
    /// The turn the events are building keeps what they have built.
    fn chat_sync(&mut self) {
        self.chat_read(true);
        if self.chat.ctx_view {
            self.chat_prompt();
        }
    }

    /// The last prompt as the model was fed it (`chat_state {include: ["last_prompt"]}`),
    /// for the context view.
    fn chat_prompt(&mut self) {
        self.chat.last_prompt.clear();
        let Some(id) = self.chat.session.clone() else { return };
        if let Ok(v) = self.client.call(None, "chat_state", json!({"session_id": id, "include": ["last_prompt"]})) {
            self.chat.last_prompt = v["last_prompt"]["ids"].as_array().into_iter().flatten().filter_map(|x| x.as_u64().map(|x| x as u32)).collect();
        }
    }

    /// `turns` false: everything but the turns (the card for another draft, what a tag of
    /// the reply in flight changed, the tokens waiting behind the pace).
    fn chat_read(&mut self, turns: bool) {
        let Some(id) = self.chat.session.clone() else { return };
        self.chat.dirty_panel = false;
        self.chat.dirty &= !turns;
        let draft = self.chat.input.text.clone();
        let include = if turns { json!(["panel", "transcript", "log"]) } else { json!(["panel", "log"]) };
        let mut v = match self.client.call(None, "chat_state", json!({"session_id": id, "include": include, "draft": draft})) {
            Ok(v) => v,
            Err(e) => {
                self.status = format!("failed: {e:#}");
                return;
            }
        };
        let live = self.chat.call.is_some();
        let c = &mut self.chat;
        c.draft = draft;
        c.conv.memory = Memory::of(&v);
        // the configuration: the core's, unless the view holds a change it has not sent yet
        let seen = {
            let mut s = v["config"].clone();
            if let Some(o) = s.as_object_mut() {
                o.remove("reply_budget");
            }
            s
        };
        if cfg_args(&c.conv.cfg) == c.sent.cfg && seen != c.sent.cfg && apply_config(&mut c.conv.cfg, &seen).is_ok() {
            c.sent.cfg = seen;
        }
        if turns {
            let mut list: Vec<Turn> = v["transcript"].as_array().into_iter().flatten().map(Turn::of).collect();
            // the reply in flight is what the events have shown; a turn the core has not
            // begun yet stays as the view put it up
            if let Some(i) = c.stream.filter(|i| *i < c.conv.turns.len()) {
                let mine = c.conv.turns[i].clone();
                if i == list.len() {
                    list.push(mine);
                } else if let Some(t) = list.get_mut(i) {
                    *t = Turn { user: if mine.user.is_empty() { std::mem::take(&mut t.user) } else { mine.user.clone() }, ..mine };
                }
            }
            if let Some((i, _)) = c.provisional.as_ref().filter(|(i, _)| *i < c.conv.turns.len()) {
                let mine = c.conv.turns[*i].clone();
                if *i == list.len() {
                    list.push(mine);
                } else if let Some(t) = list.get_mut(*i) {
                    *t = mine;
                }
            }
            c.conv.turns = list;
        } else {
            v["transcript"] = c.state["transcript"].take();
        }
        let reply = &v["panel"]["reply"];
        if live && reply.is_object() {
            c.pending = Queued(count(&reply["queued"]));
            if c.stream.is_some() {
                let p = &reply["prime"];
                c.prime = p.is_object().then(|| (count(&p["done"]), count(&p["total"]), count(&p["reused"])));
            }
        } else {
            c.pending = Queued(0);
        }
        c.released = v["panel"]["reserved_bytes"].as_u64() == Some(0) && !live;
        c.state = v;
    }

    /// The state of a conversation in which nothing was said, for the view before it has
    /// a session: the shape `chat_state` gives. No operation answers for a conversation
    /// that has no session, so the words of an empty conversation (the card of an empty
    /// memory, the tier of no bond, the first expression) are asked of the library's
    /// conversation here; everything else is empty.
    fn chat_blank(&mut self) {
        let draft = self.chat.input.text.clone();
        let cfg = cfg_args(&self.chat.conv.cfg);
        let (seq_len, n64_tps) = self.selected().map(|e| (e.cfg.as_ref().map(|c| c.seq_len), e.n64_tps.filter(|t| *t > 0.0))).unwrap_or_default();
        let key = format!("{cfg}\n{draft}\n{seq_len:?}\n{n64_tps:?}");
        if key == self.chat.blank_key && !self.chat.state.is_null() {
            return;
        }
        let mut conv = Conversation::new(self.chat.conv.cfg.clone());
        let card = conv.card_for(&draft);
        let tokens = self.chat_tokens();
        let specials: Vec<Value> = tokens["specials"].as_array().into_iter().flatten().map(|s| json!({"id": s["id"], "text": s["text"], "emitted": 0, "in_last_prompt": 0})).collect();
        let state = json!({
            "config": cfg,
            "seq_len": seq_len,
            "user_name": conv.memory.user_name,
            "user_nick": conv.memory.user_nick,
            "bond": {"tier": conv.memory.tier().name(), "affinity": conv.memory.affinity, "trust": conv.memory.trust, "playfulness": conv.memory.playfulness, "wired_sync": conv.memory.wired_sync},
            "mood": conv.mood_name(),
            "boot": conv.memory.current_boot,
            "memory": [],
            "episodes": [],
            "tools": [],
            "next_card": card,
            "turns": 0,
            "transcript_tokens": conv.transcript_tokens(&self.tok),
            "mood_first_rate": conv.mood_first_rate(),
            "transcript": [],
            "log": [],
            "panel": {
                "tier_score": 0,
                "mood_index": conv.mood,
                "moods_total": tokens["moods"].as_array().map(|m| m.len()).unwrap_or(0),
                "card": card,
                "ctx": null,
                "last_turn": null,
                "n64_kv_bytes_now": null,
                "n64_kv_bytes_at_cap": null,
                "reserved_bytes": 0,
                "n64_tps": n64_tps,
                "last_seed": null,
                "role_tokens": 0,
                "caps": {"memory": MAX_ENTRIES, "episodes": MAX_EPISODES},
                "specials": specials,
                "window": [],
                "flags": [],
            },
        });
        let c = &mut self.chat;
        c.conv.memory = Memory::of(&state);
        c.state = state;
        c.draft = draft;
        c.blank_key = key;
    }

    /// Before the view shows or acts on the conversation: the blank state while there is no
    /// session, and with one the card for the message as it is typed now. The turns are
    /// never read here: a frame draws what the events and the last read gave.
    pub(super) fn chat_settle(&mut self) {
        #[cfg(test)]
        self.chat_scripted();
        if self.chat.session.is_none() {
            self.chat_blank();
        } else if self.chat.draft != self.chat.input.text {
            self.chat_read(false);
        }
    }

    /// The scripted exchanges a test put into the conversation directly go to the session,
    /// in their order, under the configuration the test set.
    #[cfg(test)]
    fn chat_scripted(&mut self) {
        if self.chat.conv.scripted.is_empty() {
            return;
        }
        let steps = std::mem::take(&mut self.chat.conv.scripted);
        let Some(id) = self.chat_session() else { panic!("a scripted turn needs a session: {}", self.status) };
        self.chat_push(false).expect("the configuration of a scripted turn");
        for (user, reply) in steps {
            self.client.call(None, "chat_send", json!({"session_id": id, "user": user, "scripted_reply": reply})).expect("a scripted turn");
        }
        self.chat.floor = self.ctx.bus.last_seq();
        self.chat_sync();
    }

    /// One edit of the conversation (`chat_edit`), then the state as it is after it. An
    /// edit that takes the conversation as a whole stops a reply in flight first, and the
    /// op then waits for the stopped turn to close.
    fn chat_edit(&mut self, op: &str, args: Value) -> anyhow::Result<Value> {
        let whole = WHOLE.contains(&op);
        if whole {
            if self.chat_loading() {
                return Err(anyhow::anyhow!("the model is still loading"));
            }
            self.chat_stop();
        }
        self.chat_settle();
        let Some(id) = self.chat_session() else { return Err(anyhow::anyhow!("{}", self.status)) };
        let mut a = json!({"session_id": id, "op": op});
        if !args.is_null() {
            a["args"] = args;
        }
        let answer = self.client.call(None, "chat_edit", a)?;
        if whole {
            // the edit is in the state read now
            self.chat.floor = self.ctx.bus.last_seq();
        }
        self.chat_sync();
        Ok(answer)
    }

    /// As `chat_edit`, for an edit whose failure is said on the status line.
    fn chat_change(&mut self, op: &str, args: Value) -> bool {
        match self.chat_edit(op, args) {
            Ok(_) => true,
            Err(e) => {
                self.status = format!("{e:#}");
                false
            }
        }
    }

    /// The configuration as the State panel just changed it goes to the session, if there
    /// is one (before there is, the session is opened with it). Refused, it is as before.
    fn chat_configure(&mut self, before: ChatConfig) {
        if self.chat.session.is_none() {
            return;
        }
        match self.chat_push(false) {
            Ok(()) => self.chat_sync(),
            Err(e) => {
                self.chat.conv.cfg = before;
                self.status = format!("{e:#}");
            }
        }
    }

    pub(super) fn open_chat(&mut self) {
        if self.view == View::Chat {
            return;
        }
        if self.view == View::Arena {
            self.arena_left();
        }
        if self.busy() && self.job.as_ref().map(|j| j.kind) != Some(JobKind::Eval) {
            self.cancel_job();
        }
        self.view = View::Chat;
        self.focus = Focus::Prompt;
        self.status = "chat: Enter sends, Tab goes to the next pane, Ctrl-Y sends your text as a scripted reply".into();
    }

    pub(super) fn chat_busy(&self) -> bool {
        self.job.as_ref().map(|j| j.kind == JobKind::Chat).unwrap_or(false) || self.chat.conv.busy()
    }

    /// User stop for the chat: the reply in flight is stopped and what was shown stays.
    /// The message of a turn that had not begun is returned.
    pub(super) fn chat_stop(&mut self) -> Option<String> {
        if self.job.as_ref().map(|j| j.kind == JobKind::Chat).unwrap_or(false) {
            self.job = None;
        }
        self.chat_cancel()
    }

    pub(super) fn chat_send(&mut self) {
        let msg = self.chat.input.text.clone();
        if msg.trim().is_empty() {
            self.status = "type a message first".into();
            return;
        }
        let Some(e) = self.selected() else {
            self.status = "no model selected".into();
            return;
        };
        if !e.runnable() {
            self.status = format!("{} is unsupported", e.id);
            return;
        }
        if self.chat_loading() {
            return;
        }
        self.chat.input.set("");
        self.chat_begin(Go::Send(msg));
    }

    /// SEAM (the shell calls it when the chat view is left, another model is picked, or
    /// the app quits). Gives the session's KV cache and its reservation back and keeps the
    /// conversation (`chat_edit {op: "release"}`): the next turn asks for it again and
    /// primes from the transcript. While a reply is in flight the release waits for it to
    /// end (the op would, and this is called from the event loop).
    pub(super) fn chat_release(&mut self) {
        if self.chat.session.is_none() || self.chat.released {
            return;
        }
        if self.chat.call.is_some() || self.chat.prep.is_some() {
            self.chat.release_wanted = true;
            return;
        }
        self.chat_release_now();
    }

    fn chat_release_now(&mut self) {
        self.chat.release_wanted = false;
        let Some(id) = self.chat.session.clone() else { return };
        if self.client.call(None, "chat_edit", json!({"session_id": id, "op": "release"})).is_ok() {
            self.chat.released = true;
            self.chat.stale_model = true;
            self.chat.state["panel"]["reserved_bytes"] = json!(0);
            self.chat.floor = self.chat.floor.max(self.ctx.bus.last_seq());
        }
    }

    /// SEAM (the shell calls it once per pass of the event loop): what the events of the
    /// pass asked to be read again, the pace switched during a reply, and a release that
    /// waited for a reply.
    pub(super) fn chat_pass(&mut self) {
        #[cfg(test)]
        self.chat_scripted();
        if self.chat.dirty {
            self.chat_sync();
        } else if self.chat.dirty_panel {
            self.chat_read(false);
        }
        if let (Some(id), true) = (self.chat.session.clone(), self.chat.call.is_some() && self.chat.paced != self.n64_pace) {
            // `n` during a reply: the core shows what it had queued at once, or paces what comes
            self.chat.paced = self.n64_pace;
            let _ = self.client.call(None, "chat_edit", json!({"session_id": id, "op": "set_sampling", "args": {"pace": self.n64_pace}}));
        }
        if self.chat.release_wanted && self.chat.call.is_none() && self.chat.prep.is_none() {
            self.chat_release_now();
        }
    }

    fn chat_cycle_model(&mut self, d: isize) {
        let runnable: Vec<usize> = self.entries.iter().enumerate().filter(|(_, e)| e.runnable()).map(|(i, _)| i).collect();
        if runnable.is_empty() {
            return;
        }
        // a reply in flight belongs to the old model: stop it, keeping what was shown
        self.chat_stop();
        let cur = runnable.iter().position(|&i| i == self.sel).unwrap_or(0) as isize;
        self.sel = runnable[(cur + d).rem_euclid(runnable.len() as isize) as usize];
        if let Some(e) = self.selected() {
            self.status = format!("chat model: {} (the KV session restarts on the next turn; memory and transcript stay)", e.id);
        }
    }

    fn chat_regenerate(&mut self) {
        if self.chat_loading() {
            return;
        }
        self.chat_stop();
        self.chat_settle();
        if self.chat.session.is_none() || self.chat.conv.turns.is_empty() {
            self.status = "nothing to regenerate".into();
            return;
        }
        self.status = "regenerating the last reply".into();
        self.chat_begin(Go::Regenerate);
    }

    fn chat_undo(&mut self) {
        let unsent = self.chat_stop();
        let undone = match unsent {
            Some(msg) => Some(msg),
            None if self.chat.session.is_none() => {
                self.chat_settle();
                None
            }
            None => self.chat_edit("undo", Value::Null).ok().and_then(|v| v["undone"]["user"].as_str().map(String::from)),
        };
        match undone {
            Some(msg) => {
                self.chat.input.set(&msg);
                self.focus = Focus::Prompt;
                self.status = "last turn undone; memory restored to before it".into();
            }
            None => self.status = "nothing to undo".into(),
        }
    }

    /// Ctrl-Y: the input becomes Lain's reply to the last user message, processed exactly as
    /// model output (`chat_edit {op: "script_reply"}`). When that replaced a reply, the pair
    /// (original = rejected, this text = chosen) is offered, and written only if F3 asks.
    fn chat_script(&mut self) {
        let text = self.chat.input.text.clone();
        if text.is_empty() {
            self.status = "type the scripted reply first, e.g. <mood:blush>h-hi...<mem:name=Kirt>".into();
            return;
        }
        if self.chat_loading() {
            return;
        }
        self.chat_stop();
        self.chat_settle();
        if self.chat.session.is_none() || self.chat.conv.turns.is_empty() {
            self.status = "send a user message first".into();
            return;
        }
        match self.chat_edit("script_reply", json!({"text": text})) {
            Ok(v) => {
                self.chat.input.set("");
                self.chat.scroll_back = 0;
                self.status = "scripted reply applied (tags executed as if the model had emitted them)".into();
                if v["replaced"].is_object() {
                    self.status.push_str(" · F3 records the pair: original = rejected, yours = chosen");
                }
            }
            Err(e) => self.status = format!("{e:#}"),
        }
    }

    fn chat_new_conversation(&mut self) {
        if self.chat_loading() {
            return;
        }
        self.chat_stop();
        self.chat_settle();
        if self.chat.session.is_some() && self.chat_change("clear_turns", Value::Null) {
            self.chat_release();
        }
        self.chat.scroll_back = 0;
        self.status = "new conversation: transcript and KV cleared, memory kept".into();
    }

    /// Moves the State panel's selection to a field (first match). A field inside a folded
    /// section is found too: its section is unfolded for it (Session starts folded).
    #[cfg(test)]
    pub(super) fn chat_select(&mut self, f: &Field) -> bool {
        let find = |app: &mut App| side_rows(app).iter().position(|r| r.field.as_ref() == Some(f));
        let mut at = find(self);
        for i in 0..SECTIONS {
            if at.is_none() && self.chat.collapsed[i] {
                self.chat.collapsed[i] = false;
                at = find(self);
                self.chat.collapsed[i] = at.is_some().then_some(false).unwrap_or(true);
            }
        }
        match at {
            Some(i) => {
                self.chat.side_sel = i;
                true
            }
            None => false,
        }
    }

    /// Saves an open inline edit of the State panel (what Enter does). No-op otherwise.
    pub(super) fn chat_side_commit(&mut self) {
        if self.focus != Focus::SideEdit {
            return;
        }
        let text = self.chat.edit.text.clone();
        if let Some(f) = self.chat.editing.take() {
            self.chat_commit(f, text);
        }
        self.focus = Focus::Side;
    }

    /// Wheel on the value of a State row: steps numbers and cycles. False when the row is not
    /// of that kind.
    pub(super) fn chat_wheel_adjust(&mut self, row: usize, d: i32) -> bool {
        let rows = side_rows(self);
        match rows.get(row).and_then(|r| r.field.clone()) {
            Some(f) if App::wheel_adjustable(&f) => {
                self.chat_adjust(&f, d);
                true
            }
            _ => false,
        }
    }

    /// Scrolls the State panel by `delta` rows without moving the selection.
    pub(super) fn chat_side_scroll(&mut self, delta: isize, max: usize) {
        self.chat.side_follow = false;
        self.chat.side_scroll = (self.chat.side_scroll.min(max) as isize + delta).clamp(0, max as isize) as usize;
    }

    pub(super) fn chat_palette_len(&self) -> usize {
        palette_items(self).len()
    }

    fn chat_adjust(&mut self, f: &Field, d: i32) {
        if let Field::Section(i) = f {
            // ← folds, → unfolds
            if let Some(c) = self.chat.collapsed.get_mut(*i) {
                *c = d < 0;
            }
            return;
        }
        if *f == Field::CtxCap {
            let cap = self.chat.conv.cfg.ctx_cap;
            let i = CTX_PRESETS.iter().position(|&x| x >= cap).unwrap_or(CTX_PRESETS.len() - 1) as i32;
            self.chat_set_cap(CTX_PRESETS[(i + d).clamp(0, CTX_PRESETS.len() as i32 - 1) as usize], false);
            return;
        }
        let view = self.view_idx();
        match f {
            // the strip's values: the session is given them before its next turn
            Field::SeedMode => self.seed_random[view] = !self.seed_random[view],
            Field::Seed => {
                self.seed_random[view] = false;
                self.seed = (self.seed as i64 + d as i64).max(0) as u64;
            }
            Field::RawView => self.chat.raw_view = !self.chat.raw_view,
            // the bond and the expression are the core's to step
            Field::Aff => drop(self.chat_change("adjust_rel", json!({"aff": d}))),
            Field::Trust => drop(self.chat_change("adjust_rel", json!({"trust": d}))),
            Field::Play => drop(self.chat_change("adjust_rel", json!({"play": d}))),
            Field::Wired => drop(self.chat_change("adjust_rel", json!({"wired": d}))),
            Field::Mood => {
                let p = &self.chat.state["panel"];
                let (at, of) = (p["mood_index"].as_i64().unwrap_or(0), p["moods_total"].as_i64().unwrap_or(1).max(1));
                self.chat_change("set_mood", json!({"mood": (at + d as i64).rem_euclid(of)}));
            }
            _ => {
                // the configuration: stepped here, then given to the session
                let before = self.chat.conv.cfg.clone();
                let cfg = &mut self.chat.conv.cfg;
                match f {
                    Field::KvMode => cfg.kv_mode = cycle(&KvMode::ALL, cfg.kv_mode, d),
                    Field::History => cfg.history = cycle(&History::ALL, cfg.history, d),
                    Field::ReplyCap => {
                        let i = REPLY_PRESETS.iter().position(|&x| x >= cfg.reply_cap).unwrap_or(REPLY_PRESETS.len() - 1) as i32;
                        cfg.reply_cap = REPLY_PRESETS[(i + d).clamp(0, REPLY_PRESETS.len() as i32 - 1) as usize];
                    }
                    Field::StopMode => cfg.stop = cycle(&StopMode::ALL, cfg.stop, d),
                    Field::Card => cfg.card = cycle(&CardMode::ALL, cfg.card, d),
                    Field::Episodes => cfg.episodes = !cfg.episodes,
                    Field::Heuristics => cfg.heuristics = !cfg.heuristics,
                    Field::TagExec => cfg.exec_tags = !cfg.exec_tags,
                    Field::ToolSim => cfg.sim_tools = !cfg.sim_tools,
                    Field::AutoEpisode => cfg.auto_episode = !cfg.auto_episode,
                    _ => return,
                }
                self.chat_configure(before);
            }
        }
    }

    /// Brings the context cap to `new`, and the session's reservation with it
    /// (`chat_edit {op: "set_config"}`): raising asks the memory governor for the extra
    /// bytes of the KV cache, and with no session open yet whether one at that cap would
    /// fit (`resources_preflight`); a refusal opens the memory dialog and leaves the cap as
    /// it was. Lowering needs no room. `force`: the dialog's "anyway, this change".
    pub(super) fn chat_set_cap(&mut self, new: usize, force: bool) {
        let old = self.chat.conv.cfg.ctx_cap;
        if new == old {
            return;
        }
        let force = force || self.mem_exit_ok;
        let asked: anyhow::Result<()> = match self.chat.session.clone() {
            Some(id) => {
                let mut a = json!({"session_id": id, "op": "set_config", "args": {"ctx_cap": new}});
                if force {
                    a[OVERRIDE_FIELD] = json!("off");
                }
                self.client.call(None, "chat_edit", a).map(|_| ())
            }
            None if new > old => {
                let mut at_new = self.chat.conv.cfg.clone();
                at_new.ctx_cap = new;
                let before = std::mem::replace(&mut self.chat.conv.cfg, at_new);
                let open = self.chat_open_args(force);
                self.chat.conv.cfg = before;
                match open {
                    Some((args, _)) => match self.client.call(None, "resources_preflight", json!({"op": "chat_open", "arguments": args})) {
                        Ok(v) if v["allowed"] == false => {
                            let a = v["assessment"].clone();
                            self.mem_cap_refused(new, json!({"error": "resource_refused", "message": a["message"], "assessment": a}));
                            return;
                        }
                        Ok(_) => Ok(()),
                        Err(e) => Err(e),
                    },
                    None => Ok(()),
                }
            }
            None => Ok(()),
        };
        match asked {
            Ok(()) => {
                self.chat.conv.cfg.ctx_cap = new;
                if self.chat.session.is_some() {
                    self.chat.sent.cfg["ctx_cap"] = json!(new);
                    self.chat_sync();
                }
                if let Some(s) = self.selected().and_then(|e| e.cfg.as_ref()).map(|c| c.seq_len).filter(|s| new > *s) {
                    self.status = format!("ctx cap {new} is beyond the model's trained seq_len {s}: a what-if, not runnable on N64");
                }
            }
            Err(e) if bus::error_kind(&e) == "resource_refused" => self.mem_cap_refused(new, refusal(&e)),
            Err(e) => self.status = format!("ctx cap not changed: {e:#}"),
        }
    }

    /// Enter on a State row: open the inline editor, toggle, or run the action.
    fn chat_activate(&mut self, f: Field) {
        if let Field::Section(i) = f {
            if let Some(c) = self.chat.collapsed.get_mut(i) {
                *c = !*c;
            }
            return;
        }
        let m = &self.chat.conv.memory;
        let current = match &f {
            Field::Prefill => Some(self.chat.conv.cfg.prefill.clone()),
            Field::System => Some(self.chat.conv.cfg.system.clone()),
            Field::Name => Some(m.user_name.clone()),
            Field::Nick => Some(m.user_nick.clone()),
            Field::Aff => Some(m.affinity.to_string()),
            Field::Trust => Some(m.trust.to_string()),
            Field::Play => Some(m.playfulness.to_string()),
            Field::Wired => Some(m.wired_sync.to_string()),
            Field::Seed => Some(self.seed.to_string()),
            Field::Mem(i) => m.entries.get(*i).map(|e| str_of(&e["text"])),
            Field::AddMem => Some("fact:key=value".to_string()),
            Field::FlagLedger => Some(self.flag.dir.display().to_string()),
            _ => None,
        };
        if let Some(text) = current {
            self.chat.edit.set(&text);
            self.chat.editing = Some(f);
            self.focus = Focus::SideEdit;
            return;
        }
        match f {
            Field::NewBoot => {
                if self.chat_change("new_boot", Value::Null) {
                    self.chat_release();
                    self.status = format!("boot {}: transcript and KV cleared, memory kept (recency ages by boots)", self.chat.conv.memory.current_boot);
                }
            }
            Field::ClearMemory => {
                if self.chat_change("clear_memory", Value::Null) {
                    self.status = "agent memory cleared (identity, bond, memories, episodes, tools)".into();
                }
            }
            other => self.chat_adjust(&other, 1),
        }
    }

    fn chat_commit(&mut self, f: Field, text: String) {
        if f == Field::FlagLedger {
            self.flag_set_dir(&text);
            return;
        }
        let view = self.view_idx();
        let num = |s: &str| s.trim().trim_start_matches('+').parse::<i32>().ok();
        let before = self.chat.conv.cfg.clone();
        match f {
            Field::Prefill => self.chat.conv.cfg.prefill = text,
            Field::System => self.chat.conv.cfg.system = text,
            Field::Name => {
                // through the C sanitiser; an empty edit clears the name
                if text.trim().is_empty() {
                    self.chat_change("set_name", json!({"name": null}));
                } else if self.chat_change("set_name", json!({"name": text})) && self.chat.conv.memory.user_name.is_empty() {
                    self.status = "name rejected by the sanitiser".into();
                }
            }
            Field::Nick => {
                let nick = if text.trim().is_empty() { Value::Null } else { json!(text) };
                self.chat_change("set_nick", json!({"nick": nick}));
            }
            Field::Aff | Field::Trust | Field::Play | Field::Wired => {
                if let Some(v) = num(&text) {
                    let name = match f {
                        Field::Aff => "affinity",
                        Field::Trust => "trust",
                        Field::Play => "playfulness",
                        _ => "wired_sync",
                    };
                    self.chat_change("set_rel", json!({name: v}));
                }
            }
            Field::Seed => {
                if let Ok(v) = text.trim().parse::<u64>() {
                    self.seed = v;
                    self.seed_random[view] = false;
                }
            }
            Field::Mem(i) => {
                if let Some(e) = self.chat.conv.memory.entries.get(i).cloned().filter(|_| !text.trim().is_empty()) {
                    if self.chat_edit("upsert_memory", json!({"kind": e["kind"], "key": e["key"], "text": text, "importance": e["importance"], "valence": e["valence"]})).is_err() {
                        self.status = "memory text rejected".into();
                    }
                }
            }
            Field::AddMem => {
                // kind:key=value
                let parsed = text.split_once(':').and_then(|(k, rest)| rest.split_once('=').map(|(key, value)| (k.trim(), key.trim(), value.trim())));
                self.status = match parsed {
                    Some((kind, key, value)) if !value.is_empty() => match self.chat_edit("upsert_memory", json!({"kind": kind, "key": key, "text": value, "importance": 7, "valence": 0})) {
                        Ok(v) => {
                            let stored = v["memory"].as_array().into_iter().flatten().find(|e| e["key"] == key).map(|e| str_of(&e["kind"])).unwrap_or_else(|| kind.to_string());
                            format!("memory {stored} {key} stored")
                        }
                        Err(e) if bus::error_kind(&e) == "bad_args" => "expected kind:key=value with kind in fact, like, dislike, episode, bond, note".into(),
                        Err(_) => "memory rejected".into(),
                    },
                    _ => "expected kind:key=value with kind in fact, like, dislike, episode, bond, note".into(),
                };
            }
            _ => {}
        }
        if cfg_args(&self.chat.conv.cfg) != cfg_args(&before) {
            self.chat_configure(before);
        }
    }

    fn chat_delete(&mut self, f: &Field) {
        let m = &self.chat.conv.memory;
        let (entries, episodes) = (m.entries.len(), m.episodes.len());
        match f {
            Field::Mem(i) if *i < entries => drop(self.chat_change("delete_memory", json!({"index": i}))),
            Field::Ep(r) if *r < episodes => drop(self.chat_change("delete_episode", json!({"index": r}))),
            Field::Tool(i) => {
                if let Some(key) = m.tools.get(*i).map(|t| t["key"].clone()) {
                    self.chat_change("delete_tool", json!({"key": key}));
                }
            }
            _ => {}
        }
    }

    /// Keys of the chat view. Returns false to let the shared normal-mode keys handle it
    /// (t p q k n h r e z s ?).
    pub(super) fn chat_key(&mut self, k: &KeyEvent) -> bool {
        let ctrl = k.modifiers.contains(KeyModifiers::CONTROL);
        #[cfg(test)]
        self.chat_scripted();
        // `Tab` and `Shift-Tab` are the shell's: its ring is message, transcript, State panel
        // (below 100 columns the panel is a popup that is up while it has the keyboard)
        if matches!(k.code, KeyCode::Tab | KeyCode::BackTab) && matches!(self.focus, Focus::Prompt | Focus::Normal | Focus::Side) {
            return false;
        }
        if ctrl && matches!(self.focus, Focus::Prompt | Focus::Normal) {
            match k.code {
                KeyCode::Char('y') => {
                    self.chat_script();
                    return true;
                }
                KeyCode::Char('r') => {
                    self.chat_regenerate();
                    return true;
                }
                KeyCode::Char('z') => {
                    self.chat_undo();
                    return true;
                }
                KeyCode::Char('t') => {
                    self.focus = Focus::Palette;
                    return true;
                }
                KeyCode::Char('l') => {
                    self.chat_new_conversation();
                    return true;
                }
                _ => {}
            }
        }
        match self.focus {
            Focus::Prompt => {
                match k.code {
                    KeyCode::Esc => {
                        if self.chat_busy() {
                            self.chat_stop();
                            self.status = "stopped".into();
                        } else {
                            self.focus = Focus::Normal;
                        }
                    }
                    KeyCode::Enter => self.chat_send(),
                    KeyCode::PageUp => self.chat.scroll_back += 5,
                    KeyCode::PageDown => self.chat.scroll_back = self.chat.scroll_back.saturating_sub(5),
                    _ => self.chat.input.key(k),
                }
                true
            }
            Focus::Palette => {
                let items = palette_items(self);
                let n = items.len();
                match k.code {
                    KeyCode::Esc => self.focus = Focus::Prompt,
                    KeyCode::Up => self.chat.palette_sel = self.chat.palette_sel.saturating_sub(1),
                    KeyCode::Down => self.chat.palette_sel = (self.chat.palette_sel + 1).min(n - 1),
                    KeyCode::PageUp => self.chat.palette_sel = self.chat.palette_sel.saturating_sub(10),
                    KeyCode::PageDown => self.chat.palette_sel = (self.chat.palette_sel + 10).min(n - 1),
                    KeyCode::Enter => {
                        if let Some((_, text)) = items.get(self.chat.palette_sel) {
                            self.chat.input.insert(text);
                        }
                        self.focus = Focus::Prompt;
                    }
                    _ => {}
                }
                true
            }
            Focus::SideEdit => {
                match k.code {
                    KeyCode::Esc => {
                        self.chat.editing = None;
                        self.focus = Focus::Side;
                    }
                    KeyCode::Enter => {
                        let text = self.chat.edit.text.clone();
                        if let Some(f) = self.chat.editing.take() {
                            self.chat_commit(f, text);
                        }
                        self.focus = Focus::Side;
                    }
                    _ => self.chat.edit.key(k),
                }
                true
            }
            Focus::Side => {
                self.chat.side_follow = true;
                let rows = side_rows(self);
                let n = rows.len().max(1);
                self.chat.side_sel = self.chat.side_sel.min(n - 1);
                let field = rows.get(self.chat.side_sel).and_then(|r| r.field.clone());
                match k.code {
                    KeyCode::Esc => self.focus = Focus::Prompt,
                    KeyCode::Up => self.chat.side_sel = self.chat.side_sel.saturating_sub(1),
                    KeyCode::Down => self.chat.side_sel = (self.chat.side_sel + 1).min(n - 1),
                    KeyCode::PageUp => self.chat.side_sel = self.chat.side_sel.saturating_sub(10),
                    KeyCode::PageDown => self.chat.side_sel = (self.chat.side_sel + 10).min(n - 1),
                    KeyCode::Home => self.chat.side_sel = 0,
                    KeyCode::End => self.chat.side_sel = n - 1,
                    KeyCode::Char(c @ '1'..='9') => {
                        // jump to the n-th section header
                        let want = c as usize - '1' as usize;
                        if let Some(i) = rows.iter().enumerate().filter(|(_, r)| r.kind == RowKind::Header).map(|(i, _)| i).nth(want) {
                            self.chat.side_sel = i;
                            self.chat.side_scroll = i;
                        }
                    }
                    KeyCode::Left => {
                        if let Some(f) = &field {
                            self.chat_adjust(f, -1);
                        }
                    }
                    KeyCode::Right => {
                        if let Some(f) = &field {
                            self.chat_adjust(f, 1);
                        }
                    }
                    KeyCode::Char('-') => {
                        if let Some(f) = &field {
                            let step = if matches!(f, Field::Aff | Field::Trust | Field::Play | Field::Wired) { 10 } else { 1 };
                            self.chat_adjust(f, -step);
                        }
                    }
                    KeyCode::Char('+') | KeyCode::Char('=') => {
                        if let Some(f) = &field {
                            let step = if matches!(f, Field::Aff | Field::Trust | Field::Play | Field::Wired) { 10 } else { 1 };
                            self.chat_adjust(f, step);
                        }
                    }
                    KeyCode::Enter => {
                        if let Some(f) = field {
                            self.chat_activate(f);
                        }
                    }
                    KeyCode::Char('a') => self.chat_activate(Field::AddMem),
                    KeyCode::Char('s') => {
                        self.chat.session_top = !self.chat.session_top;
                        self.chat.side_sel = 0;
                        self.chat.side_scroll = 0;
                        self.status = if self.chat.session_top { "Session settings moved to the top of the State panel".into() } else { "State panel sections in their default order".into() };
                    }
                    KeyCode::Char('d') | KeyCode::Delete => {
                        if let Some(f) = &field {
                            self.chat_delete(f);
                        }
                    }
                    KeyCode::Char('p') => {
                        if let Some(Field::Mem(i)) = field {
                            self.chat_change("pin", json!({"index": i}));
                        }
                    }
                    _ => {}
                }
                true
            }
            Focus::Normal => match k.code {
                KeyCode::Char('i') | KeyCode::Char('/') | KeyCode::Enter => {
                    self.focus = Focus::Prompt;
                    true
                }
                KeyCode::Esc => {
                    if self.chat_busy() {
                        self.chat_stop();
                        self.status = "stopped".into();
                    } else {
                        self.switch_view(View::Playground);
                    }
                    true
                }
                KeyCode::Char('[') => {
                    self.chat_cycle_model(-1);
                    true
                }
                KeyCode::Char(']') => {
                    self.chat_cycle_model(1);
                    true
                }
                KeyCode::Char('v') => {
                    self.chat.raw_view = !self.chat.raw_view;
                    true
                }
                KeyCode::Char('x') => {
                    self.chat.ctx_view = !self.chat.ctx_view;
                    self.chat.scroll_back = 0;
                    if self.chat.ctx_view {
                        self.chat_prompt();
                    }
                    true
                }
                KeyCode::Char('m') => {
                    self.chat_adjust(&Field::ReplyCap, 1);
                    true
                }
                KeyCode::Char('M') => {
                    self.chat_adjust(&Field::ReplyCap, -1);
                    true
                }
                KeyCode::Up => {
                    self.chat.scroll_back += 1;
                    true
                }
                KeyCode::Down => {
                    self.chat.scroll_back = self.chat.scroll_back.saturating_sub(1);
                    true
                }
                KeyCode::PageUp => {
                    self.chat.scroll_back += 5;
                    true
                }
                KeyCode::PageDown => {
                    self.chat.scroll_back = self.chat.scroll_back.saturating_sub(5);
                    true
                }
                KeyCode::Home => {
                    self.chat.scroll_back = self.transcript_max().unwrap_or(self.chat.scroll_back);
                    true
                }
                KeyCode::End => {
                    self.chat.scroll_back = 0;
                    true
                }
                KeyCode::Char('c') => true,
                _ => false,
            },
            Focus::Path | Focus::LabForm | Focus::LabResult | Focus::LabJobs | Focus::LabEdit => false,
            // the strip and the panes of other views: their keys are the app's
            Focus::Output | Focus::Strip | Focus::Table | Focus::Detail | Focus::Settings | Focus::SettingsEdit => false,
        }
    }
}

// ---- State panel rows --------------------------------------------------------------------

fn header(n: &mut usize, title: String) -> Row {
    // `n` counts sections in their default order
    let row = Row { field: Some(Field::Section(*n)), kind: RowKind::Header, label: title, value: String::new(), bar: None, setting: None, more: None };
    *n += 1;
    row
}

/// Applies the section order (Session first on request) and the folds. A folded section
/// keeps its header, whose value then says what is folded away (`12 settings, folded`).
fn arrange(rows: Vec<Row>, collapsed: &[bool; SECTIONS], session_top: bool) -> Vec<Row> {
    let mut blocks: Vec<(usize, Vec<Row>)> = Vec::new();
    for r in rows {
        match (&r.kind, &r.field) {
            (RowKind::Header, Some(Field::Section(i))) => blocks.push((*i, vec![r])),
            _ => {
                if let Some(b) = blocks.last_mut() {
                    b.1.push(r);
                }
            }
        }
    }
    if session_top {
        if let Some(p) = blocks.iter().position(|(i, _)| *i == SEC_SESSION) {
            let b = blocks.remove(p);
            blocks.insert(0, b);
        }
    }
    let mut out = Vec::new();
    for (id, mut block) in blocks {
        if collapsed.get(id).copied().unwrap_or(false) {
            let hidden = block.len() - 1;
            block[0].value = if id == SEC_SESSION {
                format!("{} settings, folded", block.iter().filter(|r| r.kind == RowKind::Field).count())
            } else {
                format!("{hidden} {}, folded", if hidden == 1 { "row" } else { "rows" })
            };
            // a long title keeps its name alone, so that what is folded is said whole
            if block[0].label.width() + block[0].value.width() > 34 {
                if let Some(name) = block[0].label.split("  ").next() {
                    block[0].label = name.to_string();
                }
            }
            block.truncate(1);
        }
        out.extend(block);
    }
    out
}

fn field(f: Field, label: &str, value: String) -> Row {
    Row { field: Some(f), kind: RowKind::Field, label: label.to_string(), value, bar: None, setting: None, more: None }
}

/// A row that only reports: a label and its value.
fn info(label: &str, value: String) -> Row {
    Row { field: None, kind: RowKind::Info, label: label.to_string(), value, bar: None, setting: None, more: None }
}

/// A row of words across the panel, without a label.
fn words(kind: RowKind, text: String) -> Row {
    Row { field: None, kind, label: String::new(), value: text, bar: None, setting: None, more: None }
}

impl Row {
    /// The same row, with the setting a new conversation takes this value from (its
    /// balloon is the setting's own definition).
    fn of(mut self, key: &'static str) -> Row {
        self.setting = Some(key);
        self
    }
}

/// Every row of the State panel, top to bottom.

/// Every row of the State panel, top to bottom: what `chat_state` (its `panel` block
/// included) last said, in the panel's words; the Session section is the configuration the
/// view holds for the conversation.
pub fn side_rows(app: &mut App) -> Vec<Row> {
    app.chat_settle();
    let seq_len = app.selected().and_then(|e| e.cfg.as_ref()).map(|c| c.seq_len);
    let random = app.seed_random[2];
    let seed = app.seed;
    let (flag_good, flag_bad) = app.flag_marks_here();
    let (flag_count, flag_dir) = (app.flag.count, app.flag.dir.display().to_string());
    let c = &app.chat;
    let (st, p) = (&c.state, &c.state["panel"]);
    let cfg = &c.conv.cfg;
    let m = &c.conv.memory;
    let mut rows = Vec::new();
    let mut n = 0usize;
    let none = || "-".to_string();
    let turns = |n: u64| format!("{n} turn{}", if n == 1 { "" } else { "s" });
    let num = |v: &Value| v.as_u64().unwrap_or(0);

    rows.push(header(&mut n, "Identity, bond, mood".into()));
    rows.push(field(Field::Name, "name", if m.user_name.is_empty() { "? (unknown)".into() } else { m.user_name.clone() }));
    rows.push(field(Field::Nick, "nick", if m.user_nick.is_empty() { none() } else { m.user_nick.clone() }));
    rows.push(info("tier", format!("{}  (2·aff + trust = {})", m.tier, p["tier_score"].as_i64().unwrap_or(0))));
    rows.push(field(Field::Aff, "affinity", format!("{:+}", m.affinity)));
    rows.push(field(Field::Trust, "trust", format!("{:+}", m.trust)));
    rows.push(field(Field::Play, "playful", format!("{:+}", m.playfulness)));
    rows.push(field(Field::Wired, "wired", format!("{}", m.wired_sync)));
    rows.push(field(Field::Mood, "mood", format!("{} ({} of {})", str_of(&st["mood"]), num(&p["mood_index"]) + 1, num(&p["moods_total"]))));

    rows.push(header(&mut n, "Context".into()));
    rows.push(words(RowKind::Dim, "card for the next turn".into()));
    let card = str_of(&p["card"]);
    if card.is_empty() {
        rows.push(words(RowKind::Faint, "(no card)".into()));
    } else {
        let chars: Vec<char> = card.chars().collect();
        for chunk in chars.chunks(40) {
            rows.push(words(RowKind::Card, chunk.iter().collect()));
        }
    }
    // The section holds what the next turn will be fed and what the last one cost. The
    // other figures of the last turn are behind its row's balloon and, with the figures
    // of the whole session, in the Session section.
    let last = &p["last_turn"];
    let mut figures: Vec<Row> = Vec::new();
    if last.is_object() {
        let ctx = &p["ctx"];
        rows.push(Row { bar: Some(ctx["filled"].as_f64().unwrap_or(0.0)), ..words(RowKind::Info, format!("{} of {} tokens", num(&ctx["used"]), num(&ctx["cap"]))) });
        figures.push(info("generated", format!("{}, window rolls {}", num(&last["generated"]), num(&last["shifts"]))));
        figures.push(info("in context", format!("{}, {} dropped", turns(num(&last["turns_in_context"])), num(&last["turns_dropped"]))));
        if let (Some(logp), Some(entropy)) = (last["mean_logprob"].as_f64(), last["mean_entropy"].as_f64()) {
            figures.push(info("log-p", format!("{logp:.2} mean, entropy {entropy:.2}")));
        }
        let more = figures.iter().map(|r| format!("{}  {}", r.label, r.value)).collect::<Vec<_>>().join("\n");
        rows.push(Row { more: Some(more), ..info("last turn", format!("{} prompt = {} reused + {} fed", num(&last["prompt_tokens"]), num(&last["reused"]), num(&last["fed"]))) });
        let folded = &last["folded"];
        if folded.is_object() {
            rows.push(words(RowKind::Warn, format!("folded: {} sinks + {} tail, cut {}", num(&folded["sinks"]), num(&folded["kept_tail"]), num(&folded["cut"]))));
        }
        if last["card_dropped"] == true {
            rows.push(words(RowKind::Warn, "card dropped: the prompt would not fit".into()));
        }
        let est = &last["n64_est"];
        if let (Some(first), Some(reply)) = (est["ttft_s"].as_f64(), est["reply_s"].as_f64()) {
            rows.push(info("N64 est.", format!("first token {first:.1} s, reply {reply:.1} s")));
        }
        if let (Some(now), Some(full)) = (p["n64_kv_bytes_now"].as_u64(), p["n64_kv_bytes_at_cap"].as_u64()) {
            rows.push(info("N64 KV", format!("{:.0} KiB now, {:.0} KiB at the cap", now as f64 / 1024.0, full as f64 / 1024.0)));
        }
        // what this session's FP32 KV cache has on the memory governor's books
        match c.reserved_bytes() {
            0 => {}
            b => rows.push(info("reserved", format!("{} for the KV cache", resources::human(b)))),
        }
    } else {
        rows.push(words(RowKind::Faint, "no turn yet".into()));
    }
    if let Some(tps) = p["n64_tps"].as_f64().filter(|t| *t > 0.0) {
        // the rate the N64 estimates above are made with, and the pace of `pace on`
        figures.insert(0, info("N64 speed", format!("{tps:.1} tok/s")));
    }
    figures.push(info("transcript", format!("{}, {} tokens", turns(num(&st["turns"])), num(&st["transcript_tokens"]))));
    figures.push(info("mood first", st["mood_first_rate"].as_f64().map(|r| format!("{:.0} % of replies", r * 100.0)).unwrap_or_else(none)));
    figures.push(info("roles", format!("{} role tokens in replies", num(&p["role_tokens"]))));

    rows.push(header(&mut n, format!("Memory  {} of {}", m.entries.len(), num(&p["caps"]["memory"]))));
    rows.push(field(Field::AddMem, "+ add", "kind:key=value".into()));
    for (i, e) in m.entries.iter().enumerate() {
        let mut flags = String::new();
        for (key, word) in [("pinned", " pin"), ("model", " model"), ("locked", " lock")] {
            if e[key] == true {
                flags.push_str(word);
            }
        }
        rows.push(field(Field::Mem(i), e["kind"].as_str().unwrap_or_default(), format!("{}: {}  i{} v{:+}{}", str_of(&e["key"]), str_of(&e["text"]), num(&e["importance"]), e["valence"].as_i64().unwrap_or(0), flags)));
    }

    rows.push(header(&mut n, format!("Episodes  {} of {}", m.episodes.len(), num(&p["caps"]["episodes"]))));
    for (r, ep) in m.episodes.iter().enumerate() {
        rows.push(field(Field::Ep(r), &format!("#{}", num(&ep["turn_id"])), format!("{}{}", str_of(&ep["summary"]), if ep["model_emitted"] == true { "  <ep:>" } else { "" })));
    }

    rows.push(header(&mut n, format!("Tools  {}", m.tools.len())));
    for (i, t) in m.tools.iter().enumerate() {
        rows.push(field(Field::Tool(i), t["key"].as_str().unwrap_or_default(), str_of(&t["value"])));
    }

    rows.push(header(&mut n, "Session".into()));
    let beyond = seq_len.map(|s| cfg.ctx_cap > s).unwrap_or(false);
    rows.push(field(Field::CtxCap, "ctx cap", format!("{}{}", cfg.ctx_cap, if beyond { "  > seq_len" } else { "" })).of(key::CHAT_CTX_CAP));
    if beyond {
        rows.push(words(RowKind::Warn, format!("beyond seq_len {}, not runnable on N64", seq_len.unwrap_or(0))));
    }
    rows.push(field(Field::KvMode, "kv mode", cfg.kv_mode.label().into()).of(key::CHAT_KV_MODE));
    rows.push(field(Field::History, "history", cfg.history.label()).of(key::CHAT_HISTORY));
    let budget = cfg.reply_budget();
    rows.push(field(Field::ReplyCap, "reply cap", if budget == cfg.reply_cap { format!("{}", cfg.reply_cap) } else { format!("{} (budget {budget})", cfg.reply_cap) }).of(key::CHAT_REPLY_CAP));
    rows.push(field(Field::StopMode, "stop on", cfg.stop.label().into()).of(key::CHAT_STOP));
    rows.push(field(Field::Card, "card", cfg.card.label().into()).of(key::CHAT_CARD));
    rows.push(field(Field::Episodes, "|E: recall", on_off(cfg.episodes)).of(key::CHAT_EPISODES));
    rows.push(field(Field::Heuristics, "path A", format!("{} (user heuristics)", on_off(cfg.heuristics))).of(key::CHAT_HEURISTICS));
    rows.push(field(Field::TagExec, "path B", format!("{} (model tags)", on_off(cfg.exec_tags))).of(key::CHAT_EXEC_TAGS));
    rows.push(field(Field::ToolSim, "tool sim", on_off(cfg.sim_tools)).of(key::CHAT_SIM_TOOLS));
    rows.push(field(Field::AutoEpisode, "auto ep", on_off(cfg.auto_episode)).of(key::CHAT_AUTO_EPISODE));
    rows.push(field(Field::SeedMode, "seed mode", if random { "random every turn".into() } else { "fixed".into() }).of(key::CHAT_SEED_RANDOM));
    rows.push(field(Field::Seed, "seed", if random { format!("{seed} (last used)") } else { seed.to_string() }));
    rows.push(field(Field::Prefill, "prefill", if cfg.prefill.is_empty() { none() } else { cfg.prefill.clone() }));
    rows.push(field(Field::System, "system", if cfg.system.is_empty() { "- (card alone)".into() } else { cfg.system.clone() }).of(key::CHAT_SYSTEM));
    rows.push(field(Field::RawView, "raw view", on_off(c.raw_view)));
    rows.push(field(Field::NewBoot, "new boot", format!("boot {} → {}", m.current_boot, m.current_boot.wrapping_add(1))));
    rows.push(field(Field::ClearMemory, "clear mem", "wipe the agent memory".into()));
    // what the session has measured: the model's N64 rate, the last turn, the transcript
    rows.extend(figures);
    rows.push(info("flags", format!("{flag_count} in the ledger, here {flag_good} good, {flag_bad} bad")));
    rows.push(field(Field::FlagLedger, "flag dir", flag_dir).of(key::FLAGS));

    rows.push(header(&mut n, "Tokens  id, text, in prompt / emitted".into()));
    for s in p["specials"].as_array().into_iter().flatten() {
        let (id, fed, emitted) = (num(&s["id"]), num(&s["in_last_prompt"]), num(&s["emitted"]));
        let kind = if fed > 0 || emitted > 0 { RowKind::Info } else { RowKind::Faint };
        rows.push(words(kind, format!("{id:>2} {:<14} {fed:>4} / {emitted}", s["text"].as_str().unwrap_or_default())));
    }

    rows.push(header(&mut n, "Not simulated".into()));
    rows.push(words(RowKind::Dim, "tools: chat_memory.c does not run".into()));
    rows.push(words(RowKind::Dim, "<tool:> yet; the N64 prints it verbatim".into()));
    rows.push(words(RowKind::Dim, "chat_mood.c keyword valence drift".into()));
    rows.push(words(RowKind::Dim, "Cart-LoRA (LNLR) routing".into()));

    rows.push(header(&mut n, "Log".into()));
    let log: Vec<&str> = st["log"].as_array().into_iter().flatten().filter_map(|l| l.as_str()).collect();
    if log.is_empty() {
        rows.push(words(RowKind::Faint, "nothing yet".into()));
    }
    for l in log.iter().rev().take(40).rev() {
        rows.push(words(RowKind::Info, l.to_string()));
    }
    arrange(rows, &c.collapsed, c.session_top)
}

// ---- rendering ---------------------------------------------------------------------------

/// The State panel's column from 100 columns up, its rule included (section 4: inspect, 46).
const STATE_W: u16 = 46;
/// The State panel's box below 100 columns: as wide as the column, and its border.
const POPUP_W: u16 = 48;
/// The cells the speaker's name takes before a turn's text (`lain ▸ `); what a turn wraps to
/// hangs under its text at this indent, and so does its stats row.
const INDENT: usize = 7;
/// The label column of a State row.
const LABEL_W: usize = 10;

fn put(f: &mut Frame, x: u16, y: u16, s: &str, style: Style, end: u16) -> u16 {
    let area = f.area();
    let end = end.min(area.right());
    if y < area.y || y >= area.bottom() || x < area.x || x >= end {
        return x;
    }
    f.buffer_mut().set_stringn(x, y, s, (end - x) as usize, style).0
}

/// Reply text as the model wrote it: `<…>` tags muted and `<|…|>` control tokens bold, so
/// the protocol stands apart from the words without a hue of its own.
fn raw_segs(raw: &str, out: &mut Vec<(String, Style)>) {
    let b = raw.as_bytes();
    let mut i = 0;
    let mut plain = 0;
    while i < b.len() {
        if b[i] == b'<' {
            let end = b[i + 1..].iter().take(96).position(|&c| c == b'>' || c == b'\n' || c == b'<');
            if let Some(e) = end {
                if b[i + 1 + e] == b'>' {
                    let close = i + 1 + e + 1;
                    if plain < i {
                        out.push((raw[plain..i].to_string(), fg(Role::Text)));
                    }
                    let tag = &raw[i..close];
                    out.push((tag.to_string(), if tag.starts_with("<|") { fg(Role::Text).add_modifier(Modifier::BOLD) } else { fg(Role::Muted) }));
                    i = close;
                    plain = close;
                    continue;
                }
            }
        }
        i += 1;
    }
    if plain < b.len() {
        out.push((raw[plain..].to_string(), fg(Role::Text)));
    }
}

/// A clickable mark in the transcript: its line, its first cell and width in the text
/// column, what a click does and what its balloon says.
struct MarkAt {
    row: usize,
    x: u16,
    w: u16,
    hit: Hit,
    tip: Tip,
}

#[derive(Default)]
struct Transcript {
    lines: Vec<Line<'static>>,
    marks: Vec<MarkAt>,
}

impl Transcript {
    /// Text under a speaker: the name leads the first line, the rest hangs under the text.
    fn block(&mut self, name: Span<'static>, segs: &[(String, Style)], width: usize) {
        for (i, l) in wrap_words(segs, width.saturating_sub(INDENT).max(1)).into_iter().enumerate() {
            let mut spans = vec![if i == 0 { name.clone() } else { Span::styled(" ".repeat(INDENT), fg(Role::Text)) }];
            spans.extend(l.spans);
            self.lines.push(Line::from(spans));
        }
    }

    /// The figures under a turn, at the indent of its text, two cells apart: on one row
    /// when they fit, and going on to the next row when they do not, so none is dropped.
    fn rows(&mut self, parts: Vec<Vec<Span<'static>>>, width: usize) {
        let room = width.saturating_sub(INDENT);
        let indent = || Span::styled(" ".repeat(INDENT), fg(Role::Text));
        let mut spans = vec![indent()];
        let mut used = 0;
        for part in parts {
            let w: usize = part.iter().map(|s| s.content.width()).sum();
            if used > 0 && used + 2 + w > room {
                self.lines.push(Line::from(std::mem::replace(&mut spans, vec![indent()])));
                used = 0;
            }
            if used > 0 {
                spans.push(Span::styled("  ", fg(Role::Text)));
                used += 2;
            }
            spans.extend(part);
            used += w;
        }
        self.lines.push(Line::from(spans));
    }
}

/// A number with its unit: the value in text, the unit muted.
fn num(n: String, unit: &str) -> Vec<Span<'static>> {
    vec![Span::styled(n, fg(Role::Text)), Span::styled(unit.to_string(), fg(Role::Muted))]
}

fn transcript(app: &App, width: usize) -> Transcript {
    let c = &app.chat;
    let conv = &c.conv;
    let (text, muted) = (fg(Role::Text), fg(Role::Muted));
    let marks_of = app.flag_marks();
    let mut t = Transcript::default();
    t.lines.push(Line::default());
    if conv.turns.is_empty() {
        t.lines.extend(wrap_words(&[("Type a message and press Send.".to_string(), fg(Role::Faint))], width));
        return t;
    }
    let blink = (app.started.elapsed().as_millis() / 400) % 2 == 0;
    let offer = app.flag_offer_live();
    let room = width.saturating_sub(INDENT);
    for (i, turn) in conv.turns.iter().enumerate() {
        let mut segs: Vec<(String, Style)> = Vec::new();
        raw_segs(&turn.user, &mut segs);
        t.block(Span::styled("you ▸  ", muted.add_modifier(Modifier::BOLD)), &segs, width);
        t.lines.push(Line::default());
        if let Some(n) = &turn.notice {
            // the turn was not run: a refusal, said with its mark as well as its colour
            let warn = fg(Role::Warn);
            t.block(Span::styled("sys ▸  ", warn.add_modifier(Modifier::BOLD)), &[(format!("! {n}"), warn)], width);
            t.lines.push(Line::default());
            continue;
        }
        let mut segs: Vec<(String, Style)> = Vec::new();
        if let Some(m) = &turn.mood {
            segs.push((format!("[{m}] "), muted));
        }
        if c.raw_view {
            raw_segs(&turn.raw, &mut segs);
        } else {
            segs.push((turn.visible.clone(), text));
        }
        if turn.open {
            segs.push((if blink { glyph::CURSOR } else { " " }.to_string(), fg(Role::Busy)));
        }
        t.block(Span::styled("lain ▸ ", fg(Role::Accent).add_modifier(Modifier::BOLD)), &segs, width);
        if turn.open {
            // where the stats row will be: what the reply is doing now
            let mut parts: Vec<Vec<Span<'static>>> = Vec::new();
            if let Some((done, total, reused)) = c.prime {
                parts.push(vec![Span::styled(format!("priming {done} of {total}, {reused} reused"), muted)]);
            } else {
                parts.push(num(format!("{:.0}", c.mac_tps), " tok/s Mac"));
                if c.pending.len() > 0 {
                    parts.push(num(c.pending.len().to_string(), " queued"));
                }
            }
            t.rows(parts, width);
            t.lines.push(Line::default());
            continue;
        }
        // the stats row: the flag marks lead it, then tokens, speed, seed and stop reason.
        // Too long for one row, it goes on to a second: a turn keeps every one of them
        let s = &turn.stats;
        let mark = marks_of.get(&i).copied();
        let set = mark.map(|m| m == Mark::Good);
        let (mut marks, at) = mark_spans(set);
        marks.push(Span::styled("  ", text));
        let marks_w: usize = marks.iter().map(|s| s.content.width()).sum();
        if room >= marks_w {
            let row = t.lines.len();
            t.marks.push(MarkAt { row, x: INDENT as u16 + at[0].0, w: at[0].1, hit: Hit::FlagTurn { turn: i, good: true }, tip: Tip::Action("flags.good") });
            t.marks.push(MarkAt { row, x: INDENT as u16 + at[1].0, w: at[1].1, hit: Hit::FlagTurn { turn: i, good: false }, tip: Tip::Action("flags.bad") });
        }
        let mut parts: Vec<Vec<Span<'static>>> = vec![marks];
        if let Some(m) = mark {
            parts.push(vec![Span::styled(m.text(), fg(mark_role(m == Mark::Good)).add_modifier(Modifier::BOLD))]);
        }
        if turn.scripted {
            parts.push(vec![Span::styled("scripted reply", muted)]);
            parts.push(vec![Span::styled("its prompt would be ", muted), Span::styled(s.prompt_tokens.to_string(), text), Span::styled(" tokens", muted)]);
        } else {
            parts.push(num(s.generated.to_string(), " tokens"));
            if s.gen_tps > 0.0 {
                parts.push(num(format!("{:.0}", s.gen_tps), " tok/s"));
            }
            if let Some(stop) = &turn.stop {
                parts.push(vec![Span::styled("seed ", muted), Span::styled(s.seed.to_string(), text)]);
                parts.push(vec![Span::styled(stop.clone(), muted)]);
            }
        }
        if turn.role_tokens > 0 {
            parts.push(vec![Span::styled(format!("! {} role tokens", turn.role_tokens), fg(Role::Warn))]);
        }
        if turn.tags > 0 {
            parts.push(num(turn.tags.to_string(), " tags"));
        }
        // two more cells between the marks and the figures while all of it fits on one row
        let all: usize = parts.iter().map(|v| v.iter().map(|s| s.content.width()).sum::<usize>()).sum::<usize>() + 2 * (parts.len() - 1);
        if all > room {
            parts[0].pop();
        }
        t.rows(parts, width);
        if offer && i + 1 == conv.turns.len() {
            let w = MARK_OFFER.len();
            if room >= w {
                t.marks.push(MarkAt { row: t.lines.len(), x: INDENT as u16, w: w as u16, hit: Hit::Hint(KeyCode::F(3), KeyModifiers::NONE), tip: Tip::Action("flags.pair") });
            }
            t.rows(vec![vec![Span::styled(MARK_OFFER, text)], vec![Span::styled("the reply you replaced = rejected, yours = chosen", muted)]], width);
        }
        t.lines.push(Line::default());
    }
    // no blank row after the last turn
    if t.lines.last().map(|l| l.spans.is_empty()).unwrap_or(false) {
        t.lines.pop();
    }
    t
}

fn context_lines(app: &App, width: usize) -> Vec<Line<'static>> {
    let last_prompt = &app.chat.last_prompt;
    if last_prompt.is_empty() {
        return wrap_words(&[("\nNo prompt composed yet.".to_string(), fg(Role::Faint))], width);
    }
    // the words wrap at a space; the tokens after them wrap by the cell, as they were fed
    let mut lines = wrap_words(&[(format!("\n{} tokens as fed (underlined: the {STREAM_SINK_TOKENS} sink positions the stream mode pins)\n", last_prompt.len()), fg(Role::Muted))], width);
    let mut segs: Vec<(String, Style)> = Vec::new();
    let mut utf8 = Utf8Stream::default();
    for (i, &id) in last_prompt.iter().enumerate() {
        let special = app.tok.is_special(id);
        let text = if special { format!("{}{}", utf8.flush(), String::from_utf8_lossy(&app.tok.pieces[id as usize].text)) } else { utf8.push(app.tok.decode_token(None, id)) };
        let mut style = if app.tok.is_control(id) { fg(Role::Text).add_modifier(Modifier::BOLD) } else if special { fg(Role::Muted) } else { fg(Role::Text) };
        if i < STREAM_SINK_TOKENS {
            style = style.add_modifier(Modifier::UNDERLINED);
        }
        segs.push((text, style));
    }
    lines.extend(wrap(&segs, width));
    lines
}

/// The transcript in the work column `col` (its first cell is the margin, the next the
/// caret column): a title row, then the turns from two cells right of the caret column to
/// one cell before the gutter, which holds the scrollbar.
///
/// `reach` is the column where its clickable marks and its tips end: the column's own right
/// edge, or the left edge of the State popup while that covers part of it.
fn draw_transcript(f: &mut Frame, app: &App, col: Rect, reach: u16) {
    let c = &app.chat;
    let focused = app.focus == Focus::Normal;
    let mut meta: Vec<Span<'static>> = Vec::new();
    let name = if c.ctx_view {
        meta.push(Span::styled("last prompt", fg(Role::Muted)));
        "Context"
    } else {
        match app.selected() {
            Some(e) => {
                let quant = app.quant().label();
                meta.push(Span::styled(e.display_name.clone(), fg(Role::Text)));
                meta.push(Span::styled(quant, fg(if quant == "FP32" { Role::Fp32 } else { Role::N64 })));
                if let Some(k) = app.eff_k(e) {
                    meta.push(Span::styled(format!("k={k}"), fg(Role::Text)));
                }
            }
            None => meta.push(Span::styled("no model", fg(Role::Faint))),
        }
        if c.raw_view {
            meta.push(Span::styled("raw replies", fg(Role::Muted)));
        }
        "Chat"
    };
    widgets::title_in(f, col.x + 1, col.y, col.width.saturating_sub(2), name, &meta, focused);
    let text = Rect { x: col.x + 3, y: col.y + 1, width: col.width.saturating_sub(5), height: col.height.saturating_sub(1) };
    {
        let mut reg = app.regions.borrow_mut();
        reg.pane(col, Focus::Normal);
        reg.tip(Rect { x: col.x, y: col.y, width: reach.saturating_sub(col.x), height: 1 }, Tip::Action(if c.ctx_view { "chat.context" } else { keymap::ID_VIEWS[2] }));
    }
    if text.width == 0 || text.height == 0 {
        return;
    }
    // a line of the conversation is no longer than the longest output line (a setting)
    let measure = (text.width as usize).min(app.measure.map(|m| m as usize).unwrap_or(usize::MAX).max(INDENT + 20));
    let t = if c.ctx_view { Transcript { lines: context_lines(app, measure), marks: Vec::new() } } else { transcript(app, measure) };
    let h = text.height as usize;
    let total = t.lines.len();
    let max_back = total.saturating_sub(h);
    let back = c.scroll_back.min(max_back);
    let start = total.saturating_sub(h + back);
    {
        let mut reg = app.regions.borrow_mut();
        reg.scroll(Rect { x: col.x, y: text.y, width: col.width, height: text.height }, Scroll::ChatTranscript(max_back));
        for m in t.marks.iter().filter(|m| m.row >= start && m.row < start + h && m.x + m.w <= text.width && text.x + m.x + m.w <= reach) {
            let r = Rect { x: text.x + m.x, y: text.y + (m.row - start) as u16, width: m.w, height: 1 };
            reg.hit(r, m.hit.clone());
            reg.tip(r, m.tip.clone());
        }
    }
    f.render_widget(Paragraph::new(t.lines.into_iter().skip(start).take(h).collect::<Vec<Line>>()), text);
    widgets::scrollbar(f, app, col.right() - 1, text.y, text.height, total, h, start, Scroll::ChatTranscript(max_back));
}

/// The message section at the foot of the work column: a header rule, and one row of text.
/// `reach`: as for the transcript.
fn draw_message(f: &mut Frame, app: &App, sec: Rect, reach: u16) {
    let focused = app.focus == Focus::Prompt;
    widgets::header(f, sec.x + 1, sec.y, sec.width.saturating_sub(1), "Message", &[], &[], focused);
    let row = Rect { x: sec.x + 3, y: sec.y + 1, width: sec.width.saturating_sub(5), height: sec.height.saturating_sub(1).min(1) };
    let skipped = widgets::text_row(f, &app.chat.input, focused, row, "type a message", Role::Surface);
    let mut reg = app.regions.borrow_mut();
    reg.pane(sec, Focus::Prompt);
    let w = reach.saturating_sub(sec.x);
    reg.tip(Rect { x: sec.x, y: sec.y, width: w, height: 1 }, Tip::Action(keymap::ID_RUN));
    reg.hit(Rect { x: sec.x, y: row.y, width: w, height: row.height }, Hit::Input { which: InputBox::ChatMsg, x0: row.x, skipped });
}

/// The State panel. On the page (`popup` false) `rect` is its column, whose first cell is
/// the caret column, and it has a title row, or a header rule when the sampling rows stand
/// above it; in the popup below 100 columns `rect` is the inside of the box, on the raised
/// surface, and the box carries the title.
///
/// A row: the caret column (the cursor's `▸` while the panel has the keyboard), the fold
/// mark of a section, then the label and the value; the last cell is the scrollbar's. The
/// cursor row is filled, so the selection shows without colour.
fn draw_state(f: &mut Frame, app: &mut App, rect: Rect, popup: bool) {
    let rows = side_rows(app);
    let focused = matches!(app.focus, Focus::Side | Focus::SideEdit);
    let bg = if popup { Role::Raised } else { Role::Surface };
    let mut list = rect;
    if !popup {
        // from 160 columns the strip holds the view's buttons and the run settings stand
        // here, above the panel, which keeps its header rule and six rows at least
        let above = if app.layout.cols == Cols::Three {
            let room = inspector::run_settings_rows(app).min(rect.height.saturating_sub(1 + 6));
            inspector::run_settings(f, app, Rect { height: room, ..rect }, inspector::Head::Title)
        } else {
            0
        };
        if above > 0 {
            widgets::header(f, rect.x, rect.y + above, rect.width, "State", &[], &[], focused);
        } else {
            widgets::title_in(f, rect.x, rect.y, rect.width, "State", &[], focused);
        }
        let mut reg = app.regions.borrow_mut();
        reg.tip(Rect { x: rect.x, y: rect.y + above, width: rect.width, height: 1 }, Tip::Action("chat.state"));
        list = Rect { x: rect.x, y: rect.y + above + 1, width: rect.width, height: rect.height.saturating_sub(above + 1) };
        reg.pane(Rect { x: rect.x, y: rect.y + above, width: rect.width, height: rect.height.saturating_sub(above) }, Focus::Side);
    }
    let h = list.height as usize;
    let w = list.width as usize;
    if h == 0 || w < 3 + LABEL_W + 6 {
        return;
    }
    let n = rows.len();
    app.chat.side_sel = app.chat.side_sel.min(n.saturating_sub(1));
    let sel = app.chat.side_sel;
    if focused && app.chat.side_follow {
        if sel < app.chat.side_scroll {
            app.chat.side_scroll = sel;
        } else if sel >= app.chat.side_scroll + h {
            app.chat.side_scroll = sel + 1 - h;
        }
    }
    let max_scroll = n.saturating_sub(h.min(n));
    app.chat.side_scroll = app.chat.side_scroll.min(max_scroll);
    let scroll = app.chat.side_scroll;
    let x0 = list.x;
    // the gutter is the scrollbar's; text ends one cell before it
    let end = list.right() - 1;
    let label_x = x0 + 3;
    let value_x = label_x + LABEL_W as u16 + 1;
    let vw = (end.saturating_sub(value_x)) as usize;
    let mut reg = app.regions.borrow_mut();
    reg.scroll(list, Scroll::ChatSide(max_scroll));
    for (line, (i, r)) in rows.iter().enumerate().skip(scroll).take(h).enumerate() {
        let y = list.y + line as u16;
        let row_rect = Rect { x: x0, y, width: list.width, height: 1 };
        reg.hit(row_rect, Hit::SideRow(i));
        let editing = app.focus == Focus::SideEdit && app.chat.editing.is_some() && app.chat.editing == r.field;
        let cursor = focused && i == sel;
        // the cursor row is filled; while its value is typed the field is, and the row not
        let rb = if cursor && !editing { Role::Sel } else { bg };
        if rb == Role::Sel {
            put(f, x0, y, &" ".repeat((end - x0) as usize), on(Role::Text, rb), end);
        }
        let strong = |role: Role| if cursor { on(Role::Text, rb).add_modifier(Modifier::BOLD) } else { on(role, rb) };
        if cursor && r.kind != RowKind::Header {
            put(f, x0, y, glyph::CARET, on(Role::Focus, rb).add_modifier(Modifier::BOLD), end);
        }
        match r.kind {
            RowKind::Header => {
                let folded = !r.value.is_empty();
                put(f, x0 + 1, y, if folded { glyph::CARET } else { glyph::DOWN }, on(Role::Muted, rb), end);
                let x = put(f, label_x, y, &r.label, on(Role::Text, rb).add_modifier(Modifier::BOLD), end) + 1;
                // the rule runs to the edge of the column; a folded section says what it holds
                let note = if folded { format!(" {} ", r.value) } else { String::new() };
                let rule_end = list.right().saturating_sub(note.width() as u16).max(x);
                let x = put(f, x, y, &glyph::RULE.repeat((rule_end - x) as usize), on(Role::Rule, rb), list.right());
                put(f, x, y, &note, on(Role::Faint, rb), list.right());
            }
            RowKind::Field if editing => {
                put(f, label_x, y, &fit(&r.label, LABEL_W), on(Role::Text, bg).add_modifier(Modifier::BOLD), end);
                // an edited field is on the raised surface; in the popup, which is raised, on the page's
                let well = if popup { Role::Surface } else { Role::Raised };
                widgets::text_row(f, &app.chat.edit, true, Rect { x: value_x, y, width: vw as u16, height: 1 }, "", well);
            }
            _ if !r.label.is_empty() => {
                let add = r.field == Some(Field::AddMem);
                put(f, label_x, y, &fit(&r.label, LABEL_W), strong(if add { Role::Text } else { Role::Muted }), end);
                put(f, value_x, y, fit(&r.value, vw).trim_end(), strong(if add { Role::Faint } else { Role::Text }), end);
                if let Some(key) = r.setting {
                    reg.tip(row_rect, Tip::Setting(key));
                } else if let Some(more) = &r.more {
                    reg.tip(row_rect, Tip::Text(format!("{}  {}\n{more}", r.label, r.value)));
                } else if r.value.width() > vw {
                    reg.tip(row_rect, Tip::Text(format!("{}: {}", r.label, r.value)));
                }
            }
            _ => {
                let mut x = label_x;
                if let Some(frac) = r.bar {
                    const BAR_W: usize = 18;
                    let filled = ((frac.clamp(0.0, 1.0) * BAR_W as f64).round() as usize).min(BAR_W);
                    x = put(f, x, y, &glyph::FULL.repeat(filled), on(Role::Bar, rb), end);
                    x = put(f, x, y, &glyph::EMPTY.repeat(BAR_W - filled), on(Role::Rule, rb), end) + 2;
                }
                let role = match r.kind {
                    RowKind::Dim => Role::Muted,
                    RowKind::Faint => Role::Faint,
                    RowKind::Warn => Role::Warn,
                    RowKind::Card => Role::Dense,
                    _ => Role::Text,
                };
                let words = if r.kind == RowKind::Warn { format!("! {}", r.value) } else { r.value.clone() };
                let room = (end.saturating_sub(x)) as usize;
                put(f, x, y, fit(&words, room).trim_end(), strong(role), end);
                if words.width() > room {
                    reg.tip(row_rect, Tip::Text(words));
                }
            }
        }
    }
    drop(reg);
    widgets::scrollbar(f, app, end, list.y, list.height, n, h, scroll, Scroll::ChatSide(max_scroll));
    if popup {
        widgets::fill(f, Rect { x: end, y: list.y, width: 1, height: list.height }, Role::Raised);
    }
}

/// The State panel as a popup, below 100 columns: a box over the right of the body while
/// the panel has the keyboard. A click outside it lands on what is there (the message, the
/// transcript), which takes the focus and so closes it; what the box covers takes no click.
fn draw_state_popup(f: &mut Frame, app: &mut App, rect: Rect) {
    let inner = widgets::boxed(f, rect, "State", Role::Muted);
    {
        let mut reg = app.regions.borrow_mut();
        reg.hit(rect, Hit::OverlayBody(Overlay::Palette));
        reg.pane(rect, Focus::Side);
        reg.tip(Rect { x: rect.x, y: rect.y, width: rect.width, height: 1 }, Tip::Action("chat.state"));
    }
    draw_state(f, app, inner, true);
}

/// The token palette: a box in the middle of the body, one row per special token and mood.
fn draw_palette(f: &mut Frame, app: &App, area: Rect) {
    let items = palette_items(app);
    let specials = app.chat_tokens()["specials"].as_array().map(|s| s.len()).unwrap_or(0);
    let w = 44u16.min(area.width.saturating_sub(4));
    let h = (items.len() as u16 + 2).min(area.height);
    let rect = Rect { x: area.x + (area.width - w) / 2, y: area.y + (area.height - h) / 2, width: w, height: h };
    let inner = widgets::boxed(f, rect, "Token palette", Role::Muted);
    let rows = inner.height as usize;
    if rows == 0 {
        return;
    }
    let sel = app.chat.palette_sel.min(items.len().saturating_sub(1));
    let first = if sel >= rows { sel + 1 - rows } else { 0 };
    let end = inner.right().saturating_sub(1);
    {
        let mut reg = app.regions.borrow_mut();
        reg.hit(f.area(), Hit::Backdrop(Overlay::Palette));
        reg.hit(rect, Hit::OverlayBody(Overlay::Palette));
        reg.tip(Rect { x: rect.x, y: rect.y, width: rect.width, height: 1 }, Tip::Action("chat.palette"));
        reg.scroll(f.area(), Scroll::Palette);
        for (line, i) in (first..items.len().min(first + rows)).enumerate() {
            reg.hit(Rect { x: inner.x, y: inner.y + line as u16, width: inner.width, height: 1 }, Hit::PaletteItem(i));
        }
    }
    for (line, (i, (label, _))) in items.iter().enumerate().skip(first).take(rows).enumerate() {
        let y = inner.y + line as u16;
        let bg = if i == sel { Role::Sel } else { Role::Raised };
        if i == sel {
            put(f, inner.x, y, &" ".repeat(inner.width as usize), on(Role::Text, bg), inner.right());
            put(f, inner.x, y, glyph::CARET, on(Role::Focus, bg).add_modifier(Modifier::BOLD), end);
        }
        // the specials in text, the ready-made mood tags muted
        let style = if i == sel { on(Role::Text, bg).add_modifier(Modifier::BOLD) } else { on(if i < specials { Role::Text } else { Role::Muted }, bg) };
        put(f, inner.x + 2, y, label, style, end);
    }
    widgets::scrollbar(f, app, end, inner.y, inner.height, items.len(), rows, first, Scroll::Palette);
    widgets::fill(f, Rect { x: end, y: inner.y, width: 1, height: inner.height }, Role::Raised);
}

/// The chat in the body: the work column (transcript, then the message section) and, from
/// 100 columns, the State panel as a side column behind a column rule. Below 100 columns
/// the State panel is a popup while it has the keyboard (section 4: a view keeps its work
/// column and at most one side column).
pub fn draw(f: &mut Frame, app: &mut App, body: Rect) {
    if body.width < 20 || body.height < 4 {
        return;
    }
    app.chat_settle();
    let narrow = app.layout.cols == Cols::TwoNarrow;
    let side_w = if narrow { 0 } else { STATE_W.min(body.width / 2) };
    let work = Rect { x: body.x, y: body.y, width: body.width - side_w, height: body.height };
    if side_w > 0 {
        column_rule(f, work.right(), body);
    }
    // below 100 columns the State panel is a box over the right of the body
    let popup = (narrow && matches!(app.focus, Focus::Side | Focus::SideEdit)).then(|| {
        let w = POPUP_W.min(body.width.saturating_sub(4));
        Rect { x: body.right() - w, y: body.y, width: w, height: body.height }
    });
    let reach = popup.map(|r| r.x).unwrap_or(work.right());
    let msg_h = 2;
    draw_transcript(f, app, Rect { height: work.height - msg_h, ..work }, reach);
    draw_message(f, app, Rect { y: work.bottom() - msg_h, height: msg_h, ..work }, reach);
    if side_w > 0 {
        draw_state(f, app, Rect { x: work.right() + 1, y: body.y, width: side_w - 1, height: body.height }, false);
    } else if let Some(rect) = popup {
        draw_state_popup(f, app, rect);
    }
    if app.focus == Focus::Palette {
        draw_palette(f, app, body);
    }
}
