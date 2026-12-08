//! The chat view: a multi-turn Lain-at-NAVI conversation driven by `tachibana::chat`. The
//! work column holds the transcript and the message section; the State panel (the agent
//! memory, the context, the session's settings, the Lain token set) is a side column from
//! 100 columns and a popup below; the token palette floats over both.
//!
//! Tokens from the worker are queued and *revealed* on the UI tick (at once, or at the
//! model's `n64_tps` when N64 pacing is on). Tags execute at reveal time, so memory always
//! reflects exactly what has been shown; a stop drops whatever is still queued.

use super::flag_view::{mark_role, mark_spans, turn_key, Mark, MARK_OFFER};
use super::mouse::{Hit, InputBox, Overlay, Scroll, Tip};
use super::theme::{fg, on, Role};
use super::ui::{column_rule, fit, wrap, wrap_words};
use super::{cache_has, get_model, glyph, inspector, keymap, load_failed, widgets, App, Cols, Focus, JobKind, LineEdit, Msg, View};
use crossterm::event::{KeyCode, KeyEvent, KeyModifiers};
use tachibana::agent::{Kind, FLAG_LOCKED, FLAG_MODEL, FLAG_PINNED, MAX_ENTRIES, MAX_EPISODES, MOODS};
use tachibana::chat::{self, CardMode, ChatConfig, ChatEvent, Conversation, History, KvMode, KvState, RunParams, Stop, StopMode, CTX_PRESETS, N_SPECIALS, REPLY_PRESETS, STREAM_SINK_TOKENS};
use tachibana::config::ModelConfig;
use tachibana::model::Model;
use tachibana::ops::{guard, Ctx, SessionHold};
use tachibana::resources::{self, Overrides, Plan};
use tachibana::sample::{SampleParams, TokenStat};
use tachibana::settings::key;
use tachibana::tok::Utf8Stream;
use ratatui::layout::Rect;
use ratatui::style::{Modifier, Style};
use ratatui::text::{Line, Span};
use ratatui::widgets::Paragraph;
use ratatui::Frame;
use unicode_width::UnicodeWidthStr;
use std::collections::VecDeque;
use std::path::{Path, PathBuf};
use std::sync::atomic::Ordering;
use std::sync::{Arc, Mutex};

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

struct Finished {
    stop: Stop,
    shifts: usize,
    ctx_used: usize,
    gen_seconds: f64,
}

/// The chat's engine session and what it has on the memory governor's books. Both live
/// behind one handle: to drop the session the UI swaps in a fresh handle instead of
/// waiting for a worker, and the KV cache and its reservation then go together, when the
/// last holder lets go.
#[derive(Default)]
struct ChatSession {
    /// The KV cache that persists across turns. Only a worker locks it, for a whole turn.
    kv: Mutex<Option<KvState>>,
    /// Its reservation. Locked for a moment only: by the worker before a turn, and by the
    /// UI when the context cap changes.
    hold: Mutex<Option<ChatHold>>,
}

/// One KV cache of `model` at `cap` positions, reserved with the governor.
struct ChatHold {
    hold: SessionHold,
    model: Arc<Model>,
    cap: usize,
}

/// Before a turn: brings the session's reservation to this model and context cap. A
/// refused change of the cap leaves the session and its reservation as they were. A model
/// other than the one the session was opened on (another export of it included) ends the
/// old session before the new one is asked for.
fn reserve_turn(ctx: &Ctx, sess: &ChatSession, kv: &mut Option<KvState>, model: &Arc<Model>, cap: usize, ov: &Overrides) -> anyhow::Result<()> {
    let mut slot = sess.hold.lock().unwrap_or_else(|p| p.into_inner());
    let label = format!("chat on {}", model.id);
    match slot.as_mut() {
        Some(h) if Arc::ptr_eq(&h.model, model) => {
            if h.cap != cap {
                // `resize_session` asks under the overrides in force on this thread
                let _frame = guard::enter(ov.clone(), false);
                ctx.resize_session(&mut h.hold, model, cap, &label)?;
                h.cap = cap;
            }
        }
        _ => {
            *kv = None;
            *slot = None;
            *slot = Some(ChatHold { hold: ctx.hold_sessions_with(model, cap, 1, &label, ov)?, model: model.clone(), cap });
        }
    }
    Ok(())
}

pub struct ChatUi {
    pub conv: Conversation,
    sess: Arc<ChatSession>,
    /// Directory of the model a turn last used the session with; none while there is no
    /// session to keep.
    sess_dir: Option<PathBuf>,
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
    pub pending: VecDeque<TokenStat>,
    /// Tokens the display may show now (fractional under N64 pacing).
    pub reveal_credit: f64,
    done: Option<Finished>,
    /// Priming progress: (done, total, reused).
    pub prime: Option<(usize, usize, usize)>,
    pub mac_tps: f64,
    arrived: usize,
    pub turn_seed: u64,
    pub turn_n64_tps: Option<f64>,
    turn_stop_ids: Vec<u32>,
    /// (turns, busy) -> transcript tokens, so the count is not re-encoded every frame.
    transcript_cache: Option<(usize, bool, usize)>,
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
            conv: Conversation::new(cfg),
            sess: Arc::default(),
            sess_dir: None,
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
            pending: VecDeque::new(),
            reveal_credit: 0.0,
            done: None,
            prime: None,
            mac_tps: 0.0,
            arrived: 0,
            turn_seed: 0,
            turn_n64_tps: None,
            turn_stop_ids: Vec::new(),
            transcript_cache: None,
        }
    }

    /// Forgets the engine session, and with it its reservation, without waiting for a
    /// worker that may still hold it.
    pub(super) fn drop_kv(&mut self) {
        self.sess = Arc::default();
        self.sess_dir = None;
    }

    /// The model directory the live session belongs to.
    pub(super) fn session_dir(&self) -> Option<&Path> {
        self.sess_dir.as_deref()
    }

    /// Bytes the session has reserved with the governor (0: no session yet).
    pub fn reserved_bytes(&self) -> u64 {
        self.sess.hold.lock().unwrap_or_else(|p| p.into_inner()).as_ref().map(|h| h.hold.bytes()).unwrap_or(0)
    }
}

fn cycle<T: PartialEq + Copy>(all: &[T], cur: T, d: i32) -> T {
    let i = all.iter().position(|x| *x == cur).unwrap_or(0) as i32;
    all[(i + d).rem_euclid(all.len() as i32) as usize]
}

fn on_off(b: bool) -> String {
    if b { "on".into() } else { "off".into() }
}

/// The token palette: the 32 specials, then one ready-made `<mood:…>` per expression.
fn palette_items(app: &App) -> Vec<(String, String)> {
    let mut v: Vec<(String, String)> = (0..N_SPECIALS.min(app.tok.vocab_size()))
        .map(|id| {
            let text = String::from_utf8_lossy(&app.tok.pieces[id].text).into_owned();
            (format!("{id:>2}  {text}"), text)
        })
        .collect();
    for (i, m) in MOODS.iter().enumerate() {
        v.push((format!("mood {i:>2}  <mood:{m}>"), format!("<mood:{m}>")));
    }
    v
}

impl App {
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
        self.status = "chat: Enter sends, Tab goes to the next pane, Ctrl-Y sends your text as Lain's reply".into();
    }

    pub(super) fn chat_busy(&self) -> bool {
        self.job.as_ref().map(|j| j.kind == JobKind::Chat).unwrap_or(false) || self.chat.conv.busy()
    }

    /// Closes the open turn with what has been shown; queued tokens are dropped, so their
    /// tags never run.
    pub(super) fn chat_close_turn(&mut self) {
        self.chat.pending.clear();
        self.chat.done = None;
        self.chat.prime = None;
        self.chat.reveal_credit = 0.0;
        if self.chat.conv.busy() {
            self.chat.conv.finish_turn(Stop::Cancelled);
        }
    }

    /// User stop for the chat: cancel the worker and close the turn.
    pub(super) fn chat_stop(&mut self) {
        if self.job.as_ref().map(|j| j.kind == JobKind::Chat).unwrap_or(false) {
            if let Some(j) = self.job.take() {
                j.cancel.store(true, Ordering::Relaxed);
            }
        }
        self.chat_close_turn();
    }

    pub(super) fn chat_send(&mut self) {
        let msg = self.chat.input.text.clone();
        if msg.trim().is_empty() {
            self.status = "type a message first".into();
            return;
        }
        self.chat.input.set("");
        self.chat_start(msg);
    }

    fn chat_start(&mut self, msg: String) {
        let Some(e) = self.selected().cloned() else {
            self.status = "no model selected".into();
            return;
        };
        if !e.runnable() {
            self.status = format!("{} is unsupported", e.id);
            self.chat.input.set(&msg);
            return;
        }
        self.chat_stop();
        let seed = self.run_seed();
        let tok = self.tok.clone();
        self.chat.scroll_back = 0;
        self.chat.ctx_view = false;
        let prep = match self.chat.conv.begin_user_turn(&tok, &msg) {
            Ok(p) => p,
            Err(notice) => {
                self.status = notice;
                return;
            }
        };
        let quant = self.quant();
        let top_k = self.eff_k(&e);
        // what a flag record needs about this run; the hashes are filled in when it is flagged
        self.chat.conv.set_run_info(chat::RunInfo {
            model_id: e.id.clone(),
            weights_sha256: None,
            tokenizer_sha256: None,
            quant: quant.label().to_string(),
            top_k,
            temperature: self.temperature,
            top_p: self.top_p,
            max_new: prep.max_new,
        });
        let cfg = &self.chat.conv.cfg;
        let params = RunParams {
            quant,
            top_k,
            kv_mode: cfg.kv_mode,
            ctx_cap: cfg.ctx_cap,
            max_new: prep.max_new,
            stop: cfg.stop.ids(),
            sample: SampleParams { temperature: self.temperature, top_p: self.top_p },
            seed,
        };
        let c = &mut self.chat;
        c.pending.clear();
        c.done = None;
        c.prime = Some((0, prep.tokens.len(), 0));
        c.reveal_credit = 0.0;
        c.arrived = 0;
        c.mac_tps = 0.0;
        c.turn_seed = seed;
        c.turn_n64_tps = e.n64_tps;
        c.turn_stop_ids = params.stop.clone();
        // a session opened on another model is not carried over
        if c.sess_dir.as_ref() != Some(&e.dir) {
            c.drop_kv();
        }
        c.sess_dir = Some(e.dir.clone());
        let sess = c.sess.clone();
        let (id, cancel) = self.new_job(JobKind::Chat);
        let tx = self.tx.clone();
        let cache = self.cache.clone();
        let (ctx, ov) = (self.ctx.clone(), self.load_overrides(JobKind::Chat));
        std::thread::spawn(move || {
            if !cache_has(&cache, &e) {
                let _ = tx.send(Msg::Status(id, format!("loading {} …", e.id)));
            }
            let model = match get_model(&ctx, &cache, &e, &ov) {
                Ok(m) => m,
                Err(err) => {
                    let _ = tx.send(load_failed(id, &e, &err));
                    return;
                }
            };
            // only workers take this lock; a superseded worker releases it within a step
            let mut kv = sess.kv.lock().unwrap_or_else(|p| p.into_inner());
            // the KV cache at the context cap is on the governor's books before it is
            // allocated; refused, the turn is not started
            if let Err(err) = reserve_turn(&ctx, &sess, &mut kv, &model, params.ctx_cap, &ov) {
                let _ = tx.send(load_failed(id, &e, &err));
                return;
            }
            chat::run_turn(&mut kv, &model, &params, &prep.tokens, &cancel, |ev| {
                let _ = tx.send(Msg::Chat(id, ev));
            });
        });
    }

    pub(super) fn on_chat(&mut self, ev: ChatEvent) {
        match ev {
            ChatEvent::Prime { done, total, reused } => {
                self.chat.prime = Some((done, total, reused));
                self.status = format!("priming {done}/{total} (reused {reused})");
            }
            ChatEvent::Primed { reused, fed, seconds } => {
                self.chat.prime = None;
                let seed = self.chat.turn_seed;
                self.chat.conv.set_prime(reused, fed, seconds, seed);
                self.status = format!("primed: {reused} reused + {fed} fed in {:.0} ms", seconds * 1e3);
            }
            ChatEvent::Token { stat, gen_seconds } => {
                self.chat.arrived += 1;
                if gen_seconds > 0.0 {
                    self.chat.mac_tps = self.chat.arrived as f64 / gen_seconds;
                }
                self.chat.pending.push_back(stat);
            }
            ChatEvent::Shift { shifts } => self.status = format!("StreamingLLM window rolled ({shifts}x8 tokens dropped after the 4 sinks)"),
            ChatEvent::Done { stop, shifts, ctx_used, gen_seconds, .. } => {
                self.chat.prime = None;
                self.chat.done = Some(Finished { stop, shifts, ctx_used, gen_seconds });
                self.job = None;
            }
        }
    }

    /// The worker could not start (model failed to load): take the turn back.
    pub(super) fn chat_failed(&mut self) {
        self.chat.pending.clear();
        self.chat.done = None;
        self.chat.prime = None;
        if self.chat.conv.busy() {
            if let Some(msg) = self.chat.conv.undo() {
                self.chat.input.set(&msg);
            }
        }
    }

    /// Reveals queued tokens and closes the turn once the worker is done and the queue is
    /// empty.
    pub(super) fn chat_tick(&mut self, dt: f64) {
        if !self.chat.conv.busy() {
            self.chat.reveal_credit = 0.0;
            return;
        }
        let tok = self.tok.clone();
        let c = &mut self.chat;
        match (self.n64_pace, c.turn_n64_tps) {
            (true, Some(tps)) if tps > 0.0 => {
                c.reveal_credit += dt * tps;
                if c.pending.is_empty() {
                    c.reveal_credit = c.reveal_credit.min(1.0);
                }
            }
            _ => c.reveal_credit = f64::INFINITY,
        }
        while c.reveal_credit >= 1.0 {
            let Some(stat) = c.pending.pop_front() else { break };
            if c.turn_stop_ids.contains(&stat.id) {
                continue; // the stop token ends the reply; it is not part of it
            }
            c.conv.reveal(&tok, &stat);
            if c.reveal_credit.is_finite() {
                c.reveal_credit -= 1.0;
            }
        }
        if c.pending.is_empty() {
            if let Some(d) = c.done.take() {
                c.conv.set_done(d.shifts, d.ctx_used, d.gen_seconds);
                c.conv.finish_turn(d.stop);
                self.status = format!("reply finished: {}", d.stop.label(&tok));
            }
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
        self.chat_stop();
        match self.chat.conv.undo() {
            Some(msg) => {
                self.status = "regenerating the last reply".into();
                self.chat_start(msg);
            }
            None => self.status = "nothing to regenerate".into(),
        }
    }

    fn chat_undo(&mut self) {
        self.chat_stop();
        match self.chat.conv.undo() {
            Some(msg) => {
                self.chat.input.set(&msg);
                self.focus = Focus::Prompt;
                self.status = "last turn undone; memory restored to before it".into();
            }
            None => self.status = "nothing to undo".into(),
        }
    }

    /// Ctrl-Y: the input becomes Lain's reply to the last user message, processed exactly as
    /// model output.
    fn chat_script(&mut self) {
        let text = self.chat.input.text.clone();
        if text.is_empty() {
            self.status = "type Lain's reply first, e.g. <mood:blush>h-hi...<mem:name=Kirt>".into();
            return;
        }
        self.chat_stop();
        let tok = self.tok.clone();
        // a reply is being replaced: the pair (original = rejected, this text = chosen) is
        // offered, and written only if F3 asks for it
        let offer = self.flag_offer_prepare(&text);
        self.flag.offer = None;
        match self.chat.conv.script_reply(&tok, &text) {
            Ok(()) => {
                self.chat.input.set("");
                self.chat.scroll_back = 0;
                self.status = "scripted Lain reply applied (tags executed as if the model had emitted them)".into();
                if let (Some(rec), Some(t)) = (offer, self.chat.conv.turns.last()) {
                    self.flag.offer = Some((super::flag_view::turn_key(t), Box::new(rec)));
                    self.status.push_str(" · F3 records the pair: original = rejected, yours = chosen");
                }
            }
            Err(e) => self.status = e,
        }
    }

    fn chat_new_conversation(&mut self) {
        self.chat_stop();
        let c = &mut self.chat;
        c.conv.clear_turns();
        c.drop_kv();
        c.scroll_back = 0;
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
        let c = &mut self.chat;
        let cfg = &mut c.conv.cfg;
        let m = &mut c.conv.memory;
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
            Field::SeedMode => self.seed_random[view] = !self.seed_random[view],
            Field::Seed => {
                self.seed_random[view] = false;
                self.seed = (self.seed as i64 + d as i64).max(0) as u64;
            }
            Field::RawView => c.raw_view = !c.raw_view,
            Field::Aff => m.affinity = (m.affinity as i32 + d).clamp(-100, 100) as i16,
            Field::Trust => m.trust = (m.trust as i32 + d).clamp(-100, 100) as i16,
            Field::Play => m.playfulness = (m.playfulness as i32 + d).clamp(-100, 100) as i16,
            Field::Wired => m.wired_sync = (m.wired_sync as i32 + d).clamp(0, 100) as u8,
            Field::Mood => c.conv.mood = (c.conv.mood as i32 + d).rem_euclid(MOODS.len() as i32) as usize,
            _ => {}
        }
    }

    /// Brings the context cap to `new`, and the session's reservation with it: the cap and
    /// the reservation always match. Raising asks the memory governor for the extra bytes
    /// of the KV cache (with no session open yet: whether one at that cap would fit); a
    /// refusal opens the memory dialog and leaves the cap as it was. Lowering needs no room
    /// and gives the difference back at once. `force`: the dialog's "anyway, this change".
    pub(super) fn chat_set_cap(&mut self, new: usize, force: bool) {
        let old = self.chat.conv.cfg.ctx_cap;
        if new == old {
            return;
        }
        let ov = self.view_overrides(false, force);
        let sess = self.chat.sess.clone();
        let mut slot = sess.hold.lock().unwrap_or_else(|p| p.into_inner());
        let asked: anyhow::Result<()> = match slot.as_mut() {
            Some(h) => {
                // `resize_session` asks under the overrides in force on this thread: none
                // outside an op, so the view's are entered for the call
                let _frame = guard::enter(ov, false);
                let label = format!("chat on {}", h.model.id);
                self.ctx.resize_session(&mut h.hold, &h.model, new, &label).map(|()| h.cap = new)
            }
            None if new > old => match self.selected().and_then(|e| e.cfg.as_ref().map(|c| (e, c))) {
                Some((e, c)) => {
                    let plan = Plan::new(format!("chat on {}", e.id)).sessions(format!("{} session, context cap raised to {new}", e.id), &resources::estimate_session(c, new), 1);
                    let verdict = self.ctx.governor.preflight(&plan, &ov);
                    if verdict.is_refuse() { Err(guard::refused(verdict.report().clone())) } else { Ok(()) }
                }
                None => Ok(()),
            },
            None => Ok(()),
        };
        drop(slot);
        match asked {
            Ok(()) => {
                self.chat.conv.cfg.ctx_cap = new;
                if let Some(s) = self.selected().and_then(|e| e.cfg.as_ref()).map(|c| c.seq_len).filter(|s| new > *s) {
                    self.status = format!("ctx cap {new} is beyond the model's trained seq_len {s}: a what-if, not runnable on N64");
                }
            }
            Err(err) => match guard::refusal(&err) {
                Some(a) => self.mem_cap_refused(new, guard::refusal_json(a)),
                None => self.status = format!("ctx cap not changed: {err:#}"),
            },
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
        let current = match &f {
            Field::Prefill => Some(self.chat.conv.cfg.prefill.clone()),
            Field::System => Some(self.chat.conv.cfg.system.clone()),
            Field::Name => Some(self.chat.conv.memory.user_name.clone()),
            Field::Nick => Some(self.chat.conv.memory.user_nick.clone()),
            Field::Aff => Some(self.chat.conv.memory.affinity.to_string()),
            Field::Trust => Some(self.chat.conv.memory.trust.to_string()),
            Field::Play => Some(self.chat.conv.memory.playfulness.to_string()),
            Field::Wired => Some(self.chat.conv.memory.wired_sync.to_string()),
            Field::Seed => Some(self.seed.to_string()),
            Field::Mem(i) => self.chat.conv.memory.entries.get(*i).map(|e| e.text.clone()),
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
                self.chat_stop();
                self.chat.conv.new_boot();
                self.chat.drop_kv();
                self.status = format!("boot {}: transcript and KV cleared, memory kept (recency ages by boots)", self.chat.conv.memory.current_boot);
            }
            Field::ClearMemory => {
                self.chat_stop();
                let boot = self.chat.conv.memory.current_boot;
                self.chat.conv.memory.clear(boot);
                self.chat.conv.mood = 0;
                self.status = "agent memory cleared (identity, bond, memories, episodes, tools)".into();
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
        let m = &mut self.chat.conv.memory;
        let num = |s: &str| s.trim().trim_start_matches('+').parse::<i32>().ok();
        match f {
            Field::Prefill => self.chat.conv.cfg.prefill = text,
            Field::System => self.chat.conv.cfg.system = text,
            Field::Name => {
                // through the C sanitiser; an empty edit clears the name
                if text.trim().is_empty() {
                    m.user_name.clear();
                } else {
                    m.set_name(&text);
                    if m.user_name.is_empty() {
                        self.status = "name rejected by the sanitiser".into();
                    }
                }
            }
            Field::Nick => {
                if text.trim().is_empty() {
                    m.user_nick.clear();
                } else {
                    m.set_nick(&text);
                }
            }
            Field::Aff => {
                if let Some(v) = num(&text) {
                    m.affinity = v.clamp(-100, 100) as i16;
                }
            }
            Field::Trust => {
                if let Some(v) = num(&text) {
                    m.trust = v.clamp(-100, 100) as i16;
                }
            }
            Field::Play => {
                if let Some(v) = num(&text) {
                    m.playfulness = v.clamp(-100, 100) as i16;
                }
            }
            Field::Wired => {
                if let Some(v) = num(&text) {
                    m.wired_sync = v.clamp(0, 100) as u8;
                }
            }
            Field::Seed => {
                if let Ok(v) = text.trim().parse::<u64>() {
                    self.seed = v;
                    self.seed_random[view] = false;
                }
            }
            Field::Mem(i) => {
                if let Some(e) = m.entries.get(i).cloned() {
                    if !text.trim().is_empty() && m.upsert(e.kind, &e.key, &text, e.importance as i32, e.valence as i32, 0) < 0 {
                        self.status = "memory text rejected".into();
                    }
                }
            }
            Field::AddMem => {
                // kind:key=value
                let parsed = text.split_once(':').and_then(|(k, rest)| Kind::parse(k.trim()).zip(rest.split_once('=')));
                match parsed {
                    Some((kind, (key, value))) if !value.trim().is_empty() => {
                        let idx = m.upsert(kind, key.trim(), value.trim(), 7, 0, 0);
                        self.status = if idx >= 0 { format!("memory {} {} stored", kind.name(), key.trim()) } else { "memory rejected".into() };
                    }
                    _ => self.status = "expected kind:key=value with kind in fact, like, dislike, episode, bond, note".into(),
                }
            }
            _ => {}
        }
    }

    fn chat_delete(&mut self, f: &Field) {
        let m = &mut self.chat.conv.memory;
        match f {
            Field::Mem(i) => {
                m.delete_index(*i);
            }
            Field::Ep(r) => {
                let n = m.episodes.len();
                if *r < n {
                    m.episodes.remove(n - 1 - *r);
                }
            }
            Field::Tool(i) => {
                if *i < m.tools.len() {
                    m.tools.remove(*i);
                }
            }
            _ => {}
        }
    }

    /// Keys of the chat view. Returns false to let the shared normal-mode keys handle it
    /// (t p q k n h r e z s ?).
    pub(super) fn chat_key(&mut self, k: &KeyEvent) -> bool {
        let ctrl = k.modifiers.contains(KeyModifiers::CONTROL);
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
                            self.chat.conv.memory.toggle_pin(i);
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
pub fn side_rows(app: &mut App) -> Vec<Row> {
    let (seq_len, n64_tps, model_cfg) = match app.selected() {
        Some(e) => (e.cfg.as_ref().map(|c| c.seq_len), e.n64_tps, e.cfg.clone()),
        None => (None, None, None),
    };
    let random = app.seed_random[2];
    let seed = app.seed;
    let (flag_good, flag_bad) = app.flag_marks_here();
    let (flag_count, flag_dir) = (app.flag.count, app.flag.dir.display().to_string());
    let tok = app.tok.clone();
    let query = app.chat.input.text.clone();
    let card = app.chat.conv.card_for(&query);
    let transcript_tokens = {
        let key = (app.chat.conv.turns.len(), app.chat.conv.busy());
        match app.chat.transcript_cache {
            Some((n, b, t)) if (n, b) == key => t,
            _ => {
                let t = app.chat.conv.transcript_tokens(&tok);
                app.chat.transcript_cache = Some((key.0, key.1, t));
                t
            }
        }
    };
    let c = &app.chat;
    let conv = &c.conv;
    let cfg = &conv.cfg;
    let m = &conv.memory;
    let mut rows = Vec::new();
    let mut n = 0usize;
    let none = || "-".to_string();
    let turns = |n: usize| format!("{n} turn{}", if n == 1 { "" } else { "s" });

    rows.push(header(&mut n, "Identity, bond, mood".into()));
    rows.push(field(Field::Name, "name", if m.user_name.is_empty() { "? (unknown)".into() } else { m.user_name.clone() }));
    rows.push(field(Field::Nick, "nick", if m.user_nick.is_empty() { none() } else { m.user_nick.clone() }));
    rows.push(info("tier", format!("{}  (2·aff + trust = {})", m.tier().name(), m.affinity as i32 * 2 + m.trust as i32)));
    rows.push(field(Field::Aff, "affinity", format!("{:+}", m.affinity)));
    rows.push(field(Field::Trust, "trust", format!("{:+}", m.trust)));
    rows.push(field(Field::Play, "playful", format!("{:+}", m.playfulness)));
    rows.push(field(Field::Wired, "wired", format!("{}", m.wired_sync)));
    rows.push(field(Field::Mood, "mood", format!("{} ({} of {})", conv.mood_name(), conv.mood + 1, MOODS.len())));

    rows.push(header(&mut n, "Context".into()));
    rows.push(words(RowKind::Dim, "card for the next turn".into()));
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
    let last = conv.turns.iter().rev().find(|t| t.notice.is_none());
    let mut figures: Vec<Row> = Vec::new();
    if let Some(t) = last {
        let s = &t.stats;
        let cap = s.ctx_cap.max(1);
        let used = if s.ctx_used > 0 { s.ctx_used } else { s.prompt_tokens + s.generated };
        rows.push(Row { bar: Some(used as f64 / cap as f64), ..words(RowKind::Info, format!("{} of {} tokens", used.min(cap), cap)) });
        figures.push(info("generated", format!("{}, window rolls {}", s.generated, s.shifts)));
        figures.push(info("in context", format!("{}, {} dropped", turns(t.turns_in_context), t.turns_dropped)));
        if s.generated > 0 && t.stop != Some(Stop::Scripted) {
            figures.push(info("log-p", format!("{:.2} mean, entropy {:.2}", s.mean_logprob(), s.mean_entropy())));
        }
        let more = figures.iter().map(|r| format!("{}  {}", r.label, r.value)).collect::<Vec<_>>().join("\n");
        rows.push(Row { more: Some(more), ..info("last turn", format!("{} prompt = {} reused + {} fed", s.prompt_tokens, s.reused, s.fed)) });
        if let Some((kept, cut)) = t.folded {
            rows.push(words(RowKind::Warn, format!("folded: {STREAM_SINK_TOKENS} sinks + {kept} tail, cut {cut}")));
        }
        if t.card_dropped {
            rows.push(words(RowKind::Warn, "card dropped: the prompt would not fit".into()));
        }
        if let Some(tps) = n64_tps.filter(|t| *t > 0.0) {
            rows.push(info("N64 est.", format!("first token {:.1} s, reply {:.1} s", s.fed as f64 / tps, s.generated as f64 / tps)));
        }
        if let Some(mc) = &model_cfg {
            let now = chat::n64_kv_bytes(mc, used.min(cap)) as f64 / 1024.0;
            let full = chat::n64_kv_bytes(mc, cap) as f64 / 1024.0;
            rows.push(info("N64 KV", format!("{now:.0} KiB now, {full:.0} KiB at the cap")));
        }
        // what this session's FP32 KV cache has on the memory governor's books
        match c.reserved_bytes() {
            0 => {}
            b => rows.push(info("reserved", format!("{} for the KV cache", resources::human(b)))),
        }
    } else {
        rows.push(words(RowKind::Faint, "no turn yet".into()));
    }
    if let Some(tps) = n64_tps.filter(|t| *t > 0.0) {
        // the rate the N64 estimates above are made with, and the pace of `pace on`
        figures.insert(0, info("N64 speed", format!("{tps:.1} tok/s")));
    }
    figures.push(info("transcript", format!("{}, {} tokens", turns(conv.turns.len()), transcript_tokens)));
    figures.push(info("mood first", conv.mood_first_rate().map(|r| format!("{:.0} % of replies", r * 100.0)).unwrap_or_else(none)));
    let roles: usize = conv.turns.iter().map(|t| t.role_tokens).sum();
    figures.push(info("roles", format!("{roles} role tokens in replies")));

    rows.push(header(&mut n, format!("Memory  {} of {}", m.entries.len(), MAX_ENTRIES)));
    rows.push(field(Field::AddMem, "+ add", "kind:key=value".into()));
    for (i, e) in m.entries.iter().enumerate() {
        let mut flags = String::new();
        if e.flags & FLAG_PINNED != 0 {
            flags.push_str(" pin");
        }
        if e.flags & FLAG_MODEL != 0 {
            flags.push_str(" model");
        }
        if e.flags & FLAG_LOCKED != 0 {
            flags.push_str(" lock");
        }
        rows.push(field(Field::Mem(i), e.kind.name(), format!("{}: {}  i{} v{:+}{}", e.key, e.text, e.importance, e.valence, flags)));
    }

    rows.push(header(&mut n, format!("Episodes  {} of {}", m.episodes.len(), MAX_EPISODES)));
    for (r, ep) in m.episodes.iter().rev().enumerate() {
        rows.push(field(Field::Ep(r), &format!("#{}", ep.turn_id), format!("{}{}", ep.summary, if ep.flags & 2 != 0 { "  <ep:>" } else { "" })));
    }

    rows.push(header(&mut n, format!("Tools  {}", m.tools.len())));
    for (i, (k, v)) in m.tools.iter().enumerate() {
        rows.push(field(Field::Tool(i), k, v.clone()));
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
    for id in 0..N_SPECIALS.min(tok.vocab_size()) {
        let text = String::from_utf8_lossy(&tok.pieces[id].text).into_owned();
        let (p, e) = (conv.in_prompt[id], conv.emitted[id]);
        let kind = if p > 0 || e > 0 { RowKind::Info } else { RowKind::Faint };
        rows.push(words(kind, format!("{id:>2} {:<14} {p:>4} / {e}", text)));
    }

    rows.push(header(&mut n, "Not simulated".into()));
    rows.push(words(RowKind::Dim, "tools: chat_memory.c does not run".into()));
    rows.push(words(RowKind::Dim, "<tool:> yet; the N64 prints it verbatim".into()));
    rows.push(words(RowKind::Dim, "chat_mood.c keyword valence drift".into()));
    rows.push(words(RowKind::Dim, "Cart-LoRA (LNLR) routing".into()));

    rows.push(header(&mut n, "Log".into()));
    if conv.log.is_empty() {
        rows.push(words(RowKind::Faint, "nothing yet".into()));
    }
    for l in conv.log.iter().rev().take(40).rev() {
        rows.push(words(RowKind::Info, l.clone()));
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
        if let Some(m) = turn.mood {
            segs.push((format!("[{}] ", MOODS[m.min(MOODS.len() - 1)]), muted));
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
                if !c.pending.is_empty() {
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
        let mark = app.flag.marks.get(&turn_key(turn)).copied();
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
        if turn.stop == Some(Stop::Scripted) {
            parts.push(vec![Span::styled("scripted reply", muted)]);
            parts.push(vec![Span::styled("its prompt would be ", muted), Span::styled(s.prompt_tokens.to_string(), text), Span::styled(" tokens", muted)]);
        } else {
            parts.push(num(s.generated.to_string(), " tokens"));
            if s.gen_seconds > 0.0 {
                parts.push(num(format!("{:.0}", s.gen_tps()), " tok/s"));
            }
            if let Some(stop) = turn.stop {
                parts.push(vec![Span::styled("seed ", muted), Span::styled(s.seed.to_string(), text)]);
                parts.push(vec![Span::styled(stop.label(&app.tok), muted)]);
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
    let conv = &app.chat.conv;
    if conv.last_prompt.is_empty() {
        return wrap_words(&[("\nNo prompt composed yet.".to_string(), fg(Role::Faint))], width);
    }
    // the words wrap at a space; the tokens after them wrap by the cell, as they were fed
    let mut lines = wrap_words(&[(format!("\n{} tokens as fed (underlined: the {STREAM_SINK_TOKENS} sink positions the stream mode pins)\n", conv.last_prompt.len()), fg(Role::Muted))], width);
    let mut segs: Vec<(String, Style)> = Vec::new();
    let mut utf8 = Utf8Stream::default();
    for (i, &id) in conv.last_prompt.iter().enumerate() {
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
        let style = if i == sel { on(Role::Text, bg).add_modifier(Modifier::BOLD) } else { on(if i < N_SPECIALS { Role::Text } else { Role::Muted }, bg) };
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
