//! The CHAT view: a multi-turn Lain-at-NAVI conversation driven by `tachibana::chat`, with
//! an editable STATE sidebar over the agent memory, the Lain token set, and the context.
//!
//! Tokens from the worker are queued and *revealed* on the UI tick (at once, or at the
//! model's `n64_tps` when N64 pacing is on). Tags execute at reveal time, so memory always
//! reflects exactly what has been shown; a stop drops whatever is still queued.

use super::ui::{bar, bold, draw_input, fit, panel, sp, st, wrap, wrap_words, AMBER, AMBER_DIM, BG, BLUE, BLUE_DIM, CRIMSON, CRIMSON_DIM, IVORY, IVORY_DIM};
use super::flag_view::{marker_style, turn_key, Mark, MARK_BAD, MARK_GOOD, MARK_OFFER};
use super::mouse::{Hit, InputBox, Overlay, Scroll};
use super::{cache_has, get_model, load_failed, App, Focus, JobKind, LineEdit, Msg, View};
use crossterm::event::{KeyCode, KeyEvent, KeyModifiers};
use tachibana::agent::{Kind, FLAG_LOCKED, FLAG_MODEL, FLAG_PINNED, MAX_ENTRIES, MAX_EPISODES, MOODS};
use tachibana::chat::{self, CardMode, ChatConfig, ChatEvent, Conversation, History, KvMode, KvState, RunParams, Stop, StopMode, CTX_PRESETS, N_SPECIALS, REPLY_PRESETS, STREAM_SINK_TOKENS};
use tachibana::config::ModelConfig;
use tachibana::model::Model;
use tachibana::ops::{guard, Ctx, SessionHold};
use tachibana::resources::{self, Overrides, Plan};
use tachibana::sample::{SampleParams, TokenStat};
use tachibana::tok::Utf8Stream;
use ratatui::layout::{Constraint, Layout, Rect};
use ratatui::style::{Modifier, Style};
use ratatui::text::{Line, Span};
use ratatui::widgets::{Clear, Paragraph};
use ratatui::Frame;
use std::collections::VecDeque;
use std::path::{Path, PathBuf};
use std::sync::atomic::Ordering;
use std::sync::{Arc, Mutex};

/// An editable or actionable sidebar row.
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
    /// A section header of the sidebar: Enter or a click folds / unfolds it.
    Section(usize),
}

/// Sections of the STATE sidebar, in their default order.
pub const SECTIONS: usize = 9;
pub const SEC_SESSION: usize = 5;

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum RowKind {
    Header,
    Field,
    Info,
    Dim,
    Warn,
}

pub struct Row {
    pub field: Option<Field>,
    pub kind: RowKind,
    pub label: String,
    pub value: String,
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
    /// Inline editor of the sidebar.
    pub edit: LineEdit,
    pub editing: Option<Field>,
    pub side_sel: usize,
    pub(super) side_scroll: usize,
    /// Keep the selected sidebar row in view. The wheel clears it so the list can be
    /// scrolled away from the selection; moving the selection sets it again.
    pub(super) side_follow: bool,
    /// Folded sections of the sidebar (by default-order index).
    pub collapsed: [bool; SECTIONS],
    /// Show the SESSION section first.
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
            collapsed: [false; SECTIONS],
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
        self.status = "chat: Enter sends · Tab opens the STATE sidebar · Ctrl-Y sends your text as Lain's reply (tests the tag protocol)".into();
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

    /// Moves the sidebar selection to a field (first match).
    #[cfg(test)]
    pub(super) fn chat_select(&mut self, f: &Field) -> bool {
        let rows = side_rows(self);
        match rows.iter().position(|r| r.field.as_ref() == Some(f)) {
            Some(i) => {
                self.chat.side_sel = i;
                true
            }
            None => false,
        }
    }

    /// Saves an open inline sidebar edit (what Enter does). No-op otherwise.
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

    /// Wheel on a sidebar row's value: steps numbers and cycles. False when the row is not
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

    /// Scrolls the sidebar list by `delta` rows without moving the selection.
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

    /// Enter on a sidebar row: open the inline editor, toggle, or run the action.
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
                    KeyCode::Tab => self.focus = Focus::Side,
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
                    KeyCode::Esc | KeyCode::Tab => self.focus = Focus::Prompt,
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
                        self.status = if self.chat.session_top { "SESSION settings moved to the top of the sidebar".into() } else { "sidebar sections in their default order".into() };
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
                KeyCode::Tab => {
                    self.focus = Focus::Side;
                    true
                }
                KeyCode::Esc => {
                    if self.chat_busy() {
                        self.chat_stop();
                        self.status = "stopped".into();
                    } else {
                        self.view = View::Playground;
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
        }
    }
}

// ---- sidebar rows ------------------------------------------------------------------------

fn header(n: &mut usize, title: String) -> Row {
    // `n` counts sections in their default order; the shown number is set once the order
    // and the folds are applied
    let row = Row { field: Some(Field::Section(*n)), kind: RowKind::Header, label: title, value: String::new() };
    *n += 1;
    row
}

/// Applies the section order (SESSION first on request) and the folds, and numbers the
/// headers as shown.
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
    for (n, (id, mut block)) in blocks.into_iter().enumerate() {
        let folded = collapsed.get(id).copied().unwrap_or(false);
        let hidden = block.len() - 1;
        let head = &mut block[0];
        head.label = if folded { format!("▸ {} {} ({hidden})", n + 1, head.label) } else { format!("▾ {} {}", n + 1, head.label) };
        if folded {
            block.truncate(1);
        }
        out.extend(block);
    }
    out
}

fn field(f: Field, label: &str, value: String) -> Row {
    Row { field: Some(f), kind: RowKind::Field, label: label.to_string(), value }
}

fn info(kind: RowKind, text: String) -> Row {
    Row { field: None, kind, label: String::new(), value: text }
}

/// Every row of the STATE sidebar, top to bottom.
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

    rows.push(header(&mut n, "IDENTITY · BOND · MOOD".into()));
    rows.push(field(Field::Name, "name", if m.user_name.is_empty() { "? (unknown)".into() } else { m.user_name.clone() }));
    rows.push(field(Field::Nick, "nick", if m.user_nick.is_empty() { "—".into() } else { m.user_nick.clone() }));
    rows.push(info(RowKind::Info, format!("tier {}  (2·aff + trust = {})", m.tier().name(), m.affinity as i32 * 2 + m.trust as i32)));
    rows.push(field(Field::Aff, "affinity", format!("{:+}", m.affinity)));
    rows.push(field(Field::Trust, "trust", format!("{:+}", m.trust)));
    rows.push(field(Field::Play, "playful", format!("{:+}", m.playfulness)));
    rows.push(field(Field::Wired, "wired", format!("{}", m.wired_sync)));
    rows.push(field(Field::Mood, "mood", format!("{} ({}/26)", conv.mood_name(), conv.mood + 1)));

    rows.push(header(&mut n, "CONTEXT".into()));
    rows.push(info(RowKind::Dim, "card for the next turn:".into()));
    if card.is_empty() {
        rows.push(info(RowKind::Info, "(no card)".into()));
    } else {
        let bytes: Vec<char> = card.chars().collect();
        for chunk in bytes.chunks(40) {
            rows.push(info(RowKind::Info, chunk.iter().collect()));
        }
    }
    let last = conv.turns.iter().rev().find(|t| t.notice.is_none());
    if let Some(t) = last {
        let s = &t.stats;
        let cap = s.ctx_cap.max(1);
        let used = if s.ctx_used > 0 { s.ctx_used } else { s.prompt_tokens + s.generated };
        rows.push(info(RowKind::Info, format!("{} {}/{}", bar(used as f64 / cap as f64, 18), used.min(cap), cap)));
        rows.push(info(RowKind::Info, format!("prompt {} = {} reused + {} fed", s.prompt_tokens, s.reused, s.fed)));
        rows.push(info(RowKind::Info, format!("generated {} · window rolls {}", s.generated, s.shifts)));
        rows.push(info(RowKind::Info, format!("turns in context {} · dropped {}", t.turns_in_context, t.turns_dropped)));
        if let Some((kept, cut)) = t.folded {
            rows.push(info(RowKind::Warn, format!("folded: {STREAM_SINK_TOKENS} sinks + {kept} tail, cut {cut}")));
        }
        if t.card_dropped {
            rows.push(info(RowKind::Warn, "card dropped: prompt would not fit".into()));
        }
        if let Some(tps) = n64_tps.filter(|t| *t > 0.0) {
            rows.push(info(RowKind::Info, format!("N64 est: TTFT {:.1}s · reply {:.1}s", s.fed as f64 / tps, s.generated as f64 / tps)));
            rows.push(info(RowKind::Dim, format!("  (fed and generated tokens at {tps} tok/s)")));
        }
        if let Some(mc) = &model_cfg {
            let now = chat::n64_kv_bytes(mc, used.min(cap)) as f64 / 1024.0;
            let full = chat::n64_kv_bytes(mc, cap) as f64 / 1024.0;
            rows.push(info(RowKind::Info, format!("N64 INT8 KV {now:.0} KiB · at cap {full:.0} KiB")));
        }
        // what this session's FP32 KV cache has on the memory governor's books
        match c.reserved_bytes() {
            0 => {}
            b => rows.push(info(RowKind::Info, format!("mem guard: {} reserved for KV", resources::human(b)))),
        }
    } else {
        rows.push(info(RowKind::Dim, "no turn yet".into()));
    }
    rows.push(info(RowKind::Info, format!("transcript {} turns · {} tokens", conv.turns.len(), transcript_tokens)));
    let roles: usize = conv.turns.iter().map(|t| t.role_tokens).sum();
    rows.push(info(
        RowKind::Info,
        format!("mood-first {} · role tokens in replies {}", conv.mood_first_rate().map(|r| format!("{:.0}%", r * 100.0)).unwrap_or_else(|| "—".into()), roles),
    ));

    rows.push(header(&mut n, format!("MEMORY {}/{}", m.entries.len(), MAX_ENTRIES)));
    rows.push(field(Field::AddMem, "+ add", "kind:key=value (a)".into()));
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

    rows.push(header(&mut n, format!("EPISODES {}/{}", m.episodes.len(), MAX_EPISODES)));
    for (r, ep) in m.episodes.iter().rev().enumerate() {
        rows.push(field(Field::Ep(r), &format!("#{}", ep.turn_id), format!("{}{}", ep.summary, if ep.flags & 2 != 0 { "  <ep:>" } else { "" })));
    }

    rows.push(header(&mut n, format!("TOOLS {}", m.tools.len())));
    for (i, (k, v)) in m.tools.iter().enumerate() {
        rows.push(field(Field::Tool(i), k, v.clone()));
    }
    rows.push(info(RowKind::Dim, "sim: chat_memory.c does not execute".into()));
    rows.push(info(RowKind::Dim, "<tool:> yet; N64 prints it verbatim".into()));

    rows.push(header(&mut n, "SESSION".into()));
    let beyond = seq_len.map(|s| cfg.ctx_cap > s).unwrap_or(false);
    rows.push(field(Field::CtxCap, "ctx cap", format!("{}{}", cfg.ctx_cap, if beyond { "  > seq_len" } else { "" })));
    if beyond {
        rows.push(info(RowKind::Warn, format!("beyond seq_len {}, not runnable on N64", seq_len.unwrap_or(0))));
    }
    rows.push(field(Field::KvMode, "kv mode", cfg.kv_mode.label().into()));
    rows.push(field(Field::History, "history", cfg.history.label()));
    let budget = cfg.reply_budget();
    rows.push(field(Field::ReplyCap, "reply cap", if budget == cfg.reply_cap { format!("{}", cfg.reply_cap) } else { format!("{} (budget {budget})", cfg.reply_cap) }));
    rows.push(field(Field::StopMode, "stop on", cfg.stop.label().into()));
    rows.push(field(Field::Card, "card", cfg.card.label().into()));
    rows.push(field(Field::Episodes, "|E: recall", on_off(cfg.episodes)));
    rows.push(field(Field::Heuristics, "path A", format!("{} (user heuristics)", on_off(cfg.heuristics))));
    rows.push(field(Field::TagExec, "path B", format!("{} (model tags)", on_off(cfg.exec_tags))));
    rows.push(field(Field::ToolSim, "tool sim", on_off(cfg.sim_tools)));
    rows.push(field(Field::AutoEpisode, "auto ep", on_off(cfg.auto_episode)));
    rows.push(field(Field::SeedMode, "seed mode", if random { "random every turn".into() } else { "fixed".into() }));
    rows.push(field(Field::Seed, "seed", if random { format!("{seed} (last used)") } else { seed.to_string() }));
    rows.push(field(Field::Prefill, "prefill", if cfg.prefill.is_empty() { "—".into() } else { cfg.prefill.clone() }));
    rows.push(field(Field::System, "system", if cfg.system.is_empty() { "— (card alone)".into() } else { cfg.system.clone() }));
    rows.push(field(Field::RawView, "raw view", on_off(c.raw_view)));
    rows.push(field(Field::NewBoot, "new boot", format!("boot {} → {}", m.current_boot, m.current_boot.wrapping_add(1))));
    rows.push(field(Field::ClearMemory, "clear mem", "wipe the agent memory".into()));
    rows.push(info(RowKind::Info, format!("flags {flag_count} in the ledger · here {flag_good} good, {flag_bad} bad")));
    rows.push(field(Field::FlagLedger, "flag dir", flag_dir));

    rows.push(header(&mut n, "TOKENS  id text  prompt/emitted".into()));
    for id in 0..N_SPECIALS.min(tok.vocab_size()) {
        let text = String::from_utf8_lossy(&tok.pieces[id].text).into_owned();
        let (p, e) = (conv.in_prompt[id], conv.emitted[id]);
        let kind = if p > 0 || e > 0 { RowKind::Info } else { RowKind::Dim };
        rows.push(info(kind, format!("{id:>2} {:<14} {p:>4} / {e}", text)));
    }

    rows.push(header(&mut n, "NOT SIMULATED".into()));
    rows.push(info(RowKind::Dim, "chat_mood.c keyword valence drift".into()));
    rows.push(info(RowKind::Dim, "Cart-LoRA (LNLR) routing".into()));

    rows.push(header(&mut n, "LOG".into()));
    if conv.log.is_empty() {
        rows.push(info(RowKind::Dim, "nothing yet".into()));
    }
    for l in conv.log.iter().rev().take(40).rev() {
        rows.push(info(RowKind::Info, l.clone()));
    }
    arrange(rows, &c.collapsed, c.session_top)
}

// ---- rendering ---------------------------------------------------------------------------

/// Reply text with `<…>` tags in amber and `<|…|>` control tokens in crimson.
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
                        out.push((raw[plain..i].to_string(), st(IVORY)));
                    }
                    let tag = &raw[i..close];
                    out.push((tag.to_string(), if tag.starts_with("<|") { bold(CRIMSON) } else { st(AMBER) }));
                    i = close;
                    plain = close;
                    continue;
                }
            }
        }
        i += 1;
    }
    if plain < b.len() {
        out.push((raw[plain..].to_string(), st(IVORY)));
    }
}

fn transcript_lines(app: &App, width: usize) -> Vec<Line<'static>> {
    let c = &app.chat;
    let conv = &c.conv;
    let mut segs: Vec<(String, Style)> = Vec::new();
    if conv.turns.is_empty() {
        segs.push((
            "Multi-turn Lain-at-NAVI chat.\n\nEvery turn is composed as  <|sys|>[card]<|end|> <|user|>…<|end|> <|lain|>…  with the agent-memory card built from the STATE sidebar. User turns run the heuristic extractor (\"my name is …\", \"i like …\", \"remember that …\"); Lain's replies run the tag parser (<mood:…> <mem:…> <rel:…> <ep:…> <tool:…>).\n\nPhase 1 models are pretrained only and will not emit the tags. To test the protocol, type Lain's reply yourself and press Ctrl-Y, for example:\n  <mood:blush>h-hi...<mem:name=Kirt><rel:aff=+5>\n\nTab opens the sidebar: edit identity, bond, memories, context cap (512 … 16384), KV mode, card, stop tokens.".into(),
            st(IVORY_DIM),
        ));
        return wrap_words(&segs, width);
    }
    let blink = (app.started.elapsed().as_millis() / 400) % 2 == 0;
    let offer = app.flag_offer_live();
    for (i, t) in conv.turns.iter().enumerate() {
        segs.push(("you ▸ ".into(), bold(BLUE)));
        raw_segs(&t.user, &mut segs);
        segs.push(("\n".into(), st(IVORY)));
        if let Some(n) = &t.notice {
            segs.push(("sys ▸ ".into(), bold(AMBER)));
            segs.push((format!("{n}\n\n"), st(AMBER)));
            continue;
        }
        segs.push(("lain ▸ ".into(), bold(CRIMSON)));
        if let Some(m) = t.mood {
            segs.push((format!("[{}] ", MOODS[m.min(MOODS.len() - 1)]), st(AMBER)));
        }
        if c.raw_view {
            raw_segs(&t.raw, &mut segs);
        } else {
            segs.push((t.visible.clone(), st(IVORY)));
        }
        if t.open {
            segs.push((if blink { "▌".into() } else { " ".into() }, st(CRIMSON)));
            segs.push(("\n".into(), st(IVORY)));
            continue;
        }
        segs.push(("\n".into(), st(IVORY)));
        let s = &t.stats;
        let mut line = if t.stop == Some(Stop::Scripted) {
            format!("  scripted reply (nothing generated; the prompt would be {} tokens)", s.prompt_tokens)
        } else {
            format!("  {} prompt = {} reused + {} fed · {} gen", s.prompt_tokens, s.reused, s.fed, s.generated)
        };
        if s.shifts > 0 {
            line.push_str(&format!(" · {} rolls", s.shifts));
        }
        if s.gen_seconds > 0.0 {
            line.push_str(&format!(" · {:.0} tok/s", s.gen_tps()));
        }
        if let Some(stop) = t.stop.filter(|s| *s != Stop::Scripted) {
            line.push_str(&format!(" · seed {} · {}", s.seed, stop.label(&app.tok)));
        }
        if s.generated > 0 && t.stop != Some(Stop::Scripted) {
            line.push_str(&format!(" · lp {:.2} H {:.2}", s.mean_logprob(), s.mean_entropy()));
        }
        if t.turns_dropped > 0 {
            line.push_str(&format!(" · {}/{} turns in ctx", t.turns_in_context, t.turns_in_context + t.turns_dropped));
        }
        if let Some((kept, cut)) = t.folded {
            line.push_str(&format!(" · fold {STREAM_SINK_TOKENS}+{kept}, cut {cut}"));
        }
        if t.tags > 0 {
            line.push_str(&format!(" · {} tags", t.tags));
        }
        if t.role_tokens > 0 {
            line.push_str(&format!(" · {} role tokens!", t.role_tokens));
        }
        // the flag markers lead the stats line, so a click finds them wherever it wraps
        let mark = app.flag.marks.get(&turn_key(t)).copied();
        segs.push(("  ".into(), st(IVORY_DIM)));
        segs.push((MARK_GOOD.into(), marker_style((mark == Some(Mark::Good)).then_some(BLUE))));
        segs.push((" ".into(), st(IVORY_DIM)));
        segs.push((MARK_BAD.into(), marker_style(matches!(mark, Some(Mark::Bad) | Some(Mark::Pair)).then_some(CRIMSON))));
        segs.push((format!(" {}", line.trim_start()), st(IVORY_DIM)));
        if let Some(m) = mark {
            segs.push((format!(" · {}", m.text()), bold(AMBER)));
        }
        if offer && i + 1 == conv.turns.len() {
            segs.push(("\n  ".into(), st(IVORY_DIM)));
            segs.push((MARK_OFFER.into(), marker_style(Some(AMBER))));
            segs.push((" the reply you replaced = rejected, yours = chosen".into(), st(AMBER)));
        }
        segs.push(("\n\n".into(), st(IVORY_DIM)));
    }
    wrap_words(&segs, width)
}

fn context_lines(app: &App, width: usize) -> Vec<Line<'static>> {
    let conv = &app.chat.conv;
    let mut segs: Vec<(String, Style)> = Vec::new();
    if conv.last_prompt.is_empty() {
        segs.push(("No prompt composed yet.".into(), st(IVORY_DIM)));
        return wrap(&segs, width);
    }
    segs.push((
        format!("{} tokens as fed (underlined: the {STREAM_SINK_TOKENS} sink positions the stream mode pins)\n\n", conv.last_prompt.len()),
        st(IVORY_DIM),
    ));
    let mut utf8 = Utf8Stream::default();
    for (i, &id) in conv.last_prompt.iter().enumerate() {
        let special = app.tok.is_special(id);
        let text = if special { format!("{}{}", utf8.flush(), String::from_utf8_lossy(&app.tok.pieces[id as usize].text)) } else { utf8.push(app.tok.decode_token(None, id)) };
        let mut style = if app.tok.is_control(id) { bold(CRIMSON) } else if special { st(AMBER) } else { st(IVORY) };
        if i < STREAM_SINK_TOKENS {
            style = style.add_modifier(Modifier::UNDERLINED);
        }
        segs.push((text, style));
    }
    wrap(&segs, width)
}

fn draw_transcript(f: &mut Frame, app: &App, area: Rect) {
    let c = &app.chat;
    let busy = app.chat_busy();
    let mut title = vec![sp(" ", st(IVORY))];
    if c.ctx_view {
        title.push(sp("CONTEXT ", bold(AMBER)));
        title.push(sp("last prompt · x returns ", st(IVORY_DIM)));
    } else {
        title.push(sp("CHAT ", bold(AMBER)));
        match app.selected() {
            Some(e) => {
                let k = app.eff_k(e).map(|k| format!(" · k={k}")).unwrap_or_default();
                title.push(sp(format!("{} · {}{k} ", e.display_name, app.quant().label()), st(BLUE)));
            }
            None => title.push(sp("no model ", st(CRIMSON))),
        }
        if c.raw_view {
            title.push(sp("raw ", st(AMBER)));
        }
    }
    let block = panel(title, busy);
    let inner = block.inner(area);
    f.render_widget(block, area);
    if inner.height < 2 {
        return;
    }
    let [text_area, foot] = Layout::vertical([Constraint::Min(1), Constraint::Length(1)]).areas(inner);
    let lines = if c.ctx_view { context_lines(app, text_area.width as usize) } else { transcript_lines(app, text_area.width as usize) };
    let h = text_area.height as usize;
    let total_lines = lines.len();
    let max_back = total_lines.saturating_sub(h);
    let back = c.scroll_back.min(max_back);
    let start = total_lines.saturating_sub(h + back);
    app.regions.borrow_mut().scroll(text_area, Scroll::ChatTranscript(max_back));
    if !c.ctx_view {
        super::flag_view::register_transcript_markers(app, &lines, start, text_area);
    }
    f.render_widget(Paragraph::new(lines.into_iter().skip(start).take(h).collect::<Vec<Line>>()), text_area);
    super::ui::scrollbar(f, app, area.x + area.width - 1, text_area.y, text_area.height, total_lines, h, start, Scroll::ChatTranscript(max_back));

    // when the pane is narrow the footer keeps progress first, then the scroll mark, the
    // N64 rate, and the settings summary last
    let mut segs: Vec<(u8, Vec<Span<'static>>)> = Vec::new();
    if let Some((done, total, reused)) = c.prime {
        segs.push((0, vec![sp(format!("priming {done}/{total} (reused {reused}) "), bold(AMBER))]));
    } else if busy {
        segs.push((0, vec![sp(format!("{:.0} tok/s Mac ", c.mac_tps), bold(BLUE))]));
        if !c.pending.is_empty() {
            segs.push((1, vec![sp(format!("· {} queued ", c.pending.len()), st(AMBER))]));
        }
    }
    if let Some(tps) = app.selected().and_then(|e| e.n64_tps) {
        segs.push((3, vec![sp(format!("N64 {tps:.1} tok/s "), st(if app.n64_pace { AMBER } else { IVORY_DIM }))]));
    }
    let cfg = &c.conv.cfg;
    segs.push((4, vec![sp(format!("· ctx {} · kv {} · card {}", cfg.ctx_cap, cfg.kv_mode.label(), cfg.card.label()), st(IVORY_DIM))]));
    segs.push((5, vec![sp(format!(" · {} turns", c.conv.turns.len()), st(IVORY_DIM))]));
    if back > 0 {
        segs.push((2, vec![sp(format!(" · ↑{back}"), st(CRIMSON))]));
    }
    f.render_widget(Paragraph::new(Line::from(super::ui::fit_segments(segs, foot.width as usize))), foot);
}

fn draw_side(f: &mut Frame, app: &mut App, area: Rect) {
    let rows = side_rows(app);
    let focused = matches!(app.focus, Focus::Side | Focus::SideEdit);
    let block = panel(vec![sp(" STATE ", bold(AMBER)), sp(if focused { "editing " } else { "Tab to edit " }, st(IVORY_DIM))], focused);
    let inner = block.inner(area);
    f.render_widget(block, area);
    let h = inner.height as usize;
    let w = inner.width as usize;
    if h == 0 || w < 12 {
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
    {
        let mut reg = app.regions.borrow_mut();
        reg.scroll(inner, Scroll::ChatSide(max_scroll));
        for (line, i) in (scroll..n.min(scroll + h)).enumerate() {
            reg.hit(Rect { x: inner.x, y: inner.y + line as u16, width: inner.width, height: 1 }, Hit::SideRow(i));
        }
    }
    let label_w = 10usize;
    let mut lines: Vec<Line> = Vec::with_capacity(h);
    let mut cursor: Option<(u16, u16)> = None;
    for (i, r) in rows.iter().enumerate().skip(scroll).take(h) {
        let selected = focused && i == sel;
        let mark = sp(if selected { "▸ " } else { "  " }, bold(CRIMSON));
        let line = match r.kind {
            RowKind::Header => {
                let text = format!("{} ", r.label);
                let pad = w.saturating_sub(2 + text.chars().count());
                Line::from(vec![mark, sp(text, bold(AMBER)), sp("─".repeat(pad), st(CRIMSON_DIM))])
            }
            RowKind::Field => {
                let editing = app.focus == Focus::SideEdit && app.chat.editing.is_some() && app.chat.editing == r.field;
                let vw = w.saturating_sub(2 + label_w + 1);
                if editing {
                    // show the tail of the edit buffer so the cursor stays visible
                    let text = &app.chat.edit.text;
                    let before: String = text[..app.chat.edit.cursor].replace('\n', "⏎");
                    let chars: Vec<char> = before.chars().collect();
                    let skip = chars.len().saturating_sub(vw.saturating_sub(1));
                    let shown: String = chars[skip..].iter().collect::<String>() + &text[app.chat.edit.cursor..].replace('\n', "⏎");
                    cursor = Some((inner.x + (2 + label_w + 1 + chars.len() - skip).min(w.saturating_sub(1)) as u16, inner.y + (i - scroll) as u16));
                    Line::from(vec![mark, sp(fit(&r.label, label_w), bold(AMBER)), sp(" ", st(IVORY)), sp(fit(&shown, vw), Style::default().fg(BG).bg(IVORY))])
                } else {
                    Line::from(vec![
                        mark,
                        sp(fit(&r.label, label_w), st(if selected { AMBER } else { IVORY_DIM })),
                        sp(" ", st(IVORY)),
                        sp(fit(&r.value, vw), if selected { bold(IVORY) } else { st(IVORY) }),
                    ])
                }
            }
            RowKind::Info | RowKind::Dim | RowKind::Warn => {
                let color = match r.kind {
                    RowKind::Dim => IVORY_DIM,
                    RowKind::Warn => CRIMSON,
                    _ => BLUE,
                };
                Line::from(vec![mark, sp(fit(&r.value, w.saturating_sub(2)), st(color))])
            }
        };
        lines.push(line);
    }
    f.render_widget(Paragraph::new(lines), inner);
    super::ui::scrollbar(f, app, area.x + area.width - 1, inner.y, inner.height, n, h, scroll, Scroll::ChatSide(max_scroll));
    if let Some(pos) = cursor {
        f.set_cursor_position(pos);
    }
}

fn draw_palette(f: &mut Frame, app: &App, area: Rect) {
    let items = palette_items(app);
    let w = 44u16.min(area.width.saturating_sub(4));
    let h = 24u16.min(area.height.saturating_sub(2));
    let rect = Rect { x: area.x + (area.width - w) / 2, y: area.y + (area.height - h) / 2, width: w, height: h };
    f.render_widget(Clear, rect);
    let block = panel(vec![sp(" LAIN TOKEN SET ", bold(AMBER)), sp("Enter or click inserts ", st(IVORY_DIM))], true);
    let inner = block.inner(rect);
    f.render_widget(block, rect);
    let rows = inner.height as usize;
    let sel = app.chat.palette_sel.min(items.len().saturating_sub(1));
    let first = if sel >= rows { sel + 1 - rows } else { 0 };
    {
        let mut reg = app.regions.borrow_mut();
        reg.hit(f.area(), Hit::Backdrop(Overlay::Palette));
        reg.hit(rect, Hit::OverlayBody(Overlay::Palette));
        reg.scroll(f.area(), Scroll::Palette);
        for (line, i) in (first..items.len().min(first + rows)).enumerate() {
            reg.hit(Rect { x: inner.x, y: inner.y + line as u16, width: inner.width, height: 1 }, Hit::PaletteItem(i));
        }
    }
    let lines: Vec<Line> = items
        .iter()
        .enumerate()
        .skip(first)
        .take(rows)
        .map(|(i, (label, _))| {
            let special = i < N_SPECIALS;
            let style = if i == sel { Style::default().fg(BG).bg(AMBER) } else { st(if special { IVORY } else { BLUE_DIM }) };
            Line::from(sp(fit(&format!(" {label}"), inner.width as usize), style))
        })
        .collect();
    f.render_widget(Paragraph::new(lines), inner);
    super::ui::scrollbar(f, app, rect.x + rect.width - 1, inner.y, inner.height, items.len(), rows, first, Scroll::Palette);
}

pub fn draw(f: &mut Frame, app: &mut App, area: Rect) {
    let side_w: u16 = if area.width >= 120 { 48 } else { 40 };
    let [left, side] = Layout::horizontal([Constraint::Min(30), Constraint::Length(side_w)]).areas(area);
    let [transcript, input] = Layout::vertical([Constraint::Min(5), Constraint::Length(3)]).areas(left);
    draw_transcript(f, app, transcript);
    draw_side(f, app, side);
    let label = vec![sp(" MESSAGE ", bold(AMBER)), sp("Enter send · Ctrl-Y as Lain · Ctrl-T tokens ", st(AMBER_DIM))];
    // the sidebar editor owns the cursor while it is open
    let focused = app.focus == Focus::Prompt;
    let skipped = draw_input(f, label, &app.chat.input, focused, input, "click or press i to type a message");
    app.regions.borrow_mut().hit(input, Hit::Input { which: InputBox::ChatMsg, x0: input.x + 1, skipped });
    if app.focus == Focus::Palette {
        draw_palette(f, app, area);
    }
}
