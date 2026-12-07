//! Flagging from the TUI: one key (or a click) marks the last chat reply, a playground
//! generation or an arena winner, and a dialog covers scope, tags, note, rating and a
//! corrected reply. Everything goes to one ledger (`lain_eval::flag`), `<root>/flags` unless
//! changed in the dialog or the chat sidebar.

use super::mouse::{Hit, Overlay};
use super::ui::{bold, fit, panel, sp, st, AMBER, BG, BLUE, CRIMSON, IVORY, IVORY_DIM};
use super::{App, Focus, LineEdit, View};
use crossterm::event::{KeyCode, KeyEvent, KeyModifiers};
use lain_eval::chat::Turn;
use lain_eval::flag::export::{self, ExportSpec};
use lain_eval::flag::{self, ArenaFlagRequest, ChatFlagRequest, FlagReceipt, FlagRecord, GenerationFlagRequest, GenerationInput, GenerationRecord, Label, Ledger, Scope, Verdict};
use lain_eval::gen::{GenParams, StopReason};
use lain_eval::registry;
use lain_eval::sample::TokenStat;
use ratatui::layout::Rect;
use ratatui::style::{Modifier, Style};
use ratatui::text::{Line, Span};
use ratatui::widgets::{Clear, Paragraph};
use ratatui::Frame;
use std::collections::HashMap;
use std::hash::{Hash, Hasher};
use std::path::{Path, PathBuf};

/// How a pane's generation was run: what a flag record needs beyond the tokens.
#[derive(Debug, Clone)]
pub struct PaneRun {
    pub quant: String,
    pub top_k: Option<usize>,
    pub temperature: f32,
    pub top_p: f32,
    pub max_new: usize,
    pub seed: u64,
    /// `q` / `k` changed the setting while the output was streaming.
    pub retuned: bool,
}

/// What a turn of the transcript was flagged as.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Mark {
    Good,
    Bad,
    /// Replaced with Ctrl-Y and recorded as a pair (original rejected, replacement chosen).
    Pair,
}

impl Mark {
    pub fn text(self) -> &'static str {
        match self {
            Mark::Good => "flagged good",
            Mark::Bad => "flagged bad",
            Mark::Pair => "pair recorded",
        }
    }
}

/// Identifies a turn by its content, so a mark follows the turn through undo and reload.
pub fn turn_key(t: &Turn) -> u64 {
    let mut h = std::collections::hash_map::DefaultHasher::new();
    (t.stats.prompt_tokens, t.stats.seed, &t.user, &t.raw).hash(&mut h);
    h.finish()
}

pub const R_SCOPE: usize = 0;
pub const R_TURN: usize = 1;
pub const R_LABEL: usize = 2;
pub const R_TAGS: usize = 3;
pub const R_NOTE: usize = 4;
pub const R_RATING: usize = 5;
pub const R_CORRECTED: usize = 6;
pub const R_LEDGER: usize = 7;
pub const R_SAVE: usize = 8;
pub const R_EXPORT: usize = 9;
pub const R_CANCEL: usize = 10;
const ROWS: usize = 11;

/// The flag dialog of the chat view.
pub struct Dialog {
    pub sel: usize,
    pub scope: Scope,
    /// `reply` scope: the turn (index in the log).
    pub turn: usize,
    pub label: Label,
    /// 0: none; else 1..=5.
    pub rating: u8,
    pub tags: LineEdit,
    pub note: LineEdit,
    pub corrected: LineEdit,
    pub ledger: LineEdit,
    /// The selected text row is being typed into.
    pub editing: bool,
}

pub struct FlagUi {
    /// The ledger directory.
    pub dir: PathBuf,
    /// Records in the ledger.
    pub count: usize,
    pub marks: HashMap<u64, Mark>,
    pub dialog: Option<Dialog>,
    /// After Ctrl-Y replaced a reply: the record that pairs the original (rejected) with
    /// the replacement (chosen), and the key of the replacement turn. Written only on F3.
    pub offer: Option<(u64, Box<FlagRecord>)>,
}

impl FlagUi {
    pub fn new(root: &Path) -> Self {
        let dir = if cfg!(test) {
            // tests never write under the models root
            static N: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
            std::env::temp_dir().join(format!("lain-eval-tui-flags-{}-{}", std::process::id(), N.fetch_add(1, std::sync::atomic::Ordering::Relaxed)))
        } else {
            flag::default_dir(root)
        };
        let count = Ledger::at(&dir).count();
        Self { dir, count, marks: HashMap::new(), dialog: None, offer: None }
    }
}

fn is_text_row(i: usize) -> bool {
    matches!(i, R_TAGS | R_NOTE | R_CORRECTED | R_LEDGER)
}

fn text_of(e: &LineEdit) -> Option<String> {
    Some(e.text.trim().to_string()).filter(|s| !s.is_empty())
}

impl App {
    fn flag_tok_path(&self) -> PathBuf {
        self.root.join("tokenizers").join("lain16k.tok")
    }

    fn flag_model(&self, id: &str) -> flag::ModelRef {
        match self.entry(id) {
            Some(e) => flag::model_ref(&e.id, &e.dir, &self.flag_tok_path()),
            None => flag::ModelRef { id: id.to_string(), ..Default::default() },
        }
    }

    /// Puts the weights and tokenizer hashes on the chat turns that lack them (hashing is
    /// left until something is flagged; the result is cached for the process).
    fn flag_fill_hashes(&mut self) {
        let ids: Vec<String> = self.chat.conv.turns.iter().filter_map(|t| t.capture.run.as_ref()).filter(|r| r.weights_sha256.is_none()).map(|r| r.model_id.clone()).collect();
        let mut refs: HashMap<String, flag::ModelRef> = HashMap::new();
        for id in ids {
            if !refs.contains_key(&id) {
                let m = self.flag_model(&id);
                refs.insert(id, m);
            }
        }
        for t in self.chat.conv.turns.iter_mut() {
            if let Some(r) = t.capture.run.as_mut() {
                if let Some(m) = refs.get(&r.model_id) {
                    r.weights_sha256 = r.weights_sha256.take().or_else(|| m.weights_sha256.clone());
                    r.tokenizer_sha256 = r.tokenizer_sha256.take().or_else(|| m.tokenizer_sha256.clone());
                }
            }
        }
    }

    fn flag_written(&mut self, what: &str, r: &FlagReceipt) {
        self.flag.count = r.records;
        self.status = format!("{what} → {} ({} flag{})", r.ledger.display(), r.records, if r.records == 1 { "" } else { "s" });
    }

    /// Points the ledger somewhere else (`~/` expands).
    pub(super) fn flag_set_dir(&mut self, text: &str) {
        let text = text.trim();
        if text.is_empty() {
            self.status = "the flag ledger needs a directory".into();
            return;
        }
        self.flag.dir = registry::expand_home(text);
        self.flag.count = Ledger::at(&self.flag.dir).count();
        self.status = format!("flag ledger: {} ({} flags)", self.flag.dir.display(), self.flag.count);
    }

    /// Flags part of the chat and appends the record. True when it was written.
    pub(super) fn flag_chat(&mut self, scope: Scope, turn: Option<usize>, verdict: Verdict) -> bool {
        if self.chat_busy() {
            self.status = "a reply is still being generated: stop it or wait before flagging".into();
            return false;
        }
        self.flag_fill_hashes();
        let label = verdict.label;
        let req = ChatFlagRequest { scope, turn, verdict, source: "tui".into(), model: None };
        let rec = match flag::flag_chat(&self.chat.conv, &self.tok, &req) {
            Ok(r) => r,
            Err(e) => {
                self.status = e;
                return false;
            }
        };
        match flag::record_to(&self.flag.dir, &rec) {
            Ok(receipt) => {
                let mark = if label == Label::Good { Mark::Good } else { Mark::Bad };
                for t in &rec.turns {
                    if let Some(turn) = self.chat.conv.turns.get(t.index).filter(|x| x.notice.is_none()) {
                        self.flag.marks.insert(turn_key(turn), mark);
                    }
                }
                let n = rec.turns.len();
                self.flag_written(&format!("flagged {} ({}, {n} turn{})", label.label(), scope.label(), if n == 1 { "" } else { "s" }), &receipt);
                true
            }
            Err(e) => {
                self.status = format!("flag not written: {e}");
                false
            }
        }
    }

    /// The record of what pane `i` generated.
    fn pane_generation(&self, i: usize) -> Result<GenerationRecord, String> {
        let pane = self.panes.get(i).filter(|p| p.active).ok_or_else(|| "nothing has been generated yet".to_string())?;
        let reason = match pane.done {
            Some(r) if !pane.pending() => r,
            _ => return Err("the generation is still running: wait for it or stop it first".into()),
        };
        let run = pane.run.as_ref().ok_or_else(|| "this output has no run settings".to_string())?;
        let stats: Vec<TokenStat> = pane.toks.iter().filter(|t| !t.marker).map(|t| t.stat).collect();
        let stop_ids = GenParams::default_stop();
        let stop = match reason {
            StopReason::StopToken => stats.last().filter(|s| stop_ids.contains(&s.id)).map(|s| format!("token:{}", s.id)).unwrap_or_else(|| "stop_token".into()),
            StopReason::MaxTokens => "max_tokens".into(),
            StopReason::ContextFull => "context_full".into(),
            StopReason::Cancelled => "cancelled".into(),
        };
        Ok(flag::generation_record(
            &self.tok,
            &GenerationInput {
                model: self.flag_model(&pane.model_id),
                // the playground and the arena run base models only: the TUI has no way to
                // attach an adapter (docs/lora.md), so there is none to record
                adapter: None,
                quant: &run.quant,
                top_k: run.top_k,
                temperature: run.temperature,
                top_p: run.top_p,
                max_new: run.max_new,
                seed: run.seed,
                prompt_ids: &pane.prompt,
                tokens: &stats,
                stop_ids: &stop_ids,
                stop: Some(stop),
                tok_per_s: pane.mac_tps,
            },
        ))
    }

    /// Flags the playground's generation.
    pub(super) fn flag_pane(&mut self, label: Label) {
        let generation = match self.pane_generation(0) {
            Ok(g) => g,
            Err(e) => {
                self.status = e;
                return;
            }
        };
        let mut verdict = Verdict::new(label);
        if self.panes[0].run.as_ref().map(|r| r.retuned).unwrap_or(false) {
            // quant or top-k changed mid-stream: the token statistics are from both settings
            verdict.tags.push("live_retune".into());
        }
        match flag::flag_generation_to(&self.flag.dir, &GenerationFlagRequest { generation, verdict, source: "tui".into() }) {
            Ok(receipt) => {
                self.panes[0].flagged = Some(label.label());
                self.flag_written(&format!("generation flagged {}", label.label()), &receipt);
            }
            Err(e) => self.status = format!("flag not written: {e}"),
        }
    }

    /// The arena: slot `winner` is preferred over every other slot of the last run.
    pub(super) fn arena_pick(&mut self, winner: usize) {
        let n = self.arena_run;
        if n < 2 {
            self.status = "run the arena first: a winner needs at least two outputs".into();
            return;
        }
        if winner >= n {
            self.status = "that slot was not part of the last run".into();
            return;
        }
        let mut slots = Vec::with_capacity(n);
        for i in 0..n {
            match self.pane_generation(i) {
                Ok(g) => slots.push(g),
                Err(e) => {
                    self.status = e;
                    return;
                }
            }
        }
        match flag::flag_arena_to(&self.flag.dir, &ArenaFlagRequest { slots, winner, tags: Vec::new(), note: None, source: "tui".into() }) {
            Ok(receipt) => {
                for (i, p) in self.panes.iter_mut().enumerate().take(n) {
                    p.flagged = (i == winner).then_some("winner");
                }
                self.arena_focus = winner.min(self.arena.len().saturating_sub(1));
                self.flag_written(&format!("slot {} wins: {} preference{}", super::arena::slot_label(winner), n - 1, if n == 2 { "" } else { "s" }), &receipt);
            }
            Err(e) => self.status = format!("flag not written: {e}"),
        }
    }

    /// F5 / F6: the thing the current view shows, good or bad.
    pub(super) fn flag_quick(&mut self, label: Label) {
        match self.view {
            View::Chat => {
                self.flag_chat(Scope::Reply, None, Verdict::new(label));
            }
            View::Playground => self.flag_pane(label),
            View::Arena if label == Label::Good => self.arena_pick(self.arena_focus),
            View::Arena => self.status = "arena: F5 (or w, or [win] on a pane) makes the focused slot the winner".into(),
            View::Eval => self.status = "nothing to flag in the eval view".into(),
            View::Lab => self.status = "nothing to flag in the lab view".into(),
        }
    }

    /// Writes every training file from the ledger into `<ledger>/export`.
    pub(super) fn flag_export(&mut self) {
        let out = self.flag.dir.join("export");
        if Ledger::at(&self.flag.dir).count() == 0 {
            self.status = format!("no flags in {} yet", self.flag.dir.display());
            return;
        }
        match export::export(&ExportSpec { ledger_dir: self.flag.dir.clone(), out_dir: out.clone(), reward_temperature: None }) {
            Ok(r) => {
                let skipped: usize = r.skipped.values().sum();
                self.status = format!("exported {} pairs · {} rejected · {} weighted · {} sft · {} sessions ({} skipped, see export.json) → {}", r.pairs, r.rejected, r.weighted, r.sft, r.sessions, skipped, out.display());
            }
            Err(e) => self.status = format!("export failed: {e}"),
        }
    }

    /// Before Ctrl-Y replaces the last reply: the record that would pair the original
    /// (rejected) with `replacement` (chosen). `None` when there is no reply to replace.
    pub(super) fn flag_offer_prepare(&mut self, replacement: &str) -> Option<FlagRecord> {
        let last = self.chat.conv.turns.last()?;
        if last.open || last.notice.is_some() || last.raw.trim().is_empty() || last.raw.trim() == replacement.trim() {
            return None;
        }
        self.flag_fill_hashes();
        let verdict = Verdict { corrected_reply: Some(replacement.to_string()), ..Verdict::new(Label::Bad) };
        flag::flag_chat(&self.chat.conv, &self.tok, &ChatFlagRequest { scope: Scope::Reply, turn: None, verdict, source: "tui".into(), model: None }).ok()
    }

    /// The offer that belongs to the current last turn, if it is still there.
    pub fn flag_offer_live(&self) -> bool {
        match (&self.flag.offer, self.chat.conv.turns.last()) {
            (Some((key, _)), Some(t)) => !t.open && turn_key(t) == *key,
            _ => false,
        }
    }

    /// F3: writes the pair offered after Ctrl-Y.
    pub(super) fn flag_offer_accept(&mut self) {
        if !self.flag_offer_live() {
            self.flag.offer = None;
            self.status = "no replaced reply to record: Ctrl-Y replaces the last reply with your text, then F3 records the pair".into();
            return;
        }
        let Some((key, rec)) = self.flag.offer.take() else { return };
        match flag::record_to(&self.flag.dir, &rec) {
            Ok(receipt) => {
                self.flag.marks.insert(key, Mark::Pair);
                self.flag_written("pair recorded (original = rejected, your reply = chosen)", &receipt);
            }
            Err(e) => self.status = format!("flag not written: {e}"),
        }
    }

    /// Turns that can be flagged, by index in the log.
    fn flaggable_turns(&self) -> Vec<usize> {
        self.chat.conv.turns.iter().enumerate().filter(|(_, t)| t.notice.is_none() && !t.open).map(|(i, _)| i).collect()
    }

    pub(super) fn flag_open_dialog(&mut self) {
        if self.chat_busy() {
            self.status = "a reply is still being generated: stop it or wait before flagging".into();
            return;
        }
        let Some(&last) = self.flaggable_turns().last() else {
            self.status = "nothing to flag yet: the conversation has no reply".into();
            return;
        };
        let mut ledger = LineEdit::default();
        ledger.set(&self.flag.dir.display().to_string());
        self.flag.dialog = Some(Dialog { sel: R_SCOPE, scope: Scope::Reply, turn: last, label: Label::Bad, rating: 0, tags: LineEdit::default(), note: LineEdit::default(), corrected: LineEdit::default(), ledger, editing: false });
    }

    fn flag_dialog_adjust(&mut self, row: usize, d: i32) {
        let turns = self.flaggable_turns();
        let Some(dlg) = self.flag.dialog.as_mut() else { return };
        match row {
            R_SCOPE => {
                let i = Scope::ALL.iter().position(|s| *s == dlg.scope).unwrap_or(0) as i32;
                dlg.scope = Scope::ALL[(i + d).rem_euclid(Scope::ALL.len() as i32) as usize];
            }
            R_TURN => {
                if !turns.is_empty() {
                    let i = turns.iter().position(|t| *t == dlg.turn).unwrap_or(turns.len() - 1) as i32;
                    dlg.turn = turns[(i + d).clamp(0, turns.len() as i32 - 1) as usize];
                }
            }
            R_LABEL => dlg.label = if dlg.label == Label::Good { Label::Bad } else { Label::Good },
            R_RATING => dlg.rating = (dlg.rating as i32 + d).rem_euclid(6) as u8,
            _ => {}
        }
    }

    fn flag_dialog_save(&mut self) {
        let Some(d) = self.flag.dialog.as_ref() else { return };
        let verdict = Verdict {
            label: d.label,
            tags: flag::parse_tags(&d.tags.text),
            note: text_of(&d.note),
            rating: (d.rating > 0).then_some(d.rating as f64),
            corrected_reply: text_of(&d.corrected),
        };
        let (scope, turn) = (d.scope, (d.scope == Scope::Reply).then_some(d.turn));
        if self.flag_chat(scope, turn, verdict) {
            self.flag.dialog = None;
        }
    }

    /// Enter (or a click) on a row of the dialog.
    pub(super) fn flag_dialog_activate(&mut self, row: usize, d: i32) {
        let Some(dlg) = self.flag.dialog.as_mut() else { return };
        // leaving the ledger row applies it
        let apply_ledger = dlg.editing && dlg.sel == R_LEDGER;
        dlg.editing = false;
        dlg.sel = row.min(ROWS - 1);
        if apply_ledger {
            let text = dlg.ledger.text.clone();
            self.flag_set_dir(&text);
        }
        match row {
            R_SAVE => self.flag_dialog_save(),
            R_EXPORT => self.flag_export(),
            R_CANCEL => self.flag.dialog = None,
            r if is_text_row(r) => {
                if let Some(dlg) = self.flag.dialog.as_mut() {
                    dlg.editing = true;
                }
            }
            r => self.flag_dialog_adjust(r, d),
        }
    }

    /// Keys while the flag dialog is open. True when the key was consumed.
    pub(super) fn flag_dialog_key(&mut self, k: &KeyEvent) -> bool {
        let Some(dlg) = self.flag.dialog.as_mut() else { return false };
        let ctrl = k.modifiers.contains(KeyModifiers::CONTROL);
        if ctrl && k.code == KeyCode::Char('s') {
            self.flag_dialog_save();
            return true;
        }
        if dlg.editing {
            match k.code {
                KeyCode::Enter | KeyCode::Esc | KeyCode::Up | KeyCode::Down | KeyCode::Tab => {
                    let row = dlg.sel;
                    dlg.editing = false;
                    if row == R_LEDGER {
                        let text = dlg.ledger.text.clone();
                        self.flag_set_dir(&text);
                    }
                    if let Some(dlg) = self.flag.dialog.as_mut() {
                        match k.code {
                            KeyCode::Up => dlg.sel = dlg.sel.saturating_sub(1),
                            KeyCode::Down | KeyCode::Tab => dlg.sel = (dlg.sel + 1).min(ROWS - 1),
                            _ => {}
                        }
                    }
                }
                _ => match dlg.sel {
                    R_TAGS => dlg.tags.key(k),
                    R_NOTE => dlg.note.key(k),
                    R_CORRECTED => dlg.corrected.key(k),
                    _ => dlg.ledger.key(k),
                },
            }
            return true;
        }
        let sel = dlg.sel;
        match k.code {
            KeyCode::Esc | KeyCode::F(7) => self.flag.dialog = None,
            KeyCode::Up => dlg.sel = sel.saturating_sub(1),
            KeyCode::Down | KeyCode::Tab => dlg.sel = (sel + 1).min(ROWS - 1),
            KeyCode::Home => dlg.sel = 0,
            KeyCode::End => dlg.sel = ROWS - 1,
            KeyCode::Left => self.flag_dialog_adjust(sel, -1),
            KeyCode::Right => self.flag_dialog_adjust(sel, 1),
            KeyCode::Enter => self.flag_dialog_activate(sel, 1),
            KeyCode::Char('g') => dlg.label = Label::Good,
            KeyCode::Char('b') => dlg.label = Label::Bad,
            KeyCode::Char('r') => dlg.scope = Scope::Reply,
            KeyCode::Char('w') => dlg.scope = Scope::Window,
            KeyCode::Char('c') => dlg.scope = Scope::Conversation,
            KeyCode::F(8) => self.flag_export(),
            _ => {}
        }
        true
    }

    /// Text pasted while a text row of the dialog is being edited. True when it took it.
    pub(super) fn flag_dialog_paste(&mut self, s: &str) -> bool {
        let Some(dlg) = self.flag.dialog.as_mut() else { return false };
        if dlg.editing {
            let s = s.replace('\n', " ");
            match dlg.sel {
                R_TAGS => dlg.tags.insert(&s),
                R_NOTE => dlg.note.insert(&s),
                R_CORRECTED => dlg.corrected.insert(&s),
                _ => dlg.ledger.insert(s.trim()),
            }
        }
        true
    }

    /// The flag keys that work outside the dialog. True when the key was consumed.
    pub(super) fn flag_key(&mut self, k: &KeyEvent) -> bool {
        if k.modifiers.contains(KeyModifiers::CONTROL) || k.modifiers.contains(KeyModifiers::ALT) {
            return false;
        }
        match k.code {
            KeyCode::F(5) => self.flag_quick(Label::Good),
            KeyCode::F(6) => self.flag_quick(Label::Bad),
            KeyCode::F(8) => self.flag_export(),
            KeyCode::F(7) if self.view == View::Chat => self.flag_open_dialog(),
            KeyCode::F(3) if self.view == View::Chat => self.flag_offer_accept(),
            KeyCode::Char(c) if self.focus == Focus::Normal => match (self.view, c) {
                (View::Chat | View::Playground, 'g') => self.flag_quick(Label::Good),
                (View::Chat | View::Playground, 'b') => self.flag_quick(Label::Bad),
                (View::Chat, 'f') => self.flag_open_dialog(),
                (View::Arena, 'w') => self.arena_pick(self.arena_focus),
                _ => return false,
            },
            _ => return false,
        }
        true
    }

    /// Good and bad marks among the turns of the current conversation.
    pub fn flag_marks_here(&self) -> (usize, usize) {
        let mut n = (0, 0);
        for t in self.chat.conv.turns.iter().filter(|t| t.notice.is_none() && !t.open) {
            match self.flag.marks.get(&turn_key(t)) {
                Some(Mark::Good) => n.0 += 1,
                Some(Mark::Bad) | Some(Mark::Pair) => n.1 += 1,
                None => {}
            }
        }
        n
    }
}

/// The style of a clickable marker: underlined, which nothing else in a transcript is, so
/// the draw pass can find where the word wrap put it.
pub fn marker_style(on: Option<ratatui::style::Color>) -> Style {
    match on {
        Some(c) => Style::default().fg(BG).bg(c).add_modifier(Modifier::UNDERLINED | Modifier::BOLD),
        None => st(IVORY_DIM).add_modifier(Modifier::UNDERLINED),
    }
}

pub const MARK_GOOD: &str = "[+]";
pub const MARK_BAD: &str = "[-]";
pub const MARK_OFFER: &str = "[F3 record pair]";
pub const MARK_WIN: &str = "[win]";

/// Good / bad markers (the playground) or the winner marker (the arena) on the bottom
/// border of an output pane that has finished.
pub fn draw_pane_markers(f: &mut Frame, app: &App, idx: usize, area: Rect) {
    let Some(pane) = app.panes.get(idx) else { return };
    if !pane.active || pane.done.is_none() || pane.pending() || area.height < 3 {
        return;
    }
    let mut spans: Vec<Span<'static>> = vec![sp(" ", st(IVORY_DIM))];
    let mut hits: Vec<(usize, usize, Hit)> = Vec::new();
    let width = |spans: &[Span]| spans.iter().map(|s| s.content.chars().count()).sum::<usize>();
    match app.view {
        View::Playground if idx == 0 => {
            for (text, good) in [(MARK_GOOD, true), (MARK_BAD, false)] {
                let on = pane.flagged == Some(if good { "good" } else { "bad" });
                hits.push((width(&spans), text.len(), Hit::FlagPane { pane: idx, good }));
                spans.push(sp(text, marker_style(on.then_some(if good { BLUE } else { CRIMSON }))));
                spans.push(sp(" ", st(IVORY_DIM)));
            }
            if let Some(l) = pane.flagged {
                spans.push(sp(format!("flagged {l} "), bold(AMBER)));
            }
        }
        View::Arena if idx < app.arena_run && app.arena_run >= 2 => {
            let won = pane.flagged == Some("winner");
            hits.push((width(&spans), MARK_WIN.len(), Hit::ArenaWin(idx)));
            spans.push(sp(MARK_WIN, marker_style(won.then_some(AMBER))));
            spans.push(sp(if won { " winner " } else { " " }, bold(AMBER)));
        }
        _ => return,
    }
    let w = width(&spans);
    if (area.width as usize) < w + 4 {
        return;
    }
    let (x, y) = (area.x + 2, area.y + area.height - 1);
    let mut reg = app.regions.borrow_mut();
    for (at, len, hit) in hits {
        reg.hit(Rect { x: x + at as u16, y, width: len as u16, height: 1 }, hit);
    }
    drop(reg);
    f.render_widget(Paragraph::new(Line::from(spans)), Rect { x, y, width: w as u16, height: 1 });
}

/// Registers the click regions of the markers in the visible transcript lines. `lines` are
/// all the wrapped lines, `start` the first one shown, `area` where they are drawn.
pub fn register_transcript_markers(app: &App, lines: &[Line<'static>], start: usize, area: Rect) {
    let turns = app.flaggable_turns();
    let mut nth = 0usize;
    let mut reg = app.regions.borrow_mut();
    for (row, line) in lines.iter().enumerate() {
        let mut x = 0usize;
        for s in &line.spans {
            let w = s.content.chars().count();
            if s.style.add_modifier.contains(Modifier::UNDERLINED) {
                let hit = match s.content.as_ref() {
                    MARK_GOOD => turns.get(nth).map(|&turn| Hit::FlagTurn { turn, good: true }),
                    MARK_BAD => {
                        let h = turns.get(nth).map(|&turn| Hit::FlagTurn { turn, good: false });
                        nth += 1;
                        h
                    }
                    MARK_OFFER => Some(Hit::Hint(KeyCode::F(3), KeyModifiers::NONE)),
                    _ => None,
                };
                if let Some(hit) = hit {
                    if row >= start && row < start + area.height as usize && x + w <= area.width as usize {
                        reg.hit(Rect { x: area.x + x as u16, y: area.y + (row - start) as u16, width: w as u16, height: 1 }, hit);
                    }
                }
            }
            x += w;
        }
    }
}

fn preview(s: &str, w: usize) -> String {
    let flat: String = s.chars().map(|c| if c == '\n' { ' ' } else { c }).collect();
    fit(&flat, w).trim_end().to_string()
}

pub fn draw_dialog(f: &mut Frame, app: &App, area: Rect) {
    let Some(d) = &app.flag.dialog else { return };
    let w = 96u16.min(area.width.saturating_sub(4));
    let h = (ROWS as u16 + 4).min(area.height.saturating_sub(2));
    let rect = Rect { x: area.x + (area.width - w) / 2, y: area.y + (area.height - h) / 2, width: w, height: h };
    f.render_widget(Clear, rect);
    let block = panel(vec![sp(" FLAG ", bold(AMBER)), sp("↑↓ select · ←→ change · Enter edit / run · Ctrl-S save · Esc closes ", st(IVORY_DIM))], true);
    let inner = block.inner(rect);
    f.render_widget(block, rect);
    let iw = inner.width as usize;
    let label_w = 11usize;
    let vw = iw.saturating_sub(2 + label_w + 1);
    let conv = &app.chat.conv;
    let window = flag::window_indices(conv, &app.tok);
    let choice = |opts: &[(&str, bool)]| -> Vec<Span<'static>> {
        let mut v = Vec::new();
        for (i, (text, on)) in opts.iter().enumerate() {
            if i > 0 {
                v.push(sp(" · ", st(IVORY_DIM)));
            }
            v.push(sp(text.to_string(), if *on { Style::default().fg(BG).bg(AMBER).add_modifier(Modifier::BOLD) } else { st(IVORY_DIM) }));
        }
        v
    };
    let text_row = |e: &LineEdit, editing: bool, hint: &str| -> Vec<Span<'static>> {
        if editing {
            let chars: Vec<char> = e.text[..e.cursor].chars().collect();
            let skip = chars.len().saturating_sub(vw.saturating_sub(2));
            let shown = format!("{}▌{}", chars[skip..].iter().collect::<String>(), &e.text[e.cursor..]);
            vec![sp(fit(&shown, vw), Style::default().fg(BG).bg(IVORY))]
        } else if e.text.is_empty() {
            vec![sp(fit(hint, vw), st(IVORY_DIM))]
        } else {
            vec![sp(fit(&e.text, vw), st(IVORY))]
        }
    };
    let mut lines: Vec<Line> = Vec::new();
    let mut reg = app.regions.borrow_mut();
    reg.hit(f.area(), Hit::Backdrop(Overlay::Flag));
    reg.hit(rect, Hit::OverlayBody(Overlay::Flag));
    for row in 0..ROWS {
        let selected = d.sel == row;
        let editing = selected && d.editing;
        let (label, value): (&str, Vec<Span<'static>>) = match row {
            R_SCOPE => ("scope", choice(&[("reply", d.scope == Scope::Reply), ("window", d.scope == Scope::Window), ("conversation", d.scope == Scope::Conversation)])),
            R_TURN => (
                "turns",
                vec![sp(
                    fit(
                        &match d.scope {
                            Scope::Reply => format!("#{} of {}: {}", d.turn + 1, conv.turns.len(), conv.turns.get(d.turn).map(|t| preview(&t.visible, vw.saturating_sub(12))).unwrap_or_default()),
                            Scope::Window => format!("the {} turn{} in the model's context for the latest prompt, and its system turn", window.len(), if window.len() == 1 { "" } else { "s" }),
                            Scope::Conversation => format!("all {} turns of the log ({} were out of context), with a replayable session", conv.turns.len(), conv.turns.len().saturating_sub(window.len())),
                        },
                        vw,
                    ),
                    st(if d.scope == Scope::Reply { IVORY } else { BLUE }),
                )],
            ),
            R_LABEL => ("label", choice(&[("good", d.label == Label::Good), ("bad", d.label == Label::Bad)])),
            R_TAGS => ("tags", text_row(&d.tags, editing, "off_voice, hallucinated_memory, tag_error, loop, … (Enter to type)")),
            R_NOTE => ("note", text_row(&d.note, editing, "free text (Enter to type)")),
            R_RATING => ("rating", choice(&[("none", d.rating == 0), ("1", d.rating == 1), ("2", d.rating == 2), ("3", d.rating == 3), ("4", d.rating == 4), ("5", d.rating == 5)])),
            R_CORRECTED => ("corrected", text_row(&d.corrected, editing, "what the reply should have been: makes a pair (this = chosen, the reply = rejected)")),
            R_LEDGER => ("ledger", text_row(&d.ledger, editing, "directory")),
            R_SAVE => ("", vec![sp(format!("[ Save flag ]  → {} ({} flags)", app.flag.dir.join(flag::LEDGER_FILE).display(), app.flag.count), bold(if selected { AMBER } else { IVORY }))]),
            R_EXPORT => ("", vec![sp("[ Export training files ]  pairs · rejected · weighted / plain SFT · sessions", st(if selected { AMBER } else { IVORY }))]),
            _ => ("", vec![sp("[ Cancel ]", st(if selected { AMBER } else { IVORY }))]),
        };
        let y = inner.y + 1 + row as u16 + if row >= R_SAVE { 1 } else { 0 };
        if y >= inner.y + inner.height {
            break;
        }
        while lines.len() < (y - inner.y) as usize {
            lines.push(Line::from(""));
        }
        reg.hit(Rect { x: inner.x, y, width: inner.width, height: 1 }, Hit::FlagRow(row));
        let mut spans = vec![sp(if selected { "▸ " } else { "  " }, bold(CRIMSON)), sp(fit(label, label_w), st(if selected { AMBER } else { IVORY_DIM })), sp(" ", st(IVORY))];
        if label.is_empty() {
            spans.truncate(1);
        }
        spans.extend(value);
        lines.push(Line::from(spans));
    }
    drop(reg);
    f.render_widget(Paragraph::new(lines), inner);
}
