//! Flagging from the TUI: one key (or a click) marks the last chat reply, a playground
//! generation or an arena winner, and a dialog covers scope, tags, note, rating and a
//! corrected reply. Everything goes to one ledger, `<root>/flags` unless changed in the
//! dialog or in the Session section of the chat's State panel, through the flag operations
//! of the bus (`chat_flag`, `flags_export`; the playground's and the arena's are in
//! `run_flags.rs`). What a turn was flagged as is the session's to say (`chat_state`'s
//! `panel.flags`), and so is the reply that Ctrl-Y replaced (`panel.replaced`).

use super::mouse::{Hit, Overlay, Tip};
use super::theme::{fg, on, Role};
use super::ui::fit;
use super::widgets::{self, Choice};
use super::{glyph, App, Focus, LineEdit, View};
use crossterm::event::{KeyCode, KeyEvent, KeyModifiers};
use ratatui::layout::Rect;
use ratatui::style::{Modifier, Style};
use ratatui::text::{Line, Span};
use ratatui::Frame;
use serde_json::{json, Value};
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use tachibana::flag::{self, Label, Scope, Verdict};
use tachibana::registry;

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
    pub dialog: Option<Dialog>,
}

impl FlagUi {
    /// (The shell builds this before the app has a client, so where the ledger is and how
    /// many records it holds are asked of the library here, not of an operation.)
    pub fn new(root: &Path) -> Self {
        let dir = if cfg!(test) {
            // tests never write under the models root
            static N: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
            std::env::temp_dir().join(format!("tachibana-flags-{}-{}", std::process::id(), N.fetch_add(1, std::sync::atomic::Ordering::Relaxed)))
        } else {
            flag::default_dir(root)
        };
        // (the records already in the ledger: the shell asks `flags_list` once the app
        // has its client, `App::flag_counted`)
        Self { dir, count: 0, dialog: None }
    }
}

fn is_text_row(i: usize) -> bool {
    matches!(i, R_TAGS | R_NOTE | R_CORRECTED | R_LEDGER)
}

fn text_of(e: &LineEdit) -> Option<String> {
    Some(e.text.trim().to_string()).filter(|s| !s.is_empty())
}

impl App {
    fn flag_ledger(&self) -> String {
        self.flag.dir.display().to_string()
    }

    /// Records in the ledger in force (`flags_list`); a ledger that is not there has none.
    pub(super) fn flag_counted(&self) -> usize {
        self.client.call(None, "flags_list", json!({"ledger": self.flag_ledger()})).ok().and_then(|v| v["report"]["records"].as_u64()).unwrap_or(0) as usize
    }

    /// A flag was written: the ledger's count, and where it went on the status line.
    fn flag_written(&mut self, what: &str, receipt: &Value) {
        let records = receipt["records"].as_u64().unwrap_or(0) as usize;
        self.flag.count = records;
        self.status = format!("{what} → {} ({records} flag{})", receipt["ledger"].as_str().unwrap_or_default(), if records == 1 { "" } else { "s" });
    }

    /// Points the ledger somewhere else (`~/` expands).
    pub(super) fn flag_set_dir(&mut self, text: &str) {
        let text = text.trim();
        if text.is_empty() {
            self.status = "the flag ledger needs a directory".into();
            return;
        }
        self.flag.dir = registry::expand_home(text);
        self.flag.count = self.flag_counted();
        self.status = format!("flag ledger: {} ({} flags)", self.flag.dir.display(), self.flag.count);
    }

    /// What the turns of the conversation were flagged as, by their place in the log
    /// (`chat_state`'s `panel.flags`).
    pub(super) fn flag_marks(&self) -> HashMap<usize, Mark> {
        let mark = |f: &Value| {
            let mark = match f["label"].as_str()? {
                "good" => Mark::Good,
                "bad" => Mark::Bad,
                _ => Mark::Pair,
            };
            Some((f["turn"].as_u64()? as usize, mark))
        };
        self.chat.state["panel"]["flags"].as_array().into_iter().flatten().filter_map(mark).collect()
    }

    /// One `chat_flag` on the conversation, with the ledger in force. True when the record
    /// was written: the marks are then the session's.
    fn flag_send(&mut self, what: &str, mut args: Value) -> bool {
        self.chat_settle();
        if self.chat_busy() {
            self.status = "a reply is still being generated: stop it or wait before flagging".into();
            return false;
        }
        let Some(id) = self.chat_session_id() else {
            self.status = "nothing to flag: the conversation has no turns".into();
            return false;
        };
        args["session_id"] = json!(id);
        args["ledger"] = json!(self.flag_ledger());
        match self.client.call(None, "chat_flag", args) {
            Ok(v) => {
                let receipt = &v["report"];
                let n = receipt["flag"]["turns"].as_u64().unwrap_or(0);
                self.flag_written(&what.replace("{n}", &format!("{n} turn{}", if n == 1 { "" } else { "s" })), receipt);
                self.chat_resync();
                true
            }
            Err(e) => {
                self.status = format!("{e:#}");
                false
            }
        }
    }

    /// Flags part of the chat and appends the record. True when it was written.
    pub(super) fn flag_chat(&mut self, scope: Scope, turn: Option<usize>, verdict: Verdict) -> bool {
        let mut args = json!({"scope": scope.label(), "label": verdict.label.label()});
        if let Some(t) = turn {
            args["turn"] = json!(t);
        }
        if !verdict.tags.is_empty() {
            args["tags"] = json!(verdict.tags);
        }
        for (key, value) in [("note", &verdict.note), ("corrected_reply", &verdict.corrected_reply)] {
            if let Some(v) = value {
                args[key] = json!(v);
            }
        }
        if let Some(r) = verdict.rating {
            args["rating"] = json!(r);
        }
        self.flag_send(&format!("flagged {} ({}, {{n}})", verdict.label.label(), scope.label()), args)
    }

    /// F5 / F6: the thing the current view shows, good or bad.
    pub(super) fn flag_quick(&mut self, label: Label) {
        match self.view {
            View::Chat => {
                self.flag_send(&format!("flagged {} (reply, {{n}})", label.label()), json!({"scope": "reply", "label": label.label()}));
            }
            View::Playground => self.flag_pane(label),
            View::Arena if label == Label::Good => self.arena_pick(self.arena_focus),
            View::Arena => self.status = "arena: F5 (or w, or the winner mark of a pane) makes the focused slot the winner".into(),
            View::Eval => self.status = "nothing to flag in the eval view".into(),
            View::Lab => self.status = "nothing to flag in the lab view".into(),
            View::Settings => self.status = "nothing to flag in the settings view".into(),
        }
    }

    /// Writes every training file from the ledger into `<ledger>/export` (`flags_export`).
    pub(super) fn flag_export(&mut self) {
        let out = self.flag.dir.join("export");
        if self.flag_counted() == 0 {
            self.status = format!("no flags in {} yet", self.flag.dir.display());
            return;
        }
        match self.client.call(None, "flags_export", json!({"ledger": self.flag_ledger(), "out_dir": out.display().to_string()})) {
            Ok(v) => {
                let r = &v["report"];
                let n = |k: &str| r[k].as_u64().unwrap_or(0);
                let skipped: u64 = r["skipped"].as_object().map(|o| o.values().filter_map(|x| x.as_u64()).sum()).unwrap_or(0);
                self.status = format!("exported {} pairs · {} rejected · {} weighted · {} sft · {} sessions ({} skipped, see export.json) → {}", n("pairs"), n("rejected"), n("weighted"), n("sft"), n("sessions"), skipped, out.display());
            }
            Err(e) => self.status = format!("export failed: {e:#}"),
        }
    }

    /// After Ctrl-Y replaced a reply: the pair (the replaced reply rejected, the
    /// replacement chosen) can still be recorded, while the replacement is the last turn.
    pub fn flag_offer_live(&self) -> bool {
        self.chat.state["panel"]["replaced"].is_object() && self.chat.conv.turns.last().map(|t| !t.open).unwrap_or(false)
    }

    /// F3: writes the pair offered after Ctrl-Y (`chat_flag {scope: "replaced"}`).
    pub(super) fn flag_offer_accept(&mut self) {
        self.chat_settle();
        if !self.flag_offer_live() {
            self.status = "no replaced reply to record: Ctrl-Y replaces the last reply with your text, then F3 records the pair".into();
            return;
        }
        self.flag_send("pair recorded (original = rejected, your reply = chosen)", json!({"scope": "replaced", "label": "bad"}));
    }

    /// Turns that can be flagged, by index in the log.
    fn flaggable_turns(&self) -> Vec<usize> {
        self.chat.conv.turns.iter().enumerate().filter(|(_, t)| t.notice.is_none() && !t.open).map(|(i, _)| i).collect()
    }

    pub(super) fn flag_open_dialog(&mut self) {
        self.chat_settle();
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
        // the tags go as they were typed: the operation splits and trims them
        let mut args = json!({"scope": d.scope.label(), "label": d.label.label()});
        if d.scope == Scope::Reply {
            args["turn"] = json!(d.turn);
        }
        for (key, value) in [("tags", text_of(&d.tags)), ("note", text_of(&d.note)), ("corrected_reply", text_of(&d.corrected))] {
            if let Some(v) = value {
                args[key] = json!(v);
            }
        }
        if d.rating > 0 {
            args["rating"] = json!(d.rating);
        }
        let what = format!("flagged {} ({}, {{n}})", d.label.label(), d.scope.label());
        if self.flag_send(&what, args) {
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
        #[cfg(test)]
        self.chat_settle();
        match k.code {
            KeyCode::F(5) => self.flag_quick(Label::Good),
            KeyCode::F(6) => self.flag_quick(Label::Bad),
            KeyCode::F(8) => self.flag_export(),
            KeyCode::F(7) if self.view == View::Chat => self.flag_open_dialog(),
            KeyCode::F(3) if self.view == View::Chat => self.flag_offer_accept(),
            // the letter keys of key mode: in the chat's transcript, and in the panes of the
            // playground and the arena whose letter keys are the view's (the arena opens
            // with the keyboard on its panes)
            KeyCode::Char(c) if self.focus == Focus::Normal || (self.view != View::Chat && matches!(self.focus, Focus::Output | Focus::Table)) => match (self.view, c) {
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
        for mark in self.flag_marks().values() {
            match mark {
                Mark::Good => n.0 += 1,
                Mark::Bad | Mark::Pair => n.1 += 1,
            }
        }
        n
    }
}

/// The style of a flag mark (`+ good`, `- bad`, `winner`): a text button, muted while it says
/// nothing, bold in a role once the thing it sits on was flagged that way. The mark never
/// tells by its colour alone: the words `flagged good`, `flagged bad`, `pair recorded` or
/// `winner` follow it.
pub fn mark_style(state: Option<Role>) -> Style {
    match state {
        Some(r) => fg(r).add_modifier(Modifier::BOLD),
        None => fg(Role::Muted),
    }
}

/// The role a mark takes once it is set: a flag marked good is `Good`; bad is plain bold
/// text, because red is kept for refusals and errors.
pub fn mark_role(good: bool) -> Role {
    if good { Role::Good } else { Role::Text }
}

pub const MARK_GOOD: &str = "+ good";
pub const MARK_BAD: &str = "- bad";
/// The offer after Ctrl-Y replaced a reply: a text button (its key, F3, is in its balloon).
pub const MARK_OFFER: &str = "record pair";

/// The two flag marks of one thing, with the two cells between them: the spans, and for
/// each mark its offset and width in cells. `set` is what it was flagged as, if it was.
pub fn mark_spans(set: Option<bool>) -> (Vec<Span<'static>>, [(u16, u16); 2]) {
    let gap = "  ";
    let spans = vec![
        Span::styled(MARK_GOOD, mark_style((set == Some(true)).then_some(mark_role(true)))),
        Span::styled(gap, fg(Role::Muted)),
        Span::styled(MARK_BAD, mark_style((set == Some(false)).then_some(mark_role(false)))),
    ];
    let (g, b) = (MARK_GOOD.len() as u16, MARK_BAD.len() as u16);
    (spans, [(0, g), (g + gap.len() as u16, b)])
}

fn preview(s: &str, w: usize) -> String {
    let flat: String = s.chars().map(|c| if c == '\n' { ' ' } else { c }).collect();
    fit(&flat, w).trim_end().to_string()
}

/// The rows of the dialog above its rule: the things a flag is made of.
const FIELDS: usize = R_SAVE;
const LABEL_W: usize = 10;

/// The flag dialog: the frame every dialog has (title on the border, the body, a rule, the
/// actions as a list with their keys). The body is one row per field, the cursor row filled;
/// a row of choices shows the one in force as `● name` among `○ name`, so it reads without
/// colour; a text row being typed into is a field on the page's surface with the text cursor.
pub fn draw_dialog(f: &mut Frame, app: &App, area: Rect) {
    let Some(d) = &app.flag.dialog else { return };
    let tw = widgets::dialog_text_width(area) as usize;
    let vw = tw.saturating_sub(2 + LABEL_W + 1);
    let conv = &app.chat.conv;
    // the turns that were in the model's context for the latest prompt
    let window = app.chat.state["panel"]["window"].as_array().map(|w| w.len()).unwrap_or(0);
    let choice = |opts: &[(&str, bool)], bg: Role| -> Vec<Span<'static>> {
        let mut v = Vec::new();
        for (i, (text, set)) in opts.iter().enumerate() {
            if i > 0 {
                v.push(Span::styled("  ", on(Role::Text, bg)));
            }
            let style = if *set { on(Role::Text, bg).add_modifier(Modifier::BOLD) } else { on(Role::Muted, bg) };
            v.push(Span::styled(format!("{} {text}", if *set { glyph::ON } else { glyph::OFF }), style));
        }
        v
    };
    let text_row = |e: &LineEdit, editing: bool, hint: &str, bg: Role| -> Vec<Span<'static>> {
        if editing {
            // the tail of what was typed, so the text cursor stays in view
            let chars: Vec<char> = e.text[..e.cursor].chars().collect();
            let skip = chars.len().saturating_sub(vw.saturating_sub(2));
            let before: String = chars[skip..].iter().collect();
            let room = vw.saturating_sub(before.chars().count() + 1);
            vec![
                Span::styled(before, fg(Role::Text)),
                Span::styled(glyph::CURSOR, fg(Role::Focus).add_modifier(Modifier::BOLD)),
                Span::styled(fit(&e.text[e.cursor..], room), fg(Role::Text)),
            ]
        } else if e.text.is_empty() {
            vec![Span::styled(fit(hint, vw).trim_end().to_string(), on(Role::Faint, bg))]
        } else {
            vec![Span::styled(fit(&e.text, vw).trim_end().to_string(), on(Role::Text, bg))]
        }
    };
    let mut lines: Vec<Line<'static>> = Vec::with_capacity(FIELDS);
    for row in 0..FIELDS {
        let selected = d.sel == row;
        let editing = selected && d.editing;
        // the cursor row is filled, except while its text is typed: then the field is
        let bg = if selected && !editing { Role::Sel } else { Role::Raised };
        let (label, value): (&str, Vec<Span<'static>>) = match row {
            R_SCOPE => ("scope", choice(&[("reply", d.scope == Scope::Reply), ("window", d.scope == Scope::Window), ("conversation", d.scope == Scope::Conversation)], bg)),
            R_TURN => {
                let text = match d.scope {
                    Scope::Reply => format!("#{} of {}: {}", d.turn + 1, conv.turns.len(), conv.turns.get(d.turn).map(|t| preview(&t.visible, vw.saturating_sub(12))).unwrap_or_default()),
                    // short enough to be whole at the minimum size
                    Scope::Window => format!("{} turn{} in the latest prompt, and the system turn", window, if window == 1 { "" } else { "s" }),
                    Scope::Conversation => format!("all {} turns ({} out of context), replayable", conv.turns.len(), conv.turns.len().saturating_sub(window)),
                };
                ("turns", vec![Span::styled(fit(&text, vw).trim_end().to_string(), on(if d.scope == Scope::Reply { Role::Text } else { Role::Muted }, bg))])
            }
            R_LABEL => ("label", choice(&[("good", d.label == Label::Good), ("bad", d.label == Label::Bad)], bg)),
            R_TAGS => ("tags", text_row(&d.tags, editing, "off_voice, tag_error, loop, …", bg)),
            R_NOTE => ("note", text_row(&d.note, editing, "free text", bg)),
            R_RATING => ("rating", choice(&[("none", d.rating == 0), ("1", d.rating == 1), ("2", d.rating == 2), ("3", d.rating == 3), ("4", d.rating == 4), ("5", d.rating == 5)], bg)),
            R_CORRECTED => ("corrected", text_row(&d.corrected, editing, "what the reply should have been: makes a pair", bg)),
            _ => ("ledger", text_row(&d.ledger, editing, "directory", bg)),
        };
        let caret = if selected { glyph::CARET } else { " " };
        let label_style = if selected { on(Role::Text, bg).add_modifier(Modifier::BOLD) } else { on(Role::Muted, bg) };
        let mut spans = vec![Span::styled(format!("{caret} "), on(Role::Focus, bg).add_modifier(Modifier::BOLD)), Span::styled(fit(label, LABEL_W), label_style), Span::styled(" ", on(Role::Text, bg))];
        spans.extend(value);
        lines.push(Line::from(spans));
    }
    // the actions, with the keys that do them from anywhere in the dialog
    let key_w = 6 + 2;
    let room = tw.saturating_sub(2 + key_w);
    let choices = [
        Choice { key: "Ctrl-S".into(), label: fit(&format!("Save flag   to {} in the ledger ({} there)", flag::LEDGER_FILE, app.flag.count), room).trim_end().to_string(), on: d.sel == R_SAVE },
        Choice { key: "F8".into(), label: fit("Export training files   to <ledger>/export", room).trim_end().to_string(), on: d.sel == R_EXPORT },
        Choice { key: "Esc".into(), label: "Cancel".into(), on: d.sel == R_CANCEL },
    ];
    let rect = widgets::dialog(f, area, "Flag", &lines, &choices);
    let mut reg = app.regions.borrow_mut();
    reg.hit(f.area(), Hit::Backdrop(Overlay::Flag));
    if rect.width == 0 {
        return;
    }
    reg.hit(rect, Hit::OverlayBody(Overlay::Flag));
    reg.tip(Rect { x: rect.x, y: rect.y, width: rect.width, height: 1 }, Tip::Action("flags.note"));
    // border, blank row, then the fields the frame had room for
    let shown = (rect.height as usize).saturating_sub(4 + 1 + choices.len()).min(FIELDS);
    let inside = Rect { x: rect.x + 1, y: rect.y + 2, width: rect.width - 2, height: shown as u16 };
    let mut cursor_row = None;
    for row in 0..shown {
        let r = Rect { x: inside.x, y: inside.y + row as u16, width: inside.width, height: 1 };
        reg.hit(r, Hit::FlagRow(row));
        // the ledger's path is cut at the box: its balloon has all of it
        if row == R_LEDGER && d.ledger.text.chars().count() > vw {
            reg.tip(r, Tip::Text(d.ledger.text.clone()));
        }
        if d.sel == row && !d.editing {
            cursor_row = Some(r);
        }
    }
    for i in 0..choices.len() {
        reg.hit(widgets::dialog_choice(rect, choices.len(), i), Hit::FlagRow(R_SAVE + i));
    }
    drop(reg);
    // the cursor row of the fields is filled edge to edge, as the cursor row of the actions is
    if let Some(r) = cursor_row {
        widgets::fill(f, r, Role::Sel);
    }
}
