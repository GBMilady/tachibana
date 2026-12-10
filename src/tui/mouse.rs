//! Mouse support. While a frame is drawn, every clickable or scrollable area is recorded
//! with what it does (`Regions`); the handler looks the pointer up in that list, so input
//! handling never re-derives the layout. Overlays are drawn last and so win.
//!
//! Clicks that have a keyboard equivalent are dispatched as that key (`press`), which keeps
//! one code path per action.

use super::chat_view::Field;
use super::theme::ThemeId;
use super::widgets::{StripItem, StripKind, TipText};
use super::{App, Balloons, Density, Focus, JobKind, LineEdit, View};
use crossterm::event::{KeyCode, KeyEvent, KeyModifiers, MouseButton, MouseEvent, MouseEventKind};
use ratatui::layout::Rect;
use std::time::{Duration, Instant};
use unicode_width::UnicodeWidthChar;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum InputBox {
    Prompt,
    ChatMsg,
    Path,
    /// The lab's edit box (a field, a path).
    Lab,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Overlay {
    Help,
    Palette,
    Menu,
    /// The memory warning before an arena run. It blocks: only its choices act.
    Mem,
    /// The model actions of a model row (also the frame of the arena's model popup).
    Ctx,
    /// The model config viewer.
    Config,
    /// The flag dialog of the chat view.
    Flag,
    /// The About box (Help, About tachibana).
    About,
}

/// The parts of an arena slot: its pane's title row and foot, and its chip on the slot bar.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SlotPart {
    Focus,
    Quant,
    K,
    /// Move the slot one place left / right.
    Left,
    Right,
    Remove,
}

/// Columns of the eval table (for sorting).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EvalCol {
    Model,
    Variant,
    Ce,
    ValCe,
    Ppl,
    Relu,
    N64,
    Rdram,
    Mac,
}

impl EvalCol {
    pub const ALL: [EvalCol; 9] = [EvalCol::Model, EvalCol::Variant, EvalCol::Ce, EvalCol::ValCe, EvalCol::Ppl, EvalCol::Relu, EvalCol::N64, EvalCol::Rdram, EvalCol::Mac];
    pub fn label(self) -> &'static str {
        match self {
            EvalCol::Model => "MODEL",
            EvalCol::Variant => "VARIANT",
            EvalCol::Ce => "CE",
            EvalCol::ValCe => "val CE",
            EvalCol::Ppl => "PPL",
            EvalCol::Relu => "ReLU²%",
            EvalCol::N64 => "N64 tps",
            EvalCol::Rdram => "RDRAM",
            EvalCol::Mac => "Mac t/s",
        }
    }
}

/// The clickable things of the lab view. Pane numbers are `lab::{OPS, FORM, RESULT, JOBS}`.
#[derive(Debug, Clone, PartialEq)]
pub enum LabHit {
    /// An op of the filtered list.
    Op(usize),
    Filter,
    /// A pane: a click focuses it.
    Pane(u8),
    /// A row of the argument form.
    Field(usize),
    Job(usize),
    JobCancel(usize),
    /// A section tab of the result.
    Section(usize),
    /// A table column header: sort by it.
    Col(usize),
    /// A row of a table, of the bars or of the tree.
    Row(usize),
    /// A heatmap cell.
    Cell(usize, usize),
    /// A scatter plot: the click picks the nearest point.
    Plot { x: u16, y: u16, w: u16, h: u16 },
    /// A row of the model picker.
    Pick(usize),
    /// Behind the model picker: a click closes it.
    PickClose,
}

/// The context menu of a model row.
pub struct CtxMenu {
    pub model: usize,
    pub sel: usize,
    pub x: u16,
    pub y: u16,
}

/// What a click on a region does.
#[derive(Debug, Clone, PartialEq)]
pub enum Hit {
    Tab(View),
    Model(usize),
    /// An arena pane: a click focuses its slot, a double click zooms it.
    Pane(usize),
    /// A part of a slot (`SlotPart`).
    Slot { slot: usize, part: SlotPart },
    /// `+ add` on the slot bar: the highlighted model as a new slot.
    SlotAdd,
    /// The `pair A/B` (false) / `all slots` (true) tabs of the token table.
    ArenaTab(bool),
    /// A choice of the memory warning.
    MemChoice(usize),
    CtxItem(usize),
    EvalHeader(EvalCol),
    /// A scrollbar: the track starts at row `top` and is `len` rows; position 0..=`max`.
    Scrollbar { target: Scroll, top: u16, len: u16, max: usize },
    /// A text box: `x0` is the first text column and `skipped` the columns scrolled off.
    Input { which: InputBox, x0: u16, skipped: usize },
    SideRow(usize),
    EvalRow(usize),
    RunStop,
    MenuButton,
    MenuItem(usize),
    PaletteItem(usize),
    /// An entry of the hints line: a click sends this key in the current focus.
    Hint(KeyCode, KeyModifiers),
    /// `+ good` / `- bad` on a chat turn's stats row: flag that reply good / bad.
    FlagTurn { turn: usize, good: bool },
    /// `+ good` / `- bad` on the title row of a playground output: flag the generation.
    FlagPane { pane: usize, good: bool },
    /// `winner` on the foot of an arena pane: that slot is the winner.
    ArenaWin(usize),
    /// A row of the flag dialog.
    FlagRow(usize),
    /// Something of the lab view.
    Lab(LabHit),
    /// A menu of the menu bar, by its place in the bar: a click opens or closes it.
    Menu(usize),
    /// An entry of the open menu.
    MenuEntry(usize),
    /// A control of the strip, by the id of its action (`keymap::Action::id`): a left
    /// click does it forward, a right click back (`App::strip_press`). A view's own
    /// control that is also a strip control (an inspector row) records the same.
    Strip(&'static str),
    /// The memory readout at the right of the tab rows, in every view: a click walks the
    /// until-exit policy, as `Ctrl-G` does.
    Mem,
    /// A row of the settings list.
    Setting(usize),
    /// A group of the settings tab.
    SettingGroup(usize),
    /// A profile of the settings tab.
    Profile(usize),
    /// Everything behind an open overlay: a click there closes it.
    Backdrop(Overlay),
    /// The overlay's own frame: a click there does nothing.
    OverlayBody(Overlay),
}

/// What the wheel does over a region. The number is the largest useful offset.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Scroll {
    Pane(usize, usize),
    ArenaTable(usize),
    ArenaSummary(usize),
    Config(usize),
    ChatTranscript(usize),
    ChatSide(usize),
    EvalTable,
    EvalDetail(usize),
    Models,
    Help(usize),
    Palette,
    Menu,
    /// A pane of the lab view (`lab::{OPS, FORM, RESULT, JOBS}`).
    Lab(u8),
    /// A column of the settings tab (0: the groups and profiles, 1: the list of settings):
    /// the wheel goes to `App::settings_wheel`.
    Settings(u8),
}

/// What a balloon says about a region. The text is never written where the region is
/// drawn: an action supplies its tip and value, an op its summary, a setting and an eval
/// column their definitions. `Text` is for computed text only (the full form of a value
/// that was cut, the status of a job row).
#[derive(Debug, Clone, PartialEq)]
pub enum Tip {
    /// `keymap::Action::id`.
    Action(&'static str),
    /// `ops::OpDef::name`.
    Op(&'static str),
    /// The key of a setting (`sampling.temperature`).
    Setting(&'static str),
    Column(EvalCol),
    Text(String),
}

#[derive(Default)]
pub struct Regions {
    pub hits: Vec<(Rect, Hit)>,
    pub scrolls: Vec<(Rect, Scroll)>,
    /// Regions that have a balloon, recorded next to their `hit`.
    pub tips: Vec<(Rect, Tip)>,
    /// The panes a view declared in this frame: where each is, and the focus it is.
    pub panes: Vec<(Rect, Focus)>,
}

fn inside(r: &Rect, x: u16, y: u16) -> bool {
    x >= r.x && x < r.x.saturating_add(r.width) && y >= r.y && y < r.y.saturating_add(r.height)
}

impl Regions {
    pub fn clear(&mut self) {
        self.hits.clear();
        self.scrolls.clear();
        self.tips.clear();
        self.panes.clear();
    }
    /// Declares a pane of the view: `r` is all of it (its title row included) and `focus`
    /// the `Focus` value that means it has the keyboard. A view calls this once per pane
    /// per frame. The shell uses it for three things: `?` with nothing more specific
    /// focused explains the pane (the first tip recorded inside it); a click on a part of
    /// the pane that does nothing else gives it the focus; and a view that declares its
    /// panes is taken to draw its own focus (the caret and bold title of
    /// `widgets::title` / `widgets::header`), so the shell stops marking it.
    pub fn pane(&mut self, r: Rect, focus: Focus) {
        if r.width > 0 && r.height > 0 {
            self.panes.push((r, focus));
        }
    }
    /// The pane declared for a focus in this frame.
    pub fn pane_of(&self, focus: Focus) -> Option<Rect> {
        self.panes.iter().rev().find(|(_, f)| *f == focus).map(|(r, _)| *r)
    }
    /// The pane declared at this cell.
    pub fn pane_at(&self, x: u16, y: u16) -> Option<Focus> {
        self.panes.iter().rev().find(|(r, _)| inside(r, x, y)).map(|(_, f)| *f)
    }
    /// Gives a region its balloon.
    pub fn tip(&mut self, r: Rect, t: Tip) {
        if r.width > 0 && r.height > 0 {
            self.tips.push((r, t));
        }
    }
    /// The tip drawn last at this cell, with its region (the balloon points at it).
    pub fn tip_at(&self, x: u16, y: u16) -> Option<(Tip, Rect)> {
        self.tips.iter().rev().find(|(r, _)| inside(r, x, y)).map(|(r, t)| (t.clone(), *r))
    }
    pub fn hit(&mut self, r: Rect, h: Hit) {
        if r.width > 0 && r.height > 0 {
            self.hits.push((r, h));
        }
    }
    pub fn scroll(&mut self, r: Rect, s: Scroll) {
        if r.width > 0 && r.height > 0 {
            self.scrolls.push((r, s));
        }
    }
    /// The region drawn last at this cell.
    pub fn hit_at(&self, x: u16, y: u16) -> Option<Hit> {
        self.hits.iter().rev().find(|(r, _)| inside(r, x, y)).map(|(_, h)| h.clone())
    }
    pub fn scroll_at(&self, x: u16, y: u16) -> Option<Scroll> {
        self.scrolls.iter().rev().find(|(r, _)| inside(r, x, y)).map(|(_, s)| *s)
    }
    /// The first cell of the last region with this action (tests and the menu anchor).
    pub fn find(&self, want: &Hit) -> Option<Rect> {
        self.hits.iter().rev().find(|(_, h)| h == want).map(|(r, _)| *r)
    }
    /// The first tip recorded inside a region, row by row from its top left: what `?`
    /// explains for a cursor row or a pane.
    pub fn tip_in(&self, r: Rect) -> Option<(Tip, Rect)> {
        for y in r.y..r.y.saturating_add(r.height) {
            for x in r.x..r.x.saturating_add(r.width) {
                if let Some(found) = self.tip_at(x, y) {
                    return Some(found);
                }
            }
        }
        None
    }
}

impl LineEdit {
    /// Puts the cursor at a display column of the text (newline and tab count one column,
    /// as they are drawn).
    pub(super) fn set_cursor_col(&mut self, col: usize) {
        let mut w = 0;
        for (i, c) in self.text.char_indices() {
            let cw = if c == '\n' || c == '\t' { 1 } else { c.width().unwrap_or(0) };
            if w + cw > col {
                self.cursor = i;
                return;
            }
            w += cw;
        }
        self.cursor = self.text.len();
    }
}

/// A command of the settings tab that no key stands for.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SettingsCmd {
    ResetGroup,
    NewProfile,
    RenameProfile,
    DeleteProfile,
    ShowFile,
}

/// What a menu entry does.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Act {
    /// A command of the settings tab (`App::settings_cmd`, `settings_view.rs`).
    Settings(SettingsCmd),
    /// The key, typed in the given focus.
    Key(KeyCode, KeyModifiers, Focus),
    View(View),
    RunStop,
    Mouse,
    Quit,
    /// Opens the lab on an op (`ops::OpDef::name`), with the highlighted model filled in.
    LabOp(&'static str),
    /// Opens the lab with a group of `lab::GROUPS` filtered.
    LabGroup(usize),
    /// Lab, "Whole form: form or raw JSON".
    LabFormRaw,
    /// Sampling, "Back to my defaults": the session's values from the saved settings.
    SamplingReset,
    /// Sampling, "Save these as my defaults".
    SamplingSave,
    Theme(ThemeId),
    Density(Density),
    /// Help, "Explain this": the balloon of whatever has the focus.
    Explain,
    /// Help, "About tachibana".
    About,
    /// Tools, "Open in a browser": the web page of this app, on its own context
    /// (`App::browser_open`, `web_bridge.rs`).
    Browser,
    /// Gives a pane of the view the keyboard (`App::set_focus`). Below 100 columns that is
    /// also what opens a side column that is a popup there: the model list of the arena,
    /// the State panel of the chat, the op browser of the lab.
    Focus(Focus),
    /// Entry `i` of the model actions (`keymap::ID_MODEL_ACTIONS`: run here, add to arena,
    /// open in chat, show config) for the highlighted model: the Model menu's first four
    /// entries.
    Model(usize),
}

pub(super) fn adjust(v: &mut usize, max: usize, delta: isize) {
    *v = ((*v).min(max) as isize + delta).clamp(0, max as isize) as usize;
}

impl App {
    /// The words of the run / stop button for the current state (the button adds its
    /// glyph: `▸ Run`, `■ Stop`). The view's own menu repeats them.
    pub(super) fn run_label(&self) -> &'static str {
        if self.busy() {
            return tachibana::ui::STOP_LABEL;
        }
        // the view's words in the table; its other words where it runs exactly two things
        let view = &tachibana::ui::VIEWS[self.view.index()];
        match view.run_label_two {
            Some(two) if self.view == View::Arena && self.arena.len() == 2 => two,
            _ => view.run_label,
        }
    }

    /// Whether the run button would start something: there is a model the view can run.
    /// (The settings tab runs nothing.) Not available, the button is drawn faint.
    pub fn run_available(&self) -> bool {
        if self.busy() {
            return true;
        }
        match self.view {
            View::Playground | View::Chat => self.selected().map(|e| e.runnable()).unwrap_or(false),
            View::Arena | View::Eval => self.entries.iter().any(|e| e.runnable()),
            View::Lab => true,
            View::Settings => false,
        }
    }

    /// Runs a key as if it had been typed in `focus`, then gives the focus back unless the
    /// key moved it. Mouse and menu actions go through here, so they cannot drift from the
    /// keyboard.
    pub(super) fn press(&mut self, code: KeyCode, mods: KeyModifiers, focus: Focus) {
        let prev = self.focus;
        self.focus = focus;
        self.on_key(KeyEvent::new(code, mods));
        // the panes the redesign adds are given back too: a control of the strip sends its
        // key in key mode and the strip keeps the focus
        if self.focus == focus && prev != focus && matches!(prev, Focus::Prompt | Focus::Side | Focus::Output | Focus::Strip | Focus::Table | Focus::Detail | Focus::Settings) {
            self.focus = prev;
        }
    }

    /// Puts another view in front. Each view has its own status message: the one of the
    /// view that is left is kept for when it comes back, and the view that comes in front
    /// shows its own last message, or what it says on being opened, or nothing.
    pub(super) fn switch_view(&mut self, v: View) {
        self.menu_bar_close();
        self.balloon = None;
        if self.view == v {
            return;
        }
        let from = self.view;
        let before = self.status.clone();
        if self.busy() && self.job.as_ref().map(|j| j.kind) != Some(JobKind::Eval) {
            self.cancel_job();
        }
        if self.view == View::Arena {
            self.arena_left();
        }
        if self.view == View::Lab && matches!(self.focus, Focus::Normal | Focus::LabForm | Focus::LabResult | Focus::LabJobs) {
            self.lab.left_in = Some(self.focus);
        }
        match v {
            View::Chat => self.open_chat(),
            View::Arena => {
                // the panes are the view's work: it opens with the keyboard on them
                self.view = v;
                self.focus = Focus::Output;
                self.default_arena_slots();
            }
            View::Playground => {
                self.view = v;
                self.focus = Focus::Normal;
            }
            View::Eval => {
                // the table is the view's first pane
                self.view = v;
                self.focus = Focus::Table;
                self.eval_follow();
            }
            View::Lab => {
                // the first visit opens on the list of operations (below 100 columns that
                // is its popup: an op has to be chosen first); a later one comes back to
                // the pane the lab was left in, so the popup does not cover a form in use
                self.view = v;
                self.focus = self.lab.left_in.unwrap_or(Focus::Normal);
                self.lab_enter();
            }
            View::Settings => {
                self.view = v;
                self.focus = Focus::Normal;
            }
        }
        if self.view != from {
            // what the view said on being opened, if it said anything
            let greeting = if self.status != before { std::mem::take(&mut self.status) } else { String::new() };
            self.view_status[from.index()] = before;
            let own = std::mem::take(&mut self.view_status[self.view.index()]);
            self.status = if own.is_empty() { greeting } else { own };
        }
        // the status line shows the policy in force for the view now in front
        if self.view != View::Lab {
            self.mem_refresh();
        }
    }

    /// Runs `f` with the status line of view `v`: what `f` says is that view's message, shown
    /// at once when the view is in front and when it comes back otherwise. For work that goes
    /// on while another view is in front (the eval suite, the lab's jobs). `f` must not put
    /// another view in front: nothing that drains a worker does.
    pub(super) fn with_status_of<R>(&mut self, v: View, f: impl FnOnce(&mut Self) -> R) -> R {
        if self.view == v {
            return f(self);
        }
        let front = self.view;
        std::mem::swap(&mut self.status, &mut self.view_status[v.index()]);
        let r = f(self);
        debug_assert!(self.view == front, "work behind a view does not change the view in front");
        std::mem::swap(&mut self.status, &mut self.view_status[v.index()]);
        r
    }

    /// The run / stop button: what Enter and Esc do for the current view.
    pub(super) fn run_stop(&mut self) {
        if self.busy() {
            if self.view == View::Chat && self.chat_busy() {
                self.chat_stop();
            } else {
                self.cancel_job();
            }
            self.status = "stopped".into();
            return;
        }
        if self.view == View::Chat {
            self.chat_send();
        } else {
            if self.focus == Focus::Prompt {
                self.focus = Focus::Normal;
            }
            self.run_current();
        }
    }

    /// SEAM (menus to shell): does what a menu entry stands for. The menu code never changes the
    /// app itself: it closes the menu and calls this with the entry's `Act`. A key goes
    /// through `press`, so a menu entry and its key cannot drift.
    pub(super) fn act(&mut self, act: Act) {
        match act {
            // "Next pane" / "Previous pane" go from the pane that has the focus
            Act::Key(code @ (KeyCode::Tab | KeyCode::BackTab), mods, _) => self.on_key(KeyEvent::new(code, mods)),
            Act::Key(code, mods, focus) => self.press(code, mods, focus),
            Act::View(v) => self.switch_view(v),
            Act::RunStop => self.run_stop(),
            Act::Mouse => self.toggle_mouse(),
            Act::Quit => {
                self.cancel_job();
                self.quit = true;
            }
            // for this session: the Settings tab is where a theme or a density is saved
            Act::Theme(id) => self.theme = id,
            Act::Density(d) => self.density = d,
            Act::LabOp(op) => self.lab_open_op(op),
            Act::LabGroup(group) => self.lab_open_group(group),
            Act::LabFormRaw => self.lab_form_raw_all(),
            Act::Explain => self.explain(),
            Act::About => self.about_open(),
            Act::Browser => self.browser_open(),
            Act::Model(i) => {
                self.eval_follow();
                self.open_ctx_menu(self.sel, 0, 0);
                self.ctx_run(i);
            }
            Act::Focus(pane) => {
                // leaving a field of the State panel saves it, as a click elsewhere does
                self.chat_side_commit();
                self.set_focus(pane);
            }
            Act::SamplingReset => self.sampling_reset(),
            Act::SamplingSave => self.sampling_save(),
            Act::Settings(cmd) => self.settings_cmd(cmd),
        }
        self.session_sync();
    }

    /// SEAM (menus to shell): `?` (outside a text box), `F9` (anywhere) and Help, "Explain this".
    /// Opens the balloon of whatever has the focus: the focused control of the strip, the
    /// cursor row of the focused list, else the focused pane. Called again with that
    /// balloon open, it closes it and opens the key reference (`App::help_open`); so it
    /// does when balloons are switched off, and when the focused thing has nothing to say.
    /// Any other key, a click or the wheel closes the balloon.
    pub(super) fn explain(&mut self) {
        self.dirty = true;
        if self.balloon.take().is_some() || self.balloons == Balloons::Off {
            self.help_open();
            return;
        }
        match self.focus_tip().filter(|(tip, _)| self.tip_words(tip).is_some()) {
            Some(found) => {
                self.balloon = Some(found);
                self.hover_done = true;
            }
            None => self.help_open(),
        }
    }

    /// The tip of whatever has the focus, with the region its balloon points at, from the
    /// last frame drawn: the focused control of the strip, the cursor row of the focused
    /// list (the first tip recorded on that row), else the first tip of the focused pane
    /// (a view declares its panes with `Regions::pane`).
    pub(super) fn focus_tip(&self) -> Option<(Tip, Rect)> {
        let reg = self.regions.borrow();
        let row = match (self.view, self.focus) {
            (_, Focus::Strip) => self.strip_now(self.layout.strip.width).get(self.strip_sel).map(|it| Hit::Strip(it.id)),
            (View::Chat, Focus::Side | Focus::SideEdit) => Some(Hit::SideRow(self.chat.side_sel)),
            (View::Chat, Focus::Palette) => Some(Hit::PaletteItem(self.chat.palette_sel)),
            (View::Lab, Focus::Normal) => Some(Hit::Lab(LabHit::Op(self.lab.sel))),
            (View::Lab, Focus::LabForm) => Some(Hit::Lab(LabHit::Field(self.lab.form_sel))),
            (View::Lab, Focus::LabJobs) => Some(Hit::Lab(LabHit::Job(self.lab.job_sel))),
            (View::Eval, Focus::Normal | Focus::Table) if !self.eval.results.is_empty() => Some(Hit::EvalRow(self.eval.sel)),
            (View::Settings, Focus::Normal) => Some(Hit::SettingGroup(self.settings_ui.group)),
            (View::Settings, Focus::Settings | Focus::SettingsEdit) => Some(Hit::Setting(self.settings_ui.sel)),
            (View::Playground | View::Arena | View::Eval, Focus::Normal) => Some(Hit::Model(self.sel)),
            _ => None,
        };
        row.and_then(|hit| reg.find(&hit)).and_then(|r| reg.tip_in(r)).or_else(|| reg.pane_of(self.focus).and_then(|r| reg.tip_in(r)))
    }

    /// The strip of the current view for a frame `width` columns wide: `App::strip_items`
    /// (the action table's rows). Drawing, the strip's keys and the wheel all ask here, so
    /// they agree on what `strip_sel` points at.
    pub(super) fn strip_now(&self, width: u16) -> Vec<StripItem> {
        #[cfg(test)]
        if let Some(items) = &self.test_strip {
            return items.clone();
        }
        self.strip_items(width)
    }

    /// Does a control of the strip once, forward (`d > 0`) or back: `App::strip_press`.
    pub(super) fn strip_do(&mut self, id: &'static str, d: i32) -> bool {
        #[cfg(test)]
        self.test_presses.push((id, d));
        self.strip_press(id, d)
    }

    /// What the balloon of a tip says: `App::tip_text`. `None`: no balloon.
    pub(super) fn tip_words(&self, tip: &Tip) -> Option<TipText> {
        #[cfg(test)]
        if self.test_tips {
            return Some(TipText { title: "Stand-in".to_string(), text: vec!["Stand-in words of a test.".to_string()], rows: vec![("key".to_string(), "?".to_string())] });
        }
        self.tip_text(tip)
    }

    /// Something floats above the page (a dialog, a popup, an open menu, the key
    /// reference): the pointer then rests on that, not on what is behind it.
    fn overlay_open(&self) -> bool {
        self.mem_warn.is_some() || self.config_view.is_some() || self.ctx_menu.is_some() || self.flag.dialog.is_some() || self.help || self.about || self.menu.is_some() || self.menu_open.is_some() || self.menu_list || self.focus == Focus::Palette || self.lab.picker.is_some() || self.lab.browser.is_some()
    }

    /// The pointer moved. With a menu open, the menu follows it (`menu_hover`). The
    /// tip under the pointer is kept in `hover` with the time the pointer came to it; the
    /// frame is asked for again only when that tip changes (the pointer entered a region,
    /// left it, or came to another), never for a move inside one region.
    fn pointer_moved(&mut self, x: u16, y: u16) {
        let (hit, tip) = {
            let reg = self.regions.borrow();
            (reg.hit_at(x, y), reg.tip_at(x, y))
        };
        if self.menu_hover(hit.as_ref()) {
            self.dirty = true;
        }
        let tip = if self.overlay_open() { None } else { tip };
        // the same tip at the same place is the same region, also when it changed its
        // width since (a stepper under the pointer grows by its arrows)
        let same = match (&mut self.hover, &tip) {
            (Some((old, at, _)), Some((new, r))) if old == new && (at.x, at.y) == (r.x, r.y) => {
                *at = *r;
                true
            }
            (None, None) => true,
            _ => false,
        };
        if !same {
            self.hover = tip.map(|(t, r)| (t, r, Instant::now()));
            self.hover_done = false;
            // leaving the region closes its balloon
            self.balloon = None;
            self.dirty = true;
        }
    }

    /// How long the pointer still has to rest before the balloon of what it is on opens;
    /// `None` when nothing is waiting (no tip under it, balloons on `?` only or off, the
    /// balloon already shown or dismissed). The event loop waits no longer than this.
    pub(super) fn dwell_left(&self) -> Option<Duration> {
        if self.hover_done || self.balloon.is_some() || self.balloons != Balloons::HoverAndKey || !self.mouse_capture {
            return None;
        }
        self.hover.as_ref().map(|(_, _, since)| self.dwell.saturating_sub(since.elapsed()))
    }

    /// Opens the balloon of the tip the pointer has rested on for the dwell time. One
    /// redraw, once per rest.
    pub(super) fn dwell_tick(&mut self) {
        if self.dwell_left() != Some(Duration::ZERO) {
            return;
        }
        self.hover_done = true;
        if let Some((tip, rect, _)) = self.hover.clone() {
            if self.tip_words(&tip).is_some() {
                self.balloon = Some((tip, rect));
                self.dirty = true;
            }
        }
    }

    pub(super) fn toggle_mouse(&mut self) {
        self.mouse_capture = !self.mouse_capture;
        if !self.mouse_capture {
            self.hover = None;
        }
        self.status = if self.mouse_capture { "mouse on: click and scroll (F2 turns it off)".into() } else { "mouse off: the terminal's own text selection works again (F2 turns it back on)".into() };
    }

    pub fn hit_at(&self, x: u16, y: u16) -> Option<Hit> {
        self.regions.borrow().hit_at(x, y)
    }

    /// The largest useful scroll offset of an output pane in the last frame drawn.
    pub(super) fn pane_max(&self, i: usize) -> Option<usize> {
        self.regions.borrow().scrolls.iter().rev().find_map(|(_, s)| match s {
            Scroll::Pane(p, max) if *p == i => Some(*max),
            _ => None,
        })
    }

    pub(super) fn transcript_max(&self) -> Option<usize> {
        self.regions.borrow().scrolls.iter().rev().find_map(|(_, s)| match s {
            Scroll::ChatTranscript(max) => Some(*max),
            _ => None,
        })
    }

    /// Mouse events from the terminal. Ignored while capture is off, and when Shift is
    /// held (terminals use Shift-drag for their own selection).
    pub(super) fn on_mouse(&mut self, m: MouseEvent) {
        if !self.mouse_capture || m.modifiers.contains(KeyModifiers::SHIFT) {
            return;
        }
        let (x, y) = (m.column, m.row);
        if matches!(m.kind, MouseEventKind::ScrollUp | MouseEventKind::ScrollDown | MouseEventKind::Down(_)) {
            // a click or the wheel closes an open balloon, and the rest it came from is used up
            self.balloon = None;
            self.hover_done = true;
            self.dirty = true;
        }
        match m.kind {
            MouseEventKind::Moved => self.pointer_moved(x, y),
            MouseEventKind::ScrollUp => self.wheel(x, y, 1),
            MouseEventKind::ScrollDown => self.wheel(x, y, -1),
            MouseEventKind::Down(MouseButton::Left) => self.click(x, y, 1),
            MouseEventKind::Down(MouseButton::Right) => self.click(x, y, -1),
            MouseEventKind::Drag(MouseButton::Left) => {
                // a scrollbar thumb follows the pointer until the button is released
                if let Some((target, top, len, max)) = self.drag {
                    self.dirty = true;
                    self.scroll_to_row(target, top, len, max, y);
                }
            }
            MouseEventKind::Up(MouseButton::Left) => self.drag = None,
            _ => {}
        }
        if !matches!(m.kind, MouseEventKind::Moved) {
            self.session_sync();
        }
    }

    /// Moves a scrollable to where row `y` of its scrollbar track points.
    fn scroll_to_row(&mut self, target: Scroll, top: u16, len: u16, max: usize, y: u16) {
        let span = len.saturating_sub(1).max(1) as f64;
        let frac = (y.saturating_sub(top) as f64 / span).clamp(0.0, 1.0);
        self.scroll_set(target, (frac * max as f64).round() as usize, max);
    }

    /// Sets a scrollable's position counted from the top (0 = start, `max` = end).
    pub(super) fn scroll_set(&mut self, target: Scroll, pos: usize, max: usize) {
        let pos = pos.min(max);
        match target {
            Scroll::Pane(i, _) => {
                if let Some(p) = self.panes.get_mut(i) {
                    p.scroll_back = max - pos;
                }
            }
            Scroll::ArenaTable(_) => self.arena_table_back = max - pos,
            Scroll::ArenaSummary(_) => self.arena_sum_scroll = pos,
            Scroll::ChatTranscript(_) => self.chat.scroll_back = max - pos,
            Scroll::ChatSide(_) => {
                let cur = self.chat.side_scroll.min(max) as isize;
                self.chat_side_scroll(pos as isize - cur, max);
            }
            Scroll::EvalDetail(_) => self.eval_detail_scroll = pos,
            Scroll::Help(_) | Scroll::Menu => {
                self.menu_scroll_set(target, pos);
            }
            Scroll::Config(_) => {
                if let Some(c) = self.config_view.as_mut() {
                    c.1 = pos;
                }
            }
            Scroll::Models => self.sel = pos.min(self.entries.len().saturating_sub(1)),
            Scroll::EvalTable => {
                let order = self.eval_order();
                if let Some(&i) = order.get(pos) {
                    self.eval.sel = i;
                    self.eval_detail_scroll = 0;
                    self.eval_follow();
                }
            }
            Scroll::Palette => self.chat.palette_sel = pos,
            Scroll::Lab(pane) => self.lab_scroll_set(pane, pos, max),
            Scroll::Settings(pane) => self.settings_scroll_set(pane, pos, max),
        }
    }

    /// Result indices in the order the eval table shows them.
    pub fn eval_order(&self) -> Vec<usize> {
        let r = &self.eval.results;
        let mut order: Vec<usize> = (0..r.len()).collect();
        if let Some((col, desc)) = self.eval_sort {
            let num = |x: Option<f64>| x.unwrap_or(f64::INFINITY);
            order.sort_by(|&a, &b| {
                let (x, y) = (&r[a], &r[b]);
                let o = match col {
                    EvalCol::Model => x.model_id.cmp(&y.model_id),
                    EvalCol::Variant => x.variant.cmp(&y.variant),
                    EvalCol::Ce => x.ce.total_cmp(&y.ce),
                    EvalCol::ValCe => num(x.val_ce).total_cmp(&num(y.val_ce)),
                    EvalCol::Ppl => x.ppl.total_cmp(&y.ppl),
                    EvalCol::Relu => num(x.relu2_active_pct).total_cmp(&num(y.relu2_active_pct)),
                    EvalCol::N64 => num(x.n64_tps).total_cmp(&num(y.n64_tps)),
                    EvalCol::Rdram => num(x.rdram_mb).total_cmp(&num(y.rdram_mb)),
                    EvalCol::Mac => x.mac_tps.total_cmp(&y.mac_tps),
                };
                if desc {
                    o.reverse()
                } else {
                    o
                }
            });
        }
        order
    }

    /// Moves the eval selection by `d` rows of the table as shown.
    pub(super) fn eval_move(&mut self, d: isize) {
        let order = self.eval_order();
        if order.is_empty() {
            return;
        }
        let pos = order.iter().position(|&i| i == self.eval.sel).unwrap_or(0) as isize;
        let next = order[(pos + d).clamp(0, order.len() as isize - 1) as usize];
        if next != self.eval.sel {
            self.eval.sel = next;
            self.eval_detail_scroll = 0;
        }
        self.eval_follow();
    }

    /// In the eval view the model actions (`Space`, the Model menu) are about the model of
    /// the table's cursor row: the highlighted model follows that row.
    pub(super) fn eval_follow(&mut self) {
        if self.view == View::Eval {
            if let Some(m) = self.eval_row_model() {
                self.sel = m;
            }
        }
    }

    /// A click on a column header: ascending, then descending, then the run order again.
    pub(super) fn eval_sort_by(&mut self, col: EvalCol) {
        self.eval_sort = match self.eval_sort {
            Some((c, false)) if c == col => Some((col, true)),
            Some((c, true)) if c == col => None,
            _ => Some((col, false)),
        };
        self.status = match self.eval_sort {
            Some((c, desc)) => format!("eval table sorted by {} ({})", super::eval_view::head_of(c).0, if desc { "descending" } else { "ascending" }),
            None => "eval table in run order".into(),
        };
    }

    /// `o`: sort by the next column.
    pub(super) fn eval_sort_next(&mut self) {
        let next = match self.eval_sort {
            None => Some(EvalCol::ALL[0]),
            Some((c, _)) => EvalCol::ALL.iter().position(|x| *x == c).and_then(|i| EvalCol::ALL.get(i + 1)).copied(),
        };
        self.eval_sort = next.map(|c| (c, false));
        self.status = match self.eval_sort {
            Some((c, _)) => format!("eval table sorted by {} (ascending; O reverses)", super::eval_view::head_of(c).0),
            None => "eval table in run order".into(),
        };
    }

    /// Opens the context menu of a model row at a screen position.
    pub(super) fn open_ctx_menu(&mut self, model: usize, x: u16, y: u16) {
        if model < self.entries.len() {
            self.sel = model;
            self.ctx_menu = Some(CtxMenu { model, sel: 0, x, y });
        }
    }

    pub(super) fn ctx_run(&mut self, i: usize) {
        let Some(m) = self.ctx_menu.take() else { return };
        let Some(e) = self.entries.get(m.model).cloned() else { return };
        self.sel = m.model;
        match i {
            0 => {
                if !e.runnable() {
                    self.status = format!("{} is unsupported", e.id);
                    return;
                }
                match self.view {
                    View::Arena => {
                        let f = self.arena_focus;
                        self.arena_set_model(f, &e.id);
                    }
                    View::Playground => {}
                    _ => self.switch_view(View::Playground),
                }
                self.focus = Focus::Normal;
                self.run_current();
            }
            1 => {
                if e.runnable() {
                    self.switch_view(View::Arena);
                    self.arena_add(&e.id);
                } else {
                    self.status = format!("{} is unsupported", e.id);
                }
            }
            2 => self.switch_view(View::Chat),
            _ => self.config_view = Some((m.model, 0)),
        }
    }

    /// Keys while the model context menu is open. True when consumed.
    pub(super) fn ctx_key(&mut self, k: &KeyEvent) -> bool {
        let Some(m) = self.ctx_menu.as_mut() else { return false };
        match k.code {
            KeyCode::Esc | KeyCode::Char(' ') => self.ctx_menu = None,
            KeyCode::Up => m.sel = m.sel.saturating_sub(1),
            KeyCode::Down => m.sel = (m.sel + 1).min(super::keymap::ID_MODEL_ACTIONS.len() - 1),
            KeyCode::Enter => {
                let sel = m.sel;
                self.ctx_run(sel);
            }
            _ => {}
        }
        true
    }

    /// Keys while the config viewer is open. True when consumed.
    pub(super) fn config_key(&mut self, k: &KeyEvent) -> bool {
        let Some(c) = self.config_view.as_mut() else { return false };
        match k.code {
            KeyCode::Up => c.1 = c.1.saturating_sub(1),
            KeyCode::Down => c.1 += 1,
            KeyCode::PageUp => c.1 = c.1.saturating_sub(10),
            KeyCode::PageDown => c.1 += 10,
            KeyCode::Home => c.1 = 0,
            _ => self.config_view = None,
        }
        true
    }

    fn click(&mut self, x: u16, y: u16, d: i32) {
        let Some(hit) = self.hit_at(x, y) else {
            // a part of a pane that does nothing else: the pane takes the focus
            if self.mem_warn.is_none() {
                let pane = self.regions.borrow().pane_at(x, y);
                if let Some(f) = pane {
                    self.chat_side_commit();
                    self.set_focus(f);
                }
            }
            return;
        };
        if self.mem_warn.is_some() {
            // the memory warning blocks everything but its own choices
            if let Hit::MemChoice(i) = hit {
                self.mem_choose(i);
            }
            return;
        }
        let now = Instant::now();
        let double = d > 0 && matches!(&self.last_click, Some((t, h)) if *h == hit && now.duration_since(*t) <= self.double_click);
        self.last_click = if double { None } else { Some((now, hit.clone())) };
        match hit {
            Hit::Scrollbar { target, top, len, max } => {
                self.drag = Some((target, top, len, max));
                self.scroll_to_row(target, top, len, max, y);
            }
            Hit::Backdrop(Overlay::Ctx) => self.ctx_menu = None,
            Hit::CtxItem(i) => self.ctx_run(i),
            Hit::Backdrop(Overlay::Config) => self.config_view = None,
            Hit::Backdrop(Overlay::Mem) | Hit::MemChoice(_) => {}
            // SEAM (shell to menus): everything of the menu bar and the key reference
            Hit::Backdrop(Overlay::Menu) | Hit::Backdrop(Overlay::Help) | Hit::Backdrop(Overlay::About) | Hit::MenuItem(_) | Hit::Menu(_) | Hit::MenuEntry(_) => {
                self.menu_click(&hit, d);
            }
            Hit::Backdrop(Overlay::Palette) => self.focus = Focus::Prompt,
            Hit::Backdrop(Overlay::Flag) => self.flag.dialog = None,
            Hit::FlagRow(i) => self.flag_dialog_activate(i, d),
            Hit::OverlayBody(_) => {}
            Hit::PaletteItem(i) => {
                self.chat.palette_sel = i;
                if self.focus == Focus::Palette {
                    self.on_key(KeyEvent::new(KeyCode::Enter, KeyModifiers::NONE));
                }
            }
            Hit::Hint(code, mods) => self.on_key(KeyEvent::new(code, mods)),
            Hit::Lab(h) => self.lab_click(h, x, y, d, double),
            // the memory readout: the until-exit policy, default, off, enforce (as Ctrl-G)
            Hit::Mem => self.mem_cycle(),
            Hit::Setting(_) | Hit::SettingGroup(_) | Hit::Profile(_) => {
                self.settings_click(&hit, d, double);
            }
            other => {
                // a click elsewhere saves an open sidebar edit, as leaving a field does
                let was_editing = self.focus == Focus::SideEdit;
                self.chat_side_commit();
                match other {
                    Hit::Tab(v) => self.switch_view(v),
                    Hit::Model(i) => {
                        if d < 0 {
                            // right click: what can be done with this model
                            self.open_ctx_menu(i, x, y);
                        } else if i < self.entries.len() {
                            self.sel = i;
                            // a click on a row gives its pane the keyboard
                            if matches!(self.view, View::Playground | View::Arena) {
                                self.set_focus(Focus::Normal);
                            }
                            // a double click runs the model in the current view
                            if double && !self.busy() && self.entries[i].runnable() {
                                self.run_stop();
                            }
                        }
                    }
                    Hit::Pane(i) => {
                        if i < self.arena.len() {
                            self.arena_focus = i;
                            if double {
                                self.arena_zoom = !self.arena_zoom;
                            }
                        }
                    }
                    Hit::Slot { slot, part } => match part {
                        SlotPart::Focus => self.arena_focus = slot.min(self.arena.len().saturating_sub(1)),
                        SlotPart::Quant => self.arena_cycle_quant(slot, d),
                        SlotPart::K => self.arena_cycle_k(slot, d),
                        SlotPart::Left => self.arena_move(slot, -1),
                        SlotPart::Right => self.arena_move(slot, 1),
                        SlotPart::Remove => self.arena_remove(slot),
                    },
                    Hit::SlotAdd => {
                        self.press(KeyCode::Char('+'), KeyModifiers::NONE, Focus::Normal);
                    }
                    Hit::ArenaTab(nway) => {
                        self.arena_nway = Some(nway);
                        self.arena_table_back = 0;
                    }
                    Hit::EvalHeader(col) => self.eval_sort_by(col),
                    Hit::Input { which, x0, skipped } => {
                        let col = x.saturating_sub(x0) as usize + skipped;
                        match which {
                            InputBox::Prompt => {
                                self.focus = Focus::Prompt;
                                self.input.set_cursor_col(col);
                            }
                            InputBox::ChatMsg => {
                                self.focus = Focus::Prompt;
                                self.chat.input.set_cursor_col(col);
                            }
                            InputBox::Path => {
                                self.focus = Focus::Path;
                                self.path_input.set_cursor_col(col);
                            }
                            InputBox::Lab => self.lab.edit.set_cursor_col(col),
                        }
                    }
                    Hit::SideRow(i) => {
                        if self.focus == Focus::Side && self.chat.side_sel == i && !was_editing {
                            // the selected row: left click is Enter, right click steps back
                            let code = if d > 0 { KeyCode::Enter } else { KeyCode::Left };
                            self.on_key(KeyEvent::new(code, KeyModifiers::NONE));
                        } else {
                            self.focus = Focus::Side;
                            self.chat.side_sel = i;
                        }
                    }
                    Hit::EvalRow(i) => {
                        if i < self.eval.results.len() {
                            self.eval.sel = i;
                            self.eval_detail_scroll = 0;
                            self.eval_follow();
                            // a click on a row gives its pane the keyboard
                            self.set_focus(Focus::Table);
                            if d < 0 {
                                // right click: what can be done with the row's model
                                self.open_ctx_menu(self.sel, x, y);
                            }
                        }
                    }
                    Hit::RunStop => self.run_stop(),
                    Hit::Hint(code, mods) => self.on_key(KeyEvent::new(code, mods)),
                    Hit::MenuButton => {
                        self.menu_click(&Hit::MenuButton, d);
                    }
                    Hit::FlagTurn { turn, good } => {
                        let label = if good { tachibana::flag::Label::Good } else { tachibana::flag::Label::Bad };
                        self.flag_chat(tachibana::flag::Scope::Reply, Some(turn), tachibana::flag::Verdict::new(label));
                    }
                    Hit::FlagPane { good, .. } => self.flag_pane(if good { tachibana::flag::Label::Good } else { tachibana::flag::Label::Bad }),
                    Hit::ArenaWin(i) => self.arena_pick(i),
                    Hit::FlagRow(_) => {}
                    Hit::Lab(_) | Hit::Backdrop(_) | Hit::OverlayBody(_) | Hit::MenuItem(_) | Hit::PaletteItem(_) | Hit::MemChoice(_) | Hit::CtxItem(_) | Hit::Scrollbar { .. } | Hit::Mem => {}
                    // SEAM (shell to menus): a control of the strip; left click forward, right click back
                    Hit::Strip(id) => {
                        self.strip_do(id, d);
                    }
                    // handled above: the menus and the settings tab
                    Hit::Menu(_) | Hit::MenuEntry(_) | Hit::Setting(_) | Hit::SettingGroup(_) | Hit::Profile(_) => {}
                }
            }
        }
    }

    /// Scrolls an output pane by `delta` lines (positive: towards older output), within
    /// what the last frame could show.
    pub(super) fn scroll_pane(&mut self, i: usize, delta: isize) {
        let max = self.pane_max(i).unwrap_or(usize::MAX / 4);
        if let Some(p) = self.panes.get_mut(i) {
            adjust(&mut p.scroll_back, max, delta);
        }
    }

    /// `d` is +1 for wheel up (towards older output / the top of a list).
    fn wheel(&mut self, x: u16, y: u16, d: i32) {
        if self.mem_warn.is_some() {
            return;
        }
        let (scroll, hit) = {
            let r = self.regions.borrow();
            (r.scroll_at(x, y), r.hit_at(x, y))
        };
        // a stepper of the strip (or of the inspector) steps with the wheel; a toggle or a
        // button does not: either would fire whichever way the wheel turned
        if let Some(Hit::Strip(id)) = hit {
            let stepper = self.strip_now(self.layout.strip.width).iter().chain(self.sampling_items().iter()).any(|it| it.id == id && it.kind == StripKind::Stepper);
            if stepper {
                self.strip_do(id, d);
            }
            return;
        }
        let Some(s) = scroll else { return };
        let step = 3 * d as isize;
        match s {
            Scroll::Pane(i, max) => {
                if let Some(p) = self.panes.get_mut(i) {
                    adjust(&mut p.scroll_back, max, step);
                }
            }
            Scroll::ArenaTable(max) => adjust(&mut self.arena_table_back, max, step),
            Scroll::ArenaSummary(max) => adjust(&mut self.arena_sum_scroll, max, -step),
            Scroll::Config(max) => {
                if let Some(c) = self.config_view.as_mut() {
                    adjust(&mut c.1, max, -step);
                }
            }
            Scroll::ChatTranscript(max) => adjust(&mut self.chat.scroll_back, max, step),
            Scroll::ChatSide(max) => {
                // on the selected row's value the wheel changes the value; elsewhere it scrolls
                if self.focus == Focus::Side {
                    if let Some(Hit::SideRow(i)) = hit {
                        if i == self.chat.side_sel && self.chat_wheel_adjust(i, d) {
                            return;
                        }
                    }
                }
                self.chat_side_scroll(-step, max);
            }
            Scroll::EvalTable => self.eval_move(-(d as isize)),
            Scroll::EvalDetail(max) => adjust(&mut self.eval_detail_scroll, max, -step),
            Scroll::Models => {
                if !self.entries.is_empty() {
                    self.sel = (self.sel as isize - d as isize).clamp(0, self.entries.len() as isize - 1) as usize;
                }
            }
            Scroll::Help(_) | Scroll::Menu => {
                self.menu_wheel(s, d);
            }
            Scroll::Palette => {
                let n = self.chat_palette_len().max(1);
                self.chat.palette_sel = (self.chat.palette_sel as isize - step).clamp(0, n as isize - 1) as usize;
            }
            Scroll::Lab(pane) => self.lab_wheel(pane, d),
            Scroll::Settings(pane) => {
                self.settings_wheel(pane, d);
            }
        }
    }

    /// Whether a sidebar field steps with the wheel (numbers and cycles; not toggles, text
    /// or actions).
    pub(super) fn wheel_adjustable(f: &Field) -> bool {
        matches!(f, Field::CtxCap | Field::KvMode | Field::History | Field::ReplyCap | Field::StopMode | Field::Card | Field::Seed | Field::Aff | Field::Trust | Field::Play | Field::Wired | Field::Mood)
    }
}
