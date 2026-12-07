//! Mouse support. While a frame is drawn, every clickable or scrollable area is recorded
//! with what it does (`Regions`); the handler looks the pointer up in that list, so input
//! handling never re-derives the layout. Overlays are drawn last and so win.
//!
//! Clicks that have a keyboard equivalent are dispatched as that key (`press`), which keeps
//! one code path per action.

use super::chat_view::Field;
use super::{App, Focus, JobKind, LineEdit, View};
use crossterm::event::{KeyCode, KeyEvent, KeyModifiers, MouseButton, MouseEvent, MouseEventKind};
use ratatui::layout::Rect;
use std::time::{Duration, Instant};
use unicode_width::UnicodeWidthChar;

/// Two clicks on the same thing within this long are a double click.
const DOUBLE_CLICK: Duration = Duration::from_millis(400);

/// A control of the controls strip.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Ctl {
    Chat,
    Temp,
    TopP,
    Max,
    SeedMode,
    Seed,
    Quant,
    TopK,
    Pace,
    Heat,
}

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
    /// The model context menu.
    Ctx,
    /// The model config viewer.
    Config,
    /// The flag dialog of the chat view.
    Flag,
}

/// The parts of an arena slot chip.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SlotPart {
    Focus,
    Quant,
    K,
    /// Move the slot one place left / right (shown on the focused chip).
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
    /// A button of the lab's control line (`lab::BTN_*`).
    Btn(u8),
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
    /// The memory-guard segment of the status line: cycles the until-exit policy.
    Mem,
}

/// The context menu of a model row.
pub struct CtxMenu {
    pub model: usize,
    pub sel: usize,
    pub x: u16,
    pub y: u16,
}

pub const CTX_ITEMS: [&str; 4] = ["Run here", "Add to arena", "Open in chat", "Show config"];

/// What a click on a region does.
#[derive(Debug, Clone, PartialEq)]
pub enum Hit {
    Tab(View),
    Model(usize),
    /// The A / B column of a model row in the arena.
    ArenaSlot { model: usize, slot: usize },
    /// The + column of a model row in the arena: add it as a new slot.
    ArenaAdd(usize),
    /// An arena pane: a click focuses its slot, a double click zooms it.
    Pane(usize),
    /// A part of a slot chip.
    Slot { slot: usize, part: SlotPart },
    /// The "+ add" chip.
    SlotAdd,
    /// The PAIR (false) / N-WAY (true) tabs of the token table.
    ArenaTab(bool),
    /// A choice of the memory warning.
    MemChoice(usize),
    CtxItem(usize),
    EvalHeader(EvalCol),
    /// A scrollbar: the track starts at row `top` and is `len` rows; position 0..=`max`.
    Scrollbar { target: Scroll, top: u16, len: u16, max: usize },
    Ctl(Ctl),
    /// A text box: `x0` is the first text column and `skipped` the columns scrolled off.
    Input { which: InputBox, x0: u16, skipped: usize },
    /// The eval FILES panel (opens the add-file box).
    EvalFiles,
    SideRow(usize),
    EvalRow(usize),
    RunStop,
    MenuButton,
    MenuItem(usize),
    PaletteItem(usize),
    /// An entry of the hints line: a click sends this key in the current focus.
    Hint(KeyCode, KeyModifiers),
    /// The `[+]` / `[-]` marker on a chat turn's stats line: flag that reply good / bad.
    FlagTurn { turn: usize, good: bool },
    /// The `[+]` / `[-]` marker of a playground output: flag the generation.
    FlagPane { pane: usize, good: bool },
    /// The `[win]` marker of an arena pane: that slot is the winner.
    ArenaWin(usize),
    /// A row of the flag dialog.
    FlagRow(usize),
    /// Something of the lab view.
    Lab(LabHit),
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
}

#[derive(Default)]
pub struct Regions {
    pub hits: Vec<(Rect, Hit)>,
    pub scrolls: Vec<(Rect, Scroll)>,
}

fn inside(r: &Rect, x: u16, y: u16) -> bool {
    x >= r.x && x < r.x.saturating_add(r.width) && y >= r.y && y < r.y.saturating_add(r.height)
}

impl Regions {
    pub fn clear(&mut self) {
        self.hits.clear();
        self.scrolls.clear();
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

/// What a menu entry does.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Act {
    /// The key, typed in the given focus.
    Key(KeyCode, KeyModifiers, Focus),
    View(View),
    RunStop,
    Mouse,
    Quit,
}

pub struct MenuItem {
    pub label: String,
    pub key: &'static str,
    pub act: Act,
}

fn adjust(v: &mut usize, max: usize, delta: isize) {
    *v = ((*v).min(max) as isize + delta).clamp(0, max as isize) as usize;
}

impl App {
    /// The label of the run / stop button for the current state.
    pub fn run_label(&self) -> &'static str {
        if self.busy() {
            return "■ STOP";
        }
        match self.view {
            View::Playground => "▶ RUN",
            View::Arena => {
                if self.arena.len() == 2 {
                    "▶ RUN BOTH"
                } else {
                    "▶ RUN ALL"
                }
            }
            View::Chat => "▶ SEND",
            View::Eval => "▶ RUN EVAL",
            View::Lab => "▶ RUN OP",
        }
    }

    /// Runs a key as if it had been typed in `focus`, then gives the focus back unless the
    /// key moved it. Mouse and menu actions go through here, so they cannot drift from the
    /// keyboard.
    pub(super) fn press(&mut self, code: KeyCode, mods: KeyModifiers, focus: Focus) {
        let prev = self.focus;
        self.focus = focus;
        self.on_key(KeyEvent::new(code, mods));
        if self.focus == focus && prev != focus && matches!(prev, Focus::Prompt | Focus::Side) {
            self.focus = prev;
        }
    }

    pub(super) fn switch_view(&mut self, v: View) {
        self.menu = None;
        if self.view == v {
            return;
        }
        if self.busy() && self.job.as_ref().map(|j| j.kind) != Some(JobKind::Eval) {
            self.cancel_job();
        }
        if self.view == View::Arena {
            self.arena_left();
        }
        match v {
            View::Chat => self.open_chat(),
            View::Arena => {
                self.view = v;
                self.focus = Focus::Normal;
                self.default_arena_slots();
            }
            View::Playground | View::Eval => {
                self.view = v;
                self.focus = Focus::Normal;
            }
            View::Lab => {
                self.view = v;
                self.focus = Focus::Normal;
                self.lab_enter();
            }
        }
        // the status line shows the policy in force for the view now in front
        if self.view != View::Lab {
            self.mem_refresh();
        }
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

    pub(super) fn toggle_mouse(&mut self) {
        self.mouse_capture = !self.mouse_capture;
        self.status = if self.mouse_capture { "mouse on: click and scroll (F2 turns it off)".into() } else { "mouse off: the terminal's own text selection works again (F2 turns it back on)".into() };
    }

    fn menu_run(&mut self, i: usize) {
        let items = self.menu_items();
        self.menu = None;
        let Some(it) = items.get(i) else { return };
        match it.act {
            Act::Key(code, mods, focus) => self.press(code, mods, focus),
            Act::View(v) => self.switch_view(v),
            Act::RunStop => self.run_stop(),
            Act::Mouse => self.toggle_mouse(),
            Act::Quit => {
                self.cancel_job();
                self.quit = true;
            }
        }
    }

    /// Keys while the menu is open. Returns true when the key was consumed.
    pub(super) fn menu_key(&mut self, k: &KeyEvent) -> bool {
        let Some(sel) = self.menu else { return false };
        let n = self.menu_items().len().max(1);
        match k.code {
            KeyCode::Esc | KeyCode::F(1) => self.menu = None,
            KeyCode::Up => self.menu = Some(sel.saturating_sub(1)),
            KeyCode::Down => self.menu = Some((sel + 1).min(n - 1)),
            KeyCode::PageUp | KeyCode::Home => self.menu = Some(0),
            KeyCode::PageDown | KeyCode::End => self.menu = Some(n - 1),
            KeyCode::Enter => self.menu_run(sel),
            _ => {}
        }
        true
    }

    /// A control of the strip: `d > 0` forward (left click, wheel up), `d < 0` back.
    fn ctl(&mut self, c: Ctl, d: i32) {
        let key = |up: char, down: char| if d > 0 { up } else { down };
        let ch = match c {
            Ctl::Chat => {
                if d > 0 {
                    self.switch_view(View::Chat);
                } else {
                    self.switch_view(View::Playground);
                }
                return;
            }
            Ctl::Temp => key('t', 'T'),
            Ctl::TopP => key('p', 'P'),
            Ctl::Max => key('m', 'M'),
            Ctl::Seed => key('s', 'S'),
            Ctl::SeedMode => 'z',
            Ctl::Quant => 'q',
            Ctl::TopK => {
                self.cycle_k_by(if d > 0 { 1 } else { -1 });
                return;
            }
            Ctl::Pace => 'n',
            Ctl::Heat => 'h',
        };
        self.press(KeyCode::Char(ch), KeyModifiers::NONE, Focus::Normal);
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
        match m.kind {
            MouseEventKind::ScrollUp => {
                self.dirty = true;
                self.wheel(x, y, 1)
            }
            MouseEventKind::ScrollDown => {
                self.dirty = true;
                self.wheel(x, y, -1)
            }
            MouseEventKind::Down(MouseButton::Left) => {
                self.dirty = true;
                self.click(x, y, 1)
            }
            MouseEventKind::Down(MouseButton::Right) => {
                self.dirty = true;
                self.click(x, y, -1)
            }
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
            Scroll::Help(_) => self.help_scroll = pos,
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
                }
            }
            Scroll::Palette => self.chat.palette_sel = pos,
            Scroll::Menu => self.menu = Some(pos),
            Scroll::Lab(_) => {}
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
    }

    /// A click on a column header: ascending, then descending, then the run order again.
    pub(super) fn eval_sort_by(&mut self, col: EvalCol) {
        self.eval_sort = match self.eval_sort {
            Some((c, false)) if c == col => Some((col, true)),
            Some((c, true)) if c == col => None,
            _ => Some((col, false)),
        };
        self.status = match self.eval_sort {
            Some((c, desc)) => format!("eval table sorted by {} ({})", c.label(), if desc { "descending" } else { "ascending" }),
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
            Some((c, _)) => format!("eval table sorted by {} (ascending; O reverses)", c.label()),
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
            KeyCode::Down => m.sel = (m.sel + 1).min(CTX_ITEMS.len() - 1),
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
        let Some(hit) = self.hit_at(x, y) else { return };
        if self.mem_warn.is_some() {
            // the memory warning blocks everything but its own choices
            if let Hit::MemChoice(i) = hit {
                self.mem_choose(i);
            }
            return;
        }
        let now = Instant::now();
        let double = d > 0 && matches!(&self.last_click, Some((t, h)) if *h == hit && now.duration_since(*t) <= DOUBLE_CLICK);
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
            Hit::Backdrop(Overlay::Menu) => self.menu = None,
            Hit::Backdrop(Overlay::Help) => self.help = false,
            Hit::Backdrop(Overlay::Palette) => self.focus = Focus::Prompt,
            Hit::Backdrop(Overlay::Flag) => self.flag.dialog = None,
            Hit::FlagRow(i) => self.flag_dialog_activate(i, d),
            Hit::OverlayBody(_) => {}
            Hit::MenuItem(i) => self.menu_run(i),
            Hit::PaletteItem(i) => {
                self.chat.palette_sel = i;
                if self.focus == Focus::Palette {
                    self.on_key(KeyEvent::new(KeyCode::Enter, KeyModifiers::NONE));
                }
            }
            Hit::Hint(code, mods) => self.on_key(KeyEvent::new(code, mods)),
            Hit::Lab(h) => self.lab_click(h, x, y, d, double),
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
                            // a double click runs the model in the current view
                            if double && !self.busy() && self.entries[i].runnable() {
                                self.run_stop();
                            }
                        }
                    }
                    Hit::ArenaAdd(model) => {
                        if let Some((id, true)) = self.entries.get(model).map(|e| (e.id.clone(), e.runnable())) {
                            self.sel = model;
                            self.arena_add(&id);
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
                    Hit::ArenaSlot { model, slot } => {
                        if model < self.entries.len() {
                            self.sel = model;
                            self.press(KeyCode::Char(if slot == 0 { 'a' } else { 'b' }), KeyModifiers::NONE, Focus::Normal);
                        }
                    }
                    Hit::Ctl(c) => self.ctl(c, d),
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
                    Hit::EvalFiles => self.focus = Focus::Path,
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
                        }
                    }
                    Hit::RunStop => self.run_stop(),
                    Hit::Hint(code, mods) => self.on_key(KeyEvent::new(code, mods)),
                    Hit::MenuButton => self.menu = if self.menu.is_some() { None } else { Some(0) },
                    Hit::FlagTurn { turn, good } => {
                        let label = if good { tachibana::flag::Label::Good } else { tachibana::flag::Label::Bad };
                        self.flag_chat(tachibana::flag::Scope::Reply, Some(turn), tachibana::flag::Verdict::new(label));
                    }
                    Hit::FlagPane { good, .. } => self.flag_pane(if good { tachibana::flag::Label::Good } else { tachibana::flag::Label::Bad }),
                    Hit::ArenaWin(i) => self.arena_pick(i),
                    Hit::FlagRow(_) => {}
                    Hit::Lab(_) | Hit::Backdrop(_) | Hit::OverlayBody(_) | Hit::MenuItem(_) | Hit::PaletteItem(_) | Hit::MemChoice(_) | Hit::CtxItem(_) | Hit::Scrollbar { .. } => {}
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
        let Some(s) = scroll else {
            // numeric controls of the strip step with the wheel
            if let Some(Hit::Ctl(c)) = hit {
                if matches!(c, Ctl::Temp | Ctl::TopP | Ctl::Max | Ctl::Seed) {
                    self.ctl(c, d);
                }
            }
            return;
        };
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
            Scroll::Help(max) => adjust(&mut self.help_scroll, max, -step),
            Scroll::Palette => {
                let n = self.chat_palette_len().max(1);
                self.chat.palette_sel = (self.chat.palette_sel as isize - step).clamp(0, n as isize - 1) as usize;
            }
            Scroll::Menu => {
                if let Some(sel) = self.menu {
                    let n = self.menu_items().len().max(1) as isize;
                    self.menu = Some((sel as isize - d as isize).clamp(0, n - 1) as usize);
                }
            }
            Scroll::Lab(pane) => self.lab_wheel(pane, d),
        }
    }

    /// Whether a sidebar field steps with the wheel (numbers and cycles; not toggles, text
    /// or actions).
    pub(super) fn wheel_adjustable(f: &Field) -> bool {
        matches!(f, Field::CtxCap | Field::KvMode | Field::History | Field::ReplyCap | Field::StopMode | Field::Card | Field::Seed | Field::Aff | Field::Trust | Field::Play | Field::Wired | Field::Mood)
    }
}
