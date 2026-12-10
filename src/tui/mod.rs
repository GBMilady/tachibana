//! The NAVI terminal: model browser, streaming playground, A/B arena, multi-turn chat and
//! eval suite.
//! The app is a client of the bus: a run, a chat turn, an eval suite and every op of the lab
//! is a call (`client.rs`), and what happens arrives as events, which `App::drain` hands to
//! the views. Nothing here loads a model, generates, or starts a thread.

mod arena;
mod chat_view;
mod chrome;
mod client;
mod eval_view;
mod flag_view;
mod glyph;
mod inspector;
mod keymap;
mod lab;
mod lab_form;
mod lab_render;
mod menu;
mod models_panel;
mod mouse;
mod playground;
mod run_flags;
mod settings_view;
mod theme;
mod ui;
mod web_bridge;
mod widgets;

pub use eval_view::EvalState;
pub use playground::{Pane, StopReason, Tok};

use anyhow::{bail, Result};
use crossterm::event::{self, DisableBracketedPaste, DisableMouseCapture, EnableBracketedPaste, EnableMouseCapture, Event, KeyCode, KeyEvent, KeyEventKind, KeyModifiers};
use crossterm::execute;
use tachibana::bus;
use tachibana::ops::{guard, Ctx};
use tachibana::resources::Governor;
use tachibana::registry::{self, Entry};
use tachibana::settings::{self, Settings};
use tachibana::tok::Tokenizer;
use ratatui::layout::Rect;
use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::{Duration, Instant};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum View {
    Playground,
    Arena,
    Chat,
    Eval,
    /// The lab: every op of the registry behind one generated form.
    Lab,
    /// The settings tab: the sixth tab and the `6` key (`settings_view.rs` draws its body).
    Settings,
}

impl View {
    /// Every view, in tab order.
    pub const ALL: [View; 6] = [View::Playground, View::Arena, View::Chat, View::Eval, View::Lab, View::Settings];

    /// The place of the view in tab order (`View::ALL`).
    pub fn index(self) -> usize {
        match self {
            View::Playground => 0,
            View::Arena => 1,
            View::Chat => 2,
            View::Eval => 3,
            View::Lab => 4,
            View::Settings => 5,
        }
    }

    /// The name on the tab: the view's name in the table every front end shares.
    pub fn name(self) -> &'static str {
        tachibana::ui::VIEWS[self.index()].name
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Focus {
    Normal,
    Prompt,
    Path,
    /// Chat view: the STATE sidebar.
    Side,
    /// Chat view: editing a sidebar field inline.
    SideEdit,
    /// Chat view: the special-token palette.
    Palette,
    /// Lab view: the argument form (the op browser is `Normal`).
    LabForm,
    /// Lab view: the result panel.
    LabResult,
    /// Lab view: the jobs panel.
    LabJobs,
    /// Lab view: typing into a field, a path or the picker.
    LabEdit,
    /// Playground: the output pane (PgUp, PgDn, Home and End scroll it).
    Output,
    /// Every view: the strip of controls above the status line (`App::strip_sel` is the
    /// focused control).
    Strip,
    /// Arena: the token table. Eval: the results table.
    Table,
    /// Eval: the detail of the selected row.
    Detail,
    /// Settings: the list of settings (the groups column is `Normal`).
    Settings,
    /// Settings: editing a number, a text or a path in place.
    SettingsEdit,
}

/// The precision a side runs in, as the strip's control and an arena slot hold it. The
/// bus takes it as a word (`fp32`, `n64`); `label` is what the settings table shows for the
/// two values of "Precision" (`tests::rules` holds the two against each other).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum QuantMode {
    FP32,
    N64,
}

impl QuantMode {
    pub fn label(&self) -> &'static str {
        match self {
            QuantMode::FP32 => "FP32",
            QuantMode::N64 => "N64-QAT",
        }
    }
}

/// How many rows the chrome takes (the "Density" setting): `Auto` shows the tab info row
/// from 30 rows up, `Compact` never, `Roomy` also adds a blank row under the menu bar from
/// 40 rows up.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Density {
    #[default]
    Auto,
    Compact,
    Roomy,
}

/// When a balloon opens (the "Balloon help" setting).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Balloons {
    /// When the pointer rests on something, and on `?` / `F9`.
    #[default]
    HoverAndKey,
    /// On `?` / `F9` only.
    KeyOnly,
    Off,
}

/// The columns of a view, by the width of the terminal.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Cols {
    /// 160 columns and up: pick / work / inspect.
    Three,
    /// 100 to 159: pick / work.
    Two,
    /// Below 100: a narrower pick column; a second side column becomes a popup.
    TwoNarrow,
}

impl Cols {
    pub fn of(width: u16) -> Cols {
        if width >= 160 {
            Cols::Three
        } else if width >= 100 {
            Cols::Two
        } else {
            Cols::TwoNarrow
        }
    }
}

/// Where the parts of the screen are in one frame. `ui::layout` computes it, once, at the
/// start of `ui::draw`, and keeps it in `App::layout`: a view is handed `body` and reads
/// the rest there (`app.layout.cols`, `app.layout.tall`), also from its key handlers, where
/// it is the layout of the last frame drawn.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Layout {
    /// Row 0: the lamp, the wordmark, the menus, the run button, the live readout.
    pub menu: Rect,
    /// The tabs, their info line when `tall`, and the tab rule (its last row).
    pub tabs: Rect,
    /// The view.
    pub body: Rect,
    /// The view's adjustable values and file-level actions.
    pub strip: Rect,
    /// The message, and the keys of the focused pane at its right end.
    pub status: Rect,
    /// The tab info line is shown.
    pub tall: bool,
    pub cols: Cols,
}

/// What kind of message the status line holds.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StatusKind {
    Plain,
    Warn,
    Error,
}

#[derive(Default)]
pub struct LineEdit {
    pub text: String,
    /// Byte offset of the cursor.
    pub cursor: usize,
}

impl LineEdit {
    fn set(&mut self, s: &str) {
        self.text = s.to_string();
        self.cursor = self.text.len();
    }
    fn insert(&mut self, s: &str) {
        self.text.insert_str(self.cursor, s);
        self.cursor += s.len();
    }
    fn left(&mut self) {
        if let Some((i, _)) = self.text[..self.cursor].char_indices().next_back() {
            self.cursor = i;
        }
    }
    fn right(&mut self) {
        if let Some(c) = self.text[self.cursor..].chars().next() {
            self.cursor += c.len_utf8();
        }
    }
    fn backspace(&mut self) {
        if let Some((i, _)) = self.text[..self.cursor].char_indices().next_back() {
            self.text.replace_range(i..self.cursor, "");
            self.cursor = i;
        }
    }
    fn delete(&mut self) {
        if let Some(c) = self.text[self.cursor..].chars().next() {
            self.text.replace_range(self.cursor..self.cursor + c.len_utf8(), "");
        }
    }
    fn delete_word(&mut self) {
        let head = &self.text[..self.cursor];
        let trimmed = head.trim_end();
        let start = trimmed.rfind(char::is_whitespace).map(|i| i + 1).unwrap_or(0);
        self.text.replace_range(start..self.cursor, "");
        self.cursor = start;
    }
    fn key(&mut self, k: &KeyEvent) {
        let ctrl = k.modifiers.contains(KeyModifiers::CONTROL);
        match k.code {
            KeyCode::Char('u') if ctrl => {
                self.text.clear();
                self.cursor = 0;
            }
            KeyCode::Char('w') if ctrl => self.delete_word(),
            KeyCode::Char('a') if ctrl => self.cursor = 0,
            KeyCode::Char('e') if ctrl => self.cursor = self.text.len(),
            KeyCode::Char(c) if !ctrl => {
                let mut b = [0u8; 4];
                self.insert(c.encode_utf8(&mut b));
            }
            KeyCode::Left => self.left(),
            KeyCode::Right => self.right(),
            KeyCode::Home => self.cursor = 0,
            KeyCode::End => self.cursor = self.text.len(),
            KeyCode::Backspace => self.backspace(),
            KeyCode::Delete => self.delete(),
            _ => {}
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum JobKind {
    Playground,
    Arena,
    Eval,
    Chat,
}

/// A built-in prompt of the models root, as `prompts` lists it.
pub struct Preset {
    pub id: String,
    pub category: String,
    /// `chat` for a prompt that carries the chat template already.
    pub mode: String,
    pub text: String,
}

/// What a view has going on the bus that the run button stops: the shell knows its kind and
/// which one it is (a later run has a later id); the view holds the ids of the bus.
struct Job {
    id: u64,
    kind: JobKind,
}

/// While this lives, the text of a `warn` verdict of the memory governor is not written to
/// stderr, where it would go across the screen the TUI owns: the app shows a warning when
/// its `warning` event arrives on the topic `resources` (`App::drain`). Dropping it gives
/// stderr back. The sink is process-wide (`guard::set_warning_sink`).
struct WarningSink;

impl WarningSink {
    fn install() -> Self {
        guard::set_warning_sink(Some(Box::new(|_message: &str| {})));
        WarningSink
    }
}

impl Drop for WarningSink {
    fn drop(&mut self) {
        guard::set_warning_sink(None);
    }
}

/// A governor warning as one status line: what was let through and by how much it is
/// short, which is what the full sentence says after its numbers (a status line shows its
/// first hundred or so characters). A message that does not read that way is shown whole.
fn warning_line(message: &str) -> String {
    let what = message.split('"').nth(1);
    let short = message.split("short by ").nth(1).and_then(|rest| rest.split(". ").next());
    match (what, short) {
        (Some(what), Some(short)) if !what.is_empty() => format!("memory guard: {what} is short by {short}; going ahead (policy warn), it may swap"),
        _ => message.to_string(),
    }
}

pub struct App {
    pub root: PathBuf,
    pub tok: Arc<Tokenizer>,
    pub entries: Vec<Entry>,
    pub sel: usize,
    pub view: View,
    pub focus: Focus,
    pub input: LineEdit,
    pub path_input: LineEdit,
    pub temperature: f32,
    pub top_p: f32,
    pub max_tokens: usize,
    pub seed: u64,
    /// "Random seed every run", per view (indexed by `view_idx`). Chat defaults to on.
    pub seed_random: [bool; 6],
    pub qat: bool,
    pub k_override: Option<usize>,
    pub n64_pace: bool,
    pub heat: bool,
    pub help: bool,
    /// Lines the help overlay is scrolled down.
    pub help_scroll: usize,
    /// The actions menu (F1 or the title-bar button): the selected entry while it is open.
    pub menu: Option<usize>,
    /// Whether the app asks the terminal for mouse events (F2). Off, the terminal's own
    /// text selection works.
    pub mouse_capture: bool,
    /// Clickable and scrollable areas of the last frame drawn.
    pub regions: std::cell::RefCell<mouse::Regions>,
    /// Rows the arena token table is scrolled up from its end.
    pub arena_table_back: usize,
    /// Lines the eval detail panel is scrolled down.
    pub eval_detail_scroll: usize,
    /// The last left click, to recognise a double click.
    last_click: Option<(Instant, mouse::Hit)>,
    pub presets: Vec<Preset>,
    pub preset_idx: Option<usize>,
    /// Output panes: the playground uses the first; the arena one per slot (never fewer
    /// than two, so the first two can always be indexed).
    pub panes: Vec<Pane>,
    /// Arena slots, in order: any number of them.
    pub arena: Vec<arena::Slot>,
    /// The focused arena slot.
    pub arena_focus: usize,
    /// The reference slot of the pair the token table compares with the focused one.
    pub arena_ref: usize,
    /// The focused pane fills the grid.
    pub arena_zoom: bool,
    /// Token table mode: `Some(true)` N-way summary, `Some(false)` one pair, `None` picks
    /// by the number of slots.
    pub arena_nway: Option<bool>,
    /// Slots of the last arena run (the panes the summary covers).
    pub arena_run: usize,
    /// Rows the N-way summary is scrolled down.
    pub arena_sum_scroll: usize,
    /// An ask-first budget on top of the memory governor: bytes an arena run may load
    /// before the dialog comes up (`TACHIBANA_MEM_LIMIT_MB`; unset: the governor decides).
    pub mem_limit: u64,
    /// "Run anyway" until the arena view is left: the arena scope's policy is off.
    pub mem_session_ok: bool,
    /// "Run anyway" until the process exits: the governor's process policy is off.
    pub mem_exit_ok: bool,
    /// "Run anyway" for the next run only: its loads carry an invocation override.
    mem_run_ok: bool,
    /// The memory dialog, while it is waiting for an answer.
    pub mem_warn: Option<arena::MemWarn>,
    /// The warning the status line is showing, and the run that was current when it was
    /// raised. That run's own progress lines do not replace it; anything else that sets
    /// the status does, a later run's progress included.
    mem_notice: Option<(String, Option<u64>)>,
    /// The operations context: the model cache, the job manager and the memory governor
    /// every load of every view goes through.
    pub ctx: Arc<Ctx>,
    /// The lab view.
    pub lab: lab::LabUi,
    /// The action table the hints line, the menu and the help overlay are generated from.
    pub keymap: Vec<keymap::Action>,
    /// The app's door to the bus: its calls, and the one subscription `drain` reads.
    pub client: client::Client,
    /// The model context menu, while it is open.
    pub ctx_menu: Option<mouse::CtxMenu>,
    /// The config viewer: (model index, lines scrolled).
    pub config_view: Option<(usize, usize)>,
    /// Eval table sort: (column, descending). `None`: run order.
    pub eval_sort: Option<(mouse::EvalCol, bool)>,
    /// The scrollbar being dragged: (what it scrolls, track top, track length, max).
    drag: Option<(mouse::Scroll, u16, u16, usize)>,
    /// Something changed since the last frame was drawn.
    pub dirty: bool,
    pub chat: chat_view::ChatUi,
    /// The flag ledger and the flag dialog.
    pub flag: flag_view::FlagUi,
    /// The message of the status line: the one of the view in front.
    pub status: String,
    /// The last message of each view that is not in front, by `View::index`: a view shows
    /// its own message or none (`switch_view`, `with_status_of`).
    view_status: [String; 6],
    pub eval: EvalState,
    pub started: Instant,
    /// Where the eval report is written (`<root>/reports`).
    pub report_dir: PathBuf,
    job: Option<Job>,
    next_job: u64,
    quit: bool,
    // ---- what the frame is drawn with, and what floats above the page ----
    /// The theme the frame is drawn in (the "Theme" setting); `ui::draw` activates it.
    pub theme: theme::ThemeId,
    /// The colour depth the frame is drawn in (the "Colour depth" setting; `auto` is what
    /// `run` found the terminal to have).
    pub depth: theme::Depth,
    /// The glyph set (the "Glyphs" setting): `Ascii` rewrites the finished frame.
    pub glyphs: glyph::GlyphSet,
    /// Chrome rows (the "Density" setting).
    pub density: Density,
    /// The tip under the pointer: (the tip, its region, when the pointer came to rest on it).
    pub hover: Option<(mouse::Tip, Rect, Instant)>,
    /// How long the pointer rests on a tip before its balloon opens (the "Balloon delay"
    /// setting).
    pub dwell: Duration,
    /// When balloons open (the "Balloon help" setting).
    pub balloons: Balloons,
    /// The open balloon: (the tip, the region it points at). From the dwell, or `?` / `F9`.
    pub balloon: Option<(mouse::Tip, Rect)>,
    /// The open menu of the menu bar, as its place in the bar (`menu` is the highlighted
    /// entry of it).
    pub menu_open: Option<usize>,
    /// Below 78 columns the menus fold into one `Menu` button: its list of menu names is open.
    pub menu_list: bool,
    /// The About box is open (Help, About tachibana).
    pub about: bool,
    /// The focused control of the strip, while the focus is `Focus::Strip`.
    pub strip_sel: usize,
    /// The longest output line, in columns (the "Longest output line" setting); `None`: the
    /// pane's width.
    pub measure: Option<u16>,
    /// The keys of the focused pane are shown at the right end of the status line (the
    /// "Keys in the status line" setting).
    pub hints_on: bool,
    /// Two clicks on one thing within this long are a double click (the "Double-click time"
    /// setting).
    pub double_click: Duration,
    /// Rows of the arena's token table (the "Token table height" setting); `None`: a third
    /// of the body.
    pub arena_table_rows: Option<u16>,
    /// State of the menu bar that is its own (`menu.rs`).
    pub menu_bar: menu::MenuUi,
    /// State of the arena's drawing (`arena.rs`; `arena` is the slots).
    pub arena_ui: arena::ArenaUi,
    /// The settings tab (`settings_view.rs`).
    pub settings_ui: settings_view::SettingsUi,
    /// Tools, "Open in a browser": the web server on this app's context, while one runs
    /// (`web_bridge.rs`). It stops when the app goes.
    pub web: web_bridge::Bridge,
    // ---- the shell's own state ----
    /// A call of the app that changes the settings is on the bus right now, as far as
    /// `drain` has read: the topic of that call. Its `changed` event on `settings` is the
    /// app's own echo: whoever made the call has acted on its answer already.
    settings_call: Option<String>,
    /// Where the parts of the screen were in the last frame drawn (`ui::layout`). Before
    /// the first frame: the layout of an 80x24 terminal.
    pub layout: Layout,
    /// The colour depth the terminal has, for the depth setting `auto`: 24-bit until `run`
    /// asks the environment (nothing on the way to an `App` reads the environment).
    detected: theme::Depth,
    /// The pointer's rest on the current tip has had its balloon (opened, or closed by a
    /// key): it does not open again until the pointer moves to another tip.
    hover_done: bool,
    /// When the running job started (the live readout after the run button).
    run_started: Option<Instant>,
    /// The settings as `apply_settings` last applied them, by key. A setting is applied
    /// again only when its value changed, so what a view changed in the meantime without
    /// it being a session value of the settings (the token table's mode, a theme the
    /// table does not list) is not undone when another setting changes.
    applied: HashMap<&'static str, serde_json::Value>,
    /// Tests of the shell: stand-in strip items, drawn instead of `strip_items`.
    #[cfg(test)]
    pub test_strip: Option<Vec<widgets::StripItem>>,
    /// Tests of the shell: every tip has stand-in words (in place of `tip_text`).
    #[cfg(test)]
    pub test_tips: bool,
    /// Tests of the shell: what was asked of `strip_press`, in order.
    #[cfg(test)]
    pub test_presses: Vec<(&'static str, i32)>,
    /// Tests of the client: every event and every answer `drain` took off the bus, in order
    /// (an answer as its owner, its call, its op and its result or the text of its error).
    #[cfg(test)]
    pub test_events: Vec<tachibana::bus::Event>,
    #[cfg(test)]
    pub test_replies: Vec<(Option<View>, String, String, std::result::Result<serde_json::Value, String>)>,
}

impl App {
    fn new(root: PathBuf) -> Result<Self> {
        if !root.is_dir() {
            bail!("models root {} does not exist (use --root or LAIN_MODELS_ROOT)", root.display());
        }
        // the context every front end of this process shares: its governor is the process's
        // own, so "until exit" is until this process exits
        let ctx = if cfg!(test) {
            // tests never depend on how much memory the machine has free right now
            Ctx::open_with(root, Governor::new(Arc::new(tachibana::resources::FixedProbe::machine(256 << 30, 192 << 30, 8)), Default::default(), None))?
        } else {
            Ctx::open(root)?
        };
        Self::with_ctx(ctx)
    }

    /// The app over a given operations context (tests pass one whose governor reads a
    /// fixed probe).
    fn with_ctx(ctx: Arc<Ctx>) -> Result<Self> {
        let root = ctx.root.clone();
        let tok: Arc<Tokenizer> = ctx.tok.clone();
        let entries = ctx.entries();
        let chat = chat_view::ChatUi::new(entries.iter().find(|e| e.runnable()).and_then(|e| e.cfg.as_ref()));
        let flag = flag_view::FlagUi::new(&root);
        let mut app = Self {
            root,
            tok,
            entries,
            sel: 0,
            view: View::Playground,
            focus: Focus::Normal,
            input: LineEdit::default(),
            path_input: LineEdit::default(),
            temperature: 0.7,
            top_p: 0.9,
            max_tokens: 128,
            seed: 42,
            seed_random: [false, false, true, false, false, false],
            qat: true,
            k_override: None,
            n64_pace: false,
            heat: false,
            help: false,
            help_scroll: 0,
            menu: None,
            mouse_capture: true,
            regions: std::cell::RefCell::new(mouse::Regions::default()),
            arena_table_back: 0,
            eval_detail_scroll: 0,
            last_click: None,
            presets: Vec::new(),
            preset_idx: None,
            panes: vec![Pane::empty(), Pane::empty()],
            arena: Vec::new(),
            arena_focus: 0,
            arena_ref: 0,
            arena_zoom: false,
            arena_nway: None,
            arena_run: 0,
            arena_sum_scroll: 0,
            mem_limit: u64::MAX,
            mem_session_ok: false,
            mem_exit_ok: false,
            mem_run_ok: false,
            mem_warn: None,
            mem_notice: None,
            lab: lab::LabUi::new(),
            client: client::Client::new(&ctx),
            ctx,
            keymap: keymap::bind(),
            ctx_menu: None,
            config_view: None,
            eval_sort: None,
            drag: None,
            dirty: true,
            chat,
            flag,
            status: String::new(),
            view_status: Default::default(),
            eval: EvalState::default(),
            started: Instant::now(),
            report_dir: PathBuf::new(),
            job: None,
            next_job: 1,
            quit: false,
            theme: theme::DEFAULT,
            depth: theme::Depth::True,
            glyphs: glyph::GlyphSet::Full,
            density: Density::Auto,
            hover: None,
            dwell: Duration::from_millis(400),
            balloons: Balloons::HoverAndKey,
            balloon: None,
            menu_open: None,
            menu_list: false,
            about: false,
            strip_sel: 0,
            measure: Some(100),
            hints_on: true,
            double_click: Duration::from_millis(400),
            arena_table_rows: None,
            menu_bar: Default::default(),
            arena_ui: Default::default(),
            settings_ui: Default::default(),
            web: Default::default(),
            settings_call: None,
            layout: ui::layout(Rect { x: 0, y: 0, width: 80, height: 24 }, Density::Auto).expect("80x24 is above the minimum size"),
            detected: theme::Depth::True,
            hover_done: false,
            run_started: None,
            applied: HashMap::new(),
            #[cfg(test)]
            test_strip: None,
            #[cfg(test)]
            test_tips: false,
            #[cfg(test)]
            test_presses: Vec::new(),
            #[cfg(test)]
            test_events: Vec::new(),
            #[cfg(test)]
            test_replies: Vec::new(),
        };
        app.report_dir = app.root.join("reports");
        // the built-in settings: the theme, the sampling values and the rest start from the
        // one table of defaults (`settings::DEFS`), not from the literals above
        app.apply_settings();
        // the records already in the flag ledger (`flags_list`)
        app.flag.count = app.flag_counted();
        app.mem_refresh();
        if let Some(i) = app.entries.iter().position(|e| e.runnable()) {
            app.sel = i;
        }
        app.default_arena_slots();
        app.presets = app.read_presets().unwrap_or_default();
        if let Some(p) = app.presets.iter().position(|p| p.mode != "chat") {
            app.preset_idx = Some(p);
            let text = app.presets[p].text.clone();
            app.input.set(&text);
        }
        app.status = format!("{} models under {}", app.entries.len(), app.root.join("models").display());
        Ok(app)
    }

    // ---- settings -------------------------------------------------------------------------

    /// Takes the settings the binary loaded for this run (`run` calls it once, before the
    /// first frame): hands them to the operations context, which holds the settings of the
    /// run from then on (the app keeps no copy: it reads them there and changes them
    /// through `settings_set` and `settings_profile`), applies them, opens the view they
    /// ask for, and says on the status line what in the file was not taken as written.
    pub(super) fn use_settings(&mut self, settings: Settings) {
        self.ctx.set_settings(settings);
        self.apply_settings();
        let (start_slots, start_view) = self.with_settings(|s| (s.text(settings::key::ARENA_START_SLOTS), s.text(settings::key::START_VIEW)));
        if start_slots.as_deref() == Some("last-used") {
            let ids: Vec<String> = self.with_settings(|s| s.state("arena_slots").and_then(|v| v.as_array()).map(|a| a.iter().filter_map(|x| x.as_str().map(String::from)).collect()).unwrap_or_default());
            let slots: Vec<arena::Slot> = ids.iter().filter(|id| self.entry(id).map(|e| e.runnable()).unwrap_or(false)).map(|id| arena::Slot::auto(id)).collect();
            if !slots.is_empty() {
                self.arena = slots;
                self.default_arena_slots();
            }
        }
        if start_view.as_deref() == Some("last") {
            let last = self.with_settings(|s| s.state("last_view").and_then(|v| v.as_str()).and_then(|name| View::ALL.into_iter().find(|v| v.name().eq_ignore_ascii_case(name))));
            if let Some(v) = last {
                self.switch_view(v);
            }
        }
        let problems: Vec<String> = self.with_settings(|s| s.problems().iter().map(|p| p.message.clone()).collect());
        if let Some(first) = problems.first() {
            self.status = match problems.len() {
                1 => format!("settings: {first}"),
                n => format!("settings: {first} (+{} more)", n - 1),
            };
        }
        // the strip of the settings tab names the file and the profile from its first frame
        self.settings_mirror();
    }

    /// The settings changed behind the app's controls: the Settings tab stored a value
    /// (it calls this with the answer of its call), or another client of the same context
    /// did (`drain` calls it for the `changed` event on `settings`). The app follows: the
    /// settings of `keys` are applied whatever was applied last (a control of a view may
    /// have moved since, as a session value the change dropped).
    pub(super) fn settings_changed(&mut self, keys: &[&str]) {
        for k in keys {
            self.applied.remove(*k);
        }
        self.apply_settings();
    }

    /// Makes the app follow the settings of the run (the context's): every setting the TUI
    /// reads itself (the ones section 10 of the design marks "this app", and the shared and
    /// profile ones a view starts from). Called when the app is built (on the built-in
    /// defaults), by `use_settings`, and when the settings changed (`settings_changed`).
    /// Only a setting whose value changed since the last call is applied, and a value the
    /// session changed (`session_sync`) is a value in force: so applying again undoes
    /// nothing a view did.
    pub(super) fn apply_settings(&mut self) {
        use settings::key;
        let s = self.ctx.settings();
        let word = |k: &str| s.text(k).unwrap_or_default();
        let ms = |k: &str, d: u64| Duration::from_millis(s.i64(k).map(|n| n.max(0) as u64).unwrap_or(d));
        // whether a setting's value differs from what was applied last (always, the first time)
        let mut applied = std::mem::take(&mut self.applied);
        let mut changed = |k: &'static str| {
            let now = s.get(k);
            if applied.get(k) == Some(&now) {
                false
            } else {
                applied.insert(k, now);
                true
            }
        };
        // display
        if changed(key::THEME) {
            if let Some(id) = theme::ThemeId::from_name(&word(key::THEME)) {
                self.theme = id;
            }
        }
        // no control of a view changes the depth, and `auto` follows what `run` detected
        self.depth = match word(key::DEPTH).as_str() {
            "24-bit" => theme::Depth::True,
            "256" => theme::Depth::Indexed,
            "none" => theme::Depth::None,
            _ => self.detected,
        };
        if changed(key::DENSITY) {
            self.density = match word(key::DENSITY).as_str() {
                "compact" => Density::Compact,
                "roomy" => Density::Roomy,
                _ => Density::Auto,
            };
        }
        if changed(key::GLYPHS) {
            self.glyphs = if word(key::GLYPHS) == "ascii" { glyph::GlyphSet::Ascii } else { glyph::GlyphSet::Full };
        }
        if changed(key::MEASURE) {
            self.measure = s.i64(key::MEASURE).map(|n| n.clamp(1, u16::MAX as i64) as u16);
        }
        if changed(key::HINTS) {
            self.hints_on = s.bool(key::HINTS);
        }
        // mouse and keys
        if changed(key::MOUSE) {
            self.mouse_capture = s.bool(key::MOUSE);
        }
        if changed(key::BALLOONS) {
            self.balloons = match word(key::BALLOONS).as_str() {
                "key" => Balloons::KeyOnly,
                "off" => Balloons::Off,
                _ => Balloons::HoverAndKey,
            };
        }
        if changed(key::DWELL_MS) {
            self.dwell = ms(key::DWELL_MS, 400);
        }
        if changed(key::DOUBLE_MS) {
            self.double_click = ms(key::DOUBLE_MS, 400);
        }
        // sampling: every control of it is a session value, so the values in force are the views'
        let sampling = tachibana::ui::SAMPLING_KEYS.iter().fold(false, |any, k| changed(k) || any);
        // arena
        if changed(key::ARENA_TABLE) {
            self.arena_nway = match word(key::ARENA_TABLE).as_str() {
                "pair" => Some(false),
                "all" => Some(true),
                _ => None,
            };
        }
        if changed(key::ARENA_TABLE_ROWS) {
            self.arena_table_rows = s.i64(key::ARENA_TABLE_ROWS).map(|n| n.clamp(1, u16::MAX as i64) as u16);
        }
        if changed(key::ARENA_LIMIT_MB) {
            self.mem_limit = s.i64(key::ARENA_LIMIT_MB).map(|mb| (mb.max(0) as u64).saturating_mul(1 << 20)).unwrap_or(u64::MAX);
        }
        // eval: the files and the sort are taken when somebody set them
        if changed(key::EVAL_FILES) && s.explicit(key::EVAL_FILES).is_some() {
            self.eval.files = s.get(key::EVAL_FILES).as_array().map(|a| a.iter().filter_map(|p| p.as_str()).map(registry::expand_home).collect()).unwrap_or_default();
        }
        if changed(key::EVAL_SORT) && s.explicit(key::EVAL_SORT).is_some() {
            self.eval_sort = eval_sort_of(&word(key::EVAL_SORT));
        }
        // paths (the models root is the binary's to resolve, before the app exists)
        if changed(key::REPORTS) {
            if let Some(dir) = s.path(key::REPORTS) {
                self.report_dir = dir;
            }
        }
        let mut ledger = None;
        if changed(key::FLAGS) {
            ledger = s.path(key::FLAGS);
        }
        drop(changed);
        self.applied = applied;
        if let Some(dir) = ledger {
            // (the records already in the ledger of that directory: `flags_list`)
            self.flag.dir = dir;
            self.flag.count = self.flag_counted();
        }
        if sampling {
            self.apply_sampling();
        }
        // chat: what a conversation starts with, where somebody set it and nothing was said yet
        if self.chat.conv.turns.is_empty() {
            let all = s.chat_config();
            let mut set = serde_json::Map::new();
            for d in settings::DEFS {
                if let settings::Fill::Config(field) = d.fill {
                    if let (Some(_), Some(v)) = (s.explicit(d.key), all.get(field)) {
                        set.insert(field.to_string(), v.clone());
                    }
                }
            }
            if !set.is_empty() {
                if let Err(e) = tachibana::ops::chat_ops::apply_config(&mut self.chat.conv.cfg, &serde_json::Value::Object(set)) {
                    self.status = format!("settings: chat: {e:#}");
                }
            }
        }
    }

    /// The sampling values in force, into the controls of the views.
    fn apply_sampling(&mut self) {
        let (v, chat_random, pace, heat) = self.with_settings(|s| (s.sampling(), s.bool(settings::key::CHAT_SEED_RANDOM), s.bool(settings::key::PACE), s.bool(settings::key::HEAT)));
        self.temperature = v.temperature;
        self.top_p = v.top_p;
        self.max_tokens = v.max_tokens;
        self.seed = v.seed;
        self.seed_random = [v.seed_random, v.seed_random, chat_random, v.seed_random, v.seed_random, false];
        self.qat = v.n64;
        self.k_override = v.top_k;
        self.n64_pace = pace;
        self.heat = heat;
    }

    /// What the controls of the views say now, as the settings would store it.
    fn session_values(&self) -> Vec<(&'static str, serde_json::Value)> {
        use serde_json::json;
        use settings::key;
        let round = |x: f32, places: f64| (x as f64 * places).round() / places;
        let mut v = vec![
            (key::TEMPERATURE, json!(round(self.temperature, 10.0))),
            (key::TOP_P, json!(round(self.top_p, 100.0))),
            (key::MAX_TOKENS, json!(self.max_tokens)),
            (key::SEED, json!(self.seed)),
            (key::CHAT_SEED_RANDOM, json!(self.seed_random[2])),
            (key::PRECISION, json!(if self.qat { "n64-qat" } else { "fp32" })),
            (key::TOP_K, self.k_override.map(|k| json!(k)).unwrap_or(json!("native"))),
            (key::PACE, json!(self.n64_pace)),
            (key::HEAT, json!(self.heat)),
            (key::THEME, json!(self.theme.name())),
            (key::DENSITY, json!(match self.density {
                Density::Auto => "auto",
                Density::Compact => "compact",
                Density::Roomy => "roomy",
            })),
            (key::MOUSE, json!(self.mouse_capture)),
        ];
        // "random seed every run" is kept per view; the setting follows the view in front
        if !matches!(self.view, View::Chat | View::Settings) {
            v.push((key::SEED_RANDOM, json!(self.seed_random[self.view_idx()])));
        }
        v
    }

    /// A control in a view changes the session only: whatever a key, a click or a menu
    /// entry changed since the last pass becomes a session value of the settings
    /// (`settings_set {values, scope: "session"}`: the Settings tab shows it as "session",
    /// and a call that leaves the argument out is filled from it) and is never saved by
    /// itself. Cheap enough to run after every key and click: nothing is sent while
    /// nothing differs.
    pub(super) fn session_sync(&mut self) {
        let mut values = serde_json::Map::new();
        for (key, now) in self.session_values() {
            let held = self.with_settings(|s| s.get(key));
            // a number is compared as the control holds it, too: a saved 0.75 that the control
            // shows as 0.8 is not a change of the session until a key steps it
            let raw = match key {
                settings::key::TEMPERATURE => Some(self.temperature as f64),
                settings::key::TOP_P => Some(self.top_p as f64),
                _ => None,
            };
            let same = match (held.as_f64(), now.as_f64()) {
                (Some(a), Some(b)) => (a - b).abs() < 1e-6 || raw.is_some_and(|r| (a - r).abs() < 1e-6),
                _ => held == now,
            };
            if !same {
                values.insert(key.to_string(), now);
            }
        }
        if values.is_empty() {
            return;
        }
        let set = |values: serde_json::Map<String, serde_json::Value>| self.client.call(None, "settings_set", serde_json::json!({"values": values, "scope": "session"}));
        if set(values.clone()).is_err() {
            // a value the table does not take (a theme it does not list) stays the app's
            // own, and must not hold the others back: each goes alone
            for (k, v) in values {
                let _ = set([(k, v)].into_iter().collect());
            }
        }
        // the Settings tab shows what the session holds: it reads again when it is next drawn
        self.settings_stale();
    }

    /// Sampling, "Back to my defaults": drops what the session changed (the row's own call:
    /// `settings_set {values: {key: null, ..}, scope: "session"}`) and takes the sampling
    /// values the settings hold (a profile, the saved file, the built-in defaults).
    pub(super) fn sampling_reset(&mut self) {
        let _ = self.row_call("sampling.reset");
        self.settings_stale();
        self.apply_sampling();
        self.status = "sampling: back to your defaults".into();
    }

    /// Sampling, "Save these as my defaults": the session's sampling values become saved
    /// values and the settings file is written, when this run has one (the row's own call:
    /// `settings_set {scope: "saved", from: "session", keys}`; the core stores and saves).
    pub(super) fn sampling_save(&mut self) {
        self.session_sync();
        self.status = match self.row_call("sampling.save") {
            Ok(v) => {
                let kept = v["kept"].as_array().map(|k| k.len()).unwrap_or(0);
                match (v["saved"]["path"].as_str(), v["not_saved"].as_str()) {
                    (Some(path), _) => format!("saved: {kept} sampling {} to {path}", if kept == 1 { "setting" } else { "settings" }),
                    // (no file to save to: the core's reason is the end of the app's own line)
                    (None, Some(why)) if settings::NOT_SAVED.ends_with(why) => settings::NOT_SAVED.to_string(),
                    (None, Some(why)) => format!("failed: the settings were not saved: {why}"),
                    (None, None) => String::new(),
                }
            }
            Err(e) => format!("failed: the settings were not saved: {e:#}"),
        };
        self.settings_stale();
    }

    /// What the app remembers between runs (`settings_set {state}`), said when it exits.
    /// The core holds both for the run and writes each only when its setting asks for it
    /// ("Open on: the last view used", "Slots when the arena opens: the last ones used"):
    /// with the built-in defaults nothing is ever written.
    fn remember(&mut self) {
        let state = serde_json::json!({"last_view": tachibana::ui::VIEWS[self.view.index()].id, "arena_slots": self.arena.iter().map(|s| s.model.clone()).collect::<Vec<_>>()});
        let _ = self.client.call(None, "settings_set", serde_json::json!({"state": state}));
    }

    pub fn selected(&self) -> Option<&Entry> {
        self.entries.get(self.sel)
    }

    pub fn entry(&self, id: &str) -> Option<&Entry> {
        self.entries.iter().find(|e| e.id == id)
    }

    pub fn running(&self) -> bool {
        self.job.is_some()
    }

    pub fn quant(&self) -> QuantMode {
        if self.qat {
            QuantMode::N64
        } else {
            QuantMode::FP32
        }
    }

    /// The MoE top-k a model would run with under the current override.
    pub fn eff_k(&self, e: &Entry) -> Option<usize> {
        let c = e.cfg.as_ref()?;
        if !c.is_moe() {
            return None;
        }
        Some(self.k_override.filter(|&k| k <= c.n_experts).unwrap_or(c.n_experts_active))
    }

    /// Makes the call the action table gives the row `id` (an `Effect::Op` whose arguments
    /// need nothing of the app's state): what the shell does for that row is exactly what
    /// the table says, for every front end.
    fn row_call(&self, id: &str) -> Result<serde_json::Value> {
        match tachibana::ui::ACTIONS.iter().find(|a| a.id == id).map(|a| &a.effect) {
            Some(tachibana::ui::Effect::Op { op, arguments }) => self.client.call(None, op, arguments()),
            _ => bail!("the action table has no call for {id}"),
        }
    }

    /// The built-in prompts (`prompts {}`); none when the op cannot read them.
    fn read_presets(&self) -> Option<Vec<Preset>> {
        let v = self.client.call(None, "prompts", serde_json::json!({})).ok()?;
        let text = |p: &serde_json::Value, k: &str| p[k].as_str().unwrap_or_default().to_string();
        Some(v["prompts"].as_array()?.iter().map(|p| Preset { id: text(p, "id"), category: text(p, "category"), mode: text(p, "mode"), text: text(p, "text") }).collect())
    }

    /// `r`: the models root is read again (the row's own call: `models`, which scans it),
    /// and the app takes the list the context then holds.
    fn rescan(&mut self) {
        let keep = self.selected().map(|e| e.id.clone());
        match self.row_call("model.rescan") {
            Ok(_) => {
                self.entries = self.ctx.entries();
                self.sel = keep.and_then(|id| self.entries.iter().position(|e| e.id == id)).unwrap_or(0).min(self.entries.len().saturating_sub(1));
                self.default_arena_slots();
                if let Some(p) = self.read_presets() {
                    self.presets = p;
                }
                let bad = self.entries.iter().filter(|e| !e.runnable()).count();
                self.status = format!("rescanned: {} models{}", self.entries.len(), if bad > 0 { format!(", {bad} unsupported") } else { String::new() });
            }
            Err(e) => self.status = format!("rescan failed: {e:#}"),
        }
    }

    /// User stop: ends what the view has going. Its view stops it on the bus (`halt`); a
    /// pane keeps what it was shown.
    fn cancel_job(&mut self) {
        let kind = self.job.as_ref().map(|j| j.kind);
        if let Some(j) = self.job.take() {
            self.halt(j.kind);
            if j.kind == JobKind::Eval {
                self.eval.running = false;
                self.eval.label = "cancelled".into();
            }
        }
        if kind == Some(JobKind::Eval) {
            return;
        }
        // a reply of the chat that goes on without a job of the shell is stopped too
        self.chat_halt();
        for p in self.panes.iter_mut() {
            if p.active && p.done.is_none() {
                p.done = Some(StopReason::Cancelled);
            }
        }
    }

    /// Something is streaming.
    pub fn busy(&self) -> bool {
        self.running() || self.chat.conv.busy()
    }

    /// A view has work going on: its tab says so, also while another view is in front
    /// (the eval suite keeps running; the lab's jobs do).
    pub(super) fn view_busy(&self, v: View) -> bool {
        let kind = self.job.as_ref().map(|j| j.kind);
        match v {
            View::Playground => kind == Some(JobKind::Playground),
            View::Arena => kind == Some(JobKind::Arena),
            View::Chat => kind == Some(JobKind::Chat) || self.chat.conv.busy(),
            View::Eval => self.eval.running,
            View::Lab => !self.lab.runs.is_empty() || self.lab_jobs().iter().any(|j| j.state == "running" || j.state == "queued"),
            View::Settings => false,
        }
    }

    /// What the status line's message is: a warning is drawn with `!`, an error or a
    /// refusal with `×`, in their roles, so that neither is told by colour alone.
    pub(super) fn status_kind(&self) -> StatusKind {
        let s = self.status.as_str();
        let warned = self.mem_notice.as_ref().map(|(line, _)| line == s).unwrap_or(false) || (s.starts_with("memory guard: ") && s.contains(" short by "));
        if warned || s.starts_with("settings: ") || s.starts_with(settings::NOT_SAVED) {
            StatusKind::Warn
        } else if s.starts_with("failed: ") || s.starts_with("rescan failed") || s.contains(" failed: ") || s.ends_with(" is unsupported") || s.contains(" is unsupported: ") {
            StatusKind::Error
        } else {
            StatusKind::Plain
        }
    }

    /// Seconds the running job has been going, for the readout after the run button.
    pub(super) fn run_seconds(&self) -> Option<f64> {
        self.job.as_ref().and(self.run_started).map(|t| t.elapsed().as_secs_f64())
    }

    pub fn view_idx(&self) -> usize {
        self.view.index()
    }

    /// A view starts something the run button stops: what it had going before is halted
    /// (superseded), without touching the panes the new one has just set up.
    fn new_job(&mut self, kind: JobKind) {
        if let Some(j) = self.job.take() {
            self.halt(j.kind);
            if j.kind == JobKind::Eval {
                self.eval.running = false;
            }
        }
        let id = self.next_job;
        self.next_job += 1;
        self.run_started = Some(Instant::now());
        self.job = Some(Job { id, kind });
    }

    /// The chat's KV cache follows what the view can still use: it goes back when the chat
    /// view is left or another model is selected (the next turn asks for it again and
    /// primes from the transcript). The views are switched and models picked from several
    /// places (keys, the mouse, the menus), so this is checked after every key and on every
    /// tick rather than at each of them.
    fn sessions_sync(&mut self) {
        if let Some(dir) = self.chat.session_dir() {
            if self.view != View::Chat || self.selected().map(|e| e.dir.as_path()) != Some(dir) {
                self.chat_release();
            }
        }
    }

    /// What the bus has for the app since the last pass: every event goes to every view,
    /// which knows its own topics (`bus::run_topic`, `bus::chat_topic`, `bus::job_topic`,
    /// `bus::call_topic` of the ids it holds; `resources`, `settings`, `models`), and says
    /// whether it took it; the answer of a call goes to the view that made it. A warning of
    /// the memory guard (`warning` on `resources`) is the shell's: it goes on the status
    /// line after everything else of the pass has said its own.
    fn drain(&mut self) {
        let mut warnings: Vec<String> = Vec::new();
        while let Some(ev) = self.client.event() {
            #[cfg(test)]
            self.test_events.push(ev.clone());
            if ev.topic == bus::TOPIC_RESOURCES && ev.kind == "warning" {
                warnings.extend(ev.data["message"].as_str().map(String::from));
            }
            // a change of the settings the app made itself comes back as an event between
            // the `started` and the `finished` of its own call: whoever made the call has
            // followed it already (and a control may have moved since)
            let echo = self.settings_echo(&ev);
            let taken = [self.run_event(&ev), self.chat_event(&ev), self.eval_event(&ev), self.lab_event(&ev), !echo && self.settings_event(&ev), !echo && self.settings_heard(&ev)];
            self.dirty |= taken.contains(&true);
        }
        while let Some(reply) = self.client.reply() {
            #[cfg(test)]
            self.test_replies.push((reply.owner, reply.call_id.clone(), reply.op.clone(), reply.result.as_ref().map(|v| v.clone()).map_err(|e| format!("{e:#}"))));
            self.dirty = true;
            match reply.owner {
                Some(View::Playground | View::Arena) => self.run_reply(reply),
                Some(View::Chat) => self.chat_reply(reply),
                Some(View::Eval) => self.eval_reply(reply),
                Some(View::Lab) => self.lab_reply(reply),
                // (the settings tab and the shell spawn nothing: their calls answer at once)
                Some(View::Settings) | None => {}
            }
        }
        self.warnings_show(warnings);
    }

    /// Whether `ev` is the `changed` event of a settings call the app made on the event
    /// loop. `drain` asks for every event, in order: such a call (`settings_set`,
    /// `settings_profile` through `Client::call`) is open between its `started` and its
    /// `finished`, and whoever made it has acted on its answer. A settings op run from the
    /// lab's form is a spawned call: nobody has acted on it, and its event is followed
    /// like another client's.
    fn settings_echo(&mut self, ev: &bus::Event) -> bool {
        if ev.is_gap() {
            self.settings_call = None;
        } else if self.settings_call.as_deref() == Some(ev.topic.as_str()) {
            if ev.kind == "finished" {
                self.settings_call = None;
            }
        } else if ev.kind == "started" && matches!(ev.data["op"].as_str(), Some("settings_set" | "settings_profile")) && ev.topic.strip_prefix("call:").map(|id| self.client.made_here(id)).unwrap_or(false) {
            self.settings_call = Some(ev.topic.clone());
        }
        self.settings_call.is_some() && ev.topic == bus::TOPIC_SETTINGS
    }

    /// The shell's own part in an event of the bus: another client of the same context
    /// changed the settings (a page saved a value, or set one for the session): the app
    /// applies what changed. After a gap everything is compared again. True when the frame
    /// is to be drawn again.
    fn settings_heard(&mut self, ev: &bus::Event) -> bool {
        if ev.is_gap() {
            self.apply_settings();
            return true;
        }
        if ev.topic != bus::TOPIC_SETTINGS || ev.kind != "changed" {
            return false;
        }
        let keys: Vec<&str> = ev.data["keys"].as_array().into_iter().flatten().filter_map(|k| k.as_str()).collect();
        self.settings_changed(&keys);
        true
    }

    /// A job was taken off before it ended (stopped by the user, or superseded by the next
    /// one): its view stops what it has going on the bus.
    fn halt(&mut self, kind: JobKind) {
        match kind {
            JobKind::Playground | JobKind::Arena => self.run_halt(),
            JobKind::Chat => self.chat_halt(),
            JobKind::Eval => self.eval_halt(),
        }
    }

    /// Puts the memory-guard warnings of this pass on the status line (the last one, when
    /// there are several). Called after everything else of the pass has set its status, so
    /// a warning is not replaced by the progress line of the run it is about; it stays
    /// until something other than that run's progress lines sets the status (a view's
    /// progress line asks `mem_notice`).
    fn warnings_show(&mut self, raised: Vec<String>) {
        let Some(last) = raised.last() else { return };
        let line = match raised.len() {
            1 => warning_line(last),
            n => format!("{} (+{} more)", warning_line(last), n - 1),
        };
        self.dirty = true;
        self.status = line.clone();
        self.mem_notice = Some((line, self.job.as_ref().map(|j| j.id)));
        // the books changed too: the warned load is on them now
        self.mem_refresh();
    }

    fn tick(&mut self) {
        self.sessions_sync();
        self.with_status_of(View::Lab, |app| app.lab_tick());
        self.pace_tick();
        self.chat_pass();
    }

    fn cycle_k(&mut self) {
        self.cycle_k_by(1);
    }

    /// Steps the MoE top-k override through native → 2 → 4 (`d = -1` goes the other way).
    fn cycle_k_by(&mut self, d: isize) {
        let Some((native, n_experts)) = self.selected().and_then(|e| e.cfg.as_ref()).filter(|c| c.is_moe()).map(|c| (c.n_experts_active, c.n_experts)) else {
            self.status = "k: the highlighted model is not a MoE".into();
            return;
        };
        let mut opts: Vec<Option<usize>> = vec![None];
        for k in [2usize, 4] {
            if k != native && k <= n_experts {
                opts.push(Some(k));
            }
        }
        let cur = opts.iter().position(|o| *o == self.k_override).unwrap_or(0);
        self.k_override = opts[(cur as isize + d).rem_euclid(opts.len() as isize) as usize];
        let k = self.k_override.unwrap_or(native);
        self.status = format!("MoE top-k = {k}{}", if self.k_override.is_none() { " (native)" } else { "" });
        self.live_retune(format!("k={k}"));
    }

    fn set_preset(&mut self, delta: isize) {
        if self.presets.is_empty() {
            return;
        }
        let n = self.presets.len() as isize;
        let i = match self.preset_idx {
            Some(i) => (i as isize + delta).rem_euclid(n),
            None => 0,
        } as usize;
        self.preset_idx = Some(i);
        // built-in chat prompts carry the whole template already, so they run as raw text
        let text = self.presets[i].text.clone();
        self.input.set(&text);
        self.status = format!("prompt preset {}/{}: {} [{}]", i + 1, n, self.presets[i].id, self.presets[i].category);
    }

    fn run_current(&mut self) {
        match self.view {
            View::Playground => self.start_playground(),
            View::Arena => self.start_arena(),
            View::Eval => self.start_eval(),
            View::Chat => self.chat_send(),
            View::Lab => self.lab_run(),
            // nothing runs from the settings tab
            View::Settings => {}
        }
    }

    /// True when a frame should be drawn: something changed, or something on screen is
    /// animating (a stream, a paced reveal, a progress bar). Clears the change flag.
    pub fn needs_draw(&mut self) -> bool {
        let dirty = std::mem::take(&mut self.dirty);
        dirty || self.busy()
    }

    fn on_key(&mut self, k: KeyEvent) {
        self.handle_key(k);
        self.sessions_sync();
        self.session_sync();
    }

    /// A focus in which typed characters are text, so `?` is a character and not "explain".
    fn in_text_box(&self) -> bool {
        // (the panes the table marks as text boxes)
        tachibana::ui::TEXT_PANES.iter().any(|p| keymap::focus_of(p) == Some(self.focus)) || self.lab_modal()
    }

    /// The lab's model picker or directory browser is up: every key is theirs.
    fn lab_modal(&self) -> bool {
        self.view == View::Lab && (self.lab.picker.is_some() || self.lab.browser.is_some())
    }

    /// The panes of the current view in `Tab` order (section 8 of the design). The strip
    /// closes the ring wherever it holds something to focus; the settings tab has none in
    /// its ring. A view's own key handler runs before the generic cycle and may take `Tab`
    /// for itself (the chat and the lab do today); a focus that is not in this list (a text
    /// box, a popup) leaves `Tab` to whoever owns it.
    pub(super) fn view_panes(&self) -> Vec<Focus> {
        // the table has the panes of each view in this order, the strip last where the
        // view's strip can have a control: it is one of them only while it has one
        let panes = tachibana::ui::VIEWS[self.view.index()].panes;
        let strip = panes.iter().any(|p| keymap::focus_of(p.id) == Some(Focus::Strip)) && self.strip_first().is_some();
        panes.iter().filter_map(|p| keymap::focus_of(p.id)).filter(|f| *f != Focus::Strip || strip).collect()
    }

    /// The first control of the strip that can take the focus, as its place in the strip.
    fn strip_first(&self) -> Option<usize> {
        self.strip_now(self.layout.strip.width).iter().position(|it| it.focusable())
    }

    /// Gives a pane the focus. Entering the strip puts its cursor on a control.
    pub(super) fn set_focus(&mut self, f: Focus) {
        if f == Focus::Strip {
            let items = self.strip_now(self.layout.strip.width);
            if !items.get(self.strip_sel).map(|it| it.focusable()).unwrap_or(false) {
                match items.iter().position(|it| it.focusable()) {
                    Some(i) => self.strip_sel = i,
                    None => return,
                }
            }
        }
        self.focus = f;
    }

    /// `Tab` (`d = 1`) and `Shift-Tab` (`d = -1`): the next or previous pane of the view.
    /// From a focus that is not a pane (the eval view starts on its model list), the first.
    pub(super) fn focus_step(&mut self, d: isize) {
        let panes = self.view_panes();
        let n = panes.len() as isize;
        let next = match panes.iter().position(|p| *p == self.focus) {
            Some(i) => panes[(i as isize + d).rem_euclid(n) as usize],
            None => panes[if d > 0 { 0 } else { n as usize - 1 }],
        };
        self.set_focus(next);
    }

    /// The keys of the strip while it has the focus: `← →` pick a control, `↑ + =` and
    /// `Enter` do it forward, `↓ -` back. True when the key was one of them.
    fn strip_key(&mut self, k: &KeyEvent) -> bool {
        let items = self.strip_now(self.layout.strip.width);
        let stops: Vec<usize> = items.iter().enumerate().filter(|(_, it)| it.focusable()).map(|(i, _)| i).collect();
        if stops.is_empty() {
            // the strip lost its controls (another view, a narrower frame): back to key
            // mode (the eval view's is its table), where the key is then handled
            self.focus = if self.view == View::Eval { Focus::Table } else { Focus::Normal };
            return false;
        }
        let at = stops.iter().position(|i| *i == self.strip_sel).unwrap_or(0);
        self.strip_sel = stops[at];
        let id = items[self.strip_sel].id;
        match k.code {
            KeyCode::Left => self.strip_sel = stops[at.saturating_sub(1)],
            KeyCode::Right => self.strip_sel = stops[(at + 1).min(stops.len() - 1)],
            KeyCode::Up | KeyCode::Char('+') | KeyCode::Char('=') | KeyCode::Enter => {
                self.strip_do(id, 1);
            }
            KeyCode::Down | KeyCode::Char('-') => {
                self.strip_do(id, -1);
            }
            KeyCode::Tab => self.focus_step(1),
            KeyCode::BackTab => self.focus_step(-1),
            KeyCode::Esc => {
                let first = self.view_panes()[0];
                self.set_focus(first);
            }
            _ => return false,
        }
        true
    }

    fn handle_key(&mut self, k: KeyEvent) {
        self.dirty = true;
        let ctrl = k.modifiers.contains(KeyModifiers::CONTROL);
        let explain_key = k.code == KeyCode::F(9) || (k.code == KeyCode::Char('?') && !ctrl && !self.in_text_box());
        // any key closes an open balloon; `?` and F9 are the balloon's own (again: all keys)
        if !explain_key {
            self.balloon = None;
            self.hover_done = true;
        }
        if ctrl && matches!(k.code, KeyCode::Char('c') | KeyCode::Char('q')) {
            // leaving: the run and the chat session give their reservations back
            self.cancel_job();
            self.chat_release();
            self.quit = true;
            return;
        }
        if k.code == KeyCode::F(2) {
            self.toggle_mouse();
            return;
        }
        // the memory guard's policy until exit, from every view (Tools menu)
        if ctrl && k.code == KeyCode::Char('g') && self.view != View::Lab {
            self.mem_cycle();
            return;
        }
        // the memory warning blocks; then the small popups, innermost first
        if self.mem_key(&k) || self.config_key(&k) || self.ctx_key(&k) || self.flag_dialog_key(&k) {
            return;
        }
        // SEAM (shell to menus): the keys of an open menu, of the key reference, of the About box
        if self.menu_key(&k) {
            return;
        }
        if matches!(k.code, KeyCode::F(1) | KeyCode::F(10)) {
            self.menu_bar_open(None);
            return;
        }
        // F9 from anywhere, `?` wherever it is not a character: the balloon of the focused thing
        if explain_key {
            self.explain();
            return;
        }
        // the strip, before any view: its arrows and its Tab are not the view's
        if self.focus == Focus::Strip && !ctrl && self.strip_key(&k) {
            return;
        }
        // Tab at the last pane of a view goes on to the strip, Shift-Tab at the first one
        // back to it, also where the view cycles its own panes (the chat, the lab)
        if matches!(k.code, KeyCode::Tab | KeyCode::BackTab) && !self.lab_modal() {
            let panes = self.view_panes();
            if panes.last() == Some(&Focus::Strip) && panes.len() > 1 {
                let edge = if k.code == KeyCode::Tab { panes[panes.len() - 2] } else { panes[0] };
                if self.focus == edge {
                    self.set_focus(Focus::Strip);
                    return;
                }
            }
        }
        // the six views, from the lab's panes and the settings tab too (in the op browser
        // and in the groups column a digit is no filter text)
        if matches!(self.view, View::Lab | View::Settings) && !ctrl && !self.in_text_box() {
            if let KeyCode::Char(c @ '1'..='6') = k.code {
                self.switch_view(View::ALL[c as usize - '1' as usize]);
                return;
            }
        }
        if self.flag_key(&k) {
            return;
        }
        if self.view == View::Chat && self.chat_key(&k) {
            return;
        }
        if self.view == View::Lab && self.lab_key(&k) {
            return;
        }
        if self.view == View::Settings && self.settings_key(&k) {
            return;
        }
        match self.focus {
            Focus::Prompt => {
                match k.code {
                    KeyCode::Esc => self.focus = Focus::Normal,
                    KeyCode::Enter => {
                        self.focus = Focus::Normal;
                        self.preset_idx = None;
                        self.run_current();
                    }
                    // the prompt is a pane: Tab leaves it for the next one
                    KeyCode::Tab => self.focus_step(1),
                    KeyCode::BackTab => self.focus_step(-1),
                    _ => {
                        self.input.key(&k);
                        self.preset_idx = None;
                    }
                }
                return;
            }
            Focus::Path => {
                match k.code {
                    KeyCode::Esc => self.focus = Focus::Table,
                    KeyCode::Enter => {
                        self.focus = Focus::Table;
                        let typed = self.path_input.text.trim().to_string();
                        if !typed.is_empty() {
                            // the core says whether the file reads as prompts, and which file it is
                            match self.client.call(None, "prompts", serde_json::json!({"builtin": false, "files": [typed]})) {
                                Ok(v) => {
                                    let p = PathBuf::from(v["files"][0]["path"].as_str().unwrap_or(&typed));
                                    self.eval.error = None;
                                    self.status = format!("added eval file {}", p.display());
                                    self.eval.files.push(p);
                                    self.path_input.set("");
                                }
                                Err(e) => self.eval.error = Some(prompts_reason(&e)),
                            }
                        }
                    }
                    _ => self.path_input.key(&k),
                }
                return;
            }
            Focus::Normal | Focus::Side | Focus::SideEdit | Focus::Palette | Focus::LabForm | Focus::LabResult | Focus::LabJobs | Focus::LabEdit => {}
            // the panes without a text box: a key typed in one of them is a key of key
            // mode, so the letter keys (t T p P m M s S z q k n h) work from all of them
            Focus::Output | Focus::Strip | Focus::Table | Focus::Detail | Focus::Settings | Focus::SettingsEdit => {}
        }
        if matches!(self.view, View::Lab | View::Settings) && !matches!(k.code, KeyCode::Char('1'..='6') | KeyCode::Tab | KeyCode::BackTab | KeyCode::Esc) {
            // the sampling keys of the other views mean nothing here
            return;
        }
        if ctrl && k.code == KeyCode::Char('l') {
            self.cancel_job();
            // the core forgets the run whose panes are blanked
            self.run_forget();
            self.panes = vec![Pane::empty(), Pane::empty()];
            self.arena_run = 0;
            self.status = "cleared".into();
            return;
        }
        if self.view == View::Arena && matches!(self.focus, Focus::Normal | Focus::Output | Focus::Table) && self.arena_key(&k) {
            return;
        }
        match k.code {
            KeyCode::Char(c @ '1'..='6') => self.switch_view(View::ALL[c as usize - '1' as usize]),
            KeyCode::Tab => self.focus_step(1),
            KeyCode::BackTab => self.focus_step(-1),
            KeyCode::Char(' ') if self.view != View::Chat => {
                // the highlighted model's context menu, anchored at its row when it is on screen
                self.eval_follow();
                let at = self.regions.borrow().find(&mouse::Hit::Model(self.sel)).map(|r| (r.x + 4, r.y + 1)).unwrap_or((2, 2));
                self.open_ctx_menu(self.sel, at.0, at.1);
            }
            KeyCode::Char('o') if self.view == View::Eval => self.eval_sort_next(),
            KeyCode::Char('O') if self.view == View::Eval => {
                if let Some((c, desc)) = self.eval_sort {
                    self.eval_sort = Some((c, !desc));
                    self.status = format!("eval table sorted by {} ({})", eval_view::head_of(c).0, if !desc { "descending" } else { "ascending" });
                }
            }
            KeyCode::Up => {
                if self.view == View::Eval && !self.eval.results.is_empty() {
                    self.eval_move(-1);
                } else if self.sel > 0 {
                    self.sel -= 1;
                }
            }
            KeyCode::Down => {
                if self.view == View::Eval && !self.eval.results.is_empty() {
                    self.eval_move(1);
                } else if self.sel + 1 < self.entries.len() {
                    self.sel += 1;
                }
            }
            KeyCode::PageUp if self.view == View::Eval => self.eval_detail_scroll = self.eval_detail_scroll.saturating_sub(5),
            KeyCode::PageDown if self.view == View::Eval => {
                let max = self.regions.borrow().scrolls.iter().rev().find_map(|(_, s)| if let mouse::Scroll::EvalDetail(max) = s { Some(*max) } else { None }).unwrap_or(0);
                self.eval_detail_scroll = (self.eval_detail_scroll + 5).min(max);
            }
            KeyCode::PageUp => {
                for i in 0..self.panes.len() {
                    self.scroll_pane(i, 5);
                }
            }
            KeyCode::PageDown => {
                for i in 0..self.panes.len() {
                    self.scroll_pane(i, -5);
                }
            }
            KeyCode::Home => {
                // to the top of the output; End returns to the latest and follows it again
                for i in 0..self.panes.len() {
                    self.panes[i].scroll_back = self.pane_max(i).unwrap_or(0);
                }
            }
            KeyCode::End => {
                for p in self.panes.iter_mut() {
                    p.scroll_back = 0;
                }
                self.arena_table_back = 0;
            }
            KeyCode::Enter => self.run_current(),
            KeyCode::Esc => {
                if self.busy() {
                    self.cancel_job();
                    self.status = "stopped".into();
                } else if self.view != View::Playground {
                    self.switch_view(View::Playground);
                }
            }
            KeyCode::Char('e') => {
                // navigation only: a run starts on Enter or the run button
                self.switch_view(View::Eval);
                if !self.eval.running && self.eval.results.is_empty() {
                    self.status = "eval suite: Enter (or the run button) scores every model; f adds a .txt / .jsonl file".into();
                }
            }
            KeyCode::Char('i') | KeyCode::Char('/') if self.view != View::Eval => self.focus = Focus::Prompt,
            KeyCode::Char('f') if self.view == View::Eval => self.focus = Focus::Path,
            KeyCode::Char('x') if self.view == View::Eval => {
                self.eval.files.clear();
                self.status = "custom eval files cleared".into();
            }
            KeyCode::Char('c') => self.switch_view(View::Chat),
            KeyCode::Char('t') => self.temperature = ((self.temperature + 0.1) * 10.0).round().min(20.0) / 10.0,
            KeyCode::Char('T') => self.temperature = ((self.temperature - 0.1) * 10.0).round().max(0.0) / 10.0,
            KeyCode::Char('p') => self.top_p = ((self.top_p + 0.05) * 20.0).round().min(20.0) / 20.0,
            KeyCode::Char('P') => self.top_p = ((self.top_p - 0.05) * 20.0).round().max(1.0) / 20.0,
            KeyCode::Char('m') => self.max_tokens = (self.max_tokens * 2).min(4096),
            KeyCode::Char('M') => self.max_tokens = (self.max_tokens / 2).max(8),
            KeyCode::Char('s') | KeyCode::Char('S') => {
                // stepping the seed pins it
                let i = self.view_idx();
                self.seed_random[i] = false;
                self.seed = if k.code == KeyCode::Char('s') { self.seed.wrapping_add(1) } else { self.seed.wrapping_sub(1) };
                self.status = format!("seed fixed at {}", self.seed);
            }
            KeyCode::Char('z') => {
                let i = self.view_idx();
                self.seed_random[i] = !self.seed_random[i];
                self.status = if self.seed_random[i] { "seed: random every run (the seed used is shown with each run)".into() } else { format!("seed: fixed at {}", self.seed) };
            }
            KeyCode::Char('q') => {
                self.qat = !self.qat;
                self.status = format!("quantization: {}", self.quant().label());
                self.live_retune(self.quant().label().to_string());
            }
            KeyCode::Char('k') => self.cycle_k(),
            KeyCode::Char('n') => {
                self.n64_pace = !self.n64_pace;
                self.status = if self.n64_pace { "N64 speed simulation ON: output paced at each model's retail n64_tps".into() } else { "N64 speed simulation off".into() };
            }
            KeyCode::Char('h') => self.heat = !self.heat,
            KeyCode::Char('[') => self.set_preset(-1),
            KeyCode::Char(']') => self.set_preset(1),
            KeyCode::Char('r') => self.rescan(),
            _ => {}
        }
    }

    fn on_paste(&mut self, s: &str) {
        self.dirty = true;
        self.balloon = None;
        let s = s.replace("\r\n", "\n").replace('\r', "\n");
        if self.flag_dialog_paste(&s) {
            return;
        }
        match self.focus {
            Focus::Prompt if self.view == View::Chat => self.chat.input.insert(&s),
            Focus::Prompt => {
                self.input.insert(&s);
                self.preset_idx = None;
            }
            Focus::Path => self.path_input.insert(s.trim()),
            Focus::SideEdit => self.chat.edit.insert(s.trim()),
            Focus::LabEdit => self.lab.edit.insert(s.trim()),
            Focus::SettingsEdit => self.settings_ui.edit.insert(s.trim()),
            Focus::Normal | Focus::Side | Focus::Palette | Focus::LabForm | Focus::LabResult | Focus::LabJobs => {}
            Focus::Output | Focus::Strip | Focus::Table | Focus::Detail | Focus::Settings => {}
        }
    }
}

/// How long the event loop waits for input: 16 ms while something animates, else 100 ms,
/// and no longer than the pointer still has to rest before its balloon opens.
fn poll_timeout(animating: bool, dwell_left: Option<Duration>) -> Duration {
    let base = Duration::from_millis(if animating { 16 } else { 100 });
    match dwell_left {
        Some(left) => base.min(left.max(Duration::from_millis(1))),
        None => base,
    }
}

/// The TUI, on the settings the binary loaded for it (`Settings::builtin()` under
/// `--no-settings`). A settings file that could not be read does not stop it: the binary
/// hands over the built-in defaults with no save target and the reason, which is shown on
/// the status line.
pub fn run(root: PathBuf, settings: Settings) -> Result<()> {
    run_with_remote(root, settings, None)
}

/// Runs the TUI connected as a network client to a remote `tachibana serve` daemon.
pub fn run_remote(root: PathBuf, settings: Settings, remote: Arc<tachibana::client::RemoteClient>) -> Result<()> {
    run_with_remote(root, settings, Some(remote))
}

fn run_with_remote(root: PathBuf, settings: Settings, remote: Option<Arc<tachibana::client::RemoteClient>>) -> Result<()> {
    use std::io::IsTerminal;
    let mut app = App::new(root)?;
    if let Some(rem) = remote {
        app.status = format!("connected to {}", rem.base_url());
        app.client = client::Client::remote(rem);
    }
    if !std::io::stdout().is_terminal() {
        bail!("the TUI needs a terminal and standard output is not one; give a command to run without it (see --help)");
    }
    // the only place the environment is asked about colour, and only for the depth `auto`
    app.detected = theme::Depth::detect();
    app.use_settings(settings);
    // from here to the end of the run the screen is ours: memory-guard warnings are shown
    // on the status line, not written to stderr
    let sink = WarningSink::install();
    let mut terminal = ratatui::init();
    // ratatui's panic hook restores the screen; mouse reporting and bracketed paste are
    // ours to switch off first, or a crash leaves the shell printing escape codes
    let prev = std::panic::take_hook();
    std::panic::set_hook(Box::new(move |info| {
        let _ = execute!(std::io::stdout(), DisableMouseCapture, DisableBracketedPaste);
        prev(info);
    }));
    let _ = execute!(std::io::stdout(), EnableBracketedPaste);
    let mut capturing = false;
    let result = (|| -> Result<()> {
        loop {
            if app.mouse_capture != capturing {
                capturing = app.mouse_capture;
                if capturing {
                    execute!(std::io::stdout(), EnableMouseCapture)?;
                } else {
                    execute!(std::io::stdout(), DisableMouseCapture)?;
                }
            }
            app.drain();
            app.tick();
            // the pointer has rested long enough on one thing: its balloon opens
            app.dwell_tick();
            // draw only when something changed or is animating; an idle screen costs nothing
            let animating = app.busy();
            if app.needs_draw() {
                terminal.draw(|f| ui::draw(f, &mut app))?;
            }
            if event::poll(poll_timeout(animating, app.dwell_left()))? {
                loop {
                    match event::read()? {
                        Event::Key(k) if k.kind != KeyEventKind::Release => app.on_key(k),
                        Event::Paste(s) => app.on_paste(&s),
                        Event::Mouse(m) => app.on_mouse(m),
                        Event::Resize(_, _) | Event::FocusGained => {
                            // the regions a balloon points at are those of the old frame
                            app.balloon = None;
                            app.hover = None;
                            app.dirty = true;
                        }
                        _ => {}
                    }
                    if app.quit || !event::poll(Duration::ZERO)? {
                        break;
                    }
                }
            }
            if app.quit {
                return Ok(());
            }
        }
    })();
    let _ = execute!(std::io::stdout(), DisableMouseCapture, DisableBracketedPaste);
    ratatui::restore();
    // the terminal is the shell's again: warnings go back to stderr
    drop(sink);
    // nothing listens once the app has left: the page of "Open in a browser" stops here
    app.web.stop();
    app.remember();
    // the bus hears that this client is gone
    app.client.close();
    result
}

/// Why a file does not read as prompts, as `prompts` says it, without the op's lead-in
/// (`prompts: <file> cannot be read as prompts: `): the eval view's error line has the file
/// in the box above it.
fn prompts_reason(e: &anyhow::Error) -> String {
    let text = format!("{e:#}");
    match text.split_once(" cannot be read as prompts: ") {
        Some((_, reason)) => reason.to_string(),
        None => text,
    }
}

/// The "Sort results by" setting (`run`, or a column and a direction: `ce asc`) as the eval
/// table's sort.
fn eval_sort_of(text: &str) -> Option<(mouse::EvalCol, bool)> {
    let (col, dir) = text.trim().rsplit_once(' ')?;
    let plain = |s: &str| s.chars().filter(|c| c.is_ascii_alphanumeric()).collect::<String>().to_ascii_lowercase();
    let want = plain(col);
    let col = mouse::EvalCol::ALL.into_iter().find(|c| {
        let label = plain(c.label());
        label == want || label.trim_end_matches("tps").trim_end_matches("ts") == want
    })?;
    Some((col, dir.eq_ignore_ascii_case("desc")))
}

#[cfg(test)]
mod tests;
