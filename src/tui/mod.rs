//! The NAVI terminal: model browser, streaming playground, A/B arena, multi-turn chat and
//! eval suite.
//! Inference never runs on this thread; jobs run on worker threads and report over a channel.

mod arena;
mod chat_view;
mod chrome;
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
mod settings_view;
mod theme;
mod ui;
mod widgets;

use anyhow::{bail, Result};
use crossterm::event::{self, DisableBracketedPaste, DisableMouseCapture, EnableBracketedPaste, EnableMouseCapture, Event, KeyCode, KeyEvent, KeyEventKind, KeyModifiers};
use crossterm::execute;
use tachibana::eval::{self, EvalPrompt, Report, VariantResult};
use tachibana::chat::ChatEvent;
use tachibana::gen::{self, GenEvent, GenParams, Side, StopReason};
use tachibana::model::{Model, QuantMode};
use tachibana::ops::{guard, Ctx, SessionHold};
use tachibana::resources::{Governor, Overrides, Policy, SessionScope};
use tachibana::registry::{self, Entry, Support};
use tachibana::sample::{SampleParams, TokenStat};
use tachibana::settings::{self, Settings};
use tachibana::tok::{Tokenizer, Utf8Stream};
use ratatui::layout::Rect;
use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{channel, Receiver, Sender};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant, SystemTime};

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

    /// The name on the tab.
    pub fn name(self) -> &'static str {
        match self {
            View::Playground => "Playground",
            View::Arena => "Arena",
            View::Chat => "Chat",
            View::Eval => "Eval",
            View::Lab => "Lab",
            View::Settings => "Settings",
        }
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

/// A piece of streamed output.
pub struct Tok {
    pub text: String,
    pub stat: TokenStat,
    pub special: bool,
    /// Not a model token: a marker for a live setting change (`[N64-QAT]`, `[k=2]`).
    pub marker: bool,
}

pub struct Pane {
    pub title: String,
    pub sub: String,
    /// The prompt as fed, split into (text, is_special).
    pub prefix: Vec<(String, bool)>,
    pub toks: Vec<Tok>,
    utf8: Utf8Stream,
    prev: Option<u32>,
    /// Tokens currently shown (fractional while pacing at N64 speed).
    pub revealed: f64,
    pub n64_tps: Option<f64>,
    pub mac_tps: f64,
    pub prime: Option<(usize, f64, usize)>,
    pub done: Option<StopReason>,
    /// Lines scrolled up from the bottom.
    pub scroll_back: usize,
    pub active: bool,
    /// ID of the model this pane is running.
    pub model_id: String,
    /// Token IDs the pane was started with (to rebuild the context on a live toggle).
    pub prompt: Vec<u32>,
    /// How the generation was run (seed, sampling, quant): what a flag record needs.
    pub run: Option<flag_view::PaneRun>,
    /// `good` / `bad` (playground) or `winner` (arena) once flagged.
    pub flagged: Option<&'static str>,
}

impl Pane {
    fn empty() -> Self {
        Self {
            title: String::new(),
            sub: String::new(),
            prefix: Vec::new(),
            toks: Vec::new(),
            utf8: Utf8Stream::default(),
            prev: None,
            revealed: 0.0,
            n64_tps: None,
            mac_tps: 0.0,
            prime: None,
            done: None,
            scroll_back: 0,
            active: false,
            model_id: String::new(),
            prompt: Vec::new(),
            run: None,
            flagged: None,
        }
    }
    pub fn shown(&self) -> usize {
        (self.revealed.floor() as usize).min(self.toks.len())
    }
    pub fn gen_count(&self) -> usize {
        self.toks.iter().filter(|t| !t.marker).count()
    }
    /// Generated tokens are still waiting to be shown (N64-paced display).
    pub fn pending(&self) -> bool {
        self.active && self.shown() < self.toks.len()
    }
    /// Drops the tokens that were generated but not shown yet.
    fn truncate_to_shown(&mut self) {
        let n = self.shown();
        self.toks.truncate(n);
        self.revealed = n as f64;
        self.utf8 = Utf8Stream::default();
        self.prev = self.toks.iter().rev().find(|t| !t.marker).map(|t| t.stat.id).or(self.prompt.last().copied());
    }
    fn gen_ids(&self) -> Vec<u32> {
        self.toks.iter().filter(|t| !t.marker).map(|t| t.stat.id).collect()
    }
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

#[derive(Default)]
pub struct EvalState {
    pub running: bool,
    pub total: usize,
    pub done: usize,
    pub label: String,
    pub results: Vec<VariantResult>,
    pub report: Option<(PathBuf, PathBuf)>,
    pub error: Option<String>,
    pub sel: usize,
    pub files: Vec<PathBuf>,
}

enum Msg {
    Status(u64, String),
    Gen(u64, GenEvent),
    Failed(u64, String),
    /// The memory governor refused a load: its refusal object.
    Refused(u64, serde_json::Value),
    EvalProgress(u64, usize, String),
    EvalResult(u64, VariantResult),
    EvalDone(u64, std::result::Result<(PathBuf, PathBuf), String>),
    Chat(u64, ChatEvent),
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum JobKind {
    Playground,
    Arena,
    Eval,
    Chat,
}

/// The session reservations of a playground or arena run: one per pane, at the model's own
/// context length. The worker fills it before it generates and keeps a handle until it
/// returns; the job keeps the other. `gen::run` frees its sessions when it returns, so the
/// reservations go when the run has ended for both: finished, stopped, superseded, or its
/// view left.
type RunHolds = Arc<Mutex<Vec<SessionHold>>>;

struct Job {
    id: u64,
    kind: JobKind,
    cancel: Arc<AtomicBool>,
    holds: RunHolds,
}

/// Memory-guard warnings the ops layer raised and the app has not shown yet. Any thread
/// writes (a worker loading a model, a job being admitted); the UI thread takes them in
/// `App::warnings_drain`.
type WarningInbox = Arc<Mutex<Vec<String>>>;

/// While this lives, the text of every `warn` verdict of the memory governor goes to the
/// inbox instead of stderr, where it would be written across the screen the TUI owns.
/// Dropping it gives stderr back. The sink is process-wide (`guard::set_warning_sink`).
struct WarningSink;

impl WarningSink {
    fn install(inbox: &WarningInbox) -> Self {
        let inbox = inbox.clone();
        guard::set_warning_sink(Some(Box::new(move |message: &str| inbox.lock().unwrap_or_else(|p| p.into_inner()).push(message.to_string()))));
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

/// A model as the views cache it: its directory and the file time of its weights, which is
/// what `Ctx::load_with` goes by. An export written again under the same ID is another key.
type CacheKey = (PathBuf, Option<SystemTime>);
type Cache = Arc<Mutex<HashMap<CacheKey, Arc<Model>>>>;

fn cache_key(e: &Entry) -> CacheKey {
    (e.dir.clone(), std::fs::metadata(e.dir.join("model.safetensors")).and_then(|m| m.modified()).ok())
}

/// Whether the views hold `e` as it is on disk now.
fn cache_has(cache: &Cache, e: &Entry) -> bool {
    cache.lock().unwrap().contains_key(&cache_key(e))
}

/// Loads a model for a TUI view through the ops context, so through the memory governor
/// and its shared model cache. `cache` only holds the handles the views are using (a model
/// somebody holds is never evicted); when a load is refused the idle handles are dropped
/// and the load is tried once more, so models the views no longer need make room. A handle
/// to weights that have since been exported again is dropped before the new ones are
/// loaded: the context gives the old reservation back, so keeping the old weights would
/// leave them allocated and off the books.
fn get_model(ctx: &Ctx, cache: &Cache, e: &Entry, ov: &Overrides) -> Result<Arc<Model>> {
    let key = cache_key(e);
    {
        let mut c = cache.lock().unwrap();
        if let Some(m) = c.get(&key) {
            return Ok(m.clone());
        }
        c.retain(|k, _| k.0 != e.dir);
    }
    let m = match ctx.load_with(e, ov) {
        Ok(m) => m,
        Err(err) if guard::refusal(&err).is_some() && !cache.lock().unwrap().is_empty() => {
            cache.lock().unwrap().clear();
            ctx.load_with(e, ov)?
        }
        Err(err) => return Err(err),
    };
    cache.lock().unwrap().insert(key, m.clone());
    Ok(m)
}

/// A failed load as a message for the event loop: a governor refusal keeps its numbers.
fn load_failed(id: u64, e: &Entry, err: &anyhow::Error) -> Msg {
    match guard::refusal(err) {
        Some(a) => Msg::Refused(id, guard::refusal_json(a)),
        None => Msg::Failed(id, format!("loading {}: {err:#}", e.id)),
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
    seed_counter: u64,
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
    pub presets: Vec<EvalPrompt>,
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
    /// Bytes on the governor's books when the status line last read them.
    mem_seen: u64,
    /// Memory-guard warnings not shown yet (`run` points the ops layer's warning sink here).
    mem_warnings: WarningInbox,
    /// The warning the status line is showing, and the run that was current when it was
    /// raised. That run's own progress lines do not replace it; anything else that sets
    /// the status does, a later run's progress included.
    mem_notice: Option<(String, Option<u64>)>,
    /// The operations context: the model cache, the job manager and the memory governor
    /// every load of every view goes through.
    pub ctx: Arc<Ctx>,
    /// The arena's memory-guard scope ("this session: until you leave the arena").
    pub arena_scope: SessionScope,
    /// The lab view.
    pub lab: lab::LabUi,
    /// The action table the hints line, the menu and the help overlay are generated from.
    pub keymap: Vec<keymap::Action>,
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
    tx: Sender<Msg>,
    rx: Receiver<Msg>,
    cache: Cache,
    quit: bool,
    last_tick: Instant,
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
    // ---- the shell's own state ----
    /// The settings of this run: the built-in defaults until `run` hands over what the
    /// binary loaded (`use_settings`). A control in a view changes the session only
    /// (`Settings::set_session`, see `session_sync`); nothing is saved except by "Save these
    /// as my defaults" and by the Settings tab, and only to `settings.save_to`.
    pub settings: Settings,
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
}

impl App {
    fn new(root: PathBuf) -> Result<Self> {
        if !root.is_dir() {
            bail!("models root {} does not exist (use --root or LAIN_MODELS_ROOT)", root.display());
        }
        // one governor per TUI run: its process scope is "until this TUI exits"
        let governor = if cfg!(test) {
            // tests never depend on how much memory the machine has free right now
            Governor::new(Arc::new(tachibana::resources::FixedProbe::machine(256 << 30, 192 << 30, 8)), Default::default(), None)
        } else {
            Governor::from_env()
        };
        Self::with_ctx(Ctx::open_with(root, governor)?)
    }

    /// The app over a given operations context (tests pass one whose governor reads a
    /// fixed probe).
    fn with_ctx(ctx: Arc<Ctx>) -> Result<Self> {
        let root = ctx.root.clone();
        let tok: Arc<Tokenizer> = ctx.tok.clone();
        let entries = ctx.entries();
        let presets = eval::load_builtin(&root).unwrap_or_default();
        let (tx, rx) = channel();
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
            seed_counter: 0,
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
            presets,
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
            mem_seen: 0,
            mem_warnings: Arc::default(),
            mem_notice: None,
            arena_scope: ctx.governor.session("arena"),
            lab: lab::LabUi::new(&ctx),
            ctx,
            keymap: keymap::default_keymap(),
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
            tx,
            rx,
            cache: Arc::new(Mutex::new(HashMap::new())),
            quit: false,
            last_tick: Instant::now(),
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
            settings: Settings::builtin(),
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
        };
        app.report_dir = app.root.join("reports");
        // the built-in settings: the theme, the sampling values and the rest start from the
        // one table of defaults (`settings::DEFS`), not from the literals above
        app.apply_settings();
        app.mem_refresh();
        if let Some(i) = app.entries.iter().position(|e| e.runnable()) {
            app.sel = i;
        }
        app.default_arena_slots();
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
    /// first frame): hands a copy to the operations context (the lab's ops, the thread
    /// default, the memory guard), applies them, opens the view they ask for, and says on
    /// the status line what in the file was not taken as written.
    pub(super) fn use_settings(&mut self, settings: Settings) {
        self.ctx.set_settings(settings.clone());
        self.settings = settings;
        self.apply_settings();
        if self.settings.text(settings::key::ARENA_START_SLOTS).as_deref() == Some("last-used") {
            let ids: Vec<String> = self.settings.state("arena_slots").and_then(|v| v.as_array()).map(|a| a.iter().filter_map(|x| x.as_str().map(String::from)).collect()).unwrap_or_default();
            let slots: Vec<arena::Slot> = ids.iter().filter(|id| self.entry(id).map(|e| e.runnable()).unwrap_or(false)).map(|id| arena::Slot::auto(id)).collect();
            if !slots.is_empty() {
                self.arena = slots;
                self.default_arena_slots();
            }
        }
        if self.settings.text(settings::key::START_VIEW).as_deref() == Some("last") {
            let last = self.settings.state("last_view").and_then(|v| v.as_str()).and_then(|name| View::ALL.into_iter().find(|v| v.name().eq_ignore_ascii_case(name)));
            if let Some(v) = last {
                self.switch_view(v);
            }
        }
        let problems = self.settings.problems();
        if let Some(first) = problems.first() {
            self.status = match problems.len() {
                1 => format!("settings: {}", first.message),
                n => format!("settings: {} (+{} more)", first.message, n - 1),
            };
        }
        // the strip of the settings tab names the file and the profile from its first frame
        self.settings_mirror();
    }

    /// Makes the app follow `self.settings`: every setting the TUI reads itself (the ones
    /// section 10 of the design marks "this app", and the shared and profile ones a view
    /// starts from). Called when the app is built (on the built-in defaults), by
    /// `use_settings`, and by the Settings tab after it changed a value. Only a setting
    /// whose value changed since the last call is applied, and a value the session changed
    /// (`session_sync`) is a value in force: so applying again undoes nothing a view did.
    pub(super) fn apply_settings(&mut self) {
        use settings::key;
        let s = self.settings.clone();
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
        let sampling = Self::SAMPLING_KEYS.iter().fold(false, |any, k| changed(k) || any);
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
        if changed(key::FLAGS) {
            if let Some(dir) = s.path(key::FLAGS) {
                self.flag.count = tachibana::flag::Ledger::at(&dir).count();
                self.flag.dir = dir;
            }
        }
        drop(changed);
        self.applied = applied;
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
        let v = self.settings.sampling();
        self.temperature = v.temperature;
        self.top_p = v.top_p;
        self.max_tokens = v.max_tokens;
        self.seed = v.seed;
        let chat_random = self.settings.bool(settings::key::CHAT_SEED_RANDOM);
        self.seed_random = [v.seed_random, v.seed_random, chat_random, v.seed_random, v.seed_random, false];
        self.qat = v.n64;
        self.k_override = v.top_k;
        self.n64_pace = self.settings.bool(settings::key::PACE);
        self.heat = self.settings.bool(settings::key::HEAT);
    }

    /// The sampling settings a control of a view can change.
    const SAMPLING_KEYS: [&'static str; 10] = [
        settings::key::TEMPERATURE,
        settings::key::TOP_P,
        settings::key::MAX_TOKENS,
        settings::key::SEED,
        settings::key::SEED_RANDOM,
        settings::key::CHAT_SEED_RANDOM,
        settings::key::PRECISION,
        settings::key::TOP_K,
        settings::key::PACE,
        settings::key::HEAT,
    ];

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
    /// entry changed since the last pass becomes a session value of the settings (which
    /// the Settings tab shows as "session") and is never saved by itself. Cheap enough to
    /// run after every key and click.
    pub(super) fn session_sync(&mut self) {
        for (key, now) in self.session_values() {
            let held = self.settings.get(key);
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
                // a value the table does not take (a theme it does not list) stays the app's own
                let _ = self.settings.set_session(key, now);
            }
        }
    }

    /// Sampling, "Back to my defaults": drops what the session changed and takes the
    /// sampling values the settings hold (a profile, the saved file, the built-in defaults).
    pub(super) fn sampling_reset(&mut self) {
        for key in Self::SAMPLING_KEYS {
            self.settings.clear_session(key);
        }
        self.apply_sampling();
        self.status = "sampling: back to your defaults".into();
    }

    /// Sampling, "Save these as my defaults": the session's sampling values become saved
    /// values and the settings file is written, when this run has one.
    pub(super) fn sampling_save(&mut self) {
        self.session_sync();
        let kept = self.settings.keep_session(&Self::SAMPLING_KEYS);
        self.status = match self.settings.save() {
            Ok(settings::Saved::Written(path)) => format!("saved: {kept} sampling {} to {}", if kept == 1 { "setting" } else { "settings" }, path.display()),
            Ok(settings::Saved::NoTarget) => settings::NOT_SAVED.to_string(),
            Err(e) => format!("failed: the settings were not saved: {e:#}"),
        };
        self.ctx.set_settings(self.settings.clone());
    }

    /// What the app remembers between runs, written when it exits and only when a setting
    /// asks for it ("Open on: the last view used", "Slots when the arena opens: the last
    /// ones used"): with the built-in defaults nothing is ever written.
    fn remember(&mut self) {
        let mut changed = false;
        if self.settings.text(settings::key::START_VIEW).as_deref() == Some("last") {
            let name = serde_json::json!(self.view.name().to_lowercase());
            if self.settings.state("last_view") != Some(&name) {
                self.settings.set_state("last_view", name);
                changed = true;
            }
        }
        if self.settings.text(settings::key::ARENA_START_SLOTS).as_deref() == Some("last-used") {
            let slots = serde_json::json!(self.arena.iter().map(|s| s.model.clone()).collect::<Vec<_>>());
            if self.settings.state("arena_slots") != Some(&slots) {
                self.settings.set_state("arena_slots", slots);
                changed = true;
            }
        }
        if changed {
            // the session's values are not part of what is remembered
            let _ = self.settings.save();
        }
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

    fn rescan(&mut self) {
        let keep = self.selected().map(|e| e.id.clone());
        match registry::scan(&self.root, Some(self.tok.vocab_size())) {
            Ok(entries) => {
                self.entries = entries;
                self.cache.lock().unwrap().clear();
                let _ = self.ctx.rescan();
                self.sel = keep.and_then(|id| self.entries.iter().position(|e| e.id == id)).unwrap_or(0).min(self.entries.len().saturating_sub(1));
                self.default_arena_slots();
                if let Ok(p) = eval::load_builtin(&self.root) {
                    self.presets = p;
                }
                let bad = self.entries.iter().filter(|e| !e.runnable()).count();
                self.status = format!("rescanned: {} models{}", self.entries.len(), if bad > 0 { format!(", {bad} unsupported") } else { String::new() });
            }
            Err(e) => self.status = format!("rescan failed: {e:#}"),
        }
    }

    /// User stop: ends the running job and drops generated tokens that were not shown yet (a
    /// paced reveal may still be buffering them).
    fn cancel_job(&mut self) {
        let kind = self.job.as_ref().map(|j| j.kind);
        if let Some(j) = self.job.take() {
            j.cancel.store(true, Ordering::Relaxed);
            if j.kind == JobKind::Eval {
                self.eval.running = false;
                self.eval.label = "cancelled".into();
            }
        }
        if kind == Some(JobKind::Eval) {
            return;
        }
        self.chat_close_turn();
        for p in self.panes.iter_mut() {
            if p.active && (p.done.is_none() || p.pending()) {
                p.truncate_to_shown();
                p.done = Some(StopReason::Cancelled);
            }
        }
    }

    /// Something is streaming or still being revealed.
    pub fn busy(&self) -> bool {
        self.running() || self.panes.iter().any(|p| p.pending()) || self.chat.conv.busy()
    }

    /// A view has work going on: its tab says so, also while another view is in front
    /// (the eval suite keeps running; the lab's jobs do).
    pub(super) fn view_busy(&self, v: View) -> bool {
        let kind = self.job.as_ref().map(|j| j.kind);
        match v {
            View::Playground => kind == Some(JobKind::Playground) || (self.view == v && self.panes.iter().any(|p| p.pending())),
            View::Arena => kind == Some(JobKind::Arena) || (self.view == v && self.panes.iter().any(|p| p.pending())),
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

    /// The seed for a run started now: a fresh one when the view is in random mode (it also
    /// becomes `self.seed`, so the run can be repeated by switching to fixed).
    fn run_seed(&mut self) -> u64 {
        if self.seed_random[self.view_idx()] {
            self.seed_counter = self.seed_counter.wrapping_add(1);
            let mut x = (self.started.elapsed().as_nanos() as u64) ^ self.seed_counter.wrapping_mul(0x9E3779B97F4A7C15) ^ self.seed.rotate_left(23);
            x = (x ^ (x >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
            x = (x ^ (x >> 27)).wrapping_mul(0x94D049BB133111EB);
            self.seed = (x ^ (x >> 31)) % 1_000_000;
        }
        self.seed
    }

    fn new_job(&mut self, kind: JobKind) -> (u64, Arc<AtomicBool>) {
        // supersede the running job without touching the panes the new one just set up
        if let Some(j) = self.job.take() {
            j.cancel.store(true, Ordering::Relaxed);
            if j.kind == JobKind::Eval {
                self.eval.running = false;
            }
            if j.kind == JobKind::Chat && kind != JobKind::Chat {
                self.chat_close_turn();
            }
        }
        let id = self.next_job;
        self.next_job += 1;
        let cancel = Arc::new(AtomicBool::new(false));
        self.run_started = Some(Instant::now());
        self.job = Some(Job { id, kind, cancel: cancel.clone(), holds: RunHolds::default() });
        (id, cancel)
    }

    /// The memory-guard overrides the loads and session reservations of a run carry: the
    /// view's session scope, and an invocation override when the user answered the dialog
    /// with "run anyway".
    fn load_overrides(&mut self, kind: JobKind) -> Overrides {
        let arena = kind == JobKind::Arena;
        let force = std::mem::take(&mut self.mem_run_ok);
        self.view_overrides(arena, force)
    }

    /// The overrides of the arena's scope, or of the scope the playground, chat and eval
    /// views share; `force` is one "anyway" answer of the memory dialog.
    fn view_overrides(&self, arena: bool, force: bool) -> Overrides {
        let scope = if arena { self.arena_scope.clone() } else { self.ctx.session.clone() };
        let off = force || self.mem_exit_ok || (arena && self.mem_session_ok);
        Overrides { invocation: off.then_some(Policy::Off), job: None, session: Some(scope) }
    }

    /// Session reservations follow what the views can still use. The chat's session and its
    /// reservation go when the chat view is left or another model is selected (the next
    /// turn opens a new session and primes it from the transcript). The views are switched
    /// and models picked from several places (keys, the mouse, the menus), so this is
    /// checked after every key and on every tick rather than at each of them.
    fn sessions_sync(&mut self) {
        if let Some(dir) = self.chat.session_dir() {
            if self.view != View::Chat || self.selected().map(|e| e.dir.as_path()) != Some(dir) {
                self.chat.drop_kv();
            }
        }
        // the status line's memory figures follow the books (the lab view refreshes its own)
        let reserved = self.ctx.governor.reserved_bytes();
        if reserved != self.mem_seen {
            self.mem_seen = reserved;
            if self.view != View::Lab {
                self.mem_refresh();
            }
        }
    }

    fn params(&self, max_tokens: usize, seed: u64) -> GenParams {
        GenParams { sample: SampleParams { temperature: self.temperature, top_p: self.top_p }, max_tokens, seed, stop: GenParams::default_stop() }
    }

    fn prefix_of(&self, ids: &[u32]) -> Vec<(String, bool)> {
        let mut out: Vec<(String, bool)> = Vec::new();
        let mut utf8 = Utf8Stream::default();
        let mut prev = None;
        for &id in ids {
            if id == self.tok.bos && prev.is_none() {
                prev = Some(id);
                continue;
            }
            let special = self.tok.is_special(id) && self.tok.is_control(id);
            let text = utf8.push(self.tok.decode_token(prev, id));
            prev = Some(id);
            match out.last_mut() {
                Some((s, sp)) if *sp == special => s.push_str(&text),
                _ => out.push((text, special)),
            }
        }
        out
    }

    fn side_label(e: &Entry, quant: QuantMode, k: Option<usize>) -> String {
        match k {
            Some(k) => format!("{} · k={k}", quant.label()),
            None => {
                let _ = e;
                quant.label().to_string()
            }
        }
    }

    fn spawn_gen(&mut self, kind: JobKind, specs: Vec<(Entry, QuantMode, Option<usize>)>, prompt: Vec<u32>, params: GenParams) {
        let (id, cancel) = self.new_job(kind);
        let holds = self.job.as_ref().map(|j| j.holds.clone()).unwrap_or_default();
        let tx = self.tx.clone();
        let cache = self.cache.clone();
        let (ctx, ov) = (self.ctx.clone(), self.load_overrides(kind));
        std::thread::spawn(move || {
            let mut sides = Vec::new();
            for (e, quant, k) in &specs {
                if !cache_has(&cache, e) {
                    let _ = tx.send(Msg::Status(id, format!("loading {} …", e.id)));
                }
                match get_model(&ctx, &cache, e, &ov) {
                    Ok(model) => sides.push(Side { model, quant: *quant, top_k: *k }),
                    Err(err) => {
                        let _ = tx.send(load_failed(id, e, &err));
                        return;
                    }
                }
            }
            // one session per pane at the model's own context length (what `gen::run`
            // allocates), asked for before anything is generated; a refusal starts nothing
            let mut held = Vec::with_capacity(sides.len());
            for (i, (side, (e, _, _))) in sides.iter().zip(&specs).enumerate() {
                let label = match kind {
                    JobKind::Arena => format!("arena pane {} on {}", arena::slot_label(i), e.id),
                    _ => format!("playground on {}", e.id),
                };
                match ctx.hold_sessions_with(&side.model, 0, 1, &label, &ov) {
                    Ok(h) => held.push(h),
                    Err(err) => {
                        let _ = tx.send(load_failed(id, e, &err));
                        return;
                    }
                }
            }
            *holds.lock().unwrap_or_else(|p| p.into_inner()) = held;
            let _ = tx.send(Msg::Status(id, "generating".into()));
            gen::run(&sides, &prompt, &params, &cancel, |ev| {
                let _ = tx.send(Msg::Gen(id, ev));
            });
        });
    }

    fn start_playground(&mut self) {
        let Some(e) = self.selected().cloned() else { return };
        self.cancel_job();
        if let Support::Unsupported(why) = &e.support {
            self.status = format!("{} is unsupported: {why}", e.id);
            return;
        }
        let text = self.input.text.clone();
        let ids = self.tok.encode(&text, true, false);
        let quant = self.quant();
        let k = self.eff_k(&e);
        let mut pane = Pane::empty();
        pane.title = e.display_name.clone();
        pane.sub = Self::side_label(&e, quant, k);
        pane.prefix = self.prefix_of(&ids);
        pane.n64_tps = e.n64_tps;
        pane.prev = ids.last().copied();
        pane.active = true;
        pane.model_id = e.id.clone();
        pane.prompt = ids.clone();
        self.panes = vec![pane, Pane::empty()];
        self.arena_run = 0;
        let seed = self.run_seed();
        self.panes[0].run = Some(flag_view::PaneRun { quant: quant.label().to_string(), top_k: k, temperature: self.temperature, top_p: self.top_p, max_new: self.max_tokens, seed, retuned: false });
        let params = self.params(self.max_tokens, seed);
        self.spawn_gen(JobKind::Playground, vec![(e, quant, k)], ids, params);
    }

    /// `q` / `k` while the playground is streaming, or while an N64-paced reveal is still
    /// showing a finished generation: continue from what is on screen under the new setting.
    /// Tokens generated but not shown yet are dropped (they were produced under the old
    /// setting), and the worker re-primes the KV cache from the prompt plus the shown tokens,
    /// since the cached K/V were built by the old weights or routing.
    fn live_retune(&mut self, marker: String) {
        if self.view != View::Playground {
            return;
        }
        let streaming = self.job.as_ref().map(|j| j.kind == JobKind::Playground).unwrap_or(false);
        if !streaming && !self.panes[0].pending() {
            return;
        }
        let Some(e) = self.entry(&self.panes[0].model_id).cloned() else { return };
        let quant = self.quant();
        let k = self.eff_k(&e);
        let max_tokens = self.max_tokens;
        let pane = &mut self.panes[0];
        pane.truncate_to_shown();
        let generated = pane.gen_count();
        let remaining = max_tokens.saturating_sub(generated);
        let mut ctx = pane.prompt.clone();
        ctx.extend(pane.gen_ids());
        pane.toks.push(Tok { text: format!("[{marker}]"), stat: TokenStat::default(), special: true, marker: true });
        pane.revealed = pane.toks.len() as f64;
        pane.sub = Self::side_label(&e, quant, k);
        pane.flagged = None;
        if let Some(run) = pane.run.as_mut() {
            run.quant = quant.label().to_string();
            run.top_k = k;
            run.retuned = true;
        }
        if remaining == 0 {
            if let Some(j) = self.job.take() {
                j.cancel.store(true, Ordering::Relaxed);
            }
            self.panes[0].done = Some(StopReason::MaxTokens);
            return;
        }
        pane.done = None;
        let params = self.params(remaining, self.seed.wrapping_add(generated as u64).wrapping_mul(0x9E3779B97F4A7C15));
        self.spawn_gen(JobKind::Playground, vec![(e, quant, k)], ctx, params);
    }

    fn start_eval(&mut self) {
        // "Include the built-in prompts" off: only the added files are scored
        let mut prompts = if !self.settings.bool(settings::key::EVAL_BUILTIN) {
            Vec::new()
        } else {
            match eval::load_builtin(&self.root) {
                Ok(p) => p,
                Err(e) => {
                    self.eval.error = Some(format!("{e:#}"));
                    return;
                }
            }
        };
        if prompts.is_empty() && self.eval.files.is_empty() {
            self.eval.error = Some("nothing to score: the built-in prompts are switched off (Settings, Eval) and no eval file is added".into());
            return;
        }
        for f in &self.eval.files {
            match eval::load_custom(f) {
                Ok(p) => prompts.extend(p),
                Err(e) => {
                    self.eval.error = Some(format!("{e:#}"));
                    return;
                }
            }
        }
        let entries: Vec<Entry> = self.entries.iter().filter(|e| e.runnable()).cloned().collect();
        if entries.is_empty() {
            self.eval.error = Some("no runnable models".into());
            return;
        }
        // progress denominator: scored steps per prompt set x variants per model
        let mut total = 0usize;
        for e in &entries {
            let c = e.cfg.as_ref().unwrap();
            let mut variants = 2;
            if c.is_moe() && c.n_experts >= 4 {
                variants += [2usize, 4].iter().filter(|&&k| k != c.n_experts_active).count();
            }
            total += variants * eval::planned_steps(&self.tok, &prompts, c.seq_len);
        }
        let (id, cancel) = self.new_job(JobKind::Eval);
        self.eval.running = true;
        self.eval.total = total;
        self.eval.done = 0;
        self.eval.results.clear();
        self.eval.report = None;
        self.eval.error = None;
        self.eval.sel = 0;
        self.eval.label = "starting".into();
        let tx = self.tx.clone();
        let cache = self.cache.clone();
        let tok = self.tok.clone();
        let out_dir = self.report_dir.clone();
        let (ctx, ov) = (self.ctx.clone(), self.load_overrides(JobKind::Eval));
        std::thread::spawn(move || {
            let mut results = Vec::new();
            let mut base = 0usize;
            for e in &entries {
                let model = match get_model(&ctx, &cache, e, &ov) {
                    Ok(m) => m,
                    Err(err) => {
                        let _ = tx.send(match guard::refusal(&err) {
                            Some(a) => Msg::Refused(id, guard::refusal_json(a)),
                            None => Msg::EvalDone(id, Err(format!("{err:#}"))),
                        });
                        return;
                    }
                };
                for v in eval::default_variants(&model) {
                    let label = format!("{} · {}", e.id, v.label());
                    let mut last = 0usize;
                    let r = eval::eval_variant(&model, Some(e), &tok, &prompts, v, &cancel, |steps| {
                        last = steps;
                        let _ = tx.send(Msg::EvalProgress(id, base + steps, label.clone()));
                    });
                    let Some(r) = r else { return };
                    base += last;
                    results.push(r.clone());
                    let _ = tx.send(Msg::EvalResult(id, r));
                }
            }
            let report = Report::new(&tok, &prompts, results);
            let _ = tx.send(Msg::EvalDone(id, report.write(&out_dir).map_err(|e| format!("{e:#}"))));
        });
    }

    fn drain(&mut self) {
        self.with_status_of(View::Lab, |app| app.lab_drain());
        while let Ok(msg) = self.rx.try_recv() {
            self.dirty = true;
            // the eval suite goes on while another view is in front: what it says is the eval
            // view's message (every other run ends when its view is left)
            if self.job.as_ref().map(|j| j.kind) == Some(JobKind::Eval) {
                self.with_status_of(View::Eval, |app| app.on_msg(msg));
            } else {
                self.on_msg(msg);
            }
        }
        self.warnings_drain();
    }

    /// One message of the running job.
    fn on_msg(&mut self, msg: Msg) {
        {
            let cur = self.job.as_ref().map(|j| j.id);
            match msg {
                Msg::Status(id, s) if Some(id) == cur => {
                    // a warning of the memory guard outlasts the "loading …" and "generating"
                    // of the run it was raised in
                    let warned = self.mem_notice.as_ref().map(|(line, job)| *line == self.status && *job == Some(id)).unwrap_or(false);
                    if !warned {
                        self.status = s;
                    }
                }
                Msg::Failed(id, s) if Some(id) == cur => {
                    self.status = format!("failed: {s}");
                    let kind = self.job.take().map(|j| j.kind);
                    if kind == Some(JobKind::Chat) {
                        self.chat_failed();
                    } else {
                        for p in self.panes.iter_mut() {
                            if p.active && p.done.is_none() {
                                p.done = Some(StopReason::Cancelled);
                            }
                        }
                    }
                }
                Msg::Refused(id, refusal) if Some(id) == cur => {
                    // as a failed load (nothing was started), then the dialog
                    let kind = self.job.take().map(|j| j.kind);
                    match kind {
                        Some(JobKind::Chat) => self.chat_failed(),
                        Some(JobKind::Eval) => self.eval.running = false,
                        _ => {
                            for p in self.panes.iter_mut() {
                                if p.active && p.done.is_none() {
                                    p.done = Some(StopReason::Cancelled);
                                }
                            }
                        }
                    }
                    self.mem_refused(kind == Some(JobKind::Arena), refusal);
                }
                Msg::Gen(id, ev) if Some(id) == cur => self.on_gen(ev),
                Msg::Chat(id, ev) if Some(id) == cur => self.on_chat(ev),
                Msg::EvalProgress(id, done, label) if Some(id) == cur => {
                    self.eval.done = done;
                    self.eval.label = label;
                }
                Msg::EvalResult(id, r) if Some(id) == cur => self.eval.results.push(r),
                Msg::EvalDone(id, res) if Some(id) == cur => {
                    self.eval.running = false;
                    self.job = None;
                    match res {
                        Ok(paths) => {
                            self.eval.done = self.eval.total;
                            self.eval.label = "done".into();
                            // the strip names the report and its balloon has the whole path
                            let name = paths.0.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_else(|| paths.0.display().to_string());
                            self.status = format!("eval report written: {name}");
                            self.eval.report = Some(paths);
                        }
                        Err(e) => self.eval.error = Some(e),
                    }
                }
                _ => {} // from a job that is no longer current
            }
        }
    }

    /// Puts the memory-guard warnings raised since the last pass on the status line (the
    /// last one, when there are several). Called after everything else of the pass has set
    /// its status, so a warning is not replaced by the progress line of the run it is
    /// about; it stays until something other than that run's progress lines sets the
    /// status.
    fn warnings_drain(&mut self) {
        let raised = std::mem::take(&mut *self.mem_warnings.lock().unwrap_or_else(|p| p.into_inner()));
        let Some(last) = raised.last() else { return };
        let line = match raised.len() {
            1 => warning_line(last),
            n => format!("{} (+{} more)", warning_line(last), n - 1),
        };
        self.status = line.clone();
        self.mem_notice = Some((line, self.job.as_ref().map(|j| j.id)));
        // the books changed too: the warned load is on them now
        self.mem_refresh();
    }

    fn on_gen(&mut self, ev: GenEvent) {
        match ev {
            GenEvent::Primed { side, prompt_tokens, dropped, seconds } => {
                if let Some(p) = self.panes.get_mut(side) {
                    p.prime = Some((prompt_tokens, seconds, dropped));
                }
            }
            GenEvent::Token { side, index, stat, gen_seconds } => {
                let tok = self.tok.clone();
                let Some(pane) = self.panes.get_mut(side) else { return };
                let special = tok.is_special(stat.id) && tok.is_control(stat.id);
                let text = pane.utf8.push(tok.decode_token(pane.prev, stat.id));
                pane.prev = Some(stat.id);
                pane.toks.push(Tok { text, stat, special, marker: false });
                if gen_seconds > 0.0 {
                    pane.mac_tps = (index + 1) as f64 / gen_seconds;
                }
            }
            GenEvent::Done { side, reason, .. } => {
                if let Some(p) = self.panes.get_mut(side) {
                    p.done = Some(reason);
                }
                let all_done = self.panes.iter().all(|p| !p.active || p.done.is_some());
                if all_done {
                    let kind = self.job.as_ref().map(|j| j.kind);
                    self.job = None;
                    self.status = match kind {
                        Some(JobKind::Arena) => "arena run finished".into(),
                        _ => format!("finished: {}", reason.label()),
                    };
                }
            }
        }
    }

    fn tick(&mut self) {
        self.sessions_sync();
        self.with_status_of(View::Lab, |app| app.lab_tick());
        let dt = self.last_tick.elapsed().as_secs_f64();
        self.last_tick = Instant::now();
        for p in self.panes.iter_mut() {
            let n = p.toks.len() as f64;
            match (self.n64_pace, p.n64_tps) {
                (true, Some(tps)) if tps > 0.0 => p.revealed = (p.revealed + dt * tps).min(n),
                _ => p.revealed = n,
            }
        }
        self.chat_tick(dt);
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
        matches!(self.focus, Focus::Prompt | Focus::Path | Focus::SideEdit | Focus::LabEdit | Focus::SettingsEdit) || self.lab_modal()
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
    pub(super) fn panes(&self) -> Vec<Focus> {
        let mut v = match self.view {
            View::Playground => vec![Focus::Normal, Focus::Output, Focus::Prompt],
            View::Arena => vec![Focus::Normal, Focus::Output, Focus::Table, Focus::Prompt],
            View::Chat => vec![Focus::Prompt, Focus::Normal, Focus::Side],
            View::Eval => vec![Focus::Table, Focus::Detail],
            View::Lab => vec![Focus::Normal, Focus::LabForm, Focus::LabResult, Focus::LabJobs],
            View::Settings => return vec![Focus::Normal, Focus::Settings],
        };
        if self.strip_first().is_some() {
            v.push(Focus::Strip);
        }
        v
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
        let panes = self.panes();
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
                let first = self.panes()[0];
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
            self.chat.drop_kv();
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
            let panes = self.panes();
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
                        let p = registry::expand_home(self.path_input.text.trim());
                        if self.path_input.text.trim().is_empty() {
                        } else if let Err(e) = eval::load_custom(&p) {
                            self.eval.error = Some(format!("{e:#}"));
                        } else {
                            self.eval.error = None;
                            self.status = format!("added eval file {}", p.display());
                            self.eval.files.push(p);
                            self.path_input.set("");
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
            KeyCode::Char('m') => self.max_tokens = (self.max_tokens * 2).min(512),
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
    use std::io::IsTerminal;
    let mut app = App::new(root)?;
    if !std::io::stdout().is_terminal() {
        bail!("the TUI needs a terminal and standard output is not one; give a command to run without it (see --help)");
    }
    // the only place the environment is asked about colour, and only for the depth `auto`
    app.detected = theme::Depth::detect();
    app.use_settings(settings);
    // from here to the end of the run the screen is ours: memory-guard warnings are shown
    // on the status line, not written to stderr
    let sink = WarningSink::install(&app.mem_warnings);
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
    app.remember();
    result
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
