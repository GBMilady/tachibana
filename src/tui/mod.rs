//! The NAVI terminal: model browser, streaming playground, A/B arena, multi-turn chat and
//! eval suite.
//! Inference never runs on this thread; jobs run on worker threads and report over a channel.

mod arena;
mod chat_view;
mod flag_view;
mod keymap;
mod lab;
mod lab_form;
mod lab_render;
mod mouse;
mod ui;

use anyhow::{bail, Result};
use crossterm::event::{self, DisableBracketedPaste, DisableMouseCapture, EnableBracketedPaste, EnableMouseCapture, Event, KeyCode, KeyEvent, KeyEventKind, KeyModifiers};
use crossterm::execute;
use lain_eval::eval::{self, EvalPrompt, Report, VariantResult};
use lain_eval::chat::ChatEvent;
use lain_eval::gen::{self, GenEvent, GenParams, Side, StopReason};
use lain_eval::model::{Model, QuantMode};
use lain_eval::ops::{guard, Ctx, SessionHold};
use lain_eval::resources::{Governor, Overrides, Policy, SessionScope};
use lain_eval::registry::{self, Entry, Support};
use lain_eval::sample::{SampleParams, TokenStat};
use lain_eval::tok::{Tokenizer, Utf8Stream};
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
}

/// A piece of streamed output.
pub struct Tok {
    pub text: String,
    pub stat: TokenStat,
    pub special: bool,
    /// Not a model token: a marker for a live setting change (`⟨N64-QAT⟩`, `⟨k=2⟩`).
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
    pub seed_random: [bool; 5],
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
    /// before the dialog comes up (`LAIN_EVAL_MEM_LIMIT_MB`; unset: the governor decides).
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
    pub status: String,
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
}

impl App {
    fn new(root: PathBuf) -> Result<Self> {
        if !root.is_dir() {
            bail!("models root {} does not exist (use --root or LAIN_MODELS_ROOT)", root.display());
        }
        // one governor per TUI run: its process scope is "until this TUI exits"
        let governor = if cfg!(test) {
            // tests never depend on how much memory the machine has free right now
            Governor::new(Arc::new(lain_eval::resources::FixedProbe::machine(256 << 30, 192 << 30, 8)), Default::default(), None)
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
            seed_random: [false, false, true, false, false],
            seed_counter: 0,
            qat: true,
            k_override: None,
            n64_pace: false,
            heat: false,
            help: false,
            help_scroll: 0,
            menu: None,
            mouse_capture: std::env::var("LAIN_EVAL_MOUSE").map(|v| v != "0").unwrap_or(true),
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
            mem_limit: arena::default_mem_limit(),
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
        };
        app.report_dir = app.root.join("reports");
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
        app.status = format!("{} models under {} — Enter to generate, ? for keys", app.entries.len(), app.root.join("models").display());
        Ok(app)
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

    pub fn view_idx(&self) -> usize {
        match self.view {
            View::Playground => 0,
            View::Arena => 1,
            View::Chat => 2,
            View::Eval => 3,
            View::Lab => 4,
        }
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
        pane.toks.push(Tok { text: format!("⟨{marker}⟩"), stat: TokenStat::default(), special: true, marker: true });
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
        let mut prompts = match eval::load_builtin(&self.root) {
            Ok(p) => p,
            Err(e) => {
                self.eval.error = Some(format!("{e:#}"));
                return;
            }
        };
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
        self.lab_drain();
        while let Ok(msg) = self.rx.try_recv() {
            self.dirty = true;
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
                            self.status = format!("eval report written: {}", paths.0.display());
                            self.eval.report = Some(paths);
                        }
                        Err(e) => self.eval.error = Some(e),
                    }
                }
                _ => {} // from a job that is no longer current
            }
        }
        self.warnings_drain();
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
        self.lab_tick();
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
    }

    fn handle_key(&mut self, k: KeyEvent) {
        self.dirty = true;
        let ctrl = k.modifiers.contains(KeyModifiers::CONTROL);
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
        // the memory warning blocks; then the small popups, innermost first
        if self.mem_key(&k) || self.config_key(&k) || self.ctx_key(&k) || self.flag_dialog_key(&k) {
            return;
        }
        if self.menu_key(&k) {
            return;
        }
        if self.help {
            self.help = false;
            return;
        }
        if k.code == KeyCode::F(1) {
            self.menu = Some(0);
            return;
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
        match self.focus {
            Focus::Prompt => {
                match k.code {
                    KeyCode::Esc => self.focus = Focus::Normal,
                    KeyCode::Enter => {
                        self.focus = Focus::Normal;
                        self.preset_idx = None;
                        self.run_current();
                    }
                    _ => {
                        self.input.key(&k);
                        self.preset_idx = None;
                    }
                }
                return;
            }
            Focus::Path => {
                match k.code {
                    KeyCode::Esc => self.focus = Focus::Normal,
                    KeyCode::Enter => {
                        self.focus = Focus::Normal;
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
        }
        if self.view == View::Lab && !matches!(k.code, KeyCode::Char('1'..='5') | KeyCode::Char('?') | KeyCode::Esc) {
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
        if self.view == View::Arena && self.focus == Focus::Normal && self.arena_key(&k) {
            return;
        }
        match k.code {
            KeyCode::Char(c @ '1'..='5') => {
                let v = [View::Playground, View::Arena, View::Chat, View::Eval, View::Lab][c as usize - '1' as usize];
                self.switch_view(v);
            }
            KeyCode::Char(' ') if self.view != View::Chat => {
                // the highlighted model's context menu, anchored at its row when it is on screen
                let at = self.regions.borrow().find(&mouse::Hit::Model(self.sel)).map(|r| (r.x + 4, r.y + 1)).unwrap_or((2, 2));
                self.open_ctx_menu(self.sel, at.0, at.1);
            }
            KeyCode::Char('o') if self.view == View::Eval => self.eval_sort_next(),
            KeyCode::Char('O') if self.view == View::Eval => {
                if let Some((c, desc)) = self.eval_sort {
                    self.eval_sort = Some((c, !desc));
                    self.status = format!("eval table sorted by {} ({})", c.label(), if !desc { "descending" } else { "ascending" });
                }
            }
            KeyCode::Char('?') => {
                self.help = true;
                self.help_scroll = 0;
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
            KeyCode::Tab => {
                let to = if self.view == View::Arena { View::Playground } else { View::Arena };
                self.switch_view(to);
            }
            KeyCode::Char('e') => {
                // navigation only: a run starts on Enter or the run button
                self.switch_view(View::Eval);
                if !self.eval.running && self.eval.results.is_empty() {
                    self.status = "eval suite: Enter (or ▶ RUN EVAL) scores every model; f adds a .txt / .jsonl file".into();
                }
            }
            KeyCode::Char('i') | KeyCode::Char('/') if self.view != View::Eval => self.focus = Focus::Prompt,
            KeyCode::Char('f') if self.view == View::Eval => self.focus = Focus::Path,
            KeyCode::Char('x') if self.view == View::Eval => {
                self.eval.files.clear();
                self.status = "custom eval files cleared".into();
            }
            KeyCode::Char('c') => self.open_chat(),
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
            Focus::Normal | Focus::Side | Focus::Palette | Focus::LabForm | Focus::LabResult | Focus::LabJobs => {}
        }
    }
}

pub fn run(root: PathBuf) -> Result<()> {
    let mut app = App::new(root)?;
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
            // draw only when something changed or is animating; an idle screen costs nothing
            let animating = app.busy();
            if app.needs_draw() {
                terminal.draw(|f| ui::draw(f, &mut app))?;
            }
            if event::poll(Duration::from_millis(if animating { 16 } else { 100 }))? {
                loop {
                    match event::read()? {
                        Event::Key(k) if k.kind != KeyEventKind::Release => app.on_key(k),
                        Event::Paste(s) => app.on_paste(&s),
                        Event::Mouse(m) => app.on_mouse(m),
                        Event::Resize(_, _) | Event::FocusGained => app.dirty = true,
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
    result
}

#[cfg(test)]
mod tests {
    //! Drives the app headless (ratatui `TestBackend`) against the real models root.
    //! `cargo test --bin lain-eval-tui -- --nocapture` prints the rendered screens.
    use super::*;
    use ratatui::backend::TestBackend;
    use ratatui::Terminal;

    fn app() -> App {
        let mut a = App::new(registry::resolve_root(None).unwrap()).unwrap();
        a.report_dir = std::env::temp_dir().join(format!("lain-eval-tui-test-{}", std::process::id()));
        a
    }

    fn screen(app: &mut App, w: u16, h: u16) -> String {
        let mut t = Terminal::new(TestBackend::new(w, h)).unwrap();
        t.draw(|f| ui::draw(f, app)).unwrap();
        let buf = t.backend().buffer().clone();
        let mut s = String::new();
        for y in 0..h {
            let mut line = String::new();
            for x in 0..w {
                line.push_str(buf[(x, y)].symbol());
            }
            s.push_str(line.trim_end());
            s.push('\n');
        }
        s
    }

    fn pump(app: &mut App) {
        app.drain();
        app.tick();
    }

    fn wait(app: &mut App) {
        let t0 = Instant::now();
        while app.running() {
            pump(app);
            std::thread::sleep(Duration::from_millis(2));
            assert!(t0.elapsed() < Duration::from_secs(180), "job did not finish");
        }
        pump(app);
    }

    fn key(app: &mut App, c: KeyCode) {
        app.on_key(KeyEvent::new(c, KeyModifiers::NONE));
    }

    /// Waits for the worker without advancing the paced reveal.
    fn wait_job(app: &mut App) {
        let t0 = Instant::now();
        while app.running() {
            app.drain();
            std::thread::sleep(Duration::from_millis(2));
            assert!(t0.elapsed() < Duration::from_secs(180), "job did not finish");
        }
        app.drain();
    }

    /// Selects a runnable model that has an N64 speed; false when there is none.
    fn select_paced(a: &mut App) -> bool {
        match a.entries.iter().position(|e| e.runnable() && e.n64_tps.map(|t| t > 0.0).unwrap_or(false)) {
            Some(i) => {
                a.sel = i;
                true
            }
            None => false,
        }
    }

    #[test]
    fn playground_streams() {
        let mut a = app();
        a.max_tokens = 96;
        key(&mut a, KeyCode::Enter);
        assert!(a.running());
        wait(&mut a);
        let p = &a.panes[0];
        assert!(p.gen_count() > 0 && p.gen_count() <= 96);
        assert!(p.done.is_some());
        assert!(p.mac_tps > 0.0);
        assert!(!a.busy());
        println!("{}", screen(&mut a, 150, 42));
    }

    /// With N64 pacing the worker finishes long before the display does. `q` must act on
    /// what is on screen: drop the buffered tokens and continue under the new mode.
    #[test]
    fn live_retune_under_n64_pacing() {
        let mut a = app();
        if !select_paced(&mut a) {
            println!("SKIP: no runnable model with n64_tps");
            return;
        }
        a.max_tokens = 96;
        key(&mut a, KeyCode::Char('n'));
        key(&mut a, KeyCode::Enter);
        wait_job(&mut a);
        if a.panes[0].toks.len() < 8 {
            println!("SKIP: generation stopped after {} tokens", a.panes[0].toks.len());
            return;
        }
        assert!(a.busy() && !a.running(), "the job is done but the reveal is pending");
        a.panes[0].revealed = 5.0;
        let head: Vec<u32> = a.panes[0].toks[..5].iter().map(|t| t.stat.id).collect();
        let prompt_len = a.panes[0].prompt.len();
        let was_qat = a.qat;
        key(&mut a, KeyCode::Char('q'));
        assert_ne!(a.qat, was_qat);
        assert_eq!(a.panes[0].toks.len(), 6, "buffered tokens dropped, marker appended");
        assert!(a.panes[0].toks[5].marker);
        assert!(a.running(), "generation continues under the new mode");
        wait_job(&mut a);
        let p = &a.panes[0];
        assert_eq!(&p.gen_ids()[..5], &head[..], "shown tokens are kept");
        assert_eq!(p.prime.unwrap().0, prompt_len + 5, "KV cache re-primed from prompt + shown tokens");
        assert!(p.gen_count() <= 96);
        assert!(p.sub.contains(a.quant().label()));
        a.n64_pace = false;
        pump(&mut a);
        println!("{}", screen(&mut a, 150, 30));
    }

    #[test]
    fn live_retune_mid_stream_without_pacing() {
        let mut a = app();
        a.max_tokens = 400;
        key(&mut a, KeyCode::Enter);
        let t0 = Instant::now();
        while a.panes[0].gen_count() < 12 && a.running() {
            pump(&mut a);
            assert!(t0.elapsed() < Duration::from_secs(60));
        }
        if !a.running() {
            println!("SKIP: generation ended before the toggle ({} tokens)", a.panes[0].gen_count());
            return;
        }
        let before = a.panes[0].gen_count();
        key(&mut a, KeyCode::Char('q'));
        wait(&mut a);
        let p = &a.panes[0];
        assert!(p.toks.iter().any(|t| t.marker));
        assert!(p.gen_count() >= before && p.gen_count() <= 400);
        assert!(p.done.is_some());
    }

    #[test]
    fn esc_stops_a_paced_reveal() {
        let mut a = app();
        if !select_paced(&mut a) {
            println!("SKIP: no runnable model with n64_tps");
            return;
        }
        a.max_tokens = 48;
        key(&mut a, KeyCode::Char('n'));
        key(&mut a, KeyCode::Enter);
        wait_job(&mut a);
        if a.panes[0].toks.len() < 6 {
            println!("SKIP: generation stopped after {} tokens", a.panes[0].toks.len());
            return;
        }
        a.panes[0].revealed = 3.0;
        key(&mut a, KeyCode::Esc);
        assert_eq!(a.panes[0].toks.len(), 3);
        assert_eq!(a.panes[0].done, Some(StopReason::Cancelled));
        assert!(!a.busy());
    }

    #[test]
    fn n64_pacing_reveals_at_model_speed() {
        let mut a = app();
        if !select_paced(&mut a) {
            println!("SKIP: no runnable model with n64_tps");
            return;
        }
        a.max_tokens = 64;
        key(&mut a, KeyCode::Char('n'));
        key(&mut a, KeyCode::Enter);
        let t0 = Instant::now();
        let mut done_at = None;
        // generation finishes long before the paced reveal does
        while a.running() {
            a.drain();
            std::thread::sleep(Duration::from_millis(2));
            assert!(t0.elapsed() < Duration::from_secs(60));
        }
        a.drain();
        a.tick();
        let p = &a.panes[0];
        let tps = p.n64_tps.expect("model has n64_tps");
        assert!(p.shown() < p.toks.len(), "paced display lags generation ({} shown of {})", p.shown(), p.toks.len());
        let total = p.toks.len();
        let start = Instant::now();
        while a.panes[0].shown() < total {
            a.tick();
            std::thread::sleep(Duration::from_millis(5));
            if a.panes[0].shown() >= total && done_at.is_none() {
                done_at = Some(start.elapsed());
            }
            assert!(start.elapsed() < Duration::from_secs(30));
        }
        let secs = start.elapsed().as_secs_f64();
        println!("N64 pacing: {total} tokens at {tps} tok/s, reveal took {:.2}s more after generation ended", secs);
        assert!(secs > 0.3 * total as f64 / tps, "reveal was not paced");
    }

    #[test]
    fn arena_runs_two_sides_in_lockstep() {
        let mut a = app();
        a.max_tokens = 48;
        key(&mut a, KeyCode::Tab);
        assert_eq!(a.view, View::Arena);
        let plan = a.arena_plan().expect("a runnable model");
        if a.entries.iter().filter(|e| e.runnable()).count() >= 2 {
            assert_ne!(plan[0].0.id, plan[1].0.id);
        }
        key(&mut a, KeyCode::Enter);
        wait(&mut a);
        assert!(a.panes[0].gen_count() > 0 && a.panes[1].gen_count() > 0);
        assert!(a.panes.iter().all(|p| p.done.is_some()));
        println!("{}", screen(&mut a, 150, 46));

        // the same MoE in both slots becomes k=2 vs k=4
        if let Some(moe) = a.entries.iter().find(|e| e.runnable() && e.is_moe()).map(|e| e.id.clone()) {
            a.arena = vec![arena::Slot::auto(&moe), arena::Slot::auto(&moe)];
            let plan = a.arena_plan().unwrap();
            assert_eq!((plan[0].2, plan[1].2), (Some(2), Some(4)));
            key(&mut a, KeyCode::Enter);
            wait(&mut a);
            assert!(a.panes[0].sub.contains("k=2") && a.panes[1].sub.contains("k=4"));
        }
    }

    // ---- chat view ----------------------------------------------------------------------

    use super::chat_view::Field;
    use lain_eval::agent::{FLAG_MODEL, FLAG_PINNED, MOODS};
    use lain_eval::chat::{CardMode, KvMode, Stop};

    fn ctrl(app: &mut App, c: char) {
        app.on_key(KeyEvent::new(KeyCode::Char(c), KeyModifiers::CONTROL));
    }

    fn type_text(app: &mut App, s: &str) {
        for ch in s.chars() {
            key(app, KeyCode::Char(ch));
        }
    }

    fn wait_chat(app: &mut App) {
        let t0 = Instant::now();
        while app.chat_busy() {
            pump(app);
            std::thread::sleep(Duration::from_millis(2));
            assert!(t0.elapsed() < Duration::from_secs(180), "chat turn did not finish");
        }
        pump(app);
    }

    /// Opens the chat view with a short reply budget.
    fn chat_app() -> App {
        let mut a = app();
        key(&mut a, KeyCode::Char('c'));
        assert_eq!(a.view, View::Chat);
        assert_eq!(a.focus, Focus::Prompt);
        a.chat.conv.cfg.reply_cap = 32;
        a
    }

    fn say(a: &mut App, text: &str) {
        type_text(a, text);
        key(a, KeyCode::Enter);
        wait_chat(a);
    }

    #[test]
    fn chat_turns_stream_and_reuse_the_kv_prefix() {
        let mut a = chat_app();
        a.chat.conv.cfg.kv_mode = KvMode::Prefix;
        a.chat.conv.cfg.card = CardMode::Off;
        say(&mut a, "hello lain, are you there?");
        {
            let t = &a.chat.conv.turns[0];
            assert!(!t.open && t.stop.is_some() && t.notice.is_none());
            assert_eq!(t.user, "hello lain, are you there?");
            assert!(t.stats.prompt_tokens > 0);
            assert_eq!((t.stats.reused, t.stats.fed), (0, t.stats.prompt_tokens), "first turn primes everything");
            assert!(t.stats.generated <= 32);
        }
        say(&mut a, "tell me about the wired");
        assert_eq!(a.chat.conv.turns.len(), 2);
        let t = &a.chat.conv.turns[1];
        assert!(t.stats.reused > 0, "second turn reuses the session prefix");
        assert_eq!(t.stats.reused + t.stats.fed, t.stats.prompt_tokens);
        assert_eq!(t.turns_in_context, 1);
        assert!(!a.busy());
        let s = screen(&mut a, 150, 46);
        assert!(s.contains("STATE") && s.contains("CHAT") && s.contains("you ▸") && s.contains("lain ▸"));
        println!("{s}");
    }

    #[test]
    fn scripted_reply_executes_the_tag_protocol() {
        let mut a = chat_app();
        say(&mut a, "hi");
        type_text(&mut a, "<mood:blush>h-hi...<mem:name=Kirt><mem:like:n64=likes N64><rel:aff=+5,trust=+2>");
        ctrl(&mut a, 'y');
        let conv = &a.chat.conv;
        assert_eq!(conv.turns.len(), 1, "the scripted text replaces the last reply");
        let t = &conv.turns[0];
        assert_eq!(t.stop, Some(Stop::Scripted));
        assert_eq!(t.visible, "h-hi...", "tags are stripped from what the N64 shows");
        assert!(t.raw.contains("<mem:name=Kirt>") && t.raw.contains("<rel:aff=+5,trust=+2>"), "the raw reply keeps them for the history");
        assert!(t.mood_first);
        assert_eq!(conv.memory.user_name, "Kirt");
        assert_eq!((conv.memory.affinity, conv.memory.trust), (5, 2));
        assert_eq!(MOODS[conv.mood], "blush");
        let e = conv.memory.entries.iter().find(|e| e.key == "n64").expect("like stored");
        assert_eq!(e.text, "likes N64");
        assert!(e.flags & FLAG_MODEL != 0);
        assert!(a.chat.input.text.is_empty());
        let s = screen(&mut a, 150, 46);
        assert!(s.contains("Kirt") && s.contains("[blush]") && s.contains("likes N64"), "sidebar and transcript show the new state");
        // raw view shows the tags
        key(&mut a, KeyCode::Esc);
        key(&mut a, KeyCode::Char('v'));
        assert!(screen(&mut a, 150, 46).contains("<mem:name=Kirt>"));
        println!("{s}");
    }

    #[test]
    fn sidebar_edits_change_the_next_card() {
        let mut a = chat_app();
        key(&mut a, KeyCode::Tab);
        assert_eq!(a.focus, Focus::Side);
        assert!(a.chat_select(&Field::Name));
        key(&mut a, KeyCode::Enter);
        assert_eq!(a.focus, Focus::SideEdit);
        type_text(&mut a, "Kirt]|B:devoted");
        key(&mut a, KeyCode::Enter);
        assert_eq!(a.chat.conv.memory.user_name, "KirtB:devoted", "edits go through the C sanitiser");
        key(&mut a, KeyCode::Enter);
        ctrl(&mut a, 'u');
        type_text(&mut a, "Kirt");
        key(&mut a, KeyCode::Enter);
        assert_eq!(a.chat.conv.memory.user_name, "Kirt");
        assert!(a.chat_select(&Field::Aff));
        for _ in 0..3 {
            key(&mut a, KeyCode::Right);
        }
        key(&mut a, KeyCode::Char('+'));
        assert_eq!(a.chat.conv.memory.affinity, 13);
        // add, pin, delete a memory
        key(&mut a, KeyCode::Char('a'));
        ctrl(&mut a, 'u');
        type_text(&mut a, "like:n64=likes N64");
        key(&mut a, KeyCode::Enter);
        assert_eq!(a.chat.conv.memory.entries.len(), 1);
        assert!(a.chat_select(&Field::Mem(0)));
        key(&mut a, KeyCode::Char('p'));
        assert!(a.chat.conv.memory.entries[0].flags & FLAG_PINNED != 0);
        let card = a.chat.conv.card_for("n64");
        assert!(card.starts_with("[U:Kirt|B:") && card.contains("a+13") && card.contains("likes N64"), "{card}");
        key(&mut a, KeyCode::Tab);
        assert_eq!(a.focus, Focus::Prompt);
        say(&mut a, "what console do i like?");
        let t = a.chat.conv.turns.last().unwrap();
        assert!(t.card.starts_with("[U:Kirt|B:") && t.card.contains("likes N64"), "{}", t.card);
        // the card's special tokens were fed as single tokens
        for id in [6usize, 7, 8, 9] {
            assert!(a.chat.conv.in_prompt[id] >= 1, "special {id} in the prompt");
        }
        key(&mut a, KeyCode::Tab);
        assert!(a.chat_select(&Field::Mem(0)));
        key(&mut a, KeyCode::Char('d'));
        assert!(a.chat.conv.memory.entries.is_empty());
    }

    #[test]
    fn chat_seed_is_random_per_turn_and_fixed_repeats() {
        let mut a = chat_app();
        assert!(a.seed_random[2], "chat defaults to a random seed every turn");
        assert!(!a.seed_random[0] && !a.seed_random[1], "playground and arena default to fixed");
        say(&mut a, "tell me about the wired");
        let s1 = a.chat.conv.turns[0].stats.seed;
        ctrl(&mut a, 'r');
        wait_chat(&mut a);
        assert_eq!(a.chat.conv.turns.len(), 1);
        let s2 = a.chat.conv.turns[0].stats.seed;
        assert_ne!(s1, s2, "each turn draws a fresh seed");
        // pin the seed: the same state and seed give the same reply
        key(&mut a, KeyCode::Esc);
        assert_eq!(a.focus, Focus::Normal);
        key(&mut a, KeyCode::Char('s'));
        assert!(!a.seed_random[2]);
        ctrl(&mut a, 'r');
        wait_chat(&mut a);
        let (raw_a, seed_a) = (a.chat.conv.turns[0].raw.clone(), a.chat.conv.turns[0].stats.seed);
        ctrl(&mut a, 'r');
        wait_chat(&mut a);
        assert_eq!(a.chat.conv.turns[0].stats.seed, seed_a);
        assert_eq!(a.chat.conv.turns[0].raw, raw_a);
        assert!(screen(&mut a, 150, 46).contains(&format!("seed {seed_a}")));
    }

    /// N64 pacing: tags run when a token is shown. Esc drops the queue, so a tag that was
    /// generated but not yet shown never touches memory.
    #[test]
    fn paced_esc_executes_only_what_was_shown() {
        let mut a = chat_app();
        let tok = a.tok.clone();
        a.chat.conv.begin_user_turn(&tok, "hi").unwrap();
        a.n64_pace = true;
        a.chat.turn_n64_tps = Some(1e-9);
        let shown = tok.encode("<mood:blush>hi there", false, false).len();
        let all = tok.encode("<mood:blush>hi there<mem:name=Kirt><rel:aff=+9>", false, false);
        assert!(all.len() > shown);
        for &id in &all {
            a.chat.pending.push_back(TokenStat { id, ..Default::default() });
        }
        a.chat.reveal_credit = shown as f64;
        a.tick();
        assert!(a.chat.conv.busy() && a.busy());
        assert_eq!(a.chat.pending.len(), all.len() - shown);
        assert_eq!(MOODS[a.chat.conv.mood], "blush", "the shown mood tag ran");
        assert_eq!(a.chat.conv.memory.user_name, "", "the queued name tag has not run");
        key(&mut a, KeyCode::Esc);
        assert!(!a.chat.conv.busy() && !a.busy());
        assert!(a.chat.pending.is_empty());
        a.tick();
        let t = a.chat.conv.turns.last().unwrap();
        assert_eq!(t.stop, Some(Stop::Cancelled));
        assert_eq!(t.visible, "hi there");
        assert_eq!(a.chat.conv.memory.user_name, "");
        assert_eq!(a.chat.conv.memory.affinity, 0);
    }

    #[test]
    fn chat_undo_and_regenerate_restore_memory() {
        let mut a = chat_app();
        say(&mut a, "my name is Alice");
        assert_eq!(a.chat.conv.memory.user_name, "Alice", "Path A heuristic");
        assert!(!a.chat.conv.memory.entries.is_empty());
        ctrl(&mut a, 'z');
        assert!(a.chat.conv.turns.is_empty());
        assert_eq!(a.chat.conv.memory.user_name, "");
        assert!(a.chat.conv.memory.entries.is_empty() && a.chat.conv.memory.episodes.is_empty());
        assert_eq!(a.chat.input.text, "my name is Alice");
        assert_eq!(a.focus, Focus::Prompt);
        key(&mut a, KeyCode::Enter);
        wait_chat(&mut a);
        let (entries, eps) = (a.chat.conv.memory.entries.len(), a.chat.conv.memory.episodes.len());
        ctrl(&mut a, 'r');
        wait_chat(&mut a);
        assert_eq!(a.chat.conv.turns.len(), 1);
        assert_eq!(a.chat.conv.memory.user_name, "Alice");
        assert_eq!(a.chat.conv.memory.entries.len(), entries);
        assert!(a.chat.conv.memory.episodes.len() <= eps.max(1));
    }

    #[test]
    fn chat_ctx_cap_4096_and_token_palette() {
        let mut a = chat_app();
        key(&mut a, KeyCode::Tab);
        assert!(a.chat_select(&Field::CtxCap));
        for _ in 0..12 {
            if a.chat.conv.cfg.ctx_cap >= 4096 {
                break;
            }
            key(&mut a, KeyCode::Right);
        }
        assert_eq!(a.chat.conv.cfg.ctx_cap, 4096);
        let seq_len = a.selected().and_then(|e| e.cfg.as_ref()).map(|c| c.seq_len).unwrap_or(0);
        if seq_len < 4096 {
            assert!(screen(&mut a, 150, 46).contains("beyond seq_len"));
        }
        key(&mut a, KeyCode::Tab);
        say(&mut a, "hello");
        let t = a.chat.conv.turns.last().unwrap();
        assert_eq!(t.stats.ctx_cap, 4096);
        assert!(t.stop.is_some() && t.notice.is_none());
        // the palette inserts a special at the cursor
        ctrl(&mut a, 't');
        assert_eq!(a.focus, Focus::Palette);
        assert!(screen(&mut a, 150, 46).contains("LAIN TOKEN SET"));
        for _ in 0..4 {
            key(&mut a, KeyCode::Down);
        }
        key(&mut a, KeyCode::Enter);
        assert_eq!(a.focus, Focus::Prompt);
        assert_eq!(a.chat.input.text, "<|lain|>");
        // the context view shows the prompt as fed
        key(&mut a, KeyCode::Esc);
        key(&mut a, KeyCode::Char('x'));
        let s = screen(&mut a, 150, 46);
        assert!(s.contains("CONTEXT") && s.contains("<|user|>hello<|end|>"));
        // Esc leaves the chat for the playground
        key(&mut a, KeyCode::Esc);
        assert_eq!(a.view, View::Playground);
    }

    #[test]
    fn eval_suite_writes_report() {
        let mut a = app();
        // `e` only navigates: nothing runs and nothing is written until Enter
        key(&mut a, KeyCode::Char('e'));
        assert_eq!(a.view, View::Eval);
        assert!(!a.running() && !a.eval.running && a.eval.results.is_empty());
        assert!(!a.report_dir.exists());
        key(&mut a, KeyCode::Enter);
        assert!(a.eval.running);
        wait(&mut a);
        assert!(a.eval.error.is_none(), "{:?}", a.eval.error);
        let runnable = a.entries.iter().filter(|e| e.runnable()).count();
        assert!(a.eval.results.len() >= 2 * runnable);
        let (md, json) = a.eval.report.clone().expect("report paths");
        assert!(md.is_file() && json.is_file());
        let v: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(&json).unwrap()).unwrap();
        assert_eq!(v["results"].as_array().unwrap().len(), a.eval.results.len());
        println!("{}", screen(&mut a, 150, 46));
        // rows are clickable and the wheel walks the table
        if a.eval.results.len() >= 3 {
            click(&mut a, &Hit::EvalRow(2));
            assert_eq!(a.eval.sel, 2);
            let (x, y) = scroll_cell(&mut a, |s| matches!(s, Scroll::EvalTable));
            wheel(&mut a, x, y, true);
            assert_eq!(a.eval.sel, 1);
            wheel(&mut a, x, y, false);
            wheel(&mut a, x, y, false);
            assert_eq!(a.eval.sel, 3.min(a.eval.results.len() - 1));
        }
        let _ = std::fs::remove_dir_all(&a.report_dir);
    }

    #[test]
    fn rescan_and_help_render() {
        let mut a = app();
        key(&mut a, KeyCode::Char('r'));
        assert!(a.status.starts_with("rescanned"));
        key(&mut a, KeyCode::Char('?'));
        let s = screen(&mut a, 120, 40);
        assert!(s.contains("KEYS") && s.contains("N64 speed simulation"));
        key(&mut a, KeyCode::Char('x'));
        assert!(!a.help);
        assert!(screen(&mut a, 60, 10).contains("terminal too small"));
    }

    /// Leaves the chat with an open turn: either the worker is still running, or (paced) the
    /// worker is done and its tokens are queued behind the N64-speed display. False when
    /// that state could not be reached with the models at hand.
    fn open_turn(a: &mut App, paced: bool) -> bool {
        if paced {
            if !select_paced(a) {
                return false;
            }
            a.n64_pace = true;
            a.chat.conv.cfg.reply_cap = 32;
        } else {
            a.chat.conv.cfg.reply_cap = 256;
        }
        type_text(a, "tell me about the wired");
        key(a, KeyCode::Enter);
        if paced {
            let t0 = Instant::now();
            while a.running() {
                a.drain();
                std::thread::sleep(Duration::from_millis(2));
                assert!(t0.elapsed() < Duration::from_secs(60));
            }
            a.drain();
            a.chat.pending.len() >= 3 && a.chat.conv.busy()
        } else {
            a.running() && a.chat.conv.busy()
        }
    }

    /// Enter, Ctrl-Y, Ctrl-R, Ctrl-Z, a model switch and "new boot", each fired while a turn
    /// is open (streaming, and with a paced reveal pending): nothing panics, queued tokens
    /// never leak into what follows, and the conversation ends up idle and usable.
    #[test]
    fn chat_actions_during_an_open_turn() {
        let actions = ["enter", "ctrl-y", "ctrl-r", "ctrl-z", "model", "boot"];
        let mut ran = 0;
        for paced in [false, true] {
            for action in actions {
                let mut a = chat_app();
                if !open_turn(&mut a, paced) {
                    println!("SKIP {action} paced={paced}: could not hold a turn open");
                    continue;
                }
                let what = format!("{action} (paced={paced})");
                let boot = a.chat.conv.memory.current_boot;
                match action {
                    "enter" => {
                        type_text(&mut a, "second message");
                        key(&mut a, KeyCode::Enter);
                        assert_eq!(a.chat.conv.turns.len(), 2, "{what}");
                        assert_eq!(a.chat.conv.turns[0].stop, Some(Stop::Cancelled), "{what}");
                        assert!(!a.chat.conv.turns[0].open, "{what}");
                    }
                    "ctrl-y" => {
                        type_text(&mut a, "<mood:smile>scripted");
                        ctrl(&mut a, 'y');
                        assert_eq!(a.chat.conv.turns.len(), 1, "{what}");
                        assert_eq!(a.chat.conv.turns[0].stop, Some(Stop::Scripted), "{what}");
                        assert_eq!(a.chat.conv.turns[0].visible, "scripted", "{what}");
                        assert!(!a.chat_busy(), "{what}");
                    }
                    "ctrl-r" => {
                        ctrl(&mut a, 'r');
                        assert_eq!(a.chat.conv.turns.len(), 1, "{what}");
                    }
                    "ctrl-z" => {
                        ctrl(&mut a, 'z');
                        assert!(a.chat.conv.turns.is_empty() && !a.chat_busy(), "{what}");
                        assert_eq!(a.chat.input.text, "tell me about the wired", "{what}");
                        a.chat.input.set("");
                    }
                    "model" => {
                        if a.entries.iter().filter(|e| e.runnable()).count() < 2 {
                            continue;
                        }
                        let before = a.selected().map(|e| e.id.clone());
                        a.focus = Focus::Normal;
                        key(&mut a, KeyCode::Char(']'));
                        assert_ne!(a.selected().map(|e| e.id.clone()), before, "{what}");
                        a.focus = Focus::Prompt;
                    }
                    "boot" => {
                        a.focus = Focus::Side;
                        assert!(a.chat_select(&Field::NewBoot));
                        key(&mut a, KeyCode::Enter);
                        assert!(a.chat.conv.turns.is_empty() && !a.chat_busy(), "{what}");
                        assert_eq!(a.chat.conv.memory.current_boot, boot.wrapping_add(1), "{what}");
                        a.focus = Focus::Prompt;
                    }
                    _ => unreachable!(),
                }
                // whatever was queued for the interrupted turn is gone unless a new turn owns the queue
                if !a.running() {
                    assert!(a.chat.pending.is_empty(), "{what}: queued tokens survived");
                }
                a.n64_pace = false;
                wait_chat(&mut a);
                assert!(!a.chat_busy() && a.chat.pending.is_empty(), "{what}");
                assert!(a.chat.conv.turns.iter().all(|t| !t.open), "{what}");
                // and the chat still works
                let n = a.chat.conv.turns.len();
                a.chat.conv.cfg.reply_cap = 32;
                say(&mut a, "are you there?");
                assert_eq!(a.chat.conv.turns.len(), n + 1, "{what}");
                let t = a.chat.conv.turns.last().unwrap();
                assert!(!t.open && t.stop.is_some() && t.notice.is_none(), "{what}");
                ran += 1;
            }
        }
        println!("chat actions during an open turn: {ran} scenarios");
        assert!(ran >= 5, "too few scenarios ran ({ran})");
    }

    /// The whole 32-token special set is listed in the STATE sidebar.
    #[test]
    fn sidebar_lists_all_32_specials() {
        let mut a = chat_app();
        let specials: Vec<String> = (0..32).map(|i| String::from_utf8_lossy(&a.tok.pieces[i].text).into_owned()).collect();
        key(&mut a, KeyCode::Tab);
        assert_eq!(a.focus, Focus::Side);
        let mut best = 0;
        for d in '1'..='9' {
            key(&mut a, KeyCode::Char(d));
            let s = screen(&mut a, 150, 80);
            let seen = specials.iter().filter(|t| s.contains(t.as_str())).count();
            best = best.max(seen);
            if seen == 32 && s.contains("TOKENS") {
                return;
            }
        }
        panic!("the TOKENS section showed at most {best} of the 32 specials");
    }

    // ---- mouse ---------------------------------------------------------------------------

    use super::mouse::{Ctl, Hit, InputBox, Scroll};
    use crossterm::event::{MouseButton, MouseEvent, MouseEventKind};

    const W: u16 = 150;
    const H: u16 = 46;

    fn mouse(a: &mut App, kind: MouseEventKind, x: u16, y: u16) {
        a.on_mouse(MouseEvent { kind, column: x, row: y, modifiers: KeyModifiers::NONE });
    }

    /// Draws a frame and returns a cell where a click resolves to a region matching `want`
    /// (the last one drawn), found from the recorded regions rather than from coordinates.
    fn cell_of(a: &mut App, want: impl Fn(&Hit) -> bool) -> Option<(u16, u16)> {
        let _ = screen(a, W, H);
        let rects: Vec<ratatui::layout::Rect> = a.regions.borrow().hits.iter().rev().filter(|(_, h)| want(h)).map(|(r, _)| *r).collect();
        for r in rects {
            for y in r.y..r.y + r.height {
                for x in r.x..r.x + r.width {
                    if a.hit_at(x, y).map(|h| want(&h)).unwrap_or(false) {
                        return Some((x, y));
                    }
                }
            }
        }
        None
    }

    fn click(a: &mut App, want: &Hit) {
        let (x, y) = cell_of(a, |h| h == want).unwrap_or_else(|| panic!("no clickable region for {want:?}"));
        mouse(a, MouseEventKind::Down(MouseButton::Left), x, y);
    }

    fn right_click(a: &mut App, want: &Hit) {
        let (x, y) = cell_of(a, |h| h == want).unwrap_or_else(|| panic!("no clickable region for {want:?}"));
        mouse(a, MouseEventKind::Down(MouseButton::Right), x, y);
    }

    fn has(a: &mut App, want: &Hit) -> bool {
        cell_of(a, |h| h == want).is_some()
    }

    /// A cell where the wheel resolves to a scroll region matching `want`.
    fn scroll_cell(a: &mut App, want: impl Fn(&Scroll) -> bool) -> (u16, u16) {
        let _ = screen(a, W, H);
        let rects: Vec<ratatui::layout::Rect> = a.regions.borrow().scrolls.iter().rev().filter(|(_, s)| want(s)).map(|(r, _)| *r).collect();
        for r in rects {
            let (x, y) = (r.x + r.width / 2, r.y + r.height / 2);
            if a.regions.borrow().scroll_at(x, y).map(|s| want(&s)).unwrap_or(false) {
                return (x, y);
            }
        }
        panic!("no scroll region");
    }

    fn wheel(a: &mut App, x: u16, y: u16, up: bool) {
        mouse(a, if up { MouseEventKind::ScrollUp } else { MouseEventKind::ScrollDown }, x, y);
    }

    fn wheel_on(a: &mut App, want: &Hit, up: bool) {
        let (x, y) = cell_of(a, |h| h == want).unwrap_or_else(|| panic!("no region for {want:?}"));
        wheel(a, x, y, up);
    }

    /// Fills an output pane with enough lines to scroll.
    fn fill_pane(a: &mut App, i: usize) {
        a.panes[i].active = true;
        a.panes[i].done = Some(StopReason::MaxTokens);
        for n in 0..200 {
            a.panes[i].toks.push(Tok { text: format!("line {n}\n"), stat: TokenStat::default(), special: false, marker: false });
        }
        a.panes[i].revealed = 200.0;
    }

    #[test]
    fn mouse_tabs_switch_views_and_eval_tab_starts_nothing() {
        let mut a = app();
        for v in [View::Arena, View::Chat, View::Eval, View::Playground] {
            click(&mut a, &Hit::Tab(v));
            assert_eq!(a.view, v);
            assert!(!a.running(), "switching to {v:?} must not start a job");
        }
        click(&mut a, &Hit::Tab(View::Eval));
        assert!(!a.eval.running && a.eval.results.is_empty() && !a.report_dir.exists());
        // the chat tab focuses the message box, as the key does
        click(&mut a, &Hit::Tab(View::Chat));
        assert_eq!(a.focus, Focus::Prompt);
    }

    #[test]
    fn mouse_model_list_selects_scrolls_and_double_click_runs() {
        let mut a = app();
        if a.entries.len() >= 2 {
            click(&mut a, &Hit::Model(1));
            assert_eq!(a.sel, 1);
            assert!(!a.running(), "a single click only selects");
        }
        // a long list scrolls with the wheel
        let proto = a.entries[0].clone();
        a.entries = (0..30)
            .map(|i| {
                let mut e = proto.clone();
                e.id = format!("m{i}");
                e
            })
            .collect();
        a.sel = 0;
        let (x, y) = scroll_cell(&mut a, |s| matches!(s, Scroll::Models));
        for _ in 0..25 {
            wheel(&mut a, x, y, false);
        }
        assert_eq!(a.sel, 25);
        assert!(has(&mut a, &Hit::Model(25)), "the list followed the selection");
        wheel(&mut a, x, y, true);
        assert_eq!(a.sel, 24);

        // double click runs the model
        let mut a = app();
        a.max_tokens = 16;
        let i = a.sel;
        click(&mut a, &Hit::Model(i));
        assert!(!a.running());
        click(&mut a, &Hit::Model(i));
        assert!(a.running(), "double click starts a generation");
        wait(&mut a);
        assert!(a.panes[0].gen_count() > 0);
    }

    #[test]
    fn mouse_arena_panes_scroll_independently_and_slots_are_clickable() {
        let mut a = app();
        key(&mut a, KeyCode::Tab);
        assert_eq!(a.view, View::Arena);
        fill_pane(&mut a, 0);
        fill_pane(&mut a, 1);
        let (x, y) = scroll_cell(&mut a, |s| matches!(s, Scroll::Pane(0, _)));
        wheel(&mut a, x, y, true);
        assert_eq!((a.panes[0].scroll_back, a.panes[1].scroll_back), (3, 0), "only the pane under the pointer scrolls");
        let (x, y) = scroll_cell(&mut a, |s| matches!(s, Scroll::Pane(1, _)));
        wheel(&mut a, x, y, true);
        wheel(&mut a, x, y, true);
        assert_eq!((a.panes[0].scroll_back, a.panes[1].scroll_back), (3, 6));
        // scrolling back down ends at the tail and never goes past it
        for _ in 0..5 {
            wheel(&mut a, x, y, false);
        }
        assert_eq!(a.panes[1].scroll_back, 0);
        // Home / End on the keyboard: top of the output, then the latest again
        key(&mut a, KeyCode::Home);
        assert!(a.panes[0].scroll_back > 100 && a.panes[0].scroll_back == a.pane_max(0).unwrap());
        key(&mut a, KeyCode::End);
        assert_eq!((a.panes[0].scroll_back, a.panes[1].scroll_back), (0, 0));

        // the A / B columns of a model row assign the slots
        if a.entries.iter().filter(|e| e.runnable()).count() >= 2 {
            let ids: Vec<(usize, String)> = a.entries.iter().enumerate().filter(|(_, e)| e.runnable()).map(|(i, e)| (i, e.id.clone())).collect();
            let (m0, id0) = ids[0].clone();
            let (m1, id1) = ids[1].clone();
            click(&mut a, &Hit::ArenaSlot { model: m1, slot: 0 });
            click(&mut a, &Hit::ArenaSlot { model: m0, slot: 1 });
            assert_eq!(a.arena.iter().map(|s| s.model.clone()).collect::<Vec<_>>(), vec![id1, id0]);
        }
    }

    #[test]
    fn mouse_controls_step_both_ways_and_toggles_flip() {
        let mut a = app();
        let t0 = a.temperature;
        click(&mut a, &Hit::Ctl(Ctl::Temp));
        assert!((a.temperature - (t0 + 0.1)).abs() < 1e-6);
        right_click(&mut a, &Hit::Ctl(Ctl::Temp));
        right_click(&mut a, &Hit::Ctl(Ctl::Temp));
        assert!((a.temperature - (t0 - 0.1)).abs() < 1e-6);
        wheel_on(&mut a, &Hit::Ctl(Ctl::Temp), true);
        assert!((a.temperature - t0).abs() < 1e-6);

        let p0 = a.top_p;
        right_click(&mut a, &Hit::Ctl(Ctl::TopP));
        assert!((a.top_p - (p0 - 0.05)).abs() < 1e-6);
        click(&mut a, &Hit::Ctl(Ctl::TopP));
        assert!((a.top_p - p0).abs() < 1e-6);
        wheel_on(&mut a, &Hit::Ctl(Ctl::TopP), false);
        assert!((a.top_p - (p0 - 0.05)).abs() < 1e-6);

        let m0 = a.max_tokens;
        click(&mut a, &Hit::Ctl(Ctl::Max));
        assert_eq!(a.max_tokens, m0 * 2);
        right_click(&mut a, &Hit::Ctl(Ctl::Max));
        wheel_on(&mut a, &Hit::Ctl(Ctl::Max), false);
        assert_eq!(a.max_tokens, m0 / 2);

        // the seed value steps (and pins) the seed; the chip switches random / fixed
        let s0 = a.seed;
        a.seed_random[0] = true;
        click(&mut a, &Hit::Ctl(Ctl::Seed));
        assert_eq!((a.seed, a.seed_random[0]), (s0 + 1, false));
        right_click(&mut a, &Hit::Ctl(Ctl::Seed));
        wheel_on(&mut a, &Hit::Ctl(Ctl::Seed), false);
        assert_eq!(a.seed, s0 - 1);
        click(&mut a, &Hit::Ctl(Ctl::SeedMode));
        assert!(a.seed_random[0]);
        click(&mut a, &Hit::Ctl(Ctl::SeedMode));
        assert!(!a.seed_random[0]);

        for (c, get) in [(Ctl::Quant, (|a: &App| a.qat) as fn(&App) -> bool), (Ctl::Pace, |a: &App| a.n64_pace), (Ctl::Heat, |a: &App| a.heat)] {
            let before = get(&a);
            click(&mut a, &Hit::Ctl(c));
            assert_ne!(get(&a), before, "{c:?} flips on click");
            right_click(&mut a, &Hit::Ctl(c));
            assert_eq!(get(&a), before, "{c:?} flips back");
        }
        // top-k is offered only where it does something: on a MoE
        if let Some(i) = a.entries.iter().position(|e| e.runnable() && e.cfg.as_ref().map(|c| c.is_moe() && c.n_experts >= 4).unwrap_or(false)) {
            a.sel = i;
            assert_eq!(a.k_override, None);
            click(&mut a, &Hit::Ctl(Ctl::TopK));
            let fwd = a.k_override;
            assert!(fwd.is_some());
            right_click(&mut a, &Hit::Ctl(Ctl::TopK));
            assert_eq!(a.k_override, None, "right click steps back");
            // one more step back wraps to the far end of native → 2 → 4
            right_click(&mut a, &Hit::Ctl(Ctl::TopK));
            let native = a.entries[i].cfg.as_ref().unwrap().n_experts_active;
            let last = [4usize, 2].into_iter().find(|k| *k != native);
            assert_eq!(a.k_override, last, "and wraps the other way");
            a.k_override = None;
        }
        if let Some(i) = a.entries.iter().position(|e| e.runnable() && !e.is_moe()) {
            a.sel = i;
            assert!(!has(&mut a, &Hit::Ctl(Ctl::TopK)), "no top-k control on a dense model");
        }
        // controls a view does not use are not drawn
        click(&mut a, &Hit::Ctl(Ctl::Chat));
        assert_eq!(a.view, View::Chat);
        assert!(!has(&mut a, &Hit::Ctl(Ctl::Heat)) && has(&mut a, &Hit::Ctl(Ctl::Temp)));
        let r0 = a.chat.conv.cfg.reply_cap;
        a.focus = Focus::Prompt;
        click(&mut a, &Hit::Ctl(Ctl::Max));
        assert!(a.chat.conv.cfg.reply_cap > r0, "in chat the max control is the reply cap");
        assert_eq!(a.focus, Focus::Prompt, "a control click gives the focus back");
        right_click(&mut a, &Hit::Ctl(Ctl::Chat));
        assert_eq!(a.view, View::Playground);
        key(&mut a, KeyCode::Char('e'));
        assert!(!has(&mut a, &Hit::Ctl(Ctl::Temp)) && !has(&mut a, &Hit::Ctl(Ctl::Quant)), "the eval view has no sampling controls");
    }

    #[test]
    fn mouse_run_button_starts_and_stops() {
        let mut a = app();
        a.max_tokens = 512;
        a.n64_pace = true; // keeps the run open long enough to stop it
        assert_eq!(a.run_label(), "▶ RUN");
        click(&mut a, &Hit::RunStop);
        assert!(a.running() && a.busy());
        assert_eq!(a.run_label(), "■ STOP");
        click(&mut a, &Hit::RunStop);
        assert!(!a.busy(), "the stop button ends the run");
        assert_eq!(a.panes[0].done, Some(StopReason::Cancelled));
        // the prompt box takes the focus and the cursor where it was clicked
        a.input.set("hello world");
        let (x, y) = cell_of(&mut a, |h| matches!(h, Hit::Input { which: InputBox::Prompt, .. })).expect("prompt box");
        let x0 = match a.hit_at(x, y) {
            Some(Hit::Input { x0, .. }) => x0,
            _ => unreachable!(),
        };
        mouse(&mut a, MouseEventKind::Down(MouseButton::Left), x0 + 5, y);
        assert_eq!((a.focus, a.input.cursor), (Focus::Prompt, 5));
        mouse(&mut a, MouseEventKind::Down(MouseButton::Left), x0 + 60, y);
        assert_eq!(a.input.cursor, 11, "past the end is the end");
    }

    #[test]
    fn mouse_menu_opens_by_click_and_key_and_runs_entries() {
        let mut a = app();
        click(&mut a, &Hit::MenuButton);
        assert_eq!(a.menu, Some(0));
        let s = screen(&mut a, W, H);
        assert!(s.contains("MENU") && s.contains("FP32 ↔ N64-QAT") && s.contains("Edit prompt"));
        let items = a.menu_items();
        let q = items.iter().position(|i| i.key == "q").expect("quant entry");
        let before = a.qat;
        click(&mut a, &Hit::MenuItem(q));
        assert_ne!(a.qat, before);
        assert_eq!(a.menu, None, "choosing an entry closes the menu");
        // from the keyboard: F1, arrows, Enter
        key(&mut a, KeyCode::F(1));
        assert_eq!(a.menu, Some(0));
        for _ in 0..q {
            key(&mut a, KeyCode::Down);
        }
        key(&mut a, KeyCode::Enter);
        assert_eq!((a.qat, a.menu), (before, None));
        // keys go to the menu while it is open; Esc and a click outside close it
        key(&mut a, KeyCode::F(1));
        key(&mut a, KeyCode::Char('q'));
        assert_eq!((a.qat, a.menu.is_some()), (before, true));
        key(&mut a, KeyCode::Esc);
        assert_eq!(a.menu, None);
        click(&mut a, &Hit::MenuButton);
        let _ = screen(&mut a, W, H);
        mouse(&mut a, MouseEventKind::Down(MouseButton::Left), W - 2, H - 6);
        assert_eq!(a.menu, None, "a click outside closes the menu");
        assert_eq!(a.view, View::Playground, "and does not reach what is behind it");
        // a view entry navigates; the chat menu lists the chat actions
        click(&mut a, &Hit::MenuButton);
        let chat = a.menu_items().iter().position(|i| i.label == "Go to Chat").unwrap();
        click(&mut a, &Hit::MenuItem(chat));
        assert_eq!(a.view, View::Chat);
        key(&mut a, KeyCode::F(1));
        let labels: Vec<String> = a.menu_items().into_iter().map(|i| i.label).collect();
        assert!(labels.iter().any(|l| l.contains("scripted")) && labels.iter().any(|l| l == "Token palette"));
        let pal = labels.iter().position(|l| l == "Token palette").unwrap();
        click(&mut a, &Hit::MenuItem(pal));
        assert_eq!(a.focus, Focus::Palette);
    }

    #[test]
    fn mouse_capture_toggle_and_shift_are_respected() {
        let mut a = app();
        a.mouse_capture = true;
        assert!(screen(&mut a, W, H).contains("F2 mouse off"));
        let (x, y) = cell_of(&mut a, |h| *h == Hit::Tab(View::Arena)).unwrap();
        // Shift is left to the terminal
        a.on_mouse(MouseEvent { kind: MouseEventKind::Down(MouseButton::Left), column: x, row: y, modifiers: KeyModifiers::SHIFT });
        assert_eq!(a.view, View::Playground);
        key(&mut a, KeyCode::F(2));
        assert!(!a.mouse_capture);
        assert!(screen(&mut a, W, H).contains("F2 mouse on"));
        mouse(&mut a, MouseEventKind::Down(MouseButton::Left), x, y);
        assert_eq!(a.view, View::Playground, "mouse events are ignored while capture is off");
        // F2 works from any focus, including a text box
        a.focus = Focus::Prompt;
        let text = a.input.text.clone();
        key(&mut a, KeyCode::F(2));
        assert!(a.mouse_capture && a.input.text == text);
        mouse(&mut a, MouseEventKind::Down(MouseButton::Left), x, y);
        assert_eq!(a.view, View::Arena);
    }

    /// Every hint shown is a button, and clicking it does exactly what its key does.
    #[test]
    fn mouse_hints_do_what_their_keys_do() {
        fn fingerprint(a: &App) -> String {
            format!(
                "{:?}",
                (
                    (a.view, a.focus, a.help, a.menu, a.sel, a.qat, a.n64_pace, a.heat, a.seed_random),
                    (a.temperature, a.top_p, a.max_tokens, a.preset_idx, &a.arena, a.chat.raw_view, a.chat.ctx_view, a.quit),
                    (a.running(), a.mouse_capture, &a.input.text, a.chat.side_sel, a.chat.conv.cfg.reply_cap, a.chat.conv.memory.affinity),
                    (a.eval.files.len(), a.chat.editing.is_some(), a.chat.conv.turns.len(), a.chat.conv.memory.entries.len(), &a.chat.input.text),
                )
            )
        }
        let states: [(&str, fn(&mut App)); 8] = [
            ("playground", |_| {}),
            ("playground prompt", |a| a.focus = Focus::Prompt),
            ("arena", |a| key(a, KeyCode::Tab)),
            ("eval", |a| key(a, KeyCode::Char('e'))),
            ("eval path", |a| {
                key(a, KeyCode::Char('e'));
                key(a, KeyCode::Char('f'));
            }),
            ("chat message", |a| key(a, KeyCode::Char('c'))),
            ("chat keys", |a| {
                key(a, KeyCode::Char('c'));
                key(a, KeyCode::Esc);
            }),
            ("chat sidebar", |a| {
                key(a, KeyCode::Char('c'));
                key(a, KeyCode::Tab);
                assert!(a.chat_select(&Field::Aff));
            }),
        ];
        let mut checked = 0;
        for (name, setup) in states {
            let mut probe = app();
            probe.max_tokens = 8;
            setup(&mut probe);
            let _ = screen(&mut probe, W, H);
            let all = ui::hints(&probe);
            assert!(all.len() >= 3, "{name}");
            for h in all {
                let Some((code, mods)) = h.key else { continue };
                let hit = Hit::Hint(code, mods);
                let mut by_mouse = app();
                by_mouse.max_tokens = 8;
                setup(&mut by_mouse);
                if !has(&mut by_mouse, &hit) {
                    continue; // did not fit on the line at this width
                }
                let mut by_key = app();
                by_key.max_tokens = 8;
                setup(&mut by_key);
                click(&mut by_mouse, &hit);
                by_key.on_key(KeyEvent::new(code, mods));
                assert_eq!(fingerprint(&by_mouse), fingerprint(&by_key), "{name}: hint {} {}", h.keys, h.label);
                by_mouse.cancel_job();
                by_key.cancel_job();
                checked += 1;
            }
        }
        println!("{checked} hints checked against their keys");
        assert!(checked >= 40, "only {checked} hints were clickable");
    }

    /// Nothing is registered outside the frame at any size, overlays included, and a
    /// terminal too small to draw registers nothing at all.
    #[test]
    fn mouse_regions_stay_inside_the_frame() {
        let setups: [(&str, fn(&mut App)); 7] = [
            ("playground", |_| {}),
            ("arena", |a| key(a, KeyCode::Tab)),
            ("eval", |a| key(a, KeyCode::Char('e'))),
            ("chat", |a| key(a, KeyCode::Char('c'))),
            ("chat palette", |a| {
                key(a, KeyCode::Char('c'));
                ctrl(a, 't');
            }),
            ("help", |a| key(a, KeyCode::Char('?'))),
            ("menu", |a| key(a, KeyCode::F(1))),
        ];
        for (name, setup) in setups {
            for (w, h) in [(150u16, 46u16), (100, 30), (70, 18)] {
                let mut a = app();
                setup(&mut a);
                fill_pane(&mut a, 0);
                let _ = screen(&mut a, w, h);
                let reg = a.regions.borrow();
                assert!(!reg.hits.is_empty(), "{name} {w}x{h}: nothing clickable");
                for r in reg.hits.iter().map(|(r, _)| *r).chain(reg.scrolls.iter().map(|(r, _)| *r)) {
                    assert!(r.width > 0 && r.height > 0 && r.x + r.width <= w && r.y + r.height <= h, "{name} {w}x{h}: {r:?} leaves the frame");
                }
            }
            let mut a = app();
            setup(&mut a);
            let _ = screen(&mut a, 60, 10);
            assert!(a.regions.borrow().hits.is_empty() && a.regions.borrow().scrolls.is_empty(), "{name}: regions on a too-small terminal");
            let view = a.view;
            mouse(&mut a, MouseEventKind::Down(MouseButton::Left), 20, 0);
            assert_eq!(a.view, view);
        }
    }

    #[test]
    fn mouse_help_and_palette_overlays() {
        let mut a = app();
        key(&mut a, KeyCode::Char('?'));
        // wheel scrolls the help when it does not fit; a click inside keeps it, outside closes it
        let _ = screen(&mut a, 100, 24);
        let (x, y) = (50, 12);
        mouse(&mut a, MouseEventKind::ScrollDown, x, y);
        assert_eq!(a.help_scroll, 3);
        mouse(&mut a, MouseEventKind::ScrollUp, x, y);
        assert_eq!(a.help_scroll, 0);
        mouse(&mut a, MouseEventKind::Down(MouseButton::Left), x, y);
        assert!(a.help, "a click on the help itself keeps it open");
        mouse(&mut a, MouseEventKind::Down(MouseButton::Left), 1, 23);
        assert!(!a.help, "a click outside closes it");

        // palette: click inserts the token and returns to the message box
        let mut a = chat_app();
        ctrl(&mut a, 't');
        assert_eq!(a.focus, Focus::Palette);
        click(&mut a, &Hit::PaletteItem(4));
        assert_eq!(a.focus, Focus::Prompt);
        assert_eq!(a.chat.input.text, "<|lain|>");
        // the wheel moves through the list; a click outside closes it
        ctrl(&mut a, 't');
        let _ = screen(&mut a, W, H);
        let before = a.chat.palette_sel;
        mouse(&mut a, MouseEventKind::ScrollDown, W / 2, H / 2);
        assert_eq!(a.chat.palette_sel, before + 3);
        mouse(&mut a, MouseEventKind::Down(MouseButton::Left), 1, H - 5);
        assert_eq!(a.focus, Focus::Prompt);
        assert_eq!(a.chat.input.text, "<|lain|>", "closing inserts nothing");
    }

    #[test]
    fn mouse_chat_wheel_scrolls_what_is_under_the_pointer() {
        let mut a = chat_app();
        let tok = a.tok.clone();
        for i in 0..40 {
            a.chat.conv.scripted_turn(&tok, &format!("message {i}"), &format!("<mood:idle>reply number {i} with a few words")).unwrap();
        }
        let (tx, ty) = scroll_cell(&mut a, |s| matches!(s, Scroll::ChatTranscript(_)));
        let (sx, sy) = scroll_cell(&mut a, |s| matches!(s, Scroll::ChatSide(_)));
        wheel(&mut a, tx, ty, true);
        assert_eq!((a.chat.scroll_back, a.chat.side_scroll), (3, 0));
        wheel(&mut a, sx, sy, false);
        wheel(&mut a, sx, sy, false);
        assert_eq!((a.chat.scroll_back, a.chat.side_scroll), (3, 6), "the sidebar scrolls, the transcript stays");
        assert_eq!(a.focus, Focus::Prompt, "the wheel never moves the focus");
        let _ = screen(&mut a, W, H);
        assert_eq!(a.chat.side_scroll, 6, "the list stays where the wheel left it");
        wheel(&mut a, tx, ty, false);
        assert_eq!(a.chat.scroll_back, 0);
        // Home / End in key mode
        key(&mut a, KeyCode::Esc);
        assert_eq!(a.focus, Focus::Normal);
        key(&mut a, KeyCode::Home);
        assert!(a.chat.scroll_back > 20);
        key(&mut a, KeyCode::End);
        assert_eq!(a.chat.scroll_back, 0);
        // the message box takes a click
        a.chat.input.set("abcdef");
        let (x, y) = cell_of(&mut a, |h| matches!(h, Hit::Input { which: InputBox::ChatMsg, .. })).expect("message box");
        let x0 = match a.hit_at(x, y) {
            Some(Hit::Input { x0, .. }) => x0,
            _ => unreachable!(),
        };
        mouse(&mut a, MouseEventKind::Down(MouseButton::Left), x0 + 2, y);
        assert_eq!((a.focus, a.chat.input.cursor), (Focus::Prompt, 2));
    }

    #[test]
    fn mouse_chat_sidebar_click_selects_then_edits_and_wheel_adjusts() {
        let mut a = chat_app();
        let row = |a: &mut App, f: Field| super::chat_view::side_rows(a).iter().position(|r| r.field.as_ref() == Some(&f)).expect("row");
        let name = row(&mut a, Field::Name);
        click(&mut a, &Hit::SideRow(name));
        assert_eq!((a.focus, a.chat.side_sel), (Focus::Side, name));
        std::thread::sleep(Duration::from_millis(450)); // not a double click: the second click alone must act
        click(&mut a, &Hit::SideRow(name));
        assert_eq!(a.focus, Focus::SideEdit, "a click on the selected row is Enter");
        type_text(&mut a, "Kirt");
        // clicking another row saves the edit
        let aff = row(&mut a, Field::Aff);
        click(&mut a, &Hit::SideRow(aff));
        assert_eq!(a.chat.conv.memory.user_name, "Kirt");
        assert_eq!((a.focus, a.chat.side_sel), (Focus::Side, aff));
        // on the selected numeric row the wheel steps the value, one per notch
        wheel_on(&mut a, &Hit::SideRow(aff), true);
        wheel_on(&mut a, &Hit::SideRow(aff), true);
        assert_eq!(a.chat.conv.memory.affinity, 2);
        wheel_on(&mut a, &Hit::SideRow(aff), false);
        assert_eq!(a.chat.conv.memory.affinity, 1);
        // right click on the selected row steps back
        right_click(&mut a, &Hit::SideRow(aff));
        assert_eq!(a.chat.conv.memory.affinity, 0);
        // over any other row the wheel scrolls the list and changes nothing
        let trust = row(&mut a, Field::Trust);
        wheel_on(&mut a, &Hit::SideRow(trust), false);
        assert_eq!((a.chat.conv.memory.trust, a.chat.side_scroll), (0, 3));
        // a toggle row: select, then click again to flip it
        key(&mut a, KeyCode::Home);
        let _ = screen(&mut a, W, H);
        let raw = row(&mut a, Field::RawView);
        a.chat.side_sel = raw;
        a.chat.side_follow = true;
        assert!(!a.chat.raw_view);
        click(&mut a, &Hit::SideRow(raw));
        assert!(a.chat.raw_view, "click on the selected toggle flips it");
        // the run button sends the message
        a.chat.conv.cfg.reply_cap = 32;
        a.chat.input.set("hello");
        click(&mut a, &Hit::RunStop);
        assert!(a.chat_busy());
        wait_chat(&mut a);
        assert_eq!(a.chat.conv.turns.len(), 1);
    }

    #[test]
    fn word_wrap_breaks_at_spaces_and_falls_back_for_long_words() {
        let st = ratatui::style::Style::default();
        let text = |lines: Vec<ratatui::text::Line>| -> Vec<String> { lines.iter().map(|l| l.spans.iter().map(|s| s.content.as_ref()).collect::<String>()).collect() };
        assert_eq!(text(ui::wrap_words(&[("aaa bbb ccc".into(), st)], 7)), vec!["aaa bbb", "ccc"]);
        assert_eq!(text(ui::wrap_words(&[("one\n  two three".into(), st)], 9)), vec!["one", "  two", "three"]);
        assert_eq!(text(ui::wrap_words(&[("abcdefghij kl".into(), st)], 4)), vec!["abcd", "efgh", "ij", "kl"]);
        assert_eq!(text(ui::wrap_words(&[("a ".into(), st), ("b".into(), st.add_modifier(ratatui::style::Modifier::BOLD))], 10)), vec!["a b"]);
        assert_eq!(text(ui::wrap_words(&[("".into(), st)], 10)), vec![""]);
    }

    // ---- pass 2: N-way arena, memory warning, keymap table, sorting, folding, redraw -------

    use super::arena::Slot;
    use super::keymap::{Action, Special, ALL as ALL_VIEWS, ANY as ANY_FOCUS};
    use super::mouse::{EvalCol, SlotPart};

    fn runnable_ids(a: &App) -> Vec<String> {
        a.entries.iter().filter(|e| e.runnable()).map(|e| e.id.clone()).collect()
    }

    fn count_hits(a: &mut App, want: impl Fn(&Hit) -> bool) -> usize {
        let _ = screen(a, W, H);
        a.regions.borrow().hits.iter().filter(|(_, h)| want(h)).count()
    }

    /// Five slots run on one prompt and seed; the summary has a row per slot and a 5x5
    /// agreement matrix, and a model against itself with the same settings agrees fully.
    #[test]
    fn arena_five_slots_run_and_summarise() {
        let mut a = app();
        let ids = runnable_ids(&a);
        a.max_tokens = 24;
        a.mem_exit_ok = true;
        key(&mut a, KeyCode::Tab);
        let m = |i: usize| ids[i % ids.len()].clone();
        a.arena = vec![
            Slot { model: m(0), quant: Some(QuantMode::N64), k: None },
            Slot { model: m(0), quant: Some(QuantMode::N64), k: None },
            Slot { model: m(0), quant: Some(QuantMode::FP32), k: None },
            Slot::auto(&m(1)),
            Slot::auto(&m(2)),
        ];
        let plan = a.arena_plan().expect("plan");
        assert_eq!(plan.len(), 5);
        assert_eq!((plan[0].1, plan[0].2), (plan[1].1, plan[1].2), "identical explicit settings stay identical");
        assert_eq!(a.run_label(), "▶ RUN ALL");
        key(&mut a, KeyCode::Enter);
        assert!(a.running());
        wait(&mut a);
        assert!(a.panes.len() >= 5);
        for (i, p) in a.panes[..5].iter().enumerate() {
            assert!(p.active && p.gen_count() > 0 && p.done.is_some(), "pane {i} has output");
            assert!(p.title.starts_with(&super::arena::slot_label(i)), "pane {i} title {}", p.title);
        }
        let s = a.arena_summary();
        assert_eq!(s.rows.len(), 5);
        assert!(s.agreement.len() == 5 && s.agreement.iter().all(|r| r.len() == 5), "5x5 agreement matrix");
        assert_eq!(s.agreement[0][1], Some(1.0), "the same model, settings and seed agree on every token");
        assert_eq!(s.rows[1].first_div, None);
        for i in 0..5 {
            assert_eq!(s.agreement[i][i], Some(1.0));
            assert!(s.rows[i].n > 0 && s.rows[i].ppl.is_finite() && s.rows[i].mac_tps > 0.0);
            for j in 0..5 {
                assert_eq!(s.agreement[i][j], s.agreement[j][i]);
            }
        }
        // more than two slots: the table opens on the N-way summary
        assert!(a.arena_nway_shown());
        let text = screen(&mut a, W, H);
        assert!(text.contains("N-WAY") && text.contains("agreement") && text.contains("div@"), "{text}");
        println!("{text}");
        // every slot has a pane on screen (a 3x2 grid here) and the pair view takes any pair
        assert_eq!(count_hits(&mut a, |h| matches!(h, Hit::Pane(_))), 5);
        click(&mut a, &Hit::ArenaTab(false));
        assert!(!a.arena_nway_shown());
        a.arena_ref = 1;
        a.arena_focus = 3;
        assert_eq!(a.arena_pair(), (1, 3));
        assert!(screen(&mut a, W, H).contains("PAIR B↔D"));
        key(&mut a, KeyCode::Char('y'));
        assert!(a.arena_nway_shown());
    }

    #[test]
    fn arena_slots_add_remove_reorder_zoom_by_key_and_mouse() {
        let mut a = app();
        let ids = runnable_ids(&a);
        key(&mut a, KeyCode::Tab);
        assert_eq!(a.arena.len(), 2);
        let model = |a: &App, i: usize| a.arena[i].model.clone();
        // keys: + adds the highlighted model, , . move the focus, < > reorder, - removes
        a.sel = a.entries.iter().position(|e| e.id == ids[ids.len() - 1]).unwrap();
        key(&mut a, KeyCode::Char('+'));
        assert_eq!((a.arena.len(), a.arena_focus), (3, 2));
        assert_eq!(model(&a, 2), ids[ids.len() - 1]);
        key(&mut a, KeyCode::Char('<'));
        assert_eq!((model(&a, 1), a.arena_focus), (ids[ids.len() - 1].clone(), 1), "the slot moved left and the focus followed");
        key(&mut a, KeyCode::Char('>'));
        assert_eq!((model(&a, 2), a.arena_focus), (ids[ids.len() - 1].clone(), 2));
        key(&mut a, KeyCode::Char(','));
        assert_eq!(a.arena_focus, 1);
        key(&mut a, KeyCode::Char('.'));
        key(&mut a, KeyCode::Char('.'));
        assert_eq!(a.arena_focus, 0, "the focus wraps");
        key(&mut a, KeyCode::Char('Q'));
        assert_eq!(a.arena[0].quant, Some(QuantMode::FP32));
        key(&mut a, KeyCode::Char('Q'));
        key(&mut a, KeyCode::Char('Q'));
        assert_eq!(a.arena[0].quant, None, "quant cycles auto -> FP32 -> N64-QAT -> auto");
        key(&mut a, KeyCode::Char('-'));
        assert_eq!(a.arena.len(), 2);
        // zoom: one pane on screen, then all again
        assert_eq!(count_hits(&mut a, |h| matches!(h, Hit::Pane(_))), 2);
        key(&mut a, KeyCode::Char('Z'));
        assert!(a.arena_zoom);
        assert_eq!(count_hits(&mut a, |h| matches!(h, Hit::Pane(_))), 1);
        key(&mut a, KeyCode::Char('Z'));
        assert_eq!(count_hits(&mut a, |h| matches!(h, Hit::Pane(_))), 2);

        // mouse: the + chip and a model row's + add; chips focus, cycle, move and remove
        a.sel = a.entries.iter().position(|e| e.id == ids[0]).unwrap();
        click(&mut a, &Hit::SlotAdd);
        assert_eq!((a.arena.len(), model(&a, 2)), (3, ids[0].clone()));
        let row = a.entries.iter().position(|e| e.id == ids[ids.len() - 1]).unwrap();
        click(&mut a, &Hit::ArenaAdd(row));
        assert_eq!((a.arena.len(), model(&a, 3)), (4, ids[ids.len() - 1].clone()));
        click(&mut a, &Hit::Slot { slot: 1, part: SlotPart::Focus });
        assert_eq!(a.arena_focus, 1);
        let before = model(&a, 1);
        click(&mut a, &Hit::Slot { slot: 1, part: SlotPart::Right });
        assert_eq!((model(&a, 2), a.arena_focus), (before.clone(), 2), "the chip's arrow moves the slot");
        click(&mut a, &Hit::Slot { slot: 2, part: SlotPart::Left });
        assert_eq!((model(&a, 1), a.arena_focus), (before, 1));
        click(&mut a, &Hit::Slot { slot: 1, part: SlotPart::Quant });
        assert_eq!(a.arena[1].quant, Some(QuantMode::FP32));
        right_click(&mut a, &Hit::Slot { slot: 1, part: SlotPart::Quant });
        assert_eq!(a.arena[1].quant, None, "right click cycles back");
        click(&mut a, &Hit::Slot { slot: 3, part: SlotPart::Remove });
        assert_eq!(a.arena.len(), 3);
        // a click on a pane focuses its slot; a double click zooms it
        click(&mut a, &Hit::Pane(2));
        assert_eq!((a.arena_focus, a.arena_zoom), (2, false));
        click(&mut a, &Hit::Pane(2));
        assert!(a.arena_zoom, "double click zooms");
        a.arena_zoom = false;
        // the wheel still scrolls the pane under the pointer, whatever the count
        fill_pane(&mut a, 0);
        a.panes.push(Pane::empty());
        fill_pane(&mut a, 2);
        let (x, y) = scroll_cell(&mut a, |s| matches!(s, Scroll::Pane(2, _)));
        wheel(&mut a, x, y, true);
        assert_eq!((a.panes[0].scroll_back, a.panes[2].scroll_back), (0, 3));
        // more slots than fit page by the focus
        for _ in 0..20 {
            key(&mut a, KeyCode::Char('+'));
        }
        assert_eq!(a.arena.len(), 23);
        let on_screen = count_hits(&mut a, |h| matches!(h, Hit::Pane(_)));
        assert!(on_screen >= 2 && on_screen < 23, "{on_screen} panes on one page");
        assert!(has(&mut a, &Hit::Pane(22)), "the page with the focused slot is shown");
        a.arena_focus = 0;
        assert!(has(&mut a, &Hit::Pane(0)) && !has(&mut a, &Hit::Pane(22)));
        // the arena keeps one slot at least
        a.arena.truncate(1);
        a.arena_focus = 0;
        key(&mut a, KeyCode::Char('-'));
        assert_eq!(a.arena.len(), 1);
    }

    /// The memory warning blocks a run that would load more than the limit, and each
    /// "run anyway" answer lasts as long as it says.
    #[test]
    fn arena_memory_warning_blocks_and_scopes_hold() {
        let mut a = app();
        a.max_tokens = 8;
        key(&mut a, KeyCode::Tab);
        a.mem_limit = 1; // one byte: any model is over
        let unload = |a: &mut App| a.cache.lock().unwrap().clear();
        let run = |a: &mut App| {
            key(a, KeyCode::Enter);
            a.mem_warn.is_some()
        };
        assert!(run(&mut a), "over the limit: the warning comes up");
        assert!(!a.running(), "and nothing was started");
        let text = screen(&mut a, W, H);
        assert!(text.contains("MEMORY") && text.contains("Run anyway (this run)") && text.contains("until exit") && text.contains("GiB"), "{text}");
        let check = a.mem_warn.as_ref().unwrap().check.clone();
        assert!(check.need > check.limit && !check.items.is_empty());
        // it blocks: other keys and clicks do nothing
        let qat = a.qat;
        key(&mut a, KeyCode::Char('q'));
        let (tx, ty) = (2, 0);
        mouse(&mut a, MouseEventKind::Down(MouseButton::Left), tx, ty);
        assert_eq!((a.qat, a.view, a.mem_warn.is_some()), (qat, View::Arena, true));
        // cancel: no run
        key(&mut a, KeyCode::Esc);
        assert!(a.mem_warn.is_none() && !a.running());

        // this run only
        assert!(run(&mut a));
        click(&mut a, &Hit::MemChoice(0));
        assert!(a.running() && a.mem_warn.is_none());
        wait(&mut a);
        assert!(a.panes[0].gen_count() > 0);
        // models already loaded cost nothing more: no warning
        assert!(!run(&mut a));
        wait(&mut a);
        unload(&mut a);
        assert!(run(&mut a), "the next run asks again");
        // this session: until the arena is left
        key(&mut a, KeyCode::Char('2'));
        assert!(a.running() && a.mem_session_ok);
        wait(&mut a);
        unload(&mut a);
        assert!(!run(&mut a), "same session: no question");
        wait(&mut a);
        key(&mut a, KeyCode::Tab);
        key(&mut a, KeyCode::Tab);
        assert_eq!(a.view, View::Arena);
        unload(&mut a);
        assert!(run(&mut a), "a new arena session asks again");
        // until exit: survives leaving the view
        key(&mut a, KeyCode::Down);
        key(&mut a, KeyCode::Down);
        key(&mut a, KeyCode::Enter);
        assert!(a.running() && a.mem_exit_ok);
        wait(&mut a);
        key(&mut a, KeyCode::Tab);
        key(&mut a, KeyCode::Tab);
        unload(&mut a);
        assert!(!run(&mut a));
        wait(&mut a);
        // the estimate itself: 2x the weights file per distinct model not loaded
        let e = a.entries.iter().find(|e| e.runnable()).unwrap().clone();
        let size = std::fs::metadata(e.dir.join("model.safetensors")).unwrap().len();
        let item = |loaded| super::arena::MemItem { id: e.id.clone(), dir: e.dir.clone(), loaded };
        let c = super::arena::mem_preflight(&[item(false), item(false)], 0).unwrap();
        assert_eq!((c.need, c.items.len()), (2 * size, 1));
        assert!(super::arena::mem_preflight(&[item(true)], 0).is_none());
        assert!(super::arena::mem_preflight(&[item(false)], 2 * size).is_none());
    }

    /// The hints line, the menu and the help overlay are all generated from one table: an
    /// action added to it shows up in all three.
    #[test]
    fn keymap_table_feeds_hints_menu_and_help() {
        let mut a = app();
        let action = Action { keys: "F9", hint: "frobnicate", menu: "Frobnicate now", help: "frobnicates the frob", key: Some((KeyCode::F(9), KeyModifiers::NONE)), views: ALL_VIEWS, focus: ANY_FOCUS, special: Special::None };
        assert!(!screen(&mut a, W, H).contains("frobnicate"));
        a.keymap.insert(0, action);
        assert!(screen(&mut a, W, H).contains("F9 frobnicate"), "hints line");
        assert!(ui::hints(&a).iter().any(|h| h.keys == "F9" && h.label == "frobnicate"));
        assert!(has(&mut a, &Hit::Hint(KeyCode::F(9), KeyModifiers::NONE)), "and the hint is a button");
        assert!(a.menu_items().iter().any(|i| i.label == "Frobnicate now" && i.key == "F9"));
        key(&mut a, KeyCode::F(1));
        assert!(screen(&mut a, W, H).contains("Frobnicate now"), "menu");
        key(&mut a, KeyCode::Esc);
        key(&mut a, KeyCode::Char('?'));
        assert!(screen(&mut a, W, H).contains("frobnicates the frob"), "help overlay");
        // every view and focus: each hint and menu entry comes from a table row
        key(&mut a, KeyCode::Esc);
        for v in [View::Playground, View::Arena, View::Chat, View::Eval] {
            a.switch_view(v);
            a.focus = Focus::Normal;
            for h in ui::hints(&a) {
                assert!(a.keymap.iter().any(|r| r.keys == h.keys), "{v:?}: hint {} has no table row", h.keys);
            }
            for i in a.menu_items().iter().skip(1) {
                assert!(a.keymap.iter().any(|r| r.keys == i.key), "{v:?}: menu entry {} has no table row", i.label);
            }
        }
        // the view keys
        for (c, v) in [('2', View::Arena), ('3', View::Chat), ('4', View::Eval), ('1', View::Playground)] {
            a.focus = Focus::Normal;
            key(&mut a, KeyCode::Char(c));
            assert_eq!(a.view, v);
        }
    }

    fn fake_result(id: &str, variant: &str, ce: f64, val_ce: f64, n64: f64) -> VariantResult {
        VariantResult {
            model_id: id.into(),
            display_name: id.into(),
            family: "test".into(),
            variant: variant.into(),
            quant: variant.into(),
            top_k: None,
            n64_tps: Some(n64),
            rdram_mb: Some(4.8),
            val_ce: Some(val_ce),
            params: 1,
            tokens_scored: 10,
            ce,
            ppl: ce.exp(),
            relu2_active_pct: Some(10.0),
            relu2_active_pct_by_layer: vec![Some(9.0), Some(11.0)],
            block_active_pct: None,
            expert_load: Some(vec![3, 5, 2, 6]),
            expert_load_by_layer: None,
            expert_share_min: Some(0.1),
            expert_share_max: Some(0.4),
            mac_tps: 1000.0,
            seconds: 0.1,
            prompts: Vec::new(),
        }
    }

    #[test]
    fn eval_table_sorts_by_header_click_and_key_and_shows_val_ce() {
        let mut a = app();
        key(&mut a, KeyCode::Char('e'));
        a.eval.results = vec![fake_result("m-b", "N64-QAT", 5.2, 3.11, 28.0), fake_result("m-a", "N64-QAT", 5.0, 3.12, 42.0), fake_result("m-c", "FP32", 6.9, 3.10, 30.0)];
        let rows_top_down = |a: &mut App| -> Vec<usize> {
            let _ = screen(a, W, H);
            let mut rows: Vec<(u16, usize)> = a.regions.borrow().hits.iter().filter_map(|(r, h)| if let Hit::EvalRow(i) = h { Some((r.y, *i)) } else { None }).collect();
            rows.sort();
            rows.into_iter().map(|(_, i)| i).collect()
        };
        assert_eq!(rows_top_down(&mut a), vec![0, 1, 2], "run order");
        let text = screen(&mut a, W, H);
        assert!(text.contains("val CE") && text.contains("3.1200"), "the training val CE sits beside the suite's CE");
        // a MoE result shows expert load and per-layer ReLU² together
        assert!(text.contains("expert load") && text.contains("ReLU² active neurons by layer"));
        click(&mut a, &Hit::EvalHeader(EvalCol::Ce));
        assert_eq!(a.eval_sort, Some((EvalCol::Ce, false)));
        assert_eq!(rows_top_down(&mut a), vec![1, 0, 2], "ascending CE");
        assert!(screen(&mut a, W, H).contains("CE▲"));
        click(&mut a, &Hit::EvalHeader(EvalCol::Ce));
        assert_eq!(rows_top_down(&mut a), vec![2, 0, 1], "descending CE");
        click(&mut a, &Hit::EvalHeader(EvalCol::Ce));
        assert_eq!((a.eval_sort, rows_top_down(&mut a)), (None, vec![0, 1, 2]));
        click(&mut a, &Hit::EvalHeader(EvalCol::N64));
        assert_eq!(rows_top_down(&mut a), vec![0, 2, 1]);
        // the selection keeps its row and moves through the table as shown
        a.eval.sel = 0;
        key(&mut a, KeyCode::Down);
        assert_eq!(a.eval.sel, 2);
        key(&mut a, KeyCode::Down);
        assert_eq!(a.eval.sel, 1);
        // by key: o walks the columns, O reverses
        a.eval_sort = None;
        key(&mut a, KeyCode::Char('o'));
        assert_eq!(a.eval_sort, Some((EvalCol::Model, false)));
        assert_eq!(rows_top_down(&mut a), vec![1, 0, 2]);
        key(&mut a, KeyCode::Char('O'));
        assert_eq!(rows_top_down(&mut a), vec![2, 0, 1]);
    }

    #[test]
    fn sidebar_sections_fold_and_session_moves_to_the_top() {
        let mut a = chat_app();
        key(&mut a, KeyCode::Tab);
        assert_eq!(a.focus, Focus::Side);
        let fields = |a: &mut App| -> Vec<Option<Field>> { super::chat_view::side_rows(a).into_iter().map(|r| r.field).collect() };
        let all = fields(&mut a);
        assert!(all.contains(&Some(Field::AddMem)) && all.contains(&Some(Field::Aff)));
        // fold the identity section: its rows go, the header stays and says how many
        assert!(a.chat_select(&Field::Section(0)));
        key(&mut a, KeyCode::Enter);
        assert!(a.chat.collapsed[0]);
        let folded = fields(&mut a);
        assert!(!folded.contains(&Some(Field::Aff)) && !folded.contains(&Some(Field::Name)));
        assert!(folded.len() < all.len());
        let rows = super::chat_view::side_rows(&mut a);
        assert!(rows[0].label.starts_with('▸') && rows[0].label.contains('('), "{}", rows[0].label);
        // the selection steps over what is hidden: straight to the next section
        assert_eq!(a.chat.side_sel, 0);
        key(&mut a, KeyCode::Down);
        assert_eq!(rows[a.chat.side_sel].field, Some(Field::Section(1)));
        assert!(!screen(&mut a, W, H).contains("affinity"));
        // → unfolds, ← folds, a click on the selected header toggles
        a.chat.side_sel = 0;
        key(&mut a, KeyCode::Right);
        assert!(!a.chat.collapsed[0] && fields(&mut a).contains(&Some(Field::Aff)));
        key(&mut a, KeyCode::Left);
        assert!(a.chat.collapsed[0]);
        std::thread::sleep(Duration::from_millis(450));
        click(&mut a, &Hit::SideRow(0));
        assert!(!a.chat.collapsed[0], "a click on the selected header unfolds it");
        // s: the SESSION settings come first
        assert_eq!(fields(&mut a)[0], Some(Field::Section(0)));
        key(&mut a, KeyCode::Char('s'));
        let top = super::chat_view::side_rows(&mut a);
        assert_eq!(top[0].field, Some(Field::Section(super::chat_view::SEC_SESSION)));
        assert!(top[0].label.contains("1 SESSION"), "{}", top[0].label);
        assert_eq!(top[1].field, Some(Field::CtxCap));
        key(&mut a, KeyCode::Char('s'));
        assert_eq!(fields(&mut a)[0], Some(Field::Section(0)));
    }

    /// Nothing is drawn while nothing changes; a stream still animates.
    #[test]
    fn redraws_only_when_something_changed() {
        let mut a = app();
        a.max_tokens = 64;
        let frames = |a: &mut App, loops: usize| -> usize {
            let mut n = 0;
            for _ in 0..loops {
                a.drain();
                a.tick();
                if a.needs_draw() {
                    n += 1;
                    let _ = screen(a, W, H);
                }
                std::thread::sleep(Duration::from_millis(2));
            }
            n
        };
        assert_eq!(frames(&mut a, 40), 1, "one frame at start, then idle");
        assert_eq!(frames(&mut a, 40), 0, "an idle screen is not redrawn");
        // an event asks for exactly one frame
        key(&mut a, KeyCode::Down);
        assert_eq!(frames(&mut a, 20), 1);
        mouse(&mut a, MouseEventKind::ScrollUp, 5, 5);
        assert_eq!(frames(&mut a, 20), 1);
        // a stream animates: many frames while it runs, then idle again
        a.n64_pace = true;
        key(&mut a, KeyCode::Enter);
        let mut during = 0;
        let t0 = Instant::now();
        while a.busy() && t0.elapsed() < Duration::from_secs(60) {
            during += frames(&mut a, 5);
            if during > 30 {
                break;
            }
        }
        assert!(during > 10, "only {during} frames while streaming");
        key(&mut a, KeyCode::Esc);
        let _ = frames(&mut a, 20);
        assert_eq!(frames(&mut a, 40), 0, "idle again after the run");
    }

    #[test]
    fn scrollbars_show_when_needed_and_drag() {
        let mut a = app();
        let bar = |a: &mut App| -> Option<(u16, u16, u16, usize)> {
            let _ = screen(a, W, H);
            a.regions.borrow().hits.iter().find_map(|(r, h)| match h {
                Hit::Scrollbar { target: Scroll::Pane(0, _), top, len, max } => Some((r.x, *top, *len, *max)),
                _ => None,
            })
        };
        assert!(bar(&mut a).is_none(), "nothing to scroll: no scrollbar");
        fill_pane(&mut a, 0);
        let (x, top, len, max) = bar(&mut a).expect("a long output gets a scrollbar");
        assert!(max > 100 && len > 5);
        // a click on the track jumps there; dragging follows the pointer
        mouse(&mut a, MouseEventKind::Down(MouseButton::Left), x, top);
        assert_eq!(a.panes[0].scroll_back, max, "top of the track is the start of the output");
        mouse(&mut a, MouseEventKind::Drag(MouseButton::Left), x, top + len / 2);
        let mid = a.panes[0].scroll_back;
        assert!(mid > max / 4 && mid < 3 * max / 4, "{mid} of {max}");
        mouse(&mut a, MouseEventKind::Drag(MouseButton::Left), x + 20, top + len + 3);
        assert_eq!(a.panes[0].scroll_back, 0, "dragged past the end: the latest output");
        mouse(&mut a, MouseEventKind::Up(MouseButton::Left), x, top);
        mouse(&mut a, MouseEventKind::Drag(MouseButton::Left), x, top);
        assert_eq!(a.panes[0].scroll_back, 0, "no drag after the button is released");
        // a list that scrolls by selection: the model list
        let proto = a.entries[0].clone();
        a.entries = (0..60)
            .map(|i| {
                let mut e = proto.clone();
                e.id = format!("m{i}");
                e
            })
            .collect();
        a.sel = 0;
        let _ = screen(&mut a, W, H);
        let (r, top, len) = a.regions.borrow().hits.iter().find_map(|(r, h)| match h {
            Hit::Scrollbar { target: Scroll::Models, top, len, .. } => Some((*r, *top, *len)),
            _ => None,
        }).expect("model list scrollbar");
        mouse(&mut a, MouseEventKind::Down(MouseButton::Left), r.x, top + len - 1);
        assert_eq!(a.sel, 59, "the end of the track selects the last model");
        mouse(&mut a, MouseEventKind::Up(MouseButton::Left), r.x, top);
        assert!(has(&mut a, &Hit::Model(59)));
    }

    #[test]
    fn model_context_menu_and_compact_browser() {
        let mut a = app();
        let ids = runnable_ids(&a);
        let i = a.entries.iter().position(|e| e.id == ids[ids.len() - 1]).unwrap();
        right_click(&mut a, &Hit::Model(i));
        assert!(a.ctx_menu.is_some() && a.sel == i);
        let text = screen(&mut a, W, H);
        assert!(text.contains("Run here") && text.contains("Add to arena") && text.contains("Open in chat") && text.contains("Show config"));
        // show config
        click(&mut a, &Hit::CtxItem(3));
        assert!(a.ctx_menu.is_none() && a.config_view.is_some());
        let text = screen(&mut a, W, H);
        assert!(text.contains("CONFIG") && text.contains("\"n_layers\"") && text.contains(&ids[ids.len() - 1]), "{text}");
        key(&mut a, KeyCode::Esc);
        assert!(a.config_view.is_none());
        // from the keyboard: Space, arrows, Enter
        key(&mut a, KeyCode::Char(' '));
        assert!(a.ctx_menu.is_some());
        key(&mut a, KeyCode::Down);
        key(&mut a, KeyCode::Enter);
        assert_eq!(a.view, View::Arena);
        assert_eq!(a.arena.last().map(|s| s.model.clone()), Some(ids[ids.len() - 1].clone()), "added to the arena");
        // open in chat
        key(&mut a, KeyCode::Char(' '));
        click(&mut a, &Hit::CtxItem(2));
        assert_eq!((a.view, a.focus), (View::Chat, Focus::Prompt));
        // a click outside closes it; run here runs
        a.switch_view(View::Playground);
        a.max_tokens = 8;
        key(&mut a, KeyCode::Char(' '));
        let _ = screen(&mut a, W, H);
        mouse(&mut a, MouseEventKind::Down(MouseButton::Left), W - 3, H - 8);
        assert!(a.ctx_menu.is_none() && !a.running());
        right_click(&mut a, &Hit::Model(i));
        click(&mut a, &Hit::CtxItem(0));
        assert!(a.running());
        wait(&mut a);
        assert_eq!(a.panes[0].model_id, ids[ids.len() - 1]);

        // the browser: full names when there is room, one line per model when there is not
        let mut a = app();
        let long = a.entries.iter().map(|e| e.display_name.clone()).max_by_key(|n| n.len()).unwrap();
        let text = screen(&mut a, W, H);
        let tail: String = long.chars().rev().take(6).collect::<String>().chars().rev().collect();
        assert!(text.contains(&tail), "the longest name is shown in full when rows are free: …{tail}");
        let proto = a.entries[0].clone();
        a.entries = (0..40)
            .map(|i| {
                let mut e = proto.clone();
                e.id = format!("m{i}");
                e
            })
            .collect();
        let rows = count_hits(&mut a, |h| matches!(h, Hit::Model(_)));
        let roomy = count_hits(&mut app(), |h| matches!(h, Hit::Model(_)));
        assert!(rows > 20 && rows > roomy, "{rows} models on screen in the compact list");
    }

    /// The N64-paced reveal runs per slot, at each slot's own speed, for any number of slots,
    /// and the screen keeps animating after the worker is done until every pane has caught up.
    #[test]
    fn arena_paces_every_slot_at_its_own_n64_speed() {
        let mut a = app();
        let ids = runnable_ids(&a);
        a.max_tokens = 12;
        a.mem_exit_ok = true;
        a.n64_pace = true;
        key(&mut a, KeyCode::Tab);
        a.arena = (0..3).map(|i| Slot::auto(&ids[i % ids.len()])).collect();
        key(&mut a, KeyCode::Enter);
        assert!(a.running());
        let t0 = Instant::now();
        let mut done_at: [Option<f64>; 3] = [None; 3];
        let (mut frames, mut frames_after_job) = (0, 0);
        while a.busy() {
            a.drain();
            a.tick();
            if a.needs_draw() {
                frames += 1;
                if !a.running() {
                    frames_after_job += 1;
                }
                let _ = screen(&mut a, W, H);
            }
            for i in 0..3 {
                if done_at[i].is_none() && a.panes[i].done.is_some() && !a.panes[i].pending() {
                    done_at[i] = Some(t0.elapsed().as_secs_f64());
                }
            }
            std::thread::sleep(Duration::from_millis(2));
            assert!(t0.elapsed() < Duration::from_secs(120), "the paced reveal did not finish");
        }
        assert!(frames > 10 && frames_after_job > 3, "{frames} frames, {frames_after_job} after the worker finished");
        for i in 0..3 {
            let p = &a.panes[i];
            assert!(p.active && p.gen_count() > 0 && !p.pending(), "pane {i} fully revealed");
            let tps = p.n64_tps.expect("measured N64 speed");
            let floor = (p.gen_count() as f64 - 1.0) / tps * 0.6;
            let took = done_at[i].unwrap_or_else(|| t0.elapsed().as_secs_f64());
            assert!(took >= floor, "pane {i}: {} tokens at {tps} tok/s shown in {took:.3}s (< {floor:.3}s)", p.gen_count());
        }
        assert!(!a.needs_draw(), "idle once every pane has caught up");
    }

    /// Footers keep their most important parts when the pane is narrow.
    #[test]
    fn footers_drop_the_least_important_first() {
        let st = ratatui::style::Style::default();
        let seg = |p: u8, t: &str| (p, vec![ratatui::text::Span::styled(t.to_string(), st)]);
        let text = |spans: Vec<ratatui::text::Span>| spans.iter().map(|s| s.content.as_ref()).collect::<String>();
        let segs = || vec![seg(0, "speed"), seg(3, " n64"), seg(1, " count"), seg(5, " prompt-timing"), seg(2, " stop")];
        assert_eq!(text(ui::fit_segments(segs(), 80)), "speed n64 count prompt-timing stop");
        assert_eq!(text(ui::fit_segments(segs(), 20)), "speed n64 count stop");
        assert_eq!(text(ui::fit_segments(segs(), 16)), "speed count stop");
        assert_eq!(text(ui::fit_segments(segs(), 5)), "speed");
        // on a real pane: the speed and the count survive a narrow arena pane
        let mut a = app();
        a.max_tokens = 16;
        a.mem_exit_ok = true;
        key(&mut a, KeyCode::Tab);
        key(&mut a, KeyCode::Enter);
        wait(&mut a);
        let text = screen(&mut a, 100, 30);
        assert!(text.contains("tok/s Mac") && text.contains("16 tok"), "{text}");
    }

    // ---- flags -------------------------------------------------------------------------

    use super::flag_view::{Mark, R_CANCEL, R_CORRECTED, R_LABEL, R_LEDGER, R_SCOPE, R_TAGS};
    use lain_eval::flag::{self, Label, Ledger, Scope};

    fn flags(a: &App) -> Vec<flag::FlagRecord> {
        let loaded = Ledger::at(&a.flag.dir).load().unwrap();
        assert_eq!(loaded.skipped, 0);
        loaded.records
    }

    fn fkey(a: &mut App, n: u8) {
        key(a, KeyCode::F(n));
    }

    /// The ledger of a test app is under the system temp dir, never under the models root.
    fn assert_ledger_is_temp(a: &App) {
        assert!(a.flag.dir.starts_with(std::env::temp_dir()), "{}", a.flag.dir.display());
        assert!(!a.flag.dir.starts_with(&a.root), "{}", a.flag.dir.display());
    }

    #[test]
    fn flag_keys_and_the_click_marker_write_records() {
        let mut a = chat_app();
        assert_ledger_is_temp(&a);
        // nothing to flag yet: no record, no directory
        fkey(&mut a, 5);
        assert!(!a.flag.dir.exists() && a.flag.count == 0, "{}", a.status);
        say(&mut a, "hello there");
        let seed = a.chat.turn_seed;

        // F5 in the message box: the last reply, good
        assert_eq!(a.focus, Focus::Prompt);
        fkey(&mut a, 5);
        let recs = flags(&a);
        assert_eq!(recs.len(), 1, "{}", a.status);
        let r = &recs[0];
        assert_eq!((r.kind.as_str(), r.scope, r.verdict.label, r.source.as_str()), ("chat", Some(Scope::Reply), Label::Good, "tui"));
        let t = &r.turns[0];
        assert_eq!((t.index, t.user.as_str(), t.stats.seed), (0, "hello there", seed));
        assert_eq!(t.raw, a.chat.conv.turns[0].raw);
        assert!(!t.tokens.is_empty() && t.tokens.len() == t.stats.generated);
        assert_eq!(a.tok.encode(&t.prompt, true, false), t.prompt_ids);
        let run = t.run.as_ref().expect("run settings");
        assert_eq!(run.model_id, a.selected().unwrap().id);
        assert_eq!((run.quant.as_str(), run.temperature, run.top_p), (a.quant().label(), a.temperature, a.top_p));
        assert_eq!(run.weights_sha256.as_ref().map(|h| h.len()), Some(64), "the weights hash is filled in when flagging");
        assert_eq!(run.tokenizer_sha256.as_ref().map(|h| h.len()), Some(64));
        assert!(t.memory_before.is_some() && t.memory_after.is_some() && t.reward.is_some());
        assert_eq!(a.flag.count, 1);
        let s = screen(&mut a, W, H);
        assert!(s.contains("[+] [-]") && s.contains("flagged good"), "{s}");
        assert!(chat_view::side_rows(&mut a).iter().any(|r| r.value == "flags 1 in the ledger · here 1 good, 0 bad"));
        assert!(a.status.contains("flagged good (reply, 1 turn)") && a.status.contains("flags.jsonl"), "{}", a.status);

        // in the message box g and b are text; in key mode b flags the last reply bad
        type_text(&mut a, "gb");
        assert_eq!((a.chat.input.text.as_str(), flags(&a).len()), ("gb", 1));
        ctrl(&mut a, 'u');
        key(&mut a, KeyCode::Esc);
        assert_eq!(a.focus, Focus::Normal);
        key(&mut a, KeyCode::Char('b'));
        let recs = flags(&a);
        assert_eq!((recs.len(), recs[1].verdict.label), (2, Label::Bad));
        assert_eq!(a.flag.marks.get(&super::flag_view::turn_key(&a.chat.conv.turns[0])), Some(&Mark::Bad));
        assert!(screen(&mut a, W, H).contains("flagged bad"));
        fkey(&mut a, 6);
        assert_eq!(flags(&a).len(), 3, "F6 works in key mode too");

        // a second turn; the marker on the first turn's stats line flags that turn
        key(&mut a, KeyCode::Char('i'));
        say(&mut a, "and again");
        assert_eq!(a.chat.conv.turns.len(), 2);
        click(&mut a, &Hit::FlagTurn { turn: 0, good: true });
        let recs = flags(&a);
        assert_eq!(recs.len(), 4, "{}", a.status);
        assert_eq!((recs[3].turns[0].index, recs[3].verdict.label, recs[3].turns.len()), (0, Label::Good, 1));
        click(&mut a, &Hit::FlagTurn { turn: 1, good: false });
        let recs = flags(&a);
        assert_eq!((recs.len(), recs[4].turns[0].index, recs[4].verdict.label), (5, 1, Label::Bad));
        assert_eq!(recs[4].turns[0].user, "and again");
        assert!(chat_view::side_rows(&mut a).iter().any(|r| r.value == "flags 5 in the ledger · here 1 good, 1 bad"));

        // a reply in flight cannot be flagged
        if open_turn(&mut a, false) {
            fkey(&mut a, 5);
            assert_eq!(flags(&a).len(), 5, "{}", a.status);
            a.chat_stop();
        }
        // the menu lists the actions, and they come from the key table
        let items = a.menu_items();
        for label in ["Flag last reply good", "Flag last reply bad", "Flag… (scope, tags, note, correction)", "Export flags (training files)"] {
            assert!(items.iter().any(|i| i.label == label), "menu entry {label}");
        }
        assert!(a.help_rows().iter().any(|(k, h)| *k == "F7" && h.contains("flag dialog")));
        let _ = std::fs::remove_dir_all(&a.flag.dir);
    }

    /// A chat whose context is too small for its log: scripted turns, then a generated one.
    fn long_chat_app() -> App {
        let mut a = chat_app();
        a.chat.conv.cfg.ctx_cap = 192;
        a.chat.conv.cfg.kv_mode = KvMode::Prefix;
        let tok = a.tok.clone();
        for i in 0..9 {
            a.chat.conv.scripted_turn(&tok, &format!("uniq{i:02}q is the topic"), &format!("<mood:idle>reply {i}, with a few more words in it.")).unwrap();
        }
        say(&mut a, "uniq09q is the topic");
        assert_eq!(a.chat.conv.turns.len(), 10);
        a
    }

    #[test]
    fn flag_dialog_scopes_tags_correction_and_ledger() {
        let mut a = long_chat_app();
        assert_ledger_is_temp(&a);
        let fed = a.tok.decode(&a.chat.conv.turns[9].capture.prompt_ids);
        let in_prompt: Vec<usize> = (0..10).filter(|&i| fed.contains(&format!("uniq{i:02}q"))).collect();
        assert!(in_prompt.len() >= 2 && in_prompt.len() < 10, "{in_prompt:?}");

        // F7 opens the dialog on the last reply; keys do not reach the message box
        fkey(&mut a, 7);
        assert!(a.flag.dialog.is_some());
        let s = screen(&mut a, W, H);
        assert!(s.contains(" FLAG ") && s.contains("scope") && s.contains("[ Save flag ]") && s.contains(&a.flag.dir.display().to_string()[..20]), "{s}");
        // window scope, good, saved with Ctrl-S
        key(&mut a, KeyCode::Right);
        assert_eq!(a.flag.dialog.as_ref().unwrap().scope, Scope::Window);
        key(&mut a, KeyCode::Char('g'));
        ctrl(&mut a, 's');
        assert!(a.flag.dialog.is_none(), "{}", a.status);
        let recs = flags(&a);
        assert_eq!((recs.len(), recs[0].scope, recs[0].verdict.label), (1, Some(Scope::Window), Label::Good));
        assert_eq!(recs[0].turns.iter().map(|t| t.index).collect::<Vec<_>>(), in_prompt, "the window is what the last prompt held");
        assert!(recs[0].system_turn.as_deref().unwrap_or("").contains("[U:"));
        assert!(a.chat.input.text.is_empty());

        // conversation scope with tags and a note, typed in the dialog, saved from the row
        key(&mut a, KeyCode::Esc);
        key(&mut a, KeyCode::Char('f'));
        assert!(a.flag.dialog.is_some(), "f opens the dialog in key mode");
        key(&mut a, KeyCode::Char('c'));
        for _ in 0..R_TAGS {
            key(&mut a, KeyCode::Down);
        }
        key(&mut a, KeyCode::Enter);
        type_text(&mut a, "off_voice, loop");
        key(&mut a, KeyCode::Down);
        key(&mut a, KeyCode::Enter);
        type_text(&mut a, "drifts after turn 4");
        key(&mut a, KeyCode::Enter);
        key(&mut a, KeyCode::Right); // the rating row is next: not selected, so nothing changes
        for _ in 0..4 {
            key(&mut a, KeyCode::Down);
        }
        assert!(screen(&mut a, W, H).contains("▸ [ Save flag ]"));
        key(&mut a, KeyCode::Enter);
        assert!(a.flag.dialog.is_none(), "{}", a.status);
        let recs = flags(&a);
        let r = &recs[1];
        assert_eq!((r.scope, r.verdict.label, r.turns.len()), (Some(Scope::Conversation), Label::Bad, 10));
        assert_eq!(r.verdict.tags, vec!["off_voice".to_string(), "loop".to_string()]);
        assert_eq!(r.verdict.note.as_deref(), Some("drifts after turn 4"));
        assert!(r.session.is_some());
        assert_eq!(r.turns.iter().filter(|t| t.in_context).map(|t| t.index).collect::<Vec<_>>(), in_prompt);
        assert!(screen(&mut a, W, H).contains("flagged bad"));

        // by mouse: the scope row cycles, the turn row steps back, a corrected reply is typed
        fkey(&mut a, 7);
        click(&mut a, &Hit::FlagRow(R_SCOPE));
        assert_eq!(a.flag.dialog.as_ref().unwrap().scope, Scope::Window);
        right_click(&mut a, &Hit::FlagRow(R_SCOPE));
        assert_eq!(a.flag.dialog.as_ref().unwrap().scope, Scope::Reply);
        click(&mut a, &Hit::FlagRow(R_LABEL));
        click(&mut a, &Hit::FlagRow(R_LABEL));
        assert_eq!(a.flag.dialog.as_ref().unwrap().label, Label::Bad);
        click(&mut a, &Hit::FlagRow(R_CORRECTED));
        type_text(&mut a, "<mood:idle>the wired, mostly.");
        ctrl(&mut a, 's');
        let recs = flags(&a);
        let r = &recs[2];
        assert_eq!((r.scope, r.turns.len(), r.turns[0].index), (Some(Scope::Reply), 1, 9));
        assert_eq!(r.verdict.corrected_reply.as_deref(), Some("<mood:idle>the wired, mostly."));
        let d = flag::export::derive(&recs[2..], None);
        assert_eq!(d.pairs.len(), 1);
        assert_eq!((d.pairs[0].chosen.as_str(), d.pairs[0].source.as_str()), ("<mood:idle>the wired, mostly.<|end|>", "correction"));
        assert_eq!(d.pairs[0].rejected, format!("{}<|end|>", a.chat.conv.turns[9].raw));

        // the ledger can be moved (to another temp dir); Cancel and a click outside close
        let first = a.flag.dir.clone();
        let other = std::env::temp_dir().join(format!("lain-eval-tui-flags-moved-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&other);
        fkey(&mut a, 7);
        click(&mut a, &Hit::FlagRow(R_LEDGER));
        ctrl(&mut a, 'u');
        type_text(&mut a, &other.display().to_string());
        key(&mut a, KeyCode::Enter);
        assert_eq!((a.flag.dir.clone(), a.flag.count), (other.clone(), 0));
        click(&mut a, &Hit::FlagRow(R_CANCEL));
        assert!(a.flag.dialog.is_none());
        fkey(&mut a, 5);
        assert_eq!((flags(&a).len(), Ledger::at(&first).count()), (1, 3), "the next flag goes to the new ledger");
        assert!(chat_view::side_rows(&mut a).iter().any(|r| r.field == Some(Field::FlagLedger) && r.value == other.display().to_string()));
        fkey(&mut a, 7);
        click(&mut a, &Hit::Backdrop(super::mouse::Overlay::Flag));
        assert!(a.flag.dialog.is_none());

        // F8 exports next to the ledger
        fkey(&mut a, 8);
        assert!(a.status.starts_with("exported "), "{}", a.status);
        assert!(other.join("export").join("sft.jsonl").is_file() && other.join("export").join("export.json").is_file());
        let _ = std::fs::remove_dir_all(&first);
        let _ = std::fs::remove_dir_all(&other);
    }

    #[test]
    fn ctrl_y_offers_the_replaced_reply_as_a_pair() {
        let mut a = chat_app();
        say(&mut a, "who are you?");
        let original = a.chat.conv.turns[0].raw.clone();
        assert!(!original.trim().is_empty());
        type_text(&mut a, "<mood:idle>lain. ...just lain.");
        ctrl(&mut a, 'y');
        // offered, not written
        assert!(a.flag.offer.is_some() && a.flag_offer_live());
        assert!(!a.flag.dir.exists(), "nothing is written until F3");
        assert!(a.status.contains("F3 records the pair"), "{}", a.status);
        assert!(screen(&mut a, W, H).contains("[F3 record pair]"));
        // the offer is a button
        click(&mut a, &Hit::Hint(KeyCode::F(3), KeyModifiers::NONE));
        let recs = flags(&a);
        assert_eq!(recs.len(), 1, "{}", a.status);
        let r = &recs[0];
        assert_eq!((r.verdict.label, r.scope, r.turns.len()), (Label::Bad, Some(Scope::Reply), 1));
        assert_eq!(r.turns[0].raw, original, "the record holds the reply that was replaced");
        assert!(!r.turns[0].tokens.is_empty(), "with its tokens");
        assert_eq!(r.verdict.corrected_reply.as_deref(), Some("<mood:idle>lain. ...just lain."));
        let d = flag::export::derive(&recs, None);
        assert_eq!(d.pairs.len(), 1);
        assert_eq!(d.pairs[0].rejected, format!("{original}<|end|>"));
        assert_eq!(d.pairs[0].chosen, "<mood:idle>lain. ...just lain.<|end|>");
        assert!(a.flag.offer.is_none());
        let s = screen(&mut a, W, H);
        assert!(s.contains("pair recorded") && !s.contains("[F3 record pair]"), "{s}");
        fkey(&mut a, 3);
        assert_eq!(flags(&a).len(), 1, "one offer, one record");

        // an offer that is not taken goes away with the turn it was about
        type_text(&mut a, "<mood:smile>lain.");
        ctrl(&mut a, 'y');
        assert!(a.flag_offer_live());
        say(&mut a, "ok");
        assert!(!a.flag_offer_live());
        fkey(&mut a, 3);
        assert_eq!(flags(&a).len(), 1, "{}", a.status);
        // replacing a reply with the same text offers nothing
        let same = a.chat.conv.turns[1].raw.clone();
        a.chat.input.set(&same);
        ctrl(&mut a, 'y');
        assert!(a.flag.offer.is_none());
        let _ = std::fs::remove_dir_all(&a.flag.dir);
    }

    #[test]
    fn playground_generation_flags_good_and_bad() {
        let mut a = app();
        assert_ledger_is_temp(&a);
        a.max_tokens = 12;
        key(&mut a, KeyCode::Char('g'));
        assert!(!a.flag.dir.exists(), "nothing generated, nothing flagged: {}", a.status);
        key(&mut a, KeyCode::Enter);
        wait(&mut a);
        key(&mut a, KeyCode::Char('g'));
        let recs = flags(&a);
        assert_eq!(recs.len(), 1, "{}", a.status);
        let g = recs[0].generation.as_ref().expect("a generation");
        assert_eq!((recs[0].kind.as_str(), recs[0].verdict.label, recs[0].source.as_str()), ("generation", Label::Good, "tui"));
        assert_eq!((g.seed, g.max_new, g.temperature, g.top_p), (a.seed, 12, a.temperature, a.top_p));
        assert_eq!(g.prompt, a.input.text);
        assert_eq!(g.prompt_ids, a.panes[0].prompt);
        assert_eq!(g.model.id, a.panes[0].model_id);
        assert_eq!(g.model.weights_sha256.as_ref().map(|h| h.len()), Some(64));
        assert!(!g.tokens.is_empty() && g.tokens.len() <= 12 && g.stop.is_some() && g.reward.is_some());
        assert_eq!(g.quant, a.quant().label());
        assert!(screen(&mut a, W, H).contains("flagged good"));
        // the marker under the output, and F6
        click(&mut a, &Hit::FlagPane { pane: 0, good: false });
        fkey(&mut a, 6);
        let recs = flags(&a);
        assert_eq!(recs.iter().map(|r| r.verdict.label).collect::<Vec<_>>(), vec![Label::Good, Label::Bad, Label::Bad]);
        assert_eq!(recs[1].generation.as_ref().unwrap().output, g.output);
        let _ = std::fs::remove_dir_all(&a.flag.dir);
    }

    #[test]
    fn arena_winner_pick_writes_one_preference_per_loser() {
        let mut a = app();
        assert_ledger_is_temp(&a);
        let ids = runnable_ids(&a);
        a.max_tokens = 12;
        a.mem_exit_ok = true;
        key(&mut a, KeyCode::Tab);
        key(&mut a, KeyCode::Char('w'));
        assert!(!a.flag.dir.exists(), "no run, no winner: {}", a.status);
        let m = |i: usize| ids[i % ids.len()].clone();
        a.arena = vec![Slot { model: m(0), quant: Some(QuantMode::N64), k: None }, Slot { model: m(0), quant: Some(QuantMode::FP32), k: None }, Slot::auto(&m(1))];
        key(&mut a, KeyCode::Enter);
        wait(&mut a);
        // the focused slot wins by key
        a.arena_focus = 1;
        key(&mut a, KeyCode::Char('w'));
        let recs = flags(&a);
        assert_eq!(recs.len(), 1, "{}", a.status);
        let ar = recs[0].arena.as_ref().expect("an arena record");
        assert_eq!((recs[0].kind.as_str(), ar.winner, ar.slots.len()), ("arena", 1, 3));
        assert_eq!(ar.preferences.iter().map(|p| (p.chosen, p.rejected)).collect::<Vec<_>>(), vec![(1, 0), (1, 2)], "one preference per loser");
        for (i, s) in ar.slots.iter().enumerate() {
            assert_eq!((s.seed, s.prompt.as_str(), s.max_new), (a.seed, a.input.text.as_str(), 12), "slot {i}");
            assert!(!s.tokens.is_empty() && s.reward.is_some() && s.model.weights_sha256.is_some(), "slot {i}");
        }
        assert_eq!((ar.slots[0].quant.as_str(), ar.slots[1].quant.as_str()), ("N64-QAT", "FP32"));
        assert_eq!(ar.slots[2].model.id, m(1));
        assert!(screen(&mut a, W, H).contains("[win] winner"));
        // by the marker on another pane, and by F5 on the focused one
        click(&mut a, &Hit::ArenaWin(2));
        fkey(&mut a, 5);
        let recs = flags(&a);
        assert_eq!(recs.iter().map(|r| r.arena.as_ref().unwrap().winner).collect::<Vec<_>>(), vec![1, 2, 2]);
        assert_eq!(recs[1].arena.as_ref().unwrap().preferences.len(), 2);
        // exported: a pair for each loser whose output differs from the winner's
        let d = flag::export::derive(&recs[..1], None);
        let distinct = [0usize, 2].iter().filter(|&&i| ar.slots[i].output != ar.slots[1].output).map(|&i| ar.slots[i].output.clone()).collect::<std::collections::BTreeSet<_>>().len();
        assert_eq!(d.pairs.len(), distinct);
        assert!(d.pairs.iter().all(|p| p.source == "arena" && p.chosen.starts_with(&ar.slots[1].output)));
        let _ = std::fs::remove_dir_all(&a.flag.dir);
    }

    // ---- lab view ----------------------------------------------------------------------
    //
    // Everything below runs on the hermetic root (`tests/fixtures/root_tiny`) over a fixed
    // memory probe, and writes only under the system temp dir.

    use super::lab_form::{self, Form, Kind};
    use super::lab_render::{self, Widget};
    use super::mouse::LabHit;
    use lain_eval::ops::{self, JobCtl};
    use lain_eval::resources::{FixedProbe, GovernorConfig};
    use serde_json::{json, Value};

    const GIB: u64 = 1 << 30;
    const TEXT_A: &str = "The Wired is not merely a network of computers";
    const TEXT_B: &str = "Present day, present time. The girl sat in front";

    fn tiny_root() -> PathBuf {
        PathBuf::from(format!("{}/tests/fixtures/root_tiny", env!("CARGO_MANIFEST_DIR")))
    }

    fn lab_tmp(name: &str) -> PathBuf {
        static N: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
        let d = std::env::temp_dir().join(format!("lain-eval-tui-lab-{}-{name}-{}", std::process::id(), N.fetch_add(1, Ordering::Relaxed)));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        d
    }

    /// The app on the hermetic root over a fake machine with `available` bytes free: no
    /// headroom, no safety margin, every probe sample fresh (as `tests/ops_wave3.rs`).
    fn lab_app(available: u64) -> (Arc<FixedProbe>, App) {
        let probe = Arc::new(FixedProbe::machine(64 * GIB, available, 8));
        let cfg = GovernorConfig { headroom_bytes: Some(0), safety_factor: 1.0, worker_overhead_bytes: 0, probe_ttl_ms: 0, ..Default::default() };
        let ctx = Ctx::open_with(tiny_root(), Governor::new(probe.clone(), cfg, None)).unwrap();
        let mut a = App::with_ctx(ctx).unwrap();
        a.report_dir = lab_tmp("reports");
        key(&mut a, KeyCode::Char('5'));
        assert_eq!(a.view, View::Lab);
        (probe, a)
    }

    fn lab_wait(a: &mut App, what: &str, done: impl Fn(&mut App) -> bool) {
        let t0 = Instant::now();
        loop {
            pump(a);
            if done(a) {
                return;
            }
            std::thread::sleep(Duration::from_millis(2));
            assert!(t0.elapsed() < Duration::from_secs(180), "timed out: {what} (status: {})", a.status);
        }
    }

    /// Selects an op by typing its name into the browser, as a user would.
    fn lab_goto(a: &mut App, op: &str) {
        a.focus = Focus::Normal;
        while !a.lab.filter.is_empty() {
            key(a, KeyCode::Backspace);
        }
        type_text(a, op);
        let i = a.lab.visible().iter().position(|o| o.name == op).unwrap_or_else(|| panic!("{op} is not listed"));
        a.lab_select(i);
        assert_eq!(a.lab.form.op, op);
    }

    /// Sets a field of the form through the keyboard: select its row, Enter, type, Enter.
    fn lab_set(a: &mut App, field: &str, value: &str) {
        let row = a.lab.form.rows().iter().position(|r| a.lab.form.name(&r.path) == field).unwrap_or_else(|| panic!("no field {field}"));
        a.focus = Focus::LabForm;
        a.lab.form_sel = row;
        key(a, KeyCode::Enter);
        assert_eq!(a.focus, Focus::LabEdit, "{field} opens the edit box");
        ctrl(a, 'u');
        type_text(a, value);
        key(a, KeyCode::Enter);
        assert_eq!(a.focus, Focus::LabForm);
    }

    /// Types a model ID (or a directory) through the picker's last row.
    fn lab_pick_typed(a: &mut App, field: &str, value: &str) {
        let row = a.lab.form.rows().iter().position(|r| a.lab.form.name(&r.path) == field).unwrap_or_else(|| panic!("no field {field}"));
        a.focus = Focus::LabForm;
        a.lab.form_sel = row;
        key(a, KeyCode::Enter);
        assert!(a.lab.picker.is_some(), "{field} opens the model picker");
        key(a, KeyCode::End);
        key(a, KeyCode::Enter);
        assert_eq!(a.focus, Focus::LabEdit);
        type_text(a, value);
        key(a, KeyCode::Enter);
        assert!(a.lab.picker.is_none() && a.focus == Focus::LabForm);
    }

    fn lab_resources(a: &App, scope: &SessionScope) -> Value {
        ops::run_op(&a.ctx, "resources", json!({}), &JobCtl::new("test").in_session(scope)).unwrap()
    }

    /// A valid sample for every field the schema requires (`all`: for every field).
    fn fill(n: &mut lab_form::Node, all: bool, model: &str, dir: &str) {
        let want = n.required || all;
        if !want {
            return;
        }
        let bound = |k: &str| n.schema.get(k).and_then(|x| x.as_f64());
        match n.kind {
            Kind::Object => {
                for c in &mut n.children {
                    fill(c, all, model, dir);
                }
            }
            Kind::Array => {
                if n.children.is_empty() {
                    n.add_item();
                }
                for c in &mut n.children {
                    fill(c, all, model, dir);
                }
            }
            Kind::Str => n.text = "x".into(),
            Kind::Path => n.text = dir.into(),
            Kind::Model => n.text = model.into(),
            Kind::Models => n.picks = vec![model.to_string()],
            Kind::Int => n.text = format!("{}", (bound("minimum").unwrap_or(1.0).max(1.0)).min(bound("maximum").unwrap_or(f64::MAX)) as i64),
            Kind::Num => n.text = format!("{}", 0.5f64.max(bound("minimum").unwrap_or(0.5)).min(bound("maximum").unwrap_or(0.5).max(bound("minimum").unwrap_or(0.5)))),
            Kind::Bool => n.flag = true,
            Kind::Enum => n.sel = 0,
            Kind::Raw => {
                let t = lab_form::type_names(&n.schema);
                let has = |x: &str| t.iter().any(|y| y == x);
                n.text = if has("object") || t.is_empty() { "{}" } else if has("array") { "[]" } else if has("string") { "x" } else if has("boolean") { "true" } else { "1" }.into();
            }
        }
        n.set = true;
    }

    /// The fifth view: its key, its tab, its menu entry; the browser groups the ops and
    /// filters by typing; selecting an op shows its summary and schema; every hint and menu
    /// entry comes from the keymap table; every region stays inside the frame.
    #[test]
    fn lab_view_browses_filters_and_is_wired_through_keymap_and_mouse() {
        let (_p, mut a) = lab_app(32 * GIB);
        let text = screen(&mut a, W, H);
        for want in [" LAB ", " OPS ", " ARGUMENTS ", " RESULT ", " JOBS ", "OPERATIONS", "type to filter", "MEM enforce", "▶ RUN OP"] {
            assert!(text.contains(want), "missing {want:?}\n{text}");
        }
        // every op is listed, each under a group
        assert_eq!(a.lab.ops.len(), ops::OPS.len());
        assert!(a.lab.ops.iter().all(|o| lab::group_of(o.name) < lab::GROUPS.len()));
        assert_eq!(lab::GROUPS[lab::group_of("trace_lens")], "TRACE");
        assert_eq!(lab::GROUPS[lab::group_of("resources")], "MEMORY GOVERNOR");
        assert_eq!(lab::GROUPS[lab::group_of("an_op_added_later")], "OTHER TOOLS");
        // the adapter ops have a group of their own, between the tools and the governor
        for op in ["adapter_load", "adapters", "adapter_unload", "adapter_route"] {
            assert!(ops::find_op(op).is_some(), "{op} is registered");
            assert_eq!(lab::GROUPS[lab::group_of(op)], "ADAPTERS", "{op}");
        }
        assert_eq!(a.lab.ops.iter().filter(|o| lab::GROUPS[lab::group_of(o.name)] == "ADAPTERS").count(), 4);
        let groups: Vec<usize> = a.lab.ops.iter().map(|o| lab::group_of(o.name)).collect();
        assert!(groups.windows(2).all(|w| w[0] <= w[1]), "the browser lists the ops group by group");
        type_text(&mut a, "adapter");
        assert_eq!(a.lab.visible().iter().map(|o| o.name).collect::<Vec<_>>(), ["adapter_load", "adapters", "adapter_unload", "adapter_route"]);
        let text = screen(&mut a, W, H);
        assert!(text.contains("ADAPTERS") && !text.contains("OTHER TOOLS"), "the four are listed under their header\n{text}");
        for _ in 0.."adapter".len() {
            key(&mut a, KeyCode::Backspace);
        }
        assert!(a.lab.filter.is_empty());
        // typing filters; the selection follows; the summary and the schema are shown
        type_text(&mut a, "trace_l");
        assert_eq!(a.lab.visible().iter().map(|o| o.name).collect::<Vec<_>>(), ["trace_lens"]);
        assert_eq!(a.lab.form.op, "trace_lens");
        let text = screen(&mut a, W, H);
        assert!(text.contains("/trace_l") && text.contains("Logit lens") && text.contains("TRACE"), "{text}");
        click(&mut a, &Hit::Lab(LabHit::Section(1)));
        assert_eq!(a.focus, Focus::LabResult);
        let text = screen(&mut a, W, H);
        assert!(text.contains("properties") && text.contains("mem_guard"), "the schema tree\n{text}");
        // digits are view keys even while the browser filters; Esc clears the filter first
        a.focus = Focus::Normal;
        for (c, v) in [('2', View::Arena), ('3', View::Chat), ('4', View::Eval), ('1', View::Playground), ('5', View::Lab)] {
            a.focus = Focus::Normal;
            key(&mut a, KeyCode::Char(c));
            assert_eq!(a.view, v);
        }
        key(&mut a, KeyCode::Esc);
        assert!(a.lab.filter.is_empty() && a.view == View::Lab);
        // the sampling keys of the other views do nothing here
        let (qat, temp) = (a.qat, a.temperature);
        a.focus = Focus::LabResult;
        for c in ['q', 't', 'k', 'n', 'c', 'e', 'r'] {
            key(&mut a, KeyCode::Char(c));
        }
        assert_eq!((a.qat, a.temperature, a.view), (qat, temp, View::Lab));
        // mouse: ops, panes, the tab bar, the wheel
        let near = a.lab.sel - 2;
        click(&mut a, &Hit::Lab(LabHit::Op(near)));
        assert_eq!((a.lab.sel, a.focus), (near, Focus::Normal));
        let op = a.lab.form.op.clone();
        wheel_on(&mut a, &Hit::Lab(LabHit::Op(near)), false);
        assert_eq!(a.lab.sel, near + 1);
        assert_ne!(a.lab.form.op, op);
        click(&mut a, &Hit::Lab(LabHit::Pane(lab::JOBS)));
        assert_eq!(a.focus, Focus::LabJobs);
        key(&mut a, KeyCode::Tab);
        assert_eq!(a.focus, Focus::Normal);
        key(&mut a, KeyCode::Tab);
        assert_eq!(a.focus, Focus::LabForm);
        click(&mut a, &Hit::Tab(View::Playground));
        assert_eq!(a.view, View::Playground);
        assert!(a.menu_items().iter().any(|i| i.label == "Go to Lab (every op)"));
        click(&mut a, &Hit::Tab(View::Lab));
        assert_eq!(a.view, View::Lab);
        // hints and menu entries of every lab focus come from table rows; the help lists them
        for f in [Focus::Normal, Focus::LabForm, Focus::LabResult, Focus::LabJobs, Focus::LabEdit] {
            a.focus = f;
            let hints = ui::hints(&a);
            assert!(hints.len() >= 3, "{f:?}");
            for h in &hints {
                assert!(a.keymap.iter().any(|r| r.keys == h.keys), "{f:?}: hint {} has no table row", h.keys);
            }
            for i in a.menu_items().iter().skip(1) {
                assert!(a.keymap.iter().any(|r| r.keys == i.key), "menu entry {} has no table row", i.label);
            }
        }
        a.focus = Focus::LabForm;
        assert!(screen(&mut a, W, H).contains("Ctrl-R run"), "hints line");
        assert!(has(&mut a, &Hit::Hint(KeyCode::Char('r'), KeyModifiers::CONTROL)), "and the hint is a button");
        assert!(a.menu_items().iter().any(|i| i.label == "Run the selected op" && i.key == "Ctrl-R"));
        assert!(a.help_rows().iter().any(|(_, h)| h.starts_with("lab:")));
        // regions stay inside the frame at every size; none on a too-small terminal
        for (w, h) in [(150u16, 46u16), (100, 30), (70, 18)] {
            let _ = screen(&mut a, w, h);
            let reg = a.regions.borrow();
            assert!(reg.hits.iter().any(|(_, h)| matches!(h, Hit::Lab(_))), "{w}x{h}");
            for r in reg.hits.iter().map(|(r, _)| *r).chain(reg.scrolls.iter().map(|(r, _)| *r)) {
                assert!(r.width > 0 && r.height > 0 && r.x + r.width <= w && r.y + r.height <= h, "{w}x{h}: {r:?} leaves the frame");
            }
        }
        let _ = screen(&mut a, 60, 10);
        assert!(a.regions.borrow().hits.is_empty());
    }

    /// Table-driven over the registry: every op's form renders at both sizes, and its
    /// arguments round-trip to JSON the op's schema accepts. A new op needs no new test.
    #[test]
    fn lab_form_renders_and_round_trips_for_every_op() {
        let (_p, mut a) = lab_app(32 * GIB);
        let dir = lab_tmp("forms");
        let model = a.entries.iter().find(|e| e.runnable()).unwrap().id.clone();
        let n = a.lab.visible().len();
        assert_eq!(n, ops::OPS.len());
        for i in 0..n {
            a.lab_select(i);
            let op = a.lab.op().unwrap();
            let schema = ops::op_schema(op);
            for (w, h) in [(150u16, 46u16), (100, 30)] {
                let text = screen(&mut a, w, h);
                let stem: String = op.name.chars().take(12).collect();
                assert!(text.contains("ARGUMENTS") && text.contains(&stem), "{} at {w}x{h}\n{text}", op.name);
                // every row of the form that is on screen is clickable
                assert!(has(&mut a, &Hit::Lab(LabHit::Field(0))), "{}: the form has rows", op.name);
            }
            for all in [false, true] {
                let mut form = Form::new(op.name, &schema);
                fill(&mut form.root, all, &model, dir.to_str().unwrap());
                let args = form.arguments().unwrap_or_else(|e| panic!("{} (all fields: {all}): {e}", op.name));
                lab_form::validate(&schema, &args, op.name).unwrap_or_else(|e| panic!("{} (all fields: {all}): {e}\n{args}", op.name));
                // through a saved file and back: the same arguments
                let file = form.file();
                let (name, loaded) = lab_form::parse_file(&file);
                assert_eq!(name.as_deref(), Some(op.name));
                let mut again = Form::new(op.name, &schema);
                again.load(&loaded);
                assert_eq!(again.arguments().unwrap(), args, "{} (all fields: {all}) does not round-trip", op.name);
                // every row survives the trip to raw JSON and back
                if all {
                    a.lab.form = form;
                    a.lab.form_sel = 0;
                    a.focus = Focus::LabForm;
                    ctrl(&mut a, 'e');
                    if a.lab.form.root.native != Kind::Raw {
                        assert_eq!(a.lab.form.root.kind, Kind::Raw, "{}: {}", op.name, a.status);
                        assert_eq!(a.lab.form.arguments().unwrap(), args, "{}: raw JSON of the whole form", op.name);
                        let _ = screen(&mut a, 100, 30);
                        ctrl(&mut a, 'e');
                        assert_eq!(a.lab.form.root.kind, a.lab.form.root.native);
                    }
                    assert_eq!(a.lab.form.arguments().unwrap(), args, "{}: back from raw JSON", op.name);
                    let _ = screen(&mut a, 70, 18);
                }
            }
        }
    }

    /// What the generated form cannot express falls back to raw JSON node by node, and
    /// nothing a file holds is lost.
    #[test]
    fn lab_form_falls_back_to_raw_json_per_node() {
        let schema = json!({
            "type": "object",
            "required": ["model", "nested"],
            "properties": {
                "model": {"type": "string"},
                "models": {"type": "array", "items": {"type": "string"}},
                "out_dir": {"type": "string"},
                "count": {"type": "integer", "minimum": 1, "default": 4},
                "ratio": {"type": "number"},
                "flag": {"type": "boolean"},
                "mode": {"type": "string", "enum": ["a", "b"], "default": "b"},
                "maybe": {"type": ["string", "null"], "enum": ["x", null]},
                "either": {"type": ["string", "object"]},
                "ref": {"$ref": "#/$defs/thing"},
                "one": {"oneOf": [{"type": "string"}, {"type": "integer"}]},
                "map": {"type": "object", "additionalProperties": {"type": "integer"}},
                "spec": {"type": "object"},
                "sides": {"type": "array", "items": {"type": "object", "required": ["model"], "properties": {"model": {"type": "string"}, "variant": {"type": "object", "properties": {"quant": {"type": "string", "enum": ["fp32", "n64"]}}}}}},
                "nested": {"type": "object", "required": ["inner"], "properties": {"inner": {"type": "string"}, "deep": {"type": "object", "properties": {"x": {"type": "integer"}}}}}
            },
            "additionalProperties": false
        });
        let mut f = Form::new("synthetic", &schema);
        let kind = |f: &Form, k: &str| f.root.children.iter().find(|c| c.key == k).unwrap().kind;
        for (k, want) in [("model", Kind::Model), ("models", Kind::Models), ("out_dir", Kind::Path), ("count", Kind::Int), ("ratio", Kind::Num), ("flag", Kind::Bool), ("mode", Kind::Enum), ("maybe", Kind::Enum), ("either", Kind::Raw), ("ref", Kind::Raw), ("one", Kind::Raw), ("map", Kind::Raw), ("spec", Kind::Raw), ("sides", Kind::Array), ("nested", Kind::Object)] {
            assert_eq!(kind(&f, k), want, "{k}");
        }
        // required fields first; defaults shown but not sent
        assert_eq!(f.root.children[0].key, "model");
        assert!(f.arguments().unwrap_err().contains("model"), "a required field that is empty is named");
        let args = json!({
            "model": "tiny-dense", "models": ["tiny-dense", "tiny-moe", "/some/dir"], "count": 7, "ratio": 0.25, "flag": true, "mode": "a", "maybe": null,
            "either": "just text", "ref": {"a": [1, 2]}, "one": 3, "map": {"k": 1}, "spec": {"threads": 2, "nested": {"x": null}},
            "sides": [{"model": "tiny-dense"}, {"model": "tiny-moe", "variant": {"quant": "fp32"}}],
            "nested": {"inner": "v", "deep": {"x": 1}}
        });
        lab_form::validate(&schema, &args, "synthetic").unwrap();
        f.load(&args);
        assert_eq!(f.arguments().unwrap(), args);
        assert_eq!(f.root.children.iter().find(|c| c.key == "sides").unwrap().children.len(), 2);
        // values a field cannot hold become raw JSON instead of being dropped
        let odd = json!({"model": 5, "count": "many", "flag": "yes", "mode": "zzz", "models": [1, 2], "nested": [1], "sides": {"not": "a list"}, "unknown_key": {"kept": true}});
        f.load(&odd);
        assert_eq!(f.arguments().unwrap(), odd);
        assert_eq!(kind(&f, "count"), Kind::Raw);
        assert!(f.root.children.iter().any(|c| c.key == "unknown_key" && c.extra));
        // defaults: shown, left out until set
        let fresh = Form::new("synthetic", &schema);
        let count = fresh.root.children.iter().find(|c| c.key == "count").unwrap();
        assert_eq!((count.text.as_str(), count.set), ("4", false));
        assert_eq!(fresh.partial(), json!({"nested": {}}));
        // a schema that is no object at all is one raw node
        let loose = Form::new("loose", &json!({"oneOf": [{"type": "object"}]}));
        assert_eq!((loose.root.kind, loose.rows().len()), (Kind::Raw, 1));
        // the validator rejects what the schema rejects
        for bad in [json!({"nested": {"inner": "v"}}), json!({"model": "m", "nested": {"inner": "v"}, "count": 0}), json!({"model": "m", "nested": {"inner": "v"}, "extra": 1}), json!({"model": "m", "nested": {"inner": "v"}, "mode": "c"}), json!({"model": "m", "nested": {}})] {
            assert!(lab_form::validate(&schema, &bad, "synthetic").is_err(), "{bad}");
        }
    }

    /// Real ops, run from the form by key and mouse on a worker thread: fields, the model
    /// picker, the raw JSON fallback, saving and loading a form.
    #[test]
    fn lab_runs_ops_from_the_form_and_saves_and_loads_forms() {
        let (_p, mut a) = lab_app(32 * GIB);
        let dir = lab_tmp("run");
        // tokenize: a text field, typed
        lab_goto(&mut a, "tokenize");
        lab_set(&mut a, "text", "the wired");
        ctrl(&mut a, 'r');
        assert_eq!(a.lab.runs.len(), 1, "it runs off the UI thread");
        assert!(!a.busy(), "a lab run is not the view's job");
        lab_wait(&mut a, "tokenize", |a| a.lab.result.is_some());
        let r = a.lab.result.as_ref().unwrap();
        assert_eq!(r.schema, "lain-eval/tokenize/v1");
        assert_eq!(r.value["text"], "the wired");
        assert!(screen(&mut a, W, H).contains("tokenize: done"));
        // generate: the model picker by mouse, a bool by click, numbers by key
        lab_goto(&mut a, "generate");
        let row = |a: &App, name: &str| a.lab.form.rows().iter().position(|r| a.lab.form.name(&r.path) == name).unwrap();
        let r = row(&a, "model");
        click(&mut a, &Hit::Lab(LabHit::Field(r)));
        click(&mut a, &Hit::Lab(LabHit::Field(r)));
        assert!(a.lab.picker.is_some(), "a second click on the model field opens the picker");
        assert!(screen(&mut a, W, H).contains("tiny-moe"));
        let pick = a.entries.iter().position(|e| e.id == "tiny-dense").unwrap();
        click(&mut a, &Hit::Lab(LabHit::Pick(pick)));
        assert!(a.lab.picker.is_none());
        lab_set(&mut a, "prompt", "the wired is");
        lab_set(&mut a, "max_tokens", "6");
        lab_set(&mut a, "seed", "7");
        let r = row(&a, "per_token");
        a.lab.form_sel = r;
        key(&mut a, KeyCode::Enter);
        let args = a.lab.form.arguments().unwrap();
        assert_eq!(args, json!({"model": "tiny-dense", "prompt": "the wired is", "max_tokens": 6, "seed": 7, "per_token": true}));
        // the run button of the control line
        click(&mut a, &Hit::Lab(LabHit::Btn(lab::BTN_RUN)));
        lab_wait(&mut a, "generate", |a| a.lab.result.as_ref().map(|r| r.schema == "lain-eval/generate/v1").unwrap_or(false));
        let r = a.lab.result.as_ref().unwrap();
        assert_eq!((r.value["generated"].as_u64(), r.value["seed"].as_u64()), (Some(6), Some(7)));
        assert!(matches!(r.section().widget, Widget::Strip { .. }), "per-token output is a token strip");
        // save the form; change it; load it back. Tab completes the path from the file system
        let path = dir.join("generate.json");
        std::fs::create_dir_all(dir.join("forms-here")).unwrap();
        ctrl(&mut a, 's');
        assert_eq!(a.focus, Focus::LabEdit);
        ctrl(&mut a, 'u');
        a.on_paste(&format!("{}/form", dir.display()));
        key(&mut a, KeyCode::Tab);
        assert_eq!(a.lab.edit.text, format!("{}/forms-here/", dir.display()));
        ctrl(&mut a, 'u');
        a.on_paste(path.to_str().unwrap());
        key(&mut a, KeyCode::Enter);
        let saved: Value = serde_json::from_str(&std::fs::read_to_string(&path).unwrap()).unwrap();
        assert_eq!((saved["schema"].as_str(), saved["op"].as_str(), &saved["arguments"]), (Some(lab_form::FORM_SCHEMA), Some("generate"), &args));
        lab_goto(&mut a, "score");
        ctrl(&mut a, 'o');
        ctrl(&mut a, 'u');
        a.on_paste(path.to_str().unwrap());
        key(&mut a, KeyCode::Enter);
        assert_eq!((a.lab.form.op.as_str(), a.lab.form.arguments().unwrap()), ("generate", args.clone()), "{}", a.status);
        // any number of models: the multi-select picker has no limit
        lab_goto(&mut a, "verify");
        let r = row(&a, "models");
        a.focus = Focus::LabForm;
        a.lab.form_sel = r;
        key(&mut a, KeyCode::Enter);
        assert!(a.lab.picker.as_ref().map(|p| p.multi).unwrap_or(false));
        for _ in 0..a.entries.len() {
            key(&mut a, KeyCode::Char(' '));
            key(&mut a, KeyCode::Down);
        }
        key(&mut a, KeyCode::Home);
        key(&mut a, KeyCode::Enter);
        assert!(a.lab.picker.is_none());
        assert_eq!(a.lab.form.arguments().unwrap()["models"].as_array().unwrap().len(), a.entries.len());
        // a wrapped tool: text by field, the spec as raw JSON when its schema is loose
        lab_goto(&mut a, "trace_lens");
        lab_pick_typed(&mut a, "model", "tiny-dense");
        lab_set(&mut a, "text", "the wired is");
        // the title bar's run button runs the op too
        click(&mut a, &Hit::RunStop);
        lab_wait(&mut a, "trace_lens", |a| a.lab.result.as_ref().map(|r| r.schema == "lain-eval/trace-lens/v1").unwrap_or(false));
        assert!(matches!(a.lab.result.as_ref().unwrap().section().widget, Widget::Heat { .. }));
        // an op that fails says why, in the status line and the result panel
        lab_goto(&mut a, "model_info");
        lab_pick_typed(&mut a, "model", "no-such-model");
        ctrl(&mut a, 'r');
        lab_wait(&mut a, "model_info", |a| a.lab.result.as_ref().map(|r| r.title.contains("failed")).unwrap_or(false));
        assert!(a.status.contains("no-such-model"), "{}", a.status);
        // a required field left empty is named and nothing runs
        lab_goto(&mut a, "chat_send");
        ctrl(&mut a, 'r');
        assert!(a.status.contains("not run") && a.lab.runs.is_empty(), "{}", a.status);
    }

    /// One fixture result per schema an adapter claims, each produced by the op itself on
    /// the hermetic root: (the report's schema, the result, the arguments).
    fn lab_fixtures(a: &App, dir: &std::path::Path) -> Vec<(String, Value, Value)> {
        use lain_eval::latent::{direction, neighbors};
        use lain_eval::steer::vector::{ApplySpec, FitSpec, Positions, SweepSpec};
        use lain_eval::steer::{GenSpec, Quant};
        let ctx = &a.ctx;
        let toks = |t: &str| ctx.tok.encode(t, true, false);
        let texts = [TEXT_A, TEXT_B, "People say the network is only a medium"];
        let docs: Vec<Vec<u32>> = texts.iter().map(|t| toks(t)).collect();
        let mut out: Vec<(String, Value, Value)> = Vec::new();
        let mut run = |op: &str, args: Value| -> Value {
            let r = ops::run_op(ctx, op, args.clone(), &JobCtl::new("fixture")).unwrap_or_else(|e| panic!("{op}: {e:#}"));
            let (_, schema) = lab_render::report_of(&r);
            out.push((schema, r.clone(), args));
            r
        };
        let path = |p: &str| dir.join(p).to_str().unwrap().to_string();
        run("generate", json!({"model": "tiny-dense", "prompt": "the wired is", "max_tokens": 6, "seed": 3, "per_token": true}));
        run("score", json!({"model": "tiny-dense", "text": TEXT_A, "per_token": true}));
        run("compare", json!({"a": {"model": "tiny-dense"}, "b": {"model": "tiny-moe"}, "prompt": "the wired is", "max_tokens": 6, "seed": 3, "per_token": true}));
        run("trace_lens", json!({"model": "tiny-dense", "text": TEXT_A}));
        run("trace_dla", json!({"model": "tiny-dense", "text": TEXT_A}));
        run("trace_attn", json!({"model": "tiny-dense", "text": TEXT_A}));
        let (clean, mut corrupt) = (docs[0].clone(), docs[0].clone());
        let last = corrupt.len() - 2;
        corrupt[last] = corrupt[last] % 200 + 20;
        run("trace_patch", json!({"model": "tiny-dense", "spec": {"clean": clean, "corrupt": corrupt, "metric": {"kind": "target_logprob", "token": clean[clean.len() - 1]}, "threads": 2, "top": 5}}));
        run("precision_matrix", json!({"models": ["tiny-dense"], "spec": {"threads": 2}}));
        run("precision_whatif", json!({"models": ["tiny-dense"], "spec": {"threads": 2, "roles": null}}));
        run("precision_kv", json!({"models": ["tiny-dense"], "spec": {"threads": 2}}));
        run("precision_report", json!({"models": ["tiny-dense"], "spec": {"matrix": {"threads": 2}, "whatif": null, "kv": {"threads": 2}}}));
        let found = run("neuron_find", json!({"model": "tiny-dense", "texts": texts}));
        let top = &found["report"]["units"][0];
        run("neuron_edit", json!({"model": "tiny-dense", "doc_texts": texts, "prompt_texts": [TEXT_A], "spec": {"interventions": [{"kind": "ablate", "layer": top["layer"], "indices": [top["index"]]}], "targets": [20], "generate": {"max_tokens": 8}}}));
        let gen = GenSpec { max_tokens: 8, ..GenSpec::default() };
        let mut fit = serde_json::to_value(FitSpec { site: "resid_post.0".into(), quant: Quant::Fp32, positions: Positions::Last, top_k: None, model_sha256: None }).unwrap();
        fit.as_object_mut().unwrap().remove("model_sha256");
        let vpath = path("vector.json");
        run("steer_fit", json!({"model": "tiny-dense", "pos_texts": [texts[0], texts[2]], "neg_texts": [texts[1]], "spec": fit, "out_path": vpath}));
        run("steer_apply", json!({"model": "tiny-dense", "vector_path": vpath, "spec": ApplySpec { scale: 4.0, norm_matched: true, quants: Quant::BOTH.to_vec(), prompts: vec![docs[0].clone()], include_prompt: false, generate: gen.clone(), top_k: None }}));
        run("steer_sweep", json!({"model": "tiny-dense", "vector_path": vpath, "spec": SweepSpec { scales: vec![-2.0, 0.0, 2.0], norm_matched: true, quants: vec![Quant::Fp32], prompts: vec![docs[0].clone()], targets: vec![40, 41], pos_docs: vec![docs[0].clone(), docs[2].clone()], neg_docs: vec![docs[1].clone()], generate: gen, top_k: None }}));
        let store = path("store");
        run("latent_capture", json!({"model": "tiny-dense", "texts": texts, "spec": {"sites": ["embed", "resid_post.0"], "positions": "all", "threads": 2, "covariance": true}, "out_dir": store}));
        run("latent_stats", json!({"store": store}));
        run("latent_project", json!({"store": store, "spec": {"site": "resid_post.0", "components": 2, "points": 8, "seed": 1}}));
        let ns = neighbors::NeighborSpec { space: neighbors::Space::Embedding { projected: false }, query: neighbors::Query::Token { token: 5 }, metric: neighbors::Metric::Cosine, k: 4, quant: lain_eval::model::QuantPlan::FP32, exclude_query: true };
        run("latent_neighbors", json!({"model": "tiny-dense", "spec": ns}));
        let ds = direction::DirectionSpec { space: neighbors::Space::Store { site: "resid_post.0".into() }, terms: vec![direction::Term::Row { row: 1, weight: 1.0 }, direction::Term::Mean { weight: -1.0 }], metric: neighbors::Metric::Cosine, k: 2, lens_top: 4, hist_bins: 4, quant: lain_eval::model::QuantPlan::FP32, write_vector: None, label: None };
        run("latent_direction", json!({"model": "tiny-dense", "store": store, "spec": ds}));
        out
    }

    /// Every renderer draws a real report of every schema it claims, at both sizes, and
    /// takes its keys and clicks; a schema nobody claims falls back to tables and the tree.
    #[test]
    fn lab_renderers_draw_every_claimed_schema_and_fall_back_to_the_tree() {
        let (_p, mut a) = lab_app(32 * GIB);
        let dir = lab_tmp("fixtures");
        let fixtures = lab_fixtures(&a, &dir);
        let mut kinds: Vec<&str> = Vec::new();
        for (schema, widgets, _) in lab_render::ADAPTERS {
            let (_, value, args) = fixtures.iter().find(|(s, _, _)| s == schema).unwrap_or_else(|| panic!("no fixture report of {schema}"));
            a.lab_show(schema.to_string(), value.clone(), Some(args.clone()));
            a.focus = Focus::LabResult;
            let names: Vec<&str> = a.lab.result.as_ref().unwrap().sections.iter().map(|s| s.widget.name()).collect();
            assert_eq!(a.lab.result.as_ref().unwrap().schema, *schema);
            assert_eq!(names.last(), Some(&"tree"), "{schema}: the JSON tree is always there");
            for w in widgets.split(' ') {
                assert!(names.contains(&w), "{schema} claims a {w} and has {names:?}");
                if !kinds.contains(&w) {
                    kinds.push(w);
                }
            }
            // every section draws at both sizes and survives its keys
            for i in 0..names.len() {
                a.lab.result.as_mut().unwrap().set_tab(i);
                let name = a.lab.result.as_ref().unwrap().sections[i].name.clone();
                for (w, h) in [(150u16, 46u16), (100, 30), (70, 18)] {
                    let text = screen(&mut a, w, h);
                    let stem: String = name.chars().take(6).collect();
                    assert!(w < 100 || text.contains(&stem), "{schema}: section {name} at {w}x{h}\n{text}");
                }
                for c in [KeyCode::Down, KeyCode::Right, KeyCode::Char('o'), KeyCode::Char('O'), KeyCode::PageDown, KeyCode::End, KeyCode::Home, KeyCode::Up, KeyCode::Left] {
                    key(&mut a, c);
                    let _ = screen(&mut a, 100, 30);
                }
            }
            a.lab_show(schema.to_string(), value.clone(), Some(args.clone()));
            let text = screen(&mut a, W, H);
            if std::env::var("LAIN_EVAL_SHOW").map(|v| schema.contains(&v)).unwrap_or(false) {
                // `LAIN_EVAL_SHOW=trace-lens cargo test --bin lain-eval-tui lab_renderers -- --nocapture`
                for i in 0..names.len().saturating_sub(1) {
                    a.lab.result.as_mut().unwrap().set_tab(i);
                    println!("{}", screen(&mut a, 124, 26).lines().map(|l| l.chars().skip(63).collect::<String>()).collect::<Vec<_>>().join("\n"));
                }
                a.lab.result.as_mut().unwrap().set_tab(0);
            }
            match *schema {
                "lain-eval/trace-lens/v1" => {
                    assert!(text.contains("KL to the final layer") && text.contains("resid_post.0"), "{text}");
                    // a click selects a cell; its top-k is listed below
                    click(&mut a, &Hit::Lab(LabHit::Cell(2, 3)));
                    assert_eq!(a.lab.result.as_ref().unwrap().section().cur, (2, 3));
                }
                "lain-eval/trace-dla/v1" => assert!(text.contains("residual error") && text.contains("█"), "{text}"),
                "lain-eval/trace-attn/v1" => {
                    // Enter opens the selected head as a query x key heatmap; Backspace returns
                    key(&mut a, KeyCode::Enter);
                    let r = a.lab.result.as_ref().unwrap();
                    assert!(r.section().child && matches!(r.section().widget, Widget::Heat { row_bars: true, .. }));
                    assert!(screen(&mut a, W, H).contains("L0 H0"));
                    key(&mut a, KeyCode::Backspace);
                    assert!(!a.lab.result.as_ref().unwrap().section().child);
                }
                "lain-eval/trace-patch/v1" => {
                    // both prompts' token rows above the heatmap
                    let rows: Vec<&str> = text.lines().filter(|l| l.contains("0:<|bos|>")).collect();
                    assert!(rows.len() == 2 && rows[0].contains("clean") && rows[1].contains("corrupt"), "{text}");
                }
                "lain-eval/precision-matrix/v1" | "lain-eval/precision/v1" => assert!(text.contains("G-QAT") && text.contains("interaction"), "{text}"),
                "lain-eval/precision-whatif/v1" => {
                    let r = a.lab.result.as_ref().unwrap();
                    let Widget::Table { cols, .. } = &r.section().widget else { panic!("what-if is a table") };
                    assert_eq!(r.section().sort.map(|(c, d)| (cols[c].as_str(), d)), Some(("nats_per_saved_kib", false)));
                    // a header click sorts by that column; a second one reverses
                    click(&mut a, &Hit::Lab(LabHit::Col(0)));
                    assert_eq!(a.lab.result.as_ref().unwrap().section().sort, Some((0, false)));
                    click(&mut a, &Hit::Lab(LabHit::Col(0)));
                    assert_eq!(a.lab.result.as_ref().unwrap().section().sort, Some((0, true)));
                }
                "lain-eval/precision-kv/v1" => assert!(text.contains("KV 2x2") && text.contains("pos "), "{text}"),
                "lain-eval/steer-find/v1" => assert!(text.contains("top examples") && text.contains("ffn_hidden") && text.contains("mean_in"), "{text}"),
                "lain-eval/steer-edit/v1" => {
                    assert!(text.contains("CE base") && text.contains("delta") && text.contains("target-logit shift") && text.contains("KL(base || edited)"), "{text}");
                    // the generations side by side, split where they first differ
                    let r = a.lab.result.as_ref().unwrap();
                    let gen = &r.value["report"]["modes"][0]["generations"][0];
                    let side = r.sections.iter().find_map(|s| match &s.widget {
                        Widget::Side { left, right, common } => Some((left.1.len(), right.1.len(), *common)),
                        _ => None,
                    });
                    assert_eq!(side, Some((gen["base"].as_array().unwrap().len(), gen["edited"].as_array().unwrap().len(), gen["first_divergence"].as_u64().unwrap_or(gen["common"].as_u64().unwrap()) as usize)));
                }
                "lain-eval/latent-direction/v1" => {
                    let names: Vec<String> = a.lab.result.as_ref().unwrap().sections.iter().map(|s| s.name.clone()).collect();
                    assert_eq!(names, ["neighbours", "logit lens", "projection", "json"]);
                }
                "lain-eval/steer-apply/v1" => assert!(text.contains("steered") && text.contains("┆"), "{text}"),
                "lain-eval/latent-pca/v1" => {
                    assert!(text.chars().any(|c| ('\u{2801}'..='\u{28ff}').contains(&c)), "braille points\n{text}");
                    assert!(text.contains("nearest:") && text.contains("colour: class"), "{text}");
                    let before = a.lab.result.as_ref().unwrap().section().cur.0;
                    key(&mut a, KeyCode::Right);
                    key(&mut a, KeyCode::Left);
                    key(&mut a, KeyCode::Down);
                    let _ = before;
                    let plot = cell_of(&mut a, |h| matches!(h, Hit::Lab(LabHit::Plot { .. }))).expect("the plot is clickable");
                    mouse(&mut a, MouseEventKind::Down(MouseButton::Left), plot.0 + 3, plot.1 + 2);
                }
                "lain-eval/latent-neighbors/v1" => {
                    // Enter on a row queries again from it, through the op
                    let first = a.lab.result.as_ref().unwrap().value["report"]["neighbors"][0]["token"].clone();
                    a.lab.result.as_mut().unwrap().title = "old".into();
                    key(&mut a, KeyCode::Enter);
                    lab_wait(&mut a, "re-query", |a| a.lab.result.as_ref().map(|r| r.title != "old").unwrap_or(false));
                    let r = a.lab.result.as_ref().unwrap();
                    assert_eq!(r.schema, "lain-eval/latent-neighbors/v1", "{}", a.status);
                    let spec = &r.args.as_ref().unwrap()["spec"];
                    assert_eq!((&spec["query"], &spec["token"], &spec["k"]), (&json!("token"), &first, &json!(4)));
                }
                "lain-eval/compare/v1" => assert!(text.contains("┆") && text.contains("tiny-moe"), "{text}"),
                _ => {}
            }
        }
        for w in ["heatmap", "bars", "table", "scatter", "strip", "side"] {
            assert!(kinds.contains(&w), "no claimed schema exercises the {w} renderer");
        }
        // a MoE has experts: their share per layer is a bar section
        let moe = ops::run_op(&a.ctx, "neuron_find", json!({"model": "tiny-moe", "texts": [TEXT_A, TEXT_B]}), &JobCtl::new("fixture")).unwrap();
        a.lab_show("moe".into(), moe, None);
        let r = a.lab.result.as_ref().unwrap();
        let share = r.sections.iter().position(|s| s.name == "expert share").expect("expert share bars");
        assert!(matches!(&r.sections[share].widget, Widget::Bars { items } if !items.is_empty() && items.iter().all(|b| b.label.starts_with('L'))));
        a.lab.result.as_mut().unwrap().set_tab(share);
        assert!(screen(&mut a, W, H).contains("L0 E0"));
        // unclaimed: a table for every array of objects, and the tree
        a.lab_show("unknown".into(), json!({"schema": "lain-eval/unknown/v9", "rows": [{"a": 1, "b": "x", "deep": {"k": 1}}, {"a": 2, "b": "y"}], "nested": {"more": [{"n": 1}]}, "note": "n"}), None);
        let names: Vec<(String, &str)> = a.lab.result.as_ref().unwrap().sections.iter().map(|s| (s.name.clone(), s.widget.name())).collect();
        assert_eq!(names, [("nested.more".to_string(), "table"), ("rows".to_string(), "table"), ("json".to_string(), "tree")]);
        a.lab_show("unknown".into(), json!({"schema": "lain-eval/unknown/v9", "value": 3, "inner": {"list": [1, 2, 3], "deep": {"deeper": {"x": 1}}}}), None);
        assert_eq!(a.lab.result.as_ref().unwrap().sections.iter().map(|s| s.widget.name()).collect::<Vec<_>>(), ["tree"]);
        a.focus = Focus::LabResult;
        let text = screen(&mut a, W, H);
        assert!(text.contains("result") && text.contains("lain-eval/unknown/v9") && text.contains("[1,2,3]") && !text.contains("deeper"), "{text}");
        // Enter (or a click on the selected row) opens a closed node
        let r = a.lab.result.as_ref().unwrap();
        let deep = lab_render::tree_lines(&r.value, &r.flipped).iter().position(|l| l.key == "deep").unwrap();
        click(&mut a, &Hit::Lab(LabHit::Row(deep)));
        click(&mut a, &Hit::Lab(LabHit::Row(deep)));
        assert!(screen(&mut a, W, H).contains("deeper"));
        // the eval-suite comparison shares a schema string with `compare` but not its shape
        a.lab_show("suite compare".into(), json!({"report": {"schema": "lain-eval/compare/v1", "rows": [{"model": "m", "delta": 0.1}]}}), None);
        assert_eq!(a.lab.result.as_ref().unwrap().sections.iter().map(|s| s.widget.name()).collect::<Vec<_>>(), ["table", "tree"]);
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// A refused load opens the dialog with the governor's numbers; each choice sets exactly
    /// the scope it names, as the `resources` op reports it.
    #[test]
    fn lab_refusal_dialog_sets_the_scope_each_choice_names() {
        // one KiB free: any load is refused
        let (_probe, mut a) = lab_app(1024);
        // (policy in force for the lab, where it comes from, the lab scope's own policy,
        //  the until-exit policy, the policy in force for the other views)
        let books = |a: &App| {
            let (lab, other) = (lab_resources(a, &a.lab.scope), lab_resources(a, &a.ctx.session));
            let s = |v: &Value| v.as_str().unwrap_or("-").to_string();
            (s(&lab["effective_policy"]), s(&lab["effective_scope"]), s(&lab["session"]["policy"]), s(&lab["status"]["policy"]["process"]), s(&other["effective_policy"]))
        };
        let t = |a: &str, b: &str, c: &str, d: &str, e: &str| (a.to_string(), b.to_string(), c.to_string(), d.to_string(), e.to_string());
        let unload = |a: &App| {
            ops::run_op(&a.ctx, "model_unload", json!({"all": true}), &JobCtl::new("test")).unwrap();
        };
        let refused = |a: &mut App| {
            a.lab.result = None;
            ctrl(a, 'r');
            lab_wait(a, "the refusal", |a| a.mem_warn.is_some() || a.lab.result.is_some());
            a.mem_warn.is_some()
        };
        let ran = |a: &mut App| {
            lab_wait(a, "the run", |a| a.lab.result.is_some() || a.mem_warn.is_some());
            a.mem_warn.is_none() && a.lab.result.as_ref().map(|r| r.schema == "lain-eval/generate/v1").unwrap_or(false)
        };
        lab_goto(&mut a, "generate");
        a.lab.form.load(&json!({"model": "tiny-dense", "prompt": "the wired is", "max_tokens": 4, "seed": 1}));
        assert_eq!(books(&a), t("enforce", "default", "-", "-", "enforce"));

        assert!(refused(&mut a), "the load does not fit: the dialog comes up ({})", a.status);
        let text = screen(&mut a, W, H);
        for want in ["MEMORY", "needs", "available", "short by", "policy", "enforce", "Run anyway (this run)", "this session: the lab tab", "Run anyway (until exit)", "Cancel"] {
            assert!(text.contains(want), "missing {want:?}\n{text}");
        }
        let w = a.mem_warn.as_ref().unwrap();
        assert!(w.check.need > w.check.limit && w.assessment.as_ref().unwrap()["error"] == "resource_refused");
        // it blocks: other keys and clicks do nothing
        key(&mut a, KeyCode::Char('q'));
        mouse(&mut a, MouseEventKind::Down(MouseButton::Left), 2, 0);
        assert!(a.mem_warn.is_some() && a.view == View::Lab);
        // cancel: nothing runs, nothing is set
        key(&mut a, KeyCode::Esc);
        pump(&mut a);
        assert!(a.mem_warn.is_none() && a.lab.result.is_none() && a.lab.runs.is_empty());
        assert_eq!(books(&a), t("enforce", "default", "-", "-", "enforce"));

        // this run: an override on that call only
        assert!(refused(&mut a));
        click(&mut a, &Hit::MemChoice(0));
        assert!(ran(&mut a), "{}", a.status);
        assert_eq!(books(&a), t("enforce", "default", "-", "-", "enforce"), "this run sets no lasting scope");
        unload(&a);
        assert!(refused(&mut a), "the next run asks again");

        // this session: the lab tab's scope, and only it
        key(&mut a, KeyCode::Char('2'));
        assert!(ran(&mut a), "{}", a.status);
        assert_eq!(books(&a), t("off", "session", "off", "-", "enforce"), "the lab scope is off; the other views still enforce");
        unload(&a);
        assert!(!refused(&mut a), "same session: no question");
        assert!(ran(&mut a));
        a.lab.scope.set_policy(None);
        unload(&a);
        assert!(refused(&mut a), "the scope cleared: it asks again");

        // until exit: the process policy
        key(&mut a, KeyCode::Down);
        key(&mut a, KeyCode::Down);
        key(&mut a, KeyCode::Enter);
        assert!(ran(&mut a), "{}", a.status);
        assert_eq!(books(&a), t("off", "process", "-", "off", "off"), "until exit covers every view; no session scope was touched");
        assert!(a.mem_exit_ok);
        assert!(screen(&mut a, W, H).contains("MEM off (process)"), "the status line shows the policy in force");
        // the status-line toggle walks the until-exit policy: off -> enforce -> default
        click(&mut a, &Hit::Lab(LabHit::Mem));
        assert_eq!(books(&a), t("enforce", "process", "-", "enforce", "enforce"));
        click(&mut a, &Hit::Lab(LabHit::Mem));
        assert_eq!(books(&a), t("enforce", "default", "-", "-", "enforce"));
        assert!(screen(&mut a, W, H).contains("MEM enforce ·"));

        // a job that could never fit is refused at submit: the same dialog; "this run" is
        // stored on the job and covers everything it starts
        unload(&a);
        lab_goto(&mut a, "bench");
        a.lab.form.load(&json!({"models": ["tiny-dense"], "new_tokens": 4, "prompt_tokens": [4], "repeats": 1, "warmup": 0, "seed": 1}));
        a.lab.result = None;
        ctrl(&mut a, 'r');
        lab_wait(&mut a, "the job's refusal", |a| a.mem_warn.is_some());
        assert!(screen(&mut a, W, H).contains("bench job"), "the plan is named");
        click(&mut a, &Hit::MemChoice(0));
        lab_wait(&mut a, "the job", |a| a.ctx.jobs.list().iter().any(|j| matches!(j.state(), ops::jobs::JobState::Done(_))));
        let job = a.ctx.jobs.list().into_iter().find(|j| matches!(j.state(), ops::jobs::JobState::Done(_))).unwrap();
        assert_eq!(job.status(false, false)["mem_guard"], "off");
        assert_eq!(books(&a), t("enforce", "default", "-", "-", "enforce"));
    }

    /// A lab job shows in the jobs panel with its state, progress and what it waits on, can
    /// be cancelled by key and by mouse, and its result reopens from its out_dir.
    #[test]
    fn lab_jobs_panel_shows_cancels_and_reopens_results_from_disk() {
        // one worker's reservation fits, two do not: the second job queues on memory
        let probe = Arc::new(FixedProbe::machine(64 * GIB, GIB + GIB / 2, 8));
        let cfg = GovernorConfig { headroom_bytes: Some(0), safety_factor: 1.0, worker_overhead_bytes: GIB, probe_ttl_ms: 0, ..Default::default() };
        let mut a = App::with_ctx(Ctx::open_with(tiny_root(), Governor::new(probe, cfg, None)).unwrap()).unwrap();
        key(&mut a, KeyCode::Char('5'));
        let out = lab_tmp("jobs");
        let slow = |seed: u64| json!({"models": ["tiny-dense"], "new_tokens": 48, "prompt_tokens": [16], "repeats": 400, "warmup": 0, "seed": seed});
        let state = |a: &App, i: usize| a.lab_jobs().get(i).map(|r| r.state.clone()).unwrap_or_default();
        lab_goto(&mut a, "bench");
        a.lab.form.load(&slow(1));
        ctrl(&mut a, 'r');
        lab_wait(&mut a, "the first job", |a| a.lab_jobs().len() == 1);
        assert!(!a.busy(), "a lab job is not the view's job: the other views stay usable");
        a.lab.form.load(&slow(2));
        click(&mut a, &Hit::RunStop);
        lab_wait(&mut a, "the second job queues on memory", |a| a.lab_jobs().len() == 2 && a.lab_jobs()[0].waiting.contains("waits: memory"));
        lab_wait(&mut a, "progress", |a| a.lab_jobs()[1].state == "running" && a.lab_jobs()[1].total > 0);
        let text = screen(&mut a, W, H);
        assert!(text.contains("2 live / 2") && text.contains("queued") && text.contains("waits: memory") && text.contains("running"), "{text}");
        assert_eq!((state(&a, 0), state(&a, 1)), ("queued".to_string(), "running".to_string()));
        // the queued job, by its ✕; the running one, by key
        click(&mut a, &Hit::Lab(LabHit::JobCancel(0)));
        assert_eq!(state(&a, 0), "cancelled");
        a.focus = Focus::LabJobs;
        key(&mut a, KeyCode::Down);
        assert_eq!(a.lab.job_sel, 1);
        key(&mut a, KeyCode::Char('c'));
        lab_wait(&mut a, "the running job stops", |a| a.lab_jobs()[1].state == "cancelled");
        assert!(!has(&mut a, &Hit::Lab(LabHit::JobCancel(1))), "a finished job has no cancel button");
        key(&mut a, KeyCode::Enter);
        assert!(a.status.contains("cancelled"), "{}", a.status);

        // a job that writes: its result reopens from <out_dir>/<job_id>/result.json
        a.lab.form.load(&json!({"models": ["tiny-dense"], "new_tokens": 4, "prompt_tokens": [4], "repeats": 1, "warmup": 0, "seed": 1, "out_dir": out.to_str().unwrap()}));
        ctrl(&mut a, 'r');
        lab_wait(&mut a, "the third job", |a| a.lab_jobs().len() == 3 && a.lab_jobs()[0].state == "done" && a.lab.result.is_some());
        let row = a.lab_jobs()[0].clone();
        assert_eq!(row.out_dir.as_deref(), out.to_str());
        let file = out.join(&row.id).join("result.json");
        assert!(file.is_file(), "{}", file.display());
        // prove the next open reads the file: mark the copy on disk
        let mut disk: Value = serde_json::from_str(&std::fs::read_to_string(&file).unwrap()).unwrap();
        disk["marker"] = json!("from-disk");
        std::fs::write(&file, disk.to_string()).unwrap();
        a.focus = Focus::LabResult;
        key(&mut a, KeyCode::Char('x'));
        assert!(a.lab.result.is_none());
        click(&mut a, &Hit::Lab(LabHit::Job(0)));
        assert_eq!((a.focus, a.lab.job_sel), (Focus::LabJobs, 0));
        key(&mut a, KeyCode::Enter);
        let r = a.lab.result.as_ref().expect("the result reopens");
        assert_eq!(r.value["marker"], "from-disk");
        assert!(r.title.contains("result.json") && a.status.contains("reopened from"), "{} / {}", r.title, a.status);
        assert_eq!(r.schema, "lain-eval/bench/v1");
        assert!(matches!(r.section().widget, Widget::Table { .. }), "bench rows are a table");
        // and by path: Ctrl-P offers the selected job's directory
        a.lab.result = None;
        ctrl(&mut a, 'p');
        assert_eq!(a.focus, Focus::LabEdit);
        assert_eq!(a.lab.edit.text, out.join(&row.id).display().to_string());
        key(&mut a, KeyCode::Enter);
        assert_eq!(a.lab.result.as_ref().unwrap().value["marker"], "from-disk", "{}", a.status);
        // a double click on a job opens it too
        a.lab.result = None;
        click(&mut a, &Hit::Lab(LabHit::Job(0)));
        click(&mut a, &Hit::Lab(LabHit::Job(0)));
        assert!(a.lab.result.is_some());
        a.ctx.jobs.cancel_all();
        let _ = std::fs::remove_dir_all(&out);
    }

    /// The other views load through the same context: a refused playground load opens the
    /// dialog, and "this run" starts it.
    #[test]
    fn views_load_through_the_governor_and_a_refusal_opens_the_dialog() {
        let (_probe, mut a) = lab_app(1024);
        key(&mut a, KeyCode::Char('1'));
        a.max_tokens = 8;
        a.sel = a.entries.iter().position(|e| e.id == "tiny-dense").unwrap();
        a.input.set("the wired is");
        key(&mut a, KeyCode::Enter);
        lab_wait(&mut a, "the playground refusal", |a| a.mem_warn.is_some() || (!a.running() && a.panes[0].gen_count() > 0));
        assert!(a.mem_warn.is_some(), "the load went through the governor and was refused");
        assert!(!a.running() && a.ctx.loaded().is_empty());
        assert!(screen(&mut a, W, H).contains("this session: playground, chat and eval"));
        click(&mut a, &Hit::MemChoice(0));
        wait(&mut a);
        assert!(a.panes[0].gen_count() > 0, "{}", a.status);
        // the model now lives in the context's cache, on the governor's books
        assert_eq!(a.ctx.loaded().len(), 1);
        let res = lab_resources(&a, &a.ctx.session);
        assert!(res["status"]["reserved_bytes"].as_u64().unwrap() > 0);
        assert_eq!(res["effective_policy"], "enforce");
        // the arena asks the governor before it loads anything
        a.cache.lock().unwrap().clear();
        ops::run_op(&a.ctx, "model_unload", json!({"all": true}), &JobCtl::new("test")).unwrap();
        key(&mut a, KeyCode::Tab);
        assert_eq!(a.view, View::Arena);
        key(&mut a, KeyCode::Enter);
        assert!(a.mem_warn.is_some() && !a.running(), "{}", a.status);
        assert!(a.mem_warn.as_ref().unwrap().assessment.is_some(), "the governor's assessment, not the ask-first budget");
        key(&mut a, KeyCode::Char('2'));
        assert!(a.running() && a.mem_session_ok);
        wait(&mut a);
        assert_eq!(lab_resources(&a, &a.arena_scope)["session"]["policy"], "off");
        // leaving the arena ends its session scope
        key(&mut a, KeyCode::Tab);
        assert!(lab_resources(&a, &a.arena_scope)["session"]["policy"].is_null() && !a.mem_session_ok);

        // chat: the refused turn is taken back, and "this run" sends it once
        a.cache.lock().unwrap().clear();
        ops::run_op(&a.ctx, "model_unload", json!({"all": true}), &JobCtl::new("test")).unwrap();
        key(&mut a, KeyCode::Char('c'));
        assert_eq!(a.view, View::Chat);
        a.max_tokens = 8;
        type_text(&mut a, "hello lain");
        key(&mut a, KeyCode::Enter);
        lab_wait(&mut a, "the chat refusal", |a| a.mem_warn.is_some() || (!a.busy() && !a.chat.conv.turns.is_empty()));
        assert!(a.mem_warn.is_some() && a.chat.conv.turns.is_empty(), "the turn was not started");
        assert_eq!(a.chat.input.text, "hello lain", "the message is back in the box");
        key(&mut a, KeyCode::Char('1'));
        wait_chat(&mut a);
        assert_eq!(a.chat.conv.turns.len(), 1, "sent once");
        assert!(!a.mem_run_ok, "this run does not outlive its run");
        // eval, through the same dialog: the model the chat loaded is still cached (its
        // session went when the view was left), so that one is scored; the next model's
        // load is refused
        a.focus = Focus::Normal;
        key(&mut a, KeyCode::Char('4'));
        assert_eq!(a.view, View::Eval);
        key(&mut a, KeyCode::Enter);
        lab_wait(&mut a, "the eval refusal", |a| a.mem_warn.is_some() || !a.eval.running);
        assert!(a.mem_warn.is_some() && !a.eval.running, "{} / {:?}", a.status, a.eval.error);
        assert!(a.eval.results.iter().all(|r| r.model_id == "tiny-dense"), "the model that did not fit was not scored");
        assert_eq!(a.ctx.loaded().len(), 1);
        key(&mut a, KeyCode::Esc);
        assert!(a.mem_warn.is_none() && !a.running());
    }

    // ---- session reservations of the views --------------------------------------------

    /// The session reservations on the governor's books, as the `resources` op shows them:
    /// (label, bytes), sorted.
    fn sessions(a: &App) -> Vec<(String, u64)> {
        let res = lab_resources(a, &a.ctx.session);
        let mut v: Vec<(String, u64)> = res["status"]["reservations"].as_array().unwrap().iter().filter(|r| r["kind"] == "session").map(|r| (r["label"].as_str().unwrap().to_string(), r["bytes"].as_u64().unwrap())).collect();
        assert_eq!(res["status"]["by_kind"]["session"]["count"].as_u64().unwrap_or(0) as usize, v.len());
        v.sort();
        v
    }

    /// Waits for the books to show exactly these sessions. `drain`: let the app see what
    /// its workers sent meanwhile (a run's reservations last until the app has seen it end).
    fn await_sessions(a: &mut App, drain: bool, want: &[(&str, u64)], what: &str) {
        let mut want: Vec<(String, u64)> = want.iter().map(|(l, b)| (format!("{l} session"), *b)).collect();
        want.sort();
        let t0 = Instant::now();
        loop {
            if drain {
                pump(a);
            }
            let have = sessions(a);
            if have == want {
                return;
            }
            std::thread::sleep(Duration::from_millis(2));
            assert!(t0.elapsed() < Duration::from_secs(120), "{what}: the books show {have:?}, expected {want:?} (status: {})", a.status);
        }
    }

    /// What one session of a model costs at a context cap (0: its own context length).
    fn session_bytes(a: &App, id: &str, cap: usize) -> u64 {
        let cfg = a.entry(id).and_then(|e| e.cfg.as_ref()).unwrap();
        lain_eval::resources::estimate_session(cfg, if cap == 0 { cfg.seq_len } else { cap }).total_bytes
    }

    fn select_model(a: &mut App, id: &str) {
        a.sel = a.entries.iter().position(|e| e.id == id).unwrap();
    }

    /// The chat session is on the governor's books at its context cap from its first turn,
    /// follows the cap both ways, and is gone when the model is switched, the view is left
    /// or the app quits. A raise that does not fit opens the memory dialog and leaves the
    /// cap, and the books, as they were.
    #[test]
    fn chat_session_is_reserved_at_its_cap_and_a_refused_raise_changes_nothing() {
        use lain_eval::chat::CTX_PRESETS;
        let (probe, mut a) = lab_app(64 * GIB);
        let free = |n: u64| probe.update(|i| i.available_bytes = Some(n));
        let step_cap = |a: &mut App, right: bool| {
            a.focus = Focus::Side;
            assert!(a.chat_select(&Field::CtxCap));
            key(a, if right { KeyCode::Right } else { KeyCode::Left });
        };
        let chat = |a: &mut App, text: &str| {
            a.focus = Focus::Prompt;
            say(a, text);
        };
        key(&mut a, KeyCode::Char('3'));
        assert_eq!(a.view, View::Chat);
        select_model(&mut a, "tiny-dense");
        a.chat.conv.cfg.reply_cap = 32;
        let sized = |a: &App, id: &str| {
            let cfg = a.entry(id).and_then(|e| e.cfg.clone()).unwrap();
            move |cap: usize| lain_eval::resources::estimate_session(&cfg, cap).total_bytes
        };
        let (dense, moe) = (sized(&a, "tiny-dense"), sized(&a, "tiny-moe"));
        let cap0 = a.chat.conv.cfg.ctx_cap;
        let at = CTX_PRESETS.iter().position(|&c| c == cap0).expect("the cap starts on a preset");
        let (cap1, cap2, cap3) = (CTX_PRESETS[at + 1], CTX_PRESETS[at + 2], CTX_PRESETS[at + 3]);

        // no turn yet: no session, nothing reserved; a raise is still asked about
        assert!(sessions(&a).is_empty());
        free(dense(cap1) - 1);
        step_cap(&mut a, true);
        assert!(matches!(a.mem_warn.as_ref().map(|w| &w.pending), Some(super::arena::MemPending::ChatCap(c)) if *c == cap1), "{}", a.status);
        assert_eq!(a.chat.conv.cfg.ctx_cap, cap0, "refused: the cap is unchanged");
        let text = screen(&mut a, W, H);
        for want in ["MEMORY", "the context cap was not raised", "needs", "short by", "Raise anyway (this change)", "Raise anyway (until exit)", "Cancel"] {
            assert!(text.contains(want), "missing {want:?}\n{text}");
        }
        // the dialog blocks; Esc leaves everything as it was
        key(&mut a, KeyCode::Right);
        assert_eq!(a.chat.conv.cfg.ctx_cap, cap0);
        key(&mut a, KeyCode::Esc);
        assert!(a.mem_warn.is_none() && a.chat.conv.cfg.ctx_cap == cap0 && sessions(&a).is_empty());

        // the first turn opens the session: one reservation, the KV cache at the cap
        free(64 * GIB);
        chat(&mut a, "hello lain");
        assert_eq!(a.chat.conv.turns.len(), 1);
        await_sessions(&mut a, true, &[("tiny-dense", dense(cap0))], "the first turn");
        assert_eq!(a.chat.reserved_bytes(), dense(cap0));
        assert!(screen(&mut a, W, H).contains("reserved for KV"), "the sidebar shows what the session holds");

        // a raise that fits grows that one reservation
        step_cap(&mut a, true);
        assert!(a.mem_warn.is_none());
        assert_eq!(a.chat.conv.cfg.ctx_cap, cap1);
        assert_eq!(sessions(&a), vec![("tiny-dense session".to_string(), dense(cap1))]);

        // a raise past what fits: the dialog, and nothing changed
        free(dense(cap2) - 1);
        step_cap(&mut a, true);
        let w = a.mem_warn.as_ref().expect("the raise does not fit: the dialog comes up");
        assert!(matches!(w.pending, super::arena::MemPending::ChatCap(c) if c == cap2));
        assert_eq!(w.assessment.as_ref().unwrap()["error"], "resource_refused");
        assert_eq!(a.chat.conv.cfg.ctx_cap, cap1, "refused: the cap is unchanged");
        assert_eq!(sessions(&a), vec![("tiny-dense session".to_string(), dense(cap1))], "and so is the reservation");
        key(&mut a, KeyCode::Esc);
        assert!(a.mem_warn.is_none() && a.chat.conv.cfg.ctx_cap == cap1);
        assert_eq!(sessions(&a), vec![("tiny-dense session".to_string(), dense(cap1))]);

        // "this change": the cap and the reservation go up; no lasting scope is set
        step_cap(&mut a, true);
        assert!(a.mem_warn.is_some());
        key(&mut a, KeyCode::Char('1'));
        assert!(a.mem_warn.is_none(), "{}", a.status);
        assert_eq!(a.chat.conv.cfg.ctx_cap, cap2);
        assert_eq!(sessions(&a), vec![("tiny-dense session".to_string(), dense(cap2))]);
        let res = lab_resources(&a, &a.ctx.session);
        assert!(res["effective_policy"] == "enforce" && res["session"]["policy"].is_null() && res["status"]["policy"]["process"].is_null());
        step_cap(&mut a, true);
        assert!(a.mem_warn.is_some(), "the next raise asks again");
        key(&mut a, KeyCode::Esc);
        assert_eq!(a.chat.conv.cfg.ctx_cap, cap2);

        // lowering needs no room: the difference is back at once
        step_cap(&mut a, false);
        assert!(a.mem_warn.is_none());
        assert_eq!(a.chat.conv.cfg.ctx_cap, cap1);
        assert_eq!(sessions(&a), vec![("tiny-dense session".to_string(), dense(cap1))]);

        // "this session": the scope the playground, chat and eval share is off
        free(dense(cap2));
        step_cap(&mut a, true);
        assert!(a.mem_warn.is_none() && a.chat.conv.cfg.ctx_cap == cap2);
        step_cap(&mut a, true);
        assert!(a.mem_warn.is_some() && a.chat.conv.cfg.ctx_cap == cap2, "{} fits what is free, {} does not", cap2, cap3);
        key(&mut a, KeyCode::Char('2'));
        assert_eq!(a.chat.conv.cfg.ctx_cap, cap3);
        assert_eq!(lab_resources(&a, &a.ctx.session)["session"]["policy"], "off");
        assert_eq!(sessions(&a), vec![("tiny-dense session".to_string(), dense(cap3))]);
        a.ctx.session.set_policy(None);

        // a turn at the cap in force adds nothing: still the one session
        free(64 * GIB);
        chat(&mut a, "are you there");
        assert_eq!(a.chat.conv.turns.last().unwrap().stats.ctx_cap, cap3);
        await_sessions(&mut a, true, &[("tiny-dense", dense(cap3))], "the second turn");
        // a cap set behind the view's back is brought in line by the next turn
        a.chat.conv.cfg.ctx_cap = cap0;
        chat(&mut a, "still there");
        await_sessions(&mut a, true, &[("tiny-dense", dense(cap0))], "the turn at the lowered cap");

        // another model: the session and its reservation go at once
        a.focus = Focus::Normal;
        key(&mut a, KeyCode::Char(']'));
        assert_eq!(a.selected().unwrap().id, "tiny-moe");
        await_sessions(&mut a, true, &[], "the model was switched");
        assert_eq!(a.chat.reserved_bytes(), 0);
        chat(&mut a, "hello again");
        await_sessions(&mut a, true, &[("tiny-moe", moe(cap0))], "a turn on the other model");
        // picked in the model list rather than cycled: the same
        select_model(&mut a, "tiny-dense");
        await_sessions(&mut a, true, &[], "another model was picked");
        chat(&mut a, "and again");
        await_sessions(&mut a, true, &[("tiny-dense", dense(cap0))], "a turn after the pick");
        // while the session lives its KV prefix is reused, as before
        chat(&mut a, "and once more");
        assert!(a.chat.conv.turns.last().unwrap().stats.reused > 0);

        // leaving the view
        a.focus = Focus::Normal;
        key(&mut a, KeyCode::Char('1'));
        assert_eq!(a.view, View::Playground);
        await_sessions(&mut a, true, &[], "the chat view was left");
        // the conversation is kept; the next turn opens a new session from the transcript
        key(&mut a, KeyCode::Char('3'));
        let turns = a.chat.conv.turns.len();
        chat(&mut a, "back");
        assert_eq!(a.chat.conv.turns.len(), turns + 1);
        let t = a.chat.conv.turns.last().unwrap();
        assert!(t.notice.is_none() && t.stats.reused == 0, "primed from scratch: {:?} reused", t.stats.reused);
        await_sessions(&mut a, true, &[("tiny-dense", dense(cap0))], "back in the chat");
        // Esc leaves the view by its own path
        a.focus = Focus::Normal;
        key(&mut a, KeyCode::Esc);
        assert_eq!(a.view, View::Playground);
        await_sessions(&mut a, true, &[], "Esc left the chat view");

        // quitting
        key(&mut a, KeyCode::Char('3'));
        chat(&mut a, "one more");
        await_sessions(&mut a, true, &[("tiny-dense", dense(cap0))], "before quitting");
        ctrl(&mut a, 'q');
        assert!(a.quit);
        await_sessions(&mut a, false, &[], "the app quit");
        let _ = std::fs::remove_dir_all(&a.report_dir);
    }

    /// A chat turn whose session does not fit is not started, although its model is loaded
    /// already: the dialog comes up, the message is back in the box, nothing is reserved.
    /// "This run" opens the session, and later turns ask for nothing more.
    #[test]
    fn a_chat_turn_whose_session_does_not_fit_is_not_started() {
        let (probe, mut a) = lab_app(64 * GIB);
        // a playground run loads the model, so the chat's load asks for nothing
        key(&mut a, KeyCode::Char('1'));
        select_model(&mut a, "tiny-dense");
        a.max_tokens = 8;
        a.input.set("the wired is");
        key(&mut a, KeyCode::Enter);
        wait(&mut a);
        await_sessions(&mut a, true, &[], "the playground run ended");
        assert_eq!(a.ctx.loaded().len(), 1);
        key(&mut a, KeyCode::Char('c'));
        assert_eq!(a.view, View::Chat);
        a.chat.conv.cfg.reply_cap = 32;
        let held = session_bytes(&a, "tiny-dense", a.chat.conv.cfg.ctx_cap);
        probe.update(|i| i.available_bytes = Some(held - 1));
        type_text(&mut a, "hello lain");
        key(&mut a, KeyCode::Enter);
        lab_wait(&mut a, "the refused turn", |a| a.mem_warn.is_some() || (!a.busy() && !a.chat.conv.turns.is_empty()));
        let w = a.mem_warn.as_ref().expect("the session does not fit: the dialog comes up");
        assert!(matches!(w.pending, super::arena::MemPending::Rerun));
        let refusal = w.assessment.as_ref().unwrap();
        assert_eq!(refusal["assessment"]["plan"], "chat on tiny-dense");
        assert_eq!(refusal["assessment"]["needed_bytes"].as_u64(), Some(held));
        assert!(a.chat.conv.turns.is_empty(), "the turn was not started");
        assert_eq!(a.chat.input.text, "hello lain", "the message is back in the box");
        await_sessions(&mut a, true, &[], "the refused turn holds nothing");
        assert_eq!(a.chat.reserved_bytes(), 0);
        // "this run": the turn is sent once, and its session is on the books
        key(&mut a, KeyCode::Char('1'));
        wait_chat(&mut a);
        assert_eq!(a.chat.conv.turns.len(), 1, "{}", a.status);
        await_sessions(&mut a, true, &[("tiny-dense", held)], "the turn ran anyway");
        // the session is reserved now: the next turn asks for nothing
        say(&mut a, "are you there");
        assert!(a.mem_warn.is_none() && a.chat.conv.turns.len() == 2, "{}", a.status);
        await_sessions(&mut a, true, &[("tiny-dense", held)], "still the one session");
        let _ = std::fs::remove_dir_all(&a.report_dir);
    }

    /// A playground run holds one session, an arena run one per pane, at each model's own
    /// context length, from before the first token until the app has seen the run end;
    /// stopping the run, editing a slot or leaving the view ends them too. A pane whose
    /// session does not fit starts nothing and opens the dialog.
    #[test]
    fn panes_hold_one_session_each_while_their_run_lives() {
        let (probe, mut a) = lab_app(64 * GIB);
        let free = |n: u64| probe.update(|i| i.available_bytes = Some(n));
        let (dense, moe) = (session_bytes(&a, "tiny-dense", 0), session_bytes(&a, "tiny-moe", 0));
        a.max_tokens = 8;
        a.input.set("the wired is");

        // the playground: one pane
        key(&mut a, KeyCode::Char('1'));
        select_model(&mut a, "tiny-dense");
        key(&mut a, KeyCode::Enter);
        assert!(a.running());
        // not drained: the app has not seen the run end, so the pane's session is held
        await_sessions(&mut a, false, &[("tiny-dense", dense)], "the playground run");
        wait(&mut a);
        assert!(a.panes[0].gen_count() > 0);
        await_sessions(&mut a, true, &[], "the playground run ended");

        // the arena: one per pane, the same model twice included
        key(&mut a, KeyCode::Tab);
        assert_eq!(a.view, View::Arena);
        a.arena_set_model(0, "tiny-dense");
        a.arena_set_model(1, "tiny-moe");
        a.arena_add("tiny-dense");
        key(&mut a, KeyCode::Enter);
        assert!(a.running() && a.mem_warn.is_none(), "{}", a.status);
        let three = [("tiny-dense", dense), ("tiny-dense", dense), ("tiny-moe", moe)];
        await_sessions(&mut a, false, &three, "the arena run");
        wait(&mut a);
        assert!(a.panes[..3].iter().all(|p| p.gen_count() > 0));
        await_sessions(&mut a, true, &[], "the arena run ended");

        // stopped by the user
        key(&mut a, KeyCode::Enter);
        await_sessions(&mut a, false, &three, "the second arena run");
        key(&mut a, KeyCode::Esc);
        assert!(!a.running());
        await_sessions(&mut a, false, &[], "the run was stopped");
        // a slot given another model
        key(&mut a, KeyCode::Enter);
        await_sessions(&mut a, false, &three, "the third arena run");
        a.arena_set_model(2, "tiny-moe");
        assert!(!a.running());
        await_sessions(&mut a, false, &[], "a slot changed its model");
        // the view left
        key(&mut a, KeyCode::Enter);
        await_sessions(&mut a, false, &[("tiny-dense", dense), ("tiny-moe", moe), ("tiny-moe", moe)], "the fourth arena run");
        key(&mut a, KeyCode::Tab);
        assert_eq!(a.view, View::Playground);
        await_sessions(&mut a, false, &[], "the arena was left");

        // two panes on one model, room for one session: the models are loaded already, so
        // it is the second pane's session the governor refuses
        key(&mut a, KeyCode::Tab);
        a.arena_remove(2);
        a.arena_set_model(1, "tiny-dense");
        free(2 * dense - 1);
        key(&mut a, KeyCode::Enter);
        lab_wait(&mut a, "the refused pane", |a| a.mem_warn.is_some() || !a.running());
        let w = a.mem_warn.as_ref().expect("the second session does not fit: the dialog comes up");
        assert!(matches!(w.pending, super::arena::MemPending::Arena));
        let refusal = w.assessment.as_ref().unwrap();
        assert_eq!(refusal["assessment"]["plan"], "arena pane B on tiny-dense");
        assert_eq!(refusal["assessment"]["needed_bytes"].as_u64(), Some(dense));
        assert!(!a.running() && a.panes.iter().all(|p| p.gen_count() == 0), "nothing was generated");
        await_sessions(&mut a, true, &[], "the refused run holds nothing");
        // "this run" runs it past the check
        key(&mut a, KeyCode::Char('1'));
        assert!(a.running());
        await_sessions(&mut a, false, &[("tiny-dense", dense), ("tiny-dense", dense)], "the run started anyway");
        wait(&mut a);
        assert!(a.panes[..2].iter().all(|p| p.gen_count() > 0));
        await_sessions(&mut a, true, &[], "and ended");
        assert_eq!(lab_resources(&a, &a.arena_scope)["effective_policy"], "enforce", "this run set no lasting scope");
        let _ = std::fs::remove_dir_all(&a.report_dir);
    }

    fn copy_tree(from: &std::path::Path, to: &std::path::Path) {
        std::fs::create_dir_all(to).unwrap();
        for e in std::fs::read_dir(from).unwrap() {
            let e = e.unwrap();
            let dest = to.join(e.file_name());
            if e.file_type().unwrap().is_dir() {
                copy_tree(&e.path(), &dest);
            } else {
                std::fs::copy(e.path(), &dest).unwrap();
            }
        }
    }

    /// Writes a model's weights again with one tensor negated, as a new export would: the
    /// same names and shapes, other values, a later file time.
    fn reexport(dir: &std::path::Path, stamp: u64) {
        let path = dir.join("model.safetensors");
        let mut bytes = std::fs::read(&path).unwrap();
        let n = u64::from_le_bytes(bytes[..8].try_into().unwrap()) as usize;
        let header: Value = serde_json::from_slice(&bytes[8..8 + n]).unwrap();
        let t = &header["tok_emb.weight"];
        assert_eq!(t["dtype"], "F32");
        let (from, to) = (t["data_offsets"][0].as_u64().unwrap() as usize, t["data_offsets"][1].as_u64().unwrap() as usize);
        for i in (8 + n + from..8 + n + to).step_by(4) {
            bytes[i + 3] ^= 0x80;
        }
        std::fs::write(&path, &bytes).unwrap();
        let f = std::fs::File::options().write(true).open(&path).unwrap();
        f.set_modified(std::time::SystemTime::now() + Duration::from_secs(60 * stamp)).unwrap();
    }

    /// An export written again under the same ID is loaded again, without a rescan: the
    /// views key their handles by directory and file time, and let go of the old weights.
    #[test]
    fn a_model_exported_again_is_reloaded() {
        let root = lab_tmp("reexport");
        copy_tree(&tiny_root(), &root);
        let probe = Arc::new(FixedProbe::machine(64 * GIB, 64 * GIB, 8));
        let cfg = GovernorConfig { headroom_bytes: Some(0), safety_factor: 1.0, worker_overhead_bytes: 0, probe_ttl_ms: 0, ..Default::default() };
        let mut a = App::with_ctx(Ctx::open_with(root.clone(), Governor::new(probe, cfg, None)).unwrap()).unwrap();
        a.report_dir = root.join("reports");
        select_model(&mut a, "tiny-dense");
        let dir = a.selected().unwrap().dir.clone();
        assert!(dir.starts_with(&root));
        a.max_tokens = 8;
        a.input.set("the wired is");
        let handle = |a: &App| {
            let c = a.cache.lock().unwrap();
            assert_eq!(c.len(), 1, "one handle per model, not one per export");
            c.values().next().unwrap().clone()
        };
        let run = |a: &mut App| {
            key(a, KeyCode::Enter);
            wait(a);
            assert!(a.panes[0].gen_count() > 0, "{}", a.status);
            a.panes[0].toks.iter().map(|t| (t.stat.id, t.stat.logprob)).collect::<Vec<_>>()
        };
        let first = run(&mut a);
        let m1 = handle(&a);
        assert_eq!(run(&mut a), first, "same seed, same weights: the same tokens");
        assert!(Arc::ptr_eq(&m1, &handle(&a)), "an unchanged export is not loaded twice");

        reexport(&dir, 1);
        let second = run(&mut a);
        let m2 = handle(&a);
        assert!(!Arc::ptr_eq(&m1, &m2), "the new export was loaded");
        assert_ne!(second, first, "and it is the one that ran");
        assert_eq!(a.ctx.loaded().len(), 1, "the context holds the new export only");
        await_sessions(&mut a, true, &[], "the run ended");
        assert_eq!(Arc::strong_count(&m1), 1, "nothing in the app holds the old weights");
        drop(m1);

        // the chat: a session opened on the old export is not carried over to the new one
        key(&mut a, KeyCode::Char('c'));
        a.chat.conv.cfg.reply_cap = 32;
        say(&mut a, "hello lain");
        let held = session_bytes(&a, "tiny-dense", a.chat.conv.cfg.ctx_cap);
        await_sessions(&mut a, true, &[("tiny-dense", held)], "the chat session");
        assert!(Arc::ptr_eq(&m2, &handle(&a)));
        reexport(&dir, 2);
        say(&mut a, "hello again");
        let m3 = handle(&a);
        assert!(!Arc::ptr_eq(&m2, &m3), "the chat loaded the new export");
        let t = a.chat.conv.turns.last().unwrap();
        assert!(t.notice.is_none() && t.stats.reused == 0, "its KV was primed from scratch");
        await_sessions(&mut a, true, &[("tiny-dense", held)], "one session, on the new export");
        assert_eq!(a.ctx.loaded().len(), 1);
        assert_eq!(Arc::strong_count(&m2), 1, "the old session went with the old weights");
        drop(a);
        let _ = std::fs::remove_dir_all(&root);
    }

    // ---- memory-guard warnings on the status line ---------------------------------------

    /// As `lab_app`, in the playground, with `warn` as the environment's policy: a load
    /// that does not fit goes ahead with a warning.
    fn warn_app(available: u64) -> (Arc<FixedProbe>, App) {
        let probe = Arc::new(FixedProbe::machine(64 * GIB, available, 8));
        let cfg = GovernorConfig { headroom_bytes: Some(0), safety_factor: 1.0, worker_overhead_bytes: 0, probe_ttl_ms: 0, ..Default::default() };
        let ctx = Ctx::open_with(tiny_root(), Governor::new(probe.clone(), cfg, Some(Policy::Warn))).unwrap();
        let mut a = App::with_ctx(ctx).unwrap();
        a.report_dir = lab_tmp("warn-reports");
        (probe, a)
    }

    #[test]
    fn a_warning_is_one_readable_status_line() {
        let probe = Arc::new(FixedProbe::machine(64 * GIB, 1 << 20, 8));
        let gov = Governor::new(probe.clone(), GovernorConfig::default(), Some(Policy::Warn));
        let plan = lain_eval::resources::Plan::new("load tiny-dense").item(lain_eval::resources::Kind::Model, "tiny-dense", 3 * GIB);
        let v = gov.preflight(&plan, &Overrides::none());
        assert!(v.is_warn(), "{}", v.message());
        let line = warning_line(v.message());
        assert!(line.starts_with("memory guard: load tiny-dense is short by ") && line.ends_with("; going ahead (policy warn), it may swap"), "{line}");
        assert!(line.contains("GiB") && line.len() < 110, "the shortfall is on the line and the line fits a terminal: {line}");
        // the governor could not tell what is available: no shortfall to name, shown whole
        probe.update(|i| i.available_bytes = None);
        let gov = Governor::new(probe.clone(), GovernorConfig::default(), Some(Policy::Warn));
        let v = gov.preflight(&plan, &Overrides::none());
        assert!(v.is_warn() && v.report().shortfall_bytes.is_none());
        assert_eq!(warning_line(v.message()), v.message());
        assert_eq!(warning_line("anything else"), "anything else");
    }

    /// While the TUI runs, a `warn` verdict's text is shown on the status line instead of
    /// being written to stderr across the screen: the sink `run` installs hands it to the
    /// app from whatever thread raised it. A worker's progress line does not replace it; a
    /// key's feedback does. Dropping the sink gives stderr back.
    ///
    /// The sink is process-wide, so the whole of it is one test, and it only looks for its
    /// own lines.
    #[test]
    fn memory_guard_warnings_are_shown_on_the_status_line_while_the_tui_runs() {
        let (probe, mut a) = warn_app(64 * GIB);
        let sink = WarningSink::install(&a.mem_warnings);

        // 1. from another thread, as a worker's load raises it
        let marker = "Memory guard: \"marker-7c1 load\" (1 item) needs 3.3 GiB new, but only 1.0 MiB is available without swapping (64.0 GiB RAM): short by 3.3 GiB. Running it risks thrashing to swap or an out-of-memory kill. Going ahead because the policy is \"warn\" (from environment).";
        std::thread::spawn(move || guard::emit_warning(marker)).join().unwrap();
        assert_eq!(a.mem_warnings.lock().unwrap().len(), 1, "the sink was given the message");
        pump(&mut a);
        assert!(a.mem_warnings.lock().unwrap().is_empty());
        assert_eq!(a.status, "memory guard: marker-7c1 load is short by 3.3 GiB; going ahead (policy warn), it may swap");
        assert!(a.needs_draw(), "a warning redraws the screen");
        assert!(screen(&mut a, 120, 30).contains("memory guard: marker-7c1 load is short by 3.3 GiB"), "{}", screen(&mut a, 120, 30));
        // several in one pass: the last one, and how many more
        guard::emit_warning(marker);
        guard::emit_warning(&marker.replace("marker-7c1", "marker-7c2"));
        pump(&mut a);
        assert!(a.status.starts_with("memory guard: marker-7c2 load is short by") && a.status.ends_with("(+1 more)"), "{}", a.status);
        // the progress lines of the run that was current when it was raised do not replace
        // it; a later run's do, and so does a key's feedback
        a.job = Some(Job { id: 77, kind: JobKind::Playground, cancel: Arc::new(AtomicBool::new(false)), holds: RunHolds::default() });
        guard::emit_warning(&marker.replace("marker-7c1", "marker-7c4"));
        pump(&mut a);
        let shown = a.status.clone();
        assert!(shown.starts_with("memory guard: marker-7c4 load is short by"), "{shown}");
        for line in ["loading tiny-dense …", "generating"] {
            a.tx.send(Msg::Status(77, line.into())).unwrap();
            pump(&mut a);
            assert_eq!(a.status, shown, "{line:?} of the warned run does not replace the warning");
        }
        a.job = Some(Job { id: 78, kind: JobKind::Playground, cancel: Arc::new(AtomicBool::new(false)), holds: RunHolds::default() });
        a.tx.send(Msg::Status(78, "loading tiny-moe …".into())).unwrap();
        pump(&mut a);
        assert_eq!(a.status, "loading tiny-moe …", "the next run's progress is shown");
        a.job = None;
        guard::emit_warning(marker);
        pump(&mut a);
        assert!(a.status.contains("marker-7c1"));
        key(&mut a, KeyCode::Char('n'));
        assert!(!a.status.contains("marker"), "{}", a.status);
        key(&mut a, KeyCode::Char('n'));

        // 2. a real run under policy `warn` that does not fit: the load and the session are
        // let through, and the warning is on the status line, where the run's own
        // "loading" / "generating" never replace it
        probe.update(|i| i.available_bytes = Some(1));
        select_model(&mut a, "tiny-dense");
        a.max_tokens = 48;
        a.input.set("the wired is");
        key(&mut a, KeyCode::Enter);
        assert!(a.running());
        let (mut shown, mut worker_line_after) = (false, false);
        let t0 = Instant::now();
        while a.running() {
            pump(&mut a);
            // the pass that takes the warning ends with it on the status line, whatever
            // else arrived in that pass
            shown |= a.status.starts_with("memory guard: ") && a.status.contains(" is short by ");
            worker_line_after |= shown && (a.status == "generating" || a.status.starts_with("loading "));
            std::thread::sleep(Duration::from_millis(1));
            assert!(t0.elapsed() < Duration::from_secs(120), "the run did not end (status: {})", a.status);
        }
        assert!(a.panes[0].gen_count() > 0, "the run went ahead: {}", a.status);
        assert!(shown, "the warning of the run was on the status line (status now: {})", a.status);
        assert!(!worker_line_after, "\"loading\" / \"generating\" did not replace it");
        assert!(a.mem_warnings.lock().unwrap().is_empty());
        // the run's own end replaces it, as any status that is not a worker's progress
        assert!(a.status.starts_with("finished: ") || a.status.starts_with("memory guard: "), "{}", a.status);
        await_sessions(&mut a, true, &[], "the run ended");

        // 3. the sink is gone with the guard: warnings are written to stderr again
        drop(sink);
        guard::emit_warning("marker-7c3: to stderr, the terminal is the shell's again");
        assert!(a.mem_warnings.lock().unwrap().is_empty(), "nothing reaches the app after the sink is dropped");
        pump(&mut a);
        assert!(!a.status.contains("marker-7c3"));
        let _ = std::fs::remove_dir_all(&a.report_dir);
    }

    // ---- the lab keys A4 added: hints, help, menu ------------------------------------------

    /// `b` (browse) in the form, `↓` in a path's text box, `q` (FP32 <-> N64) and `a` (add a
    /// site) in the result are on the hints line of their focus, in the help overlay and in
    /// the F1 menu, and each of them does what the key does. A menu entry of one pane sends
    /// its key in that pane: in the op browser a letter would be typed into the filter.
    #[test]
    fn lab_browse_sweep_and_site_keys_are_in_the_hints_the_help_and_the_menu() {
        let (_p, mut a) = lab_app(32 * GIB);
        let hint = |a: &mut App, f: Focus, keys: &str| {
            a.focus = f;
            ui::hints(a).into_iter().find(|h| h.keys == keys).map(|h| (h.label, h.key))
        };
        let none = KeyModifiers::NONE;
        assert_eq!(hint(&mut a, Focus::LabForm, "b"), Some(("browse".to_string(), Some((KeyCode::Char('b'), none)))));
        assert_eq!(hint(&mut a, Focus::LabEdit, "↓"), Some(("browse".to_string(), Some((KeyCode::Down, none)))));
        assert_eq!(hint(&mut a, Focus::LabResult, "q"), Some(("FP32 ↔ N64".to_string(), Some((KeyCode::Char('q'), none)))));
        assert_eq!(hint(&mut a, Focus::LabResult, "a"), Some(("add site".to_string(), Some((KeyCode::Char('a'), none)))));
        // not where the key means something else: the op browser filters on letters
        assert_eq!((hint(&mut a, Focus::Normal, "b"), hint(&mut a, Focus::Normal, "q"), hint(&mut a, Focus::LabForm, "q"), hint(&mut a, Focus::LabResult, "b")), (None, None, None, None));
        // on screen: the hints line of a wide terminal, and the help overlay
        a.focus = Focus::LabForm;
        assert!(screen(&mut a, 220, H).contains("b browse"), "{}", screen(&mut a, 220, H));
        a.focus = Focus::LabResult;
        let text = screen(&mut a, 220, H);
        assert!(text.contains("q FP32 ↔ N64") && text.contains("a add site"), "{text}");
        let help = a.help_rows();
        assert!(help.iter().any(|(k, h)| *k == "b" && h.contains("directory browser") && h.contains("Space folds")), "{help:?}");
        assert!(help.iter().any(|(k, h)| *k == "q" && h.contains("FP32 and N64") && h.contains("adds a site") && h.contains("as a term")));
        // the hint is a button that sends the key in the focus it is shown in
        lab_goto(&mut a, "flags_list");
        let ledger = a.lab.form.rows().iter().position(|r| a.lab.form.name(&r.path) == "ledger").unwrap();
        a.focus = Focus::LabForm;
        a.lab.form_sel = ledger;
        let _ = screen(&mut a, 220, H);
        let rect = a.regions.borrow().hits.iter().rev().find(|(_, h)| *h == Hit::Hint(KeyCode::Char('b'), none)).map(|(r, _)| *r).expect("the b hint is a button");
        mouse(&mut a, MouseEventKind::Down(MouseButton::Left), rect.x, rect.y);
        assert!(a.lab.browser.is_some(), "a click on the hint opens the browser: {}", a.status);
        key(&mut a, KeyCode::Esc);
        assert!(a.lab.browser.is_none());

        // the menu: the three entries, each run from the op browser
        let entry = |a: &App, label: &str| a.menu_items().iter().position(|i| i.label == label).unwrap_or_else(|| panic!("no menu entry {label:?}"));
        let choose = |a: &mut App, label: &str| {
            a.focus = Focus::Normal;
            let i = entry(a, label);
            key(a, KeyCode::F(1));
            assert_eq!(a.menu, Some(0));
            for _ in 0..i {
                key(a, KeyCode::Down);
            }
            key(a, KeyCode::Enter);
            assert_eq!(a.menu, None);
        };
        key(&mut a, KeyCode::F(1));
        let text = screen(&mut a, W, H);
        key(&mut a, KeyCode::Esc);
        for label in ["Browse for a path (selected form field)", "Sweep: FP32 ↔ N64", "Projection: add a site to the scatter"] {
            let i = entry(&a, label);
            assert!(text.contains(label), "the menu lists {label:?}\n{text}");
            assert!(a.keymap.iter().any(|r| r.keys == a.menu_items()[i].key && r.menu == label));
        }
        let filter = a.lab.filter.clone();
        assert_eq!(filter, "flags_list");
        choose(&mut a, "Browse for a path (selected form field)");
        assert!(a.lab.browser.is_some(), "the entry opened the browser on the selected path field: {}", a.status);
        assert_eq!((a.lab.filter.as_str(), a.lab.form.op.as_str(), a.focus), ("flags_list", "flags_list", Focus::LabForm), "nothing was typed into the filter");
        key(&mut a, KeyCode::Esc);
        // on a field that is no path the entry says so, as the key does
        a.lab.form_sel = 0;
        choose(&mut a, "Browse for a path (selected form field)");
        assert!(a.lab.browser.is_none() && a.status.starts_with("b browses for a path field"), "{}", a.status);
        assert_eq!(a.lab.filter, "flags_list");
        // the result entries act in the result pane; with no sweep and no projection on
        // screen they change nothing but the status
        choose(&mut a, "Projection: add a site to the scatter");
        assert_eq!((a.focus, a.lab.filter.as_str()), (Focus::LabResult, "flags_list"));
        assert!(a.status.starts_with("a adds a site to the scatter"), "{}", a.status);
        choose(&mut a, "Sweep: FP32 ↔ N64");
        assert_eq!((a.focus, a.lab.filter.as_str(), a.lab.form.op.as_str()), (Focus::LabResult, "flags_list", "flags_list"));
        // the Ctrl entries are sent in key mode, as they always were
        a.lab.form_sel = 0;
        choose(&mut a, "Selected field: form ↔ raw JSON");
        assert_eq!((a.lab.filter.as_str(), a.lab.form.rows().len()), ("flags_list", 1), "the whole form as raw JSON");
        choose(&mut a, "Selected field: form ↔ raw JSON");
        assert_eq!(a.lab.filter, "flags_list");
        // ↓ in the text box of a path field opens the browser on what is typed
        a.focus = Focus::LabForm;
        a.lab.form_sel = a.lab.form.rows().iter().position(|r| a.lab.form.name(&r.path) == "ledger").expect("the ledger field");
        key(&mut a, KeyCode::Enter);
        assert_eq!(a.focus, Focus::LabEdit);
        key(&mut a, KeyCode::Down);
        assert!(a.lab.browser.is_some(), "{}", a.status);
        key(&mut a, KeyCode::Esc);
        let _ = std::fs::remove_dir_all(&a.report_dir);
    }
}
