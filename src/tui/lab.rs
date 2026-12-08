//! The lab view: one generic front end for every operation in `ops::OPS`. Left, the op
//! browser (grouped as docs/mcp.md groups the ops, filtered by typing); middle, an argument
//! form generated from the op's JSON Schema (`lab_form`) over the jobs panel; right, the
//! result, which opens on its summary and is otherwise drawn by the renderer its `schema`
//! string selects (`lab_render`). From 160 columns the jobs have a column of their own
//! beside the result; below 100 the op browser is a popup, up while it has the focus.
//!
//! The view implements no tool: it builds an argument object, runs the op through the
//! registry on a worker thread (sync ops) or the job manager (job ops), and shows what
//! comes back. A governor refusal opens the memory dialog (`arena::MemWarn`).
//!
//! Drawing follows the frame's conventions (`widgets`): a section is a title or a header
//! rule, never a box; only the popups (the model picker, the directory browser, the narrow
//! op browser) are boxed. The strip under the view is the shell's, from the action table.

use super::arena::{MemCheck, MemPending, MemWarn};
use super::lab_form::{self, Form, Kind};
use super::lab_render::{self, Ask, Cx, ResultView};
use super::mouse::{Hit, InputBox, LabHit, Scroll, Tip};
use super::theme::{fg, Role};
use super::ui::{self, fit, rfit, sp};
use super::{glyph, widgets, App, Cols, Focus, LineEdit};
use crossterm::event::{KeyCode, KeyEvent, KeyModifiers};
use tachibana::ops::jobs::{Job, JobState};
use tachibana::ops::{self, guard, Ctx, JobCtl, OpDef, OpKind};
use tachibana::resources::{human, SessionScope};
use ratatui::layout::Rect;
use ratatui::style::{Modifier, Style};
use ratatui::text::{Line, Span};
use ratatui::widgets::Paragraph;
use ratatui::Frame;
use serde_json::{json, Value};
use std::cell::RefCell;
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::mpsc::{channel, Receiver, Sender};
use std::sync::Arc;
use std::time::{Duration, Instant};
use unicode_width::UnicodeWidthStr;

/// The panes, as `Scroll::Lab` and `LabHit::Pane` name them.
pub const OPS: u8 = 0;
pub const FORM: u8 = 1;
pub const RESULT: u8 = 2;
pub const JOBS: u8 = 3;

/// The groups of the op browser, in the order they are listed. The Tools menu has one entry
/// per group that holds an op (`keymap.rs` reads this list), so a name here is a menu label.
pub const GROUPS: [&str; 15] = ["Operations", "Eval suite", "Precision", "Bulk and distill", "Model diff and watch", "Chat lab", "RL", "Corpus", "Trace", "Steer", "Latent", "Adapters", "Other tools", "Memory governor", "Settings"];

/// The group an op is listed under: the tables of docs/mcp.md (operations, wrapped library
/// tools, memory governor, adapters, settings), the wrapped tools split by the tool's doc.
/// Only the grouping reads names; an op nobody placed is listed under "Other tools".
pub fn group_of(name: &str) -> usize {
    const CORE: [&str; 18] = ["models", "model_info", "tokenize", "generate", "compare", "score", "verify", "eval", "bench", "chat_script", "chat_open", "chat_send", "chat_state", "chat_edit", "chat_close", "job_status", "job_cancel", "jobs"];
    let p = |s: &str| name.starts_with(s);
    if CORE.contains(&name) {
        0
    } else if p("resources") || matches!(name, "models_loaded" | "model_unload") {
        13
    } else if p("settings_") {
        // settings_get, settings_set, settings_write
        14
    } else if p("adapter") {
        // adapter_load, adapters, adapter_unload, adapter_route (docs/lora.md)
        11
    } else if p("suite") {
        1
    } else if p("precision") {
        2
    } else if p("bulk") || matches!(name, "prompt_matrix" | "distill_dump") {
        3
    } else if matches!(name, "model_diff" | "watch") {
        4
    } else if p("chat_") || matches!(name, "scenario" | "recall" | "gates" | "budget") {
        5
    } else if p("rl_") {
        6
    } else if p("corpus") {
        7
    } else if p("trace") || name == "probe_sites" {
        8
    } else if p("neuron") || p("steer") || p("moe") {
        9
    } else if p("latent") {
        10
    } else {
        12
    }
}

/// A sync op running on a worker thread.
pub struct Run {
    pub id: u64,
    pub op: &'static str,
    pub ctl: Arc<JobCtl>,
    pub started: Instant,
}

enum Out {
    Result(Value),
    Refused(Value),
    Cancelled,
    Failed(String),
}

enum LabMsg {
    /// `merge`: the result is added to the one shown (another site of a projection).
    Done { id: u64, op: &'static str, args: Value, out: Out, merge: bool },
    Submitted { op: &'static str, args: Value, job: Arc<Job> },
    Resources(Value),
}

/// What the edit box is for.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Editing {
    Field,
    Save,
    Load,
    /// A result file or a job directory to open.
    Open,
    /// A model ID or directory typed into the picker.
    PickText,
    /// A site of the same store, to add to the scatter of a projection.
    Site,
}

pub struct Picker {
    pub path: Vec<usize>,
    pub multi: bool,
    pub sel: usize,
}

/// Where the directory browser puts the path that is picked.
#[derive(Debug, Clone, PartialEq)]
pub enum BrowseFor {
    /// A path field of the form.
    Field(Vec<usize>),
    /// The edit box (a path being typed: a field, a form file, a result file).
    Edit,
}

#[derive(Debug, Clone, PartialEq)]
pub struct BrowseEntry {
    pub name: String,
    pub dir: bool,
}

/// The directory browser: a list of one directory, to pick a file or a directory from
/// instead of typing its path. It only reads (`read_dir`): nothing is created, renamed or
/// removed, and a directory that does not exist yet is typed after picking its parent.
pub struct Browser {
    pub dir: PathBuf,
    /// The entries of `dir`: directories first, then files, each by name.
    pub entries: Vec<BrowseEntry>,
    /// The selected row: 0 is "this directory", 1 is `..`, then the entries.
    pub sel: usize,
    /// Names starting with a dot are listed.
    pub hidden: bool,
    pub target: BrowseFor,
    /// Why the directory could not be read.
    pub error: Option<String>,
    /// Where `~` returns to: the models root.
    pub root: PathBuf,
}

/// Rows above the entries: "this directory" and `..`.
pub const BROWSE_HEAD: usize = 2;

impl Browser {
    /// Opens on the directory `text` names: itself when it is a directory, else the
    /// nearest directory above it that exists (a file is selected in its directory).
    /// Empty text opens on `root`. A relative path is taken from the working directory
    /// when its first part exists there, else from `root`.
    pub fn open(text: &str, root: &Path, target: BrowseFor) -> Browser {
        let t = text.trim();
        let mut b = Browser { dir: root.to_path_buf(), entries: Vec::new(), sel: 0, hidden: false, target, error: None, root: root.to_path_buf() };
        let mut select: Option<String> = None;
        if !t.is_empty() {
            let p = tachibana::registry::expand_home(t);
            // a relative path that does not start in the working directory is one under the root
            let here = p.components().next().map(|c| Path::new(c.as_os_str()).exists()).unwrap_or(false);
            let p = if p.is_relative() && !here { root.join(&p) } else { p };
            let mut below: Option<&Path> = None;
            for a in p.ancestors() {
                if a.as_os_str().is_empty() {
                    break;
                }
                if a.is_dir() {
                    b.dir = a.to_path_buf();
                    select = below.and_then(|c| c.file_name()).and_then(|n| n.to_str()).map(String::from);
                    break;
                }
                below = Some(a);
            }
        }
        b.hidden = select.as_deref().map(|n| n.starts_with('.')).unwrap_or(false);
        b.read(select.as_deref());
        b
    }

    /// Reads `dir` again; the entry called `select` (when it is there) becomes the
    /// selected row, else "this directory".
    fn read(&mut self, select: Option<&str>) {
        self.entries.clear();
        self.error = None;
        match std::fs::read_dir(&self.dir) {
            Ok(rd) => {
                for e in rd.filter_map(|e| e.ok()) {
                    let Ok(name) = e.file_name().into_string() else { continue };
                    if name.starts_with('.') && !self.hidden {
                        continue;
                    }
                    self.entries.push(BrowseEntry { dir: e.path().is_dir(), name });
                }
                self.entries.sort_by(|a, b| b.dir.cmp(&a.dir).then_with(|| a.name.to_lowercase().cmp(&b.name.to_lowercase())).then_with(|| a.name.cmp(&b.name)));
            }
            Err(e) => self.error = Some(format!("{e}")),
        }
        self.sel = select.and_then(|n| self.entries.iter().position(|e| e.name == n)).map(|i| i + BROWSE_HEAD).unwrap_or(0);
    }

    pub fn rows(&self) -> usize {
        BROWSE_HEAD + self.entries.len()
    }

    fn enter(&mut self, dir: PathBuf) {
        self.dir = dir;
        self.read(None);
    }

    /// To the parent directory, with the directory just left selected.
    fn up(&mut self) {
        let from = self.dir.file_name().and_then(|n| n.to_str()).map(String::from);
        if let Some(parent) = self.dir.parent().map(Path::to_path_buf) {
            self.dir = parent;
            if from.as_deref().map(|n| n.starts_with('.')).unwrap_or(false) {
                self.hidden = true;
            }
            self.read(from.as_deref());
        }
    }

    /// The path of row `i`, and whether it is a directory.
    fn row_path(&self, i: usize) -> Option<(PathBuf, bool)> {
        match i {
            0 => Some((self.dir.clone(), true)),
            1 => self.dir.parent().map(|p| (p.to_path_buf(), true)),
            _ => self.entries.get(i - BROWSE_HEAD).map(|e| (self.dir.join(&e.name), e.dir)),
        }
    }
}

/// One row of the jobs panel.
#[derive(Debug, Clone)]
pub struct JobRow {
    pub id: String,
    pub op: String,
    pub state: String,
    pub done: usize,
    pub total: usize,
    pub label: String,
    pub waiting: String,
    pub elapsed: f64,
    pub out_dir: Option<String>,
    /// A sync run (its run ID), not a job.
    pub sync: Option<u64>,
}

pub struct LabUi {
    /// Every op of the registry, by group, then in registry order.
    pub ops: Vec<&'static OpDef>,
    pub filter: String,
    /// The one group of `GROUPS` the browser lists (an entry of the Tools menu opened it);
    /// typing a filter or `Esc` lists every op again.
    pub group: Option<usize>,
    /// Index into the filtered list.
    pub sel: usize,
    pub form: Form,
    pub form_sel: usize,
    /// The pane the keyboard was in when the lab was last left: it comes back there. None
    /// before the first visit, which opens on the op browser.
    pub left_in: Option<Focus>,
    /// Arguments typed so far, per op, kept while another op is selected.
    saved: HashMap<&'static str, Value>,
    pub edit: LineEdit,
    pub editing: Option<Editing>,
    edit_from: Focus,
    pub picker: Option<Picker>,
    /// The directory browser, while it is open.
    pub browser: Option<Browser>,
    /// The run started last: the op and the argument object, as handed to the registry.
    pub sent: Option<(&'static str, Value)>,
    pub result: Option<ResultView>,
    /// The selected op's summary and schema, shown while there is no result.
    pub info: ResultView,
    pub runs: Vec<Run>,
    pub job_sel: usize,
    /// The job whose result opens by itself when it finishes.
    follow: Option<String>,
    /// A run asked from a row of the result (a re-query): its ID and the section it was
    /// asked from, which its result opens on in place of the summary.
    reopen: Option<(u64, String)>,
    /// Arguments of the lab's jobs, for the result's labels and re-queries.
    job_args: HashMap<String, Value>,
    /// The lab tab's memory-guard scope ("this session" in the dialog).
    pub scope: SessionScope,
    /// The last `resources` result.
    pub res: Option<Value>,
    res_at: Option<Instant>,
    res_pending: bool,
    tx: Sender<LabMsg>,
    rx: Receiver<LabMsg>,
    next_run: u64,
    jobs_print: String,
    /// Rows of finished jobs: a finished job's status is not read again (it clones the
    /// result).
    done_rows: RefCell<HashMap<String, JobRow>>,
}

impl LabUi {
    pub fn new(ctx: &Ctx) -> LabUi {
        let mut list: Vec<&'static OpDef> = ops::OPS.iter().collect();
        list.sort_by_key(|o| group_of(o.name));
        let (tx, rx) = channel();
        let first = list[0];
        LabUi {
            ops: list,
            filter: String::new(),
            group: None,
            sel: 0,
            form: Form::new(first.name, &ops::op_schema(first)),
            form_sel: 0,
            left_in: None,
            saved: HashMap::new(),
            edit: LineEdit::default(),
            editing: None,
            edit_from: Focus::LabForm,
            picker: None,
            browser: None,
            sent: None,
            result: None,
            info: info_view(first),
            runs: Vec::new(),
            job_sel: 0,
            follow: None,
            reopen: None,
            job_args: HashMap::new(),
            scope: ctx.governor.session("lab"),
            res: None,
            res_at: None,
            res_pending: false,
            tx,
            rx,
            next_run: 1,
            jobs_print: String::new(),
            done_rows: RefCell::new(HashMap::new()),
        }
    }

    /// The ops the filter leaves: those whose name contains it, else those whose summary
    /// does; with no text typed, the ops of the one group asked for, else every op.
    pub fn visible(&self) -> Vec<&'static OpDef> {
        let f = self.filter.to_lowercase();
        if f.is_empty() {
            return match self.group {
                Some(g) => self.ops.iter().copied().filter(|o| group_of(o.name) == g).collect(),
                None => self.ops.clone(),
            };
        }
        let by_name: Vec<&'static OpDef> = self.ops.iter().copied().filter(|o| o.name.contains(&f)).collect();
        if !by_name.is_empty() {
            return by_name;
        }
        self.ops.iter().copied().filter(|o| o.summary.to_lowercase().contains(&f)).collect()
    }

    pub fn op(&self) -> Option<&'static OpDef> {
        ops::find_op(&self.form.op)
    }

    /// The result panel's content: the result, else the op's summary and schema.
    pub fn shown(&self) -> &ResultView {
        self.result.as_ref().unwrap_or(&self.info)
    }

    fn shown_mut(&mut self) -> &mut ResultView {
        match self.result.as_mut() {
            Some(r) => r,
            None => &mut self.info,
        }
    }
}

/// What the result panel holds before the op was run: one line, and the argument schema
/// the form is built from as its second tab. (What the op does is said once, in the form's
/// foot and in the op's balloon.)
fn info_view(op: &OpDef) -> ResultView {
    let mut v = ResultView::message(op.name, vec!["Run the op to see its result here.".into()], ops::op_schema(op));
    v.sections[0].name = "not run".into();
    v.sections[1].name = "argument schema".into();
    v
}

/// Completes a path as far as the directory's entries agree: one match is completed (a
/// directory gets its `/`), several are completed to their common prefix.
pub fn complete_path(text: &str) -> Option<String> {
    let (dir, stem) = match text.rfind('/') {
        Some(i) => (&text[..=i], &text[i + 1..]),
        None => ("", text),
    };
    let base = if dir.is_empty() { PathBuf::from(".") } else { tachibana::registry::expand_home(dir) };
    let mut names: Vec<String> = std::fs::read_dir(&base).ok()?.filter_map(|e| e.ok()).filter_map(|e| e.file_name().into_string().ok().map(|n| if e.path().is_dir() { format!("{n}/") } else { n })).filter(|n| n.starts_with(stem) && (!n.starts_with('.') || stem.starts_with('.'))).collect();
    names.sort();
    let first = names.first()?.clone();
    let common = names.iter().fold(first, |acc, n| acc.chars().zip(n.chars()).take_while(|(a, b)| a == b).map(|(a, _)| a).collect());
    (common.len() > stem.len()).then(|| format!("{dir}{common}"))
}

fn read_json(path: &Path) -> Result<Value, String> {
    let text = std::fs::read_to_string(path).map_err(|e| format!("reading {}: {e}", path.display()))?;
    serde_json::from_str(&text).map_err(|e| format!("{}: not JSON ({e})", path.display()))
}

/// Where a finished job's result is on disk, when it wrote one.
fn disk_result(result: &Value, out_dir: Option<&str>, job_id: &str) -> Option<PathBuf> {
    let art = result.get("artifacts");
    let mut cands: Vec<PathBuf> = ["result", "json"].iter().filter_map(|k| art.and_then(|a| a.get(*k)).and_then(|p| p.as_str()).map(PathBuf::from)).collect();
    if let Some(d) = out_dir {
        cands.push(Path::new(d).join(job_id).join("result.json"));
        cands.push(Path::new(d).join("result.json"));
    }
    cands.into_iter().find(|p| p.is_file())
}

impl App {
    fn lab_cx_view(&self, title: String, value: Value, args: Option<Value>) -> ResultView {
        let tok = self.tok.clone();
        let tok2 = self.tok.clone();
        let piece = move |id: u32| tok.decode(&[id]);
        let ids = move |s: &str| tok2.encode(s, true, false);
        ResultView::new(title, value, args, &Cx { piece: &piece, ids: &ids, args: None })
    }

    /// Shows a result in the result panel.
    pub(super) fn lab_show(&mut self, title: String, value: Value, args: Option<Value>) {
        self.lab.result = Some(self.lab_cx_view(title, value, args));
        self.dirty = true;
    }

    /// Adds a result to the one on screen: another site of a projection, as another layer
    /// of its scatter.
    fn lab_merge(&mut self, op: &str, value: &Value, args: &Value) {
        let (tok, tok2) = (self.tok.clone(), self.tok.clone());
        let piece = move |id: u32| tok.decode(&[id]);
        let ids = move |s: &str| tok2.encode(s, true, false);
        // the same run but for the site: another result may have been opened meanwhile
        let but_site = |v: &Value| {
            let mut v = v.clone();
            if let Some(spec) = v.get_mut("spec").and_then(|s| s.as_object_mut()) {
                spec.remove("site");
            }
            v
        };
        let added = match self.lab.result.as_mut() {
            Some(r) if r.args.as_ref().map(|a| but_site(a) == but_site(args)).unwrap_or(false) => r.add_layer(value, &Cx { piece: &piece, ids: &ids, args: None }),
            Some(_) => Err("the result on screen is not the run it was asked from".into()),
            None => Err("the result it belongs to was closed".into()),
        };
        self.status = match added {
            Ok(site) => format!("{op}: {site} added to the plot, in its own PC1 x PC2; coloured by layer (o changes)"),
            Err(e) => format!("{op}: not added: {e}"),
        };
        self.dirty = true;
    }

    /// `+` / `-` on a neighbour row: adds the row as a term (+1 / -1) to the form of the
    /// direction op, which becomes the form shown (the result stays). A direction form
    /// without terms takes the space, store and model of the result the row is from.
    fn lab_add_term(&mut self, weight: f64) {
        let Some((seed, term)) = self.lab.result.as_ref().and_then(|r| r.term(weight)) else {
            self.status = "+ / - add a row of a neighbour table (latent_neighbors, latent_direction) to a direction as a term".into();
            return;
        };
        let Some(op) = ops::find_op(lab_render::DIRECTION_OP) else { return };
        if self.lab.form.op != op.name {
            if let Some(prev) = self.lab.op() {
                let kept = self.lab.form.partial();
                self.lab.saved.insert(prev.name, kept);
            }
            let mut form = Form::new(op.name, &ops::op_schema(op));
            if let Some(v) = self.lab.saved.get(op.name).filter(|v| v.as_object().map(|o| !o.is_empty()).unwrap_or(false)) {
                form.load(v);
            }
            self.lab.form = form;
            self.lab.form_sel = 0;
            self.lab.info = info_view(op);
            self.lab.filter.clear();
            self.lab.group = None;
            if let Some(i) = self.lab.visible().iter().position(|o| o.name == op.name) {
                self.lab.sel = i;
            }
        }
        let mut args = self.lab.form.partial();
        if !args["spec"]["terms"].as_array().map(|t| !t.is_empty()).unwrap_or(false) {
            args = seed;
        }
        match args["spec"]["terms"].as_array_mut() {
            Some(t) => t.push(term),
            None => args["spec"]["terms"] = json!([term]),
        }
        self.lab.form.load(&args);
        let line = self.lab.form.find(&["spec", "terms"]).map(|n| n.sum_text()).unwrap_or_default();
        self.status = format!("{}: {line}   (the form holds it: Ctrl-R runs it)", op.name);
        self.dirty = true;
    }

    /// `a` on the scatter of a projection: asks for another site of the same store.
    fn lab_ask_site(&mut self) {
        match self.lab.result.as_ref().and_then(|r| r.overlay()) {
            Some((_, _, next)) => self.lab_begin_edit(Editing::Site, &next),
            None => self.status = "a adds a site to the scatter of a latent_project result run from this lab".into(),
        }
    }

    /// Runs the projection again for `site`, with the arguments of the run on screen, and
    /// adds its points to the scatter.
    fn lab_add_site(&mut self, site: &str) {
        let Some((name, mut args, _)) = self.lab.result.as_ref().and_then(|r| r.overlay()) else { return };
        let site = site.trim();
        if site.is_empty() {
            return;
        }
        if self.lab.result.as_ref().map(|r| r.sites.iter().any(|s| s == site)).unwrap_or(false) {
            self.status = format!("{site} is in the plot already");
            return;
        }
        args["spec"]["site"] = json!(site);
        if let Some(op) = ops::find_op(name) {
            self.lab_start_as(op, args, true);
        }
    }

    /// Selects the `i`-th op of the filtered list and builds its form from the schema the
    /// registry returns now; what was typed for the op before is loaded back.
    pub(super) fn lab_select(&mut self, i: usize) {
        let vis = self.lab.visible();
        let Some(op) = vis.get(i.min(vis.len().saturating_sub(1))).copied() else { return };
        self.lab.sel = i.min(vis.len().saturating_sub(1));
        if self.lab.form.op == op.name {
            return;
        }
        if let Some(prev) = self.lab.op() {
            let kept = self.lab.form.partial();
            self.lab.saved.insert(prev.name, kept);
        }
        self.lab_set_op(op);
    }

    fn lab_set_op(&mut self, op: &'static OpDef) {
        let mut form = Form::new(op.name, &ops::op_schema(op));
        if let Some(v) = self.lab.saved.get(op.name) {
            if v.as_object().map(|o| !o.is_empty()).unwrap_or(false) {
                form.load(v);
            }
        }
        self.lab.form = form;
        self.lab.form_sel = 0;
        self.lab.info = info_view(op);
        self.lab.result = None;
        if let Some(i) = self.lab.visible().iter().position(|o| o.name == op.name) {
            self.lab.sel = i;
        }
    }

    /// SEAM (`App::act` calls it for `Act::LabOp`: Model info, Check against the reference,
    /// Loaded models, Unload unused models, Browse the ledger, Resources). Opens the lab on
    /// the op `op` with every op listed and the form in front, and fills the form's `model`
    /// field with the highlighted model when the op has one and nothing was typed there.
    pub(super) fn lab_open_op(&mut self, op: &str) {
        self.switch_view(super::View::Lab);
        self.lab.filter.clear();
        self.lab.group = None;
        self.lab_filter_changed();
        let Some(i) = self.lab.visible().iter().position(|o| o.name == op) else { return };
        self.lab_select(i);
        self.focus = Focus::LabForm;
        let Some(model) = self.entries.get(self.sel).map(|e| e.id.clone()) else { return };
        if let Some(n) = self.lab.form.root.children.iter_mut().find(|c| c.key == "model" && c.kind == Kind::Model && !c.set && c.text.is_empty()) {
            n.text = model;
            n.set = true;
            if let Some(row) = self.lab.form.rows().iter().position(|r| self.lab.form.name(&r.path) == "model") {
                self.lab.form_sel = row;
            }
        }
    }

    /// SEAM (`App::act` calls it for `Act::LabGroup`: the Tools menu's entry of a group of
    /// `GROUPS`). Opens the lab with the op browser in front, listing the ops of that group
    /// only, the first of them selected (the selected op stays when it is one of them).
    pub(super) fn lab_open_group(&mut self, group: usize) {
        self.switch_view(super::View::Lab);
        self.lab.filter.clear();
        self.lab.group = (group < GROUPS.len() && self.lab.ops.iter().any(|o| group_of(o.name) == group)).then_some(group);
        self.lab_filter_changed();
        self.focus = Focus::Normal;
        if self.lab.group.is_some() {
            self.status = format!("{}: the operations of this group (typing or Esc lists every operation)", GROUPS[group]);
        }
    }

    /// Entering the view: the first snapshot of the governor's books, and what the lab
    /// holds on the status line (the shell shows the lab's own last message in its place
    /// when it has one: `App::switch_view`).
    pub(super) fn lab_enter(&mut self) {
        self.mem_refresh();
        self.status = format!("lab: {} operations in {} groups", self.lab.ops.len(), GROUPS.iter().enumerate().filter(|(g, _)| self.lab.ops.iter().any(|o| group_of(o.name) == *g)).count());
    }

    /// The memory-guard scope of the current view.
    pub(super) fn view_scope(&self) -> SessionScope {
        match self.view {
            super::View::Lab => self.lab.scope.clone(),
            super::View::Arena => self.arena_scope.clone(),
            _ => self.ctx.session.clone(),
        }
    }

    /// Reads the governor's books through the `resources` op, for the status line.
    pub(super) fn mem_refresh(&mut self) {
        let ctl = JobCtl::new("tui-resources").in_session(&self.view_scope());
        if let Ok(v) = ops::run_op(&self.ctx, "resources", json!({}), &ctl) {
            self.lab.res = Some(v);
        }
        self.lab.res_at = Some(Instant::now());
        self.dirty = true;
    }

    /// Sets (or with `None` clears) the memory-guard policy of a scope through the
    /// `resources_policy` op: `"session"` is the given view scope, `"process"` holds until
    /// the TUI exits.
    pub(super) fn mem_set_policy(&mut self, scope: &str, session: &SessionScope, policy: Option<&str>) {
        let ctl = JobCtl::new("tui-policy").in_session(session);
        if let Err(e) = ops::run_op(&self.ctx, "resources_policy", json!({"scope": scope, "policy": policy.unwrap_or("clear")}), &ctl) {
            self.status = format!("memory guard: {e:#}");
        }
        self.mem_refresh();
    }

    /// The status-bar toggle: the process policy, default -> off -> enforce -> default.
    /// (`warn` is not in the cycle. It can be set through `TACHIBANA_MEM_GUARD`, the
    /// `resources_policy` op or a call's `mem_guard`; its warnings are shown on the status
    /// line, see `App::warnings_drain`.)
    pub(super) fn mem_cycle(&mut self) {
        let now = self.lab.res.as_ref().and_then(|r| r["status"]["policy"]["process"].as_str().map(String::from));
        let next = match now.as_deref() {
            None => Some("off"),
            Some("off") => Some("enforce"),
            _ => None,
        };
        let scope = self.view_scope();
        self.mem_set_policy("process", &scope, next);
        self.mem_exit_ok = next == Some("off");
        self.status = match next {
            Some(p) => format!("memory guard: {p} until exit (every view, every job)"),
            None => "memory guard: the until-exit override is cleared".into(),
        };
    }

    // ---- running -------------------------------------------------------------------------

    /// Runs the selected op with the form's arguments.
    pub(super) fn lab_run(&mut self) {
        let Some(op) = self.lab.op() else { return };
        match self.lab.form.arguments() {
            Ok(args) => self.lab_start(op, args),
            Err(e) => self.status = format!("{}: not run: {e}", op.name),
        }
    }

    /// Starts an op off the UI thread: a sync op on a worker thread, a job op on the job
    /// manager. Both run under the lab tab's session scope.
    pub(super) fn lab_start(&mut self, op: &'static OpDef, args: Value) {
        self.lab_start_as(op, args, false);
    }

    /// As `lab_start`. With `merge`, the result of a sync op is added to the result on
    /// screen instead of replacing it. Returns the run's ID for a sync op.
    fn lab_start_as(&mut self, op: &'static OpDef, args: Value, merge: bool) -> Option<u64> {
        self.lab.sent = Some((op.name, args.clone()));
        let (ctx, scope, tx) = (self.ctx.clone(), self.lab.scope.clone(), self.lab.tx.clone());
        let mut started = None;
        match op.kind {
            OpKind::Sync => {
                let id = self.lab.next_run;
                started = Some(id);
                self.lab.next_run += 1;
                let ctl = Arc::new(JobCtl::new(format!("lab-{id}")).in_session(&scope));
                self.lab.runs.push(Run { id, op: op.name, ctl: ctl.clone(), started: Instant::now() });
                self.status = format!("{}: running", op.name);
                std::thread::spawn(move || {
                    let sent = args.clone();
                    let out = match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| ops::run_op(&ctx, op.name, args, &ctl))) {
                        Ok(Ok(v)) => Out::Result(v),
                        Ok(Err(e)) => match guard::refusal(&e) {
                            Some(a) => Out::Refused(guard::refusal_json(a)),
                            None if ops::is_cancelled(&e) => Out::Cancelled,
                            None => Out::Failed(format!("{e:#}")),
                        },
                        Err(_) => Out::Failed("the operation panicked".into()),
                    };
                    let _ = tx.send(LabMsg::Done { id, op: op.name, args: sent, out, merge });
                });
            }
            OpKind::Job => {
                self.status = format!("{}: submitting", op.name);
                std::thread::spawn(move || {
                    // the job's memory is planned from the arguments as the settings fill
                    // them (as the MCP server's jobs are); the lab keeps what was typed
                    let mut filled = args.clone();
                    ctx.prefill(op, &mut filled);
                    let job = ctx.jobs.submit_in(&ctx, op, filled, Some(scope));
                    let _ = tx.send(LabMsg::Submitted { op: op.name, args, job });
                });
            }
        }
        self.dirty = true;
        started
    }

    fn lab_refused(&mut self, op: &'static str, args: Value, refusal: Value) {
        let a = &refusal["assessment"];
        let check = MemCheck { need: a["needed_bytes"].as_u64().unwrap_or(0), limit: a["available_bytes"].as_u64().unwrap_or(0), items: vec![(a["plan"].as_str().unwrap_or(op).to_string(), a["needed_bytes"].as_u64().unwrap_or(0))] };
        self.status = format!("{op}: refused by the memory guard");
        self.mem_warn = Some(MemWarn { check, plan: Vec::new(), sel: 0, pending: MemPending::Lab { op, args }, assessment: Some(refusal) });
        self.dirty = true;
    }

    /// Worker results. Called from the event loop with the other channels, on the lab's own
    /// status line (`App::with_status_of`): a run that ends while another view is in front is
    /// still the lab's news, and is on screen when the lab comes back.
    pub(super) fn lab_drain(&mut self) {
        while let Ok(msg) = self.lab.rx.try_recv() {
            self.dirty = true;
            match msg {
                LabMsg::Done { id, op, args, out, merge } => {
                    self.lab.runs.retain(|r| r.id != id);
                    match out {
                        Out::Result(v) if merge => self.lab_merge(op, &v, &args),
                        Out::Result(v) => {
                            self.status = format!("{op}: done");
                            self.lab_show(op.to_string(), v, Some(args));
                            // a re-query stays on the section it was asked from
                            if let Some((_, name)) = self.lab.reopen.take_if(|(run, _)| *run == id) {
                                if let Some(r) = self.lab.result.as_mut() {
                                    if let Some(i) = r.sections.iter().position(|s| s.name == name) {
                                        r.set_tab(i);
                                    }
                                }
                            }
                        }
                        Out::Refused(r) => self.lab_refused(op, args, r),
                        Out::Cancelled => self.status = format!("{op}: cancelled"),
                        // a site that could not be added leaves the plot as it is
                        Out::Failed(e) if merge => self.status = format!("{op}: not added: {e}"),
                        Out::Failed(e) => {
                            self.status = format!("{op}: {e}");
                            self.lab.result = Some(ResultView::message(format!("{op} · failed"), vec![e.clone()], json!({"error": e, "arguments": args})));
                        }
                    }
                    self.mem_refresh();
                }
                LabMsg::Submitted { op, args, job } => {
                    if let Some(r) = job.refusal() {
                        self.lab_refused(op, args, r);
                    } else {
                        self.status = format!("{}: {} (Jobs: Enter opens the result, c cancels)", job.id, job.state().name());
                        self.lab.job_args.insert(job.id.clone(), args);
                        self.lab.follow = Some(job.id.clone());
                        self.lab.job_sel = 0;
                    }
                    self.mem_refresh();
                }
                LabMsg::Resources(v) => {
                    self.lab.res_pending = false;
                    self.lab.res = Some(v);
                    continue;
                }
            }
        }
    }

    /// Job progress. A finished job the lab is following opens its result.
    pub(super) fn lab_tick(&mut self) {
        let rows = self.lab_jobs();
        let print: String = rows.iter().map(|r| format!("{}|{}|{}|{}|{}|{};", r.id, r.state, r.done, r.total, r.label, r.waiting)).collect();
        if print != self.lab.jobs_print {
            self.lab.jobs_print = print;
            self.dirty = true;
        }
        if let Some(id) = self.lab.follow.clone() {
            if let Some(job) = self.ctx.jobs.get(&id) {
                if job.state().finished() {
                    self.lab.follow = None;
                    if self.view == super::View::Lab {
                        self.lab_open(&job);
                    }
                    self.mem_refresh();
                }
            }
        }
        // the books move while work runs: refresh them off the UI thread
        let active = !self.lab.runs.is_empty() || rows.iter().any(|r| matches!(r.state.as_str(), "queued" | "running"));
        if self.view == super::View::Lab && active && !self.lab.res_pending && self.lab.res_at.map(|t| t.elapsed() > Duration::from_secs(2)).unwrap_or(true) {
            self.lab.res_pending = true;
            self.lab.res_at = Some(Instant::now());
            let (ctx, tx, scope) = (self.ctx.clone(), self.lab.tx.clone(), self.lab.scope.clone());
            std::thread::spawn(move || {
                if let Ok(v) = ops::run_op(&ctx, "resources", json!({}), &JobCtl::new("tui-resources").in_session(&scope)) {
                    let _ = tx.send(LabMsg::Resources(v));
                }
            });
        }
    }

    /// The jobs panel: sync runs in flight, then every job of this process, newest first.
    pub fn lab_jobs(&self) -> Vec<JobRow> {
        let mut rows: Vec<JobRow> = self
            .lab
            .runs
            .iter()
            .rev()
            .map(|r| {
                let p = r.ctl.snapshot();
                JobRow { id: r.ctl.job_id.clone(), op: r.op.to_string(), state: "running".into(), done: p.done, total: p.total, label: p.label, waiting: String::new(), elapsed: r.started.elapsed().as_secs_f64(), out_dir: None, sync: Some(r.id) }
            })
            .collect();
        let mut done = self.lab.done_rows.borrow_mut();
        for j in self.ctx.jobs.list().iter().rev() {
            if let Some(row) = done.get(&j.id) {
                rows.push(row.clone());
                continue;
            }
            let s = j.status(false, false);
            let waiting = match s["waiting_on"].as_str() {
                Some(w) => format!("waits: {w} {}", s["waiting_bytes"].as_u64().map(human).unwrap_or_default()),
                None => String::new(),
            };
            let row = JobRow { id: j.id.clone(), op: j.op.to_string(), state: s["state"].as_str().unwrap_or("?").to_string(), done: s["progress"]["done"].as_u64().unwrap_or(0) as usize, total: s["progress"]["total"].as_u64().unwrap_or(0) as usize, label: s["progress"]["label"].as_str().unwrap_or("").to_string(), waiting, elapsed: s["elapsed_s"].as_f64().unwrap_or(0.0), out_dir: j.out_dir.clone(), sync: None };
            if matches!(row.state.as_str(), "done" | "failed" | "cancelled") {
                done.insert(row.id.clone(), row.clone());
            }
            rows.push(row);
        }
        drop(done);
        rows
    }

    /// Cancels the `i`-th row of the jobs panel.
    pub(super) fn lab_cancel(&mut self, i: usize) {
        let Some(row) = self.lab_jobs().get(i).cloned() else { return };
        match row.sync {
            Some(id) => {
                if let Some(r) = self.lab.runs.iter().find(|r| r.id == id) {
                    r.ctl.cancel.store(true, std::sync::atomic::Ordering::Relaxed);
                }
                self.status = format!("{}: cancel requested", row.op);
            }
            None => {
                let r = ops::run_op(&self.ctx, "job_cancel", json!({"job_id": row.id}), &JobCtl::new("tui-cancel").in_session(&self.lab.scope));
                self.status = match r {
                    Ok(v) => format!("{}: {}", row.id, v["state"].as_str().unwrap_or("cancel requested")),
                    Err(e) => format!("{}: {e:#}", row.id),
                };
            }
        }
        self.dirty = true;
    }

    /// Opens a job's result: the copy it wrote under its `out_dir` when there is one,
    /// else the one in memory.
    fn lab_open(&mut self, job: &Job) {
        let args = self.lab.job_args.get(&job.id).cloned();
        match job.state() {
            JobState::Done(v) => match disk_result(&v, job.out_dir.as_deref(), &job.id).and_then(|p| read_json(&p).ok().map(|d| (p, d))) {
                Some((p, disk)) => {
                    self.status = format!("{}: result reopened from {}", job.id, p.display());
                    self.lab_show(format!("{} · {}", job.id, p.display()), disk, args);
                }
                None => {
                    self.status = format!("{}: done", job.id);
                    self.lab_show(job.id.clone(), v, args);
                }
            },
            JobState::Failed(e) => {
                if let Some(r) = job.refusal() {
                    let arguments = args.unwrap_or_else(|| json!({}));
                    if let Some(op) = ops::find_op(job.op) {
                        self.lab_refused(op.name, arguments, r);
                        return;
                    }
                }
                self.status = format!("{}: failed: {e}", job.id);
                self.lab.result = Some(ResultView::message(format!("{} · failed", job.id), vec![e.clone()], job.status(false, true)));
            }
            JobState::Cancelled => {
                self.status = format!("{}: cancelled", job.id);
                self.lab.result = Some(ResultView::message(format!("{} · cancelled", job.id), vec!["The job was cancelled.".into()], job.status(false, true)));
            }
            _ => self.status = format!("{}: still {} (c cancels)", job.id, job.state().name()),
        }
        self.dirty = true;
    }

    pub(super) fn lab_open_row(&mut self, i: usize) {
        let Some(row) = self.lab_jobs().get(i).cloned() else { return };
        match self.ctx.jobs.get(&row.id) {
            Some(job) => self.lab_open(&job),
            None => self.status = format!("{}: still running", row.op),
        }
    }

    /// Opens a result file, or the `result.json` of a job directory.
    pub(super) fn lab_open_path(&mut self, path: &str) {
        let p = tachibana::registry::expand_home(path.trim());
        let file = if p.is_dir() { p.join("result.json") } else { p };
        match read_json(&file) {
            Ok(v) => {
                self.status = format!("opened {}", file.display());
                self.lab_show(file.display().to_string(), v, None);
            }
            Err(e) => self.status = e,
        }
    }

    // ---- the form ------------------------------------------------------------------------

    fn lab_form_path(&self) -> Option<Vec<usize>> {
        self.lab.form.rows().get(self.lab.form_sel).map(|r| r.path.clone())
    }

    fn lab_begin_edit(&mut self, what: Editing, text: &str) {
        if self.focus != Focus::LabEdit {
            self.lab.edit_from = self.focus;
        }
        self.lab.edit.set(text);
        self.lab.editing = Some(what);
        self.focus = Focus::LabEdit;
    }

    /// Enter on a form row: edit, toggle, cycle, pick or fold, by the field's kind. A list
    /// of numbers and a weighted sum are edited as one line; a list of choices steps
    /// through its sets.
    pub(super) fn lab_form_activate(&mut self, d: i32) {
        let Some(path) = self.lab_form_path() else { return };
        // the tag of a union nobody touched: the first Enter chooses what is shown
        let fresh_tag = match path.split_last() {
            Some((_, parent)) => self.lab.form.node(parent).map(|p| p.is_union() && !p.required && !p.touched()).unwrap_or(false),
            None => false,
        };
        let Some(n) = self.lab.form.node_mut(&path) else { return };
        match n.kind {
            Kind::Str | Kind::Int | Kind::Num | Kind::Path | Kind::Raw => {
                let t = n.text.clone();
                self.lab_begin_edit(Editing::Field, &t);
            }
            Kind::Bool => {
                n.flag = !n.flag;
                n.set = true;
            }
            Kind::Enum => {
                if !n.choices.is_empty() {
                    let len = n.choices.len() as i32;
                    n.sel = if n.set || (n.required && !fresh_tag) { (n.sel as i32 + d).rem_euclid(len) as usize } else { n.sel };
                    n.set = true;
                }
            }
            Kind::Model | Kind::Models => {
                let multi = n.kind == Kind::Models;
                let cur = n.text.clone();
                let sel = self.entries.iter().position(|e| e.id == cur).unwrap_or(0);
                self.lab.picker = Some(Picker { path, multi, sel });
            }
            Kind::Array if n.number_items().is_some() => {
                let t = n.numbers_text();
                self.lab_begin_edit(Editing::Field, &t);
            }
            Kind::Array if n.choice_items().is_some() => n.cycle_choices(d),
            Kind::Array if n.sum_items().is_some() => {
                let t = n.sum_text();
                self.lab_begin_edit(Editing::Field, &t);
            }
            Kind::Object | Kind::Array => n.open = !n.open,
        }
        self.lab_form_sync();
    }

    /// Space on a form row: folds / unfolds a group (also one Enter edits as a line), else
    /// what Enter does.
    fn lab_form_fold(&mut self) {
        match self.lab_form_path().and_then(|p| self.lab.form.node_mut(&p)) {
            Some(n) if n.is_group() => n.open = !n.open,
            _ => self.lab_form_activate(1),
        }
    }

    /// After a field changed: a union whose tag names another alternative gets that
    /// alternative's fields.
    fn lab_form_sync(&mut self) {
        if self.lab.form.sync() {
            self.lab.form_sel = self.lab.form_sel.min(self.lab.form.rows().len().saturating_sub(1));
        }
    }

    fn lab_form_add(&mut self) {
        let Some(mut path) = self.lab_form_path() else { return };
        // on an item, add to its list
        if self.lab.form.node(&path).map(|n| n.kind != Kind::Array).unwrap_or(true) {
            path.pop();
        }
        match self.lab.form.node_mut(&path).and_then(|n| n.add_item()) {
            Some(i) => {
                path.push(i);
                if let Some(row) = self.lab.form.rows().iter().position(|r| r.path == path) {
                    self.lab.form_sel = row;
                }
            }
            None => self.status = "+ adds an item to a list: select the list or one of its items".into(),
        }
    }

    /// Delete: removes a list item, else puts the field back to its default (unset).
    fn lab_form_unset(&mut self) {
        let Some(path) = self.lab_form_path() else { return };
        if let Some((&i, parent)) = path.split_last() {
            if let Some(p) = self.lab.form.node_mut(parent) {
                if p.kind == Kind::Array {
                    p.remove_item(i);
                    self.lab.form_sel = self.lab.form_sel.min(self.lab.form.rows().len().saturating_sub(1));
                    return;
                }
            }
        }
        if let Some(n) = self.lab.form.node_mut(&path) {
            n.reset();
        }
        self.lab_form_sync();
    }

    fn lab_form_raw(&mut self) {
        let Some(path) = self.lab_form_path() else { return };
        let name = self.lab.form.name(&path);
        if let Some(n) = self.lab.form.node_mut(&path) {
            match n.toggle_raw() {
                Ok(()) => self.status = if n.kind == Kind::Raw { format!("{name}: raw JSON (Enter edits it, Ctrl-E returns to the form)") } else { format!("{name}: back to the form") },
                Err(e) => self.status = e,
            }
        }
        self.lab.form_sel = self.lab.form_sel.min(self.lab.form.rows().len().saturating_sub(1));
    }

    /// SEAM (`App::act` calls it for `Act::LabFormRaw`: the Lab menu's "Whole form: form or
    /// raw JSON"). The whole form becomes one raw JSON object, or its fields again.
    pub(super) fn lab_form_raw_all(&mut self) {
        self.set_focus(Focus::LabForm);
        match self.lab.form.toggle_raw() {
            Ok(()) => self.status = if self.lab.form.is_raw() { "arguments: raw JSON (Enter edits it, Ctrl-E returns to the form)".into() } else { "arguments: back to the form".into() },
            Err(e) => self.status = e,
        }
        self.lab.form_sel = 0;
    }

    fn lab_default_form_path(&self) -> String {
        std::env::temp_dir().join("lain-eval-lab").join(format!("{}.json", self.lab.form.op)).display().to_string()
    }

    fn lab_save_form(&mut self, path: &str) {
        let p = tachibana::registry::expand_home(path.trim());
        let text = serde_json::to_string_pretty(&self.lab.form.file()).unwrap_or_default();
        let r = p.parent().map(std::fs::create_dir_all).unwrap_or(Ok(())).and_then(|_| std::fs::write(&p, text + "\n"));
        self.status = match r {
            Ok(()) => format!("form saved to {}", p.display()),
            Err(e) => format!("saving {}: {e}", p.display()),
        };
    }

    pub(super) fn lab_load_form(&mut self, path: &str) {
        let p = tachibana::registry::expand_home(path.trim());
        let v = match read_json(&p) {
            Ok(v) => v,
            Err(e) => {
                self.status = e;
                return;
            }
        };
        let (op, arguments) = lab_form::parse_file(&v);
        if let Some(name) = op {
            match ops::find_op(&name) {
                Some(op) => {
                    self.lab.filter.clear();
                    self.lab.group = None;
                    self.lab_set_op(op);
                }
                None => {
                    self.status = format!("{}: the form is for {name:?}, which is not an operation of this build", p.display());
                    return;
                }
            }
        }
        self.lab.form.load(&arguments);
        self.lab.form_sel = 0;
        self.status = format!("form loaded from {}", p.display());
    }

    fn lab_edit_commit(&mut self) {
        let text = self.lab.edit.text.clone();
        let what = self.lab.editing.take();
        self.focus = self.lab.edit_from;
        match what {
            Some(Editing::Field) => {
                let Some(n) = self.lab_form_path().and_then(|p| self.lab.form.node_mut(&p)) else { return };
                // a list typed as one line: numbers and ranges, or a - b + c
                let line = if n.number_items().is_some() {
                    Some(n.set_numbers(&text))
                } else if n.sum_items().is_some() {
                    Some(n.set_sum(&text))
                } else {
                    n.set = !text.is_empty() || n.required;
                    n.text = text.clone();
                    None
                };
                if let Some(Err(e)) = line {
                    // nothing was changed: the box stays open on what was typed
                    self.status = e;
                    self.lab_begin_edit(Editing::Field, &text);
                }
            }
            Some(Editing::Save) => self.lab_save_form(&text),
            Some(Editing::Load) => self.lab_load_form(&text),
            Some(Editing::Open) => self.lab_open_path(&text),
            Some(Editing::PickText) => self.lab_pick_value(text.trim().to_string()),
            Some(Editing::Site) => self.lab_add_site(&text),
            None => {}
        }
    }

    fn lab_pick_value(&mut self, id: String) {
        let Some(p) = self.lab.picker.as_ref() else { return };
        let (path, multi) = (p.path.clone(), p.multi);
        if id.is_empty() {
            return;
        }
        if let Some(n) = self.lab.form.node_mut(&path) {
            n.set = true;
            if multi {
                match n.picks.iter().position(|x| *x == id) {
                    Some(i) => {
                        n.picks.remove(i);
                    }
                    None => n.picks.push(id),
                }
            } else {
                n.text = id;
                self.lab.picker = None;
            }
        }
    }

    /// The picker's choice `i`: a model, or the last row (type an ID or a directory).
    pub(super) fn lab_pick(&mut self, i: usize) {
        if let Some(p) = self.lab.picker.as_mut() {
            p.sel = i;
        }
        match self.entries.get(i).map(|e| e.id.clone()) {
            Some(id) => self.lab_pick_value(id),
            None => self.lab_begin_edit(Editing::PickText, ""),
        }
    }

    fn lab_picker_key(&mut self, k: &KeyEvent) {
        let n = self.entries.len() + 1;
        let Some(p) = self.lab.picker.as_mut() else { return };
        match k.code {
            KeyCode::Up => p.sel = p.sel.saturating_sub(1),
            KeyCode::Down => p.sel = (p.sel + 1).min(n - 1),
            KeyCode::Home => p.sel = 0,
            KeyCode::End => p.sel = n - 1,
            KeyCode::Esc => self.lab.picker = None,
            KeyCode::Char(' ') => {
                let i = p.sel;
                self.lab_pick(i);
            }
            KeyCode::Enter => {
                let (i, multi) = (p.sel, p.multi);
                if multi && i < n - 1 {
                    // Enter closes a multi-select; Space toggles
                    self.lab.picker = None;
                } else {
                    self.lab_pick(i);
                }
            }
            _ => {}
        }
    }

    // ---- the directory browser ----------------------------------------------------------

    /// The edit box holds a path: a path field, or a form / result file.
    fn lab_edit_is_path(&self) -> bool {
        match self.lab.editing {
            Some(Editing::Field) => self.lab_form_path().and_then(|p| self.lab.form.node(&p).map(|n| n.kind == Kind::Path)).unwrap_or(false),
            Some(Editing::Save | Editing::Load | Editing::Open) => true,
            _ => false,
        }
    }

    /// Opens the directory browser for the selected path field (from the form) or for the
    /// path in the edit box. It starts in the directory the current value names, else in
    /// the models root. False when there is no path to browse for.
    pub(super) fn lab_browse(&mut self) -> bool {
        let (text, target) = if self.focus == Focus::LabEdit {
            if !self.lab_edit_is_path() {
                return false;
            }
            (self.lab.edit.text.clone(), BrowseFor::Edit)
        } else {
            match self.lab_form_path().and_then(|p| self.lab.form.node(&p).filter(|n| n.kind == Kind::Path).map(|n| (n.text.clone(), BrowseFor::Field(p)))) {
                Some(x) => x,
                None => {
                    self.status = "b browses for a path field: select one (its kind is `path`)".into();
                    return false;
                }
            }
        };
        self.lab.browser = Some(Browser::open(&text, &self.ctx.root, target));
        self.dirty = true;
        true
    }

    /// Puts the picked path where the browser was opened for. Nothing is written to disk.
    fn lab_browse_pick(&mut self, path: PathBuf, dir: bool) {
        let Some(b) = self.lab.browser.take() else { return };
        let text = path.display().to_string();
        match b.target {
            BrowseFor::Field(p) => {
                let name = self.lab.form.name(&p);
                if let Some(n) = self.lab.form.node_mut(&p) {
                    n.text = text.clone();
                    n.set = true;
                }
                self.status = if dir { format!("{name}: {text} (Enter edits it, to add a name below it)") } else { format!("{name}: {text}") };
            }
            // a directory keeps its `/`, so a name can be typed (or Tab-completed) after it
            BrowseFor::Edit => self.lab.edit.set(&if dir && !text.ends_with('/') { format!("{text}/") } else { text }),
        }
    }

    /// Enter (or a second click) on row `i`: "this directory" picks it, a directory is
    /// opened, a file is picked.
    fn lab_browse_open(&mut self, i: usize) {
        let Some(b) = self.lab.browser.as_mut() else { return };
        b.sel = i.min(b.rows().saturating_sub(1));
        match (b.sel, b.row_path(b.sel)) {
            (0, Some((p, _))) => self.lab_browse_pick(p, true),
            (1, Some(_)) => b.up(),
            (_, Some((p, true))) => b.enter(p),
            (_, Some((p, false))) => self.lab_browse_pick(p, false),
            (_, None) => {}
        }
    }

    fn lab_browse_key(&mut self, k: &KeyEvent) {
        let Some(b) = self.lab.browser.as_mut() else { return };
        let n = b.rows();
        let step = |sel: usize, d: isize| (sel as isize + d).clamp(0, n.saturating_sub(1) as isize) as usize;
        match k.code {
            KeyCode::Up => b.sel = step(b.sel, -1),
            KeyCode::Down => b.sel = step(b.sel, 1),
            KeyCode::PageUp => b.sel = step(b.sel, -10),
            KeyCode::PageDown => b.sel = step(b.sel, 10),
            KeyCode::Home => b.sel = 0,
            KeyCode::End => b.sel = n.saturating_sub(1),
            KeyCode::Esc => self.lab.browser = None,
            KeyCode::Left | KeyCode::Backspace => b.up(),
            KeyCode::Enter | KeyCode::Right => {
                let i = b.sel;
                self.lab_browse_open(i);
            }
            // Space picks the selected row as it is, a directory too
            KeyCode::Char(' ') => {
                if let Some((p, dir)) = b.row_path(b.sel) {
                    self.lab_browse_pick(p, dir);
                }
            }
            KeyCode::Char('.') => {
                let keep = b.sel.checked_sub(BROWSE_HEAD).and_then(|i| b.entries.get(i)).map(|e| e.name.clone());
                b.hidden = !b.hidden;
                b.read(keep.as_deref());
            }
            KeyCode::Char('~') => {
                let root = b.root.clone();
                b.enter(root);
            }
            // a letter or digit: the next entry that starts with it
            KeyCode::Char(c) if c.is_alphanumeric() => {
                let starts = |e: &BrowseEntry| e.name.chars().next().map(|x| x.to_lowercase().eq(c.to_lowercase())).unwrap_or(false);
                let from = b.sel.saturating_sub(BROWSE_HEAD - 1);
                let len = b.entries.len();
                if let Some(i) = (0..len).map(|j| (from + j) % len.max(1)).find(|&i| starts(&b.entries[i])) {
                    b.sel = i + BROWSE_HEAD;
                }
            }
            _ => {}
        }
    }

    // ---- keys ----------------------------------------------------------------------------

    fn lab_pane(&self) -> u8 {
        match self.focus {
            Focus::LabForm => FORM,
            Focus::LabResult => RESULT,
            Focus::LabJobs => JOBS,
            _ => OPS,
        }
    }

    pub(super) fn lab_focus(&mut self, pane: u8) {
        self.focus = match pane {
            FORM => Focus::LabForm,
            RESULT => Focus::LabResult,
            JOBS => Focus::LabJobs,
            _ => Focus::Normal,
        };
    }

    fn lab_move_op(&mut self, d: isize) {
        let n = self.lab.visible().len();
        if n > 0 {
            self.lab_select((self.lab.sel as isize + d).clamp(0, n as isize - 1) as usize);
        }
    }

    fn lab_filter_changed(&mut self) {
        // keep the selected op when the filter still shows it, else take the first match
        let vis = self.lab.visible();
        match vis.iter().position(|o| o.name == self.lab.form.op) {
            Some(i) => self.lab.sel = i,
            None => {
                self.lab.sel = 0;
                if !vis.is_empty() {
                    self.lab_select(0);
                }
            }
        }
    }

    /// Keys of the lab view. Returns false for the keys every view shares (view digits,
    /// `?`, function keys), which the caller handles.
    pub(super) fn lab_key(&mut self, k: &KeyEvent) -> bool {
        let ctrl = k.modifiers.contains(KeyModifiers::CONTROL);
        if self.lab.browser.is_some() {
            self.lab_browse_key(k);
            return true;
        }
        if self.focus == Focus::LabEdit {
            match k.code {
                KeyCode::Enter => self.lab_edit_commit(),
                // a path: the directory browser, on what is typed so far
                KeyCode::Down if self.lab_edit_is_path() => {
                    self.lab_browse();
                }
                KeyCode::Esc => {
                    self.lab.editing = None;
                    self.focus = self.lab.edit_from;
                }
                KeyCode::Tab => {
                    // a path completes from the file system
                    if self.lab_edit_is_path() || self.lab.editing == Some(Editing::PickText) {
                        match complete_path(&self.lab.edit.text) {
                            Some(t) => self.lab.edit.set(&t),
                            None => self.status = "no further completion for this path".into(),
                        }
                    }
                }
                _ => self.lab.edit.key(k),
            }
            return true;
        }
        if self.lab.picker.is_some() {
            self.lab_picker_key(k);
            return true;
        }
        if ctrl {
            match k.code {
                KeyCode::Char('r') => self.lab_run(),
                KeyCode::Char('s') => {
                    let p = self.lab_default_form_path();
                    self.lab_begin_edit(Editing::Save, &p);
                }
                KeyCode::Char('o') => {
                    let p = self.lab_default_form_path();
                    self.lab_begin_edit(Editing::Load, &p);
                }
                KeyCode::Char('p') => {
                    let dir = self.lab_jobs().get(self.lab.job_sel).and_then(|r| r.out_dir.as_ref().map(|d| Path::new(d).join(&r.id).display().to_string())).unwrap_or_default();
                    self.lab_begin_edit(Editing::Open, &dir);
                }
                KeyCode::Char('e') => self.lab_form_raw(),
                KeyCode::Char('g') => self.mem_cycle(),
                _ => return false,
            }
            return true;
        }
        match k.code {
            KeyCode::Char('1'..='6') | KeyCode::Char('?') | KeyCode::F(_) => return false,
            KeyCode::Tab => {
                let p = (self.lab_pane() + 1) % 4;
                self.lab_focus(p);
                return true;
            }
            KeyCode::BackTab => {
                let p = (self.lab_pane() + 3) % 4;
                self.lab_focus(p);
                return true;
            }
            _ => {}
        }
        match self.focus {
            Focus::Normal => match k.code {
                KeyCode::Up => self.lab_move_op(-1),
                KeyCode::Down => self.lab_move_op(1),
                KeyCode::PageUp => self.lab_move_op(-10),
                KeyCode::PageDown => self.lab_move_op(10),
                KeyCode::Home => self.lab_move_op(-10_000),
                KeyCode::End => self.lab_move_op(10_000),
                KeyCode::Enter | KeyCode::Right => self.focus = Focus::LabForm,
                // below 100 columns the browser is a popup: Esc puts it away
                KeyCode::Esc if self.lab.filter.is_empty() && self.lab.group.is_none() && self.layout.cols == Cols::TwoNarrow => self.focus = Focus::LabForm,
                KeyCode::Esc if self.lab.filter.is_empty() && self.lab.group.is_none() => return false,
                KeyCode::Esc => {
                    self.lab.filter.clear();
                    self.lab.group = None;
                    self.lab_filter_changed();
                }
                KeyCode::Backspace => {
                    if self.lab.filter.pop().is_none() {
                        self.lab.group = None;
                    }
                    self.lab_filter_changed();
                }
                // a filter is typed over every op, not inside one group
                KeyCode::Char(c) if c.is_ascii_lowercase() || c == '_' => {
                    self.lab.group = None;
                    self.lab.filter.push(c);
                    self.lab_filter_changed();
                }
                _ => {}
            },
            Focus::LabForm => {
                let n = self.lab.form.rows().len();
                let step = |sel: usize, d: isize| (sel as isize + d).clamp(0, n.saturating_sub(1) as isize) as usize;
                match k.code {
                    KeyCode::Up => self.lab.form_sel = step(self.lab.form_sel, -1),
                    KeyCode::Down => self.lab.form_sel = step(self.lab.form_sel, 1),
                    KeyCode::PageUp => self.lab.form_sel = step(self.lab.form_sel, -8),
                    KeyCode::PageDown => self.lab.form_sel = step(self.lab.form_sel, 8),
                    KeyCode::Home => self.lab.form_sel = 0,
                    KeyCode::End => self.lab.form_sel = n.saturating_sub(1),
                    KeyCode::Enter | KeyCode::Right => self.lab_form_activate(1),
                    KeyCode::Char(' ') => self.lab_form_fold(),
                    KeyCode::Left => self.lab_form_activate(-1),
                    KeyCode::Char('+') | KeyCode::Char('a') => self.lab_form_add(),
                    KeyCode::Char('b') => {
                        self.lab_browse();
                    }
                    KeyCode::Delete | KeyCode::Backspace | KeyCode::Char('-') | KeyCode::Char('d') => self.lab_form_unset(),
                    KeyCode::Esc => self.focus = Focus::Normal,
                    _ => {}
                }
            }
            Focus::LabResult => {
                let mut ask = None;
                let v = self.lab.shown_mut();
                match k.code {
                    KeyCode::Up => v.move_by(-1, 0),
                    KeyCode::Down => v.move_by(1, 0),
                    KeyCode::Left => v.move_by(0, -1),
                    KeyCode::Right => v.move_by(0, 1),
                    KeyCode::PageUp => v.move_by(-10, 0),
                    KeyCode::PageDown => v.move_by(10, 0),
                    KeyCode::Home => v.move_by(-1_000_000, 0),
                    KeyCode::End => v.move_by(1_000_000, 0),
                    KeyCode::Char('[') => v.key_tab(-1),
                    KeyCode::Char(']') => v.key_tab(1),
                    KeyCode::Char('o') => v.sort_next(false),
                    KeyCode::Char('O') => v.sort_next(true),
                    // FP32 <-> N64 of a sweep, on the same scale
                    KeyCode::Char('q') => {
                        v.toggle_group();
                    }
                    KeyCode::Char('a') => self.lab_ask_site(),
                    // a neighbour row as a term of a direction: a - b + c from what is listed
                    KeyCode::Char('+') => self.lab_add_term(1.0),
                    KeyCode::Char('-') => self.lab_add_term(-1.0),
                    KeyCode::Enter => ask = v.enter(),
                    KeyCode::Backspace => v.back(),
                    KeyCode::Char('x') => self.lab.result = None,
                    KeyCode::Esc => self.focus = Focus::Normal,
                    _ => {}
                }
                if let Some(Ask::Run { op, arguments }) = ask {
                    if let Some(op) = ops::find_op(op) {
                        let from = self.lab.shown().section().name.clone();
                        self.lab.reopen = self.lab_start_as(op, arguments, false).map(|id| (id, from));
                    }
                }
            }
            Focus::LabJobs => {
                let n = self.lab_jobs().len();
                match k.code {
                    KeyCode::Up => self.lab.job_sel = self.lab.job_sel.saturating_sub(1),
                    KeyCode::Down => self.lab.job_sel = (self.lab.job_sel + 1).min(n.saturating_sub(1)),
                    KeyCode::Enter => self.lab_open_row(self.lab.job_sel),
                    KeyCode::Char('c') | KeyCode::Delete => self.lab_cancel(self.lab.job_sel),
                    KeyCode::Esc => self.focus = Focus::Normal,
                    _ => {}
                }
            }
            _ => return false,
        }
        true
    }

    // ---- mouse ---------------------------------------------------------------------------

    /// A click on a lab region. `d` is +1 for the left button, -1 for the right.
    pub(super) fn lab_click(&mut self, hit: LabHit, x: u16, y: u16, d: i32, double: bool) {
        if let Some(b) = self.lab.browser.as_mut() {
            // a click selects a row, a click on the selected row opens / picks it; a click
            // outside closes the browser
            match hit {
                LabHit::Pick(i) => {
                    let again = b.sel == i;
                    b.sel = i.min(b.rows().saturating_sub(1));
                    if again || double {
                        self.lab_browse_open(i);
                    }
                }
                _ => self.lab.browser = None,
            }
            return;
        }
        if self.focus == Focus::LabEdit {
            // a click elsewhere leaves the edit box without saving
            self.lab.editing = None;
            self.focus = self.lab.edit_from;
        }
        if self.lab.picker.is_some() {
            match hit {
                LabHit::Pick(i) => self.lab_pick(i),
                _ => self.lab.picker = None,
            }
            return;
        }
        match hit {
            LabHit::Op(i) => {
                self.lab_select(i);
                self.focus = if double { Focus::LabForm } else { Focus::Normal };
            }
            LabHit::Filter => self.focus = Focus::Normal,
            LabHit::Pane(p) => self.lab_focus(p),
            LabHit::Field(row) => {
                let again = self.focus == Focus::LabForm && self.lab.form_sel == row;
                self.focus = Focus::LabForm;
                self.lab.form_sel = row;
                // the selected row: left click is Enter, right click steps back (on a path
                // field: opens the directory browser)
                let path = self.lab_form_path().and_then(|p| self.lab.form.node(&p).map(|n| n.kind == Kind::Path)).unwrap_or(false);
                if d < 0 && path {
                    self.lab_browse();
                } else if again || d < 0 {
                    self.lab_form_activate(d);
                }
            }
            LabHit::Job(i) => {
                self.focus = Focus::LabJobs;
                self.lab.job_sel = i;
                if double {
                    self.lab_open_row(i);
                }
            }
            LabHit::JobCancel(i) => self.lab_cancel(i),
            LabHit::Section(i) => {
                self.focus = Focus::LabResult;
                self.lab.shown_mut().set_tab(i);
            }
            LabHit::Col(c) => {
                self.focus = Focus::LabResult;
                self.lab.shown_mut().sort_by(c);
            }
            LabHit::Row(i) => {
                self.focus = Focus::LabResult;
                let v = self.lab.shown_mut();
                let again = v.section().cur.0 == i;
                let tab = v.tab;
                v.sections[tab].cur.0 = i;
                if again || double {
                    self.lab_key(&KeyEvent::new(KeyCode::Enter, KeyModifiers::NONE));
                }
            }
            LabHit::Cell(r, c) => {
                self.focus = Focus::LabResult;
                let v = self.lab.shown_mut();
                let tab = v.tab;
                v.sections[tab].cur = (r, c);
                if double {
                    self.lab_key(&KeyEvent::new(KeyCode::Enter, KeyModifiers::NONE));
                }
            }
            LabHit::Plot { x: px, y: py, w, h } => {
                self.focus = Focus::LabResult;
                let (fx, fy) = ((x.saturating_sub(px)) as f64 / w.max(1) as f64, (y.saturating_sub(py)) as f64 / h.max(1) as f64);
                self.lab.shown_mut().pick_point(fx, fy);
            }
            // a row of a popup that is not up; and what `mouse.rs` still lists of the old
            // control line (its buttons, its memory segment), which nothing records
            _ => {}
        }
    }

    /// The wheel over a lab pane: `d` is +1 up, -1 down.
    pub(super) fn lab_wheel(&mut self, pane: u8, d: i32) {
        let d = -(d as isize);
        if let Some(b) = self.lab.browser.as_mut() {
            b.sel = (b.sel as isize + d).clamp(0, b.rows().saturating_sub(1) as isize) as usize;
            return;
        }
        match pane {
            OPS => self.lab_move_op(d),
            FORM => {
                let n = self.lab.form.rows().len();
                self.lab.form_sel = (self.lab.form_sel as isize + d).clamp(0, n.saturating_sub(1) as isize) as usize;
            }
            RESULT => self.lab.shown_mut().move_by(3 * d, 0),
            _ => {
                let n = self.lab_jobs().len();
                self.lab.job_sel = (self.lab.job_sel as isize + d).clamp(0, n.saturating_sub(1) as isize) as usize;
            }
        }
    }

    /// A click or a drag on the scrollbar of a pane: its cursor goes to the same part of
    /// its list as the pointer is of the track (`pos` of `max`), and the list follows its
    /// cursor. The scatter has no rows, and a popup keeps its own list.
    pub(super) fn lab_scroll_set(&mut self, pane: u8, pos: usize, max: usize) {
        if self.lab.picker.is_some() || self.lab.browser.is_some() {
            return;
        }
        let at = |n: usize| if max == 0 || n == 0 { 0 } else { (pos.min(max) * (n - 1) + max / 2) / max };
        match pane {
            OPS => {
                let n = self.lab.visible().len();
                if n > 0 {
                    self.lab_select(at(n));
                }
            }
            FORM => self.lab.form_sel = at(self.lab.form.rows().len()),
            RESULT => {
                let view = self.lab.shown_mut();
                let Some(s) = view.sections.get(view.tab) else { return };
                if !matches!(s.widget, lab_render::Widget::Scatter { .. }) {
                    let to = at(view.extent.get().0) as isize;
                    view.move_by(to - s.cur.0 as isize, 0);
                }
            }
            _ => self.lab.job_sel = at(self.lab_jobs().len()),
        }
    }
}

// ---- rendering -------------------------------------------------------------------------------

/// The window of `total` rows that keeps `sel` in view in `h` rows.
fn window(sel: usize, total: usize, h: usize) -> usize {
    if total <= h {
        0
    } else {
        sel.saturating_sub(h / 2).min(total - h)
    }
}

fn strong(role: Role) -> Style {
    fg(role).add_modifier(Modifier::BOLD)
}

/// Where the panes are in a body. Every rectangle is a column of the page from its caret
/// column to its gutter (`widgets`): the caret of a focused title or a cursor row goes in
/// its first cell, text starts two cells in, and its last cell holds only a scrollbar.
#[derive(Debug, Clone, PartialEq)]
pub struct Places {
    /// The op browser; `None` below 100 columns, where it is a popup.
    pub ops: Option<Rect>,
    pub form: Rect,
    pub jobs: Rect,
    pub result: Rect,
    /// The column rules, by screen column.
    pub rules: Vec<u16>,
    /// The jobs have a column of their own, beside the result (160 columns and up);
    /// otherwise they are a section under the form.
    pub jobs_beside: bool,
}

#[cfg(test)]
impl Places {
    /// The columns a row of the form has for its text.
    pub fn form_text(&self) -> u16 {
        self.form.width.saturating_sub(3)
    }
}

/// The layout of the lab in a body of this size (`ui::layout` gives a body at least 70
/// columns wide).
///
/// - 160 columns and up: operations (30), arguments, result, jobs. The form takes about two
///   fifths of what the browser leaves, 66 text columns at most (reached at 200).
/// - 100 to 159: operations (26), arguments over jobs, result. At 120 the form has 39 text
///   columns and the result 50.
/// - below 100: arguments over jobs, result, half each (36 text columns each at 80); the
///   op browser is a popup.
pub fn places(area: Rect) -> Places {
    let (x0, w) = (area.x, area.width);
    let col = |x: u16, width: u16| Rect { x, y: area.y, width, height: area.height };
    // the jobs under the form: their header rule and two rows at least
    let jobs_h = (area.height / 7).clamp(3, 8).min(area.height.saturating_sub(4));
    let under = |form: Rect| (Rect { height: form.height - jobs_h, ..form }, Rect { y: form.y + form.height - jobs_h, height: jobs_h, ..form });
    match Cols::of(w) {
        Cols::TwoNarrow => {
            let fw = w.saturating_sub(2) / 2;
            let rule = x0 + 1 + fw;
            let (form, jobs) = under(col(x0 + 1, fw));
            Places { ops: None, form, jobs, result: col(rule + 1, area.right().saturating_sub(rule + 1)), rules: vec![rule], jobs_beside: false }
        }
        Cols::Two => {
            let ops_w = 26;
            let rest = w - ops_w - 1;
            let fw = (rest * 9 + 10) / 20;
            let (r1, r2) = (x0 + ops_w, x0 + ops_w + 1 + fw);
            let (form, jobs) = under(col(r1 + 1, fw));
            Places { ops: Some(col(x0 + 1, ops_w - 1)), form, jobs, result: col(r2 + 1, area.right() - r2 - 1), rules: vec![r1, r2], jobs_beside: false }
        }
        Cols::Three => {
            let ops_w = 30;
            let rest = w - ops_w - 1;
            let fw = ((rest * 41 + 50) / 100).min(69);
            let jw = (rest / 5).clamp(28, 36);
            let (r1, r2) = (x0 + ops_w, x0 + ops_w + 1 + fw);
            let r3 = area.right() - jw - 1;
            Places { ops: Some(col(x0 + 1, ops_w - 1)), form: col(r1 + 1, fw), jobs: col(r3 + 1, jw), result: col(r2 + 1, r3 - r2 - 1), rules: vec![r1, r2, r3], jobs_beside: true }
        }
    }
}

pub fn draw(f: &mut Frame, app: &App, area: Rect) {
    if area.width < 40 || area.height < 6 {
        return;
    }
    let p = places(area);
    for x in &p.rules {
        ui::column_rule(f, *x, area);
    }
    if let Some(ops) = p.ops {
        draw_ops(f, app, ops, false);
    }
    draw_form(f, app, p.form);
    draw_jobs(f, app, p.jobs, p.jobs_beside);
    draw_result(f, app, p.result);
    // below 100 columns the op browser floats over the form while it has the focus
    if p.ops.is_none() && app.focus == Focus::Normal && app.lab.picker.is_none() && app.lab.browser.is_none() {
        let rect = Rect { x: area.x, y: area.y, width: 34.min(area.width.saturating_sub(6)), height: area.height };
        let inner = widgets::boxed(f, rect, "", Role::Muted);
        if inner.width > 8 && inner.height > 3 {
            draw_ops(f, app, inner, true);
        }
    }
    if app.lab.picker.is_some() {
        draw_picker(f, app, area);
    }
    if app.lab.browser.is_some() {
        draw_browser(f, app, area);
    }
}

/// The op browser: its title and count, the filter row, then the ops under their groups.
/// `floating`: it is drawn inside a box (the popup below 100 columns), on the raised surface.
fn draw_ops(f: &mut Frame, app: &App, col: Rect, floating: bool) {
    let lab = &app.lab;
    let vis = lab.visible();
    let focused = app.focus == Focus::Normal;
    let count = if vis.len() == lab.ops.len() { lab.ops.len().to_string() } else { format!("{} of {}", vis.len(), lab.ops.len()) };
    widgets::title_in(f, col.x, col.y, col.width, "Operations", &[sp(count, fg(Role::Muted))], focused);
    let (tx, w) = (col.x + 2, col.width.saturating_sub(3) as usize);
    let (mut cursor, mut bar) = (None, None);
    {
        let mut reg = app.regions.borrow_mut();
        reg.pane(col, Focus::Normal);
        reg.hit(col, Hit::Lab(LabHit::Pane(OPS)));
        if col.height < 3 || w < 6 {
            return;
        }
        // the filter row: what is typed, the one group that is listed, or what typing does
        let filter = if !lab.filter.is_empty() {
            vec![sp(fit(&format!("/{}", lab.filter), lab.filter.width().min(w.saturating_sub(2)) + 1), fg(Role::Text)), sp(if focused { glyph::CURSOR } else { "" }, fg(Role::Focus))]
        } else if let Some(g) = lab.group {
            vec![sp(fit(GROUPS[g], GROUPS[g].width().min(w)), fg(Role::Text)), sp(fit("  only", w.saturating_sub(GROUPS[g].width()).min(6)), fg(Role::Faint))]
        } else {
            vec![sp(fit("type to filter", w), fg(Role::Faint))]
        };
        f.render_widget(Paragraph::new(Line::from(filter)), Rect { x: tx, y: col.y + 1, width: w as u16, height: 1 });
        reg.hit(Rect { y: col.y + 1, height: 1, ..col }, Hit::Lab(LabHit::Filter));
        // group headers between the ops
        let mut rows: Vec<(Option<usize>, &str)> = Vec::new();
        let mut last = usize::MAX;
        for (i, op) in vis.iter().enumerate() {
            let g = group_of(op.name);
            if g != last {
                rows.push((None, GROUPS[g]));
                last = g;
            }
            rows.push((Some(i), op.name));
        }
        let list = Rect { y: col.y + 2, height: col.height - 2, ..col };
        reg.scroll(list, Scroll::Lab(OPS));
        let h = list.height as usize;
        if rows.is_empty() {
            f.render_widget(Paragraph::new(sp(fit("no operation matches", w), fg(Role::Faint))), Rect { x: tx, width: w as u16, height: 1, ..list });
        }
        let sel_row = rows.iter().position(|(i, _)| *i == Some(lab.sel)).unwrap_or(0);
        let first = window(sel_row, rows.len(), h);
        let mut lines = Vec::new();
        for (n, (idx, name)) in rows.iter().enumerate().skip(first).take(h) {
            let y = list.y + (n - first) as u16;
            match idx {
                None => lines.push(Line::from(sp(fit(name, w), strong(Role::Muted)))),
                Some(i) => {
                    let op = vis[*i];
                    let tag = if op.kind == OpKind::Job { "job" } else { "" };
                    let nw = w.saturating_sub(2 + tag.len() + 1);
                    lines.push(Line::from(vec![sp("  ", fg(Role::Text)), sp(format!("{:<nw$} ", fit(name, nw)), if *i == lab.sel { strong(Role::Text) } else { fg(Role::Text) }), sp(tag, fg(Role::Faint))]));
                    let row = Rect { y, height: 1, ..list };
                    reg.hit(row, Hit::Lab(LabHit::Op(*i)));
                    reg.tip(row, Tip::Op(op.name));
                    if *i == lab.sel {
                        cursor = Some(y);
                    }
                }
            }
        }
        f.render_widget(Paragraph::new(lines), Rect { x: tx, width: w as u16, ..list });
        if !rows.is_empty() {
            bar = Some((list, rows.len(), h, first));
        }
    }
    if let Some((list, total, visible, first)) = bar {
        widgets::scrollbar(f, app, col.right() - 1, list.y, list.height, total, visible, first, Scroll::Lab(OPS));
    }
    if floating {
        widgets::fill(f, col, Role::Raised);
    }
    if let Some(y) = cursor {
        lab_render::cursor_row(f, col, y, focused);
    }
}

/// How a form row is edited, for the form's foot.
fn row_keys(n: &lab_form::Node) -> String {
    if n.kind == Kind::Raw {
        "Enter types JSON. Del clears it.".into()
    } else if n.kind == Kind::Path {
        "Enter types a path, Tab completes it, b browses. Del clears it.".into()
    } else if n.number_items().is_some() {
        "Enter: one line, as -2, 0, 2 or -4..4 step 2. Space shows the items.".into()
    } else if n.choice_items().is_some() {
        "Enter steps through: all, then each alone. ← steps back.".into()
    } else if let Some((tag, alts)) = n.sum_items() {
        let names: Vec<String> = alts.iter().filter_map(|a| a["properties"][&tag]["enum"][0].as_str().map(String::from)).collect();
        format!("Enter types a - b + c, as {0}:5 - {0}:9 + 2*{0}:12. Terms: {1}.", names.first().cloned().unwrap_or_default(), names.join(", "))
    } else if n.is_union() {
        "The first field chooses the shape. Space folds it.".into()
    } else {
        match n.kind {
            Kind::Str => "Enter types the text. Del clears it.",
            Kind::Int | Kind::Num => "Enter types a number. Del clears it.",
            Kind::Bool => "Enter switches it. Del puts the default back.",
            Kind::Enum => "Enter steps through the choices, ← back. Del puts the default back.",
            Kind::Model => "Enter picks a model. Del clears it.",
            Kind::Models => "Enter picks models. Del clears them.",
            Kind::Array => "+ adds an item, Del removes the selected one. Space folds it.",
            _ => "Space folds it.",
        }
        .into()
    }
}

/// What a form row shows as its value, and the role it is shown in.
fn row_value(n: &lab_form::Node) -> (String, Role, bool) {
    let shown = n.shown();
    if n.is_group() {
        // a group that holds nothing has nothing to fold
        if n.children.is_empty() {
            return (shown, Role::Muted, false);
        }
        return (format!("{} {shown}", if n.open { glyph::DOWN } else { glyph::CARET }), if n.touched() { Role::Text } else { Role::Muted }, false);
    }
    // an optional field that is not set and has no default sends nothing
    let silent = !n.set && !n.required && n.schema.get("default").is_none();
    if shown.is_empty() || (silent && matches!(n.kind, Kind::Enum | Kind::Bool)) {
        return if n.required { ("required".into(), Role::Text, false) } else { ("-".into(), Role::Faint, false) };
    }
    (shown.replace('\n', glyph::NEWLINE), if n.set { Role::Text } else { Role::Faint }, n.set)
}

/// The edit line of a text box: the text on the raised surface, scrolled so that the cursor
/// stays in view, with the terminal's cursor on it. Records the box for the mouse.
fn draw_edit(f: &mut Frame, app: &App, row: Rect) {
    if row.width < 2 || row.height == 0 {
        return;
    }
    let skipped = widgets::text_row(f, &app.lab.edit, true, row, "", Role::Raised);
    app.regions.borrow_mut().hit(row, Hit::Input { which: InputBox::Lab, x0: row.x, skipped });
}

fn draw_form(f: &mut Frame, app: &App, col: Rect) {
    let lab = &app.lab;
    let focused = matches!(app.focus, Focus::LabForm | Focus::LabEdit);
    let kind = lab.op().map(|o| if o.kind == OpKind::Job { "runs as a job" } else { "returns at once" }).unwrap_or("");
    widgets::title_in(f, col.x, col.y, col.width.saturating_sub(1), "Arguments", &[sp(lab.form.op.clone(), fg(Role::Text)), sp(kind, fg(Role::Muted))], focused);
    let (tx, w) = (col.x + 2, col.width.saturating_sub(3) as usize);
    let rows = lab.form.rows();
    let sel = lab.form_sel.min(rows.len().saturating_sub(1));
    let mut cursor = None;
    let bar;
    {
        let mut reg = app.regions.borrow_mut();
        reg.pane(col, Focus::LabForm);
        reg.hit(col, Hit::Lab(LabHit::Pane(FORM)));
        if let Some(op) = lab.op() {
            // below 100 columns the browser is a popup, and the op's name in the title is
            // the mouse's way to it; at every width the title says what the op is
            if app.layout.cols == Cols::TwoNarrow {
                let name = Rect { x: (col.x + 13).min(col.right()), y: col.y, width: (op.name.width() as u16).min(col.right().saturating_sub(col.x + 13)), height: 1 };
                reg.hit(name, Hit::Lab(LabHit::Pane(OPS)));
            }
            reg.tip(Rect { height: 1, ..col }, Tip::Op(op.name));
        }
        if col.height < 3 || w < 8 {
            return;
        }
        let inner = Rect { y: col.y + 1, height: col.height - 1, ..col };
        // the box holds a field, a path of a form or result file, or a site; a model typed
        // into the picker is edited inside the picker
        let editing = app.focus == Focus::LabEdit && lab.editing.is_some() && lab.editing != Some(Editing::PickText);
        // the foot: the edit box while typing; else what the op does while the form does
        // not have the keyboard (an op is being chosen), and with it what the selected
        // field is and how it is edited
        let node = rows.get(sel).and_then(|r| lab.form.node(&r.path));
        let name = rows.get(sel).map(|r| lab.form.name(&r.path)).unwrap_or_default();
        let whole = |r: &lab_form::Row| r.path.is_empty();
        let of_op = !focused || rows.get(sel).map(whole).unwrap_or(true);
        let desc = if of_op { lab.op().map(|o| o.summary.to_string()).unwrap_or_default() } else { node.map(|n| n.description()).unwrap_or_default() };
        let how = if focused { node.map(row_keys).unwrap_or_default() } else { String::new() };
        let mut about = if desc.is_empty() { Vec::new() } else { ui::wrap_words(&[(desc, fg(Role::Text))], w) };
        let how = if how.is_empty() { Vec::new() } else { ui::wrap_words(&[(how, fg(Role::Muted))], w) };
        // how the row is edited always shows; what it is takes the lines that are left,
        // and what does not fit is in the balloon of the row
        let most: usize = if inner.height < 14 { 2 } else if inner.height < 24 { 3 } else { 5 };
        let room = most.saturating_sub(how.len()).max(1);
        if about.len() > room {
            about.truncate(room);
            if let Some(last) = about.last_mut() {
                let text: String = last.spans.iter().map(|s| s.content.as_ref()).collect();
                let mut kept = String::new();
                for c in text.chars() {
                    if kept.width() + unicode_width::UnicodeWidthChar::width(c).unwrap_or(0) + 1 > w {
                        break;
                    }
                    kept.push(c);
                }
                *last = Line::from(sp(format!("{}{}", kept.trim_end(), glyph::ELLIPSIS), fg(Role::Text)));
            }
        }
        about.extend(how);
        about.truncate(most.max(1));
        let bottom_h = (if editing { 3 } else { about.len().max(1) as u16 + 1 }).min(inner.height.saturating_sub(1));
        let list = Rect { height: inner.height - bottom_h, ..inner };
        let bottom = Rect { y: inner.y + list.height, height: bottom_h, ..inner };
        reg.scroll(list, Scroll::Lab(FORM));
        let h = list.height as usize;
        let first = window(sel, rows.len(), h);
        // one key column for the rows on screen: a child is indented under its group
        let key_of = |row: &lab_form::Row, n: &lab_form::Node| format!("{}{}{}", " ".repeat(row.depth.saturating_sub(1) * 2), n.key, if n.required && row.depth > 0 { "*" } else { "" });
        let on_screen: Vec<(usize, &lab_form::Row, &lab_form::Node)> = rows.iter().enumerate().skip(first).take(h).filter_map(|(i, r)| lab.form.node(&r.path).map(|n| (i, r, n))).collect();
        let kw = on_screen.iter().map(|(_, r, n)| key_of(r, n).width()).max().unwrap_or(0).min((w * 2 / 5).max(8));
        let mut lines = Vec::new();
        for (i, row, n) in &on_screen {
            let key = key_of(row, n);
            let tag = n.tag();
            // the kind of the field at the right edge, where the row has room for it
            let tag_w = if w >= kw + 2 + 6 + 1 + tag.width() { tag.width() } else { 0 };
            let vw = w.saturating_sub(kw + 2 + if tag_w > 0 { tag_w + 1 } else { 0 });
            let (value, role, bold) = row_value(n);
            let here = *i == sel;
            let value_style = if bold || here { strong(role) } else { fg(role) };
            let mut spans = vec![sp(format!("{:<kw$}  ", fit(&key, key.width().min(kw))), if here { strong(Role::Text) } else { fg(Role::Muted) }), sp(format!("{:<vw$}", fit(&value, value.width().min(vw))), value_style)];
            if tag_w > 0 {
                spans.push(sp(format!(" {tag}"), fg(Role::Faint)));
            }
            lines.push(Line::from(spans));
            let y = list.y + (*i - first) as u16;
            let r = Rect { y, height: 1, ..list };
            reg.hit(r, Hit::Lab(LabHit::Field(*i)));
            // the balloon: what the field is, whole, and its value, whole
            let mut tip = vec![format!("{}  ({tag})", lab.form.name(&row.path))];
            let d = if whole(row) { lab.op().map(|o| o.summary.to_string()).unwrap_or_default() } else { n.description() };
            if !d.is_empty() {
                tip.push(d);
            }
            let shown = n.shown();
            if !shown.is_empty() && !n.is_group() {
                tip.push(format!("now  {}", shown.replace('\n', glyph::NEWLINE)));
            }
            reg.tip(r, Tip::Text(tip.join("\n")));
            if here {
                cursor = Some(y);
            }
        }
        f.render_widget(Paragraph::new(lines), Rect { x: tx, width: w as u16, ..list });
        bar = (list, rows.len(), h, first);
        // the foot, under its rule
        if bottom.height > 0 {
            f.render_widget(Paragraph::new(sp("─".repeat(col.width as usize), fg(Role::Rule))), Rect { height: 1, ..bottom });
        }
        if editing && bottom.height >= 3 {
            let label = match lab.editing {
                Some(Editing::Save) => "save the form as".to_string(),
                Some(Editing::Load) => "load a form from".to_string(),
                Some(Editing::Open) => "open a result file or job directory".to_string(),
                Some(Editing::Site) => "add a site of the same store (its own PCA)".to_string(),
                _ => name,
            };
            f.render_widget(Paragraph::new(sp(fit(&label, w), fg(Role::Muted))), Rect { x: tx, y: bottom.y + 1, width: w as u16, height: 1 });
        } else if bottom.height > 1 {
            f.render_widget(Paragraph::new(about), Rect { x: tx, y: bottom.y + 1, width: w as u16, height: bottom.height - 1 });
        }
        drop(reg);
        if editing && bottom.height >= 3 {
            draw_edit(f, app, Rect { x: tx, y: bottom.y + 2, width: w as u16, height: 1 });
        }
    }
    let (list, total, visible, first) = bar;
    widgets::scrollbar(f, app, col.right() - 1, list.y, list.height, total, visible, first, Scroll::Lab(FORM));
    if let Some(y) = cursor {
        lab_render::cursor_row(f, col, y, focused);
    }
}

/// The jobs: a section under the form, or from 160 columns a column beside the result.
fn draw_jobs(f: &mut Frame, app: &App, col: Rect, beside: bool) {
    if col.height == 0 || col.width < 8 {
        return;
    }
    let rows = app.lab_jobs();
    let focused = app.focus == Focus::LabJobs;
    let live = rows.iter().filter(|r| matches!(r.state.as_str(), "queued" | "running")).count();
    let meta = match (live, rows.len()) {
        (0, 0) => "none running".to_string(),
        (0, n) => format!("none running   {n} in all"),
        (l, n) if l == n => format!("{l} running"),
        (l, n) => format!("{l} running   {n} in all"),
    };
    let meta = [sp(meta, fg(Role::Muted))];
    if beside {
        widgets::title_in(f, col.x, col.y, col.width.saturating_sub(1), "Jobs", &meta, focused);
    } else {
        widgets::header(f, col.x, col.y, col.width, "Jobs", &meta, &[], focused);
    }
    let (tx, w) = (col.x + 2, col.width.saturating_sub(3) as usize);
    let list = Rect { y: col.y + 1, height: col.height - 1, ..col };
    let mut cursor = None;
    let bar: (usize, usize, usize);
    {
        let mut reg = app.regions.borrow_mut();
        reg.pane(col, Focus::LabJobs);
        reg.hit(col, Hit::Lab(LabHit::Pane(JOBS)));
        if list.height == 0 {
            return;
        }
        reg.scroll(list, Scroll::Lab(JOBS));
        let h = list.height as usize;
        let text = Rect { x: tx, width: w as u16, ..list };
        if rows.is_empty() {
            // what running the selected op will do here
            let op = app.lab.op();
            let name = op.map(|o| o.name).unwrap_or("the op");
            let first = if op.map(|o| o.kind == OpKind::Job).unwrap_or(false) { format!("{name} is a job: running it queues it here") } else { format!("{name} returns at once: nothing queued") };
            // wrapped, not cut: in a narrow column the first sentence has the rows
            let lines = ui::wrap_words(&[(format!("{first}\nops marked job run here, side by side"), fg(Role::Faint))], w);
            f.render_widget(Paragraph::new(lines), text);
            return;
        }
        let sel = app.lab.job_sel.min(rows.len() - 1);
        let first = window(sel, rows.len(), h);
        // the op's name gives way before the state, the time and the cancel mark do
        let ow = rows.iter().map(|r| r.op.width()).max().unwrap_or(6).clamp(5, (w / 3).max(5)).min(w.saturating_sub(18).max(5));
        let mut lines = Vec::new();
        for (i, r) in rows.iter().enumerate().skip(first).take(h) {
            let y = list.y + (i - first) as u16;
            // the state is a word; its role only repeats it
            let state = match r.state.as_str() {
                "running" => fg(Role::Busy),
                "queued" => fg(Role::Muted),
                "done" => fg(Role::Good),
                "cancelled" => fg(Role::Muted),
                _ => strong(Role::Error),
            };
            let is_live = matches!(r.state.as_str(), "queued" | "running");
            let mut spans = vec![sp(format!("{:<ow$}", fit(&r.op, r.op.width().min(ow))), if i == sel { strong(Role::Text) } else { fg(Role::Text) }), sp(format!(" {:<9}", fit(&r.state, r.state.width().min(9))), state)];
            let rest = w.saturating_sub(ow + 10 + 1 + 5 + 2);
            let mut used = 0;
            if !r.waiting.is_empty() {
                spans.push(sp(format!(" {}", fit(&r.waiting, r.waiting.width().min(rest))), fg(Role::Muted)));
                used = r.waiting.width().min(rest);
            } else if rest > 0 {
                spans.push(sp(" ", fg(Role::Text)));
                if r.total > 0 && rest >= 6 {
                    spans.extend(widgets::bar(r.done as f64 / r.total as f64, 6));
                    used = 6;
                }
                let count = if r.total > 0 { format!(" {}/{}", r.done, r.total) } else if r.done > 0 { format!(" {}", r.done) } else { String::new() };
                let what = format!("{count} {}", r.label);
                let what = what.trim_end();
                let room = rest.saturating_sub(used);
                spans.push(sp(fit(what, what.width().min(room)), fg(Role::Muted)));
                used += what.width().min(room);
            }
            spans.push(sp(" ".repeat(rest.saturating_sub(used)), fg(Role::Text)));
            spans.push(sp(rfit(&format!("{:.0}s", r.elapsed), 5), fg(Role::Faint)));
            spans.push(sp(if is_live { format!(" {}", glyph::REMOVE) } else { "  ".to_string() }, fg(Role::Text)));
            lines.push(Line::from(spans));
            let row = Rect { y, height: 1, ..list };
            reg.hit(row, Hit::Lab(LabHit::Job(i)));
            // the balloon: the row, whole
            let mut tip = vec![format!("{}  {}  {}", r.op, r.id, r.state)];
            if r.total > 0 || !r.label.is_empty() {
                tip.push(format!("progress  {}/{} {}", r.done, r.total, r.label).trim_end().to_string());
            }
            if !r.waiting.is_empty() {
                tip.push(r.waiting.clone());
            }
            if let Some(d) = &r.out_dir {
                tip.push(format!("out_dir  {d}"));
            }
            reg.tip(row, Tip::Text(tip.join("\n")));
            if is_live && w > 2 {
                reg.hit(Rect { x: tx + w as u16 - 2, y, width: 2, height: 1 }, Hit::Lab(LabHit::JobCancel(i)));
            }
            if i == sel {
                cursor = Some(y);
            }
        }
        f.render_widget(Paragraph::new(lines), text);
        bar = (rows.len(), h, first);
    }
    let (total, visible, first) = bar;
    widgets::scrollbar(f, app, col.right() - 1, list.y, list.height, total, visible, first, Scroll::Lab(JOBS));
    if let Some(y) = cursor {
        lab_render::cursor_row(f, col, y, focused);
    }
}

/// The result: its title (what it is of, and its schema at the right), then its sections.
fn draw_result(f: &mut Frame, app: &App, col: Rect) {
    if col.width < 11 || col.height < 2 {
        return;
    }
    let focused = app.focus == Focus::LabResult;
    let view = app.lab.shown();
    let w = col.width.saturating_sub(3) as usize;
    let room = w.saturating_sub("Result".len() + 2);
    let title = fit(&view.title, view.title.width().min(room));
    let end = widgets::title_in(f, col.x, col.y, col.width.saturating_sub(1), "Result", &[sp(title, fg(Role::Text))], focused);
    // the schema at the right end, whole or cut, when the title leaves room for it
    let free = (col.right() - 1).saturating_sub(end + 2) as usize;
    if !view.schema.is_empty() && free >= 12 {
        let schema = fit(&view.schema, view.schema.width().min(free));
        f.render_widget(Paragraph::new(sp(schema.clone(), fg(Role::Faint))), Rect { x: col.right() - 1 - schema.width() as u16, y: col.y, width: schema.width() as u16, height: 1 });
    }
    {
        let mut reg = app.regions.borrow_mut();
        reg.pane(col, Focus::LabResult);
        reg.hit(col, Hit::Lab(LabHit::Pane(RESULT)));
        // the balloon of the pane: what is shown, whole
        let tip = match (app.lab.result.is_some(), app.lab.op()) {
            (false, Some(op)) => Tip::Op(op.name),
            _ if view.schema.is_empty() => Tip::Text(view.title.clone()),
            _ => Tip::Text(format!("{}\n{}", view.title, view.schema)),
        };
        reg.tip(Rect { height: 1, ..col }, tip);
    }
    lab_render::draw(f, app, Rect { y: col.y + 1, height: col.height - 1, ..col }, view, focused);
}

/// One key and what it does, for the actions row of a popup.
fn action(key: &str, label: &str) -> [Span<'static>; 3] {
    [sp(key.to_string(), strong(Role::Text)), sp(format!(" {label}"), fg(Role::Muted)), sp("   ", fg(Role::Text))]
}

/// A popup of the lab: a box in the middle of the body with a list, a rule and a row of
/// actions under it. Returns the box, the rows of the list and the actions row.
fn popup(f: &mut Frame, area: Rect, title: &str, width: u16, rows: usize, head: u16) -> Option<(Rect, Rect, Rect)> {
    if area.width < 24 || area.height < 7 {
        return None;
    }
    let width = width.min(area.width - 4);
    let height = (rows.min(1000) as u16 + head + 4).min(area.height - 2).max(6);
    let rect = Rect { x: area.x + (area.width - width) / 2, y: area.y + (area.height - height) / 2, width, height };
    let inner = widgets::boxed(f, rect, title, Role::Muted);
    if inner.height < head + 3 || inner.width < 8 {
        return None;
    }
    let list = Rect { y: inner.y + head, height: inner.height - head - 2, ..inner };
    widgets::box_rule(f, rect, list.bottom(), Role::Muted);
    Some((rect, list, Rect { x: inner.x + 2, y: inner.bottom() - 1, width: inner.width.saturating_sub(3), height: 1 }))
}

fn draw_picker(f: &mut Frame, app: &App, area: Rect) {
    let Some(p) = &app.lab.picker else { return };
    let node = app.lab.form.node(&p.path);
    let n = app.entries.len() + 1;
    let Some((rect, list, actions)) = popup(f, area, if p.multi { "Models" } else { "Model" }, 64, n, 0) else { return };
    let typing = app.focus == Focus::LabEdit && app.lab.editing == Some(Editing::PickText);
    let (w, h) = (list.width.saturating_sub(3) as usize, list.height as usize);
    let first = window(p.sel, n, h);
    let mut lines = Vec::new();
    let mut cursor = None;
    {
        let mut reg = app.regions.borrow_mut();
        reg.hit(area, Hit::Lab(LabHit::PickClose));
        for i in first..(first + h).min(n) {
            let y = list.y + (i - first) as u16;
            match app.entries.get(i) {
                Some(e) => {
                    let on = node.map(|x| if p.multi { x.picks.contains(&e.id) } else { x.text == e.id }).unwrap_or(false);
                    let label = format!("{}  {}", e.id, e.display_name);
                    lines.push(Line::from(vec![sp(format!("{} ", if on { glyph::ON } else { glyph::OFF }), fg(if on { Role::Text } else { Role::Faint })), sp(fit(&label, w.saturating_sub(2)), if i == p.sel { strong(Role::Text) } else { fg(if e.runnable() { Role::Text } else { Role::Faint }) })]));
                }
                None => lines.push(Line::from(sp(fit(if typing { "" } else { "type an ID or a directory…" }, w), fg(Role::Muted)))),
            }
            reg.hit(Rect { y, height: 1, ..list }, Hit::Lab(LabHit::Pick(i)));
            if i == p.sel {
                cursor = Some(y);
            }
        }
    }
    f.render_widget(Paragraph::new(lines), Rect { x: list.x + 2, width: w as u16, ..list });
    let keys: Vec<Span> = if typing {
        [action("Enter", "use it"), action("Tab", "complete"), action("Esc", "back")].concat()
    } else if p.multi {
        [action("Space", "toggle"), action("Enter", "done"), action("Esc", "cancel")].concat()
    } else {
        [action("Enter", "pick"), action("Esc", "cancel")].concat()
    };
    f.render_widget(Paragraph::new(Line::from(keys)), actions);
    widgets::fill(f, Rect { x: rect.x + 1, y: rect.y + 1, width: rect.width - 2, height: rect.height - 2 }, Role::Raised);
    if let Some(y) = cursor {
        lab_render::cursor_row(f, list, y, true);
        // the last row is the text box while an ID or a directory is typed
        if typing && p.sel + 1 == n {
            draw_edit(f, app, Rect { x: list.x + 2, y, width: w as u16, height: 1 });
        }
    }
}

/// The directory browser, over the view: the directory, its rows, and its keys.
fn draw_browser(f: &mut Frame, app: &App, area: Rect) {
    let Some(b) = &app.lab.browser else { return };
    let n = b.rows();
    let what = match &b.target {
        BrowseFor::Field(p) => app.lab.form.name(p),
        BrowseFor::Edit => "path".into(),
    };
    let Some((rect, list, actions)) = popup(f, area, &format!("Browse  {what}"), 78, n, 1) else { return };
    let w = list.width.saturating_sub(3) as usize;
    // the directory on top: its end is what matters when it is long
    let dir = b.dir.display().to_string();
    let dir = if dir.width() > w { format!("{}{}", glyph::ELLIPSIS, dir.chars().rev().take(w.saturating_sub(1)).collect::<Vec<_>>().into_iter().rev().collect::<String>()) } else { dir };
    f.render_widget(Paragraph::new(Line::from(sp(dir, strong(Role::Text)))), Rect { x: list.x + 2, y: list.y - 1, width: w as u16, height: 1 });
    let h = list.height as usize;
    let first = window(b.sel, n, h);
    let mut lines = Vec::new();
    let mut cursor = None;
    {
        let mut reg = app.regions.borrow_mut();
        reg.hit(area, Hit::Lab(LabHit::PickClose));
        reg.scroll(list, Scroll::Lab(FORM));
        for i in first..(first + h).min(n) {
            let y = list.y + (i - first) as u16;
            let (mark, label, role) = match i {
                0 => ("✓ ", "use this directory".to_string(), Role::Text),
                1 => ("↑ ", if b.dir.parent().is_some() { "../".to_string() } else { "(no directory above)".to_string() }, Role::Muted),
                _ => {
                    let e = &b.entries[i - BROWSE_HEAD];
                    if e.dir { ("▸ ", format!("{}/", e.name), Role::Text) } else { ("  ", e.name.clone(), Role::Muted) }
                }
            };
            lines.push(Line::from(vec![sp(mark, fg(Role::Faint)), sp(fit(&label, w.saturating_sub(2)), if i == b.sel { strong(Role::Text) } else { fg(role) })]));
            reg.hit(Rect { y, height: 1, ..list }, Hit::Lab(LabHit::Pick(i)));
            if i == b.sel {
                cursor = Some(y);
            }
        }
    }
    f.render_widget(Paragraph::new(lines), Rect { x: list.x + 2, width: w as u16, ..list });
    let keys: Line = match &b.error {
        Some(e) => Line::from(sp(fit(&format!("{} cannot read this directory: {e}", glyph::REMOVE), w), strong(Role::Error))),
        None => Line::from([action("Enter", "open"), action("Space", "pick"), action("←", "up"), action(".", if b.hidden { "hide dotfiles" } else { "dotfiles" }), action("~", "models root"), action("Esc", "close")].concat()),
    };
    f.render_widget(Paragraph::new(keys), actions);
    widgets::fill(f, Rect { x: rect.x + 1, y: rect.y + 1, width: rect.width - 2, height: rect.height - 2 }, Role::Raised);
    if let Some(y) = cursor {
        lab_render::cursor_row(f, list, y, true);
    }
}

// ---- tests -----------------------------------------------------------------------------------

/// The lab's form items beyond plain fields: the one-line lists and choice sets (a sweep's
/// scales and FP32 / N64), the `a - b + c` line of a weighted sum, the scatter coloured by
/// layer, the directory browser. Each test drives the form by keys to a run, checks the
/// argument object the op was handed against a literal, and reads the drawn result back from
/// a `TestBackend` buffer. Everything runs on the hermetic root (`tests/fixtures/root_tiny`)
/// over a fixed memory probe and writes only under the system temp directory.
#[cfg(test)]
mod tests {
    use super::super::lab_render::{Widget, GROUP_ROLES};
    use super::super::View;
    use super::*;
    use tachibana::resources::{FixedProbe, Governor, GovernorConfig};
    use ratatui::backend::TestBackend;
    use ratatui::buffer::Buffer;
    use ratatui::style::Color;
    use ratatui::Terminal;
    use std::sync::atomic::{AtomicUsize, Ordering};

    const GIB: u64 = 1 << 30;
    const W: u16 = 150;
    const H: u16 = 46;
    const TEXTS: [&str; 3] = ["The Wired is not merely a network of computers", "Present day, present time. The girl sat in front", "People say the network is only a medium"];

    fn tmp(name: &str) -> PathBuf {
        static N: AtomicUsize = AtomicUsize::new(0);
        let d = std::env::temp_dir().join(format!("tachibana-lab-items-{}-{name}-{}", std::process::id(), N.fetch_add(1, Ordering::Relaxed)));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        d
    }

    /// The app in the lab view, on the hermetic root over a fake machine with memory to spare.
    fn app() -> App {
        let root = PathBuf::from(format!("{}/tests/fixtures/root_tiny", env!("CARGO_MANIFEST_DIR")));
        let probe = Arc::new(FixedProbe::machine(64 * GIB, 32 * GIB, 8));
        let cfg = GovernorConfig { headroom_bytes: Some(0), safety_factor: 1.0, worker_overhead_bytes: 0, probe_ttl_ms: 0, ..Default::default() };
        let mut a = App::with_ctx(Ctx::open_with(root, Governor::new(probe, cfg, None)).unwrap()).unwrap();
        // nothing here writes a report: a path under the temp directory that is never made
        a.report_dir = std::env::temp_dir().join(format!("tachibana-lab-items-{}-reports-unused", std::process::id()));
        key(&mut a, KeyCode::Char('5'));
        assert_eq!(a.view, View::Lab);
        a
    }

    fn frame(a: &mut App, w: u16, h: u16) -> Buffer {
        let mut t = Terminal::new(TestBackend::new(w, h)).unwrap();
        t.draw(|f| ui::draw(f, a)).unwrap();
        t.backend().buffer().clone()
    }

    fn text_of(buf: &Buffer) -> String {
        let mut s = String::new();
        for y in 0..buf.area.height {
            let line: String = (0..buf.area.width).map(|x| buf[(x, y)].symbol()).collect();
            s.push_str(line.trim_end());
            s.push('\n');
        }
        s
    }

    fn screen(a: &mut App, w: u16, h: u16) -> String {
        text_of(&frame(a, w, h))
    }

    /// `TACHIBANA_SHOW=items cargo test --bin tachibana tui::lab::tests -- --nocapture`
    /// prints the screens these tests assert on.
    fn show(a: &mut App, what: &str) {
        if std::env::var("TACHIBANA_SHOW").map(|v| v == "items").unwrap_or(false) {
            println!("---- {what}\n{}", screen(a, 124, 30));
        }
    }

    /// The cell where `needle` starts: on row `on` when given, else on the first row that
    /// holds it.
    fn find(buf: &Buffer, needle: &str, on: Option<u16>) -> Option<(u16, u16)> {
        let want: Vec<&str> = needle.split("").filter(|c| !c.is_empty()).collect();
        for y in on.map(|y| y..y + 1).unwrap_or(0..buf.area.height) {
            for x in 0..buf.area.width.saturating_sub(want.len() as u16 - 1) {
                if want.iter().enumerate().all(|(i, c)| buf[(x + i as u16, y)].symbol() == *c) {
                    return Some((x, y));
                }
            }
        }
        None
    }

    fn key(a: &mut App, c: KeyCode) {
        a.on_key(KeyEvent::new(c, KeyModifiers::NONE));
    }

    fn ctrl(a: &mut App, c: char) {
        a.on_key(KeyEvent::new(KeyCode::Char(c), KeyModifiers::CONTROL));
    }

    fn type_text(a: &mut App, s: &str) {
        for ch in s.chars() {
            key(a, KeyCode::Char(ch));
        }
    }

    fn wait(a: &mut App, what: &str, done: impl Fn(&mut App) -> bool) {
        let t0 = Instant::now();
        loop {
            a.drain();
            a.tick();
            if done(a) {
                return;
            }
            std::thread::sleep(Duration::from_millis(2));
            assert!(t0.elapsed() < Duration::from_secs(180), "timed out: {what} (status: {})", a.status);
        }
    }

    /// Selects an op by typing its name into the browser, as a user would.
    fn goto(a: &mut App, op: &str) {
        a.focus = Focus::Normal;
        while !a.lab.filter.is_empty() {
            key(a, KeyCode::Backspace);
        }
        type_text(a, op);
        let i = a.lab.visible().iter().position(|o| o.name == op).unwrap_or_else(|| panic!("{op} is not listed"));
        a.lab_select(i);
        assert_eq!(a.lab.form.op, op);
    }

    fn names(a: &App) -> Vec<String> {
        a.lab.form.rows().iter().map(|r| a.lab.form.name(&r.path)).collect()
    }

    /// A result opens on its summary: checks that, then goes to the section `name` with the
    /// result panel in front, by the key that steps through the sections.
    fn open(a: &mut App, name: &str) {
        let r = a.lab.result.as_ref().expect("a result");
        assert_eq!((r.tab, r.sections[0].name.as_str(), r.sections[0].widget.name()), (0, "summary", "summary"), "a result opens on its summary");
        let at = r.sections.iter().position(|s| s.name == name).unwrap_or_else(|| panic!("no section {name:?} among {:?}", r.sections.iter().map(|s| s.name.as_str()).collect::<Vec<_>>()));
        a.focus = Focus::LabResult;
        for _ in 0..at {
            key(a, KeyCode::Char(']'));
        }
        assert_eq!(a.lab.result.as_ref().unwrap().section().name, name);
    }

    /// The colour a role has in the app's theme at its depth (what a drawn cell carries).
    fn role(a: &App, r: Role) -> Color {
        a.theme.theme().color(r, a.depth)
    }

    /// Puts the form's cursor on a field.
    fn select(a: &mut App, field: &str) {
        let row = names(a).iter().position(|n| n == field).unwrap_or_else(|| panic!("no field {field} among {:?}", names(a)));
        a.focus = Focus::LabForm;
        a.lab.form_sel = row;
    }

    fn shown(a: &App, field: &str) -> String {
        let rows = a.lab.form.rows();
        let row = names(a).iter().position(|n| n == field).unwrap_or_else(|| panic!("no field {field}"));
        a.lab.form.node(&rows[row].path).unwrap().shown()
    }

    /// Sets a field through the keyboard: select its row, Enter, type, Enter.
    fn set(a: &mut App, field: &str, value: &str) {
        select(a, field);
        key(a, KeyCode::Enter);
        assert_eq!(a.focus, Focus::LabEdit, "{field} opens the edit box");
        ctrl(a, 'u');
        type_text(a, value);
        key(a, KeyCode::Enter);
        assert_eq!(a.focus, Focus::LabForm, "{field}: {}", a.status);
    }

    /// Types a model ID through the picker's last row.
    fn pick_model(a: &mut App, field: &str, value: &str) {
        select(a, field);
        key(a, KeyCode::Enter);
        assert!(a.lab.picker.is_some(), "{field} opens the model picker");
        key(a, KeyCode::End);
        key(a, KeyCode::Enter);
        type_text(a, value);
        key(a, KeyCode::Enter);
        assert!(a.lab.picker.is_none() && a.focus == Focus::LabForm);
    }

    /// Adds an item to a list of texts and types it.
    fn add_text(a: &mut App, list: &str, value: &str) {
        select(a, list);
        key(a, KeyCode::Char('+'));
        key(a, KeyCode::Enter);
        assert_eq!(a.focus, Focus::LabEdit, "the new item of {list} opens the edit box");
        type_text(a, value);
        key(a, KeyCode::Enter);
    }

    fn run_op(a: &App, op: &str, args: Value) -> Value {
        ops::run_op(&a.ctx, op, args, &JobCtl::new("fixture")).unwrap_or_else(|e| panic!("{op}: {e:#}"))
    }

    /// Ctrl-R, then the result of `schema`. Returns the argument object the registry was
    /// handed, after checking that the result panel holds the same one.
    fn run(a: &mut App, schema: &str) -> Value {
        let op = a.lab.form.op.clone();
        ctrl(a, 'r');
        let (sent_op, sent) = a.lab.sent.clone().unwrap_or_else(|| panic!("{op} did not start: {}", a.status));
        assert_eq!(sent_op, op);
        a.lab.result = None;
        wait(a, &op, |a| a.lab.result.is_some());
        let r = a.lab.result.as_ref().unwrap();
        assert_eq!(r.schema, schema, "{}: {}", r.title, a.status);
        assert_eq!(r.args.as_ref(), Some(&sent), "the result carries the arguments of its run");
        sent
    }

    /// Item 1: a sweep's scales are typed as one line (numbers and ranges), its modes are
    /// one field that steps through FP32 + N64, FP32, N64; the result has a table per mode
    /// under a scale selector, and `q` switches the mode on the same scale.
    #[test]
    fn lab_sweep_scales_and_quants_are_chosen_in_the_form_and_toggled_in_the_result() {
        let mut a = app();
        let dir = tmp("sweep");
        let vector = dir.join("vector.json").to_str().unwrap().to_string();
        run_op(&a, "steer_fit", json!({"model": "tiny-dense", "pos_texts": [TEXTS[0], TEXTS[2]], "neg_texts": [TEXTS[1]], "spec": {"site": "resid_post.0"}, "out_path": vector}));
        goto(&mut a, "steer_sweep");
        pick_model(&mut a, "model", "tiny-dense");
        set(&mut a, "vector_path", &vector);
        add_text(&mut a, "prompt_texts", TEXTS[0]);
        // the scales: one line, a range with a step and a single number
        select(&mut a, "spec.scales");
        let text = screen(&mut a, W, H);
        assert!(text.contains("numbers") && text.contains("-4..4 step 2"), "the row says how it is typed\n{text}");
        set(&mut a, "spec.scales", "-2..2 step 2, 3.5");
        assert_eq!(shown(&a, "spec.scales"), "-2.0, 0.0, 2.0, 3.5");
        // what is not a number changes nothing and keeps the box open
        select(&mut a, "spec.scales");
        key(&mut a, KeyCode::Enter);
        ctrl(&mut a, 'u');
        type_text(&mut a, "1, two");
        key(&mut a, KeyCode::Enter);
        assert!(a.focus == Focus::LabEdit && a.status.contains("\"two\" is not a number"), "{}", a.status);
        key(&mut a, KeyCode::Esc);
        assert_eq!(shown(&a, "spec.scales"), "-2.0, 0.0, 2.0, 3.5");
        set(&mut a, "spec.scales", "-2 0 2");
        // integers stay integers
        set(&mut a, "spec.targets", "40..42");
        assert_eq!(shown(&a, "spec.targets"), "40, 41, 42");
        select(&mut a, "spec.targets");
        key(&mut a, KeyCode::Enter);
        ctrl(&mut a, 'u');
        type_text(&mut a, "1.5");
        key(&mut a, KeyCode::Enter);
        assert!(a.status.contains("not an integer"), "{}", a.status);
        key(&mut a, KeyCode::Esc);
        // FP32 / N64: Enter steps both -> FP32 -> N64 -> both, Left steps back. The default
        // is on the row itself, folded; Space shows the two items and folds them again
        select(&mut a, "spec.quants");
        assert_eq!(shown(&a, "spec.quants"), "fp32 + n64");
        assert!(!names(&a).iter().any(|n| n == "spec.quants[0]"));
        key(&mut a, KeyCode::Char(' '));
        assert!(names(&a).iter().any(|n| n == "spec.quants[1]"));
        key(&mut a, KeyCode::Char(' '));
        assert!(!names(&a).iter().any(|n| n == "spec.quants[0]"));
        let mut seen = Vec::new();
        for _ in 0..3 {
            key(&mut a, KeyCode::Enter);
            seen.push((shown(&a, "spec.quants"), a.lab.form.arguments().unwrap()["spec"]["quants"].clone()));
        }
        assert_eq!(seen, [("fp32".to_string(), json!(["fp32"])), ("n64".to_string(), json!(["n64"])), ("fp32 + n64".to_string(), json!(["fp32", "n64"]))]);
        key(&mut a, KeyCode::Left);
        assert_eq!(shown(&a, "spec.quants"), "n64");
        assert!(screen(&mut a, W, H).contains("choices"), "the row is tagged as a set of choices");
        key(&mut a, KeyCode::Enter);
        assert_eq!(shown(&a, "spec.quants"), "fp32 + n64");
        // an optional group starts folded
        select(&mut a, "spec.generate");
        key(&mut a, KeyCode::Char(' '));
        set(&mut a, "spec.generate.max_tokens", "4");
        // the op gets exactly this
        let want = json!({
            "model": "tiny-dense", "vector_path": vector, "prompt_texts": [TEXTS[0]],
            "spec": {"scales": [-2.0, 0.0, 2.0], "quants": ["fp32", "n64"], "targets": [40, 41, 42], "generate": {"max_tokens": 4, "stop": [1, 5]}}
        });
        assert_eq!(a.lab.form.arguments().unwrap(), want);
        lab_form::validate(&ops::op_schema(a.lab.op().unwrap()), &want, "steer_sweep").unwrap();
        select(&mut a, "spec.quants");
        show(&mut a, "sweep: the form");
        assert_eq!(run(&mut a, "lain-eval/steer-sweep/v1"), want);
        // the result: a row per scale and mode, as the form asked
        let r = a.lab.result.as_ref().unwrap();
        let got: Vec<(f64, String)> = r.value["report"]["rows"].as_array().unwrap().iter().map(|x| (x["scale"].as_f64().unwrap(), x["quant"].as_str().unwrap().to_string())).collect();
        assert_eq!(got.len(), 6);
        for scale in [-2.0, 0.0, 2.0] {
            for quant in ["fp32", "n64"] {
                assert!(got.contains(&(scale, quant.to_string())), "{scale} {quant} in {got:?}");
            }
        }
        assert_eq!(r.sections.iter().map(|s| s.name.as_str()).collect::<Vec<_>>(), ["summary", "FP32", "N64", "all rows", "json"]);
        // drawn: the scale chips and the two modes over the FP32 table
        open(&mut a, "FP32");
        let buf = frame(&mut a, W, H);
        let text = text_of(&buf);
        let line = text.lines().find(|l| l.contains("scale ") && l.contains("quant")).unwrap_or_else(|| panic!("no selector line\n{text}"));
        assert!(line.contains(" -2 ") && line.contains(" 0 ") && line.contains(" 2 ") && line.contains(" FP32 ") && line.contains(" N64 ") && line.contains("q toggles"), "{line}");
        assert!(text.contains("kl_to_base") && text.contains("sample") && text.contains("in FP32   exact true   cross mode false"), "{text}");
        let cols = text.lines().find(|l| l.contains("kl_to_base")).unwrap();
        assert!(cols.find("scale").unwrap() < cols.find("target_logprob_shift").unwrap() && cols.find("target_logprob_shift").unwrap() < cols.find("kl_to_base").unwrap(), "the scale leads the columns: {cols}");
        let (_, sy) = find(&buf, "scale  -2 ", None).unwrap();
        // the selector line is in the result's column (a row of the form is on the same line)
        let rx = a.regions.borrow().pane_of(Focus::LabResult).expect("the result is a pane").x;
        let find = |buf: &Buffer, needle: &str, on: Option<u16>| -> Option<(u16, u16)> {
            let y = on?;
            let want: Vec<&str> = needle.split("").filter(|c| !c.is_empty()).collect();
            (rx..buf.area.width.saturating_sub(want.len() as u16 - 1)).find(|&x| want.iter().enumerate().all(|(i, c)| buf[(x + i as u16, y)].symbol() == *c)).map(|x| (x, y))
        };
        // a chip is text: the current one is bold, the others are not (no chip is filled)
        let chip = |buf: &Buffer, label: &str| {
            let (x, y) = find(buf, label, Some(sy)).unwrap_or_else(|| panic!("no chip {label:?} on the selector line"));
            assert_eq!(buf[(x + 1, y)].style().bg, buf[(x, y)].style().bg, "the chip {label:?} is not filled");
            buf[(x + 1, y)].style().add_modifier.contains(Modifier::BOLD)
        };
        assert_eq!((chip(&buf, " -2 "), chip(&buf, " 0 "), chip(&buf, " FP32 "), chip(&buf, " N64 ")), (true, false, true, false), "the first scale and FP32 are the current ones");
        // the float side keeps its role
        let (fx, fy) = find(&buf, " FP32 ", Some(sy)).unwrap();
        assert_eq!(buf[(fx + 1, fy)].style().fg, Some(role(&a, Role::Fp32)));
        show(&mut a, "sweep: FP32");
        // down to scale 0, then q: N64, still on scale 0
        key(&mut a, KeyCode::Down);
        key(&mut a, KeyCode::Char('q'));
        show(&mut a, "sweep: q, N64 on the same scale");
        let buf = frame(&mut a, W, H);
        let r = a.lab.result.as_ref().unwrap();
        assert_eq!((r.section().name.as_str(), r.section().cur.0), ("N64", 1));
        assert_eq!((chip(&buf, " -2 "), chip(&buf, " 0 "), chip(&buf, " FP32 "), chip(&buf, " N64 ")), (false, true, false, true));
        let (nx, ny) = find(&buf, " N64 ", Some(sy)).unwrap();
        assert_eq!(buf[(nx + 1, ny)].style().fg, Some(role(&a, Role::N64)));
        let n64: Vec<&Value> = r.value["report"]["rows"].as_array().unwrap().iter().filter(|x| x["quant"] == "n64").collect();
        assert_eq!(n64[1]["scale"].as_f64(), Some(0.0));
        // the N64 rows are not exact, and the header says so (FP32 was fitted and is exact)
        let text = text_of(&buf);
        assert!(text.contains("in N64   exact false   cross mode true") && !n64[1]["exact"].as_bool().unwrap(), "{text}");
        // a click on a mode chip, and q again from the last scale
        key(&mut a, KeyCode::End);
        key(&mut a, KeyCode::Char('q'));
        let r = a.lab.result.as_ref().unwrap();
        assert_eq!((r.section().name.as_str(), r.section().cur.0), ("FP32", 2));
        let n64 = a.lab.result.as_ref().unwrap().sections.iter().position(|s| s.name == "N64").unwrap();
        a.lab_click(LabHit::Section(n64), 0, 0, 1, false);
        assert_eq!((a.lab.result.as_ref().unwrap().section().name.as_str(), a.lab.result.as_ref().unwrap().section().cur.0), ("N64", 2));
        // q does nothing where there is no selector (the json tab), and small frames draw
        key(&mut a, KeyCode::Char(']'));
        key(&mut a, KeyCode::Char(']'));
        key(&mut a, KeyCode::Char('q'));
        assert_eq!(a.lab.result.as_ref().unwrap().section().name, "json");
        for i in 0..4 {
            a.lab.result.as_mut().unwrap().set_tab(i);
            key(&mut a, KeyCode::End);
            for (w, h) in [(100u16, 30u16), (70, 18), (60, 10)] {
                let _ = screen(&mut a, w, h);
                for (r, _) in a.regions.borrow().hits.iter() {
                    assert!(r.width > 0 && r.height > 0 && r.x + r.width <= w && r.y + r.height <= h, "{w}x{h}: {r:?} leaves the frame");
                }
            }
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Item 2: the terms of a direction are typed as `a - b + c`; each term is also a small
    /// form of its own (the tag chooses its fields). The op gets the terms with their signed
    /// weights, and its neighbours are drawn.
    #[test]
    fn lab_direction_terms_are_typed_as_a_minus_b_plus_c() {
        let mut a = app();
        let dir = tmp("direction");
        let vfile = dir.join("a-b+c.json").to_str().unwrap().to_string();
        goto(&mut a, "latent_direction");
        pick_model(&mut a, "model", "tiny-dense");
        select(&mut a, "spec.terms");
        let text = screen(&mut a, W, H);
        assert!(text.contains("a-b+c") && text.contains("a - b + c") && text.contains("class_mean"), "the row says how it is typed\n{text}");
        // a - b + 2c, with a tag shortened to a prefix only one term has
        set(&mut a, "spec.terms", "token:40 - token:41 + 2*tok:42");
        assert_eq!(shown(&a, "spec.terms"), "token:40 - token:41 + 2*token:42");
        let terms = json!([{"term": "token", "token": 40, "weight": 1.0}, {"term": "token", "token": 41, "weight": -1.0}, {"term": "token", "token": 42, "weight": 2.0}]);
        assert_eq!(a.lab.form.arguments().unwrap()["spec"]["terms"], terms);
        // each term is a form: its tag, then the fields of that shape
        for f in ["spec.terms[1].term", "spec.terms[1].token", "spec.terms[1].weight"] {
            assert!(names(&a).iter().any(|n| n == f), "{f} in {:?}", names(&a));
        }
        assert_eq!(shown(&a, "spec.terms[1]"), "token · token 41 · weight -1.0");
        // changing the tag swaps the fields and keeps the weight
        select(&mut a, "spec.terms[1].term");
        key(&mut a, KeyCode::Enter);
        assert_eq!(shown(&a, "spec.terms[1].term"), "row");
        assert!(names(&a).iter().any(|n| n == "spec.terms[1].row") && !names(&a).iter().any(|n| n == "spec.terms[1].token"), "{:?}", names(&a));
        assert_eq!(shown(&a, "spec.terms[1].weight"), "-1.0");
        assert!(a.lab.form.arguments().unwrap_err().contains("row"), "the new shape's required field is named");
        set(&mut a, "spec.terms[1].row", "7");
        assert_eq!(shown(&a, "spec.terms"), "token:40 - row:7 + 2*token:42");
        // other shapes: a class mean, the bare mean, a vector; and a leading minus
        set(&mut a, "spec.terms", "-class_mean:action + 0.5*mean - vector:[1, -2.5e-1]");
        assert_eq!(a.lab.form.arguments().unwrap()["spec"]["terms"], json!([{"term": "class_mean", "class": "action", "weight": -1.0}, {"term": "mean", "weight": 0.5}, {"term": "vector", "vector": [1, -0.25], "weight": -1.0}]));
        assert_eq!(shown(&a, "spec.terms"), "-class_mean:action + 0.5*mean - vector:[1,-0.25]");
        // what cannot be read changes nothing and keeps the box open on what was typed
        for (typed, why) in [("token:40 - bogus:1", "is not one of token, row, class_mean, mean, vector"), ("token", "needs a value"), ("mean:3", "takes no value"), ("x*token:1", "is not a weight")] {
            select(&mut a, "spec.terms");
            key(&mut a, KeyCode::Enter);
            ctrl(&mut a, 'u');
            type_text(&mut a, typed);
            key(&mut a, KeyCode::Enter);
            assert!(a.focus == Focus::LabEdit && a.lab.edit.text == typed && a.status.contains(why), "{typed}: {}", a.status);
            key(&mut a, KeyCode::Esc);
        }
        assert_eq!(shown(&a, "spec.terms"), "-class_mean:action + 0.5*mean - vector:[1,-0.25]");
        // the run: token arithmetic in the embedding space
        set(&mut a, "spec.terms", "token:40 - token:41 + token:42");
        set(&mut a, "spec.k", "3");
        // the file the steer ops read: a path field, so it browses and completes as one
        select(&mut a, "spec.write_vector");
        assert!(screen(&mut a, W, H).contains("b browses"));
        set(&mut a, "spec.write_vector", &vfile);
        let want = json!({"model": "tiny-dense", "spec": {"space": "embedding", "terms": [{"term": "token", "token": 40, "weight": 1.0}, {"term": "token", "token": 41, "weight": -1.0}, {"term": "token", "token": 42, "weight": 1.0}], "k": 3, "write_vector": vfile}});
        assert_eq!(a.lab.form.arguments().unwrap(), want);
        lab_form::validate(&ops::op_schema(a.lab.op().unwrap()), &want, "latent_direction").unwrap();
        select(&mut a, "spec.terms");
        show(&mut a, "direction: the form");
        assert_eq!(run(&mut a, "lain-eval/latent-direction/v1"), want);
        // the op did the sum the line says: e40 - e41 + e42, checked against the single terms
        let r = a.lab.result.as_ref().unwrap();
        let vector = |v: &Value| -> Vec<f64> { v["report"]["vector"].as_array().unwrap().iter().map(|x| x.as_f64().unwrap()).collect() };
        let one = |t: u32| vector(&run_op(&a, "latent_direction", json!({"model": "tiny-dense", "spec": {"space": "embedding", "terms": [{"term": "token", "token": t}], "k": 1}})));
        let (sum, e40, e41, e42) = (vector(&r.value), one(40), one(41), one(42));
        assert!(!sum.is_empty() && sum.iter().enumerate().all(|(i, s)| (s - (e40[i] - e41[i] + e42[i])).abs() < 1e-5));
        assert_eq!(r.value["report"]["neighbors"].as_array().unwrap().len(), 3);
        // and the steer ops take the file it wrote, at raw scales
        let steered = run_op(&a, "steer_apply", json!({"model": "tiny-dense", "vector_path": vfile, "prompt_texts": [TEXTS[0]], "spec": {"scale": 1.0, "generate": {"max_tokens": 2}}}));
        assert_eq!((steered["report"]["schema"].as_str(), steered["report"]["site"].as_str()), (Some("lain-eval/steer-apply/v1"), Some("embed")));
        // drawn: the neighbour table, with the pieces
        open(&mut a, "neighbours");
        let text = screen(&mut a, W, H);
        let r = a.lab.result.as_ref().unwrap();
        assert!(text.contains("neighbours") && text.contains("logit lens") && text.contains("space") && text.contains("norm") && text.contains("piece"), "{text}");
        let first = r.value["report"]["neighbors"][0]["token"].as_u64().unwrap();
        assert!(text.lines().any(|l| l.contains(&format!(" {first} "))), "the nearest token {first} is a row\n{text}");
        // from the result: + / - add the selected neighbour as a term of the form's sum
        let row = |a: &App, i: usize| a.lab.result.as_ref().unwrap().value["report"]["neighbors"][i]["token"].as_u64().unwrap();
        let (n0, n1) = (row(&a, 0), row(&a, 1));
        key(&mut a, KeyCode::Char('-'));
        key(&mut a, KeyCode::Down);
        key(&mut a, KeyCode::Char('+'));
        assert_eq!(shown(&a, "spec.terms"), format!("token:40 - token:41 + token:42 - token:{n0} + token:{n1}"));
        assert!(a.status.contains(&format!("- token:{n0} + token:{n1}")) && a.status.contains("Ctrl-R"), "{}", a.status);
        // from a neighbour query: the direction form is brought up, in the query's space
        goto(&mut a, "latent_neighbors");
        pick_model(&mut a, "model", "tiny-dense");
        select(&mut a, "spec.query");
        while shown(&a, "spec.query") != "token" || a.lab.form.arguments().map(|v| v["spec"]["query"] != "token").unwrap_or(true) {
            key(&mut a, KeyCode::Enter);
        }
        set(&mut a, "spec.token", "40");
        set(&mut a, "spec.k", "4");
        let want = json!({"model": "tiny-dense", "spec": {"space": "embedding", "query": "token", "token": 40, "k": 4}});
        assert_eq!(run(&mut a, "lain-eval/latent-neighbors/v1"), want);
        open(&mut a, "neighbours");
        assert!(screen(&mut a, W, H).contains("neighbours"));
        let (m0, m2) = (row(&a, 0), row(&a, 2));
        assert_ne!(m0, m2);
        // the saved direction form has terms: the rows are appended to them
        key(&mut a, KeyCode::Char('+'));
        assert_eq!(a.lab.form.op, "latent_direction");
        assert_eq!(a.lab.result.as_ref().map(|r| r.schema.as_str()), Some("lain-eval/latent-neighbors/v1"), "the result stays on screen");
        assert!(shown(&a, "spec.terms").ends_with(&format!("+ token:{n1} + token:{m0}")), "{}", shown(&a, "spec.terms"));
        // an empty direction form takes the model and the space of the result
        select(&mut a, "spec.terms");
        key(&mut a, KeyCode::Delete);
        select(&mut a, "model");
        key(&mut a, KeyCode::Delete);
        assert_eq!(a.lab.form.partial(), json!({"spec": {"space": "embedding", "k": 3, "terms": [], "write_vector": vfile}}));
        a.focus = Focus::LabResult;
        key(&mut a, KeyCode::Char('+'));
        key(&mut a, KeyCode::Down);
        key(&mut a, KeyCode::Down);
        key(&mut a, KeyCode::Char('-'));
        let want = json!({"model": "tiny-dense", "spec": {"space": "embedding", "k": 4, "terms": [{"term": "token", "token": m0, "weight": 1.0}, {"term": "token", "token": m2, "weight": -1.0}]}});
        assert_eq!(a.lab.form.arguments().unwrap(), want);
        assert_eq!(run(&mut a, "lain-eval/latent-direction/v1"), want);
        // off a neighbour table (the summary the result opened on) the keys say what they are for
        a.focus = Focus::LabResult;
        assert_eq!(a.lab.result.as_ref().unwrap().section().name, "summary");
        key(&mut a, KeyCode::Char('+'));
        assert!(a.status.contains("neighbour table") && a.lab.form.arguments().unwrap() == want, "{}", a.status);
        for (w, h) in [(100u16, 30u16), (70, 18)] {
            a.focus = Focus::LabForm;
            let _ = screen(&mut a, w, h);
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Item 3: a projection is one site; `a` on its scatter runs the op again for another
    /// site of the same store and overlays it, and the points are coloured by layer.
    #[test]
    fn lab_scatter_adds_sites_and_colours_by_layer() {
        let mut a = app();
        let dir = tmp("layers");
        let store = dir.join("store").to_str().unwrap().to_string();
        run_op(&a, "latent_capture", json!({"model": "tiny-dense", "texts": TEXTS, "spec": {"sites": ["resid_post.0", "resid_post.1", "resid_post.2"], "positions": "all", "threads": 2, "covariance": true}, "out_dir": store}));
        goto(&mut a, "latent_project");
        set(&mut a, "store", &store);
        set(&mut a, "spec.site", "resid_post.0");
        set(&mut a, "spec.points", "12");
        set(&mut a, "spec.seed", "1");
        let want = json!({"store": store, "spec": {"site": "resid_post.0", "points": 12, "seed": 1}});
        assert_eq!(a.lab.form.arguments().unwrap(), want);
        assert_eq!(run(&mut a, "lain-eval/latent-pca/v1"), want);
        open(&mut a, "PC1 x PC2");
        // one site: one layer. The colouring starts by class and o walks class, document, layer
        let text = screen(&mut a, W, H);
        assert!(text.contains("colour: class") && text.contains("a adds a site of the store"), "{text}");
        key(&mut a, KeyCode::Char('o'));
        assert!(screen(&mut a, W, H).contains("colour: document"));
        key(&mut a, KeyCode::Char('o'));
        let text = screen(&mut a, W, H);
        assert!(text.contains("colour: layer") && text.contains("L0 resid_post.0") && !text.contains("L1 resid_post.1"), "{text}");
        // a: the next layer is offered; Enter runs the same op for that site
        key(&mut a, KeyCode::Char('a'));
        assert_eq!((a.focus, a.lab.editing, a.lab.edit.text.as_str()), (Focus::LabEdit, Some(Editing::Site), "resid_post.1"));
        assert!(screen(&mut a, W, H).contains("add a site of the same store"));
        key(&mut a, KeyCode::Enter);
        assert_eq!(a.focus, Focus::LabResult);
        let second = json!({"store": store, "spec": {"site": "resid_post.1", "points": 12, "seed": 1}});
        assert_eq!(a.lab.sent.clone(), Some(("latent_project", second)));
        wait(&mut a, "the second site", |a| a.lab.result.as_ref().map(|r| r.sites.len() == 2).unwrap_or(false));
        assert!(a.status.contains("resid_post.1 added"), "{}", a.status);
        let r = a.lab.result.as_ref().unwrap();
        let Widget::Scatter { pts } = &r.section().widget else { panic!("the scatter stays the section") };
        let of = |layer: &str| -> Vec<String> { pts.iter().filter(|p| p.groups[2] == layer).map(|p| p.label.split("  ").nth(1).unwrap_or("").to_string()).collect() };
        let (l0, l1) = (of("L0 resid_post.0"), of("L1 resid_post.1"));
        assert_eq!((pts.len(), l0.len(), l1.len()), (24, 12, 12));
        assert_eq!(l0, l1, "the same seed samples the same rows at both sites");
        assert_eq!(r.section().mode, 2, "the plot is coloured by layer once it holds two");
        // drawn: two layers in two colours, in the legend and in the plot, and the caveat
        let buf = frame(&mut a, W, H);
        let text = text_of(&buf);
        assert!(text.contains("colour: layer") && text.contains("sites resid_post.0, resid_post.1") && text.contains("each site in its own PC1 x PC2"), "{text}");
        let legend = |buf: &Buffer, label: &str| {
            let (x, y) = find(buf, &format!("● {label}"), None).unwrap_or_else(|| panic!("no legend entry {label:?}\n{}", text_of(buf)));
            buf[(x, y)].style().fg
        };
        let (c0, c1) = (legend(&buf, "L0 resid_post.0"), legend(&buf, "L1 resid_post.1"));
        // the groups take the roles of the ramp, in order
        assert_eq!((c0, c1), (Some(role(&a, GROUP_ROLES[0])), Some(role(&a, GROUP_ROLES[1]))));
        assert_ne!(c0, c1);
        let braille = |buf: &Buffer| -> Vec<Color> {
            let mut seen = Vec::new();
            for y in 0..buf.area.height {
                for x in 0..buf.area.width {
                    let c = &buf[(x, y)];
                    if c.symbol().chars().next().map(|ch| ('\u{2801}'..='\u{28ff}').contains(&ch)).unwrap_or(false) {
                        if let Some(fg) = c.style().fg {
                            if !seen.contains(&fg) {
                                seen.push(fg);
                            }
                        }
                    }
                }
            }
            seen
        };
        let by_layer = braille(&buf);
        assert!(by_layer.contains(&role(&a, GROUP_ROLES[0])) && by_layer.contains(&role(&a, GROUP_ROLES[1])) && by_layer.len() == 2, "the points carry the two layer colours: {by_layer:?}");
        show(&mut a, "scatter: two sites, coloured by layer");
        // the cursor's layer is named; the same site is not added twice; a third one is
        assert!(text.lines().any(|l| l.contains("L0 resid_post.0") || l.contains("L1 resid_post.1")));
        key(&mut a, KeyCode::Char('a'));
        assert_eq!(a.lab.edit.text, "resid_post.2", "the layer after the last one");
        ctrl(&mut a, 'u');
        type_text(&mut a, "resid_post.1");
        key(&mut a, KeyCode::Enter);
        assert!(a.status.contains("in the plot already") && a.lab.runs.is_empty(), "{}", a.status);
        key(&mut a, KeyCode::Char('a'));
        key(&mut a, KeyCode::Enter);
        wait(&mut a, "the third site", |a| a.lab.result.as_ref().map(|r| r.sites.len() == 3).unwrap_or(false));
        let buf = frame(&mut a, W, H);
        assert_eq!(legend(&buf, "L2 resid_post.2"), Some(role(&a, GROUP_ROLES[2])));
        assert_eq!(braille(&buf).len(), 3);
        // a site the store does not hold: the op's own error, and the plot is kept
        key(&mut a, KeyCode::Char('a'));
        ctrl(&mut a, 'u');
        type_text(&mut a, "resid_post.3");
        key(&mut a, KeyCode::Enter);
        wait(&mut a, "the missing site", |a| a.lab.runs.is_empty());
        let r = a.lab.result.as_ref().unwrap();
        assert!(a.status.contains("not added") && r.sites.len() == 3 && matches!(r.section().widget, Widget::Scatter { .. }), "{}", a.status);
        // back to colouring by class: the layers no longer split the colours
        key(&mut a, KeyCode::Char('o'));
        let text = screen(&mut a, W, H);
        assert!(text.contains("colour: class") && !text.contains("● L2"), "{text}");
        // a site asked from one plot is not added to another one opened meanwhile
        let other = json!({"store": store, "spec": {"site": "resid_post.0", "points": 12, "seed": 2}});
        let shown_now = run_op(&a, "latent_project", other.clone());
        a.lab_show("seed 1".into(), run_op(&a, "latent_project", want.clone()), Some(want.clone()));
        open(&mut a, "PC1 x PC2");
        key(&mut a, KeyCode::Char('a'));
        key(&mut a, KeyCode::Enter);
        assert_eq!(a.lab.runs.len(), 1);
        a.lab_show("seed 2".into(), shown_now, Some(other));
        wait(&mut a, "the late site", |a| a.lab.runs.is_empty());
        let r = a.lab.result.as_ref().unwrap();
        assert!(a.status.contains("not the run it was asked from") && r.title == "seed 2" && r.sites == ["resid_post.0"], "{}", a.status);
        for (w, h) in [(100u16, 30u16), (70, 18), (60, 10)] {
            let _ = screen(&mut a, w, h);
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Every path below `dir` with its size and modification time: what a writer would change.
    fn snapshot(dir: &Path) -> Vec<(PathBuf, u64, Option<std::time::SystemTime>)> {
        let mut out = Vec::new();
        let mut stack = vec![dir.to_path_buf()];
        while let Some(d) = stack.pop() {
            for e in std::fs::read_dir(&d).unwrap().map(|e| e.unwrap()) {
                let m = e.metadata().unwrap();
                out.push((e.path(), if m.is_dir() { 0 } else { m.len() }, m.modified().ok()));
                if m.is_dir() {
                    stack.push(e.path());
                }
            }
        }
        out.sort();
        out
    }

    /// Item 4: the directory browser picks a path for a path field (a ledger, an out_dir, a
    /// dataset file) and for the path box. It starts in the models root or where the field's
    /// value points, only reads, and what it picks is what the op gets.
    #[test]
    fn lab_directory_browser_picks_paths_and_writes_nothing() {
        let mut a = app();
        let dir = tmp("browse");
        for d in ["alpha", "beta/inner", ".hidden", "Gamma"] {
            std::fs::create_dir_all(dir.join(d)).unwrap();
        }
        for (f, text) in [("beta/notes.jsonl", "{\"text\": \"the wired\"}\n"), ("zeta.txt", "z"), ("beta/inner/deep.txt", "d")] {
            std::fs::write(dir.join(f), text).unwrap();
        }
        let before = snapshot(&dir);
        let root_before = snapshot(&a.ctx.root);
        let at = |p: &str| dir.join(p).to_str().unwrap().to_string();
        goto(&mut a, "flags_list");
        // an empty field: the browser opens on the models root
        select(&mut a, "ledger");
        let text = screen(&mut a, W, H);
        assert!(text.contains("b browses"), "the row names the key\n{text}");
        key(&mut a, KeyCode::Char('b'));
        let b = a.lab.browser.as_ref().expect("b opens the browser on a path field");
        assert_eq!((b.dir.clone(), b.sel, &b.target), (a.ctx.root.clone(), 0, &BrowseFor::Field(a.lab.form.rows()[a.lab.form_sel].path.clone())));
        assert!(b.entries.iter().any(|e| e.name == "models" && e.dir) && b.entries.iter().any(|e| e.name == "eval_prompts.json" && !e.dir));
        let text = screen(&mut a, W, H);
        assert!(text.contains(" Browse  ledger ") && text.contains("use this directory") && text.contains("models/") && text.contains("eval_prompts.json") && text.contains("Esc close"), "{text}");
        // it takes the keys: the view digits and the form's keys do not leak through
        key(&mut a, KeyCode::Char('2'));
        assert!(a.view == View::Lab && a.lab.browser.is_some());
        key(&mut a, KeyCode::Esc);
        assert!(a.lab.browser.is_none() && shown(&a, "ledger").is_empty(), "Esc changes nothing");
        // a value: the browser opens where it points. A file is selected in its directory
        set(&mut a, "ledger", &at("beta/notes.jsonl"));
        key(&mut a, KeyCode::Char('b'));
        let b = a.lab.browser.as_ref().unwrap();
        assert_eq!((b.dir.clone(), b.entries.iter().map(|e| e.name.as_str()).collect::<Vec<_>>(), b.entries[b.sel - BROWSE_HEAD].name.as_str()), (dir.join("beta"), vec!["inner", "notes.jsonl"], "notes.jsonl"));
        key(&mut a, KeyCode::Esc);
        // a path that does not exist yet: the nearest directory above it
        set(&mut a, "ledger", &at("beta/new/ledger"));
        key(&mut a, KeyCode::Char('b'));
        assert_eq!(a.lab.browser.as_ref().unwrap().dir, dir.join("beta"));
        // up: the directory left is selected; directories first, then files; no dotfiles
        key(&mut a, KeyCode::Left);
        let b = a.lab.browser.as_ref().unwrap();
        assert_eq!(b.dir, dir);
        assert_eq!(b.entries.iter().map(|e| (e.name.as_str(), e.dir)).collect::<Vec<_>>(), [("alpha", true), ("beta", true), ("Gamma", true), ("zeta.txt", false)]);
        assert_eq!(b.entries[b.sel - BROWSE_HEAD].name, "beta");
        key(&mut a, KeyCode::Char('.'));
        assert!(a.lab.browser.as_ref().unwrap().entries.iter().any(|e| e.name == ".hidden"), "`.` lists the dotfiles");
        key(&mut a, KeyCode::Char('.'));
        let b = a.lab.browser.as_ref().unwrap();
        assert!(!b.entries.iter().any(|e| e.name == ".hidden") && b.entries[b.sel - BROWSE_HEAD].name == "beta");
        // a letter jumps to the next entry starting with it; Enter opens a directory
        key(&mut a, KeyCode::Char('g'));
        assert_eq!(a.lab.browser.as_ref().map(|b| b.entries[b.sel - BROWSE_HEAD].name.clone()).as_deref(), Some("Gamma"));
        key(&mut a, KeyCode::Char('a'));
        key(&mut a, KeyCode::Enter);
        let b = a.lab.browser.as_ref().unwrap();
        assert_eq!((b.dir.clone(), b.sel, b.entries.len()), (dir.join("alpha"), 0, 0));
        // drawn: the directory, its rows, each row a click target inside the frame
        for (w, h) in [(W, H), (100, 30), (70, 18)] {
            let text = screen(&mut a, w, h);
            assert!(text.contains(" Browse  ledger ") && text.contains("use this directory") && text.contains("../") && text.contains("alpha"), "{w}x{h}\n{text}");
            let reg = a.regions.borrow();
            assert!(reg.hits.iter().any(|(_, h)| *h == Hit::Lab(LabHit::Pick(0))) && reg.hits.iter().any(|(_, h)| *h == Hit::Lab(LabHit::PickClose)));
            for (r, _) in reg.hits.iter() {
                assert!(r.width > 0 && r.height > 0 && r.x + r.width <= w && r.y + r.height <= h, "{w}x{h}: {r:?} leaves the frame");
            }
        }
        let _ = screen(&mut a, 60, 10);
        key(&mut a, KeyCode::Left);
        show(&mut a, "browser");
        key(&mut a, KeyCode::Enter);
        // "use this directory": the field gets the path, and the op gets the field
        key(&mut a, KeyCode::Enter);
        assert!(a.lab.browser.is_none() && a.focus == Focus::LabForm);
        assert_eq!(shown(&a, "ledger"), at("alpha"));
        let want = json!({"ledger": at("alpha")});
        assert_eq!(a.lab.form.arguments().unwrap(), want);
        assert_eq!(run(&mut a, "lain-eval/flag-list/v1"), want);
        let r = a.lab.result.as_ref().unwrap();
        assert_eq!((r.value["report"]["ledger"].as_str().map(PathBuf::from), r.value["report"]["records"].as_u64()), (Some(dir.join("alpha").join("flags.jsonl")), Some(0)));
        // the summary: every field that fits a line, an empty list as a word
        a.focus = Focus::LabResult;
        let text = screen(&mut a, W, H);
        assert!(text.contains("flags_list") && text.contains("lain-eval/fla"), "{text}");
        let field = |text: &str, k: &str| text.lines().find_map(|l| l.split_once(&format!(" {k}  ")).map(|(_, v)| v.trim().to_string())).unwrap_or_else(|| panic!("no field {k}\n{text}"));
        assert_eq!((field(&text, "records"), field(&text, "flags")), ("0".to_string(), "none".to_string()));
        assert!(field(&text, "ledger").starts_with(&at("alpha")[..12]), "{text}");
        // the tree, one tab away, has the values as they are
        open(&mut a, "json");
        let text = screen(&mut a, W, H);
        assert!(text.contains("records  0") && text.contains("ledger  \"") && text.contains("flags  []"), "{text}");
        // by mouse: a right click on a path field opens the browser; a click selects a row,
        // a second click opens it; a click outside closes
        select(&mut a, "ledger");
        let row = a.lab.form_sel;
        a.lab_click(LabHit::Field(row), 0, 0, -1, false);
        assert_eq!(a.lab.browser.as_ref().map(|b| b.dir.clone()), Some(dir.join("alpha")));
        a.lab_click(LabHit::Pick(1), 0, 0, 1, false);
        assert_eq!(a.lab.browser.as_ref().map(|b| (b.dir.clone(), b.sel)), Some((dir.join("alpha"), 1)), "one click selects");
        a.lab_click(LabHit::Pick(1), 0, 0, 1, false);
        assert_eq!(a.lab.browser.as_ref().map(|b| b.dir.clone()), Some(dir.clone()), "the second click on `..` goes up");
        a.lab_wheel(FORM, -1);
        assert_eq!(a.lab.browser.as_ref().unwrap().sel, BROWSE_HEAD + 1, "the wheel moves the browser's cursor");
        a.lab_click(LabHit::PickClose, 0, 0, 1, false);
        assert!(a.lab.browser.is_none() && shown(&a, "ledger") == at("alpha"));
        // Space picks the selected directory without opening it
        key(&mut a, KeyCode::Char('b'));
        key(&mut a, KeyCode::Left);
        key(&mut a, KeyCode::Char('b'));
        key(&mut a, KeyCode::Char(' '));
        assert_eq!(shown(&a, "ledger"), at("beta"));
        // a dataset's path: the dataset is a small form of its own, its path a path field
        goto(&mut a, "latent_capture");
        select(&mut a, "datasets");
        key(&mut a, KeyCode::Char('+'));
        assert_eq!(names(&a)[a.lab.form_sel], "datasets[0]");
        select(&mut a, "datasets[0].kind");
        while shown(&a, "datasets[0].kind") != "jsonl" {
            key(&mut a, KeyCode::Enter);
        }
        set(&mut a, "datasets[0].path", &format!("{}/", at("beta")));
        key(&mut a, KeyCode::Char('b'));
        assert_eq!(a.lab.browser.as_ref().map(|b| b.dir.clone()), Some(dir.join("beta")));
        key(&mut a, KeyCode::Char('n'));
        key(&mut a, KeyCode::Enter);
        assert!(a.lab.browser.is_none());
        assert_eq!(a.lab.form.partial()["datasets"], json!([{"kind": "jsonl", "path": at("beta/notes.jsonl")}]));
        // an out_dir: pick the parent, then type the new directory's name. Nothing is made
        select(&mut a, "out_dir");
        key(&mut a, KeyCode::Enter);
        type_text(&mut a, &at("alp"));
        key(&mut a, KeyCode::Down);
        let b = a.lab.browser.as_ref().expect("Down in a path box opens the browser");
        assert_eq!((b.dir.clone(), &b.target), (dir.clone(), &BrowseFor::Edit));
        key(&mut a, KeyCode::Char('a'));
        key(&mut a, KeyCode::Char(' '));
        assert_eq!((a.focus, a.lab.edit.text.clone()), (Focus::LabEdit, format!("{}/", at("alpha"))), "the box gets the directory and stays open");
        type_text(&mut a, "store-1");
        key(&mut a, KeyCode::Enter);
        assert_eq!(shown(&a, "out_dir"), at("alpha/store-1"));
        assert!(!dir.join("alpha/store-1").exists());
        // Down in a box that holds no path types nothing and opens nothing
        select(&mut a, "texts");
        key(&mut a, KeyCode::Char('+'));
        key(&mut a, KeyCode::Enter);
        key(&mut a, KeyCode::Down);
        assert!(a.lab.browser.is_none() && a.focus == Focus::LabEdit);
        key(&mut a, KeyCode::Esc);
        key(&mut a, KeyCode::Char('b'));
        assert!(a.lab.browser.is_none() && a.status.contains("path field"), "{}", a.status);
        // the path boxes (a form file, a result file) browse too; a file picked fills the box
        ctrl(&mut a, 'p');
        ctrl(&mut a, 'u');
        type_text(&mut a, &at("beta/inner/"));
        key(&mut a, KeyCode::Down);
        key(&mut a, KeyCode::Char('d'));
        key(&mut a, KeyCode::Enter);
        assert_eq!((a.lab.browser.is_none(), a.lab.edit.text.clone()), (true, at("beta/inner/deep.txt")));
        key(&mut a, KeyCode::Esc);
        // a directory that cannot be read says so and still leaves by `..`
        let mut gone = Browser::open(&at("alpha"), &a.ctx.root, BrowseFor::Edit);
        gone.enter(dir.join("no-such-directory"));
        assert!(gone.error.is_some() && gone.entries.is_empty() && gone.rows() == BROWSE_HEAD);
        gone.up();
        assert_eq!((gone.dir.clone(), gone.error.clone()), (dir.clone(), None));
        // `~` returns to the models root, and a value with nothing above it opens there
        gone.up();
        a.lab.browser = Some(gone);
        key(&mut a, KeyCode::Char('~'));
        assert_eq!(a.lab.browser.as_ref().map(|b| b.dir.clone()), Some(a.ctx.root.clone()));
        a.lab.browser = None;
        assert_eq!(Browser::open("no-such-relative/dir", &a.ctx.root, BrowseFor::Edit).dir, a.ctx.root);
        assert_eq!(Browser::open("models/tiny-dense/config.json", &a.ctx.root, BrowseFor::Edit).dir, a.ctx.root.join("models/tiny-dense"), "a relative path is looked up under the root");
        // nothing was written, anywhere it looked
        assert_eq!(snapshot(&dir), before, "the browser (and flags_list) only read");
        assert_eq!(snapshot(&a.ctx.root), root_before);
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// The form items under the four: which schemas get them, and that they round-trip.
    #[test]
    fn lab_form_unions_lists_and_sums_follow_the_schema() {
        use lab_form::{parse_numbers, union_of, Form};
        let term = |tag: &str, extra: Value, req: &[&str]| {
            let mut props = serde_json::Map::new();
            props.insert("term".into(), json!({"type": "string", "enum": [tag]}));
            props.insert("weight".into(), json!({"type": "number", "default": 1.0}));
            for (k, v) in extra.as_object().unwrap() {
                props.insert(k.clone(), v.clone());
            }
            let mut required = vec![json!("term")];
            required.extend(req.iter().map(|r| json!(r)));
            json!({"type": "object", "description": format!("the {tag} shape"), "properties": props, "required": required})
        };
        let terms = json!({"anyOf": [term("token", json!({"token": {"type": "integer", "minimum": 0}}), &["token"]), term("mean", json!({}), &[])]});
        let schema = json!({
            "type": "object",
            "properties": {
                "terms": {"type": "array", "items": terms},
                "scales": {"type": "array", "items": {"type": "number"}},
                "ids": {"type": "array", "items": {"type": "integer", "minimum": 0}},
                "modes": {"type": "array", "items": {"type": "string", "enum": ["a", "b", "c"]}},
                "docs": {"type": "array", "items": {"type": "array", "items": {"type": "integer"}}},
                "names": {"type": "array", "items": {"type": "string"}},
                "pick": terms,
                "loose": {"anyOf": [{"type": "string", "enum": ["x"]}, {"type": "object", "properties": {"n": {"type": "integer"}}}]},
                "same": {"anyOf": [term("t", json!({}), &[]), term("t", json!({}), &[])]},
                "write": {"type": "string", "description": "A path: where it goes."}
            }
        });
        // only a union with a tag gets a form; the others stay raw JSON
        assert_eq!(union_of(&terms).map(|(t, a)| (t, a.len())), Some(("term".to_string(), 2)));
        assert!(union_of(&schema["properties"]["loose"]).is_none() && union_of(&schema["properties"]["same"]).is_none() && union_of(&json!({"oneOf": [{"type": "object"}]})).is_none());
        let mut f = Form::new("synthetic", &schema);
        let at = |f: &Form, k: &str| f.root.children.iter().position(|c| c.key == k).unwrap();
        let kinds: Vec<(String, Kind, String)> = f.root.children.iter().map(|c| (c.key.clone(), c.kind, c.tag())).collect();
        for (k, kind, tag) in [("terms", Kind::Array, "a-b+c"), ("scales", Kind::Array, "numbers"), ("ids", Kind::Array, "numbers"), ("modes", Kind::Array, "choices"), ("docs", Kind::Array, "list"), ("names", Kind::Array, "list"), ("pick", Kind::Object, "variant"), ("loose", Kind::Raw, "json"), ("same", Kind::Raw, "json"), ("write", Kind::Path, "path")] {
            assert!(kinds.contains(&(k.to_string(), kind, tag.to_string())), "{k}: {kinds:?}");
        }
        // number lists: commas, spaces, ranges both ways, a step; integers checked
        assert_eq!(parse_numbers("-2, 0  2,5..3, 0..1 step 0.25").unwrap(), [-2.0, 0.0, 2.0, 5.0, 4.0, 3.0, 0.0, 0.25, 0.5, 0.75, 1.0]);
        assert_eq!(parse_numbers("0..1 step 0.1").unwrap()[3], 0.3);
        assert_eq!(parse_numbers("").unwrap(), Vec::<f64>::new());
        for bad in ["a", "1..x", "0..1 step 0", "0..1e9"] {
            assert!(parse_numbers(bad).is_err(), "{bad}");
        }
        let (scales, ids, modes, terms_i, pick) = (at(&f, "scales"), at(&f, "ids"), at(&f, "modes"), at(&f, "terms"), at(&f, "pick"));
        f.root.children[scales].set_numbers("1e-3, 2").unwrap();
        f.root.children[ids].set_numbers("3..1").unwrap();
        assert!(f.root.children[ids].set_numbers("0.5").is_err());
        assert_eq!(f.partial(), json!({"scales": [0.001, 2.0], "ids": [3, 2, 1]}));
        // an emptied list is left out again
        f.root.children[scales].set_numbers("").unwrap();
        assert_eq!(f.partial(), json!({"ids": [3, 2, 1]}));
        // a set of three choices: all, then each alone, and round again; backwards too
        let mut seen = Vec::new();
        for _ in 0..4 {
            f.root.children[modes].cycle_choices(1);
            seen.push(f.root.children[modes].shown());
        }
        assert_eq!(seen, ["a + b + c", "a", "b", "c"]);
        assert_eq!(f.partial()["modes"], json!(["c"]));
        f.root.children[modes].cycle_choices(1);
        assert_eq!(f.root.children[modes].shown(), "a + b + c");
        f.root.children[modes].cycle_choices(-1);
        assert_eq!(f.root.children[modes].shown(), "c");
        // a set that is neither (typed item by item) goes to the first state
        f.root.children[modes].load(&json!(["b", "a"]));
        f.root.children[modes].cycle_choices(1);
        assert_eq!(f.root.children[modes].shown(), "a + b + c");
        // the sum: text -> terms -> text, and exponents / signs inside a value are not splits
        f.root.children[terms_i].set_sum("token:3 - 1.5e-1*mean + -2*token:4").unwrap();
        assert_eq!(f.partial()["terms"], json!([{"term": "token", "token": 3, "weight": 1.0}, {"term": "mean", "weight": -0.15}, {"term": "token", "token": 4, "weight": -2.0}]));
        assert_eq!(f.root.children[terms_i].sum_text(), "token:3 - 0.15*mean - 2*token:4");
        // a union outside a list: untouched it sends nothing; its tag chooses the fields
        assert!(f.partial().get("pick").is_none());
        let p = &mut f.root.children[pick];
        assert_eq!(p.children.iter().map(|c| c.key.as_str()).collect::<Vec<_>>(), ["term", "token", "weight"]);
        p.children[0].sel = 1;
        p.children[0].set = true;
        assert!(f.sync());
        assert_eq!(f.root.children[pick].children.iter().map(|c| c.key.as_str()).collect::<Vec<_>>(), ["term", "weight"]);
        assert_eq!(f.partial()["pick"], json!({"term": "mean"}));
        assert!(!f.sync(), "nothing left to rebuild");
        // loading picks the alternative by its tag; an unknown tag is kept as raw JSON
        let args = json!({"pick": {"term": "token", "token": 9, "weight": 0.5}, "terms": [{"term": "mean"}, {"term": "token", "token": 1}], "modes": ["b", "b"], "write": "/x"});
        f.load(&args);
        assert_eq!(f.arguments().unwrap(), args);
        assert_eq!(f.root.children[at(&f, "pick")].shown(), "token · token 9 · weight 0.5");
        let odd = json!({"pick": {"term": "nope", "x": 1}, "terms": [{"term": "nope"}, {"no": "tag"}]});
        f.load(&odd);
        assert_eq!(f.arguments().unwrap(), odd);
        assert_eq!(f.root.children[at(&f, "pick")].kind, Kind::Raw);
        // and through raw JSON and back
        f.load(&args);
        f.root.toggle_raw().unwrap();
        assert_eq!(f.arguments().unwrap(), args);
        f.root.toggle_raw().unwrap();
        assert_eq!((f.arguments().unwrap(), f.root.children[at(&f, "pick")].kind), (args, Kind::Object));
    }
}
