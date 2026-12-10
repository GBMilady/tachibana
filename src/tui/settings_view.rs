//! The settings tab (tab 6): the groups and the profiles at the left, one list of every
//! setting with its value, what it applies to and where the value comes from, and a panel
//! about the selected setting (under the list; a third column from 160 columns).
//!
//! The tab is a client of the bus. What it shows is what `settings_get` answers (`Got`:
//! every row's value, where it comes from and what the file holds; the session's values;
//! the profiles; where a save goes), read again when a `settings` event says something
//! changed, and laid out with the definitions of the settings table
//! (`tachibana::settings::DEFS`: a row's name, kind, range, steps and tip). A change is one
//! call: `settings_set {values, scope: "saved"}` for a value (`null` for the built-in
//! default, one call with every key of a group for "Reset this group"),
//! `settings_profile` for the profile in use and for making, renaming and deleting one,
//! `settings_set {state}` for the directory last browsed. The core checks, stores and
//! saves; the answer says whether a file was written (`saved`) or why not (`not_saved`),
//! and the status line repeats it. A directory is listed by `fs_list`. Nothing here
//! writes a file or holds a copy of the settings.
//!
//! One thing reaches past the client: `Got::of` reads two things `settings_get` does not
//! answer from the context directly (its doc says which). After a change the shell is
//! told (`App::settings_changed`) and applies what changed; what a control of a view
//! changes for the session the shell sends itself (`App::session_sync`), and the tab
//! reads again when it is next shown (`App::settings_stale`).
//!
//! How the three regions of the shell are used (`mouse.rs` gives a click no position):
//! `Hit::Setting(i)` is row `i` of `DEFS`, and the same variant with a part above the row
//! index (`P_VALUE`, `P_BACK`, `P_FWD`) is that row's value cell or one of its arrows;
//! `Hit::SettingGroup(n)` is the left column's cursor at `n` (a group, About, or a
//! profile, which is also recorded as `Hit::Profile(p)`); the rows of a popup are
//! `Hit::Setting(P_POP_ROW + i)`. Every popup holds `Focus::SettingsEdit`, so the shell
//! treats its keys as text and a popup is gone as soon as another view is opened.

use super::mouse::{Hit, Scroll, SettingsCmd, Tip};
use super::theme::{fg, on, Role, ThemeId};
use super::ui::{column_rule, fit, wrap_words};
use super::{glyph, widgets, App, Focus, LineEdit, View};
use crossterm::event::{KeyCode, KeyEvent, KeyModifiers};
use ratatui::layout::Rect;
use ratatui::style::{Modifier, Style};
use ratatui::text::{Line, Span};
use ratatui::Frame;
use serde_json::{json, Map, Value};
use std::cell::{Cell, RefCell};
use std::collections::BTreeSet;
use std::path::{Path, PathBuf};
use tachibana::bus::{self, Event};
use tachibana::settings::{self, key, Def, Fill, Group, IntStep, Kind, Scope, DEFS, GROUPS};
use unicode_width::UnicodeWidthStr;

/// The groups of the settings table; the left column lists them, then About, then the
/// profiles. The left cursor (`SettingsUi::group`) counts over all of them: `0..N` a
/// group, `N` About, `N + 1 + p` profile `p` (0 is `default`: no profile).
pub(super) const N: usize = GROUPS.len();
/// The width of the panel about the selected setting where it is a column of its own.
const SIDE_W: u16 = 46;
/// The width of the label column of that panel.
const LABEL_W: usize = 12;

/// The parts of `Hit::Setting(n)`: `n % PART` is the row, `n / PART` what of it.
pub(super) const PART: usize = 1 << 20;
/// The value cell of a row: a click changes the value (a right click the other way) or
/// opens the edit box.
pub(super) const P_VALUE: usize = PART;
/// The arrow before a value: one step back.
pub(super) const P_BACK: usize = 2 * PART;
/// The arrow after a value: one step on.
pub(super) const P_FWD: usize = 3 * PART;
/// A row of the popup that is open.
pub(super) const P_POP_ROW: usize = 4 * PART;
/// The popup itself: a click on it does nothing.
const P_POP_BODY: usize = 5 * PART;
/// Everything of the view behind a popup: a click there closes it.
pub(super) const P_BACKDROP: usize = 6 * PART;

/// What holds the keyboard while `Focus::SettingsEdit` is the focus.
pub(super) enum Modal {
    /// The value of the selected row, typed in place (`SettingsUi::edit`).
    Value,
    /// The name of a profile to make from the values in force.
    NewProfile,
    /// A new name for this profile.
    RenameProfile(String),
    /// Whether to delete this profile; the cursor is on choice 0 (delete) or 1 (cancel).
    DeleteProfile(String, usize),
    /// The directory browser, for the path setting of the selected row.
    Browse(Browser),
}

/// A list of one directory, to pick a directory (or, for a list of files, a file) from:
/// what `fs_list` answered for it, and a cursor. A variant of the lab's browser
/// (`lab::Browser`), whose navigation is private to the lab: a candidate to merge with it.
pub(super) struct Browser {
    pub dir: PathBuf,
    /// The entries of `dir`, directories first, each with whether it is a directory.
    pub entries: Vec<(String, bool)>,
    /// The cursor: the rows of `head` first ("use this directory", `..`), then the entries.
    pub sel: usize,
    hidden: bool,
    /// Files are listed and picked (a list of files); otherwise directories only.
    files: bool,
    /// The directory above `dir`; none: there is none.
    parent: Option<PathBuf>,
    error: Option<String>,
}

impl Browser {
    fn new(files: bool) -> Browser {
        Browser { dir: PathBuf::new(), entries: Vec::new(), sel: 0, hidden: false, files, parent: None, error: None }
    }

    /// Rows above the entries: "use this directory" (not for files) and `..`.
    fn head(&self) -> usize {
        if self.files {
            1
        } else {
            2
        }
    }

    pub fn rows(&self) -> usize {
        self.head() + self.entries.len()
    }

    /// Takes the answer of `fs_list`: the directory it listed, the one above it, whether
    /// dotfiles are in the list, the entries (the files only for a list of files), and why
    /// the list is empty when the directory could not be read. The cursor goes to the
    /// entry `select` names, else to the one the op says the asked path leads to, else to
    /// the first row.
    fn take(&mut self, listed: anyhow::Result<Value>, select: Option<&str>) {
        let files = self.files;
        match listed {
            Ok(v) => {
                self.dir = PathBuf::from(v["dir"].as_str().unwrap_or_default());
                self.parent = v["parent"].as_str().map(PathBuf::from);
                self.hidden = v["hidden"].as_bool().unwrap_or(self.hidden);
                self.error = v["error"].as_str().map(String::from);
                self.entries = v["entries"]
                    .as_array()
                    .into_iter()
                    .flatten()
                    .filter_map(|e| {
                        let name = e["name"].as_str()?;
                        let is_dir = e["kind"].as_str() == Some("dir");
                        (is_dir || files).then(|| (name.to_string(), is_dir))
                    })
                    .collect();
                let select = select.or_else(|| v["select"].as_str());
                self.sel = select.and_then(|n| self.entries.iter().position(|e| e.0 == n)).map(|i| i + self.head()).unwrap_or(0);
            }
            Err(e) => {
                self.entries.clear();
                self.error = Some(format!("{e:#}"));
                self.sel = 0;
            }
        }
    }

    /// What row `i` is: the directory itself, the way up, or an entry.
    fn row(&self, i: usize) -> BrowseRow {
        let h = self.head();
        if i + 1 == h {
            BrowseRow::Up
        } else if i < h {
            BrowseRow::Here
        } else {
            match self.entries.get(i - h) {
                Some((name, true)) => BrowseRow::Dir(self.dir.join(name)),
                Some((name, false)) => BrowseRow::File(self.dir.join(name)),
                None => BrowseRow::Up,
            }
        }
    }
}

enum BrowseRow {
    Here,
    Up,
    Dir(PathBuf),
    File(PathBuf),
}

/// What decides the first line of the list in a frame.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
enum Anchor {
    /// The cursor row is kept in view.
    #[default]
    Cursor,
    /// The left cursor is on this group (`N`: About): its first line is the list's first,
    /// as far as the end of the list allows.
    Group(usize),
    /// The wheel scrolled the list: it stays where it is until the cursor moves.
    Free,
}

/// State of the settings tab. `App` builds it with `Default`.
#[derive(Default)]
pub struct SettingsUi {
    /// The cursor of the left column: a group (`0..N`), About (`N`), or a profile
    /// (`N + 1 + p`).
    pub group: usize,
    /// The cursor of the list: an index into `settings::DEFS`.
    pub sel: usize,
    /// The first line of the list that is shown. `draw` keeps it inside the list.
    pub scroll: Cell<usize>,
    /// What the list's first line follows, whatever the size of the next frame.
    anchor: Cell<Anchor>,
    /// What was typed in the groups column: settings are filtered by name.
    pub filter: String,
    /// The text being typed while a `Modal` wants one (`Focus::SettingsEdit`). The shell
    /// pastes into it.
    pub edit: LineEdit,
    /// Where a change is saved. `None`: nothing is written (tests, `--no-settings`).
    /// The strip's `saved to <file>` reads it (`App::strip_items`).
    /// `App::settings_fields` copies it from what `settings_get` answered.
    pub save_to: Option<PathBuf>,
    /// The profile in use; empty: none. The strip's `profile <name>` reads it.
    pub profile_name: String,
    /// Settings saved in this session (the tab's info line: `1 changed`).
    pub changed: usize,
    /// What `changed` counts: each setting, profile or group once.
    changed_keys: BTreeSet<String>,
    /// The edit box, prompt, dialog or browser that is open.
    pub(super) modal: Option<Modal>,
    /// The popup was opened from the groups column and gives the keyboard back to it.
    back_to_groups: bool,
    /// What `settings_get` answered last: everything the tab shows of the settings.
    got: RefCell<Got>,
    /// Whether `got` is up to date as far as the tab knows. False until the first read,
    /// and after the shell says it took other settings (`App::settings_mirror`).
    fresh: Cell<bool>,
    /// The last event of the bus `got` already covers: a `settings` event up to it is of
    /// a call the tab made itself and read the answer of.
    seen: Cell<u64>,
}

// ---- what `settings_get` answered -----------------------------------------------------------

/// The ids of a row's `source`, as `settings_get` gives them.
const BUILTIN: &str = "builtin";
const SAVED: &str = "saved";
const ENVIRONMENT: &str = "environment";

/// A row of `settings_get`, as far as the tab reads it.
#[derive(Debug, Clone, Default)]
struct RowView {
    /// The value in force.
    value: Value,
    /// The same as every front end prints it.
    shown: String,
    /// Where it comes from: the id (`BUILTIN`, `SAVED`, ..) and the words ("comes from").
    source: String,
    from: String,
    /// What the file holds, when something outranks it.
    saved: Option<Value>,
}

impl RowView {
    fn of(v: &Value) -> RowView {
        let text = |name: &str| v[name].as_str().unwrap_or_default().to_string();
        RowView { value: v["value"].clone(), shown: text("shown"), source: text("source"), from: text("from"), saved: v.get("saved").cloned() }
    }

    /// What the file holds for the setting: the value in force when that comes from the
    /// file, else what the row gives as `saved`. None: nothing is stored.
    fn own(&self) -> Option<&Value> {
        if self.source == SAVED {
            Some(&self.value)
        } else {
            self.saved.as_ref()
        }
    }
}

/// A profile of `settings_get`.
#[derive(Debug, Clone)]
struct ProfileView {
    name: String,
    /// It extends the saved settings (else the built-in defaults).
    shared: bool,
    values: Map<String, Value>,
}

/// The settings the op changes the row of: for these four it answers with what the
/// governor and the context have in force (the guard's policy with its own scopes, the
/// root this run opened), see `Got::of`.
const RESOLVED: [&str; 4] = [key::MEM_POLICY, key::MEM_HEADROOM_MB, key::MEM_SAFETY, key::MODELS_ROOT];

/// What `settings_get` answered, as the tab reads it.
#[derive(Default)]
struct Got {
    /// One row per entry of `DEFS`, in its order.
    rows: Vec<RowView>,
    /// The values the session holds, by key.
    session: Map<String, Value>,
    profiles: Vec<ProfileView>,
    /// The profile in use.
    profile: Option<String>,
    /// Where a save of this app goes.
    save_target: Option<PathBuf>,
    /// The settings file of this run, and whether it was read or written (it may not
    /// exist yet).
    file: Option<PathBuf>,
    on_disk: bool,
    /// How many values a profile made now would start with.
    seed: usize,
}

impl Got {
    /// Reads the answer of `settings_get` (or of `settings_profile`, which answers alike).
    ///
    /// GAP (the core, two reads of the context that are no call): the op does not answer
    /// them, and the tab showed both before. (1) For the four settings of `RESOLVED` the
    /// op's row is what the governor and the context have in force, not the setting's own
    /// row (its value, where that comes from, what the file holds): the tab lists the
    /// setting, and says what the guard has in force on a line of its own. (2) How many
    /// values a new profile would start with ("starts with the 2 shared values set now"):
    /// `settings_profile {create, from: "effective"}` says it only by making the profile.
    fn of(app: &App, v: &Value) -> Got {
        let listed = v["settings"].as_array().map(Vec::as_slice).unwrap_or_default();
        let rows = DEFS
            .iter()
            .enumerate()
            .map(|(i, d)| {
                if RESOLVED.contains(&d.key) {
                    return app.ctx.read_settings(|s| s.row(d.key)).map(|r| RowView { shown: d.show(&r.value), source: r.source.id().to_string(), from: r.source.label(), value: r.value, saved: r.saved }).unwrap_or_default();
                }
                let is = |r: &&Value| r["key"].as_str() == Some(d.key);
                listed.get(i).filter(is).or_else(|| listed.iter().find(is)).map(RowView::of).unwrap_or_default()
            })
            .collect();
        let profiles = v["profiles"].as_array().into_iter().flatten().map(|p| ProfileView { name: p["name"].as_str().unwrap_or_default().to_string(), shared: p["extends"].as_str() == Some("shared"), values: p["values"].as_object().cloned().unwrap_or_default() }).collect();
        let path = |name: &str| v[name].as_str().map(PathBuf::from);
        Got {
            rows,
            session: v["session"].as_object().cloned().unwrap_or_default(),
            profiles,
            profile: v["profile"].as_str().map(String::from),
            save_target: path("save_target"),
            file: path("file"),
            on_disk: v["sha256"].is_string(),
            seed: app.ctx.read_settings(|s| s.snapshot().len()),
        }
    }

    fn profile(&self, name: &str) -> Option<&ProfileView> {
        self.profiles.iter().find(|p| p.name == name)
    }

    /// The profile at place `p` of the profiles list: `None` is `default`.
    fn profile_at(&self, p: usize) -> Option<String> {
        p.checked_sub(1).and_then(|i| self.profiles.get(i)).map(|p| p.name.clone())
    }

    /// The value a change of row `i` starts from: the session's value when a control of a
    /// view set one, else what the file holds for the key (else the built-in default).
    /// Not the value in force: when the environment or a profile outranks the file, a
    /// step still moves the saved value. For the profile: the one in use.
    fn base(&self, i: usize) -> Value {
        let d = &DEFS[i];
        if d.key == key::PROFILE {
            return self.profile.as_ref().map(|p| json!(p)).unwrap_or(Value::Null);
        }
        match self.session.get(d.key) {
            Some(v) => v.clone(),
            None => self.rows.get(i).and_then(|r| r.own()).cloned().unwrap_or_else(|| d.default_value()),
        }
    }

    /// Whether the file stores which profile the app uses.
    fn profile_stored(&self) -> bool {
        self.rows.iter().zip(DEFS).find(|(_, d)| d.key == key::PROFILE).map(|(r, _)| r.source == SAVED || r.saved.is_some()).unwrap_or(false)
    }
}

/// Reads `settings_get` through the client into the tab's state. A call that fails
/// leaves what was read before.
fn read(app: &App) {
    let ui = &app.settings_ui;
    if let Ok(v) = app.client.call(None, "settings_get", json!({})) {
        *ui.got.borrow_mut() = Got::of(app, &v);
    }
    ui.fresh.set(true);
    ui.seen.set(app.ctx.bus.last_seq());
}

/// Brings what the tab shows up to date: `settings_get` is read when the tab does not
/// know it is current (never read, or the shell said the settings moved:
/// `App::settings_stale`). `draw` and every handler start with it.
fn sync(app: &App) {
    if !app.settings_ui.fresh.get() {
        read(app);
    }
}

// ---- what is listed ------------------------------------------------------------------------

fn group_of(d: &Def) -> usize {
    GROUPS.iter().position(|g| *g == d.group).unwrap_or(0)
}

/// What a group is for, after its name on its title or header.
fn blurb(g: usize) -> &'static str {
    match GROUPS.get(g) {
        Some(Group::Sampling) => "what a new session starts with",
        Some(Group::Chat) => "what a new conversation starts with",
        Some(Group::Arena) => "the side-by-side view",
        Some(Group::Eval) => "the eval suite",
        Some(Group::Paths) => "where models, reports and flags are",
        Some(Group::Memory) => "what a load that does not fit meets",
        Some(Group::Threads) => "worker threads of jobs",
        Some(Group::Display) => "theme, colour and layout",
        Some(Group::Mouse) => "the pointer and balloon help",
        Some(Group::Profiles) => "named sets of overrides",
        None => "read only",
    }
}

fn group_label(g: usize) -> &'static str {
    GROUPS.get(g).map(|g| g.label()).unwrap_or("About")
}

/// The settings the filter leaves, as indexes into `DEFS`: those whose name holds what
/// was typed, in any case.
pub(super) fn visible(filter: &str) -> Vec<usize> {
    let want = filter.trim().to_lowercase();
    (0..DEFS.len()).filter(|i| want.is_empty() || DEFS[*i].name.to_lowercase().contains(&want)).collect()
}

/// One line of the list.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Item {
    Blank,
    /// The header rule of a group (`N`: About). The first group has none: the list's
    /// title row names the group of its first line.
    Head(usize),
    /// A setting, by its index in `DEFS`.
    Row(usize),
    /// A read-only line of About.
    About(usize),
}

/// What About says: the version, then what the About box of the Help menu says, then the
/// state of the strict models root and a line of the glyphs the chrome draws (to try a font).
fn about_rows(app: &App) -> Vec<(String, String)> {
    let mut v = vec![("version".to_string(), format!("tachibana {}", env!("CARGO_PKG_VERSION")))];
    v.extend(app.about_rows());
    let strict = std::env::var("TACHIBANA_REQUIRE_ROOT").map(|s| s == "1").unwrap_or(false);
    v.push(("strict root".to_string(), if strict { "on (TACHIBANA_REQUIRE_ROOT=1): a test that would skip for a missing models root fails" } else { "off: it is TACHIBANA_REQUIRE_ROOT=1 of a test run, not a setting" }.to_string()));
    v.push(("glyphs".to_string(), glyph::CHROME.to_string()));
    v
}

/// The lines of the list under the filter: each group's settings under its header, then
/// About (not while a filter is typed). `roomy` puts a blank line above a header.
fn list_items(app: &App, roomy: bool) -> Vec<Item> {
    let vis = visible(&app.settings_ui.filter);
    let mut v = Vec::new();
    let head = |v: &mut Vec<Item>, g: usize| {
        if !v.is_empty() {
            if roomy {
                v.push(Item::Blank);
            }
            v.push(Item::Head(g));
        }
    };
    for g in 0..N {
        let rows: Vec<usize> = vis.iter().copied().filter(|i| group_of(&DEFS[*i]) == g).collect();
        if rows.is_empty() {
            continue;
        }
        head(&mut v, g);
        v.extend(rows.into_iter().map(Item::Row));
    }
    if app.settings_ui.filter.trim().is_empty() {
        head(&mut v, N);
        v.extend((0..about_rows(app).len()).map(Item::About));
    }
    v
}

/// The lines of the left column.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum LeftItem {
    /// A group, or About (`N`).
    Group(usize),
    Blank,
    ProfilesHead,
    /// A profile: 0 is `default`, the saved settings with no profile over them.
    Profile(usize),
}

fn left_items(got: &Got, room: usize) -> Vec<LeftItem> {
    let profiles = 1 + got.profiles.len();
    let mut v: Vec<LeftItem> = (0..=N).map(LeftItem::Group).collect();
    if N + 3 + profiles <= room {
        v.push(LeftItem::Blank);
    }
    v.push(LeftItem::ProfilesHead);
    v.extend((0..profiles).map(LeftItem::Profile));
    v
}

/// The first of `total` lines to show in `h` rows so that line `at` is among them.
fn window(at: usize, total: usize, h: usize) -> usize {
    if total <= h || h == 0 {
        0
    } else if at < h {
        // the top of the list stays while the cursor is in the first screenful
        0
    } else {
        (at + 1 - h).min(total - h)
    }
}

// ---- where things are ----------------------------------------------------------------------

/// The rectangles of one frame. A pure function of the body, so the key handlers can ask
/// for the same numbers (`App::layout` holds the body of the last frame).
#[derive(Debug, Clone, Copy)]
struct Geo {
    /// The groups and profiles, from the caret column to the gutter before the rule.
    left: Rect,
    /// The column rule right of them.
    rule: u16,
    /// The list, from its caret column: its title row, its column header, its rows.
    list: Rect,
    /// The rows of the list alone.
    rows: Rect,
    /// The panel about the selected setting, with its header rule or title row.
    detail: Rect,
    /// From 160 columns: the panel is a third column, right of this rule.
    side: Option<u16>,
    /// A blank line above each group header of the list.
    roomy: bool,
}

fn geo(body: Rect) -> Geo {
    let lw: u16 = if body.width >= 100 { 25 } else { 22 };
    let rule = body.x + lw;
    let left = Rect { x: body.x + 1, y: body.y, width: lw - 1, height: body.height };
    let x = rule + 1;
    let roomy = body.height >= 28;
    if body.width >= 160 {
        let side = body.right() - SIDE_W - 1;
        let list = Rect { x, y: body.y, width: side - x, height: body.height };
        let rows = Rect { y: body.y + 2, height: body.height.saturating_sub(2), ..list };
        let detail = Rect { x: side + 1, y: body.y, width: SIDE_W, height: body.height };
        Geo { left, rule, list, rows, detail, side: Some(side), roomy }
    } else {
        // the header rule and three, five or seven lines; the list keeps four rows at least
        let lines: u16 = match body.height {
            0..=15 => 3,
            16..=27 => 5,
            _ => 7,
        };
        let panel = (lines + 1).min(body.height.saturating_sub(4));
        let width = body.right().saturating_sub(x);
        let list = Rect { x, y: body.y, width, height: body.height - panel };
        let rows = Rect { y: body.y + 2, height: list.height.saturating_sub(2), ..list };
        let detail = Rect { x, y: list.bottom(), width, height: panel };
        Geo { left, rule, list, rows, detail, side: None, roomy }
    }
}

/// The widths of the four columns of the list, in a text width of `w`: the name (its last
/// two cells are the gap that holds the back arrow), the value, "applies to" (dropped
/// where the list is narrow: the panel says it), "comes from".
#[derive(Debug, Clone, Copy)]
struct ColW {
    name: u16,
    value: u16,
    applies: u16,
    from: u16,
}

fn col_widths(w: u16) -> ColW {
    if w >= 100 {
        ColW { name: 42, value: 24, applies: 16, from: w - 82 }
    } else if w >= 84 {
        ColW { name: 30, value: 22, applies: 16, from: w - 68 }
    } else if w >= 68 {
        ColW { name: w - 44, value: 18, applies: 12, from: 14 }
    } else {
        let value = (w * 3 / 10).max(12);
        ColW { name: w.saturating_sub(value + 12), value, applies: 0, from: 12 }
    }
}

// ---- small drawing helpers -----------------------------------------------------------------

/// Writes `s` at (x, y), cut at column `end` and at the frame. Returns the column after it.
fn put(f: &mut Frame, x: u16, y: u16, s: &str, style: Style, end: u16) -> u16 {
    let area = f.area();
    let end = end.min(area.right());
    if y < area.y || y >= area.bottom() || x < area.x || x >= end {
        return x;
    }
    f.buffer_mut().set_stringn(x, y, s, (end - x) as usize, style).0
}

/// `s` cut to `w` columns, with the ellipsis where it was cut and no padding.
fn clip(s: &str, w: usize) -> String {
    if s.width() <= w {
        s.to_string()
    } else {
        fit(s, w)
    }
}

/// The last `w` columns of `s`.
fn tail(s: &str, w: usize) -> String {
    let mut out: Vec<char> = Vec::new();
    let mut used = 0;
    for c in s.chars().rev() {
        let cw = unicode_width::UnicodeWidthChar::width(c).unwrap_or(0);
        if used + cw > w {
            break;
        }
        used += cw;
        out.push(c);
    }
    out.into_iter().rev().collect()
}

/// Text on one line: a newline and a tab drawn as the glyphs that stand for them.
fn one_line(s: &str) -> String {
    s.chars().map(|c| if c == '\n' { '¶' } else if c == '\t' { '→' } else { c }).collect()
}

/// A value as the list shows it: a switch with its lamp, the rest as the table says.
fn shown(d: &Def, v: &Value) -> String {
    match (d.kind, v) {
        (Kind::Bool, Value::Bool(true)) => format!("{} on", glyph::ON),
        (Kind::Bool, Value::Bool(false)) => format!("{} off", glyph::OFF),
        _ => one_line(&d.show(v)),
    }
}

/// The value in force of a row as the list shows it: a switch with its lamp, the rest
/// as the row prints it.
fn shown_row(d: &Def, row: &RowView) -> String {
    match (d.kind, &row.value) {
        (Kind::Bool, Value::Bool(_)) => shown(d, &row.value),
        _ => one_line(&row.shown),
    }
}

/// The role of a value: FP32 and N64-QAT have their own, a switch that is off is muted.
fn value_role(d: &Def, v: &Value) -> Role {
    match (d.key, v.as_str(), v.as_bool()) {
        (key::PRECISION, Some("fp32"), _) => Role::Fp32,
        (key::PRECISION, Some(_), _) => Role::N64,
        (_, _, Some(false)) => Role::Muted,
        _ => Role::Text,
    }
}

/// The text an edit box starts with: the value as it is stored, so that Enter on an
/// untouched box stores nothing new. (What the list shows would not do: an empty text is
/// shown as `empty`, a directory left at its default as the place's description.)
pub(super) fn raw_text(d: &Def, v: &Value) -> String {
    match (d.kind, v) {
        (_, Value::Null) => String::new(),
        (Kind::Paths, Value::Array(a)) => a.iter().filter_map(|x| x.as_str()).collect::<Vec<_>>().join(", "),
        (Kind::Text | Kind::Dir { .. } | Kind::Sort | Kind::ProfileName, Value::String(s)) => s.clone(),
        (_, Value::Number(n)) => n.to_string(),
        _ => d.show(v),
    }
}

/// Who holds a value in force that is not the stored one, for the status line and the
/// panel. The built-in default can only be that under a profile that extends the built-in
/// defaults: such a profile does not read the saved shared values.
fn held_by(row: &RowView) -> String {
    if row.source == BUILTIN {
        "the profile in use (it extends the built-in defaults)".to_string()
    } else {
        row.from.clone()
    }
}

/// `1 value`, `3 values`.
fn count(n: usize, what: &str) -> String {
    format!("{n} {what}{}", if n == 1 { "" } else { "s" })
}

/// Whether the arrows step this kind of value.
fn steps(d: &Def) -> bool {
    matches!(d.kind, Kind::Bool | Kind::Number { .. } | Kind::Int { .. } | Kind::Choice(_) | Kind::WordOrInt { .. } | Kind::ProfileName)
}

/// The text box of a popup or of a row: the text on the raised surface, the cursor as a
/// bar between two characters, the end of a long text kept in view.
fn draw_edit(f: &mut Frame, edit: &LineEdit, x: u16, y: u16, w: u16) {
    if w < 2 {
        return;
    }
    let end = x + w;
    put(f, x, y, &" ".repeat(w as usize), on(Role::Text, Role::Raised), end);
    let cursor = edit.cursor.min(edit.text.len());
    let before = tail(&one_line(&edit.text[..cursor]), w as usize - 1);
    let cx = put(f, x, y, &before, on(Role::Text, Role::Raised), end);
    let cx = put(f, cx, y, glyph::CURSOR, on(Role::Focus, Role::Raised).add_modifier(Modifier::BOLD), end);
    put(f, cx, y, &one_line(&edit.text[cursor..]), on(Role::Text, Role::Raised), end);
}

fn draw_lines(f: &mut Frame, lines: &[Line<'static>], x: u16, y: u16, w: u16, rows: u16) {
    for (i, line) in lines.iter().take(rows as usize).enumerate() {
        let mut cx = x;
        for s in &line.spans {
            cx = put(f, cx, y + i as u16, &s.content, s.style, x + w);
        }
    }
}

// ---- drawing -------------------------------------------------------------------------------

/// SEAM (shell to view): the settings tab's one entry point. `body` is the whole body of
/// the frame.
pub(super) fn draw(f: &mut Frame, app: &App, body: Rect) {
    if body.width < 50 || body.height < 6 {
        return;
    }
    // what the frame shows is what `settings_get` answers now
    sync(app);
    let got = app.settings_ui.got.borrow();
    let g = geo(body);
    column_rule(f, g.rule, body);
    if let Some(x) = g.side {
        column_rule(f, x, body);
    }
    draw_left(f, app, &got, &g);
    draw_list(f, app, &got, &g);
    draw_detail(f, app, &got, &g);
    join_rules(f, g.rule, body);
    if let Some(x) = g.side {
        join_rules(f, x, body);
    }
    draw_modal(f, app, &got, body);
}

/// Where header rules meet a column rule from one side or from both, the crossing is
/// drawn as one (`widgets::header` joins the side it is drawn from only while the cell
/// still holds the plain rule).
fn join_rules(f: &mut Frame, x: u16, body: Rect) {
    if x == 0 || x + 1 >= f.area().right() {
        return;
    }
    let buf = f.buffer_mut();
    for y in body.y..body.bottom() {
        let is_rule = |cx: u16| buf.cell((cx, y)).map(|c| c.symbol() == glyph::RULE).unwrap_or(false);
        let joint = match (is_rule(x - 1), is_rule(x + 1)) {
            (true, true) => "┼",
            (true, false) => "┤",
            (false, true) => "├",
            (false, false) => continue,
        };
        if let Some(cell) = buf.cell_mut((x, y)) {
            cell.set_symbol(joint);
        }
    }
}

fn draw_left(f: &mut Frame, app: &App, got: &Got, g: &Geo) {
    let ui = &app.settings_ui;
    let r = g.left;
    let focused = app.focus == Focus::Normal;
    // the text ends one cell before the rule: that cell is the gutter
    let end = r.right() - 1;
    let filter: Vec<Span<'static>> = if ui.filter.is_empty() { Vec::new() } else { vec![Span::styled(format!("{}{}", ui.filter, glyph::CURSOR), fg(if focused { Role::Focus } else { Role::Muted }))] };
    widgets::title_in(f, r.x, r.y, r.width - 1, "Settings", &filter, focused);
    let room = r.height.saturating_sub(1) as usize;
    let items = left_items(got, room);
    let at = items.iter().position(|it| matches!(it, LeftItem::Group(n) if *n == ui.group) || matches!(it, LeftItem::Profile(p) if N + 1 + p == ui.group)).unwrap_or(0);
    let first = window(at, items.len(), room);
    let vis = visible(&ui.filter);
    let in_use = got.profile.clone();
    let mut regions: Vec<(Rect, Hit, Option<Hit>, Tip)> = Vec::new();
    for (n, item) in items.iter().enumerate().skip(first).take(room) {
        let y = r.y + 1 + (n - first) as u16;
        let row = Rect { x: r.x, y, width: r.width - 1, height: 1 };
        let cursor = n == at;
        let bg = if !cursor {
            Role::Surface
        } else if focused {
            Role::Sel
        } else {
            Role::Raised
        };
        let st = |role: Role| if cursor { on(role, bg) } else { fg(role) };
        if cursor {
            put(f, row.x, y, &" ".repeat(row.width as usize), st(Role::Text), end);
            put(f, row.x, y, glyph::CARET, st(Role::Focus).add_modifier(Modifier::BOLD), end);
        }
        match *item {
            LeftItem::Blank => {}
            LeftItem::ProfilesHead => widgets::header(f, r.x, y, r.width, "Profiles", &[], &[], false),
            LeftItem::Group(i) => {
                let listed = vis.iter().filter(|d| group_of(&DEFS[**d]) == i).count();
                let empty = i < N && listed == 0;
                put(f, r.x + 2, y, group_label(i), st(if empty { Role::Faint } else { Role::Text }), end);
                if i < N {
                    let c = listed.to_string();
                    put(f, end.saturating_sub(c.width() as u16), y, &c, st(if empty { Role::Faint } else { Role::Muted }), end);
                }
                let n_all = DEFS.iter().filter(|d| group_of(d) == i).count();
                let words = if i < N { format!("{}: {}.\n{}, listed at the right.", group_label(i), blurb(i), count(n_all, "setting")) } else { "About: the version, the models root in force and where it comes from, the settings file, the size of the registry, and a line of every glyph the screen uses.".to_string() };
                regions.push((row, Hit::SettingGroup(i), None, Tip::Text(words)));
            }
            LeftItem::Profile(p) => {
                let name = got.profile_at(p);
                let used = name == in_use;
                let cx = put(f, r.x + 2, y, if used { glyph::ON } else { glyph::OFF }, st(if used { Role::Text } else { Role::Muted }), end);
                let label = name.clone().unwrap_or_else(|| "default".to_string());
                let room = end.saturating_sub(cx + 1) as usize;
                let cx = put(f, cx + 1, y, &clip(&label, room), st(Role::Text), end);
                // the lamp says it too: the words go where a long name needs the room
                if used && cx + 8 <= end {
                    put(f, end - 6, y, "in use", st(Role::Muted), end);
                }
                regions.push((row, Hit::SettingGroup(N + 1 + p), Some(Hit::Profile(p)), Tip::Setting(key::PROFILE)));
            }
        }
    }
    // what a profile is, where the column has the room
    let used = items.len().min(room) as u16;
    let note = wrap_note("a profile is a named set of overrides", (r.width as usize).saturating_sub(4));
    if first == 0 && items.len() + 1 + note.len() <= room {
        for (i, l) in note.iter().enumerate() {
            put(f, r.x + 2, r.y + 2 + used + i as u16, l, fg(Role::Muted), end);
        }
    }
    widgets::scrollbar(f, app, end, r.y + 1, room as u16, items.len(), room, first, Scroll::Settings(0));
    let mut reg = app.regions.borrow_mut();
    reg.pane(Rect { width: r.width + 1, x: r.x - 1, ..r }, Focus::Normal);
    reg.scroll(Rect { width: r.width + 1, x: r.x - 1, ..r }, Scroll::Settings(0));
    for (rect, hit, second, tip) in regions {
        reg.hit(rect, hit);
        if let Some(h) = second {
            reg.hit(rect, h);
        }
        reg.tip(rect, tip);
    }
}

/// Plain word wrap for a few words of a note.
fn wrap_note(s: &str, w: usize) -> Vec<String> {
    let w = w.max(8);
    let mut out: Vec<String> = Vec::new();
    for word in s.split(' ') {
        match out.last_mut() {
            Some(line) if line.width() + 1 + word.width() <= w => {
                line.push(' ');
                line.push_str(word);
            }
            _ => out.push(word.to_string()),
        }
    }
    out
}

/// The list's first line for a frame of `h` rows: what the anchor asks for, not past the
/// end of the list, and never a header on the top row (the title row above the list
/// already names that group).
fn resolve_scroll(ui: &SettingsUi, items: &[Item], h: usize) -> usize {
    let mut first = ui.scroll.get();
    match ui.anchor.get() {
        Anchor::Group(g) => first = items.iter().position(|it| *it == Item::Head(g)).map(|i| i + 1).unwrap_or(0),
        Anchor::Cursor => {
            if let Some(c) = items.iter().position(|it| *it == Item::Row(ui.sel)) {
                if c < first {
                    first = c;
                } else if h > 0 && c >= first + h {
                    first = c + 1 - h;
                }
            }
        }
        Anchor::Free => {}
    }
    first = first.min(items.len().saturating_sub(h));
    while first + 1 < items.len() && matches!(items[first], Item::Blank | Item::Head(_)) {
        first += 1;
    }
    ui.scroll.set(first);
    first
}

fn draw_list(f: &mut Frame, app: &App, got: &Got, g: &Geo) {
    let ui = &app.settings_ui;
    let r = g.list;
    let focused = matches!(app.focus, Focus::Settings) || (app.focus == Focus::SettingsEdit && matches!(ui.modal, Some(Modal::Value)));
    let end = r.right() - 1;
    let tx = r.x + 2;
    let cw = col_widths(end.saturating_sub(tx));
    let items = list_items(app, g.roomy);
    let h = g.rows.height as usize;
    let first = resolve_scroll(ui, &items, h);
    let more = items.len() > h;
    // the title: the group of the first line shown
    let title_group = items.iter().skip(first).chain(items.iter().take(first).rev()).find_map(|it| match it {
        Item::Row(i) => Some(group_of(&DEFS[*i])),
        Item::About(_) => Some(N),
        _ => None,
    });
    match title_group {
        Some(tg) => {
            widgets::title_in(f, r.x, r.y, r.width - 1, group_label(tg), &[Span::styled(blurb(tg), fg(Role::Muted))], focused);
        }
        None => {
            widgets::title_in(f, r.x, r.y, r.width - 1, "Settings", &[Span::styled(format!("no setting has {:?} in its name", ui.filter.trim()), fg(Role::Muted))], focused);
        }
    }
    let (vx, ax, fx) = (tx + cw.name, tx + cw.name + cw.value, tx + cw.name + cw.value + cw.applies);
    let head = fg(Role::Muted);
    put(f, tx, r.y + 1, "setting", head, end);
    put(f, vx, r.y + 1, "value", head, end);
    if cw.applies > 0 {
        put(f, ax, r.y + 1, "applies to", head, end);
    }
    put(f, fx, r.y + 1, "comes from", head, end);
    let about = about_rows(app);
    let editing = app.focus == Focus::SettingsEdit && matches!(ui.modal, Some(Modal::Value));
    let mut regions: Vec<(Rect, Hit, Option<Tip>)> = Vec::new();
    let mut tips: Vec<(Rect, Tip)> = Vec::new();
    for (n, item) in items.iter().enumerate().skip(first).take(h) {
        let y = g.rows.y + (n - first) as u16;
        match *item {
            Item::Blank => {}
            Item::Head(i) => widgets::header(f, r.x, y, r.width - u16::from(more), group_label(i), &[Span::styled(blurb(i), fg(Role::Muted))], &[], false),
            Item::About(j) => {
                let (label, value) = &about[j];
                put(f, tx, y, label, fg(Role::Muted), end);
                let x = tx + 16;
                put(f, x, y, &clip(value, end.saturating_sub(x) as usize), fg(Role::Text), end);
                if value.width() > end.saturating_sub(x) as usize {
                    // cut here: the balloon has it whole
                    tips.push((Rect { x: tx, y, width: end - tx, height: 1 }, Tip::Text(format!("{label}: {value}"))));
                }
            }
            Item::Row(i) => {
                let d = &DEFS[i];
                let Some(row) = got.rows.get(i) else { continue };
                let cursor = i == ui.sel;
                let bg = if !cursor {
                    Role::Surface
                } else if focused {
                    Role::Sel
                } else {
                    Role::Raised
                };
                let st = |role: Role| if cursor { on(role, bg) } else { fg(role) };
                let rect = Rect { x: r.x, y, width: end - r.x, height: 1 };
                if cursor {
                    put(f, r.x, y, &" ".repeat(rect.width as usize), st(Role::Text), end);
                    put(f, r.x, y, glyph::CARET, st(Role::Focus).add_modifier(Modifier::BOLD), end);
                }
                put(f, tx, y, &clip(d.name, cw.name.saturating_sub(3) as usize), st(Role::Text), end);
                regions.push((rect, Hit::Setting(i), Some(Tip::Setting(d.key))));
                if cursor && editing {
                    // the box takes the rest of the row: a path needs the room
                    draw_edit(f, &ui.edit, vx, y, end - vx);
                    regions.push((Rect { x: vx, y, width: end - vx, height: 1 }, Hit::Setting(P_POP_BODY), None));
                    continue;
                }
                // two blanks before the next column
                let v_end = (vx + cw.value).saturating_sub(2).min(end);
                let arrows = cursor && focused && steps(d) && d.kind != Kind::Bool;
                let text = shown_row(d, row);
                let room = (v_end.saturating_sub(vx) as usize).saturating_sub(if arrows { 2 } else { 0 });
                let mut cx = put(f, vx, y, &clip(&text, room), st(value_role(d, &row.value)), v_end);
                // what the file holds, when something outranks it
                if let Some(own) = &row.saved {
                    let saved = format!(" (saved {})", shown(d, own));
                    if cx + 6 < v_end.saturating_sub(if arrows { 2 } else { 0 }) {
                        cx = put(f, cx, y, &clip(&saved, (v_end.saturating_sub(if arrows { 2 } else { 0 }) - cx) as usize), st(Role::Faint), v_end);
                    }
                }
                regions.push((Rect { x: vx, y, width: v_end.saturating_sub(vx), height: 1 }, Hit::Setting(P_VALUE + i), None));
                if arrows {
                    // an arrow that leads nowhere is faint
                    let base = got.base(i);
                    let at_end = |dir: i32| d.key != key::PROFILE && d.step(&base, dir) == base;
                    put(f, vx - 2, y, glyph::BACK, st(if at_end(-1) { Role::Faint } else { Role::Focus }), end);
                    regions.push((Rect { x: vx - 2, y, width: 2, height: 1 }, Hit::Setting(P_BACK + i), None));
                    put(f, cx + 1, y, glyph::CARET, st(if at_end(1) { Role::Faint } else { Role::Focus }), v_end);
                    regions.push((Rect { x: cx, y, width: 2.min(v_end.saturating_sub(cx)), height: 1 }, Hit::Setting(P_FWD + i), None));
                }
                if cw.applies > 0 {
                    put(f, ax, y, &clip(d.scope.label(), cw.applies.saturating_sub(1) as usize), st(Role::Muted), end);
                }
                put(f, fx, y, &clip(&row.from, (cw.from as usize).min(end.saturating_sub(fx) as usize)), st(if row.source == BUILTIN { Role::Muted } else { Role::Text }), end);
            }
        }
    }
    widgets::scrollbar(f, app, end, g.rows.y, g.rows.height, items.len(), h, first, Scroll::Settings(1));
    let mut reg = app.regions.borrow_mut();
    // the pane is the list and, under it, the panel about its cursor row
    let pane = if g.side.is_some() { Rect { width: r.width + g.detail.width + 1, ..r } } else { Rect { height: r.height + g.detail.height, ..r } };
    reg.pane(pane, Focus::Settings);
    reg.scroll(r, Scroll::Settings(1));
    for (rect, hit, tip) in regions {
        if let Some(t) = tip {
            reg.tip(rect, t);
        }
        reg.hit(rect, hit);
    }
    for (rect, tip) in tips {
        reg.tip(rect, tip);
    }
}

/// What the panel says: a name for its header, the words after the name, the words at the
/// right end of the header rule, and its lines.
struct Detail {
    name: String,
    meta: String,
    right: String,
    lines: Vec<Line<'static>>,
    /// Where each row of the panel starts in `lines`: a panel too short for all of them
    /// shows whole rows only.
    starts: Vec<usize>,
}

impl Detail {
    /// The lines that fit in `rows` rows without cutting a row of the panel in two (the
    /// first row, what the setting is, is shown as far as it goes).
    fn fitting(&self, rows: usize) -> &[Line<'static>] {
        let mut end = self.lines.len().min(rows);
        if end < self.lines.len() {
            end = self.starts.iter().copied().filter(|s| *s <= rows).max().unwrap_or(0);
            if end == 0 {
                end = self.lines.len().min(rows);
            }
        }
        &self.lines[..end]
    }
}

fn labelled(out: &mut Rows, label: &str, segs: &[(String, Style)], w: usize) {
    out.starts.push(out.lines.len());
    for (n, l) in wrap_words(segs, w.saturating_sub(LABEL_W).max(8)).into_iter().enumerate() {
        let mut spans = vec![Span::styled(fit(if n == 0 { label } else { "" }, LABEL_W), fg(Role::Muted))];
        spans.extend(l.spans);
        out.lines.push(Line::from(spans));
    }
}

/// The lines of the panel as they are built, with where each row starts.
#[derive(Default)]
struct Rows {
    lines: Vec<Line<'static>>,
    starts: Vec<usize>,
}

/// The range of a setting in the words of the tab (the labels a person types, where the
/// settings table's own `range_text` speaks of stored values).
fn range_words(got: &Got, d: &Def) -> String {
    let num = |x: f64| json!(x).to_string().trim_end_matches(".0").to_string();
    let words = |cs: &[settings::Choice]| cs.iter().map(|c| c.label).collect::<Vec<_>>().join(", ");
    match d.kind {
        Kind::Bool => "on, off".into(),
        Kind::Choice(cs) => words(cs),
        Kind::Number { min, max, step } => format!("{} to {}, in steps of {}", num(min), num(max), num(step)),
        Kind::Int { min, max, step: IntStep::Double } => format!("{min} to {max}, doubles and halves"),
        Kind::Int { min, max, step: IntStep::By(s) } => format!("{min} to {max}, in steps of {s}"),
        Kind::WordOrInt { words: ws, min, max, only, .. } if only.is_empty() => format!("{}, or {min} to {max}", words(ws)),
        Kind::WordOrInt { words: ws, only, .. } => format!("{}, {}", words(ws), only.iter().map(|n| n.to_string()).collect::<Vec<_>>().join(", ")),
        Kind::Text => "text".into(),
        Kind::Dir { words: ws, place } if ws.is_empty() => format!("a directory; empty is the default place: {place}"),
        Kind::Dir { words: ws, place } => format!("a directory, or {}; empty is the default place: {place}", words(ws)),
        Kind::Paths => "files, with a comma between two".into(),
        Kind::Sort => "run order, or a column and a direction: ce asc".into(),
        Kind::ProfileName => {
            let names: Vec<&str> = got.profiles.iter().map(|p| p.name.as_str()).collect();
            if names.is_empty() {
                "none: there is no profile yet".into()
            } else {
                format!("none, {}", names.join(", "))
            }
        }
    }
}

/// The override order of a setting, the most specific first: the links that exist for it.
fn order_words(app: &App, d: &Def) -> String {
    let mut v: Vec<String> = Vec::new();
    if let Some(flag) = d.flag {
        v.push(format!("{flag} on the command line"));
    }
    if d.fill != Fill::None {
        v.push("the call's argument".into());
    }
    if d.key == key::MEM_POLICY || app.keymap.iter().any(|a| a.setting == d.key) {
        v.push("the session".into());
    }
    if !d.env.is_empty() {
        v.push(format!("the environment ({})", d.env.join(", ")));
    }
    if d.key != key::PROFILE {
        v.push("a profile".into());
    }
    v.push("this saved value".into());
    v.push("the built-in".into());
    v.join(", ")
}

fn detail(app: &App, got: &Got, w: usize, side: bool, tip_lines: usize, value_room: usize, applies_first: bool) -> Option<Detail> {
    let ui = &app.settings_ui;
    let text = fg(Role::Text);
    let muted = fg(Role::Muted);
    // in the groups column, on a profile: what that profile is
    if app.focus == Focus::Normal && ui.group > N {
        let p = ui.group - N - 1;
        let in_use = got.profile.clone();
        let mut lines = Rows::default();
        let Some(name) = got.profile_at(p) else {
            lines.lines.extend(wrap_words(&[("The saved settings as they are, with no profile laid over them.".to_string(), text)], w));
            labelled(&mut lines, "in use", &[(if in_use.is_none() { "yes" } else { "no" }.to_string(), text)], w);
            return Some(Detail { name: "Default".into(), meta: "no profile".into(), right: String::new(), lines: lines.lines, starts: lines.starts });
        };
        let prof = got.profile(&name)?;
        lines.lines.extend(wrap_words(&[("A named set of overrides: the values it sets hold while it is in use.".to_string(), text)], w));
        labelled(&mut lines, "in use", &[(if in_use.as_deref() == Some(name.as_str()) { "yes" } else { "no" }.to_string(), text)], w);
        labelled(&mut lines, "extends", &[(if prof.shared { "the saved settings: a value it does not set comes from them" } else { "the built-in defaults: a shared value it does not set is the built-in" }.to_string(), text)], w);
        let mut segs: Vec<(String, Style)> = Vec::new();
        // in the order of the list
        for d in DEFS {
            if let Some(v) = prof.values.get(d.key) {
                if !segs.is_empty() {
                    segs.push((", ".to_string(), muted));
                }
                segs.push((format!("{} {}", d.name, one_line(&d.show(v))), text));
            }
        }
        if segs.is_empty() {
            segs.push(("nothing yet".to_string(), muted));
        }
        labelled(&mut lines, "sets", &segs, w);
        return Some(Detail { name: format!("Profile {name}"), meta: String::new(), right: count(prof.values.len(), "value"), lines: lines.lines, starts: lines.starts });
    }
    let vis = visible(&ui.filter);
    if !vis.contains(&ui.sel) {
        return None;
    }
    let d = &DEFS[ui.sel];
    let row = got.rows.get(ui.sel)?;
    let mut lines = Rows::default();
    // what it is; a theme also says what it looks like
    let mut tip = d.tip.to_string();
    if d.key == key::THEME {
        if let Some(t) = row.value.as_str().and_then(ThemeId::from_name) {
            tip = format!("{tip} {}", t.about());
        }
    }
    if matches!(d.key, key::MODELS_ROOT | key::START_VIEW | key::ARENA_START_SLOTS) {
        tip.push_str(" Read when the app starts.");
    }
    let mut tip = wrap_words(&[(tip, text)], if side { w } else { w.saturating_sub(2) });
    if tip.len() > tip_lines {
        // a short panel keeps a line for the choices: the balloon has the whole text
        tip.truncate(tip_lines);
        if let Some(last) = tip.last_mut() {
            last.spans.push(Span::styled(format!(" {}", glyph::ELLIPSIS), muted));
        }
    }
    lines.lines.extend(tip);
    // what is in force, when it is not what the file holds
    let own = row.own().cloned().unwrap_or_else(|| d.default_value());
    if d.key != key::PROFILE && (!matches!(row.source.as_str(), SAVED | BUILTIN) || row.value != own) {
        let env = if row.source == ENVIRONMENT && !d.env.is_empty() { format!(" ({})", d.env.join(", ")) } else { String::new() };
        let from = if row.source == BUILTIN { "the built-in: the profile in use extends the built-in defaults".to_string() } else { format!("from {}{env}", row.from) };
        labelled(&mut lines, "in force", &[(format!("{} {from}; the saved value is {}", one_line(&row.shown), one_line(&d.show(&own))), text)], w);
    } else if shown_row(d, row).width() > value_room {
        // the list had to cut it
        labelled(&mut lines, "value", &[(one_line(&row.shown), text)], w);
    }
    if d.key == key::MEM_POLICY {
        // the guard has links of its own above the settings: this session, until exit
        let guard = app.lab.res.as_ref().and_then(|r| r["effective_policy"].as_str()).unwrap_or_default().to_string();
        if !guard.is_empty() && row.value.as_str() != Some(guard.as_str()) {
            labelled(&mut lines, "the guard", &[(format!("has {guard} in force for this session or until exit"), text)], w);
        }
    }
    // the choices or the range, and the built-in default beside them where one line holds both
    let default = one_line(&d.show(&d.default_value()));
    let choices = d.choices();
    let closed = matches!(d.kind, Kind::Bool | Kind::Choice(_));
    let (label, mut range): (&str, Vec<Line<'static>>) = if closed {
        let mut segs: Vec<(String, Style)> = Vec::new();
        for (n, (v, name)) in choices.iter().enumerate() {
            if n > 0 {
                segs.push((", ".to_string(), muted));
            }
            segs.push((name.to_string(), if *v == row.value { text.add_modifier(Modifier::BOLD) } else { muted }));
        }
        let all = wrap_words(&segs, w.saturating_sub(LABEL_W + 4).max(8));
        // a long list (the themes) shows the lines around the choice in force
        let cap = if side { 4 } else { 2 };
        let shown = if all.len() > cap {
            let cur = all.iter().position(|l| l.spans.iter().any(|s| s.style.add_modifier.contains(Modifier::BOLD) && !s.content.trim().is_empty())).unwrap_or(0);
            let start = cur.saturating_sub(cap / 2).min(all.len() - cap);
            let mut part: Vec<Line<'static>> = all[start..start + cap].to_vec();
            if start > 0 {
                part[0].spans.insert(0, Span::styled(format!("{} ", glyph::ELLIPSIS), muted));
            }
            if start + cap < all.len() {
                part[cap - 1].spans.push(Span::styled(format!(" {}", glyph::ELLIPSIS), muted));
            }
            part
        } else {
            all
        };
        ("choices", shown)
    } else {
        ("range", wrap_words(&[(range_words(got, d), text)], w.saturating_sub(LABEL_W).max(8)))
    };
    let beside = format!("   built-in default  {default}");
    let mut default_row = true;
    if range.len() == 1 && range[0].width() + beside.width() + LABEL_W <= w {
        range[0].spans.push(Span::styled("   built-in default  ", muted));
        range[0].spans.push(Span::styled(default.clone(), text));
        default_row = false;
    }
    lines.starts.push(lines.lines.len());
    for (n, l) in range.into_iter().enumerate() {
        let mut spans = vec![Span::styled(fit(if n == 0 { label } else { "" }, LABEL_W), muted)];
        spans.extend(l.spans);
        lines.lines.push(Line::from(spans));
    }
    if default_row {
        labelled(&mut lines, "default", &[(default, text)], w);
    }
    let applies = match d.scope {
        Scope::App => "this app only",
        Scope::Shared => "this app; a headless run started with --settings shared, or with a profile",
        Scope::Profile => "this app; a headless run only from a profile that sets it",
    };
    // where the list is too narrow for its "applies to" column, the panel says it first
    if applies_first {
        labelled(&mut lines, "applies to", &[(applies.to_string(), text)], w);
    }
    // its key in the views, from the action table
    if let Some(a) = app.keymap.iter().find(|a| a.setting == d.key && !a.keys.is_empty()) {
        let verb = if a.keys.contains(' ') { "change" } else { "changes" };
        labelled(&mut lines, "key", &[(format!("{} {verb} it for the session only; this value is what a new session starts with", a.keys), text)], w);
    }
    if !applies_first {
        labelled(&mut lines, "applies to", &[(applies.to_string(), text)], w);
    }
    labelled(&mut lines, "order", &[(order_words(app, d), text)], w);
    let headless = if d.scope == Scope::App {
        "a headless run (the CLI, an MCP server) never reads it"
    } else if d.fill != Fill::None {
        "a result that was filled from this value lists it under settings.applied"
    } else if settings::START_KEYS.contains(&d.key) {
        "a result of a run that has it in force lists it under settings.applied"
    } else {
        "a headless run reads it; it fills no argument by itself"
    };
    labelled(&mut lines, "headless", &[(headless.to_string(), text)], w);
    let in_group: Vec<usize> = (0..DEFS.len()).filter(|i| DEFS[*i].group == d.group).collect();
    let nth = in_group.iter().position(|i| *i == ui.sel).unwrap_or(0) + 1;
    Some(Detail { name: d.name.to_string(), meta: d.key.to_string(), right: format!("setting {nth} of {}", in_group.len()), lines: lines.lines, starts: lines.starts })
}

fn draw_detail(f: &mut Frame, app: &App, got: &Got, g: &Geo) {
    let r = g.detail;
    if r.height == 0 || r.width < 12 {
        return;
    }
    let tx = r.x + 2;
    let w = r.right().saturating_sub(tx + 1);
    // what the list's value cell holds: a value it had to cut is given whole in the panel
    let list_w = (g.list.right() - 1).saturating_sub(g.list.x + 2);
    let cw = col_widths(list_w);
    let value_room = cw.value.saturating_sub(4) as usize;
    let found = detail(app, got, w as usize, g.side.is_some(), if g.side.is_some() { usize::MAX } else if r.height > 6 { 3 } else { 2 }, value_room, cw.applies == 0);
    let muted = fg(Role::Muted);
    if g.side.is_some() {
        let Some(d) = found else { return };
        widgets::title_in(f, r.x, r.y, r.width - 1, &d.name, &[], false);
        let under = [d.meta.as_str(), d.right.as_str()].iter().filter(|s| !s.is_empty()).copied().collect::<Vec<_>>().join("   ");
        put(f, tx, r.y + 1, &clip(&under, w as usize), muted, tx + w);
        draw_lines(f, d.fitting(r.height.saturating_sub(3) as usize), tx, r.y + 3, w, r.height.saturating_sub(3));
    } else {
        match found {
            Some(d) => {
                let meta: Vec<Span<'static>> = if d.meta.is_empty() || r.width < 70 { Vec::new() } else { vec![Span::styled(d.meta.clone(), muted)] };
                let right: Vec<Span<'static>> = if d.right.is_empty() { Vec::new() } else { vec![Span::styled(d.right.clone(), muted)] };
                widgets::header(f, r.x, r.y, r.width, &d.name, &meta, &right, false);
                draw_lines(f, d.fitting(r.height as usize - 1), tx, r.y + 1, w, r.height - 1);
            }
            None => widgets::header(f, r.x, r.y, r.width, "No setting", &[], &[], false),
        }
    }
}

/// The popup that is open, over the body: the prompt for a profile's name, the question
/// before a profile is deleted, the directory browser. (A value is typed in its row.)
fn draw_modal(f: &mut Frame, app: &App, got: &Got, body: Rect) {
    let ui = &app.settings_ui;
    if app.focus != Focus::SettingsEdit {
        return;
    }
    let Some(modal) = &ui.modal else { return };
    let raised = |role: Role| on(role, Role::Raised);
    let mut regions: Vec<(Rect, Hit)> = vec![(body, Hit::Setting(P_BACKDROP))];
    match modal {
        Modal::Value => return,
        Modal::NewProfile | Modal::RenameProfile(_) => {
            let w = 60u16.min(body.width - 4);
            let rect = Rect { x: body.x + (body.width - w) / 2, y: body.y + body.height.saturating_sub(5) / 2, width: w, height: 5.min(body.height) };
            let (title, note) = match modal {
                Modal::RenameProfile(from) => ("Rename profile".to_string(), format!("another name for {from}")),
                _ => {
                    let note = match got.seed {
                        0 => "starts empty: nothing is set over the built-in defaults".to_string(),
                        n => format!("starts with the {} set now", count(n, "shared value")),
                    };
                    ("New profile".to_string(), note)
                }
            };
            let inside = widgets::boxed(f, rect, &title, Role::Muted);
            regions.push((rect, Hit::Setting(P_POP_BODY)));
            if inside.width > 10 && inside.height >= 1 {
                let x = inside.x + 1;
                put(f, x, inside.y, "name", raised(Role::Muted), inside.right());
                draw_edit(f, &ui.edit, x + 6, inside.y, inside.right().saturating_sub(x + 7));
                if inside.height >= 3 {
                    put(f, x, inside.y + 2, &clip(&note, inside.width as usize - 2), raised(Role::Muted), inside.right());
                }
            }
        }
        Modal::DeleteProfile(name, at) => {
            let tw = widgets::dialog_text_width(body) as usize;
            let n = got.profile(name).map(|p| p.values.len()).unwrap_or(0);
            let mut lines = wrap_words(&[(format!("Delete the profile {name}?"), raised(Role::Text).add_modifier(Modifier::BOLD))], tw);
            lines.extend(wrap_words(&[(format!("It sets {}. The saved settings stay as they are.", count(n, "value")), raised(Role::Muted))], tw));
            let choices = [widgets::Choice { key: "1".into(), label: format!("Delete {name}"), on: *at == 0 }, widgets::Choice { key: "Esc".into(), label: "Cancel".into(), on: *at == 1 }];
            let rect = widgets::dialog(f, body, "Delete profile", &lines, &choices);
            regions.push((rect, Hit::Setting(P_POP_BODY)));
            for i in 0..choices.len() {
                regions.push((widgets::dialog_choice(rect, choices.len(), i), Hit::Setting(P_POP_ROW + i)));
            }
        }
        Modal::Browse(b) => {
            let n = b.rows();
            let w = 72u16.min(body.width - 4);
            let h = (n.min(200) as u16 + 3).clamp(6, body.height.saturating_sub(2).max(6)).min(body.height);
            let rect = Rect { x: body.x + (body.width - w) / 2, y: body.y + (body.height - h) / 2, width: w, height: h };
            let inside = widgets::boxed(f, rect, &format!("Browse  {}", DEFS[ui.sel.min(DEFS.len() - 1)].name), Role::Muted);
            regions.push((rect, Hit::Setting(P_POP_BODY)));
            if inside.width > 8 && inside.height >= 2 {
                let x = inside.x + 1;
                let tw = inside.width as usize - 2;
                let dir = b.dir.display().to_string();
                let dir = if dir.width() > tw { format!("{}{}", glyph::ELLIPSIS, tail(&dir, tw - 1)) } else { dir };
                match &b.error {
                    Some(e) => put(f, x, inside.y, &clip(&format!("cannot read this directory: {e}"), tw), raised(Role::Error), inside.right()),
                    None => put(f, x, inside.y, &dir, raised(Role::Text).add_modifier(Modifier::BOLD), inside.right()),
                };
                let rows = (inside.height - 1) as usize;
                let first = if n <= rows { 0 } else { b.sel.saturating_sub(rows / 2).min(n - rows) };
                for i in first..(first + rows).min(n) {
                    let y = inside.y + 1 + (i - first) as u16;
                    let cursor = i == b.sel;
                    let bg = if cursor { Role::Sel } else { Role::Raised };
                    let (label, role) = match b.row(i) {
                        BrowseRow::Here => ("use this directory".to_string(), Role::Text),
                        BrowseRow::Up if b.parent.is_some() => ("../".to_string(), Role::Muted),
                        BrowseRow::Up => ("no directory above".to_string(), Role::Faint),
                        BrowseRow::Dir(p) => (format!("{}/", p.file_name().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default()), Role::Text),
                        BrowseRow::File(p) => (p.file_name().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default(), Role::Muted),
                    };
                    let row = Rect { x: inside.x, y, width: inside.width - 1, height: 1 };
                    put(f, row.x, y, &" ".repeat(row.width as usize), on(Role::Text, bg), row.right());
                    if cursor {
                        put(f, row.x, y, glyph::CARET, on(Role::Focus, bg).add_modifier(Modifier::BOLD), row.right());
                    }
                    put(f, x + 1, y, &clip(&label, tw.saturating_sub(2)), on(role, bg), row.right());
                    regions.push((row, Hit::Setting(P_POP_ROW + i)));
                }
                widgets::scrollbar(f, app, inside.right() - 1, inside.y + 1, rows as u16, n, rows, first, Scroll::Settings(2));
                widgets::fill(f, Rect { x: inside.right() - 1, y: inside.y + 1, width: 1, height: rows as u16 }, Role::Raised);
            }
            app.regions.borrow_mut().scroll(body, Scroll::Settings(2));
        }
    }
    let mut reg = app.regions.borrow_mut();
    for (rect, hit) in regions {
        reg.hit(rect, hit);
    }
}

// ---- keys, clicks, commands ----------------------------------------------------------------

impl App {
    /// SEAM (the shell calls it for every event of the bus that is not the echo of a
    /// settings call of the app itself, once per pass of the event loop). The tab's own:
    /// `changed` on the topic `settings` (another client of the same context saved
    /// something or set a value for the session), and a gap (events were lost).
    /// `settings_get` is read again. True when the tab is in front: the frame is then
    /// drawn again. (The shell applies the change itself: `App::settings_heard`.)
    pub(super) fn settings_event(&mut self, ev: &Event) -> bool {
        if !(ev.is_gap() || (ev.topic == bus::TOPIC_SETTINGS && ev.seq > self.settings_ui.seen.get())) {
            return false;
        }
        read(self);
        self.settings_fields();
        self.view == View::Settings
    }

    /// SEAM (the shell calls it once when it takes the settings of this run,
    /// `App::use_settings`, so that the first frame of the tab already names the file):
    /// the context has other settings now, whatever the tab read before.
    pub(super) fn settings_mirror(&mut self) {
        self.settings_ui.fresh.set(false);
        self.settings_sync();
    }

    /// SEAM (the shell calls it after a settings call of its own: a control of a view set
    /// a session value, "Save these as my defaults", "Back to my defaults"). What the tab
    /// read is no longer current: it reads again when it is next drawn or used.
    pub(super) fn settings_stale(&self) {
        self.settings_ui.fresh.set(false);
    }

    /// Every handler of this file starts with it: what the tab shows is brought up to
    /// date (`sync`), and so is what the shell reads of it.
    fn settings_sync(&mut self) {
        sync(self);
        self.settings_fields();
    }

    /// Copies what the strip and the tab's info line read (the save target, the profile
    /// in use) from what `settings_get` answered, and drops a popup that no longer has
    /// the keyboard.
    fn settings_fields(&mut self) {
        let ui = &mut self.settings_ui;
        let got = ui.got.borrow();
        ui.save_to = got.save_target.clone();
        ui.profile_name = got.profile.clone().unwrap_or_default();
        drop(got);
        if self.focus != Focus::SettingsEdit {
            ui.modal = None;
        }
    }

    /// How many lines the left column has: the groups, About, `default`, the profiles.
    fn settings_left_len(&self) -> usize {
        N + 2 + self.settings_ui.got.borrow().profiles.len()
    }

    /// Moves the left cursor. On a group (or About) the list goes there: the group's
    /// first setting becomes the list's cursor row and its first line.
    fn settings_left_to(&mut self, to: usize) {
        let to = to.min(self.settings_left_len() - 1);
        let ui = &mut self.settings_ui;
        ui.group = to;
        if to <= N {
            if let Some(first) = visible(&ui.filter).into_iter().find(|i| group_of(&DEFS[*i]) == to) {
                ui.sel = first;
            }
            ui.anchor.set(Anchor::Group(to));
        }
    }

    /// Moves the list's cursor by `d` rows of what the filter leaves.
    fn settings_list_by(&mut self, d: isize) {
        let vis = visible(&self.settings_ui.filter);
        if vis.is_empty() {
            return;
        }
        let at = vis.iter().position(|i| *i == self.settings_ui.sel).unwrap_or(0) as isize;
        self.settings_list_to(vis[(at + d).clamp(0, vis.len() as isize - 1) as usize]);
    }

    /// Puts the list's cursor on a setting; the left cursor follows to its group.
    fn settings_list_to(&mut self, i: usize) {
        let ui = &mut self.settings_ui;
        ui.sel = i.min(DEFS.len() - 1);
        ui.group = group_of(&DEFS[ui.sel]);
        ui.anchor.set(Anchor::Cursor);
    }

    fn settings_filter_changed(&mut self) {
        let vis = visible(&self.settings_ui.filter);
        let ui = &mut self.settings_ui;
        if let (false, Some(first)) = (vis.contains(&ui.sel), vis.first()) {
            ui.sel = *first;
        }
        if ui.group <= N && !vis.is_empty() {
            ui.group = group_of(&DEFS[ui.sel]);
        }
        ui.scroll.set(0);
        ui.anchor.set(Anchor::Cursor);
        self.status = if ui.filter.trim().is_empty() { "every setting is listed again".to_string() } else { format!("{} of {} settings have {:?} in their name", vis.len(), DEFS.len(), ui.filter.trim()) };
    }

    /// The value a change of row `i` starts from (`Got::base`).
    fn settings_base(&self, i: usize) -> Value {
        self.settings_ui.got.borrow().base(i)
    }

    /// The call that stores a value: `settings_set {values, scope: "saved"}`; the profile
    /// the app uses is `settings_profile {op: "use"}` (no profile: the setting, `null`).
    fn settings_send(&self, d: &Def, v: &Value) -> anyhow::Result<Value> {
        if d.key == key::PROFILE && !v.is_null() {
            return self.client.call(None, "settings_profile", json!({"op": "use", "name": v}));
        }
        let values: Map<String, Value> = [(d.key.to_string(), v.clone())].into_iter().collect();
        self.client.call(None, "settings_set", json!({"values": values, "scope": "saved"}))
    }

    /// The one way a value is changed: the core checks, stores and saves it
    /// (`settings_send`), the app follows. A value that is what the file already holds
    /// changes nothing and no call is made. True when the value was taken (also when it
    /// was the same).
    pub(super) fn settings_put(&mut self, i: usize, value: Value) -> bool {
        let d = &DEFS[i];
        // (the definition's own check: the value in its stored form, to compare)
        let v = match d.check(&value) {
            Ok(v) => v,
            Err(e) => {
                self.status = format!("settings: {e}");
                return false;
            }
        };
        let same = {
            let got = self.settings_ui.got.borrow();
            if d.key == key::PROFILE {
                got.profile.as_deref() == v.as_str() && if v.is_null() { !got.profile_stored() } else { got.rows.get(i).map(|r| r.source == SAVED).unwrap_or(false) }
            } else {
                !got.session.contains_key(d.key) && got.base(i) == v
            }
        };
        if same {
            self.status = format!("{} is unchanged: {}", d.name, one_line(&d.show(&v)));
            return true;
        }
        let mut answer = match self.settings_send(d, &v) {
            Ok(a) => a,
            Err(e) => {
                self.status = format!("settings: {e:#}");
                return false;
            }
        };
        self.settings_took(&[d.key]);
        // a control of a view may hold a value more coarsely than the table (the
        // temperature to one decimal): what is stored is what the app can hold, or the
        // difference would come back as a session value
        let mut stored = v;
        if self.settings_ui.got.borrow().rows.get(i).map(|r| r.source == SAVED).unwrap_or(false) {
            if let Some((_, held)) = self.session_values().into_iter().find(|(k, _)| *k == d.key) {
                let differ = match (held.as_f64(), stored.as_f64()) {
                    (Some(a), Some(b)) => (a - b).abs() >= 1e-6,
                    _ => held != stored,
                };
                if differ {
                    if let Ok(a) = self.settings_send(d, &held) {
                        answer = a;
                        stored = d.check(&held).unwrap_or(held);
                        self.settings_took(&[d.key]);
                    }
                }
            }
        }
        self.settings_say(&[d.key], format!("{} = {}", d.name, one_line(&d.show(&stored))), &answer);
        true
    }

    /// After a call changed the settings: the app follows and the tab reads them again.
    fn settings_took(&mut self, keys: &[&str]) {
        self.settings_changed(keys);
        read(self);
    }

    /// After a call changed the settings (`settings_took`), and what the status line says
    /// of it (`settings_say`).
    fn settings_done(&mut self, keys: &[&str], what: String, answer: &Value) {
        self.settings_took(keys);
        self.settings_say(keys, what, answer);
    }

    /// The status line after a change, as the answer of the call says it: `saved` (the
    /// file was written, or already said it) or `not_saved` with the reason. `keys` is
    /// what changed, for the tab's count; `what` is said on the status line.
    fn settings_say(&mut self, keys: &[&str], what: String, answer: &Value) {
        // what is in force when it is not the value that was just stored
        let note = match keys {
            [k] if *k != key::PROFILE => {
                let got = self.settings_ui.got.borrow();
                match DEFS.iter().position(|d| d.key == *k).and_then(|i| got.rows.get(i).map(|r| (&DEFS[i], r))) {
                    Some((d, r)) if r.value != r.own().cloned().unwrap_or_else(|| d.default_value()) => format!("; {} keeps {} in force", held_by(r), one_line(&r.shown)),
                    _ => String::new(),
                }
            }
            _ => String::new(),
        };
        // the memory readout and the panel read the guard's last snapshot
        self.mem_refresh();
        self.status = match (answer.get("saved"), answer["not_saved"].as_str()) {
            (Some(_), _) => {
                for k in keys {
                    if self.settings_ui.changed_keys.insert(k.to_string()) {
                        self.settings_ui.changed += 1;
                    }
                }
                format!("saved: {what}{note}")
            }
            (None, Some(why)) if settings::NOT_SAVED.ends_with(why) => format!("{}; {what} holds until the app exits{note}", settings::NOT_SAVED),
            (None, Some(why)) => format!("failed: the settings were not saved: {why}"),
            (None, None) => format!("{what}{note}"),
        };
        self.settings_fields();
    }

    /// `←` `→`, an arrow of a row, a click on a value: the next or the previous value.
    fn settings_step(&mut self, i: usize, dir: i32) {
        let d = &DEFS[i];
        if d.key == key::PROFILE {
            let (names, in_use): (Vec<String>, Option<String>) = {
                let got = self.settings_ui.got.borrow();
                (got.profiles.iter().map(|p| p.name.clone()).collect(), got.profile.clone())
            };
            if names.is_empty() {
                self.status = "there is no profile to choose yet".into();
                return;
            }
            let at = in_use.and_then(|n| names.iter().position(|x| *x == n)).map(|p| p + 1).unwrap_or(0) as i64;
            let to = (at + dir as i64).rem_euclid(names.len() as i64 + 1) as usize;
            self.settings_put(i, to.checked_sub(1).map(|p| json!(names[p])).unwrap_or(Value::Null));
            return;
        }
        if !steps(d) {
            self.status = format!("{} has no steps: it is typed", d.name);
            return;
        }
        // (how a value steps is the definition's: `Def::step`)
        let base = self.settings_base(i);
        let next = d.step(&base, dir);
        if next == base {
            self.status = format!("{} is at its limit: {}", d.name, one_line(&d.show(&base)));
        } else {
            self.settings_put(i, next);
        }
    }

    /// Enter on a row: a switch flips and a choice goes on; every other value is typed in
    /// place, starting from what is stored.
    fn settings_edit_open(&mut self, i: usize) {
        let d = &DEFS[i];
        if matches!(d.kind, Kind::Bool | Kind::Choice(_)) {
            self.settings_step(i, 1);
            return;
        }
        let text = raw_text(d, &self.settings_base(i));
        self.settings_ui.edit.set(&text);
        self.settings_ui.modal = Some(Modal::Value);
        self.settings_ui.back_to_groups = false;
        self.focus = Focus::SettingsEdit;
    }

    /// Takes what was typed for the selected row. A value that cannot be read leaves the
    /// box open with the reason on the status line, unless `leave` (the keyboard is going
    /// elsewhere): then the box closes and nothing changes.
    fn settings_edit_commit(&mut self, leave: bool) {
        let i = self.settings_ui.sel.min(DEFS.len() - 1);
        let d = &DEFS[i];
        let text = self.settings_ui.edit.text.clone();
        match d.parse(&text) {
            Ok(v) => {
                if self.settings_put(i, v.clone()) {
                    self.settings_modal_close();
                    // a directory that is not there yet is taken as typed, and said
                    if let (Kind::Dir { words, .. }, Some(s)) = (d.kind, v.as_str()) {
                        if !words.iter().any(|w| w.value == s) && !self.settings_is_dir(s) {
                            self.status.push_str(" (there is no such directory yet)");
                        }
                    }
                } else if leave {
                    self.settings_modal_close();
                }
            }
            Err(e) => {
                self.status = format!("settings: {e}");
                if leave {
                    self.settings_modal_close();
                }
            }
        }
    }

    /// Whether `text` names a directory that exists: `fs_list` lists the directory a text
    /// names, or the nearest one above it. (GAP, the core: the op does not say which of
    /// the two it did, so the directory it listed is held against what was typed: it
    /// ends with the path as typed, without the `~/` the op expands.)
    fn settings_is_dir(&self, text: &str) -> bool {
        let asked = text.trim();
        let asked = asked.strip_prefix("~/").unwrap_or(asked);
        match self.client.call(None, "fs_list", json!({"dir": text})) {
            Ok(v) => v["dir"].as_str().map(|dir| Path::new(dir).ends_with(asked)).unwrap_or(false),
            Err(_) => false,
        }
    }

    /// Closes whatever popup is open and gives the keyboard back to where it came from.
    fn settings_modal_close(&mut self) {
        self.settings_ui.modal = None;
        if self.focus == Focus::SettingsEdit {
            self.focus = if self.settings_ui.back_to_groups { Focus::Normal } else { Focus::Settings };
        }
    }

    /// Lists a directory into the browser with `fs_list`: `dir` (left out: where file
    /// browsers open, which the op knows from the setting), with or without dotfiles. The
    /// cursor goes to the entry `select` names.
    fn settings_browse_list(&self, b: &mut Browser, dir: Option<&str>, hidden: bool, select: Option<&str>) {
        let mut a = Map::new();
        if let Some(dir) = dir {
            a.insert("dir".into(), json!(dir));
        }
        a.insert("hidden".into(), json!(hidden));
        b.take(self.client.call(None, "fs_list", Value::Object(a)), select);
    }

    /// The directory above the one listed, on the directory that was left.
    fn settings_browse_up(&self, b: &mut Browser) {
        let Some(parent) = b.parent.clone() else { return };
        let from = b.dir.file_name().and_then(|n| n.to_str()).map(String::from);
        let hidden = b.hidden || from.as_deref().map(|n| n.starts_with('.')).unwrap_or(false);
        self.settings_browse_list(b, Some(&parent.display().to_string()), hidden, from.as_deref());
    }

    /// The directory browser for the path setting of row `i`, on the directory `typed`
    /// names (else the setting's own, else where file browsers open).
    fn settings_browse_open(&mut self, i: usize, typed: Option<String>) {
        let d = &DEFS[i];
        let files = match d.kind {
            Kind::Dir { .. } => false,
            Kind::Paths => true,
            _ => {
                self.status = format!("{} is not a path: there is nothing to browse for", d.name);
                return;
            }
        };
        let base = self.settings_base(i);
        let own = match (&base, d.kind) {
            (Value::String(s), Kind::Dir { words, .. }) if !words.iter().any(|w| w.value == s) => s.clone(),
            (Value::Array(a), _) => a.last().and_then(|x| x.as_str()).unwrap_or_default().to_string(),
            _ => String::new(),
        };
        let text = typed.filter(|t| !t.trim().is_empty()).unwrap_or(own);
        let mut b = Browser::new(files);
        self.settings_browse_list(&mut b, Some(text.trim()).filter(|t| !t.is_empty()), false, None);
        self.settings_ui.sel = i;
        self.settings_ui.modal = Some(Modal::Browse(b));
        self.settings_ui.back_to_groups = false;
        self.focus = Focus::SettingsEdit;
    }

    /// Takes a path picked in the browser: a directory setting becomes it, a list of
    /// files gains it. The directory it was picked in is what the app remembers as the
    /// last one browsed (`settings_set {state}`: the core holds it for this run, and
    /// writes it when "Where file browsers open" is the last one used).
    fn settings_browse_pick(&mut self, path: PathBuf, from: PathBuf) {
        let i = self.settings_ui.sel.min(DEFS.len() - 1);
        let d = &DEFS[i];
        self.settings_modal_close();
        if self.client.call(None, "settings_set", json!({"state": {"browse_dir": from.display().to_string()}})).is_ok() {
            // (the app follows, whether or not the value below changes)
            self.settings_changed(&[]);
        }
        let text = path.display().to_string();
        let value = match d.kind {
            Kind::Paths => {
                let mut list: Vec<Value> = self.settings_base(i).as_array().cloned().unwrap_or_default();
                if !list.iter().any(|x| x.as_str() == Some(text.as_str())) {
                    list.push(json!(text));
                }
                Value::Array(list)
            }
            _ => json!(text),
        };
        self.settings_put(i, value);
    }

    /// Enter (or a second click) on row `i` of the browser.
    fn settings_browse_enter(&mut self, mut b: Browser, i: usize) {
        b.sel = i.min(b.rows().saturating_sub(1));
        match b.row(b.sel) {
            BrowseRow::Here => return self.settings_browse_pick(b.dir.clone(), b.dir),
            BrowseRow::Up => self.settings_browse_up(&mut b),
            BrowseRow::Dir(p) => {
                let hidden = b.hidden;
                self.settings_browse_list(&mut b, Some(&p.display().to_string()), hidden, None);
            }
            BrowseRow::File(p) => return self.settings_browse_pick(p, b.dir),
        }
        self.settings_ui.modal = Some(Modal::Browse(b));
    }

    /// Makes a profile from the values in force, laid over the saved settings
    /// (`settings_profile {op: "create", extends: "shared", from: "effective"}`). It is not
    /// put in use: Enter on its row does that.
    fn settings_profile_new(&mut self, name: &str) -> Result<(), String> {
        let answer = self.client.call(None, "settings_profile", json!({"op": "create", "name": name, "extends": "shared", "from": "effective"})).map_err(|e| format!("{e:#}"))?;
        self.settings_ui.back_to_groups = true;
        self.settings_modal_close();
        // (the answer lists the profiles as `settings_get` does: how many values it was made with)
        let made = answer["profiles"].as_array().into_iter().flatten().find(|p| p["name"].as_str() == Some(name)).and_then(|p| p["values"].as_object()).map(|v| v.len()).unwrap_or(0);
        self.settings_done(&[format!("profiles.{name}").as_str()], format!("profile {name}, made from {} set now", count(made, "value")), &answer);
        let p = self.settings_ui.got.borrow().profiles.iter().position(|p| p.name == name).unwrap_or(0);
        self.settings_ui.group = N + 2 + p;
        Ok(())
    }

    /// The profile a command is about: the one under the left cursor, else the one in use.
    fn settings_profile_target(&self) -> Option<String> {
        let got = self.settings_ui.got.borrow();
        self.settings_ui.group.checked_sub(N + 1).and_then(|p| got.profile_at(p)).or_else(|| got.profile.clone())
    }

    fn settings_profile_delete(&mut self, name: &str) {
        self.settings_modal_close();
        match self.client.call(None, "settings_profile", json!({"op": "delete", "name": name})) {
            Ok(answer) => {
                self.settings_done(&[format!("profiles.{name}").as_str()], format!("profile {name} is deleted"), &answer);
                let last = self.settings_left_len() - 1;
                self.settings_ui.group = self.settings_ui.group.min(last);
            }
            Err(e) => self.status = format!("settings: {e:#}"),
        }
    }

    /// SEAM (shell to view): a command of the Settings menu or of the strip.
    pub(super) fn settings_cmd(&mut self, cmd: SettingsCmd) {
        if self.focus == Focus::SettingsEdit {
            self.settings_modal_close();
        }
        // a command can arrive without a key or a click before it (a menu entry's act):
        // what the controls of the views hold is a session value by now, as after any key
        self.session_sync();
        self.settings_sync();
        let from_groups = self.focus == Focus::Normal;
        match cmd {
            SettingsCmd::ResetGroup => {
                let g = if self.settings_ui.group < N { self.settings_ui.group } else { group_of(&DEFS[self.settings_ui.sel.min(DEFS.len() - 1)]) };
                // the settings of the group that somebody set: in the file, or for the session
                let keys: Vec<&str> = {
                    let got = self.settings_ui.got.borrow();
                    let is_set = |i: usize, d: &Def| if d.key == key::PROFILE { got.profile.is_some() || got.profile_stored() } else { got.rows.get(i).map(|r| r.own().is_some()).unwrap_or(false) || got.session.contains_key(d.key) };
                    DEFS.iter().enumerate().filter(|(i, d)| group_of(d) == g && is_set(*i, d)).map(|(_, d)| d.key).collect()
                };
                if keys.is_empty() {
                    self.status = format!("{}: every setting is at its built-in default already", group_label(g));
                } else {
                    let values: Map<String, Value> = keys.iter().map(|k| (k.to_string(), Value::Null)).collect();
                    match self.client.call(None, "settings_set", json!({"values": values, "scope": "saved"})) {
                        Ok(answer) => self.settings_done(&keys, format!("{} is back to the built-in defaults ({} changed)", group_label(g), count(keys.len(), "setting")), &answer),
                        Err(e) => self.status = format!("settings: {e:#}"),
                    }
                }
            }
            SettingsCmd::NewProfile => {
                self.settings_ui.edit.set("");
                self.settings_ui.modal = Some(Modal::NewProfile);
                self.settings_ui.back_to_groups = from_groups;
                self.focus = Focus::SettingsEdit;
            }
            SettingsCmd::RenameProfile | SettingsCmd::DeleteProfile => match self.settings_profile_target() {
                None => self.status = "no profile is selected: put the cursor on one in the profiles list".into(),
                Some(name) => {
                    self.settings_ui.edit.set(&name);
                    self.settings_ui.modal = Some(if cmd == SettingsCmd::RenameProfile { Modal::RenameProfile(name) } else { Modal::DeleteProfile(name, 1) });
                    self.settings_ui.back_to_groups = from_groups;
                    self.focus = Focus::SettingsEdit;
                }
            },
            SettingsCmd::ShowFile => {
                let got = self.settings_ui.got.borrow();
                self.status = match got.save_target.as_deref().or(got.file.as_deref()) {
                    Some(p) if got.on_disk => format!("the settings file is {}", p.display()),
                    Some(p) => format!("the settings file will be {} (nothing is saved yet)", p.display()),
                    None => "this run has no settings file: nothing is read and nothing is saved".into(),
                };
            }
        }
    }

    /// SEAM (shell to view): a key typed in the settings tab, after the dialogs, the
    /// menus, `?` / `F9`, the strip's keys and the view digits had their turn. True when
    /// the key was used. `Tab` and `Shift-Tab` are left to the shell: they go between
    /// the groups (`Focus::Normal`) and the list (`Focus::Settings`). So is `Esc` outside
    /// a popup, once the filter is empty.
    pub(super) fn settings_key(&mut self, k: &KeyEvent) -> bool {
        self.settings_sync();
        let plain = !k.modifiers.intersects(KeyModifiers::CONTROL | KeyModifiers::ALT);
        match self.focus {
            Focus::SettingsEdit => self.settings_modal_key(k),
            Focus::Normal => {
                let at = self.settings_ui.group;
                let last = self.settings_left_len() - 1;
                match k.code {
                    KeyCode::Up => self.settings_left_to(at.saturating_sub(1)),
                    KeyCode::Down => self.settings_left_to(at + 1),
                    KeyCode::PageUp | KeyCode::Home => self.settings_left_to(0),
                    KeyCode::PageDown | KeyCode::End => self.settings_left_to(last),
                    KeyCode::Enter | KeyCode::Right if at <= N => self.set_focus(Focus::Settings),
                    KeyCode::Enter => {
                        // a profile: it is the one this app uses from now on
                        let name = self.settings_ui.got.borrow().profile_at(at - N - 1);
                        let i = DEFS.iter().position(|d| d.key == key::PROFILE).unwrap_or(0);
                        self.settings_put(i, name.map(|n| json!(n)).unwrap_or(Value::Null));
                    }
                    KeyCode::Delete if at > N + 1 => self.settings_cmd(SettingsCmd::DeleteProfile),
                    KeyCode::Backspace if !self.settings_ui.filter.is_empty() => {
                        self.settings_ui.filter.pop();
                        self.settings_filter_changed();
                    }
                    KeyCode::Esc if !self.settings_ui.filter.is_empty() => {
                        self.settings_ui.filter.clear();
                        self.settings_filter_changed();
                    }
                    KeyCode::Char(c) if plain && !c.is_control() && (c != ' ' || !self.settings_ui.filter.is_empty()) => {
                        self.settings_ui.filter.push(c);
                        self.settings_filter_changed();
                    }
                    _ => return false,
                }
                true
            }
            Focus::Settings => {
                let i = self.settings_ui.sel.min(DEFS.len() - 1);
                let page = geo(self.layout.body).rows.height.max(2) as isize - 1;
                let listed = visible(&self.settings_ui.filter).contains(&i);
                match k.code {
                    KeyCode::Up => self.settings_list_by(-1),
                    KeyCode::Down => self.settings_list_by(1),
                    KeyCode::PageUp => self.settings_list_by(-page),
                    KeyCode::PageDown => self.settings_list_by(page),
                    KeyCode::Home => self.settings_list_by(-(DEFS.len() as isize)),
                    KeyCode::End => self.settings_list_by(DEFS.len() as isize),
                    // (Esc is the shell's, as in every view: back to the playground)
                    _ if !listed => return false,
                    KeyCode::Left => self.settings_step(i, -1),
                    KeyCode::Right => self.settings_step(i, 1),
                    KeyCode::Enter => self.settings_edit_open(i),
                    KeyCode::Char(' ') if plain && matches!(DEFS[i].kind, Kind::Bool | Kind::Choice(_)) => self.settings_step(i, 1),
                    KeyCode::Delete => {
                        self.settings_put(i, DEFS[i].default_value());
                    }
                    KeyCode::Char('b') if plain => self.settings_browse_open(i, None),
                    _ => return false,
                }
                true
            }
            _ => false,
        }
    }

    /// A key while a popup or the edit box of a row has the keyboard. Always used.
    fn settings_modal_key(&mut self, k: &KeyEvent) -> bool {
        let Some(modal) = self.settings_ui.modal.take() else {
            self.settings_modal_close();
            return true;
        };
        match modal {
            Modal::Value => {
                self.settings_ui.modal = Some(Modal::Value);
                let i = self.settings_ui.sel.min(DEFS.len() - 1);
                match k.code {
                    KeyCode::Esc => self.settings_modal_close(),
                    KeyCode::Enter => self.settings_edit_commit(false),
                    KeyCode::Tab | KeyCode::BackTab => self.settings_edit_commit(true),
                    // in a path: the directory browser, on what is typed so far
                    KeyCode::Down if matches!(DEFS[i].kind, Kind::Dir { .. } | Kind::Paths) => {
                        let typed = self.settings_ui.edit.text.rsplit(',').next().unwrap_or_default().to_string();
                        self.settings_browse_open(i, Some(typed));
                    }
                    KeyCode::Up | KeyCode::Down | KeyCode::PageUp | KeyCode::PageDown => {}
                    _ => self.settings_ui.edit.key(k),
                }
            }
            Modal::NewProfile => match k.code {
                KeyCode::Esc => self.settings_modal_close(),
                KeyCode::Enter => {
                    let name = self.settings_ui.edit.text.trim().to_string();
                    if let Err(e) = self.settings_profile_new(&name) {
                        self.status = format!("settings: {e}");
                        self.settings_ui.modal = Some(Modal::NewProfile);
                    }
                }
                KeyCode::Tab | KeyCode::BackTab | KeyCode::Up | KeyCode::Down => self.settings_ui.modal = Some(Modal::NewProfile),
                _ => {
                    self.settings_ui.edit.key(k);
                    self.settings_ui.modal = Some(Modal::NewProfile);
                }
            },
            Modal::RenameProfile(from) => match k.code {
                KeyCode::Esc => self.settings_modal_close(),
                KeyCode::Enter => {
                    let to = self.settings_ui.edit.text.trim().to_string();
                    if to == from {
                        self.settings_modal_close();
                        self.status = format!("profile {from} keeps its name");
                    } else {
                        match self.client.call(None, "settings_profile", json!({"op": "rename", "name": from, "to": to})) {
                            Ok(answer) => {
                                self.settings_modal_close();
                                self.settings_done(&[format!("profiles.{to}").as_str()], format!("profile {from} is now {to}"), &answer);
                                let p = self.settings_ui.got.borrow().profiles.iter().position(|p| p.name == to).unwrap_or(0);
                                if self.settings_ui.group > N {
                                    self.settings_ui.group = N + 2 + p;
                                }
                            }
                            Err(e) => {
                                self.status = format!("settings: {e:#}");
                                self.settings_ui.modal = Some(Modal::RenameProfile(from));
                            }
                        }
                    }
                }
                KeyCode::Tab | KeyCode::BackTab | KeyCode::Up | KeyCode::Down => self.settings_ui.modal = Some(Modal::RenameProfile(from)),
                _ => {
                    self.settings_ui.edit.key(k);
                    self.settings_ui.modal = Some(Modal::RenameProfile(from));
                }
            },
            Modal::DeleteProfile(name, at) => match k.code {
                KeyCode::Esc => self.settings_modal_close(),
                KeyCode::Char('1') => self.settings_profile_delete(&name),
                KeyCode::Enter if at == 0 => self.settings_profile_delete(&name),
                KeyCode::Enter => self.settings_modal_close(),
                KeyCode::Up | KeyCode::Down | KeyCode::Tab | KeyCode::BackTab => self.settings_ui.modal = Some(Modal::DeleteProfile(name, 1 - at.min(1))),
                _ => self.settings_ui.modal = Some(Modal::DeleteProfile(name, at)),
            },
            Modal::Browse(mut b) => {
                let n = b.rows();
                let step = |sel: usize, d: isize| (sel as isize + d).clamp(0, n.saturating_sub(1) as isize) as usize;
                match k.code {
                    KeyCode::Esc => return self.settings_modal_closed(),
                    KeyCode::Enter | KeyCode::Right => {
                        let i = b.sel;
                        self.settings_browse_enter(b, i);
                        return true;
                    }
                    // Space takes the row as it is: a directory too, without going into it
                    KeyCode::Char(' ') => match b.row(b.sel) {
                        BrowseRow::Here => return self.settings_browse_picked(b.dir.clone(), b.dir),
                        BrowseRow::Dir(p) if !b.files => return self.settings_browse_picked(p, b.dir),
                        BrowseRow::File(p) => return self.settings_browse_picked(p, b.dir),
                        _ => {}
                    },
                    KeyCode::Up => b.sel = step(b.sel, -1),
                    KeyCode::Down => b.sel = step(b.sel, 1),
                    KeyCode::PageUp => b.sel = step(b.sel, -10),
                    KeyCode::PageDown => b.sel = step(b.sel, 10),
                    KeyCode::Home => b.sel = 0,
                    KeyCode::End => b.sel = n.saturating_sub(1),
                    KeyCode::Left | KeyCode::Backspace => self.settings_browse_up(&mut b),
                    KeyCode::Char('.') => {
                        let keep = b.sel.checked_sub(b.head()).and_then(|i| b.entries.get(i)).map(|e| e.0.clone());
                        let (dir, hidden) = (b.dir.display().to_string(), !b.hidden);
                        self.settings_browse_list(&mut b, Some(&dir), hidden, keep.as_deref());
                    }
                    KeyCode::Char('~') => {
                        let hidden = b.hidden;
                        self.settings_browse_list(&mut b, None, hidden, None);
                    }
                    _ => {}
                }
                self.settings_ui.modal = Some(Modal::Browse(b));
            }
        }
        true
    }

    fn settings_modal_closed(&mut self) -> bool {
        self.settings_modal_close();
        true
    }

    fn settings_browse_picked(&mut self, path: PathBuf, from: PathBuf) -> bool {
        self.settings_browse_pick(path, from);
        true
    }

    /// SEAM (shell to view): a click on `Hit::Setting(n)`, `Hit::SettingGroup(n)` or
    /// `Hit::Profile(p)`; `d` is +1 for the left button and -1 for the right, `double` a
    /// second click on the same region within the double-click time. True when used.
    pub(super) fn settings_click(&mut self, hit: &Hit, d: i32, double: bool) -> bool {
        self.settings_sync();
        let in_popup = matches!(hit, Hit::Setting(n) if n / PART >= P_POP_ROW / PART);
        if self.focus == Focus::SettingsEdit && !in_popup {
            // a click elsewhere takes what was typed for a value, as leaving a field does
            if matches!(self.settings_ui.modal, Some(Modal::Value)) {
                self.settings_edit_commit(true);
            } else {
                self.settings_modal_close();
            }
        }
        match *hit {
            Hit::Setting(n) => {
                let (part, i) = (n / PART * PART, n % PART);
                match part {
                    P_POP_ROW => match self.settings_ui.modal.take() {
                        Some(Modal::DeleteProfile(name, _)) if i == 0 => self.settings_profile_delete(&name),
                        Some(Modal::DeleteProfile(..)) => self.settings_modal_close(),
                        Some(Modal::Browse(mut b)) => {
                            if b.sel == i || double {
                                self.settings_browse_enter(b, i);
                            } else {
                                b.sel = i.min(b.rows().saturating_sub(1));
                                self.settings_ui.modal = Some(Modal::Browse(b));
                            }
                        }
                        other => self.settings_ui.modal = other,
                    },
                    P_POP_BODY => {}
                    P_BACKDROP => self.settings_modal_close(),
                    _ if i >= DEFS.len() => return false,
                    _ => {
                        self.settings_list_to(i);
                        self.set_focus(Focus::Settings);
                        match part {
                            P_BACK => self.settings_step(i, -1),
                            P_FWD => self.settings_step(i, d),
                            P_VALUE if steps(&DEFS[i]) => self.settings_step(i, d),
                            P_VALUE if d > 0 => self.settings_edit_open(i),
                            // a second click on a row is Enter; a right click on a path browses
                            _ if double => self.settings_edit_open(i),
                            _ if d < 0 && matches!(DEFS[i].kind, Kind::Dir { .. } | Kind::Paths) => self.settings_browse_open(i, None),
                            _ => {}
                        }
                    }
                }
            }
            Hit::SettingGroup(n) => {
                self.settings_left_to(n);
                self.set_focus(Focus::Normal);
                if double && n <= N {
                    self.set_focus(Focus::Settings);
                }
            }
            Hit::Profile(p) => {
                self.settings_left_to(N + 1 + p);
                self.set_focus(Focus::Normal);
                if double {
                    let i = DEFS.iter().position(|d| d.key == key::PROFILE).unwrap_or(0);
                    let name = self.settings_ui.got.borrow().profile_at(p);
                    self.settings_put(i, name.map(|n| json!(n)).unwrap_or(Value::Null));
                }
            }
            _ => return false,
        }
        true
    }

    /// SEAM (shell to view): a click or a drag on a scrollbar of the tab, `pos` of `max`
    /// from its top (`pane` as in `settings_wheel`). `App::scroll_set` calls it for
    /// `Scroll::Settings`.
    pub(super) fn settings_scroll_set(&mut self, pane: u8, pos: usize, max: usize) {
        let at = |n: usize| if max == 0 { 0 } else { (pos.min(max) * n.saturating_sub(1) + max / 2) / max };
        match pane {
            0 => {
                let n = self.settings_left_len();
                self.settings_left_to(at(n));
            }
            1 => {
                self.settings_ui.scroll.set(pos);
                self.settings_ui.anchor.set(Anchor::Free);
            }
            _ => {
                if let Some(Modal::Browse(b)) = self.settings_ui.modal.as_mut() {
                    b.sel = at(b.rows());
                }
            }
        }
    }

    /// SEAM (shell to view): the wheel over a region recorded as `Scroll::Settings(pane)`
    /// (0: the groups and profiles, 1: the list, 2: the directory browser); `d` is +1 for
    /// wheel up. The left column and the browser move their cursor; the list scrolls, its
    /// cursor stays (the next arrow key brings it back into view). True when used.
    pub(super) fn settings_wheel(&mut self, pane: u8, d: i32) -> bool {
        self.settings_sync();
        match pane {
            0 => {
                let at = self.settings_ui.group as i64 - d as i64;
                self.settings_left_to(at.max(0) as usize);
            }
            1 => {
                let g = geo(self.layout.body);
                let items = list_items(self, g.roomy);
                let max = items.len().saturating_sub(g.rows.height as usize);
                let mut to = (self.settings_ui.scroll.get() as i64 - 3 * d as i64).clamp(0, max as i64) as usize;
                // never onto a header: up to the row above it, down past it
                while d > 0 && to > 0 && matches!(items.get(to), Some(Item::Blank | Item::Head(_))) {
                    to -= 1;
                }
                self.settings_ui.scroll.set(to);
                self.settings_ui.anchor.set(Anchor::Free);
            }
            _ => match self.settings_ui.modal.as_mut() {
                Some(Modal::Browse(b)) => b.sel = (b.sel as i64 - d as i64).clamp(0, b.rows().saturating_sub(1) as i64) as usize,
                _ => return false,
            },
        }
        true
    }
}
