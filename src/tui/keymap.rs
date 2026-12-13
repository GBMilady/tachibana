//! The action table as the terminal binds it. The table itself is `tachibana::ui::ACTIONS`,
//! the one every front end reads: every menu entry, strip control, key, hint and tip, with
//! what it does. Everything here that names an action is generated from it: the keys at the
//! right end of the status row, the seven menus of the menu bar, the foot of an open menu,
//! the balloon of a control, the strip of a view, the key reference. A key, a label or an
//! explanation therefore cannot be in one place and missing or different in another, in
//! this front end or between two of them.
//!
//! What this file adds is what only a terminal has: the parse of a key's text into a
//! crossterm key (`parse_key`), the views and panes of a row as bit masks, and what a row
//! does here (`special_of`, `act_of`). A row does its `special`, else its `act`, else its
//! `key`, typed through `App::press` (a row of one lab pane in that pane: `menu_focus`).
//! The menu, the strip and a click on a hint all go that way, so none of them can drift
//! from the keyboard. Where the table says an op or a setting and the terminal still types
//! the key, the key's handler is what does it.
//!
//! Entries that are lists of something else are not rows: the groups of the Tools menu come
//! from `lab::GROUPS` and the ops registry, the themes from `theme::ThemeId::ALL`. One row
//! each says where they go and what their foot starts with.

use super::mouse::{Act, EvalCol, SettingsCmd, Tip};
use super::theme::{Role, ThemeId};
use super::widgets::{StripItem, StripKind, TipText};
use super::{eval_view, glyph, lab, App, Density, Focus, View};
use crossterm::event::{KeyCode, KeyModifiers};
use tachibana::ops;
use tachibana::settings::{self, key, Settings};
use tachibana::ui::{self, Effect};

pub const PG: u8 = 1;
pub const AR: u8 = 2;
pub const CH: u8 = 4;
pub const EV: u8 = 8;
/// The four interactive views (their prompts and model lists do not apply to the lab).
pub const ALL: u8 = PG | AR | CH | EV;
pub const LB: u8 = 16;
/// The settings tab.
pub const ST: u8 = 32;
/// Every view.
pub const EVERY: u8 = ALL | LB | ST;

pub const NORMAL: u32 = 1;
pub const PROMPT: u32 = 2;
pub const PATH: u32 = 4;
pub const SIDE: u32 = 8;
pub const EDIT: u32 = 16;
pub const PALETTE: u32 = 32;
/// Lab: the argument form, the result panel, the jobs panel, a text box. (The op browser
/// is `NORMAL`.)
pub const LFORM: u32 = 64;
pub const LRESULT: u32 = 128;
pub const LJOBS: u32 = 256;
pub const LEDIT: u32 = 512;
/// The output pane, the strip, a table (arena: the token table; eval: the results), the
/// eval detail, the settings list and its edit box.
pub const OUTPUT: u32 = 1 << 10;
pub const STRIP: u32 = 1 << 11;
pub const TABLE: u32 = 1 << 12;
pub const DETAIL: u32 = 1 << 13;
pub const SETTINGS: u32 = 1 << 14;
pub const SETEDIT: u32 = 1 << 15;
/// A menu of the bar is open (whatever `App::focus` is).
pub const MENUBAR: u32 = 1 << 16;
/// The key reference is open.
pub const KEYREF: u32 = 1 << 17;

pub fn view_bit(v: View) -> u8 {
    match v {
        View::Playground => PG,
        View::Arena => AR,
        View::Chat => CH,
        View::Eval => EV,
        View::Lab => LB,
        View::Settings => ST,
    }
}

pub fn focus_bit(f: Focus) -> u32 {
    match f {
        Focus::Normal => NORMAL,
        Focus::Prompt => PROMPT,
        Focus::Path => PATH,
        Focus::Side => SIDE,
        Focus::SideEdit => EDIT,
        Focus::Palette => PALETTE,
        Focus::LabForm => LFORM,
        Focus::LabResult => LRESULT,
        Focus::LabJobs => LJOBS,
        Focus::LabEdit => LEDIT,
        Focus::Output => OUTPUT,
        Focus::Strip => STRIP,
        Focus::Table => TABLE,
        Focus::Detail => DETAIL,
        Focus::Settings => SETTINGS,
        Focus::SettingsEdit => SETEDIT,
    }
}

/// The panes of the table that a focus of the app stands for, in the table's order
/// (`ui::PANES`: pane `i` is focus bit `i`). The last two panes of the table, an open menu
/// and the key reference, are no focus: they are over whatever has it.
const FOCUSES: [Focus; 16] = [Focus::Normal, Focus::Prompt, Focus::Path, Focus::Side, Focus::SideEdit, Focus::Palette, Focus::LabForm, Focus::LabResult, Focus::LabJobs, Focus::LabEdit, Focus::Output, Focus::Strip, Focus::Table, Focus::Detail, Focus::Settings, Focus::SettingsEdit];

/// The focus a pane of the table is (`"side"`: the State panel).
pub fn focus_of(pane: &str) -> Option<Focus> {
    ui::PANES.iter().position(|p| *p == pane).and_then(|i| FOCUSES.get(i).copied())
}

/// The views of a row as a mask: bit `i` is view `i` of `ui::VIEWS`; no view named is every
/// view.
fn views_mask(views: &[&str]) -> u8 {
    if views.is_empty() {
        return EVERY;
    }
    views.iter().filter_map(|id| ui::VIEWS.iter().position(|v| v.id == *id)).fold(0, |m, i| m | 1 << i)
}

/// The panes of a row as a mask: bit `i` is pane `i` of `ui::PANES`.
fn panes_mask(panes: &[&str]) -> u32 {
    panes.iter().filter_map(|id| ui::PANES.iter().position(|p| p == id)).fold(0, |m, i| m | 1 << i)
}

/// The menus of the bar, in the order of `ui::MENUS`. `Own` is the fourth, named after
/// the current view.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Menu {
    Model,
    Sampling,
    View,
    Own,
    Flags,
    Tools,
    Help,
}

impl Menu {
    pub const ALL: [Menu; 7] = [Menu::Model, Menu::Sampling, Menu::View, Menu::Own, Menu::Flags, Menu::Tools, Menu::Help];

    /// The menu of a name of the table.
    fn of(name: &str) -> Option<Menu> {
        ui::MENUS.iter().position(|m| *m == name).map(|i| Menu::ALL[i])
    }
}

/// Rows whose label, value or effect depends on the state.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Special {
    None,
    /// Mouse capture on / off.
    Mouse,
    /// A view: its tab, its key, its entry in the View menu (marked when it is in front).
    Go(View),
    /// The run button: Run, Run both, Send, Run eval; Stop while something runs.
    Run,
    /// Help, All keys: the key reference.
    Keys,
    /// View, Theme: opens the list of `ThemeId::ALL`.
    Themes,
    /// View, Density: steps through auto, compact, roomy.
    Density,
    /// Tools: stands for one entry per group of `lab::GROUPS`.
    Groups,
}

/// What kind of control a row is, on the strip and in a balloon.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Ctl {
    None,
    /// Steps both ways: `key` forward, `back` the other way.
    Stepper,
    /// Flips, or goes round a short cycle, whichever way it is pressed.
    Toggle,
    Button,
}

impl Ctl {
    /// The control of a word of the table.
    fn of(word: &str) -> Ctl {
        match word {
            "stepper" => Ctl::Stepper,
            "toggle" => Ctl::Toggle,
            "button" => Ctl::Button,
            _ => Ctl::None,
        }
    }
}

pub type Key = (KeyCode, KeyModifiers);

/// A key of the table as the terminal reads it. The grammar is the table's (`Ctrl-R`,
/// `Shift-Tab`, `Space`, `Del`, `Left`, `F5`, or one character); `None` for text that is no
/// key of a terminal.
pub fn parse_key(text: &str) -> Option<Key> {
    const NONE: KeyModifiers = KeyModifiers::NONE;
    if let Some(letter) = text.strip_prefix("Ctrl-") {
        let mut chars = letter.chars();
        return match (chars.next(), chars.next()) {
            (Some(c), None) => Some((KeyCode::Char(c.to_ascii_lowercase()), KeyModifiers::CONTROL)),
            _ => None,
        };
    }
    let code = match text {
        "Shift-Tab" => return Some((KeyCode::BackTab, KeyModifiers::SHIFT)),
        "Enter" => KeyCode::Enter,
        "Esc" => KeyCode::Esc,
        "Tab" => KeyCode::Tab,
        "Space" => KeyCode::Char(' '),
        "Del" => KeyCode::Delete,
        "Home" => KeyCode::Home,
        "End" => KeyCode::End,
        "Left" => KeyCode::Left,
        "Right" => KeyCode::Right,
        "Up" => KeyCode::Up,
        "Down" => KeyCode::Down,
        "PgUp" => KeyCode::PageUp,
        "PgDn" => KeyCode::PageDown,
        _ => {
            let mut chars = text.chars();
            match (chars.next(), chars.next()) {
                (Some(c), None) => KeyCode::Char(c),
                (Some('F'), Some(_)) => KeyCode::F(text[1..].parse().ok().filter(|n| (1..=12).contains(n))?),
                _ => return None,
            }
        }
    };
    Some((code, NONE))
}

/// One row of the table, bound: the row's own words, and its key, masks and effect as the
/// terminal has them.
#[derive(Debug, Clone)]
pub struct Action {
    /// Stable name (`sampling.temperature`, `arena.slot.remove`): what `Tip::Action` and
    /// `Hit::Strip` carry. Empty for a row that is only a hint or a line of the key
    /// reference. Rows of different views may share one: they are the same entry.
    pub id: &'static str,
    /// The key as shown.
    pub keys: &'static str,
    /// Label in the status row; empty: not shown there.
    pub hint: &'static str,
    /// Its name: the menu entry, the title of its balloon.
    pub label: &'static str,
    /// The menu it is an entry of.
    pub menu: Option<Menu>,
    /// What it is, in a sentence or two: the balloon's text and the foot of the menu.
    pub tip: &'static str,
    /// Its current value, shown in the menu, on the strip and in the balloon.
    pub value: Option<fn(&App) -> String>,
    /// Line in the key reference; empty: not listed.
    pub help: &'static str,
    /// The key a click on the hint, the menu entry or the strip control sends; none for
    /// rows that stand for several keys or do something no key does.
    pub key: Option<Key>,
    /// A stepper's key for the other direction.
    pub back: Option<Key>,
    /// What the row does when it is not a key.
    pub act: Option<Act>,
    /// Views the row applies to.
    pub views: u8,
    /// Focuses in which the hint is shown.
    pub focus: u32,
    pub special: Special,
    pub ctl: Ctl,
    /// Its name on the strip (`temp`, `add file`); empty: not on the strip.
    pub strip: &'static str,
    /// The setting it changes for the session (`settings::key`); empty: none. Its
    /// definition, range and default come from `settings::DEFS`.
    pub setting: &'static str,
    /// A separator is drawn above its menu entry.
    pub sep: bool,
    /// Place among the hints: lower first, table order within one rank.
    pub rank: u16,
    /// Its key is typed in the pane that has the keyboard, not in key mode (`Tab`).
    pub here: bool,
    /// Among the buttons of the strip it comes first, whatever its place in its menu.
    pub strip_first: bool,
}

impl Action {
    /// A row of the table as the terminal binds it.
    pub(super) fn of(a: &'static ui::Action) -> Action {
        let views = views_mask(a.views);
        Action {
            id: a.id,
            keys: a.shown,
            hint: a.hint.unwrap_or(""),
            label: a.label,
            menu: a.menu.and_then(Menu::of),
            tip: a.tip,
            value: value_of(a),
            help: a.help.unwrap_or(""),
            key: a.keys.first().and_then(|k| parse_key(k)),
            back: a.back.first().and_then(|k| parse_key(k)),
            act: act_of(a),
            views,
            focus: panes_mask(a.panes),
            special: special_of(a, views),
            ctl: Ctl::of(a.ctl),
            strip: a.strip.unwrap_or(""),
            setting: a.setting.unwrap_or(""),
            sep: a.sep,
            rank: a.rank,
            here: a.here,
            strip_first: a.strip_first,
        }
    }
}

/// The table, bound for the terminal: one row per row of `ui::ACTIONS`, in table order,
/// which is the order of a menu's entries, of the strip, of the key reference, and of the
/// hints within one rank.
pub fn bind() -> Vec<Action> {
    ui::ACTIONS.iter().map(Action::of).collect()
}

// ---- SEAM: the ids of the actions whose regions the shell draws itself. The shell records
// `Tip::Action(id)` with them; each has rows in the table with a label and a tip, so that
// `App::tip_text` knows them. Every other id reaches the shell through `strip_items` and is
// never written outside the table. The hints of the status row carry no tip: a hint already
// is its key and its label.
/// The run button (Run, Run both, Send, Run eval, Run op; Stop while busy).
pub const ID_RUN: &str = "run";
/// The six tabs, in the order of `View::ALL`.
pub const ID_VIEWS: [&str; 6] = ["view.playground", "view.arena", "view.chat", "view.eval", "view.lab", "view.settings"];
/// The memory readout at the right of the tab rows (a click walks the until-exit policy).
pub const ID_MEMORY: &str = "tools.memory_guard";

/// The four actions on the highlighted model, in the order of `Act::Model(i)`. They are the
/// first entries of the Model menu, and the `Space` popup takes its labels from them
/// (`model_action_labels`).
pub const ID_MODEL_ACTIONS: [&str; 4] = ["model.run", "model.arena", "model.chat", "model.config"];
/// MoE top-k: the one stepper whose way back is not a key.
const ID_TOP_K: &str = "sampling.top_k";
/// The seed: where its toggle stands beside it, it shows its number alone.
const ID_SEED: &str = "sampling.seed";

// ---- what a row does in the terminal, where it is not its key typed ----

/// The rows whose label, value or effect follows the state of the app. The run button is
/// `Special::Run` in the four views whose `Enter` it is; the lab's is its own key, typed.
fn special_of(a: &ui::Action, views: u8) -> Special {
    if let Effect::Local { name } = a.effect {
        if name == "run" && views & ALL != 0 {
            return Special::Run;
        }
        if let Some(i) = name.strip_prefix("view:").and_then(|id| ui::VIEWS.iter().position(|v| v.id == id)) {
            return Special::Go(View::ALL[i]);
        }
    }
    match a.id {
        "view.theme" => Special::Themes,
        "view.density" => Special::Density,
        "view.mouse" => Special::Mouse,
        "tools.groups" => Special::Groups,
        "help.keys" => Special::Keys,
        _ => Special::None,
    }
}

/// What a row does when choosing it is not typing its key: the lab opened on an op, a pane
/// given the keyboard by an entry that has no key, and the entries that are commands of
/// the app. Everything else is its key, typed: the key's handler does what the table says.
fn act_of(a: &ui::Action) -> Option<Act> {
    if let Some(i) = ID_MODEL_ACTIONS.iter().position(|id| *id == a.id) {
        return Some(Act::Model(i));
    }
    match a.effect {
        Effect::Lab { op, .. } => Some(Act::LabOp(op)),
        Effect::Local { name } => match name {
            "lab.form.raw_all" => Some(Act::LabFormRaw),
            "settings.group.reset" => Some(Act::Settings(SettingsCmd::ResetGroup)),
            "settings.profile.new" => Some(Act::Settings(SettingsCmd::NewProfile)),
            "settings.profile.rename" => Some(Act::Settings(SettingsCmd::RenameProfile)),
            "settings.profile.delete" => Some(Act::Settings(SettingsCmd::DeleteProfile)),
            "settings.file.show" => Some(Act::Settings(SettingsCmd::ShowFile)),
            "tools.browser" => Some(Act::Browser),
            "help.explain" => Some(Act::Explain),
            "help.about" => Some(Act::About),
            "help.quit" => Some(Act::Quit),
            _ if a.keys.is_empty() => name.strip_prefix("focus:").and_then(focus_of).map(Act::Focus),
            _ => None,
        },
        _ => match a.id {
            "sampling.reset" => Some(Act::SamplingReset),
            "sampling.save" => Some(Act::SamplingSave),
            _ => None,
        },
    }
}

// ---- the values rows show ----

fn on_off(b: bool) -> String {
    if b { "on" } else { "off" }.to_string()
}
fn v_temperature(a: &App) -> String {
    format!("{:.1}", a.temperature)
}
fn v_top_p(a: &App) -> String {
    format!("{:.2}", a.top_p)
}
fn v_max(a: &App) -> String {
    a.max_tokens.to_string()
}
fn v_reply(a: &App) -> String {
    a.chat.conv.cfg.reply_budget().to_string()
}
fn v_seed(a: &App) -> String {
    if a.seed_random[a.view_idx()] {
        "random".to_string()
    } else {
        format!("{} fixed", a.seed)
    }
}
/// The seed's value where its toggle is shown beside it (the Sampling menu, the run
/// settings): the number alone, `42` for `42 fixed`.
pub fn seed_alone(value: &str) -> &str {
    value.strip_suffix(" fixed").unwrap_or(value)
}
/// The keys of a row as a menu and the run settings show them: the two keys of a stepper
/// stand two cells apart (`t  T`), so the pair reads as two keys.
pub fn keys_shown(keys: &str, two: bool) -> String {
    if two {
        keys.replace(' ', "  ")
    } else {
        keys.to_string()
    }
}
fn v_seed_random(a: &App) -> String {
    on_off(a.seed_random[a.view_idx()])
}
fn v_precision(a: &App) -> String {
    a.quant().label().to_string()
}
fn v_top_k(a: &App) -> String {
    match (a.selected().and_then(|e| a.eff_k(e)), a.k_override) {
        (Some(k), None) => format!("{k} native"),
        (Some(k), Some(_)) | (None, Some(k)) => k.to_string(),
        (None, None) => "native".to_string(),
    }
}
fn v_pace(a: &App) -> String {
    on_off(a.n64_pace)
}
fn v_heat(a: &App) -> String {
    on_off(a.heat)
}
fn v_zoom(a: &App) -> String {
    on_off(a.arena_zoom)
}
fn v_table(a: &App) -> String {
    if a.arena_nway_shown() { "all slots" } else { "pair" }.to_string()
}
fn v_raw(a: &App) -> String {
    on_off(a.chat.raw_view)
}
fn v_context(a: &App) -> String {
    on_off(a.chat.ctx_view)
}
fn v_sort(a: &App) -> String {
    match a.eval_sort {
        Some((c, desc)) => format!("{} {}", eval_view::head_of(c).0, if desc { "descending" } else { "ascending" }),
        None => "run order".to_string(),
    }
}
fn v_theme(a: &App) -> String {
    a.theme.theme().label.to_string()
}
fn v_density(a: &App) -> String {
    density_name(a.density).to_string()
}
fn v_mouse(a: &App) -> String {
    on_off(a.mouse_capture)
}
/// The until-exit policy of the memory guard, from the last `resources` snapshot.
fn v_guard(a: &App) -> String {
    a.lab.res.as_ref().and_then(|r| r["status"]["policy"]["process"].as_str()).unwrap_or("default").to_string()
}

const DENSITIES: [Density; 3] = [Density::Auto, Density::Compact, Density::Roomy];

fn density_name(d: Density) -> &'static str {
    match d {
        Density::Auto => "auto",
        Density::Compact => "compact",
        Density::Roomy => "roomy",
    }
}

/// The readout of a row that shows a value: the table says what the value is read from
/// (`ui::VALUES`), and for a setting which one; the app's state has it.
fn value_of(a: &ui::Action) -> Option<fn(&App) -> String> {
    let readout: fn(&App) -> String = match a.value? {
        // a setting: the value in force, which the views hold for the session
        "setting" => match a.setting? {
            key::TEMPERATURE => v_temperature,
            key::TOP_P => v_top_p,
            key::MAX_TOKENS => v_max,
            key::CHAT_REPLY_CAP => v_reply,
            key::SEED_RANDOM | key::CHAT_SEED_RANDOM => v_seed_random,
            key::PRECISION => v_precision,
            key::PACE => v_pace,
            key::HEAT => v_heat,
            key::THEME => v_theme,
            key::DENSITY => v_density,
            key::MOUSE => v_mouse,
            _ => return None,
        },
        "seed" => v_seed,
        "top_k" => v_top_k,
        "arena.zoom" => v_zoom,
        "arena.table" => v_table,
        "chat.raw" => v_raw,
        "chat.context" => v_context,
        "eval.sort" => v_sort,
        "memory_guard" => v_guard,
        _ => return None,
    };
    Some(readout)
}

/// One entry of a menu, as the menu draws it and as choosing it runs it.
pub struct MenuItem {
    /// The id of its row; a generated entry (a group of ops, a theme) has the id of the
    /// row that stands for the list.
    #[allow(dead_code)] // the tests find an entry by it
    pub id: &'static str,
    pub label: String,
    /// Its current value (`0.7`, `● on`, `●` for the view in front); empty: none.
    pub value: String,
    /// The role its value is drawn in.
    pub role: Role,
    /// The key as shown.
    pub key: &'static str,
    /// What choosing it does.
    pub does: Does,
    /// It applies here and does something; otherwise it is drawn faint.
    pub enabled: bool,
    /// A separator is drawn above it.
    pub sep: bool,
    /// The foot of the menu while it is highlighted.
    pub tip: String,
    /// A stepper: `+` and `-`, and the right button, step it.
    pub steps: bool,
}

/// What choosing a menu entry does.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Does {
    /// The row at this place of the table: its key or its act, through `App::run_row`.
    Row(usize),
    /// An act of a generated entry: a group of ops, a theme.
    Act(Act),
    /// The key reference.
    Keys,
    /// The list of themes.
    Themes,
    Nothing,
}

/// One entry of the status row's keys: the key as shown, what it does, and the key event a
/// click on it sends (none for entries that stand for several keys).
pub struct Hint {
    pub keys: &'static str,
    pub label: String,
    pub key: Option<(KeyCode, KeyModifiers)>,
    /// `Tab next pane`: the last key of the focused pane that the status row shows.
    pub closes: bool,
}

/// The labels of the model actions (`ID_MODEL_ACTIONS`), for the `Space` popup.
pub fn model_action_labels(keymap: &[Action]) -> Vec<&'static str> {
    ID_MODEL_ACTIONS.iter().filter_map(|id| keymap.iter().find(|a| a.id == *id).map(|a| a.label)).collect()
}

/// `the playground, the arena and chat`: the views of a mask, for the foot of an entry
/// that does not apply where the user is.
fn views_text(views: u8) -> String {
    let names: Vec<&str> = [(PG, "the playground"), (AR, "the arena"), (CH, "chat"), (EV, "the eval suite"), (LB, "the lab"), (ST, "settings")].into_iter().filter(|(b, _)| views & b != 0).map(|(_, n)| n).collect();
    match names.split_last() {
        Some((last, rest)) if !rest.is_empty() => format!("{} and {last}", rest.join(", ")),
        Some((last, _)) => last.to_string(),
        None => "no view".to_string(),
    }
}

/// The role a value is drawn in: the two precisions have their own, `off` is muted.
fn value_role(value: &str) -> Role {
    match value {
        "N64-QAT" => Role::N64,
        "FP32" => Role::Fp32,
        "off" => Role::Muted,
        _ => Role::Text,
    }
}

/// The first sentence of a summary of the registry: what an op is, without how to call it.
fn first_sentence(s: &str) -> &str {
    match s.find(". ") {
        Some(i) => &s[..=i],
        None => s,
    }
}

fn capitalise(s: &str) -> String {
    let lower = s.to_lowercase();
    let mut c = lower.chars();
    match c.next() {
        Some(f) => f.to_uppercase().collect::<String>() + c.as_str(),
        None => String::new(),
    }
}

// ---- SEAM: what the shell and the views call.
impl App {
    /// Reads the settings of this run where they are held: in the operations context (the
    /// app keeps no copy). The one place the app reads them typed and in process; it
    /// changes them only through `settings_set` and `settings_profile`.
    pub(super) fn with_settings<R>(&self, read: impl FnOnce(&Settings) -> R) -> R {
        self.ctx.read_settings(read)
    }

    /// Changes the settings of the run behind the app's back, for a test of what the app
    /// then reads (as the binary does before the app exists: an outranking value, a
    /// profile in the file). Nothing is said on the bus: the test tells the app
    /// (`apply_settings`, `settings_mirror`).
    #[cfg(test)]
    pub(super) fn change_settings<R>(&mut self, change: impl FnOnce(&mut Settings) -> R) -> R {
        self.ctx.update_settings(change)
    }

    /// The focus the hints are for: an open menu and the key reference have their own keys,
    /// whatever pane had the keyboard.
    fn hint_focus(&self) -> u32 {
        if self.menu.is_some() {
            MENUBAR
        } else if self.help {
            KEYREF
        } else {
            focus_bit(self.focus)
        }
    }

    /// SEAM (the shell calls, once per frame, for the right end of the status row). The keys of
    /// the current focus and view, most important first; the last two are the ones that
    /// always stay (`F1 menus`, `? explain`, or `F9 explain` in a text box). The shell keeps the
    /// last two, then as many from the front as fit (five at most), and records each one
    /// that has a `key` as `Hit::Hint(code, mods)`: a click sends the key in the current
    /// focus, so the two cannot disagree. A key is listed once: where two rows name it for
    /// one focus, the one ranked first is the hint. `Tab next pane` is the last key of a
    /// pane the status row shows (`Hint::closes`): the hints ranked after it are for the
    /// key reference and the menus. While a menu or the key reference is
    /// open the keys are theirs, and they end with what the keys do there (`Esc close`,
    /// `F1 menus`; `F1 menus`, `? close`).
    pub fn hints(&self) -> Vec<Hint> {
        let (vb, fb) = (view_bit(self.view), self.hint_focus());
        let mut rows: Vec<&Action> = self.keymap.iter().filter(|a| !a.hint.is_empty() && a.views & vb != 0 && a.focus & fb != 0).collect();
        rows.sort_by_key(|a| a.rank);
        let mut out: Vec<Hint> = Vec::new();
        for a in rows {
            if !out.iter().any(|h| h.keys == a.keys) {
                out.push(Hint { keys: a.keys, label: a.hint.to_string(), key: a.key, closes: a.rank == ui::RANK_TAB });
            }
        }
        out
    }

    /// The row of an id: the one of the current view when rows share the id, else the first.
    pub fn action(&self, id: &str) -> Option<&Action> {
        self.action_at(id).map(|i| &self.keymap[i])
    }

    fn action_at(&self, id: &str) -> Option<usize> {
        if id.is_empty() {
            return None;
        }
        let vb = view_bit(self.view);
        let here = self.keymap.iter().position(|a| a.id == id && a.views & vb != 0);
        here.or_else(|| self.keymap.iter().position(|a| a.id == id))
    }

    /// A row's name as shown now: the run button's follows the view and what is running.
    pub fn label_of(&self, a: &Action) -> String {
        match a.special {
            Special::Run if a.views & view_bit(self.view) != 0 => capitalise(self.run_label().trim_start_matches(|c: char| !c.is_alphanumeric())),
            _ => a.label.to_string(),
        }
    }

    /// The name of a view: the label of its row (the fourth menu, a tab).
    pub fn view_name(&self, v: View) -> &'static str {
        self.keymap.iter().find(|a| a.special == Special::Go(v)).map(|a| a.label).unwrap_or("")
    }

    /// What a row's balloon and the foot of its menu entry say, as paragraphs: the
    /// definition of its setting, its own tip, the summary of the op it opens.
    fn tip_lines(&self, a: &Action) -> Vec<String> {
        let mut out: Vec<String> = Vec::new();
        if let Some(d) = settings::def(a.setting) {
            out.push(d.tip.to_string());
        }
        if !a.tip.is_empty() {
            out.push(a.tip.to_string());
        }
        if let Some(Act::LabOp(name)) = a.act {
            if let Some(op) = ops::find_op(name) {
                out.push(format!("{name}: {}", first_sentence(op.summary)));
            }
        }
        out
    }

    /// What choosing a row does, in direction `d` (+1 forward, -1 back; only a stepper has
    /// a way back): its special, else its act, else its key typed in `menu_focus`.
    pub fn row_act(&self, a: &Action, d: i32) -> Option<Act> {
        match a.special {
            Special::Go(v) => return Some(Act::View(v)),
            Special::Mouse => return Some(Act::Mouse),
            Special::Run => return Some(Act::RunStop),
            Special::Density => {
                let i = DENSITIES.iter().position(|x| *x == self.density).unwrap_or(0) as i32;
                return Some(Act::Density(DENSITIES[(i + d.signum()).rem_euclid(DENSITIES.len() as i32) as usize]));
            }
            Special::Keys | Special::Themes | Special::Groups | Special::None => {}
        }
        if a.act.is_some() {
            return a.act;
        }
        let key = if d < 0 && a.ctl == Ctl::Stepper { a.back.or(a.key) } else { a.key };
        key.map(|(code, mods)| Act::Key(code, mods, self.menu_focus(a)))
    }

    /// Does row `i` of the table once, in direction `d`. The menus and the strip both come
    /// through here. False when the row does nothing.
    pub(super) fn run_row(&mut self, i: usize, d: i32) -> bool {
        let Some(a) = self.keymap.get(i).cloned() else { return false };
        // the way back of the MoE top-k has no key: it is the cycle the key steps, reversed
        if d < 0 && a.id == ID_TOP_K {
            self.cycle_k_by(-1);
            return true;
        }
        match self.row_act(&a, d) {
            Some(act) => {
                self.act(act);
                true
            }
            None => false,
        }
    }

    /// The entries of one menu of the bar (`ui::MENUS`), in table order.
    pub fn menu_entries(&self, menu: usize) -> Vec<MenuItem> {
        let Some(&menu) = Menu::ALL.get(menu) else { return Vec::new() };
        let vb = view_bit(self.view);
        let own = menu == Menu::Own;
        let mut out: Vec<MenuItem> = Vec::new();
        let mut seen: Vec<&'static str> = Vec::new();
        for (i, first) in self.keymap.iter().enumerate() {
            if first.menu != Some(menu) || seen.contains(&first.id) {
                continue;
            }
            // the view's own menu holds the rows of the view; every other menu keeps its
            // shape, and what does not apply here stays in its place, faint
            if own && first.views & vb == 0 && !self.keymap.iter().any(|a| a.id == first.id && a.menu == Some(menu) && a.views & vb != 0) {
                continue;
            }
            seen.push(first.id);
            let (at, a) = self.keymap.iter().enumerate().find(|(_, a)| a.id == first.id && a.menu == Some(menu) && a.views & vb != 0).unwrap_or((i, first));
            let applies = a.views & vb != 0;
            if a.special == Special::Groups {
                self.group_entries(a, applies, &mut out);
                continue;
            }
            let does = match a.special {
                Special::Keys => Does::Keys,
                Special::Themes => Does::Themes,
                _ if self.row_act(a, 1).is_some() => Does::Row(at),
                _ => Does::Nothing,
            };
            let raw = a.value.map(|f| f(self)).unwrap_or_default();
            let value = match (a.special, raw.as_str()) {
                (Special::Go(v), _) => if v == self.view { glyph::ON.to_string() } else { String::new() },
                // it opens a list
                (Special::Themes, _) => format!("{raw} {}", glyph::CARET),
                (_, "on") => format!("{} on", glyph::ON),
                (_, "off") => format!("{} off", glyph::OFF),
                // its toggle is the next entry
                _ if a.id == ID_SEED => seed_alone(&raw).to_string(),
                _ => raw.clone(),
            };
            let busy = a.special == Special::Run && self.busy();
            let lines = self.tip_lines(a);
            let tip = if applies {
                lines.join(" ")
            } else {
                // where it does apply, then what it is in one sentence
                let views = self.keymap.iter().filter(|x| x.id == a.id && x.menu == Some(menu)).fold(0, |m, x| m | x.views);
                format!("Applies to {}. {}", views_text(views), lines.first().map(|l| first_sentence(l)).unwrap_or(""))
            };
            out.push(MenuItem {
                id: a.id,
                label: self.label_of(a),
                role: value_role(&raw),
                value,
                key: if busy { "Esc" } else { a.keys },
                does,
                enabled: applies && does != Does::Nothing,
                sep: first.sep && !out.is_empty(),
                tip,
                steps: a.ctl == Ctl::Stepper,
            });
        }
        out
    }

    /// One entry per group of the lab's ops that has any, from `lab::GROUPS` and the
    /// registry: the count follows the registry.
    fn group_entries(&self, a: &Action, applies: bool, out: &mut Vec<MenuItem>) {
        let mut first = true;
        for (g, name) in lab::GROUPS.iter().enumerate() {
            let ops: Vec<&str> = ops::OPS.iter().filter(|o| lab::group_of(o.name) == g).map(|o| o.name).collect();
            if ops.is_empty() {
                continue;
            }
            out.push(MenuItem {
                id: a.id,
                label: name.to_string(),
                value: String::new(),
                role: Role::Text,
                key: "",
                does: Does::Act(Act::LabGroup(g)),
                enabled: applies,
                sep: first && a.sep && !out.is_empty(),
                tip: format!("{}: {}.", a.tip, ops.join(", ")),
                steps: false,
            });
            first = false;
        }
    }

    /// The list behind View, Theme: every theme of `ThemeId::ALL`, `current` marked.
    pub fn theme_entries(&self, current: ThemeId) -> Vec<MenuItem> {
        let id = self.keymap.iter().find(|a| a.special == Special::Themes).map(|a| a.id).unwrap_or("");
        ThemeId::ALL
            .iter()
            .map(|t| MenuItem {
                id,
                label: t.theme().label.to_string(),
                value: if *t == current { glyph::ON.to_string() } else { String::new() },
                role: Role::Text,
                key: "",
                does: Does::Act(Act::Theme(*t)),
                enabled: true,
                sep: false,
                tip: t.about().to_string(),
                steps: false,
            })
            .collect()
    }

    /// Every entry of every menu, in the order of the bar: what the menus list in the
    /// current view.
    #[cfg(test)]
    pub fn menu_items(&self) -> Vec<MenuItem> {
        (0..Menu::ALL.len()).flat_map(|m| self.menu_entries(m)).collect()
    }

    /// The key reference's rows: (keys, description), in table order.
    #[cfg(test)]
    pub fn help_rows(&self) -> Vec<(&'static str, &'static str)> {
        self.keymap.iter().filter(|a| !a.help.is_empty()).map(|a| (a.keys, a.help)).collect()
    }

    /// The key reference by view: the current view's rows first, then for each other view
    /// the rows not listed yet. (name of the view, rows.)
    pub fn help_sections(&self) -> Vec<(&'static str, Vec<(&'static str, &'static str)>)> {
        let mut order: Vec<View> = vec![self.view];
        order.extend(View::ALL.into_iter().filter(|v| *v != self.view));
        let mut listed = vec![false; self.keymap.len()];
        let mut out = Vec::new();
        for v in order {
            let vb = view_bit(v);
            let mut rows = Vec::new();
            for (i, a) in self.keymap.iter().enumerate() {
                if !listed[i] && !a.help.is_empty() && a.views & vb != 0 {
                    listed[i] = true;
                    rows.push((a.keys, a.help));
                }
            }
            if !rows.is_empty() {
                out.push((self.view_name(v), rows));
            }
        }
        out
    }

    /// Whether a MoE is involved in what the view would run: the top-k control only means
    /// something then.
    fn moe_involved(&self) -> bool {
        let selected = self.selected().map(|e| e.is_moe()).unwrap_or(false);
        match self.view {
            View::Arena => selected || self.arena.iter().any(|s| self.entry(&s.model).map(|e| e.is_moe()).unwrap_or(false)),
            _ => selected,
        }
    }

    /// SEAM (the shell calls, once per frame, and hands the result to `widgets::strip`; again
    /// when a key moves the strip's focus, to know what `App::strip_sel` points at). The
    /// strip of the current view for a frame `width` columns wide, in the order of the
    /// spec's Appendix B, built from the action rows marked for the strip with their values
    /// read from `App`:
    ///
    /// - playground, arena, chat: `sampling_items()` (chat: `reply` for `max`, no `heat`);
    ///   below 100 columns in their short forms (`N64-QAT` without `precision`, `seed 42`);
    ///   from 160 columns up the view's own actions instead, because the inspector shows
    ///   the sampling values there (playground: `clear output`, `previous prompt`, `next
    ///   prompt`, `rescan models`; arena: `clear output`, `rescan models`; chat:
    ///   `regenerate`, `undo`, `new conversation`), and at the right where those values are;
    /// - eval: `files <names>`, `add file`, `clear files`, and at the right `report <path>`;
    /// - lab: `run`, `save form`, `load form`, `raw JSON`, `open result`, and at the right
    ///   what running an op writes;
    /// - settings: `profile <name>`, `new profile`, `reset this group`, and at the right
    ///   `saved to <file>` (from `App::settings_ui`: `profile_name`, `save_to`).
    ///
    /// Each control's `id` is its action's id, so `widgets::strip` records
    /// `Hit::Strip(id)` and `Tip::Action(id)` for it. Dropping what does not fit is
    /// `widgets::strip`'s job, not this function's.
    pub(super) fn strip_items(&self, width: u16) -> Vec<StripItem> {
        let vb = view_bit(self.view);
        // what the table says of the view's strip: the words at its right end, and the
        // word before its buttons with the setting whose value follows it
        let table = &ui::VIEWS[self.view.index()];
        let note = table.strip_note.unwrap_or("");
        let (lead, lead_setting) = table.strip_lead.unwrap_or(("", ""));
        // the buttons of the view: in a sampling view every button that applies to it, in
        // the others the buttons that are the view's alone
        let buttons = |alone: bool| -> Vec<StripItem> {
            let mut rows: Vec<&Action> = Vec::new();
            for a in self.keymap.iter().filter(|a| a.ctl == Ctl::Button && !a.strip.is_empty() && a.views & vb != 0 && (!alone || a.views == vb)) {
                if !rows.iter().any(|r| r.id == a.id) {
                    rows.push(a);
                }
            }
            rows.sort_by_key(|a| !a.strip_first);
            // a button whose row has nothing to do yet is there, faint
            rows.into_iter().map(|a| if self.row_act(a, 1).is_some() { StripItem::button(a.id, a.strip) } else { StripItem::button(a.id, a.strip).role(Role::Faint) }).collect()
        };
        match self.view {
            View::Playground | View::Arena | View::Chat if width >= 160 => {
                // the sampling values are rows of the body here: the row says where
                let mut items = buttons(false);
                items.push(StripItem::right(note, Role::Faint));
                items
            }
            View::Playground | View::Arena | View::Chat => {
                let mut items = self.sampling_items();
                if width < 100 {
                    for it in items.iter_mut() {
                        // the short forms: a value that names itself, a seed without its mode
                        if matches!(it.value.as_str(), "N64-QAT" | "FP32") {
                            it.name.clear();
                        }
                        for tail in [" fixed", " native"] {
                            if let Some(short) = it.value.strip_suffix(tail) {
                                it.value = short.to_string();
                            }
                        }
                    }
                }
                items
            }
            View::Eval => {
                let mut names: Vec<String> = Vec::new();
                if !self.presets.is_empty() {
                    names.push("eval_prompts.json".to_string());
                }
                names.extend(self.eval.files.iter().map(|p| p.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_else(|| p.display().to_string())));
                let full: Vec<String> = self.eval.files.iter().map(|p| p.display().to_string()).collect();
                let mut items = vec![StripItem { id: "", name: lead.to_string(), value: if names.is_empty() { "none".to_string() } else { names.join(", ") }, role: Role::Text, kind: StripKind::Text, tip: if full.is_empty() { None } else { Some(Tip::Text(full.join("\n"))) } }];
                items.extend(buttons(true));
                if let Some((md, _)) = &self.eval.report {
                    // the report is a directory named after its job: the page and the job's result
                    let dir = md.parent().and_then(|d| d.file_name()).map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
                    items.push(StripItem::right(format!("report {dir}/report.md"), Role::Muted).tip(Tip::Text(md.display().to_string())));
                }
                items
            }
            View::Lab => {
                let mut items = buttons(true);
                items.push(StripItem::right(note, Role::Faint));
                items
            }
            View::Settings => {
                let ui = &self.settings_ui;
                let profile = if ui.profile_name.is_empty() { "default" } else { ui.profile_name.as_str() };
                let mut items = vec![StripItem { id: "", name: lead.to_string(), value: profile.to_string(), role: Role::Text, kind: StripKind::Text, tip: Some(Tip::Setting(lead_setting)) }];
                items.extend(buttons(true));
                items.push(match &ui.save_to {
                    Some(p) => StripItem::right(format!("saved to {}", p.display()), Role::Muted),
                    None => StripItem::right(settings::NOT_SAVED, Role::Muted),
                });
                items
            }
        }
    }

    /// SEAM (the inspector calls it; `strip_items` uses it). The sampling controls with
    /// their full names and current values, in this order: `temp`, `top-p`, `max`, `seed`,
    /// `precision`, `top-k` (only when a MoE is involved), `pace`, `heat`. The inspector
    /// draws them as labelled rows and records the same `Hit::Strip(id)` and
    /// `Tip::Action(id)` as the strip would.
    pub fn sampling_items(&self) -> Vec<StripItem> {
        let vb = view_bit(self.view);
        let moe = self.moe_involved();
        let mut out: Vec<StripItem> = Vec::new();
        for a in self.keymap.iter().filter(|a| matches!(a.ctl, Ctl::Stepper | Ctl::Toggle) && !a.strip.is_empty() && a.views & vb != 0) {
            if (a.id == ID_TOP_K && !moe) || out.iter().any(|i| i.id == a.id) {
                continue;
            }
            let value = a.value.map(|f| f(self)).unwrap_or_default();
            let kind = if a.ctl == Ctl::Stepper { StripKind::Stepper } else { StripKind::Toggle };
            out.push(StripItem { id: a.id, name: a.strip.to_string(), role: value_role(&value), value, kind, tip: None });
        }
        out
    }

    /// SEAM (the shell calls for a click or the wheel on `Hit::Strip(id)`, and for the keys of the
    /// focused strip control; the inspector's rows arrive the same way). Does the action
    /// `id` once in direction `d`: +1 for a left click, wheel up, `→`, `↑`, `+` and
    /// `Enter`; -1 for a right click, wheel down, `←`, `↓` and `-`. A stepper steps, a
    /// toggle flips and a button presses whatever the direction. It works by sending the
    /// row's key through `App::press`, or its `Act` through `App::act`, so that the strip
    /// and the keyboard cannot drift. Returns false when no row has that id.
    pub fn strip_press(&mut self, id: &'static str, d: i32) -> bool {
        match self.action_at(id) {
            Some(i) => {
                self.run_row(i, d);
                true
            }
            None => false,
        }
    }

    /// SEAM (the shell calls when a balloon opens, and the open menu for its foot). What the
    /// balloon of a tip says, ready for `widgets::balloon`:
    ///
    /// - `Tip::Action(id)`: the row's label as the title, its `tip` as the text, and the
    ///   rows `now` (its `value`), `choices` or `range`, `key`, `mouse`, `default` where
    ///   they exist;
    /// - `Tip::Op(name)`: the op's name and its summary from the registry
    ///   (`ops::find_op`);
    /// - `Tip::Setting(key)`: the setting's name and definition from the settings core;
    /// - `Tip::Column(col)`: `eval_view::column_tip(col)`;
    /// - `Tip::Text(s)`: `s` as the text, no title.
    ///
    /// `None` when there is nothing to say (an id no row has): the shell then opens no balloon.
    pub fn tip_text(&self, tip: &Tip) -> Option<TipText> {
        match tip {
            Tip::Action(id) => {
                let a = self.action(id)?;
                let text = self.tip_lines(a);
                if text.is_empty() {
                    return None;
                }
                let mut rows: Vec<(String, String)> = Vec::new();
                if let Some(f) = a.value {
                    rows.push(("now".to_string(), f(self)));
                }
                let def = settings::def(a.setting);
                if a.special == Special::Themes {
                    // the themes are the theme module's, however many the setting's table names
                    let names = ThemeId::ALL.iter().map(|t| t.name()).collect::<Vec<_>>().join(", ");
                    rows.push(("choices".to_string(), if names.len() <= 48 { names } else { format!("{} themes", ThemeId::ALL.len()) }));
                } else if let Some(d) = def {
                    rows.push(range_row(d));
                }
                if !a.keys.is_empty() {
                    rows.push(("key".to_string(), a.keys.to_string()));
                }
                let mouse = match a.ctl {
                    Ctl::Stepper if a.back.is_some() => "click more, right click less, the wheel steps",
                    Ctl::Stepper => "click next, right click back",
                    Ctl::Toggle => "click changes it",
                    Ctl::Button => "click",
                    Ctl::None => "",
                };
                if !mouse.is_empty() {
                    rows.push(("mouse".to_string(), mouse.to_string()));
                }
                if let Some(d) = def {
                    rows.push(("default".to_string(), format!("Settings, {}, {}", d.group.label(), d.name)));
                }
                Some(TipText { title: self.label_of(a), text, rows })
            }
            Tip::Op(name) => ops::find_op(name).map(|op| TipText { title: op.name.to_string(), text: vec![op.summary.to_string()], rows: Vec::new() }),
            Tip::Setting(k) => {
                let d = settings::def(k)?;
                let mut rows: Vec<(String, String)> = Vec::new();
                if let Some(r) = self.with_settings(|s| s.row(k)) {
                    rows.push(("now".to_string(), d.show(&r.value)));
                    rows.push(("comes from".to_string(), r.source.label()));
                }
                rows.push(range_row(d));
                rows.push(("default".to_string(), d.show(&d.default_value())));
                rows.push(("applies to".to_string(), d.scope.label().to_string()));
                Some(TipText { title: d.name.to_string(), text: vec![d.tip.to_string()], rows })
            }
            Tip::Column(col) => column_text(*col),
            Tip::Text(s) if s.is_empty() => None,
            Tip::Text(s) => Some(TipText { title: String::new(), text: s.split('\n').map(str::to_string).collect(), rows: Vec::new() }),
        }
    }

    /// What the About box says, as (label, value) rows under its first line: the models
    /// root and where it came from, the settings file, the profile, the registry's size.
    pub fn about_rows(&self) -> Vec<(String, String)> {
        let (from, file, profile) = self.with_settings(|s| {
            let from = match s.source(key::MODELS_ROOT) {
                settings::Source::BuiltIn => match settings::def(key::MODELS_ROOT).map(|d| d.kind) {
                    Some(settings::Kind::Dir { place, .. }) => place.to_string(),
                    _ => settings::Source::BuiltIn.label(),
                },
                other => other.label(),
            };
            (from, s.file().map(|p| p.display().to_string()), s.profile_name().map(str::to_string))
        });
        vec![
            ("models root".to_string(), self.root.display().to_string()),
            ("it comes from".to_string(), from),
            ("settings file".to_string(), file.unwrap_or_else(|| "none: this run reads and writes no settings file".to_string())),
            ("profile".to_string(), profile.unwrap_or_else(|| "none".to_string())),
            ("operations".to_string(), format!("{} in the registry", ops::OPS.len())),
            ("models".to_string(), format!("{} under the models root", self.entries.len())),
        ]
    }

    /// The focus a row's key is typed in. A plain key of one lab pane (`b` in the form,
    /// `q` and `a` in the result) is typed in that pane, since in the lab's op browser a
    /// letter filters the ops; `Tab` in the pane that has the keyboard; every other key
    /// in key mode.
    fn menu_focus(&self, a: &Action) -> Focus {
        let plain = a.key.map(|(_, mods)| mods == KeyModifiers::NONE).unwrap_or(false);
        match a.focus {
            LFORM if a.views == LB && plain => Focus::LabForm,
            LRESULT if a.views == LB && plain => Focus::LabResult,
            LJOBS if a.views == LB && plain => Focus::LabJobs,
            SETTINGS if a.views == ST && plain => Focus::Settings,
            _ if a.here => self.focus,
            _ => Focus::Normal,
        }
    }
}

/// The `choices` or `range` row of a balloon, from the setting's definition.
fn range_row(d: &settings::Def) -> (String, String) {
    let choices = d.choices();
    if choices.is_empty() {
        return ("range".to_string(), d.range_text());
    }
    let mut all: Vec<String> = choices.iter().map(|(_, label)| label.to_string()).collect();
    // a word or a number: the numbers it takes are choices too (`native, 2, 4`)
    if let settings::Kind::WordOrInt { min, max, only, .. } = d.kind {
        if only.is_empty() {
            all.push(format!("{min} to {max}"));
        } else {
            all.extend(only.iter().map(|n| n.to_string()));
        }
    }
    ("choices".to_string(), all.join(", "))
}

/// The balloon of an eval column: the view's definition of it, when it has one.
fn column_text(col: EvalCol) -> Option<TipText> {
    let (title, text) = eval_view::column_tip(col);
    if text.is_empty() {
        return None;
    }
    Some(TipText { title: title.to_string(), text: vec![text.to_string()], rows: Vec::new() })
}
