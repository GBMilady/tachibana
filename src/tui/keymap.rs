//! One table of actions. Everything that names an action is generated from it: the keys at
//! the right end of the status row, the seven menus of the menu bar, the foot of an open
//! menu, the balloon of a control, the strip of a view, the key reference. A key, a label or
//! an explanation therefore cannot be in one place and missing or different in another.
//!
//! A row may be any of these at once:
//!
//! - `hint`: its short label in the status row, in the views of `views` and the focuses of
//!   `focus`, the lower `rank` first;
//! - `menu` and `label`: its entry in a menu of the bar, in table order. Rows that share an
//!   `id` are one entry: the row of the current view is the one shown, so `Max new tokens`
//!   reads `Reply cap` in chat. An entry whose rows do not apply to the current view stays
//!   in its place, faint, and its foot says where it applies;
//! - `tip`: what the balloon and the menu's foot say; a row that stands for a setting
//!   (`setting`) starts with the setting's own definition (`settings::DEFS`), a row that
//!   opens the lab on an op ends with the op's summary from the registry;
//! - `strip` and `ctl`: a control of the view's strip;
//! - `help`: a line of the key reference.
//!
//! What a row does: its `special`, else its `act`, else its `key`, typed through
//! `App::press` (a row of one lab pane in that pane: `menu_focus`). The menu, the strip
//! and a click on a hint all go that way, so none of them can drift from the keyboard.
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
/// The views that sample: the Sampling menu and the sampling strip apply to them.
pub const SAMPLING: u8 = PG | AR | CH;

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
pub const LAB_PANES: u32 = NORMAL | LFORM | LRESULT | LJOBS;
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
pub const ANY: u32 = (1 << 18) - 1;
/// The focuses in which a character is typed, so `?` is a character there and `F9` explains.
pub const TEXT: u32 = PROMPT | PATH | EDIT | LEDIT | SETEDIT;
/// The panes of a view in which the letter keys of key mode act.
pub const KEYS: u32 = NORMAL | OUTPUT | TABLE | DETAIL;
/// The panes `Tab` and `Shift-Tab` move between (a text box has its own `Tab`).
const PANES: u32 = KEYS | STRIP | LAB_PANES | SETTINGS;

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

/// The menus of the bar, in the order of `menu::MENUS`. `Own` is the fourth, named after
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

pub type Key = (KeyCode, KeyModifiers);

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
    pub rank: u8,
    /// Its key is typed in the pane that has the keyboard, not in key mode (`Tab`).
    pub here: bool,
    /// Among the buttons of the strip it comes first, whatever its place in its menu.
    pub strip_first: bool,
}

const NONE: KeyModifiers = KeyModifiers::NONE;
const CTRL: KeyModifiers = KeyModifiers::CONTROL;
/// The rank of a hint nobody ranked.
const RANK: u8 = 100;
/// The rank of `Tab next pane`. It closes the keys of a pane on the status row: what ranks
/// after it is in the menus, the balloons and the key reference, not on that row.
const RANK_TAB: u8 = 35;
/// The ranks of the two hints that always stay: the menus, and explain.
const RANK_MENUS: u8 = 250;
const RANK_EXPLAIN: u8 = 251;

/// A row that is a key, a hint and a line of the key reference; the builders below add the
/// rest.
pub fn row(id: &'static str, keys: &'static str, key: Option<Key>, views: u8, focus: u32, hint: &'static str, help: &'static str) -> Action {
    Action { id, keys, hint, label: "", menu: None, tip: "", value: None, help, key, back: None, act: None, views, focus, special: Special::None, ctl: Ctl::None, strip: "", setting: "", sep: false, rank: RANK, here: false, strip_first: false }
}

impl Action {
    /// An entry of a menu, with its name and what the foot and the balloon say.
    pub fn at(mut self, menu: Menu, label: &'static str, tip: &'static str) -> Self {
        self.menu = Some(menu);
        self.named(label, tip)
    }
    /// A name and a balloon, without a menu entry.
    pub fn named(mut self, label: &'static str, tip: &'static str) -> Self {
        self.label = label;
        self.tip = tip;
        self
    }
    pub fn back(mut self, key: Option<Key>) -> Self {
        self.back = key;
        self
    }
    pub fn value(mut self, f: fn(&App) -> String) -> Self {
        self.value = Some(f);
        self
    }
    pub fn strip(mut self, ctl: Ctl, name: &'static str) -> Self {
        self.ctl = ctl;
        self.strip = name;
        self
    }
    pub fn ctl(mut self, ctl: Ctl) -> Self {
        self.ctl = ctl;
        self
    }
    pub fn setting(mut self, key: &'static str) -> Self {
        self.setting = key;
        self
    }
    pub fn sep(mut self) -> Self {
        self.sep = true;
        self
    }
    pub fn act(mut self, act: Act) -> Self {
        self.act = Some(act);
        self
    }
    pub fn special(mut self, s: Special) -> Self {
        self.special = s;
        self
    }
    pub fn rank(mut self, r: u8) -> Self {
        self.rank = r;
        self
    }
    pub fn here(mut self) -> Self {
        self.here = true;
        self
    }
    pub fn strip_first(mut self) -> Self {
        self.strip_first = true;
        self
    }
}

fn ch(c: char) -> Option<Key> {
    Some((KeyCode::Char(c), NONE))
}

fn ctl(c: char) -> Option<Key> {
    Some((KeyCode::Char(c), CTRL))
}

fn code(c: KeyCode) -> Option<Key> {
    Some((c, NONE))
}

// ---- SEAM: the ids of the actions whose regions the shell draws itself. The shell records
// `Tip::Action(id)` with them; each has rows below with a label and a tip, so that
// `App::tip_text` knows them. Every other id reaches the shell through `strip_items` and is
// never written outside this file. The hints of the status row carry no tip: a hint already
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

/// The right end of the strip from 160 columns in the views that sample: where the
/// sampling values are (the inspect column, the arena's token column, the chat's State
/// column).
const STRIP_PANEL: &str = "run settings are in the panel on the right";
/// The right end of the lab's strip: what running an op leaves on disk.
const STRIP_LAB: &str = "nothing is written unless a path is given";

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

/// The built-in table. Table order is the order of a menu's entries, of the strip, of the
/// key reference, and of the hints within one rank.
pub fn default_keymap() -> Vec<Action> {
    use Menu::{Flags, Help, Model, Own, Sampling, Tools};
    let mut v = vec![
        row("", "Enter", None, ALL, 0, "", "Enter runs: generate / every arena slot / send / eval suite; the run button does the same, and Esc stops"),
        // ---- playground: its own menu, then the keys of its panes
        row(ID_RUN, "Enter", code(KeyCode::Enter), PG, KEYS, "run", "")
            .special(Special::Run)
            .at(Own, "Run", "Generates from the prompt with the highlighted model and the sampling values of the strip. While it runs this is Stop, and Esc does the same.")
            .rank(0),
        row("prompt.edit", "i", ch('i'), PG | AR, KEYS, "prompt", "i or / edits the prompt (Enter runs, Esc leaves)").at(Own, "Edit prompt", "Puts the cursor in the prompt. Enter runs it, Esc leaves it. A click in the prompt does the same.").rank(10),
        row("prompt.previous", "[", ch('['), PG, KEYS, "prev prompt", "[ ] cycle the built-in prompts from eval_prompts.json").at(Own, "Previous built-in prompt", "Puts the built-in prompt before this one into the prompt (eval_prompts.json of the models root).").strip(Ctl::Button, "previous prompt").rank(40),
        row("prompt.next", "]", ch(']'), PG, KEYS, "next prompt", "").at(Own, "Next built-in prompt", "Puts the next built-in prompt into the prompt (eval_prompts.json of the models root).").strip(Ctl::Button, "next prompt").rank(41),
        // ---- arena
        row(ID_RUN, "Enter", code(KeyCode::Enter), AR, KEYS, "run all", "").special(Special::Run).at(Own, "Run all", "Runs every slot on the same prompt and seed, in lockstep. While it runs this is Stop, and Esc does the same.").rank(0),
        row("", "← →", None, AR, NORMAL | OUTPUT, "slot", "arena: ← → (or , .) focus the previous / next slot · < > move it").rank(1),
        row("", "+ -", None, AR, KEYS, "add, remove", "").rank(2),
        row("arena.models", "", None, AR, 0, "", "").act(Act::Focus(Focus::Normal)).at(Own, "Model list", "Gives the model list the keyboard: ↑ ↓ highlight a model, a / b / + put it in a slot. Below 100 columns the list opens over the panes.").rank(49),
        row("arena.slot.a", "a", ch('a'), AR, KEYS, "to slot A", "arena: a / b put the highlighted model in slot A / B").at(Own, "Highlighted model to slot A", "Puts the highlighted model in slot A.").rank(50),
        row("arena.slot.b", "b", ch('b'), AR, KEYS, "to slot B", "").at(Own, "Highlighted model to slot B", "Puts the highlighted model in slot B.").rank(51),
        row("arena.slot.add", "+", ch('+'), AR, 0, "", "arena: + adds the highlighted model as a new slot · - removes the focused slot").at(Own, "Add the highlighted model as a new slot", "Adds the highlighted model as a new slot after the last one. Any number of slots can run side by side."),
        row("arena.slot.remove", "-", ch('-'), AR, 0, "", "").at(Own, "Remove the focused slot", "Removes the focused slot. The arena keeps at least one."),
        row("arena.slot.left", "<", ch('<'), AR, KEYS, "move left", "").at(Own, "Move the focused slot left", "Moves the focused slot one place to the left.").rank(60),
        row("arena.slot.right", ">", ch('>'), AR, KEYS, "move right", "").at(Own, "Move the focused slot right", "Moves the focused slot one place to the right.").rank(61),
        row("arena.slot.precision", "Q", ch('Q'), AR, KEYS, "slot precision", "arena: Q / K set the focused slot's precision and MoE top-k (auto follows q / k)").at(Own, "Focused slot: precision", "The focused slot's own precision: auto follows Sampling, Precision; then FP32, then N64-QAT.").rank(62),
        row("arena.slot.top_k", "K", ch('K'), AR, KEYS, "slot top-k", "").at(Own, "Focused slot: MoE top-k", "The focused slot's own MoE top-k: auto follows Sampling, MoE top-k.").rank(63),
        row("arena.slot.reference", "R", ch('R'), AR, KEYS, "reference", "arena: R makes the focused slot the reference of the pair · Z zooms its pane · y pair / all-slots table").at(Own, "Focused slot is the compare reference", "Makes the focused slot the reference of the pair the token table compares.").rank(64),
        row("output.clear", "Ctrl-L", ctl('l'), PG | AR, 0, "", "Ctrl-L clears the output").at(Own, "Clear output", "Stops the run and empties the output.").strip(Ctl::Button, "clear output").strip_first(),
        row("", ",", ch(','), AR, 0, "", ""),
        row("", ".", ch('.'), AR, 0, "", ""),
        // ---- chat
        row(ID_RUN, "Enter", code(KeyCode::Enter), CH, PROMPT, "send", "").special(Special::Run).at(Own, "Send", "Sends the message. While the reply streams this is Stop, and Esc does the same.").rank(0),
        row("chat.script", "Ctrl-Y", ctl('y'), CH, PROMPT, "send as Lain", "chat: Ctrl-Y sends the text as Lain's reply (scripted; runs the tag protocol)").at(Own, "Send as Lain (scripted reply)", "Sends the text as Lain's reply instead of generating one. It is processed exactly as model output: its tags are executed.").rank(4),
        row("chat.regenerate", "Ctrl-R", ctl('r'), CH, PROMPT, "regenerate", "chat: Ctrl-R regenerates the last reply (memory restored first)").at(Own, "Regenerate the last reply", "Generates the last reply again. Memory is first put back to what it was before that turn.").strip(Ctl::Button, "regenerate").rank(1),
        row("chat.undo", "Ctrl-Z", ctl('z'), CH, PROMPT, "undo", "chat: Ctrl-Z undoes the last turn and puts its message back").at(Own, "Undo the last turn", "Takes the last turn back and puts its message into the message box.").strip(Ctl::Button, "undo").rank(2),
        row("chat.palette", "Ctrl-T", ctl('t'), CH, PROMPT, "tokens", "chat: Ctrl-T palette of the 32 specials and 26 moods").at(Own, "Token palette", "A list of the 32 special tokens and the 26 moods. Enter puts the selected one into the message.").rank(3),
        row("chat.state", "Tab", None, CH, 0, "", "").act(Act::Focus(Focus::Side)).at(Own, "State panel", "The session's settings, the bond and the agent's memory. ↑ ↓ select, ← → adjust, Enter edits, toggles or folds. Tab walks to it from the message by way of the transcript; this entry goes straight there. Below 100 columns it opens over the transcript.").rank(5),
        row("", "Tab", code(KeyCode::Tab), CH, PROMPT | SIDE, "next pane", "chat: Tab goes from the message to the transcript, then to the State panel (↑↓ select, ← → adjust, Enter edit / toggle / fold)").rank(RANK_TAB),
        row("chat.new", "Ctrl-L", ctl('l'), CH, NORMAL, "new chat", "chat: Ctrl-L starts a new conversation (memory kept)").at(Own, "New conversation", "Starts a new conversation. The agent's memory is kept.").strip(Ctl::Button, "new conversation").rank(70),
        row("", "i", ch('i'), CH, NORMAL, "message", "").rank(0),
        row("", "Esc", code(KeyCode::Esc), CH, PROMPT, "keys / stop", "").rank(90),
        // ---- eval
        row(ID_RUN, "Enter", code(KeyCode::Enter), EV, KEYS, "run", "").special(Special::Run).at(Own, "Run eval", "Scores every runnable model in FP32 and N64-QAT, a MoE at each top-k, over the built-in prompts and your files, and writes a report. It keeps running while another view is in front.").rank(0),
        row("", "↑↓", None, EV, NORMAL | TABLE, "row", "").rank(1),
        row("eval.file.add", "f", ch('f'), EV, KEYS, "add file", "eval: f adds a .txt / .jsonl file · x clears the files").at(Own, "Add an eval file", "Adds a .txt or .jsonl prompt file to score beside the built-in prompts.").strip(Ctl::Button, "add file").rank(3),
        row("eval.file.clear", "x", ch('x'), EV, KEYS, "clear files", "").at(Own, "Clear eval files", "Takes every file you added off the list. The built-in prompts stay.").strip(Ctl::Button, "clear files").rank(40),
        row("eval.sort.next", "o", ch('o'), EV, KEYS, "sort", "eval: o sorts by the next column, O reverses (or click a column header)").at(Own, "Sort by the next column", "Sorts the table by the next column; after the last one it is in run order again. A click on a column header sorts by that column.").value(v_sort).rank(2),
        row("eval.sort.reverse", "O", ch('O'), EV, KEYS, "reverse", "").at(Own, "Reverse", "Reverses the direction of the sort.").rank(41),
        // ---- lab: its own menu and strip
        row(ID_RUN, "Ctrl-R", ctl('r'), LB, LAB_PANES, "run", "lab: Ctrl-R runs the selected op with the form's arguments (job ops go to the Jobs panel)").at(Own, "Run the selected op", "Runs the selected operation with the arguments of the form. A job op goes to the Jobs panel and runs there.").strip(Ctl::Button, "run").rank(3),
        row("lab.ops", "", None, LB, 0, "", "").act(Act::Focus(Focus::Normal)).at(Own, "Operations", "Gives the list of operations the keyboard: ↑ ↓ pick one, typing filters by name. Below 100 columns the list opens over the form.").rank(29),
        row("lab.form.save", "Ctrl-S", ctl('s'), LB, LFORM, "save form", "lab: Ctrl-S saves the form as a JSON file · Ctrl-O loads one · Ctrl-P opens a result file or a job directory").at(Own, "Save the form…", "Saves the form's arguments as a JSON file.").strip(Ctl::Button, "save form").rank(45),
        row("lab.form.load", "Ctrl-O", ctl('o'), LB, LFORM, "load form", "").at(Own, "Load a form…", "Loads the arguments of a JSON file into the form.").strip(Ctl::Button, "load form").rank(46),
        row("lab.form.raw", "Ctrl-E", ctl('e'), LB, LFORM, "raw JSON", "lab form: Ctrl-E switches the selected field between the generated form and raw JSON (the whole form: the Lab menu)").at(Own, "Selected field: form or raw JSON", "Switches the selected field between the generated form and raw JSON.").strip(Ctl::Button, "raw JSON").rank(44),
        row("lab.form.raw_all", "", None, LB, 0, "", "").act(Act::LabFormRaw).at(Own, "Whole form: form or raw JSON", "Switches the whole form between its fields and one raw JSON object for all the arguments."),
        row("lab.result.open", "Ctrl-P", ctl('p'), LB, LRESULT | LJOBS, "open file", "").at(Own, "Open a result file…", "Opens a result file or a job's directory in the result panel.").strip(Ctl::Button, "open result").rank(30),
        row("lab.form.browse", "b", ch('b'), LB, LFORM, "browse", "lab form: b opens the directory browser on a path field (↓ does while a path is typed) · a list of numbers and a - b + c are typed as one line · Space folds a list").at(Own, "Browse for a path", "Opens the directory browser on the selected path field of the form.").rank(40),
        row("lab.sweep.precision", "q", ch('q'), LB, LRESULT, "FP32 / N64", "lab result: q switches a sweep between FP32 and N64 on the same scale · a adds a site to a projection's scatter (coloured by layer) · + / - add a neighbour row to a direction as a term").at(Own, "Sweep: FP32 or N64", "Switches a sweep's result between FP32 and N64, on the same scale.").rank(40),
        row("lab.projection.site", "a", ch('a'), LB, LRESULT, "add site", "").at(Own, "Projection: add a site", "Adds a site of the store (a layer) to a projection's scatter, coloured by layer.").rank(41),
        // ---- settings: its own menu and strip
        row("settings.reset", "Del", code(KeyCode::Delete), ST, SETTINGS, "default", "settings: ↑ ↓ move · ← → change a choice or step a number · Enter edits a number, a text or a path · Del puts the setting back to its default").at(Own, "Back to the default (this setting)", "Puts the selected setting back to its built-in default.").rank(40),
        row("settings.browse", "b", ch('b'), ST, SETTINGS, "browse", "settings: b opens the directory browser on a path setting (↓ does while a path is typed)").at(Own, "Browse for a path", "Opens the directory browser on the selected path setting: a directory, or for the list of eval files a file to add.").rank(41),
        row("", "Enter", code(KeyCode::Enter), ST, NORMAL, "open", "settings, groups: Enter goes to the group's settings or puts the profile under the cursor in use · Del asks to delete that profile").rank(2),
        row("", "", None, ST, 0, "", "settings: Space flips a switch or takes the next choice · PgUp PgDn Home End move by a page and to the ends"),
        row("", "", None, ST, 0, "", "settings, directory browser: Enter opens a directory or picks the row · Space picks the row as it is · ← up · . dotfiles · ~ where file browsers open · Esc closes"),
        row("settings.group.reset", "", None, ST, 0, "", "").act(Act::Settings(SettingsCmd::ResetGroup)).at(Own, "Reset this group", "Puts every setting of the selected group back to its built-in default.").strip(Ctl::Button, "reset this group"),
        row("settings.profile.new", "", None, ST, 0, "", "").act(Act::Settings(SettingsCmd::NewProfile)).at(Own, "New profile…", "Makes a profile: a named set of overrides laid over your saved settings.").strip(Ctl::Button, "new profile").strip_first().sep(),
        row("settings.profile.rename", "", None, ST, 0, "", "").act(Act::Settings(SettingsCmd::RenameProfile)).at(Own, "Rename…", "Gives the selected profile another name."),
        row("settings.profile.delete", "", None, ST, 0, "", "").act(Act::Settings(SettingsCmd::DeleteProfile)).at(Own, "Delete…", "Deletes the selected profile. Your saved settings stay as they are."),
        row("settings.file.show", "", None, ST, 0, "", "").act(Act::Settings(SettingsCmd::ShowFile)).at(Own, "Show the settings file", "Prints the path of the settings file on the status line.").sep(),
        row(ID_RUN, "", None, ST, 0, "", "").named("Run", "Nothing runs from the settings tab: a change there is applied and saved at once."),
        // ---- Model: the highlighted model. The first four replace `mouse::CTX_ITEMS`.
        row(ID_MODEL_ACTIONS[0], "", None, ALL, 0, "", "").act(Act::Model(0)).at(Model, "Run here", "Runs the highlighted model: the playground generates, the arena runs it in the focused slot. From another view it opens the playground first."),
        row(ID_MODEL_ACTIONS[1], "", None, ALL, 0, "", "").act(Act::Model(1)).at(Model, "Add to arena", "Opens the arena and adds the highlighted model as a new slot."),
        row(ID_MODEL_ACTIONS[2], "", None, ALL, 0, "", "").act(Act::Model(2)).at(Model, "Open in chat", "Opens the chat on the highlighted model."),
        row(ID_MODEL_ACTIONS[3], "", None, ALL, 0, "", "").act(Act::Model(3)).at(Model, "Show config", "Shows the highlighted model's config.json, with its shape and its directory."),
        row("model.previous", "[", ch('['), CH, NORMAL, "prev model", "chat: [ ] previous / next model (memory and transcript stay)").at(Model, "Previous model", "The model before this one in the list answers from now on. Memory and transcript stay.").sep().rank(1),
        row("model.next", "]", ch(']'), CH, NORMAL, "next model", "").at(Model, "Next model", "The next model in the list answers from now on. Memory and transcript stay.").rank(2),
        row("model.rescan", "r", ch('r'), PG | AR | EV, KEYS, "rescan", "r rescans <root>/models and manifest.json").at(Model, "Rescan models", "Reads the models root again: models/ and manifest.json. The highlighted model stays highlighted.").strip(Ctl::Button, "rescan models").rank(80),
        row("model.info", "", None, EVERY, 0, "", "").act(Act::LabOp("model_info")).at(Model, "Model info…", "Opens the Lab on this operation, with the highlighted model filled in.").sep(),
        row("model.verify", "", None, EVERY, 0, "", "").act(Act::LabOp("verify")).at(Model, "Check against the reference…", "Opens the Lab on this operation, with the highlighted model filled in."),
        row("model.loaded", "", None, EVERY, 0, "", "").act(Act::LabOp("models_loaded")).at(Model, "Loaded models…", "Opens the Lab on this operation."),
        row("model.unload", "", None, EVERY, 0, "", "").act(Act::LabOp("model_unload")).at(Model, "Unload unused models…", "Opens the Lab on this operation."),
        row("model.actions", "Space", ch(' '), PG | AR | EV, NORMAL | TABLE, "model actions", "Space (or right click a model): run here / add to arena / open in chat / show config").named("Model actions", "What can be done with the highlighted model: run here, add to arena, open in chat, show config. A right click on a model opens the same list, and the Model menu has it too.").rank(30),
        row("", "↑↓", None, PG | AR, NORMAL, "model", "↑ ↓ select a model (eval view: a result row)").rank(20),
        // ---- Sampling: each shows its value. A change is for the session only.
        row("sampling.temperature", "t T", ch('t'), SAMPLING, 0, "", "t T temperature +0.1 / -0.1 (0 = greedy) · p P top-p +0.05 / -0.05").back(ch('T')).setting(key::TEMPERATURE).value(v_temperature).strip(Ctl::Stepper, "temp").at(Sampling, "Temperature", "t raises it by 0.1, T lowers it."),
        row("sampling.top_p", "p P", ch('p'), SAMPLING, 0, "", "").back(ch('P')).setting(key::TOP_P).value(v_top_p).strip(Ctl::Stepper, "top-p").at(Sampling, "Top-p", "p raises it by 0.05, P lowers it."),
        row("sampling.max", "m M", ch('m'), PG | AR, 0, "", "m M max new tokens: twice / half as many (chat: the reply cap, 8 more / fewer)").back(ch('M')).setting(key::MAX_TOKENS).value(v_max).strip(Ctl::Stepper, "max").at(Sampling, "Max new tokens", "m doubles it, M halves it."),
        row("sampling.max", "m M", ch('m'), CH, 0, "", "").back(ch('M')).setting(key::CHAT_REPLY_CAP).value(v_reply).strip(Ctl::Stepper, "reply").at(Sampling, "Reply cap", "m raises it, M lowers it. The State panel has it too."),
        row("sampling.seed", "s S", ch('s'), SAMPLING, 0, "", "s S seed +1 / -1 (pins it) · z random seed every run (chat default)").back(ch('S')).setting(key::SEED).value(v_seed).strip(Ctl::Stepper, "seed").at(Sampling, "Seed", "s is the next seed, S the one before. Stepping it pins it: Random seed every run goes off.").sep(),
        row("sampling.seed_random", "z", ch('z'), PG | AR, 0, "", "").setting(key::SEED_RANDOM).value(v_seed_random).ctl(Ctl::Toggle).at(Sampling, "Random seed every run", "The seed that was drawn is shown with each run, so a run can be repeated by pinning it."),
        row("sampling.seed_random", "z", ch('z'), CH, 0, "", "").setting(key::CHAT_SEED_RANDOM).value(v_seed_random).ctl(Ctl::Toggle).at(Sampling, "Random seed every run", "The seed that was drawn is shown with each turn."),
        row("sampling.precision", "q", ch('q'), SAMPLING, 0, "", "q FP32 / N64-QAT (live in the playground: re-primes and continues)").setting(key::PRECISION).value(v_precision).strip(Ctl::Toggle, "precision").at(Sampling, "Precision", "Mid-stream, the playground re-primes and continues.").sep(),
        row(ID_TOP_K, "k", ch('k'), SAMPLING, 0, "", "k MoE top-k: native → 2 → 4 (live in the playground)").setting(key::TOP_K).value(v_top_k).strip(Ctl::Stepper, "top-k").at(Sampling, "MoE top-k", "Changing it while a run streams re-primes and continues."),
        row("sampling.pace", "n", ch('n'), SAMPLING, 0, "", "n paces the output at the model's N64 speed (n64_tps)").setting(key::PACE).value(v_pace).strip(Ctl::Toggle, "pace").at(Sampling, "Pace output at N64 speed", "The run itself is as fast as ever; only the display waits.").sep(),
        row("sampling.heat", "h", ch('h'), PG | AR, 0, "", "h colours tokens by log-prob").setting(key::HEAT).value(v_heat).strip(Ctl::Toggle, "heat").at(Sampling, "Colour tokens by log-prob", "Plain above p 0.5, then three steps down to below 0.01."),
        row("sampling.reset", "", None, SAMPLING, 0, "", "").act(Act::SamplingReset).at(Sampling, "Back to my defaults", "Puts the sampling values of this session back to what your saved settings say.").sep(),
        row("sampling.save", "", None, SAMPLING, 0, "", "").act(Act::SamplingSave).at(Sampling, "Save these as my defaults", "Writes this session's sampling values to the Sampling group of your settings file. A run without a settings file writes nothing."),
    ];
    // ---- View: the six views, the panes, what a view shows, the look
    let views: [(View, &'static str, &'static str, &'static str); 6] = [
        (View::Playground, "1", "Playground", "One model and one prompt: a completion streams into the output with the sampling values of the strip."),
        (View::Arena, "2", "Arena", "Two or more models on the same prompt and seed, side by side, and a token table that compares them."),
        (View::Chat, "3", "Chat", "Multi-turn chat with Lain at the NAVI: the agent's memory, the token protocol and the State panel."),
        (View::Eval, "4", "Eval", "The eval suite: exact cross-entropy and perplexity of every model in FP32 and N64-QAT, over the built-in prompts and your files."),
        (View::Lab, "5", "Lab", "Every operation of the registry behind one generated form, with its result and the jobs it started."),
        (View::Settings, "6", "Settings", "Every setting, by group, with where its value comes from. A change there is applied and saved at once."),
    ];
    for (i, (view, digit, name, tip)) in views.into_iter().enumerate() {
        let help = if i == 0 { "1 2 3 4 5 6 open a view: playground, arena, chat, eval suite, lab, settings (c and e also open chat and eval)" } else { "" };
        v.push(row(ID_VIEWS[i], digit, ch(digit.chars().next().unwrap_or('1')), EVERY, 0, "", help).special(Special::Go(view)).at(Menu::View, name, tip));
    }
    v.extend([
        row("view.pane.next", "Tab", code(KeyCode::Tab), EVERY, PANES, "next pane", "Tab / Shift-Tab move to the next / previous pane of the view").here().at(Menu::View, "Next pane", "Moves the keyboard to the next pane of this view. The pane that has it shows the caret before its title.").sep().rank(RANK_TAB),
        row("view.pane.previous", "Shift-Tab", Some((KeyCode::BackTab, KeyModifiers::SHIFT)), EVERY, 0, "", "").here().at(Menu::View, "Previous pane", "Moves the keyboard to the pane before this one."),
        row("arena.zoom", "Z", ch('Z'), AR, KEYS, "zoom", "").value(v_zoom).ctl(Ctl::Toggle).at(Menu::View, "Zoom the focused pane", "The focused pane fills the grid; again brings the others back. A double click on a pane does the same.").sep().rank(4),
        row("arena.table", "y", ch('y'), AR, KEYS, "pair / all slots", "").value(v_table).ctl(Ctl::Toggle).at(Menu::View, "Token table: pair or all slots", "The token table compares one pair of slots token by token, or sums up every slot.").rank(65),
        row("chat.raw", "v", ch('v'), CH, NORMAL, "raw", "chat: v raw replies with tags and control tokens").value(v_raw).ctl(Ctl::Toggle).at(Menu::View, "Raw replies", "Shows replies as the model wrote them, with their tags and control tokens.").rank(3),
        row("chat.context", "x", ch('x'), CH, NORMAL, "context", "chat: x the exact tokens of the last prompt").value(v_context).ctl(Ctl::Toggle).at(Menu::View, "Context view", "Shows the exact tokens of the last prompt, as they were fed to the model.").rank(4),
        row("view.theme", "", None, EVERY, 0, "", "").special(Special::Themes).setting(key::THEME).value(v_theme).at(Menu::View, "Theme", "Enter opens the list. Moving through it shows each theme at once; Esc puts the old one back.").sep(),
        row("view.density", "", None, EVERY, 0, "", "").special(Special::Density).setting(key::DENSITY).value(v_density).ctl(Ctl::Stepper).at(Menu::View, "Density", "Enter steps through auto, compact and roomy."),
        row("view.mouse", "F2", code(KeyCode::F(2)), EVERY, 0, "", "F2 mouse on / off (off: the terminal's own text selection works)").special(Special::Mouse).setting(key::MOUSE).value(v_mouse).ctl(Ctl::Toggle).at(Menu::View, "Mouse", "F2 turns it back on."),
        // ---- Flags
        row("flags.good", "F5", code(KeyCode::F(5)), CH, PROMPT | NORMAL, "flag good", "chat: F5 / F6 flag the last reply good / bad (g / b in key mode, or the marks under any reply)").at(Flags, "Flag good", "Marks the last reply good and appends it to the flag ledger. g in key mode and the mark under any reply do the same.").rank(6),
        row("flags.good", "F5", code(KeyCode::F(5)), PG, KEYS, "flag good", "playground: F5 / F6 (g / b, or the marks beside the output's title) flag the generation good / bad").at(Flags, "Flag good", "Marks the generation in the output good and appends it to the flag ledger.").rank(50),
        row("flags.good", "F5", code(KeyCode::F(5)), AR, KEYS, "pick winner", "arena: F5 (w, or the winner mark of a pane) the focused slot wins: one preference per other slot").at(Flags, "Flag good", "In the arena the focused slot wins: one preference is recorded against every other slot.").rank(5),
        row("flags.bad", "F6", code(KeyCode::F(6)), CH, PROMPT | NORMAL, "flag bad", "").at(Flags, "Flag bad", "Marks the last reply bad and appends it to the flag ledger. b in key mode and the mark under any reply do the same.").rank(7),
        row("flags.bad", "F6", code(KeyCode::F(6)), PG, KEYS, "flag bad", "").at(Flags, "Flag bad", "Marks the generation in the output bad and appends it to the flag ledger.").rank(51),
        row("flags.note", "F7", code(KeyCode::F(7)), CH, PROMPT | NORMAL, "flag…", "chat: F7 (f in key mode) flag dialog: reply / window / conversation, label, tags, note, rating, corrected reply, ledger").at(Flags, "Flag with a note…", "Opens the flag dialog: the reply, a window of turns or the conversation; label, tags, note, rating, a corrected reply, the ledger.").rank(8),
        row("flags.pair", "F3", code(KeyCode::F(3)), CH, 0, "", "chat: after Ctrl-Y replaced a reply, F3 records the pair (original = rejected, yours = chosen)").at(Flags, "Record the replaced reply as a pair", "After Ctrl-Y replaced a reply: records the pair, the original as rejected and yours as chosen."),
        row("flags.export", "F8", code(KeyCode::F(8)), EVERY, 0, "", "F8 exports the flag ledger to <ledger>/export: SimPO pairs, rejected, weighted / plain SFT, sessions").at(Flags, "Export training files", "Writes the training files of the flag ledger to <ledger>/export: preference pairs, rejected replies, weighted and plain SFT, sessions.").sep(),
        row("flags.ledger", "", None, EVERY, 0, "", "").act(Act::LabOp("flags_list")).at(Flags, "Browse the ledger…", "Opens the Lab on this operation."),
        // ---- Tools
        row(ID_MEMORY, "Ctrl-G", ctl('g'), EVERY, 0, "", "Ctrl-G (or a click on the memory readout): the memory guard until exit, default → off → enforce").value(v_guard).ctl(Ctl::Toggle).at(Tools, "Memory guard until exit", "What a load, session or job that does not fit in free memory meets until this app exits: default follows Settings, Memory guard; off checks nothing; enforce refuses. A click on the memory readout steps it too."),
        row("tools.resources", "", None, EVERY, 0, "", "").act(Act::LabOp("resources")).at(Tools, "Resources…", "Opens the Lab on this operation."),
        row("tools.groups", "", None, EVERY, 0, "", "").special(Special::Groups).at(Tools, "", "Opens the Lab on the operations of this group").sep(),
        // ---- Help
        row("help.explain", "?", ch('?'), EVERY, ANY & !(TEXT | MENUBAR | KEYREF), "explain", "? explains what has the focus (F9 from anywhere, also while typing); ? again opens this key reference").act(Act::Explain).at(Help, "Explain this", "Says what the focused thing is, its value, its range and its keys. F9 does the same while typing, where ? is a character. Pressed again: all keys.").rank(RANK_EXPLAIN),
        row("help.keys", "? ?", None, EVERY, 0, "", "").special(Special::Keys).at(Help, "All keys", "Every key, those of the current view first. ↑ ↓ PgUp PgDn Home End scroll it; Esc or ? closes it."),
        row("help.about", "", None, EVERY, 0, "", "").act(Act::About).at(Help, "About tachibana", "The version, the models root and where it came from, the settings file, and how many operations the registry has.").sep(),
        row("help.quit", "Ctrl-C", ctl('c'), EVERY, 0, "", "Ctrl-C quits").act(Act::Quit).at(Help, "Quit", "Stops what is running and leaves.").sep(),
        // ---- keys of single panes that are in no menu
        // chat: key mode, the State panel, the palette
        row("", "Home", code(KeyCode::Home), CH, NORMAL, "top", ""),
        row("", "End", code(KeyCode::End), CH, NORMAL, "latest", ""),
        row("", "Esc", code(KeyCode::Esc), CH, NORMAL, "stop / back", ""),
        row("", "↑↓", None, ALL, SIDE, "select", "").rank(0),
        row("", "←", code(KeyCode::Left), ALL, SIDE, "less", "").rank(1),
        row("", "→", code(KeyCode::Right), ALL, SIDE, "more", "").rank(2),
        row("", "Enter", code(KeyCode::Enter), ALL, SIDE, "edit / toggle", "").rank(3),
        row("", "a", ch('a'), ALL, SIDE, "add memory", "State panel: a adds a memory (kind:key=value) · d deletes · p pins").rank(4),
        row("", "d", ch('d'), ALL, SIDE, "delete", ""),
        row("", "p", ch('p'), ALL, SIDE, "pin", ""),
        row("", "s", ch('s'), ALL, SIDE, "session to top", "State panel: s moves the session section to the top and back"),
        row("", "Enter", code(KeyCode::Enter), ALL, EDIT, "save", ""),
        row("", "Esc", code(KeyCode::Esc), ALL, EDIT, "cancel", ""),
        row("", "↑↓", None, ALL, PALETTE, "select", ""),
        row("", "Enter", code(KeyCode::Enter), ALL, PALETTE, "insert", ""),
        row("", "Esc", code(KeyCode::Esc), ALL, PALETTE, "close", ""),
        // text boxes
        row("", "Enter", code(KeyCode::Enter), PG | AR, PROMPT, "run", "").rank(0),
        row("", "Esc", code(KeyCode::Esc), PG | AR, PROMPT, "done", "").rank(1),
        row("", "Ctrl-U", ctl('u'), PG | AR, PROMPT, "clear", "text boxes: Ctrl-U clear · Ctrl-W delete word · Ctrl-A / Ctrl-E ends"),
        row("", "Ctrl-W", ctl('w'), PG | AR, PROMPT, "delete word", ""),
        row("", "Enter", code(KeyCode::Enter), EV, PATH, "add file", ""),
        row("", "Esc", code(KeyCode::Esc), EV, PATH, "cancel", ""),
        // playground / arena / eval: key mode
        row("", "Esc", code(KeyCode::Esc), PG | AR, KEYS, "stop", "Esc stops the running job; otherwise back to the playground").rank(90),
        row("", "Esc", code(KeyCode::Esc), EV, KEYS, "stop / back", "").rank(90),
        row("playground.output", "PgUp PgDn", None, PG, 0, "", "").named("Output", "What the model wrote for the prompt, after the prompt itself. PgUp and PgDn scroll it, Home goes to its top and End back to the latest. Once a run has finished, + good and - bad on its title row flag it."),
        row("", "Home", code(KeyCode::Home), PG | AR, KEYS, "top", "PgUp PgDn scroll the output · Home / End jump to the top / the latest").rank(91),
        row("", "End", code(KeyCode::End), PG | AR, KEYS, "latest", "").rank(92),
        row("", "c", ch('c'), PG | AR, 0, "", ""),
        row("", "e", ch('e'), PG | AR, 0, "", ""),
        // the strip, in every view
        row("", "← →", None, EVERY, STRIP, "control", "strip: ← → pick a control · ↑ ↓ or + - change it · Enter flips a toggle or presses a button").rank(0),
        row("", "↑↓", None, EVERY, STRIP, "change", "").rank(1),
        row("", "Enter", code(KeyCode::Enter), EVERY, STRIP, "press", "").rank(2),
        // settings: the groups, the list, the edit box
        row("", "↑↓", None, ST, NORMAL, "group", "settings: in the groups, typing filters the settings by name").rank(0),
        row("", "a-z", None, ST, NORMAL, "filter", "").rank(1),
        row("", "↑↓", None, ST, SETTINGS, "setting", "").rank(0),
        row("", "← →", None, ST, SETTINGS, "change", "").rank(1),
        row("", "Enter", code(KeyCode::Enter), ST, SETTINGS, "edit", "").rank(2),
        row("", "Enter", code(KeyCode::Enter), ST, SETEDIT, "save", ""),
        row("", "Esc", code(KeyCode::Esc), ST, SETEDIT, "cancel", ""),
        // lab: the op browser (typing filters), the form, the result, the jobs
        row("", "a-z", None, LB, NORMAL, "filter", "lab: 5 opens it · in the op browser typing filters the ops (Backspace, Esc clears), ↑ ↓ select, Enter goes to the form").rank(0),
        row("", "↑↓", None, LB, NORMAL, "op", "").rank(1),
        row("", "Enter", code(KeyCode::Enter), LB, NORMAL, "form", "").rank(2),
        row("", "↑↓", None, LB, LFORM, "field", "lab form: Enter edits / toggles / cycles / picks models / folds a group · + adds a list item · Del unsets (or removes the item)").rank(0),
        row("", "Enter", code(KeyCode::Enter), LB, LFORM, "edit", "").rank(1),
        row("", "←", code(KeyCode::Left), LB, LFORM, "previous", "").rank(43),
        row("", "+", ch('+'), LB, LFORM, "add item", "").rank(41),
        row("", "Del", code(KeyCode::Delete), LB, LFORM, "unset", "").rank(42),
        row("", "↑↓←→", None, LB, LRESULT, "cursor", "lab result: arrows move the cursor · [ ] switch sections · o sorts by the next column (bars: by size; scatter: colouring), O reverses · Enter opens a head / a tree node / re-queries from a row · Backspace returns · x closes the result").rank(0),
        row("", "[", ch('['), LB, LRESULT, "prev section", "").rank(1),
        row("", "]", ch(']'), LB, LRESULT, "next section", "").rank(2),
        row("", "o", ch('o'), LB, LRESULT, "sort", "").rank(4),
        row("", "O", ch('O'), LB, LRESULT, "reverse", "").rank(5),
        row("", "Enter", code(KeyCode::Enter), LB, LRESULT, "open", "").rank(6),
        row("", "x", ch('x'), LB, LRESULT, "close result", "").rank(7),
        row("", "↑↓", None, LB, LJOBS, "job", "lab jobs: Enter opens a finished job's result (from its out_dir when it wrote one) · c cancels a queued or running job").rank(0),
        row("", "Enter", code(KeyCode::Enter), LB, LJOBS, "open result", "").rank(1),
        row("", "c", ch('c'), LB, LJOBS, "cancel", "").rank(2),
        row("", "Enter", code(KeyCode::Enter), LB, LEDIT, "save", "").rank(0),
        row("", "Tab", code(KeyCode::Tab), LB, LEDIT, "complete path", "lab text box: Tab completes a path (a path field, a form file, a result file) from the file system").rank(1),
        row("", "Esc", code(KeyCode::Esc), LB, LEDIT, "cancel", "").rank(2),
        row("", "↓", code(KeyCode::Down), LB, LEDIT, "browse", "").rank(3),
        // an open menu, the key reference
        row("", "← →", None, EVERY, MENUBAR, "menu", "menus: ← → the menu before / after · ↑ ↓ the entry · Enter chooses · + - step a value and keep the menu open · a letter jumps to the next entry that starts with it · Esc closes").rank(0),
        row("", "↑↓", None, EVERY, MENUBAR, "entry", "").rank(1),
        row("", "Enter", code(KeyCode::Enter), EVERY, MENUBAR, "choose", "").rank(2),
        row("", "+ -", None, EVERY, MENUBAR, "step", "").rank(3),
        row("", "Esc", code(KeyCode::Esc), EVERY, MENUBAR, "close", "").rank(4),
        row("", "↑↓", None, EVERY, KEYREF, "scroll", "").rank(0),
        row("", "PgUp PgDn", None, EVERY, KEYREF, "page", "").rank(1),
        row("", "Home", code(KeyCode::Home), EVERY, KEYREF, "top", "").rank(2),
        row("", "End", code(KeyCode::End), EVERY, KEYREF, "end", "").rank(3),
        row("", "Esc", code(KeyCode::Esc), EVERY, KEYREF, "close", "").rank(4),
        row("", "?", ch('?'), EVERY, KEYREF, "close", "").rank(RANK_EXPLAIN),
        // ---- what has no key
        row("", "", None, EVERY, 0, "", "memory: a load or job the guard refuses opens a dialog: 1 this run · 2 this session (this view) · 3 until exit · Esc cancel"),
        row("", "mouse", None, EVERY, 0, "", "mouse: click a menu, a tab, a model, the run button, a control of the strip, a key of the status row, a text box, a pane"),
        row("", "", None, EVERY, 0, "", "controls: left click = more / toggle, right click = less; the wheel steps a number"),
        row("", "", None, EVERY, 0, "", "the wheel scrolls what is under the pointer; a scrollbar drags"),
        row("", "", None, EVERY, 0, "", "rest the pointer on anything and a balloon says what it is, its value, its range and its keys"),
        row("", "", None, ALL, 0, "", "State panel: a click selects, a click again edits / toggles / folds, a right click = less"),
        row("", "", None, ALL, 0, "", "a double click on a model runs it, on a pane zooms it · a click outside a popup closes it"),
        // ---- the two hints that always stay: the menus, and explain (F9 where ? is a character)
        row("", "F1", code(KeyCode::F(1)), EVERY, ANY, "menus", "F1 (or F10) opens the menu bar on the view's own menu; below 78 columns the menus are behind one Menu button").rank(RANK_MENUS),
        row("", "F9", code(KeyCode::F(9)), EVERY, TEXT, "explain", "").rank(RANK_EXPLAIN),
    ]);
    v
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
    /// The settings in force (`App::settings`). `tip_text`, the About box and the tests
    /// read the settings through here and nowhere else.
    pub(super) fn with_settings<R>(&self, read: impl FnOnce(&Settings) -> R) -> R {
        read(&self.settings)
    }

    /// Changes the settings in force, for a test of what `with_settings` then reads.
    #[cfg(test)]
    pub(super) fn change_settings<R>(&mut self, change: impl FnOnce(&mut Settings) -> R) -> R {
        let r = change(&mut self.settings);
        // the ops context keeps its own copy: the two stay equal
        self.ctx.set_settings(self.settings.clone());
        r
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
                out.push(Hint { keys: a.keys, label: a.hint.to_string(), key: a.key, closes: a.rank == RANK_TAB });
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

    /// The entries of one menu of the bar (`menu::MENUS`), in table order.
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
                tip: t.theme().about.to_string(),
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
    pub fn strip_items(&self, width: u16) -> Vec<StripItem> {
        let vb = view_bit(self.view);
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
                items.push(StripItem::right(STRIP_PANEL, Role::Faint));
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
                let mut items = vec![StripItem { id: "", name: "files".to_string(), value: if names.is_empty() { "none".to_string() } else { names.join(", ") }, role: Role::Text, kind: StripKind::Text, tip: if full.is_empty() { None } else { Some(Tip::Text(full.join("\n"))) } }];
                items.extend(buttons(true));
                if let Some((md, _)) = &self.eval.report {
                    let name = md.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
                    // the report is two files of one name: the page and its numbers
                    items.push(StripItem::right(format!("report {name}  + .json"), Role::Muted).tip(Tip::Text(md.display().to_string())));
                }
                items
            }
            View::Lab => {
                let mut items = buttons(true);
                items.push(StripItem::right(STRIP_LAB, Role::Faint));
                items
            }
            View::Settings => {
                let ui = &self.settings_ui;
                let profile = if ui.profile_name.is_empty() { "default" } else { ui.profile_name.as_str() };
                let mut items = vec![StripItem { id: "", name: "profile".to_string(), value: profile.to_string(), role: Role::Text, kind: StripKind::Text, tip: Some(Tip::Setting(key::PROFILE)) }];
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
        let plain = a.key.map(|(_, mods)| mods == NONE).unwrap_or(false);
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
