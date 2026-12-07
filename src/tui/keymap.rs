//! One table of actions. The hints line, the menu and the help overlay are all generated
//! from it, so a key cannot be listed in one place and missing or different in another.
//! A row may appear in any of the three: `hint` is its short label on the hints line (in
//! the focuses of `focus`), `menu` its entry in the F1 menu, `help` its line in the help
//! overlay. Clicking a hint or choosing a menu entry sends the row's `key` (a menu entry
//! of one lab pane sends it in that pane: `menu_focus`).

use super::mouse::{Act, MenuItem};
use super::{App, Focus, View};
use crossterm::event::{KeyCode, KeyModifiers};

pub const PG: u8 = 1;
pub const AR: u8 = 2;
pub const CH: u8 = 4;
pub const EV: u8 = 8;
/// The four interactive views (their sampling settings and prompts do not apply to the lab).
pub const ALL: u8 = PG | AR | CH | EV;
pub const LB: u8 = 16;
/// Every view, the lab included.
pub const EVERY: u8 = ALL | LB;

pub const NORMAL: u16 = 1;
pub const PROMPT: u16 = 2;
pub const PATH: u16 = 4;
pub const SIDE: u16 = 8;
pub const EDIT: u16 = 16;
pub const PALETTE: u16 = 32;
/// Lab: the argument form, the result panel, the jobs panel, a text box. (The op browser
/// is `NORMAL`.)
pub const LFORM: u16 = 64;
pub const LRESULT: u16 = 128;
pub const LJOBS: u16 = 256;
pub const LEDIT: u16 = 512;
pub const LAB_PANES: u16 = NORMAL | LFORM | LRESULT | LJOBS;
pub const ANY: u16 = 1023;

pub fn view_bit(v: View) -> u8 {
    match v {
        View::Playground => PG,
        View::Arena => AR,
        View::Chat => CH,
        View::Eval => EV,
        View::Lab => LB,
    }
}

pub fn focus_bit(f: Focus) -> u16 {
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
    }
}

/// Rows whose label or effect depends on the state.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Special {
    None,
    /// Mouse capture on / off.
    Mouse,
    Go(View),
    Quit,
}

#[derive(Debug, Clone)]
pub struct Action {
    /// The key as shown.
    pub keys: &'static str,
    /// Label on the hints line; empty: not shown there.
    pub hint: &'static str,
    /// Entry in the menu; empty: not in the menu.
    pub menu: &'static str,
    /// Line in the help overlay; empty: not listed.
    pub help: &'static str,
    /// The key a click on the hint or the menu entry sends; none for rows that stand for
    /// several keys.
    pub key: Option<(KeyCode, KeyModifiers)>,
    /// Views the row applies to (`PG | AR | CH | EV`).
    pub views: u8,
    /// Focuses in which the hint is shown.
    pub focus: u16,
    pub special: Special,
}

const NONE: KeyModifiers = KeyModifiers::NONE;
const CTRL: KeyModifiers = KeyModifiers::CONTROL;

fn row(keys: &'static str, key: Option<(KeyCode, KeyModifiers)>, views: u8, focus: u16, hint: &'static str, menu: &'static str, help: &'static str) -> Action {
    Action { keys, hint, menu, help, key, views, focus, special: Special::None }
}

fn ch(c: char) -> Option<(KeyCode, KeyModifiers)> {
    Some((KeyCode::Char(c), NONE))
}

fn ctl(c: char) -> Option<(KeyCode, KeyModifiers)> {
    Some((KeyCode::Char(c), CTRL))
}

fn code(c: KeyCode) -> Option<(KeyCode, KeyModifiers)> {
    Some((c, NONE))
}

/// The built-in table. Order is the order of the hints line and of the help overlay.
pub fn default_keymap() -> Vec<Action> {
    let mut v = vec![
        // ---- chat: message box
        row("Enter", code(KeyCode::Enter), CH, PROMPT, "send", "", "chat: send the message"),
        row("Ctrl-Y", ctl('y'), CH, PROMPT, "send as Lain", "Send as Lain (scripted reply)", "chat: send the text as Lain's reply (scripted; runs the tag protocol)"),
        row("Ctrl-R", ctl('r'), CH, PROMPT, "regenerate", "Regenerate last reply", "chat: regenerate the last reply (memory restored first)"),
        row("Ctrl-Z", ctl('z'), CH, PROMPT, "undo", "Undo last turn", "chat: undo the last turn and put its message back"),
        row("Ctrl-T", ctl('t'), CH, PROMPT, "tokens", "Token palette", "chat: palette of the 32 specials and 26 moods"),
        row("i", ch('i'), CH, NORMAL, "message", "", ""),
        row("Tab", code(KeyCode::Tab), CH, PROMPT | NORMAL, "state", "STATE sidebar", "chat: STATE sidebar (↑↓ select, ←→ adjust, Enter edit / toggle / fold)"),
        row("Esc", code(KeyCode::Esc), CH, PROMPT, "keys / stop", "", ""),
        // ---- chat: sidebar
        row("↑↓", None, ALL, SIDE, "select", "", ""),
        row("←", code(KeyCode::Left), ALL, SIDE, "less", "", ""),
        row("→", code(KeyCode::Right), ALL, SIDE, "more", "", ""),
        row("Enter", code(KeyCode::Enter), ALL, SIDE, "edit / toggle", "", ""),
        row("a", ch('a'), ALL, SIDE, "add memory", "", "chat sidebar: a add memory (kind:key=value) · d delete · p pin"),
        row("d", ch('d'), ALL, SIDE, "delete", "", ""),
        row("p", ch('p'), ALL, SIDE, "pin", "", ""),
        row("s", ch('s'), ALL, SIDE, "session to top", "", "chat sidebar: s moves the SESSION section to the top and back"),
        row("Tab", code(KeyCode::Tab), ALL, SIDE, "back to message", "", ""),
        row("Enter", code(KeyCode::Enter), ALL, EDIT, "save", "", ""),
        row("Esc", code(KeyCode::Esc), ALL, EDIT, "cancel", "", ""),
        row("↑↓", None, ALL, PALETTE, "select", "", ""),
        row("Enter", code(KeyCode::Enter), ALL, PALETTE, "insert", "", ""),
        row("Esc", code(KeyCode::Esc), ALL, PALETTE, "close", "", ""),
        // ---- chat: key mode
        row("[", ch('['), CH, NORMAL, "prev model", "Previous model", "chat: [ ] previous / next model (memory and transcript stay)"),
        row("]", ch(']'), CH, NORMAL, "next model", "Next model", ""),
        row("v", ch('v'), CH, NORMAL, "raw", "Raw reply view", "chat: raw replies with tags and control tokens"),
        row("x", ch('x'), CH, NORMAL, "context", "Context view (tokens fed)", "chat: the exact tokens of the last prompt"),
        row("Home", code(KeyCode::Home), CH, NORMAL, "top", "", ""),
        row("End", code(KeyCode::End), CH, NORMAL, "latest", "", ""),
        row("Ctrl-L", ctl('l'), CH, NORMAL, "new chat", "New conversation", "chat: new conversation (memory kept)"),
        row("Esc", code(KeyCode::Esc), CH, NORMAL, "stop / back", "", ""),
        // ---- text boxes
        row("Enter", code(KeyCode::Enter), PG | AR, PROMPT, "run", "", ""),
        row("Esc", code(KeyCode::Esc), PG | AR, PROMPT, "done", "", ""),
        row("Ctrl-U", ctl('u'), PG | AR, PROMPT, "clear", "", "text boxes: Ctrl-U clear · Ctrl-W delete word · Ctrl-A / Ctrl-E ends"),
        row("Ctrl-W", ctl('w'), PG | AR, PROMPT, "delete word", "", ""),
        row("Enter", code(KeyCode::Enter), EV, PATH, "add file", "", ""),
        row("Esc", code(KeyCode::Esc), EV, PATH, "cancel", "", ""),
        // ---- playground / arena / eval: key mode
        row("↑↓", None, PG | AR, NORMAL, "model", "", "↑ ↓ select a model (eval view: a result row)"),
        row("a", ch('a'), AR, NORMAL, "to slot A", "Highlighted model → slot A", "arena: a / b put the highlighted model in slot A / B"),
        row("b", ch('b'), AR, NORMAL, "to slot B", "Highlighted model → slot B", ""),
        row("+", ch('+'), AR, NORMAL, "add slot", "Add highlighted model as a new slot", "arena: + adds the highlighted model as a new slot · - removes the focused slot"),
        row("-", ch('-'), AR, NORMAL, "remove slot", "Remove focused slot", ""),
        row("Enter", code(KeyCode::Enter), PG, NORMAL, "run", "", "Enter runs: generate / every arena slot / send / eval suite"),
        row("Enter", code(KeyCode::Enter), AR, NORMAL, "run all", "", ""),
        row("Enter", code(KeyCode::Enter), EV, NORMAL, "run", "", ""),
        row("↑↓", None, EV, NORMAL, "result", "", ""),
        row("i", ch('i'), PG | AR, NORMAL, "prompt", "Edit prompt", "i or / edits the prompt (Enter runs, Esc leaves)"),
        row("[", ch('['), PG, NORMAL, "prev preset", "Previous built-in prompt", "[ ] cycle the built-in prompts from eval_prompts.json"),
        row("]", ch(']'), PG, NORMAL, "next preset", "Next built-in prompt", ""),
        row(",", ch(','), AR, NORMAL, "prev slot", "", "arena: , . (or ← →) focus the previous / next slot · < > move it"),
        row(".", ch('.'), AR, NORMAL, "next slot", "", ""),
        row("<", ch('<'), AR, NORMAL, "move left", "Move focused slot left", ""),
        row(">", ch('>'), AR, NORMAL, "move right", "Move focused slot right", ""),
        row("Q", ch('Q'), AR, NORMAL, "slot quant", "Focused slot: quant auto / FP32 / N64-QAT", "arena: Q / K set the focused slot's quant and MoE top-k (auto follows q / k)"),
        row("K", ch('K'), AR, NORMAL, "slot top-k", "Focused slot: MoE top-k", ""),
        row("Z", ch('Z'), AR, NORMAL, "zoom", "Zoom focused pane", "arena: Z zooms the focused pane · R makes it the reference of the pair · y pair / N-way table"),
        row("R", ch('R'), AR, NORMAL, "reference", "Focused slot is the compare reference", ""),
        row("y", ch('y'), AR, NORMAL, "pair / N-way", "Token table: pair ↔ N-way summary", ""),
        row("f", ch('f'), EV, NORMAL, "add file", "Add eval file", "eval: f add a .txt / .jsonl file · x clear files"),
        row("x", ch('x'), EV, NORMAL, "clear files", "Clear eval files", ""),
        row("o", ch('o'), EV, NORMAL, "sort", "Sort by the next column", "eval: o sorts by the next column, O reverses (or click a column header)"),
        row("O", ch('O'), EV, NORMAL, "reverse", "Reverse the sort", ""),
        row("Space", ch(' '), PG | AR | EV, NORMAL, "model menu", "Model actions (highlighted model)", "Space (or right click a model): run here / add to arena / open in chat / show config"),
        row("Tab", code(KeyCode::Tab), PG, NORMAL, "arena", "", "Tab arena ↔ playground · c chat · e eval suite · 1 2 3 4 the four views · 5 the lab"),
        row("Tab", code(KeyCode::Tab), AR, NORMAL, "playground", "", ""),
        row("c", ch('c'), PG | AR, NORMAL, "chat", "", ""),
        row("e", ch('e'), PG | AR, NORMAL, "eval", "", ""),
        row("r", ch('r'), PG, NORMAL, "rescan", "Rescan models", "r rescans <root>/models and manifest.json"),
        row("Esc", code(KeyCode::Esc), PG | AR, NORMAL, "stop", "", "Esc stops the running job; otherwise back to the playground"),
        row("Esc", code(KeyCode::Esc), EV, NORMAL, "stop / back", "", ""),
        row("Home", code(KeyCode::Home), PG | AR, NORMAL, "top", "", "PgUp PgDn scroll output · Home / End jump to the top / the latest"),
        row("End", code(KeyCode::End), PG | AR, NORMAL, "latest", "", ""),
        row("Ctrl-L", ctl('l'), PG | AR, 0, "", "Clear output", "Ctrl-L clears the output"),
        // ---- settings: menu and help; the controls strip shows them
        row("q", ch('q'), ALL, 0, "", "FP32 ↔ N64-QAT", "q FP32 ↔ N64-QAT (live in the playground: re-primes and continues)"),
        row("k", ch('k'), ALL, 0, "", "MoE top-k", "k MoE top-k: native → 2 → 4 (live in the playground)"),
        row("n", ch('n'), ALL, 0, "", "N64 speed simulation", "n N64 speed simulation: pace output at the model's n64_tps"),
        row("h", ch('h'), PG | AR, 0, "", "Logprob heat", "h colour tokens by logprob"),
        row("z", ch('z'), ALL, 0, "", "Random seed every run", "s S seed +1 / −1 (pins it) · z random seed every run (chat default)"),
        row("t T", None, ALL, 0, "", "", "t T temperature +0.1 / −0.1 (0 = greedy) · p P top-p +0.05 / −0.05"),
        row("m M", None, ALL, 0, "", "", "m M max new tokens ×2 / ÷2 (chat: reply cap)"),
        row("?", ch('?'), ALL, NORMAL, "keys", "All keys", ""),
        // ---- lab: the op browser (typing filters), the form, the result, the jobs
        row("a-z", None, LB, NORMAL, "filter", "", "lab: 5 opens it · in the op browser typing filters the ops (Backspace, Esc clears), ↑ ↓ select, Enter goes to the form"),
        row("↑↓", None, LB, NORMAL, "op", "", ""),
        row("Enter", code(KeyCode::Enter), LB, NORMAL, "form", "", ""),
        row("↑↓", None, LB, LFORM, "field", "", "lab form: Enter edits / toggles / cycles / picks models / folds a group · + adds a list item · Del unsets (or removes the item)"),
        row("Enter", code(KeyCode::Enter), LB, LFORM, "edit / toggle", "", ""),
        row("←", code(KeyCode::Left), LB, LFORM, "previous", "", ""),
        row("+", ch('+'), LB, LFORM, "add item", "", ""),
        row("Del", code(KeyCode::Delete), LB, LFORM, "unset", "", ""),
        row("Ctrl-E", ctl('e'), LB, LFORM, "raw JSON", "Selected field: form ↔ raw JSON", "lab form: Ctrl-E switches the selected field (or, on the first row, the whole form) between the generated form and raw JSON"),
        row("Ctrl-R", ctl('r'), LB, LAB_PANES, "run", "Run the selected op", "lab: Ctrl-R runs the selected op with the form's arguments (job ops go to the JOBS panel)"),
        row("Ctrl-S", ctl('s'), LB, LFORM, "save form", "Save the form…", "lab: Ctrl-S saves the form as a JSON file · Ctrl-O loads one · Ctrl-P opens a result file or a job directory"),
        row("Ctrl-O", ctl('o'), LB, LFORM, "load form", "Load a form…", ""),
        row("↑↓←→", None, LB, LRESULT, "cursor", "", "lab result: arrows move the cursor · [ ] switch sections · o sorts by the next column (bars: by size; scatter: colouring), O reverses · Enter opens a head / a tree node / re-queries from a row · Backspace returns · x closes the result"),
        row("[", ch('['), LB, LRESULT, "prev section", "", ""),
        row("]", ch(']'), LB, LRESULT, "next section", "", ""),
        row("o", ch('o'), LB, LRESULT, "sort", "", ""),
        row("O", ch('O'), LB, LRESULT, "reverse", "", ""),
        row("Enter", code(KeyCode::Enter), LB, LRESULT, "open", "", ""),
        row("x", ch('x'), LB, LRESULT, "close result", "", ""),
        row("↑↓", None, LB, LJOBS, "job", "", "lab jobs: Enter opens a finished job's result (from its out_dir when it wrote one) · c cancels a queued or running job"),
        row("Enter", code(KeyCode::Enter), LB, LJOBS, "open result", "", ""),
        row("c", ch('c'), LB, LJOBS, "cancel", "", ""),
        row("Ctrl-P", ctl('p'), LB, LRESULT | LJOBS, "open file", "Open a result file…", ""),
        row("Tab", code(KeyCode::Tab), LB, LAB_PANES, "next pane", "", "lab: Tab / Shift-Tab cycle ops → form → result → jobs"),
        row("Enter", code(KeyCode::Enter), LB, LEDIT, "save", "", ""),
        row("Tab", code(KeyCode::Tab), LB, LEDIT, "complete path", "", "lab text box: Tab completes a path (a path field, a form file, a result file) from the file system"),
        row("Esc", code(KeyCode::Esc), LB, LEDIT, "cancel", "", ""),
        row("Ctrl-G", ctl('g'), LB, 0, "", "Memory guard until exit: default → off → enforce", "Ctrl-G in the lab (or a click on MEM in the status line): the memory guard until exit, default → off → enforce"),
        row("?", ch('?'), LB, LAB_PANES, "keys", "All keys", ""),
        // ---- lab: keys of single panes, after the older rows so those keep their place on the line
        row("b", ch('b'), LB, LFORM, "browse", "Browse for a path (selected form field)", "lab form: b opens the directory browser on a path field (↓ does while a path is typed) · a list of numbers and a - b + c are typed as one line · Space folds a list"),
        row("↓", code(KeyCode::Down), LB, LEDIT, "browse", "", ""),
        row("q", ch('q'), LB, LRESULT, "FP32 ↔ N64", "Sweep: FP32 ↔ N64", "lab result: q switches a sweep between FP32 and N64 on the same scale · a adds a site to a projection's scatter (coloured by layer) · + / - add a neighbour row to a direction as a term"),
        row("a", ch('a'), LB, LRESULT, "add site", "Projection: add a site to the scatter", ""),
        // ---- flags: after everything else, so the older hints keep their place on the line
        row("F5", code(KeyCode::F(5)), CH, PROMPT | NORMAL, "flag good", "Flag last reply good", "chat: F5 / F6 flag the last reply good / bad (g / b in key mode, or click [+] [-] under any reply)"),
        row("F6", code(KeyCode::F(6)), CH, PROMPT | NORMAL, "flag bad", "Flag last reply bad", ""),
        row("F7", code(KeyCode::F(7)), CH, PROMPT | NORMAL, "flag…", "Flag… (scope, tags, note, correction)", "chat: F7 (f in key mode) flag dialog: reply / window / conversation, label, tags, note, rating, corrected reply, ledger"),
        row("F3", code(KeyCode::F(3)), CH, 0, "", "Record the replaced reply as a pair", "chat: after Ctrl-Y replaced a reply, F3 records the pair (original = rejected, yours = chosen)"),
        row("F5", code(KeyCode::F(5)), PG, NORMAL, "flag good", "Flag generation good", "playground: F5 / F6 (g / b, or [+] [-] under the output) flag the generation good / bad"),
        row("F6", code(KeyCode::F(6)), PG, NORMAL, "flag bad", "Flag generation bad", ""),
        row("F5", code(KeyCode::F(5)), AR, NORMAL, "pick winner", "Focused slot wins (records the preference)", "arena: F5 (w, or [win] under a pane) the focused slot wins: one preference per other slot"),
        row("F8", code(KeyCode::F(8)), EVERY, 0, "", "Export flags (training files)", "F8 exports the flag ledger to <ledger>/export: SimPO pairs, rejected, weighted / plain SFT, sessions"),
    ];
    for (name, view) in [("Go to Playground", View::Playground), ("Go to Arena", View::Arena), ("Go to Chat", View::Chat), ("Go to Eval suite", View::Eval), ("Go to Lab (every op)", View::Lab)] {
        v.push(Action { special: Special::Go(view), ..row("", None, EVERY, 0, "", name, "") });
    }
    v.push(row("", None, EVERY, 0, "", "", "memory: a load or job the guard refuses opens a dialog: 1 this run · 2 this session (this view) · 3 until exit · Esc cancel"));
    v.push(row("mouse", None, ALL, 0, "", "", "mouse: click tabs, models, ▶ RUN / ■ STOP, controls, hints, text boxes, panes, slot chips"));
    v.push(row("", None, ALL, 0, "", "", "controls: left click = more / toggle, right click = less; wheel steps"));
    v.push(row("", None, ALL, 0, "", "", "wheel scrolls what is under the pointer; scrollbars on the right edge drag"));
    v.push(row("", None, ALL, 0, "", "", "chat sidebar: click selects, click again edits / toggles / folds, right click = less"));
    v.push(row("", None, ALL, 0, "", "", "double-click a model to run it, a pane to zoom it · click outside a popup closes it"));
    // the last two hints always fit on the line
    v.push(row("F1", code(KeyCode::F(1)), EVERY, ANY, "menu", "", "F1 menu of the current view's actions (also the ≡ MENU button)"));
    v.push(Action { special: Special::Mouse, ..row("F2", code(KeyCode::F(2)), EVERY, ANY, "mouse", "Mouse", "F2 mouse on / off (off: the terminal's own text selection works)") });
    v.push(Action { special: Special::Quit, ..row("Ctrl-C", ctl('c'), EVERY, 0, "", "Quit", "Ctrl-C quits") });
    v
}

/// One entry of the hints line: the key as shown, what it does, and the key event a click
/// on it sends (none for entries that stand for several keys).
pub struct Hint {
    pub keys: &'static str,
    pub label: String,
    pub key: Option<(KeyCode, KeyModifiers)>,
}

impl App {
    /// The hints for the current focus and view, in table order. A click on a hint sends
    /// its key in the current focus, so the two cannot disagree.
    pub fn hints(&self) -> Vec<Hint> {
        let (vb, fb) = (view_bit(self.view), focus_bit(self.focus));
        self.keymap
            .iter()
            .filter(|a| !a.hint.is_empty() && a.views & vb != 0 && a.focus & fb != 0)
            .map(|a| Hint {
                keys: a.keys,
                label: match a.special {
                    Special::Mouse => if self.mouse_capture { "mouse off".to_string() } else { "mouse on".to_string() },
                    _ => a.hint.to_string(),
                },
                key: a.key,
            })
            .collect()
    }

    /// The actions of the current view, as the menu lists them: run / stop first, then the
    /// table's menu rows.
    pub fn menu_items(&self) -> Vec<MenuItem> {
        let vb = view_bit(self.view);
        let run = if self.busy() { ("Stop".to_string(), "Esc") } else { (capitalise(self.run_label().trim_start_matches("▶ ")), if self.view == View::Lab { "Ctrl-R" } else { "Enter" }) };
        let mut v = vec![MenuItem { label: run.0, key: run.1, act: Act::RunStop }];
        for a in self.keymap.iter().filter(|a| !a.menu.is_empty() && a.views & vb != 0) {
            let item = match a.special {
                Special::Go(view) => {
                    if view == self.view {
                        continue;
                    }
                    MenuItem { label: a.menu.to_string(), key: a.keys, act: Act::View(view) }
                }
                Special::Mouse => MenuItem { label: if self.mouse_capture { "Mouse off (terminal selection)".to_string() } else { "Mouse on".to_string() }, key: a.keys, act: Act::Mouse },
                Special::Quit => MenuItem { label: a.menu.to_string(), key: a.keys, act: Act::Quit },
                Special::None => match a.key {
                    Some((code, mods)) => MenuItem { label: a.menu.to_string(), key: a.keys, act: Act::Key(code, mods, menu_focus(a)) },
                    None => continue,
                },
            };
            v.push(item);
        }
        v
    }

    /// The help overlay's rows: (keys, description), in table order.
    pub fn help_rows(&self) -> Vec<(&'static str, &'static str)> {
        self.keymap.iter().filter(|a| !a.help.is_empty()).map(|a| (a.keys, a.help)).collect()
    }
}

/// The focus a menu entry sends its key in. A plain key of one lab pane (`b` in the form,
/// `q` and `a` in the result) is sent in that pane, since in the lab's op browser a letter
/// filters the ops; every other entry is sent in key mode, as before.
fn menu_focus(a: &Action) -> Focus {
    let plain = a.key.map(|(_, mods)| mods == NONE).unwrap_or(false);
    match a.focus {
        LFORM if a.views == LB && plain => Focus::LabForm,
        LRESULT if a.views == LB && plain => Focus::LabResult,
        LJOBS if a.views == LB && plain => Focus::LabJobs,
        _ => Focus::Normal,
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
