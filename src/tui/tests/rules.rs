//! The two rules that hold for every view at once: every drawn cell holds one character
//! that is one cell wide (the layout counts cells), and no state is shown by colour alone.
//!
//! Both collect everything and fail once, so one run is the whole list. They run on the
//! hermetic root (`tests/fixtures/root_tiny`) with made-up output, so what they see is the
//! TUI's own text and never a model's. A screen that is added to the TUI is added to
//! `scenes()`.

use super::support::*;
use crate::tui::glyph;
use crate::tui::theme::Depth;
use ratatui::buffer::Buffer;
use ratatui::style::{Color, Modifier};
use std::collections::BTreeMap;

/// The four sizes every view is held to.
const SIZES: [(u16, u16); 4] = [(70, 18), (80, 24), (120, 36), (200, 50)];

fn frame(a: &mut App, w: u16, h: u16) -> Buffer {
    let mut t = Terminal::new(TestBackend::new(w, h)).unwrap();
    t.draw(|f| ui::draw(f, a)).unwrap();
    t.backend().buffer().clone()
}

/// The app on the hermetic root, in a view.
fn in_view(v: View) -> App {
    let (_probe, mut a) = lab_app(64 * GIB);
    a.switch_view(v);
    assert_eq!(a.view, v);
    a
}

/// Output as a run leaves it, without a model: words, a newline, a tab, log-probs that
/// reach every heat step, and the mark of a live retune as `App::live_retune` writes it.
fn fake_output(a: &mut App, pane: usize) {
    let p = &mut a.panes[pane];
    p.active = true;
    p.title = "tiny-moe".into();
    p.sub = "N64-QAT".into();
    p.model_id = "tiny-moe".into();
    p.prefix = vec![("The Wired is".into(), false)];
    p.done = Some(StopReason::MaxTokens);
    p.mac_tps = 968.0;
    p.n64_tps = Some(42.1);
    p.prime = Some((9, 0.009, 0));
    for n in 0..40u32 {
        let text = match n % 5 {
            0 => " not",
            1 => " merely",
            2 => "\n",
            3 => "\ta",
            _ => " network",
        };
        let stat = TokenStat { id: n, logprob: -((n % 7) as f32), entropy: 1.5, rank: n % 3 };
        p.toks.push(Tok { text: text.into(), stat, special: false, marker: false });
    }
    // the mark a live change of precision or top-k leaves in the stream
    p.toks.push(Tok { text: "[k=2]".into(), stat: TokenStat::default(), special: true, marker: true });
}

fn fake_eval(a: &mut App) {
    a.eval.results = vec![
        fake_result("tiny-dense", "FP32", 6.4, 3.1, 28.7),
        fake_result("tiny-dense", "N64-QAT", 5.2, 3.1, 28.7),
        fake_result("tiny-moe", "FP32", 6.9, 3.1, 42.1),
        fake_result("tiny-moe", "N64-QAT", 5.0, 3.1, 42.1),
    ];
    a.eval.total = 4;
    a.eval.done = 4;
    a.eval.label = "done".into();
}

fn chat_turn(a: &mut App) {
    let tok = a.tok.clone();
    a.chat.conv.scripted_turn(&tok, "hello lain, are you there?", "<mood:blush>hello. I am here.<mem:like:n64=likes N64>").unwrap();
}

/// Every screen the TUI can show without running a model: each view idle and with content,
/// each popup. A screen that is added to the TUI is added here.
fn scenes() -> Vec<(&'static str, App)> {
    let mut v: Vec<(&'static str, App)> = Vec::new();
    for (name, view) in [("playground", View::Playground), ("arena", View::Arena), ("chat", View::Chat), ("eval", View::Eval), ("lab", View::Lab), ("settings", View::Settings)] {
        v.push((name, in_view(view)));
    }
    let mut a = in_view(View::Playground);
    fake_output(&mut a, 0);
    a.heat = true;
    v.push(("playground, output with heat", a));
    let mut a = in_view(View::Playground);
    a.press(KeyCode::Char('i'), KeyModifiers::NONE, Focus::Normal);
    a.input.set("one line\nand a second\twith a tab");
    v.push(("playground, prompt being edited", a));
    let mut a = in_view(View::Playground);
    key(&mut a, KeyCode::F(1));
    v.push(("menu", a));
    let mut a = in_view(View::Playground);
    key(&mut a, KeyCode::Char('?'));
    v.push(("key help", a));
    let mut a = in_view(View::Playground);
    key(&mut a, KeyCode::Char(' '));
    v.push(("model actions", a));
    let mut a = in_view(View::Playground);
    a.config_view = Some((a.sel, 0));
    v.push(("model config", a));

    let mut a = in_view(View::Arena);
    fake_output(&mut a, 0);
    fake_output(&mut a, 1);
    a.arena_run = a.arena.len().min(2);
    // (no run of the core stands behind made-up output: its comparison is figured from it)
    a.arena_ui.test_compare = Some(fake_compare);
    v.push(("arena, two outputs and the pair table", a));
    let mut a = in_view(View::Arena);
    fake_output(&mut a, 0);
    fake_output(&mut a, 1);
    a.arena_run = a.arena.len().min(2);
    // (no run of the core stands behind made-up output: its comparison is figured from it)
    a.arena_ui.test_compare = Some(fake_compare);
    a.arena_nway = Some(true);
    v.push(("arena, all-slots table", a));
    let mut a = in_view(View::Arena);
    a.mem_limit = 1;
    key(&mut a, KeyCode::Enter);
    assert!(a.mem_warn.is_some(), "the memory dialog is up");
    v.push(("memory dialog", a));

    let mut a = in_view(View::Chat);
    chat_turn(&mut a);
    v.push(("chat, one exchange", a));
    let mut a = in_view(View::Chat);
    chat_turn(&mut a);
    a.press(KeyCode::Char('t'), KeyModifiers::CONTROL, Focus::Prompt);
    v.push(("chat, token palette", a));
    let mut a = in_view(View::Chat);
    chat_turn(&mut a);
    a.press(KeyCode::F(7), KeyModifiers::NONE, Focus::Prompt);
    v.push(("chat, flag dialog", a));
    // the State panel with the keyboard: a column from 100 columns, a popup below
    let mut a = in_view(View::Chat);
    chat_turn(&mut a);
    a.set_focus(Focus::Side);
    v.push(("chat, State panel", a));

    let mut a = in_view(View::Eval);
    fake_eval(&mut a);
    v.push(("eval, results", a));
    let mut a = in_view(View::Eval);
    fake_eval(&mut a);
    a.eval_sort = Some((EvalCol::Ce, true));
    a.eval.sel = 2;
    v.push(("eval, sorted", a));

    let mut a = in_view(View::Lab);
    lab_goto(&mut a, "generate");
    key(&mut a, KeyCode::Enter);
    v.push(("lab, form", a));
    let mut a = in_view(View::Lab);
    lab_goto(&mut a, "models");
    ctrl(&mut a, 'r');
    lab_wait(&mut a, "models", |a| a.lab.result.is_some());
    v.push(("lab, result", a));
    let mut a = in_view(View::Lab);
    lab_goto(&mut a, "generate");
    key(&mut a, KeyCode::Enter);
    a.lab.form_sel = a.lab.form.rows().iter().position(|r| a.lab.form.name(&r.path) == "model").expect("generate has a model field");
    key(&mut a, KeyCode::Enter);
    assert!(a.lab.picker.is_some(), "the model picker is up");
    v.push(("lab, model picker", a));
    let mut a = in_view(View::Lab);
    lab_goto(&mut a, "flags_list");
    a.focus = Focus::LabForm;
    a.lab.form_sel = a.lab.form.rows().iter().position(|r| a.lab.form.name(&r.path) == "ledger").expect("flags_list has a ledger field");
    key(&mut a, KeyCode::Char('b'));
    assert!(a.lab.browser.is_some(), "the directory browser is up");
    v.push(("lab, directory browser", a));

    let mut a = in_view(View::Settings);
    key(&mut a, KeyCode::Tab);
    assert_eq!(a.focus, Focus::Settings);
    v.push(("settings, the list", a));
    let mut a = in_view(View::Settings);
    key(&mut a, KeyCode::Tab);
    key(&mut a, KeyCode::Enter);
    assert_eq!(a.focus, Focus::SettingsEdit, "Enter on a number opens its edit box");
    v.push(("settings, a value being edited", a));
    v
}

fn name_of(c: char) -> String {
    format!("{c} U+{:04X}", c as u32)
}

/// Every cell of every screen at the four sizes holds exactly one character that is one
/// cell wide, and so does every character of the action table (hints, menu entries, key
/// help) and of every result renderer of the lab. The layout counts cells: a wide character,
/// a combining mark or a zero-width character would shift or overdraw its neighbours. Which
/// characters are drawn is not restricted beyond that.
#[test]
fn every_drawn_cell_is_one_cell_wide() {
    // character -> (cells, the screens it is on)
    let mut found: BTreeMap<char, (usize, Vec<String>)> = BTreeMap::new();
    let mut note = |c: char, n: usize, at: &str| {
        let e = found.entry(c).or_default();
        e.0 += n;
        if !e.1.iter().any(|s| s == at) {
            e.1.push(at.to_string());
        }
    };
    for (name, mut a) in scenes() {
        for (w, h) in SIZES {
            for (c, n) in glyph::not_one_cell_in(&frame(&mut a, w, h)) {
                note(c, n, name);
            }
        }
    }
    let (_probe, mut a) = lab_app(64 * GIB);
    for row in &a.keymap {
        for c in glyph::not_one_cell(&format!("{} {} {} {}", row.keys, row.hint, row.label, row.help)) {
            note(c, 0, "the action table");
        }
    }
    // the lab's renderers (heatmaps, bars, the braille scatter, token strips, the tree): one
    // fixture result per schema, every section of it
    let dir = lab_tmp("rules");
    for (schema, value, args) in lab_fixtures(&a, &dir) {
        a.lab_show(schema.clone(), value, Some(args));
        a.focus = Focus::LabResult;
        for i in 0..a.lab.result.as_ref().unwrap().sections.len() {
            a.lab.result.as_mut().unwrap().set_tab(i);
            for (w, h) in [(80u16, 24u16), (200, 50)] {
                for (c, n) in glyph::not_one_cell_in(&frame(&mut a, w, h)) {
                    note(c, n, &format!("lab, result of {schema}"));
                }
            }
        }
    }
    let _ = std::fs::remove_dir_all(&dir);
    let report: Vec<String> = found.iter().map(|(c, (n, at))| format!("  {}: {n} cells; {}", name_of(*c), at.join("; "))).collect();
    assert!(report.is_empty(), "characters that do not fill exactly one cell:\n{}", report.join("\n"));
}

/// A frame as it is without colour: what each cell shows and its attributes.
fn plain(buf: &Buffer, rows: std::ops::Range<u16>) -> Vec<(String, Modifier)> {
    let mut v = Vec::new();
    for y in rows {
        for x in 0..buf.area.width {
            let c = &buf[(x, y)];
            v.push((c.symbol().to_string(), c.modifier));
        }
    }
    v
}

fn text_of(buf: &Buffer) -> String {
    let mut s = String::new();
    for y in 0..buf.area.height {
        for x in 0..buf.area.width {
            s.push_str(buf[(x, y)].symbol());
        }
        s.push('\n');
    }
    s
}

const NW: u16 = 120;
const NH: u16 = 36;

/// The app drawn without colour (`NO_COLOR`).
fn mono(a: &mut App) -> Buffer {
    a.depth = Depth::None;
    frame(a, NW, NH)
}

/// Whether two frames differ above the status line, colour aside. The last row is left out
/// because it names the keys of the focused pane: words that follow the focus do not make
/// the focus visible where it is.
fn differ(a: &Buffer, b: &Buffer) -> bool {
    plain(a, 0..NH - 1) != plain(b, 0..NH - 1)
}

/// With colour stripped (`NO_COLOR`), every view still shows which pane has the focus,
/// which row or entry is selected, and which precision is in force: nothing is told by
/// colour alone, and nothing is drawn in a colour at all.
#[test]
fn no_state_is_shown_by_colour_alone() {
    let mut report: Vec<String> = Vec::new();
    let views = [("playground", View::Playground), ("arena", View::Arena), ("chat", View::Chat), ("eval", View::Eval), ("lab", View::Lab), ("settings", View::Settings)];
    assert_eq!(views.map(|(_, v)| v), View::ALL);

    // 1. without colour no cell carries one: every colour on screen comes from a theme role
    for (name, mut a) in scenes() {
        let buf = mono(&mut a);
        let coloured = buf.content.iter().filter(|c| c.fg != Color::Reset || c.bg != Color::Reset).count();
        if coloured > 0 {
            report.push(format!("  colour: {name}: {coloured} of {} cells are coloured although the depth is none", buf.content.len()));
        }
    }

    // 2. focus: Tab walks the panes of a view, and every step shows without colour
    for (name, view) in views {
        let mut a = in_view(view);
        if view == View::Eval {
            fake_eval(&mut a);
        }
        let mut seen = vec![a.focus];
        let mut before = mono(&mut a);
        for _ in 0..8 {
            let from = a.focus;
            key(&mut a, KeyCode::Tab);
            if a.view != view {
                report.push(format!("  focus: {name}: Tab leaves the view (to {:?}) instead of moving to the next pane", a.view));
                break;
            }
            let after = mono(&mut a);
            if a.focus != from && !differ(&before, &after) {
                report.push(format!("  focus: {name}: {from:?} and {:?} look the same without colour", a.focus));
            }
            before = after;
            if seen.contains(&a.focus) {
                break;
            }
            seen.push(a.focus);
        }
        if a.view == view && seen.len() < 2 {
            report.push(format!("  focus: {name}: Tab does not move the focus (it stays {:?})", a.focus));
        }
    }

    // 3. selection: one step of the cursor shows without colour, in every list and popup
    type Open = fn(&mut App);
    let lists: [(&str, View, Open); 9] = [
        ("the model list", View::Playground, |_| {}),
        ("the menu", View::Playground, |a| key(a, KeyCode::F(1))),
        ("the model actions", View::Playground, |a| key(a, KeyCode::Char(' '))),
        ("the memory dialog", View::Arena, |a| {
            a.mem_limit = 1;
            key(a, KeyCode::Enter);
        }),
        ("the token palette", View::Chat, |a| a.press(KeyCode::Char('t'), KeyModifiers::CONTROL, Focus::Prompt)),
        ("the flag dialog", View::Chat, |a| {
            chat_turn(a);
            a.press(KeyCode::F(7), KeyModifiers::NONE, Focus::Prompt);
        }),
        ("the eval table", View::Eval, fake_eval),
        ("the op list", View::Lab, |_| {}),
        ("the settings list", View::Settings, |_| {}),
    ];
    for (name, view, open) in lists {
        let mut a = in_view(view);
        open(&mut a);
        let before = mono(&mut a);
        key(&mut a, KeyCode::Down);
        let after = mono(&mut a);
        if !differ(&before, &after) {
            report.push(format!("  selection: {name}: moving the cursor one row down changes nothing without colour"));
        }
    }

    // 4. FP32 / N64: the precision in force is a word on screen
    for (name, view) in [("playground", View::Playground), ("arena", View::Arena), ("chat", View::Chat)] {
        let mut a = in_view(view);
        a.qat = true;
        let n64 = mono(&mut a);
        a.qat = false;
        let fp32 = mono(&mut a);
        if !text_of(&n64).contains("N64-QAT") {
            report.push(format!("  precision: {name}: N64-QAT is in force and the word is not on screen"));
        }
        if !text_of(&fp32).contains("FP32") {
            report.push(format!("  precision: {name}: FP32 is in force and the word is not on screen"));
        }
    }
    let mut a = in_view(View::Eval);
    fake_eval(&mut a);
    let t = text_of(&mono(&mut a));
    if !(t.contains("FP32") && t.contains("N64-QAT")) {
        report.push("  precision: eval: a row does not name its precision in words".to_string());
    }

    assert!(report.is_empty(), "shown by colour alone, or coloured without a theme role:\n{}", report.join("\n"));
}

// ---- the TUI is a client of the bus: what its source may name --------------------------------
//
// The front end draws, keeps focus and layout, maps keys, and calls the bus. Its source is
// held to that here, as text: what it names of the library is a short list, and every place
// that still reaches past the client is written down with its reason, so that the list can
// only shrink (a listed place that is gone fails too, and so does a new one).

/// The sources of the TUI: every `.rs` file directly under `src/tui`, by name, without its
/// inline test module and without its comments. (The tests under `src/tui/tests` hold what
/// the app shows against the library on purpose; they are no part of the front end.)
fn sources() -> Vec<(String, String)> {
    let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("src/tui");
    let mut out = Vec::new();
    for f in std::fs::read_dir(&dir).expect("src/tui").flatten() {
        let path = f.path();
        if path.extension().map(|e| e != "rs").unwrap_or(true) {
            continue;
        }
        let text = std::fs::read_to_string(&path).unwrap();
        let body = match text.find("\n#[cfg(test)]\nmod tests") {
            Some(at) => &text[..at],
            None => &text,
        };
        out.push((path.file_name().unwrap().to_string_lossy().into_owned(), body.lines().map(code_of).collect::<Vec<_>>().join("\n")));
    }
    out.sort();
    assert!(out.len() >= 22, "{} sources", out.len());
    out
}

/// A line without its comment: cut at the first `//` that is not inside a string.
fn code_of(line: &str) -> &str {
    let bytes = line.as_bytes();
    let (mut in_text, mut i) = (false, 0);
    while i < bytes.len() {
        match bytes[i] {
            b'\\' if in_text => i += 1,
            b'"' => in_text = !in_text,
            b'/' if !in_text && bytes.get(i + 1) == Some(&b'/') => return &line[..i],
            _ => {}
        }
        i += 1;
    }
    line
}

/// The crate's name as a path starts with it. (Put together here, as the needles below
/// are, so that this file never holds the text it looks for.)
fn lib() -> String {
    ["tachi", "bana", "::"].concat()
}

/// The leaves of a `use` tree after its root: `a::{b, c::{self, D}}` is `a::b`, `a::c`,
/// `a::c::D`.
fn leaves(tree: &str, prefix: &str, out: &mut Vec<String>) {
    let tree = tree.trim();
    match tree.find('{') {
        Some(open) if tree.ends_with('}') => {
            let head = format!("{prefix}{}", &tree[..open]);
            let inner = &tree[open + 1..tree.len() - 1];
            let (mut depth, mut from) = (0, 0);
            for (i, c) in inner.char_indices().chain(std::iter::once((inner.len(), ','))) {
                match c {
                    '{' => depth += 1,
                    '}' => depth -= 1,
                    ',' if depth == 0 => {
                        if !inner[from..i].trim().is_empty() {
                            leaves(&inner[from..i], &head, out);
                        }
                        from = i + 1;
                    }
                    _ => {}
                }
            }
        }
        _ => {
            let leaf = format!("{prefix}{}", tree.split(" as ").next().unwrap().trim());
            out.push(leaf.trim_end_matches("::self").to_string());
        }
    }
}

/// Every path of the library a source names: the leaves of its `use` trees, the paths
/// written out in its code, and what is reached through a module it imported
/// (`ops::find_op` after `use ..::ops`).
fn named(code: &str) -> std::collections::BTreeSet<String> {
    let lib = lib();
    let is_path = |c: char| c.is_alphanumeric() || c == '_' || c == ':';
    let mut out = Vec::new();
    let mut rest = code;
    while let Some(at) = rest.find(&lib) {
        let after = &rest[at + lib.len()..];
        // a tree in braces, or a plain path
        let end = match after.find(|c: char| !is_path(c)) {
            Some(i) if after[i..].starts_with('{') => {
                let mut depth = 0;
                i + after[i..].char_indices().find(|(_, c)| {
                    depth += (*c == '{') as i32 - (*c == '}') as i32;
                    depth == 0
                }).map(|(j, _)| j + 1).unwrap_or(0)
            }
            Some(i) => i,
            None => after.len(),
        };
        leaves(after[..end].trim_end_matches(':'), "", &mut out);
        rest = &after[end..];
    }
    // through an imported module: its name, then `::`, where no path leads up to it
    let modules: Vec<String> = out.iter().filter(|p| p.rsplit("::").next().map(|last| last.chars().next().map(|c| c.is_lowercase()).unwrap_or(false)).unwrap_or(false)).cloned().collect();
    for module in modules {
        let alias = format!("{}::", module.rsplit("::").next().unwrap());
        let mut rest = code;
        let mut before = ' ';
        while let Some(at) = rest.find(&alias) {
            let lead = rest[..at].chars().next_back().unwrap_or(before);
            let after = &rest[at + alias.len()..];
            let end = after.find(|c: char| !is_path(c)).unwrap_or(after.len());
            if !(is_path(lead) || after[..end].is_empty() || after.starts_with('{')) {
                out.push(format!("{module}::{}", after[..end].trim_end_matches(':')));
            }
            before = 'x';
            rest = &after[end..];
        }
    }
    out.into_iter().collect()
}

/// The members of the operations context a source reaches for directly (`self.ctx.bus`,
/// `app.ctx.read_settings`).
fn reached(code: &str) -> std::collections::BTreeSet<String> {
    let mut out = std::collections::BTreeSet::new();
    let mut rest = code;
    while let Some(at) = rest.find(".ctx.") {
        let after = &rest[at + 5..];
        let end = after.find(|c: char| !(c.is_alphanumeric() || c == '_')).unwrap_or(after.len());
        out.insert(after[..end].to_string());
        rest = &after[end..];
    }
    out
}

/// What every source may name of the library (spec, section 8): the bus, the tables every
/// front end shares, the themes, the definitions of the settings, and the data types of
/// forms and result views. An entry ending in `::*` covers what is under it; any other is
/// that one name (`settings` alone is the module, not everything in it).
const SHARED: &[&str] = &[
    "bus",
    "bus::*",
    "ui",
    "ui::*",
    "themes",
    "themes::*",
    "ops::form::*",
    "ops::view",
    "ops::view::*",
    "settings",
    "settings::key",
    "settings::key::*",
    "settings::DEFS",
    "settings::GROUPS",
    "settings::START_KEYS",
    "settings::NOT_SAVED",
    "settings::Def",
    "settings::def",
    "settings::Choice",
    "settings::Fill",
    "settings::Fill::*",
    "settings::Group",
    "settings::IntStep",
    "settings::Kind",
    "settings::Kind::*",
    "settings::Scope",
    "settings::Source::*",
];

/// Every other name of the library in a source: (file, path, why it is still there, and
/// with it what would end it). A path ending in `::*` covers what is under it; any other
/// is that one name. The list is exact: a name that is not here fails, and so does an
/// entry whose name is gone.
const STILL_NAMED: &[(&str, &str, &str)] = &[
    // the door itself
    ("client.rs", "ops::Ctx", "the client holds the context it calls: it is the one place a call is made"),
    ("client.rs", "client::RemoteClient", "network client mode (`tachibana --connect`): remote calls and event stream go through `RemoteClient`"),
    // the shell
    ("mod.rs", "ops::Ctx", "the app is opened on a context (`Ctx::open`) and hands it to its client"),
    ("mod.rs", "client::RemoteClient", "network client mode (`run_remote`): hands the authenticated `RemoteClient` to `Client::remote`"),
    ("mod.rs", "resources::Governor", "test builds open the context on a fixed memory probe"),
    ("mod.rs", "resources::FixedProbe::*", "the same"),
    ("mod.rs", "ops::guard", "the next entry's module"),
    ("mod.rs", "ops::guard::set_warning_sink", "the terminal is the TUI's while it runs: a warning's text must not be written to stderr across it (the warning itself is the `warning` event)"),
    ("mod.rs", "settings::Settings", "what the binary loaded is handed over once (`use_settings`), and the type of the one typed read (`with_settings`)"),
    ("mod.rs", "registry", "the two entries below"),
    ("mod.rs", "registry::Entry", "the model list is the context's typed list (`ctx.entries()`), not yet the rows of `models`: the views read `Entry` fields, the chat and the config viewer its config, which the rows do not carry"),
    ("mod.rs", "registry::expand_home", "`~` in the eval files the settings name"),
    ("mod.rs", "tok::Tokenizer", "`App.tok`: the chat's context view shows token ids as text, and the blank State panel counts tokens"),
    ("mod.rs", "ops::chat_ops::apply_config", "the chat settings go into the typed configuration a conversation starts with (the function `set_config` uses)"),
    ("keymap.rs", "settings::Settings", "the type of the one typed read (`with_settings`)"),
    ("keymap.rs", "ops", "the three entries below"),
    ("keymap.rs", "ops::OPS", "the registry's table: how many ops there are (the About box), the ops of a group (the Tools menu)"),
    ("keymap.rs", "ops::find_op", "the registry's table: an op's summary is its balloon"),
    ("mouse.rs", "flag::Label::*", "a click on a flag mark names good or bad as the typed value the flag views take"),
    ("mouse.rs", "flag::Scope::*", "the same: the scope `reply`"),
    ("mouse.rs", "flag::Verdict::*", "the same"),
    // the playground, the arena, the model list
    ("playground.rs", "resources::OVERRIDE_FIELD", "the name of the argument `mem_guard`"),
    ("arena.rs", "resources::OVERRIDE_FIELD", "the name of the argument `mem_guard`"),
    ("arena.rs", "resources::human", "a byte count as words"),
    ("arena.rs", "ops", "the two entries below"),
    ("arena.rs", "ops::find_op", "the registry's table: the op a memory dialog of the lab was about, to start it again"),
    ("arena.rs", "ops::model_ops::tag", "the badge word of a model: the function `models` serves as `tag`, on the typed list"),
    ("models_panel.rs", "ops::model_ops", "the two entries below"),
    ("models_panel.rs", "ops::model_ops::tag", "the badge word: the function `models` serves as `tag`, on the typed list"),
    ("models_panel.rs", "ops::model_ops::quant_line", "the quant line: the function `models` serves as `quant_line`, on the typed list"),
    ("models_panel.rs", "registry::Entry", "the typed model list (see mod.rs)"),
    ("models_panel.rs", "registry::Support", "the same: whether a model is supported, and why not"),
    ("run_flags.rs", "flag::Label", "good or bad as a typed value (`run_flag` takes the word)"),
    // the chat
    ("chat_view.rs", "chat::Conversation", "the State panel of a conversation that has no session yet (`chat_blank`): `chat_state` answers only for a session, and opening one to draw an idle view would load a model"),
    ("chat_view.rs", "chat::History", "the same"),
    ("chat_view.rs", "agent::MAX_ENTRIES", "the same: the limits the blank panel shows"),
    ("chat_view.rs", "agent::MAX_EPISODES", "the same"),
    ("chat_view.rs", "chat::ChatConfig", "the typed configuration a conversation is to have: the shell writes the chat settings into it, the view sends what differs as `set_config`"),
    ("chat_view.rs", "chat::CardMode", "the same: a field of it"),
    ("chat_view.rs", "chat::KvMode", "the same"),
    ("chat_view.rs", "chat::StopMode", "the same"),
    ("chat_view.rs", "chat::CTX_PRESETS", "the steps of the context cap's row"),
    ("chat_view.rs", "chat::REPLY_PRESETS", "the steps of the reply cap's row"),
    ("chat_view.rs", "ops::chat_ops::apply_config", "the configuration as `set_config` takes it"),
    ("chat_view.rs", "ops::chat_ops::config_json", "the configuration as `set_config` gives it"),
    ("chat_view.rs", "config::ModelConfig", "the selected model's own length and layers, from the typed model list, for the blank panel and `beyond seq_len`"),
    ("chat_view.rs", "chat::STREAM_SINK_TOKENS", "the context view draws the prompt as fed: token ids as text"),
    ("chat_view.rs", "tok::Utf8Stream", "the same: pieces into text"),
    ("chat_view.rs", "resources", "the two entries below"),
    ("chat_view.rs", "resources::human", "a byte count as words"),
    ("chat_view.rs", "resources::OVERRIDE_FIELD", "the name of the argument `mem_guard`"),
    ("flag_view.rs", "flag", "the entries below"),
    ("flag_view.rs", "flag::default_dir", "where the ledger is by default, before the app has a client: a path (`settings_get`'s `effective` of `paths.flags` says the same)"),
    ("flag_view.rs", "flag::Label", "the words of a flag as typed values; `chat_flag` takes the words"),
    ("flag_view.rs", "flag::Scope", "the same"),
    ("flag_view.rs", "flag::Verdict", "the same"),
    ("flag_view.rs", "registry", "the entry below"),
    ("flag_view.rs", "registry::expand_home", "`~` in a ledger path typed in the dialog"),
    // the eval view
    ("eval_view.rs", "eval::VariantResult", "the row type of the results table, filled from the job's rows field by field: the library's type is not `Deserialize`"),
    ("eval_view.rs", "eval::PromptScore", "the same: a row's prompts"),
    ("eval_view.rs", "ops::run_ops::eval_best", "the rule behind the result's `best`, for the mark while rows still arrive (the result has it only at the end)"),
    ("eval_view.rs", "resources::OVERRIDE_FIELD", "the name of the argument `mem_guard`"),
    // the lab
    ("lab.rs", "ops", "the entries below"),
    ("lab.rs", "ops::OPS", "the registry's table: the list of operations"),
    ("lab.rs", "ops::OpDef", "the same: a row of it"),
    ("lab.rs", "ops::OpKind", "the same: whether an op is a job"),
    ("lab.rs", "ops::find_op", "the same: an op by its name"),
    ("lab.rs", "ops::op_schema", "the form is built from the op's own schema: `describe`'s form tree is built from the call's, which adds the door's `wait_ms` row to every job op"),
    ("lab.rs", "resources::human", "a byte count as words"),
    ("lab.rs", "registry::expand_home", "`~` in a typed path, to hold `fs_list`'s `dir` against what was typed (the op does not say whether it went to a directory above)"),
    ("lab_form.rs", "ops::OpKind", "the registry's table: whether the form's op is a job"),
    ("lab_render.rs", "ops::find_op", "the registry's table: the op a result's row asks for again"),
    // Tools, "Open in a browser": the one place a front end starts another front end
    ("web_bridge.rs", "ops::Ctx", "the web server is started on the app's own context: that is what makes the page a second window of this app, and never ends"),
    ("web_bridge.rs", "web", "the three entries below"),
    ("web_bridge.rs", "web::start", "starts the server (its threads are the server's own: the TUI starts none)"),
    ("web_bridge.rs", "web::Options", "how it is started: a free port of the loopback address, the rest as `tachibana web` has it"),
    ("web_bridge.rs", "web::Server", "the running server, which the app owns: a fresh address for one more browser, and its stop when the app leaves"),
];

/// What a source reaches for in the operations context without a call: (file, member,
/// why). Exact, as the list above. `client.rs` is the door and is not held to it.
const STILL_REACHED: &[(&str, &str, &str)] = &[
    ("mod.rs", "set_settings", "the settings the binary loaded are handed to the context once, before the first frame (`use_settings`); from then on the context holds them and the core writes the file"),
    ("mod.rs", "settings", "`apply_settings` applies from a typed copy of the context's settings (read, never written back): four rows of `settings_get` are the governor's values, not the settings' own"),
    ("mod.rs", "entries", "the typed model list, after `models` scanned (see `registry::Entry` above)"),
    ("keymap.rs", "read_settings", "`with_settings`: the one typed read of the settings (a tip's `now` and `comes from`, the About box, what `session_sync` compares with, the profile on the tab)"),
    ("keymap.rs", "update_settings", "test builds only (`change_settings`): a test changes the settings behind the app's back, as the binary does before the app exists"),
    ("settings_view.rs", "read_settings", "two things `settings_get` does not answer (`Got::of`): the settings' own rows for the four the op resolves, and how many values a new profile would start with"),
    ("settings_view.rs", "bus", "`last_seq`: which events a read of `settings_get` already covers"),
    ("playground.rs", "bus", "`last_seq`: which events a read of `run_state` already covers"),
    ("chat_view.rs", "bus", "`last_seq`: which events a read of `chat_state` already covers"),
    ("lab.rs", "bus", "`last_seq`: which events a read of `jobs` already covers"),
];

fn covered(path: &str, entry: &str) -> bool {
    match entry.strip_suffix("::*") {
        Some(head) => path == head || path.starts_with(&format!("{head}::")),
        None => path == entry,
    }
}

/// Spec 15.2, "Imports": no file of the TUI names the engine, starts a thread or opens a
/// file. The needles are the spec's; the paths are also read from the `use` trees, so a
/// grouped import cannot hide one.
#[test]
fn the_tui_names_nothing_of_the_engine_and_starts_no_thread() {
    let lib = lib();
    let needles = [format!("{lib}gen"), ["::eval::", "eval_variant"].concat(), ["::chat::", "run_turn"].concat(), ["::flag::", "flag_"].concat(), ["::mod", "el::"].concat(), ["::sam", "ple::"].concat()];
    let engine = ["gen", "model", "sample", "eval::eval_variant", "chat::run_turn"];
    let (thread, files) = (["thread::", "spawn"].concat(), ["std::", "fs"].concat());
    let mut found = Vec::new();
    for (file, code) in sources() {
        for n in &needles {
            if code.contains(n.as_str()) {
                found.push(format!("{file}: names {n}"));
            }
        }
        for path in named(&code) {
            if engine.iter().any(|e| path == *e || path.starts_with(&format!("{e}::"))) || path.starts_with("flag::flag_") {
                found.push(format!("{file}: names {path}"));
            }
        }
        // a thread is started in one place: a call that may take time (`Client::spawn`, local and remote backends)
        let spawns = code.matches(thread.as_str()).count();
        if spawns != if file == "client.rs" { 2 } else { 0 } {
            found.push(format!("{file}: {spawns} thread(s) started"));
        }
        // no file is opened, listed or written (the settings file is the binary's to load
        // and the core's to write; a directory is listed by `fs_list`)
        let fs_alone = code.match_indices("fs::").any(|(i, _)| !code[..i].chars().next_back().map(|c| c.is_alphanumeric() || c == '_').unwrap_or(false));
        if code.contains(files.as_str()) || fs_alone || code.contains("read_dir") || code.contains("File::") {
            found.push(format!("{file}: reaches the file system"));
        }
    }
    assert!(found.is_empty(), "the TUI reaches around the bus:\n{}", found.join("\n"));
}

/// The import list of the TUI, pinned: what a source names of the library is shared
/// (`SHARED`) or written down with its reason (`STILL_NAMED`), and what it reaches for in
/// the context without a call is written down too (`STILL_REACHED`). Both lists are
/// exact, so they cannot grow unseen, and an entry leaves when its reason does.
#[test]
fn the_tui_is_a_client_and_what_still_reaches_past_it_is_listed() {
    let (mut unlisted, mut seen_named, mut seen_reached) = (Vec::new(), std::collections::BTreeSet::new(), std::collections::BTreeSet::new());
    for (file, code) in sources() {
        for path in named(&code) {
            if SHARED.iter().any(|entry| covered(&path, entry)) {
                continue;
            }
            match STILL_NAMED.iter().position(|(f, entry, _)| *f == file && covered(&path, entry)) {
                Some(i) => {
                    seen_named.insert(i);
                }
                None => unlisted.push(format!("{file} names {path}")),
            }
        }
        if file == "client.rs" {
            continue;
        }
        for member in reached(&code) {
            match STILL_REACHED.iter().position(|(f, m, _)| *f == file && *m == member) {
                Some(i) => {
                    seen_reached.insert(i);
                }
                None => unlisted.push(format!("{file} reaches ctx.{member}")),
            }
        }
    }
    let gone: Vec<String> = STILL_NAMED.iter().enumerate().filter(|(i, _)| !seen_named.contains(i)).map(|(_, (f, p, _))| format!("{f} no longer names {p}")).chain(STILL_REACHED.iter().enumerate().filter(|(i, _)| !seen_reached.contains(i)).map(|(_, (f, m, _))| format!("{f} no longer reaches ctx.{m}"))).collect();
    assert!(unlisted.is_empty(), "not on the list of what the TUI may name (use the bus, or list it with its reason):\n{}", unlisted.join("\n"));
    assert!(gone.is_empty(), "listed and gone (take the entry out):\n{}", gone.join("\n"));
    assert!(STILL_NAMED.iter().chain(STILL_REACHED).all(|(_, _, why)| !why.is_empty()), "every entry says why");
}

/// The settings file has one writer, the core. No source changes or saves a `Settings`:
/// a change is `settings_set` or `settings_profile`. The settings the binary loaded are
/// handed to the context in one place, and a test helper changes them in one more.
#[test]
fn the_settings_file_has_one_writer() {
    let writes = [".save(", ".save_into(", ".save_as(", ".set_session(", ".clear_session(", ".keep_session(", ".set_state(", ".hold_state(", ".profile_create(", ".profile_set(", ".profile_rename(", ".profile_delete(", ".outrank(", ".capture_env(", "write_atomic("];
    let (mut found, mut handed, mut helper) = (Vec::new(), Vec::new(), Vec::new());
    for (file, code) in sources() {
        for w in writes {
            if code.contains(w) {
                found.push(format!("{file}: {w}"));
            }
        }
        handed.extend(std::iter::repeat(file.clone()).take(code.matches(".set_settings(").count()));
        helper.extend(std::iter::repeat(file.clone()).take(code.matches(".update_settings(").count()));
        assert!(!code.contains("pub settings: Settings") && !code.lines().any(|l| { let t = l.trim_start(); !t.starts_with("fn ") && !t.starts_with("pub fn ") && !t.starts_with("pub(") && t.contains("settings: Settings,") }), "{file} keeps a copy of the settings");
    }
    assert!(found.is_empty(), "the TUI writes settings itself:\n{}", found.join("\n"));
    assert_eq!((handed, helper), (vec!["mod.rs".to_string()], vec!["keymap.rs".to_string()]));
    let keymap = sources().into_iter().find(|(f, _)| f == "keymap.rs").unwrap().1;
    let at = keymap.find(".update_settings(").unwrap();
    assert!(keymap[..at].rfind("#[cfg(test)]").map(|t| !keymap[t..at].contains("\n    }\n")).unwrap_or(false), "`change_settings` is for tests only");
}

/// Spec 15.2, "No second table": `keymap.rs` holds no label, tip, hint, strip name or
/// menu name. They are in `ui::ACTIONS` and `ui::MENUS`, where every front end reads them.
#[test]
fn keymap_holds_no_label_tip_or_menu_string() {
    let code = sources().into_iter().find(|(f, _)| f == "keymap.rs").unwrap().1;
    // the string literals of the file
    let mut literals = std::collections::BTreeSet::new();
    let mut rest = code.as_str();
    while let Some(open) = rest.find('"') {
        let after = &rest[open + 1..];
        let mut end = 0;
        let bytes = after.as_bytes();
        while end < bytes.len() && bytes[end] != b'"' {
            end += 1 + (bytes[end] == b'\\') as usize;
        }
        literals.insert(after[..end.min(after.len())].to_string());
        rest = &after[(end + 1).min(after.len())..];
    }
    assert!(literals.len() > 40, "{} literals read from keymap.rs", literals.len());
    // (one lowercase word is left out: `seed`, `run`, `default` are also ids of the table,
    // a value's name or an effect's, which is how this file refers to a row)
    let a_text = |s: &&str| !s.is_empty() && !s.chars().all(|c| c.is_ascii_lowercase());
    let mut table = std::collections::BTreeSet::new();
    for a in tachibana::ui::ACTIONS {
        table.extend([Some(a.label), Some(a.tip), a.hint, a.help, a.strip].into_iter().flatten().filter(a_text));
    }
    table.extend(tachibana::ui::MENUS);
    assert!(table.len() > 200, "{} strings in the shared table", table.len());
    let second: Vec<&String> = literals.iter().filter(|l| table.contains(l.as_str())).collect();
    assert!(second.is_empty(), "keymap.rs holds strings of the shared action table: {second:?}");
    // and it has no table of its own: no row is written out
    for gone in ["fn default_keymap", ".named(", "fn row("] {
        assert!(!code.contains(gone), "keymap.rs: {gone}");
    }
}

/// The view's own words for a precision are the settings table's for "Precision".
#[test]
fn the_words_of_a_precision_are_the_settings_tables() {
    let d = tachibana::settings::def(tachibana::settings::key::PRECISION).unwrap();
    assert_eq!((QuantMode::N64.label().to_string(), QuantMode::FP32.label().to_string()), (d.show(&json!("n64-qat")), d.show(&json!("fp32"))));
}
