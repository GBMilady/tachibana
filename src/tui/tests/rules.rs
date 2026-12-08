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
    p.revealed = p.toks.len() as f64;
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
    v.push(("arena, two outputs and the pair table", a));
    let mut a = in_view(View::Arena);
    fake_output(&mut a, 0);
    fake_output(&mut a, 1);
    a.arena_run = a.arena.len().min(2);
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
