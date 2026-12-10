//! The shared parts of `widgets.rs`, drawn on a bare frame: what they draw, where, what they
//! record for the mouse, and that none of them draws outside the frame.

use super::support::*;
use crate::tui::theme::{self, fg, on, Depth, Role};
use crate::tui::widgets::{self, Choice, StripItem, TipText};
use crate::tui::mouse::Tip;
use ratatui::buffer::Buffer;
use ratatui::layout::Rect;
use ratatui::style::{Color, Modifier};
use ratatui::text::{Line, Span};
use ratatui::Frame;

fn draw(w: u16, h: u16, f: impl FnOnce(&mut Frame)) -> Buffer {
    let mut t = Terminal::new(TestBackend::new(w, h)).unwrap();
    t.draw(f).unwrap();
    t.backend().buffer().clone()
}

/// The rows of a frame as text, trailing blanks cut.
fn rows(buf: &Buffer) -> Vec<String> {
    (0..buf.area.height).map(|y| (0..buf.area.width).map(|x| buf[(x, y)].symbol()).collect::<String>().trim_end().to_string()).collect()
}

fn span(s: &str, r: Role) -> Span<'static> {
    Span::styled(s.to_string(), fg(r))
}

fn rect(x: u16, y: u16, width: u16, height: u16) -> Rect {
    Rect { x, y, width, height }
}

fn overlap(a: Rect, b: Rect) -> bool {
    a.intersection(b).area() > 0
}

/// A section title has its name two cells right of the caret column and its meta two cells
/// apart; with the focus it has the caret and the focus role, and it is bold either way.
#[test]
fn title_marks_the_focus_with_a_caret_and_never_leaves_its_column() {
    let c = theme::DEFAULT.theme();
    let buf = draw(40, 4, |f| {
        let end = widgets::title_in(f, 1, 0, 39, "Models", &[span("4", Role::Muted)], false);
        assert_eq!(end, 12, "the column after the last cell drawn");
        widgets::title_in(f, 1, 1, 39, "Models", &[span("4", Role::Muted)], true);
        // cut at its width, and at the frame
        widgets::title_in(f, 1, 2, 9, "Output", &[span("k4-MoE", Role::Text)], false);
        widgets::title_in(f, 30, 3, 20, "Token compare", &[span("in nats", Role::Muted)], true);
        widgets::title_in(f, 1, 9, 39, "below the frame", &[], true);
    });
    let r = rows(&buf);
    assert_eq!(r[0], "   Models  4");
    assert_eq!(r[1], " ▸ Models  4");
    assert_eq!(r[2], "   Output", "nothing right of column 9 of the title");
    assert_eq!(r[3], format!("{}▸ Token co", " ".repeat(30)));
    assert_eq!((buf[(3, 0)].fg, buf[(3, 1)].fg), (c.rgb(Role::Text), c.rgb(Role::Focus)));
    assert!(buf[(3, 0)].modifier.contains(Modifier::BOLD) && buf[(3, 1)].modifier.contains(Modifier::BOLD));
    assert_eq!(buf[(1, 1)].fg, c.rgb(Role::Focus));
    assert_eq!(buf[(11, 0)].fg, c.rgb(Role::Muted), "meta keeps the caller's role");
}

/// A header rule: `─ Name  meta ─── right ─`, joined to the column rules it meets; the
/// right part gives way when the name needs the room.
#[test]
fn header_is_a_rule_with_a_title_and_joins_column_rules() {
    let buf = draw(60, 5, |f| {
        widgets::header(f, 1, 0, 44, "Prompt", &[span("raw completion", Role::Muted)], &[span("no preset", Role::Faint)], false);
        widgets::header(f, 1, 1, 44, "Detail", &[], &[], true);
        // too narrow for the right part
        widgets::header(f, 1, 2, 30, "Prompt", &[span("raw completion", Role::Muted)], &[span("no preset", Role::Faint)], false);
        // between two column rules
        f.buffer_mut().set_string(4, 3, "│", fg(Role::Rule));
        f.buffer_mut().set_string(25, 3, "│", fg(Role::Rule));
        widgets::header(f, 5, 3, 20, "Jobs", &[], &[], false);
        // wider than the frame, and off it
        widgets::header(f, 50, 4, 40, "Cut", &[], &[], false);
        widgets::header(f, 0, 7, 10, "Off", &[], &[], false);
    });
    let r = rows(&buf);
    assert_eq!(r[0], format!(" ─ Prompt  raw completion {} no preset ─", "─".repeat(7)));
    assert_eq!(r[1], format!(" ▸ Detail {}", "─".repeat(35)));
    assert_eq!(r[2], format!(" ─ Prompt  raw completion {}", "─".repeat(5)));
    assert_eq!(r[3], format!("    ├─ Jobs {}┤", "─".repeat(13)));
    assert_eq!(r[4], format!("{}─ Cut ────", " ".repeat(50)));
    let c = theme::DEFAULT.theme();
    assert_eq!(buf[(1, 0)].fg, c.rgb(Role::Rule));
    assert_eq!((buf[(1, 1)].fg, buf[(3, 1)].fg), (c.rgb(Role::Focus), c.rgb(Role::Focus)));
    assert_eq!(buf[(35, 0)].fg, c.rgb(Role::Faint));
}

/// The strip: names and values on the raised surface, a `Hit::Strip` and a tip for every
/// control, arrows and a fill for the focused one, `…` where items were dropped, the right
/// part against the right edge.
#[test]
fn strip_records_every_control_and_drops_from_the_end() {
    let (_probe, mut a) = lab_app(GIB);
    let items = vec![
        StripItem::stepper("sampling.temperature", "temp", "0.7"),
        StripItem::stepper("sampling.precision", "precision", "N64-QAT").role(Role::N64),
        StripItem::toggle("sampling.pace", "pace", false),
        StripItem::button("eval.files.add", "add file"),
        StripItem::text("files eval_prompts.json", Role::Muted),
        StripItem::right("report out.md", Role::Text).tip(Tip::Text("the whole path".into())),
    ];
    let c = theme::DEFAULT.theme();
    a.regions.borrow_mut().clear();
    let buf = draw(100, 2, |f| {
        assert_eq!(widgets::strip(f, &a, rect(0, 1, 100, 1), &items), 6);
    });
    let r = rows(&buf);
    assert_eq!(r[1], format!(" temp 0.7   precision N64-QAT   pace off   add file   files eval_prompts.json{}report out.md", " ".repeat(9)));
    assert!((0..100).all(|x| buf[(x, 1)].bg == c.rgb(Role::Raised)), "the strip is a raised bar");
    assert_eq!((buf[(1, 1)].fg, buf[(6, 1)].fg, buf[(22, 1)].fg, buf[(37, 1)].fg), (c.rgb(Role::Muted), c.rgb(Role::Text), c.rgb(Role::N64), c.rgb(Role::Muted)));
    {
        let reg = a.regions.borrow();
        assert_eq!(reg.find(&Hit::Strip("sampling.temperature")), Some(rect(1, 1, 8, 1)));
        assert_eq!(reg.find(&Hit::Strip("eval.files.add")), Some(rect(43, 1, 8, 1)));
        assert_eq!(reg.hits.len(), 4, "words are not buttons");
        assert_eq!(reg.tip_at(14, 1), Some((Tip::Action("sampling.precision"), rect(12, 1, 17, 1))));
        assert_eq!(reg.tip_at(9, 1), None, "the gap between two controls belongs to neither");
        assert_eq!(reg.tip_at(90, 1).map(|t| t.0), Some(Tip::Text("the whole path".into())));
        assert_eq!(reg.tip_at(60, 1), None);
    }

    // the focused control: filled, bold, with its arrows; a toggle has none
    a.focus = Focus::Strip;
    a.strip_sel = 0;
    a.regions.borrow_mut().clear();
    let buf = draw(100, 1, |f| {
        widgets::strip(f, &a, rect(0, 0, 100, 1), &items);
    });
    assert!(rows(&buf)[0].starts_with(" temp ◂ 0.7 ▸   precision N64-QAT   pace off"), "{}", rows(&buf)[0]);
    assert!((0..14).all(|x| buf[(x, 0)].bg == c.rgb(Role::Sel)) && buf[(14, 0)].bg == c.rgb(Role::Raised));
    assert!(buf[(8, 0)].modifier.contains(Modifier::BOLD));
    assert_eq!(a.regions.borrow().find(&Hit::Strip("sampling.temperature")), Some(rect(1, 0, 12, 1)));
    a.strip_sel = 2;
    let buf = draw(100, 1, |f| {
        widgets::strip(f, &a, rect(0, 0, 100, 1), &items);
    });
    assert!(rows(&buf)[0].starts_with(" temp 0.7   precision N64-QAT   pace off   add file"), "{}", rows(&buf)[0]);
    assert_eq!(buf[(32, 0)].bg, c.rgb(Role::Sel));

    // the pointer on a stepper shows its arrows without the fill
    a.focus = Focus::Normal;
    a.hover = Some((Tip::Action("sampling.temperature"), rect(1, 0, 8, 1), Instant::now()));
    let buf = draw(100, 1, |f| {
        widgets::strip(f, &a, rect(0, 0, 100, 1), &items);
    });
    assert!(rows(&buf)[0].starts_with(" temp ◂ 0.7 ▸   precision"), "{}", rows(&buf)[0]);
    assert_eq!(buf[(1, 0)].bg, c.rgb(Role::Raised));
    a.hover = None;

    // narrow: two cells apart, items dropped from the end with a mark, the right part gone
    a.regions.borrow_mut().clear();
    let buf = draw(40, 1, |f| {
        assert_eq!(widgets::strip(f, &a, rect(0, 0, 40, 1), &items), 2);
    });
    assert_eq!(rows(&buf)[0], " temp 0.7  precision N64-QAT  …");
    assert_eq!(a.regions.borrow().hits.len(), 2);
    // no room at all, and an area off the frame
    let buf = draw(6, 1, |f| {
        assert_eq!(widgets::strip(f, &a, rect(0, 0, 6, 1), &items), 0);
        assert_eq!(widgets::strip(f, &a, rect(0, 5, 6, 1), &items), 0);
    });
    assert_eq!(rows(&buf)[0], " …");
}

fn tip() -> TipText {
    TipText {
        title: "MoE top-k".into(),
        text: vec!["How many experts the router runs for each token.".into(), "native uses the model's own count: 4 for this model.".into()],
        rows: vec![
            ("now".into(), "4 native".into()),
            ("choices".into(), "native, 2, 4".into()),
            ("key".into(), "k".into()),
            ("mouse".into(), "click next, right click back".into()),
            ("default".into(), "Settings, Sampling, MoE top-k".into()),
        ],
    }
}

/// A balloon sits below its target when there is room and above otherwise, points at it,
/// stays inside the frame and within 66 by 9, and never covers what it explains.
#[test]
fn balloon_points_at_its_target_and_never_covers_it() {
    let t = tip();
    // a control of the strip, near the bottom: the balloon goes above
    let target = rect(72, 34, 14, 1);
    let mut at = Rect::default();
    let buf = draw(120, 36, |f| at = widgets::balloon(f, target, &t));
    let r = rows(&buf);
    assert_eq!(at.bottom(), target.y, "it rests on its target");
    assert!(at.width <= 66 && at.height <= 9 && at.right() <= 120 && !overlap(at, target), "{at:?}");
    let top: String = r[at.y as usize].chars().skip(at.x as usize).collect();
    assert!(top.starts_with("┌─ MoE top-k ─") && top.ends_with('┐'), "{top}");
    let line = |i: u16| r[(at.y + i) as usize].chars().skip(at.x as usize + 2).collect::<String>();
    assert!(line(1).starts_with("How many experts the router runs for each token."));
    assert!(line(2).starts_with("native uses the model's own count: 4 for this model."));
    assert!(line(4).starts_with("now      4 native    choices  native, 2, 4"), "{}", line(4));
    assert!(line(5).starts_with("key      k           mouse    click next, right click back"), "{}", line(5));
    assert!(line(6).starts_with("default  Settings, Sampling, MoE top-k"), "{}", line(6));
    assert_eq!(buf[(74, at.bottom() - 1)].symbol(), "▾", "the pointer is over the target");
    let c = theme::DEFAULT.theme();
    assert_eq!((buf[(at.x, at.y)].fg, buf[(at.x, at.y)].bg), (c.rgb(Role::Muted), c.rgb(Role::Raised)));
    assert_eq!(buf[(at.x + 2, at.y + 1)].bg, c.rgb(Role::Raised));

    // a tab near the top: below, pointing up
    let target = rect(3, 1, 10, 1);
    let buf = draw(120, 36, |f| at = widgets::balloon(f, target, &t));
    assert_eq!(at.y, target.bottom());
    assert_eq!(buf[(5, at.y)].symbol(), "▴");
    assert!(at.x >= 1 && !overlap(at, target));
    assert!(rows(&buf)[at.y as usize].starts_with(" ┌───▴─ MoE top-k ─"), "the title makes room for the pointer: {}", rows(&buf)[at.y as usize]);

    // at the right edge it is pulled inside; in a narrow frame it wraps and keeps its rows
    for (w, h, target) in [(120u16, 36u16, rect(110, 20, 9, 1)), (70, 18, rect(60, 16, 8, 1)), (70, 18, rect(2, 3, 30, 2)), (40, 12, rect(5, 5, 5, 1))] {
        let buf = draw(w, h, |f| at = widgets::balloon(f, target, &t));
        assert!(at.width > 0 && at.right() < w && at.bottom() <= h && at.width <= 66 && at.height <= 9, "{w}x{h}: {at:?}");
        assert!(!overlap(at, target), "{w}x{h}: {at:?} covers {target:?}");
        let text = rows(&buf).join("\n");
        assert!(text.contains(" MoE top-k ") && text.contains("How many experts"), "{w}x{h}:\n{text}");
        assert_eq!(text.contains("default"), at.height == 8, "{w}x{h}: the rows come after the words\n{text}");
        assert!(crate::tui::glyph::not_one_cell_in(&buf).is_empty());
    }

    // squeezed between its target and the edge it shrinks; with no room it is not drawn
    let target = rect(2, 4, 30, 2);
    let buf = draw(70, 10, |f| at = widgets::balloon(f, target, &t));
    assert_eq!((at.y, at.height), (6, 4), "as tall as the room under its target allows");
    assert!(rows(&buf)[7].contains("How many experts") && rows(&buf)[8].contains("native uses the model"), "{:?}", rows(&buf));
    assert!(!rows(&buf).join("\n").contains("now"), "the words come first");
    let buf = draw(70, 5, |f| at = widgets::balloon(f, rect(0, 1, 70, 3), &t));
    assert_eq!(at.area(), 0);
    assert!(rows(&buf).iter().all(|l| l.is_empty()));
    let _ = draw(20, 20, |f| at = widgets::balloon(f, rect(0, 1, 5, 1), &t));
    assert_eq!(at.area(), 0, "a frame narrower than a balloon");
}

/// A dialog: a box in the middle with its title on the border, its lines, a rule, and the
/// choices with the cursor row filled; `dialog_choice` gives each choice's row. A short
/// frame cuts lines, never choices.
#[test]
fn dialog_keeps_its_choices_and_tells_where_they_are() {
    let lines: Vec<Line<'static>> = vec![
        Line::from(Span::styled("This run was not started.", on(Role::Error, Role::Raised).add_modifier(Modifier::BOLD))),
        Line::from(""),
        Line::from(Span::styled("These slots would load about 0.25 GiB of weights.", on(Role::Text, Role::Raised))),
        Line::from(Span::styled("The limit is 0.00 GiB.", on(Role::Text, Role::Raised))),
    ];
    let choices: Vec<Choice> = [("1", "Run anyway (this run)"), ("2", "Run anyway (this session: until you leave the arena)"), ("3", "Run anyway (until exit)"), ("Esc", "Cancel")]
        .iter()
        .enumerate()
        .map(|(i, (k, l))| Choice { key: k.to_string(), label: l.to_string(), on: i == 1 })
        .collect();
    let mut at = Rect::default();
    let buf = draw(120, 36, |f| at = widgets::dialog(f, f.area(), "Memory guard", &lines, &choices));
    assert_eq!(at, rect(22, 11, 76, 13), "centred, as tall as its content");
    assert_eq!(widgets::dialog_text_width(rect(0, 0, 120, 36)), 72);
    let r = rows(&buf);
    let row = |y: u16| r[y as usize].chars().skip(at.x as usize).collect::<String>();
    assert!(row(11).starts_with("┌─ Memory guard ─"));
    assert!(row(13).starts_with("│ This run was not started."));
    assert!(row(15).starts_with("│ These slots would load"));
    assert_eq!(row(18), format!("├{}┤", "─".repeat(74)));
    assert!(row(19).starts_with("│   1    Run anyway (this run)"), "{}", row(19));
    assert!(row(20).starts_with("│ ▸ 2    Run anyway (this session: until you leave the arena)"), "{}", row(20));
    assert!(row(22).starts_with("│   Esc  Cancel"), "{}", row(22));
    assert_eq!(row(23), format!("└{}┘", "─".repeat(74)));
    for i in 0..4 {
        assert_eq!(widgets::dialog_choice(at, 4, i), rect(23, 19 + i as u16, 74, 1));
    }
    assert_eq!(widgets::dialog_choice(at, 4, 4).area(), 0);
    let c = theme::DEFAULT.theme();
    assert!((23..97).all(|x| buf[(x, 20)].bg == c.rgb(Role::Sel)), "the cursor row is filled");
    assert_eq!((buf[(23, 19)].bg, buf[(24, 13)].fg), (c.rgb(Role::Raised), c.rgb(Role::Error)));
    assert!(buf[(31, 20)].modifier.contains(Modifier::BOLD) && !buf[(31, 19)].modifier.contains(Modifier::BOLD));

    // 80x24 holds all of it; a frame too short cuts lines and keeps the four choices
    let buf = draw(80, 24, |f| at = widgets::dialog(f, f.area(), "Memory guard", &lines, &choices));
    assert_eq!((at.width, at.height), (76, 13));
    assert!(rows(&buf).join("\n").contains("Esc  Cancel"));
    let buf = draw(70, 12, |f| at = widgets::dialog(f, f.area(), "Memory guard", &lines, &choices));
    assert_eq!((at.width, at.height), (66, 10));
    let text = rows(&buf).join("\n");
    assert!(text.contains("This run was not started.") && !text.contains("The limit is") && text.contains("Esc  Cancel"), "{text}");
    assert!(widgets::dialog_choice(at, 4, 3).bottom() < at.bottom());
    // nothing at all when even the choices do not fit
    let _ = draw(70, 8, |f| at = widgets::dialog(f, f.area(), "Memory guard", &lines, &choices));
    assert_eq!(at.area(), 0);
}

/// The scrollbar is drawn in its gutter column only when the content does not fit, and a
/// click on it scrolls its target.
#[test]
fn scrollbar_is_drawn_in_the_gutter_only_when_needed() {
    let (_probe, a) = lab_app(GIB);
    a.regions.borrow_mut().clear();
    let buf = draw(10, 10, |f| {
        widgets::scrollbar(f, &a, 9, 1, 8, 8, 8, 0, Scroll::EvalDetail(0));
    });
    assert!(rows(&buf).iter().all(|l| l.is_empty()) && a.regions.borrow().hits.is_empty(), "everything fits: no bar");
    let buf = draw(10, 10, |f| {
        widgets::scrollbar(f, &a, 9, 1, 8, 32, 8, 24, Scroll::EvalDetail(24));
        widgets::scrollbar(f, &a, 12, 1, 8, 32, 8, 0, Scroll::EvalDetail(24));
    });
    let col: String = (0..10).map(|y| buf[(9, y)].symbol()).collect();
    assert_eq!(col, " ││││││██ ", "a quarter shows: a two-cell thumb at the end");
    let c = theme::DEFAULT.theme();
    assert_eq!((buf[(9, 1)].fg, buf[(9, 8)].fg), (c.rgb(Role::Rule), c.rgb(Role::Muted)));
    assert_eq!(a.regions.borrow().find(&Hit::Scrollbar { target: Scroll::EvalDetail(24), top: 1, len: 8, max: 24 }), Some(rect(9, 1, 1, 8)));
    assert_eq!(a.regions.borrow().hits.len(), 1, "a column outside the frame records nothing");
}

/// The small parts: a bar, a fill that keeps what is drawn, a box, and the gapped stats row.
#[test]
fn bar_fill_box_and_gapped_parts() {
    let c = theme::DEFAULT.theme();
    let b = widgets::bar(0.25, 8);
    assert_eq!((b[0].content.as_ref(), b[1].content.as_ref()), ("██", "░░░░░░"));
    assert_eq!((b[0].style.fg, b[1].style.fg), (Some(c.rgb(Role::Bar)), Some(c.rgb(Role::Rule))));
    assert_eq!(widgets::bar(7.0, 3)[0].content.as_ref(), "███");

    let mut inside = Rect::default();
    let buf = draw(20, 6, |f| {
        f.buffer_mut().set_string(1, 0, "k4-MoE", fg(Role::Text));
        widgets::fill(f, rect(0, 0, 30, 1), Role::Sel);
        inside = widgets::boxed(f, rect(2, 1, 16, 4), "Model", Role::Rule);
        widgets::box_rule(f, rect(2, 1, 16, 4), 3, Role::Rule);
        assert_eq!(widgets::boxed(f, rect(19, 5, 9, 9), "x", Role::Rule).area(), 0);
    });
    let r = rows(&buf);
    assert_eq!(r[0], " k4-MoE");
    assert!((0..20).all(|x| buf[(x, 0)].bg == c.rgb(Role::Sel)) && buf[(1, 0)].fg == c.rgb(Role::Text), "the fill keeps the text and its colour");
    assert_eq!((r[1].as_str(), r[2].as_str(), r[3].as_str(), r[4].as_str()), ("  ┌─ Model ──────┐", "  │              │", "  ├──────────────┤", "  └──────────────┘"));
    assert_eq!(inside, rect(3, 2, 14, 2));
    assert_eq!(buf[(5, 2)].bg, c.rgb(Role::Raised));

    // without colour a selection is reversed and a raised surface is nothing
    theme::activate(theme::DEFAULT, Depth::None);
    let buf = draw(8, 2, |f| {
        widgets::fill(f, rect(0, 0, 8, 1), Role::Sel);
        widgets::fill(f, rect(0, 1, 8, 1), Role::Raised);
    });
    theme::activate(theme::DEFAULT, Depth::True);
    assert!(buf[(3, 0)].modifier.contains(Modifier::REVERSED) && buf[(3, 1)].modifier.is_empty());
    assert_eq!((buf[(3, 0)].bg, buf[(3, 1)].bg), (Color::Reset, Color::Reset));

    let part = |p: u8, s: &str| (p, vec![span(s, Role::Text)]);
    let text = |v: Vec<Span<'static>>| v.iter().map(|s| s.content.as_ref()).collect::<String>();
    let groups = || vec![part(0, "968 tok/s Mac"), part(3, "42.1 tok/s N64"), part(1, "32 tokens"), part(2, "max tokens")];
    assert_eq!(text(widgets::fit_parts_gap(groups(), 80, 3, fg(Role::Text))), "968 tok/s Mac   42.1 tok/s N64   32 tokens   max tokens");
    assert_eq!(text(widgets::fit_parts_gap(groups(), 40, 3, fg(Role::Text))), "968 tok/s Mac   32 tokens   max tokens");
    assert_eq!(text(widgets::fit_parts_gap(groups(), 13, 3, fg(Role::Text))), "968 tok/s Mac");
    assert_eq!(text(widgets::fit_parts_gap(groups(), 5, 3, fg(Role::Text))), "");
    // side by side, for groups that bring their own separators
    assert_eq!(text(widgets::fit_parts_gap(groups(), 32, 0, fg(Role::Text))), "968 tok/s Mac32 tokensmax tokens");
}
