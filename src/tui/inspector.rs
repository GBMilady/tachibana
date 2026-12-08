//! The inspect column of a wide terminal (160 columns and up), where the strip row holds
//! the view's actions and the sampling values move here as labelled rows.
//!
//! `draw` is the playground's column: the run settings, the run that is in the output, the
//! legend of the log-prob colours, and the flag marks of the output. `run_settings` is the
//! first section alone, and the one drawing of the run settings: the arena calls it under
//! its token table and the chat above its State panel. Every row of the run settings is
//! the strip control of the same action: it records the same `Hit::Strip(id)` and
//! `Tip::Action(id)`, and its name and keys come from the action table.

use super::mouse::{Hit, Tip};
use super::playground::{draw_flag_marks, flaggable};
use super::theme::{fg, Role};
use super::ui::fit;
use super::widgets::{self, StripItem, StripKind};
use super::{glyph, keymap, App};
use ratatui::layout::Rect;
use ratatui::style::Style;
use ratatui::text::{Line, Span};
use ratatui::widgets::Paragraph;
use ratatui::Frame;
use unicode_width::UnicodeWidthStr;

/// The width of the inspect column, its caret column and its gutter included. The cell
/// left of it is its column rule and the cell right of it the page's margin.
pub(super) const WIDTH: u16 = 46;

/// "Random seed every run": a row of the Sampling menu that the strip folds into the
/// seed's value (`seed 42 fixed`) and the inspector has room to show by itself.
const SEED_RANDOM: &str = "sampling.seed_random";
const SEED: &str = "sampling.seed";
const HEAT: &str = "sampling.heat";

fn put(f: &mut Frame, x: u16, y: u16, end: u16, spans: Vec<Span<'static>>) {
    if end > x && y < f.area().bottom() {
        f.render_widget(Paragraph::new(Line::from(spans)), Rect { x, y, width: end - x, height: 1 });
    }
}

/// The rows of the run settings: the sampling controls of the strip in its order. With
/// `own_row` the seed's toggle ("Random seed every run") has the row after the seed, and
/// the seed says its number alone; without it the seed's value carries its mode, as on the
/// strip (`42 fixed`, `random`).
fn rows(app: &App, own_row: bool) -> Vec<StripItem> {
    let mut out = Vec::new();
    for mut it in app.sampling_items() {
        let seed = own_row && it.id == SEED;
        if seed {
            it.value = keymap::seed_alone(&it.value).to_string();
        }
        out.push(it);
        if seed {
            if let Some(a) = app.action(SEED_RANDOM) {
                let value = a.value.map(|v| v(app)).unwrap_or_default();
                let role = if value == "off" { Role::Muted } else { Role::Text };
                out.push(StripItem { id: SEED_RANDOM, name: String::new(), value, role, kind: StripKind::Toggle, tip: None });
            }
        }
    }
    out
}

/// How the run settings start: with a title row at the top of a column, or with a header
/// rule under another section.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Head {
    Title,
    Rule,
}

/// The rows the run settings take with every control on a row of its own, their first row
/// (the title or the header rule) included. With one row fewer the seed's toggle is folded
/// into the seed's row.
pub(super) fn run_settings_rows(app: &App) -> u16 {
    rows(app, true).len() as u16 + 1
}

/// The run settings as labelled rows, the one look they have in every view that shows them
/// (the playground's inspect column, the arena under its token table, the chat above its
/// State panel): a first row (`head`), then one row per sampling control with its name
/// from the action table, its value and its keys. A row is the strip control of the same
/// action: a click does what the control does on the strip (left: forward, right: back),
/// the wheel steps a stepper, and the row under the pointer shows its arrows.
///
/// `rect` is the room: its first cell is the caret column, its last the gutter. In fewer
/// rows than `run_settings_rows` the seed's toggle is folded into the seed's row; in fewer
/// still the first rows show and the first row says how many (the Sampling menu has all).
/// Returns the rows it used.
pub(super) fn run_settings(f: &mut Frame, app: &App, rect: Rect, head: Head) -> u16 {
    let rect = rect.intersection(f.area());
    if rect.width < 16 || rect.height < 2 {
        return 0;
    }
    let room = rect.height as usize - 1;
    let mut items = rows(app, true);
    if items.len() > room {
        items = rows(app, false);
    }
    let all = items.len();
    items.truncate(room);
    let cut = if items.len() < all { vec![Span::styled(format!("{} of {all}", items.len()), fg(Role::Muted))] } else { Vec::new() };
    match head {
        Head::Title => {
            widgets::title_in(f, rect.x, rect.y, rect.width - 1, "Run settings", &cut, false);
        }
        Head::Rule => widgets::header(f, rect.x, rect.y, rect.width, "Run settings", &cut, &[], false),
    }
    // the rows keep the width of the inspect column, however wide the room is
    let col = Rect { width: rect.width.min(WIDTH), ..rect };
    let tx = col.x + 2;
    let tw = (col.width - 3) as usize;
    let end = tx + tw as u16;
    let keys_w = 5.min(tw / 4);
    let label_w = tw.saturating_sub(keys_w + 9).min(26);
    let value_w = tw - label_w - keys_w;
    let hovered = match &app.hover {
        Some((Tip::Action(id), _, _)) => Some(*id),
        _ => None,
    };
    let mut y = rect.y + 1;
    for it in items {
        let Some(a) = app.action(it.id) else { continue };
        let mut spans = vec![Span::styled(fit(a.label, label_w.saturating_sub(1)), fg(Role::Muted)), Span::styled(" ", fg(Role::Text))];
        let arrows = it.kind == StripKind::Stepper && hovered == Some(it.id);
        let value: Vec<Span<'static>> = if arrows {
            vec![Span::styled(format!("{} ", glyph::BACK), fg(Role::Muted)), Span::styled(it.value.clone(), fg(it.role)), Span::styled(format!(" {}", glyph::CARET), fg(Role::Muted))]
        } else {
            vec![Span::styled(it.value.clone(), fg(it.role))]
        };
        let used: usize = value.iter().map(|s| s.content.width()).sum();
        spans.extend(value);
        spans.push(Span::styled(" ".repeat(value_w.saturating_sub(used)), fg(Role::Text)));
        put(f, tx, y, end, spans);
        // the keys, against the right edge
        let keys = keymap::keys_shown(a.keys, a.back.is_some());
        let kw = keys.width().min(keys_w);
        put(f, end - kw as u16, y, end, vec![Span::styled(keys, fg(Role::Faint))]);
        let row = Rect { x: col.x, y, width: col.width - 1, height: 1 };
        let mut reg = app.regions.borrow_mut();
        reg.hit(row, Hit::Strip(it.id));
        reg.tip(row, Tip::Action(it.id));
        y += 1;
    }
    y - rect.y
}

/// One row of a section: a muted label and what it says.
fn fact(f: &mut Frame, x: u16, y: u16, end: u16, label: &str, value: Vec<Span<'static>>) {
    let mut spans = vec![Span::styled(format!("{label:<16}"), fg(Role::Muted))];
    spans.extend(value);
    put(f, x, y, end, spans);
}

/// The playground's inspect column in `col`: the run settings, the run in the output, the
/// legend of the log-prob colours and the flag marks. A section that does not fit under
/// the ones before it is left out whole.
pub(super) fn draw(f: &mut Frame, app: &App, col: Rect) {
    let col = col.intersection(f.area());
    if col.width < 16 || col.height == 0 {
        return;
    }
    let tx = col.x + 2;
    let end = col.right() - 1;
    let text = |s: String| Span::styled(s, fg(Role::Text));
    let muted = |s: &str| Span::styled(s.to_string(), fg(Role::Muted));
    let mut y = col.y + run_settings(f, app, col, Head::Title) + 1;

    // the run that is in the output
    let pane = app.panes.first().filter(|p| p.active);
    let rows_run = if pane.is_some() { 9 } else { 2 };
    if y + rows_run <= col.bottom() {
        widgets::header(f, col.x, y, col.width, "This run", &[], &[], false);
        y += 1;
        match pane {
            None => {
                put(f, tx, y, end, vec![Span::styled("nothing has run yet", fg(Role::Faint))]);
                y += 1;
            }
            Some(p) => {
                let shown = p.toks[..p.shown()].iter().filter(|t| !t.marker).count();
                let count = p.gen_count();
                let mut variant: Vec<Span<'static>> = Vec::new();
                for (i, part) in p.sub.split(" · ").enumerate() {
                    let role = if part.contains("N64") {
                        Role::N64
                    } else if part.contains("FP32") {
                        Role::Fp32
                    } else {
                        Role::Text
                    };
                    variant.push(Span::styled(format!("{}{part}", if i > 0 { "  " } else { "" }), fg(role)));
                }
                let width = (end - tx) as usize;
                fact(f, tx, y, end, "Model", vec![text(fit(&p.title, p.title.width().min(width.saturating_sub(16))))]);
                fact(f, tx, y + 1, end, "Variant", variant);
                fact(f, tx, y + 2, end, "Prompt", match p.prime {
                    Some((n, secs, 0)) => vec![text(format!("{n} tokens in {:.0} ms", secs * 1e3))],
                    Some((n, _, dropped)) => vec![text(format!("{n} tokens  ")), Span::styled(format!("! {dropped} dropped"), fg(Role::Warn))],
                    None => vec![muted("-")],
                });
                fact(f, tx, y + 3, end, "Generated", vec![text(if shown < count { format!("{shown} of {count} tokens") } else { format!("{count} tokens") })]);
                fact(f, tx, y + 4, end, "Speed here", vec![text(format!("{:.0}", p.mac_tps)), muted(" tok/s Mac")]);
                fact(f, tx, y + 5, end, "Speed on N64", match p.n64_tps {
                    Some(t) => vec![Span::styled(format!("{t:.1}"), fg(Role::N64)), muted(" tok/s")],
                    None => vec![muted("-")],
                });
                fact(f, tx, y + 6, end, "Stopped at", match p.done {
                    Some(r) if shown >= count => vec![text(r.label().to_string())],
                    _ => vec![Span::styled("running", fg(Role::Busy))],
                });
                fact(f, tx, y + 7, end, "Seed", match &p.run {
                    Some(r) => vec![text(r.seed.to_string())],
                    None => vec![muted("-")],
                });
                y += 8;
            }
        }
        y += 1;
    }

    // what the colours of the output mean; the same four steps as the stats row's legend
    if y + 5 <= col.bottom() {
        let state = if app.heat { "on" } else { "off" };
        widgets::header(f, col.x, y, col.width, "Log-prob colours", &[muted(state)], &[], false);
        app.regions.borrow_mut().tip(Rect { x: col.x, y, width: col.width - 1, height: 1 }, Tip::Action(HEAT));
        let steps: [(&str, Role); 4] = [("p above 0.5", Role::Text), ("0.1 to 0.5", Role::Heat1), ("0.01 to 0.1", Role::Heat2), ("below 0.01", Role::Heat3)];
        for (i, (words, role)) in steps.into_iter().enumerate() {
            let style: Style = if app.heat { fg(role) } else { fg(Role::Faint) };
            put(f, tx, y + 1 + i as u16, end, vec![Span::styled(format!("{} {words}", glyph::STOP), style)]);
        }
        y += 6;
    }

    // the flag marks of the output: the ones beside its title, with what was flagged
    if y + 3 <= col.bottom() {
        widgets::header(f, col.x, y, col.width, "Flag this output", &[], &[], false);
        let can = flaggable(app, 0);
        let flagged = app.panes.first().and_then(|p| p.flagged);
        draw_flag_marks(f, app, 0, tx, y + 1, true);
        let said = match (can, flagged) {
            (false, _) => Span::styled("nothing to flag yet", fg(Role::Faint)),
            (true, Some("good")) => Span::styled("+ flagged good", fg(Role::Good)),
            (true, Some(other)) => Span::styled(format!("- flagged {other}"), fg(Role::Error)),
            (true, None) => Span::styled("nothing flagged yet", fg(Role::Faint)),
        };
        put(f, tx, y + 2, end, vec![said]);
    }
}
