//! The model list and the detail of the highlighted model: the pick column of the
//! playground and the arena.
//!
//! The column is a title row (`Models  4`), the list, and under it a header rule (`─ Detail
//! ─┤`) with the model's name, id, family, stage, shape, quantisation and notes, wrapped.
//! The list has two forms and takes the roomier one that leaves the detail whole: a name
//! line and a line of figures per model, or one line per model with the figures of the
//! cursor row only. The detail takes the rows the list leaves.
//!
//! A caller hands `draw` its pick column: a rectangle whose first cell is the caret column
//! and whose last cell is the gutter, as every column of the page (`widgets`). `split` cuts
//! that column out of a view's body, `draw_column` does both and draws the column rule. The
//! panel draws its own focus (`Focus::Normal` in a view whose first pane is the list); the
//! view declares the pane (`Regions::pane`).

use super::mouse::{Hit, Scroll, Tip};
use super::theme::{fg, on, Role};
use super::ui::{fit, wrap_words};
use super::{arena, glyph, ui, widgets, App, Focus, View};
use ratatui::layout::Rect;
use ratatui::style::{Modifier, Style};
use ratatui::text::{Line, Span};
use ratatui::widgets::Paragraph;
use ratatui::Frame;
use tachibana::registry::{Entry, Support};
use unicode_width::UnicodeWidthStr;

/// The action whose balloon a model row opens: what can be done with the model.
const TIP_ROW: &str = "model.actions";

/// The width of the pick column in a frame `total` columns wide: 28 below 100 columns, 37
/// from 100, and 58 from 180, where no name of the list is cut any more.
pub(super) fn pick_width(total: u16) -> u16 {
    if total >= 180 {
        58
    } else if total >= 100 {
        37
    } else {
        28
    }
}

/// Cuts the pick column out of a view's body: `[pick, rest]`. The cell left of `pick` is
/// the page's margin, the cell right of it (`pick.right()`) is for the column rule, and
/// `rest` starts on the caret column of the next column.
pub(super) fn split(body: Rect) -> [Rect; 2] {
    let w = pick_width(body.width).min(body.width.saturating_sub(14));
    let pick = Rect { x: body.x + 1, y: body.y, width: w, height: body.height };
    let x = (pick.right() + 1).min(body.right());
    [pick, Rect { x, y: body.y, width: body.right() - x, height: body.height }]
}

/// The pick column of `body` with its column rule: the model list and the detail. Returns
/// `[pick, rest]` as `split` does.
pub(super) fn draw_column(f: &mut Frame, app: &App, body: Rect) -> [Rect; 2] {
    let [pick, rest] = split(body);
    // the rule first: the detail's header joins it
    ui::column_rule(f, pick.right(), body);
    draw(f, app, pick);
    [pick, rest]
}

/// Whether the list is the pane that has the keyboard.
fn focused(app: &App) -> bool {
    app.focus == Focus::Normal && matches!(app.view, View::Playground | View::Arena)
}

/// The badge of a model: its architecture in the architecture's role, with `!` when it
/// loads with a warning; `× unsup` when it cannot be run.
fn badge(e: &Entry) -> (String, Role) {
    match &e.support {
        Support::Unsupported(_) => (format!("{} unsup", glyph::REMOVE), Role::Error),
        Support::Warn(_) => (format!("! {}", e.tag()), Role::Warn),
        Support::Ok => (e.tag().to_string(), if e.is_moe() { Role::Moe } else { Role::Dense }),
    }
}

/// The letters of the arena slots a model is in (`A`, `AC`).
fn slots_of(app: &App, e: &Entry) -> String {
    if app.view != View::Arena {
        return String::new();
    }
    let letters: Vec<String> = app.arena.iter().enumerate().filter(|(_, s)| s.model == e.id).map(|(i, _)| arena::slot_label(i)).collect();
    let all = letters.concat();
    if all.width() > 4 {
        format!("{}{}", letters.iter().take(3).cloned().collect::<String>(), glyph::ELLIPSIS)
    } else {
        all
    }
}

/// The figures of a model, in the order they are dropped from the end: speed on the
/// console, memory on the console, the training run's validation CE, parameters. The role
/// is the one of the cursor row; the other rows are muted.
fn figures(e: &Entry) -> Vec<(String, Role)> {
    let mut v = Vec::new();
    if let Some(t) = e.n64_tps {
        v.push((format!("{t:.1} tok/s"), Role::N64));
    }
    if let Some(m) = e.rdram_mb {
        v.push((format!("{m:.2} MB"), Role::N64));
    }
    if let Some(c) = e.val_ce {
        v.push((format!("CE {c:.3}"), Role::Text));
    }
    if let Some(p) = e.params {
        v.push((format!("{:.1}M params", p as f64 / 1e6), Role::Text));
    }
    v
}

/// The detail of a model as wrapped lines `w` columns wide, and how many of them come
/// before the notes (the part the list makes room for).
fn detail_lines(e: &Entry, w: usize) -> (Vec<Line<'static>>, usize) {
    const KEY: usize = 7;
    let mut lines: Vec<Line<'static>> = wrap_words(&[(e.display_name.clone(), fg(Role::Text).add_modifier(Modifier::BOLD))], w.max(1));
    let kv = |lines: &mut Vec<Line<'static>>, k: &str, v: String, role: Role| {
        if v.is_empty() {
            return;
        }
        for (i, l) in wrap_words(&[(v, fg(role))], w.saturating_sub(KEY).max(1)).into_iter().enumerate() {
            let mut spans = vec![Span::styled(format!("{:<KEY$}", if i == 0 { k } else { "" }), fg(Role::Muted))];
            spans.extend(l.spans);
            lines.push(Line::from(spans));
        }
    };
    kv(&mut lines, "id", e.id.clone(), Role::Text);
    kv(&mut lines, "family", e.family.clone(), Role::Text);
    kv(&mut lines, "stage", e.stage.clone(), Role::Text);
    kv(&mut lines, "shape", e.geometry(), Role::Text);
    if let Some(c) = &e.cfg {
        let mut feats = Vec::new();
        if c.q2_alphabet == "ternary3" && c.qat_bits_ffn == 2 {
            feats.push(if c.ternary_scalefree { "T3 scale-free" } else { "T3-g64" });
        }
        if c.act_bf8_qat {
            feats.push("BF8 act");
        }
        if c.qk_norm_scalar {
            feats.push("scalar QK-norm");
        } else if c.qk_norm {
            feats.push("QK-norm");
        }
        if c.unet_skips {
            feats.push("U-Net");
        }
        if c.x0_residual {
            feats.push("x0");
        }
        if c.kv_sliding_window > 0 {
            feats.push("sliding KV");
        }
        kv(&mut lines, "quant", feats.join(", "), Role::Text);
    }
    match &e.support {
        Support::Unsupported(why) => lines.extend(wrap_words(&[(format!("{} unsupported: {why}", glyph::REMOVE), fg(Role::Error))], w.max(1))),
        Support::Warn(why) => lines.extend(wrap_words(&[(format!("! warning: {why}"), fg(Role::Warn))], w.max(1))),
        Support::Ok => {}
    }
    let core = lines.len();
    kv(&mut lines, "notes", e.notes.clone(), Role::Muted);
    (lines, core)
}

/// Writes spans on one row from `x`, cut at `end`.
fn put(f: &mut Frame, x: u16, y: u16, end: u16, spans: Vec<Span<'static>>) {
    if end > x {
        f.render_widget(Paragraph::new(Line::from(spans)), Rect { x, y, width: end - x, height: 1 });
    }
}

/// The panel in its column `col` (first cell: the caret column; last cell: the gutter).
pub(super) fn draw(f: &mut Frame, app: &App, col: Rect) {
    let col = col.intersection(f.area());
    if col.width < 8 || col.height == 0 {
        return;
    }
    let focused = focused(app);
    let n = app.entries.len();
    widgets::title_in(f, col.x, col.y, col.width, "Models", &[Span::styled(n.to_string(), fg(Role::Muted))], focused);
    let h = col.height as usize;
    let tx = col.x + 2;
    // text ends one cell before the gutter
    let tw = col.width.saturating_sub(3) as usize;
    let (detail, core) = match app.selected() {
        Some(e) => detail_lines(e, tw),
        None => (Vec::new(), 0),
    };

    // two lines per model when the detail still fits whole under them (title, list, a blank
    // row, the header, the detail without its notes); else one line per model, and the
    // cursor row keeps its figures
    let roomy = n > 0 && 1 + 2 * n + 2 + core <= h;
    let rows_of = |i: usize| if roomy || i == app.sel { 2 } else { 1 };
    let need: usize = (0..n).map(rows_of).sum::<usize>().max(if n == 0 { 2 } else { 0 });
    // a tall column keeps a few rows of detail however long the list is
    let reserve = if h >= 20 { 6 } else { 0 };
    let list_h = need.min(h.saturating_sub(1 + reserve)).min(h.saturating_sub(1));
    let list = Rect { x: col.x, y: col.y + 1, width: col.width, height: list_h as u16 };

    // keep the cursor row in view
    let sel = app.sel.min(n.saturating_sub(1));
    let mut first = 0;
    while first < sel && (first..=sel).map(rows_of).sum::<usize>() > list_h {
        first += 1;
    }
    {
        let mut reg = app.regions.borrow_mut();
        // the caret column, then the rest: the last one recorded is the one the shell reads
        reg.scroll(Rect { width: 1, ..list }, Scroll::Models);
        reg.scroll(Rect { x: list.x + 1, width: list.width - 1, ..list }, Scroll::Models);
    }
    let end = col.right() - 1;
    let mut y = list.y;
    let mut shown = 0usize;
    for (i, e) in app.entries.iter().enumerate().skip(first) {
        let rows = rows_of(i) as u16;
        if y >= list.bottom() {
            break;
        }
        let height = rows.min(list.bottom() - y);
        shown += 1;
        let selected = i == app.sel;
        let bg = match (selected, focused) {
            (true, true) => Role::Sel,
            (true, false) => Role::Raised,
            _ => Role::Surface,
        };
        let row = Rect { x: col.x, y, width: col.width, height };
        if selected {
            // the cursor row is filled through the gutter, and has the caret without colour too
            put(f, col.x, y, col.right(), vec![Span::styled(" ".repeat(col.width as usize), on(Role::Text, bg))]);
            if height > 1 {
                put(f, col.x, y + 1, col.right(), vec![Span::styled(" ".repeat(col.width as usize), on(Role::Text, bg))]);
            }
            put(f, col.x, y, col.right(), vec![Span::styled(glyph::CARET, on(Role::Focus, bg).add_modifier(Modifier::BOLD))]);
        }
        let (tag, tag_role) = badge(e);
        let slots = slots_of(app, e);
        let right_w = tag.width() + if slots.is_empty() { 0 } else { slots.width() + 1 };
        let name_w = tw.saturating_sub(right_w + 1);
        let mut name_style: Style = on(if e.runnable() { Role::Text } else { Role::Muted }, bg);
        if selected {
            name_style = name_style.add_modifier(Modifier::BOLD);
        }
        let mut spans = vec![Span::styled(fit(&e.display_name, name_w), name_style), Span::styled(" ", on(Role::Text, bg))];
        if !slots.is_empty() {
            spans.push(Span::styled(format!("{slots} "), on(Role::Text, bg).add_modifier(Modifier::BOLD)));
        }
        spans.push(Span::styled(tag, on(tag_role, bg)));
        put(f, tx, y, end, spans);
        if height > 1 {
            // as many figures as fit whole; the rest is in the detail
            let room = tw.saturating_sub(2);
            let mut spans: Vec<Span<'static>> = Vec::new();
            let mut used = 0;
            for (text, role) in figures(e) {
                let w = text.width() + if used > 0 { 2 } else { 0 };
                if used + w > room {
                    break;
                }
                if used > 0 {
                    spans.push(Span::styled("  ", on(Role::Text, bg)));
                }
                spans.push(Span::styled(text, on(if selected { role } else { Role::Muted }, bg)));
                used += w;
            }
            put(f, tx + 2, y + 1, end, spans);
        }
        let mut reg = app.regions.borrow_mut();
        reg.hit(row, Hit::Model(i));
        reg.tip(row, Tip::Action(TIP_ROW));
        y += height;
    }
    if n == 0 {
        put(f, tx, list.y, end, vec![Span::styled(format!("{} no models found", glyph::REMOVE), fg(Role::Error))]);
        if list.height > 1 {
            put(f, tx, list.y + 1, end, vec![Span::styled("Export some, then rescan.", fg(Role::Muted))]);
        }
    } else {
        widgets::scrollbar(f, app, col.right() - 1, list.y, list.height, n, shown.clamp(1, n), first, Scroll::Models);
    }

    // the detail: a blank row, its header rule, then what fits of it
    let head_y = list.bottom() + 1;
    if detail.is_empty() || head_y + 1 >= col.bottom() {
        return;
    }
    widgets::header(f, col.x, head_y, col.width, "Detail", &[], &[], false);
    let area = Rect { x: tx, y: head_y + 1, width: tw as u16, height: col.bottom() - head_y - 1 };
    f.render_widget(Paragraph::new(detail), area);
}
