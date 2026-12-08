//! The playground view, and the pieces the other views borrow from it: the model list in
//! its column (`draw_sidebar`, also the arena's), the one-line text box (`draw_input`, also
//! the eval view's file box) and the prompt box (`draw_prompt`, also the arena's).
//!
//! The view is two columns, and three from 160: the model list and its detail
//! (`models_panel`), the work column (the output under its title row, a stats row, the
//! prompt under its header rule), and the inspector (`inspector`). Every rectangle handed
//! to a function of this file is a column of the page: its first cell is the caret column,
//! text starts two cells right of it, and its last cell is the gutter of the scrollbar.

use super::mouse::{Hit, InputBox, Scroll, Tip};
use super::theme::{self, fg, on, Role};
use super::ui::{fit, wrap_words};
use super::{glyph, inspector, models_panel, ui, widgets, App, Cols, Focus, LineEdit, Pane};
use ratatui::layout::Rect;
use ratatui::style::{Modifier, Style};
use ratatui::text::{Line, Span};
use ratatui::widgets::Paragraph;
use ratatui::Frame;
use unicode_width::{UnicodeWidthChar, UnicodeWidthStr};

/// The action whose balloon the prompt opens.
const TIP_PROMPT: &str = "prompt.edit";
/// What the balloon of the output pane says.
const TIP_OUTPUT: &str = "playground.output";
/// The flag marks of a finished output.
const TIP_GOOD: &str = "flags.good";
const TIP_BAD: &str = "flags.bad";

/// SEAM (shell to view): the playground's one entry point. `body` is the whole body of the
/// frame; the view lays out its own columns in it (`Cols::of(body.width)`).
pub(super) fn draw(f: &mut Frame, app: &App, body: Rect) {
    let [pick, rest] = models_panel::draw_column(f, app, body);
    app.regions.borrow_mut().pane(pick, Focus::Normal);
    // from 160 columns the sampling values are labelled rows of a third column
    let third = Cols::of(body.width) == Cols::Three && rest.width >= inspector::WIDTH + 2 + 30;
    let work = if third {
        let rule = body.right() - inspector::WIDTH - 2;
        ui::column_rule(f, rule, body);
        inspector::draw(f, app, Rect { x: rule + 1, y: body.y, width: inspector::WIDTH, height: body.height });
        Rect { width: rule - rest.x, ..rest }
    } else {
        rest
    };
    draw_work(f, app, work);
}

/// The model list and its detail in the pick column `area`, which has the page's margin as
/// its first cell and the column rule on its last (`models_panel::draw_column` does the
/// same from the body). The arena draws its pick column with it.
pub(super) fn draw_sidebar(f: &mut Frame, app: &App, area: Rect) {
    if area.width < 3 {
        return;
    }
    ui::column_rule(f, area.right() - 1, area);
    models_panel::draw(f, app, Rect { x: area.x + 1, y: area.y, width: area.width - 2, height: area.height });
}

/// The work column: the output, and under it the prompt, which wraps to as many rows as it
/// needs, three at most. A body of fewer than 24 rows (a frame of fewer than 29) keeps the
/// prompt to one row, so the output has its fifteen rows at 80x24 whatever the prompt is.
fn draw_work(f: &mut Frame, app: &App, col: Rect) {
    if col.width < 6 || col.height < 2 {
        return;
    }
    let most = if col.height >= 24 { 3 } else { 1 };
    let rows = prompt_rows(app, col.width).clamp(1, most);
    let prompt_h = (rows + 1).min(col.height.saturating_sub(3)).max(1);
    let out = Rect { height: col.height - prompt_h, ..col };
    let prompt = Rect { y: out.bottom(), height: prompt_h, ..col };
    pane(f, app, 0, out, "Output", "Pick a model and press Run.", app.focus == Focus::Output);
    draw_prompt(f, app, prompt);
    let mut reg = app.regions.borrow_mut();
    reg.pane(out, Focus::Output);
    reg.pane(prompt, Focus::Prompt);
}

/// The stream of one pane as wrapped lines: the prompt as it was fed in the muted role, the
/// generated text plain or in its log-probability's heat step.
fn pane_lines(app: &App, pane: &Pane, width: usize) -> Vec<Line<'static>> {
    let mut segs: Vec<(String, Style)> = Vec::new();
    for (text, special) in &pane.prefix {
        segs.push((text.clone(), fg(if *special { Role::Faint } else { Role::Muted })));
    }
    let shown = pane.shown();
    for t in &pane.toks[..shown] {
        let style = if t.marker {
            fg(Role::Text).add_modifier(Modifier::BOLD)
        } else if t.special {
            fg(Role::Muted)
        } else if app.heat {
            fg(theme::heat(t.stat.logprob))
        } else {
            fg(Role::Text)
        };
        segs.push((t.text.clone(), style));
    }
    if pane.active && (pane.done.is_none() || shown < pane.toks.len()) {
        let lit = (app.started.elapsed().as_millis() / 400) % 2 == 0;
        segs.push((if lit { glyph::CURSOR.into() } else { " ".into() }, fg(Role::Busy)));
    }
    wrap_words(&segs, width)
}

/// The words of a pane's title after its name: the model, then the variant it ran in, the
/// precision in its own role.
fn title_meta(model: &str, sub: &str) -> Vec<Span<'static>> {
    let mut v = Vec::new();
    if !model.is_empty() {
        v.push(Span::styled(model.to_string(), fg(Role::Text)));
    }
    for part in sub.split(" · ").filter(|p| !p.is_empty()) {
        let role = if part.contains("N64") {
            Role::N64
        } else if part.contains("FP32") {
            Role::Fp32
        } else {
            Role::Text
        };
        v.push(Span::styled(part.to_string(), fg(role)));
    }
    v
}

fn meta_width(meta: &[Span<'static>]) -> usize {
    meta.iter().map(|s| 2 + s.content.width()).sum()
}

/// The two flag marks of a finished output, in full or as their signs: (text, good).
fn flag_marks(full: bool) -> [(&'static str, bool); 2] {
    if full {
        [("+ good", true), ("- bad", false)]
    } else {
        [("+", true), ("-", false)]
    }
}

/// The style of a flag mark: the one the output was flagged as is bold in its role, and
/// then the other is faint; before any flag both are muted.
fn flag_mark_style(flagged: Option<&'static str>, good: bool, bg: Role) -> Style {
    match (flagged, good) {
        (Some("good"), true) => on(Role::Good, bg).add_modifier(Modifier::BOLD),
        (Some("bad"), false) => on(Role::Error, bg).add_modifier(Modifier::BOLD),
        (Some("good"), false) | (Some("bad"), true) => on(Role::Faint, bg),
        _ => on(Role::Muted, bg),
    }
}

/// The width of the two flag marks with the blanks between them, in full or as signs.
fn flag_marks_width(full: bool) -> u16 {
    flag_marks(full).iter().map(|m| m.0.width() as u16).sum::<u16>() + if full { 3 } else { 2 }
}

/// The two flag marks of pane `idx` from column `x` of row `y` (`+ good   - bad`, or the
/// signs alone): each in the style of what the output was flagged as, each a click region
/// with its balloon. The one drawing of a pane's flag marks: the output's title row and
/// the inspector's "Flag this output" both call it. Before there is anything to flag the
/// marks are faint and take no click.
pub(super) fn draw_flag_marks(f: &mut Frame, app: &App, idx: usize, x: u16, y: u16, full: bool) {
    let can = flaggable(app, idx);
    let flagged = app.panes.get(idx).and_then(|p| p.flagged);
    let end = f.area().right();
    let gap = if full { 3 } else { 2 };
    let mut x = x;
    for (text, good) in flag_marks(full) {
        let w = (text.width() as u16).min(end.saturating_sub(x));
        if w == 0 {
            break;
        }
        let r = Rect { x, y, width: w, height: 1 };
        let style = if can { flag_mark_style(flagged, good, Role::Surface) } else { fg(Role::Faint) };
        f.render_widget(Paragraph::new(Span::styled(text, style)), r);
        if can {
            let mut reg = app.regions.borrow_mut();
            reg.hit(r, Hit::FlagPane { pane: idx, good });
            reg.tip(r, Tip::Action(if good { TIP_GOOD } else { TIP_BAD }));
        }
        x += w + gap;
    }
}

/// Whether pane `idx` holds a finished output that can be flagged.
pub(super) fn flaggable(app: &App, idx: usize) -> bool {
    app.panes.get(idx).map(|p| p.active && p.done.is_some() && !p.pending()).unwrap_or(false)
}

/// The output pane in its column `area`: a title row (`name`, the model and the variant it
/// ran in, and the flag marks of a finished output at its right end), the text, and a stats
/// row on the last row. `caret` puts the caret before the title and draws it in the focus
/// role. Rows: 1 title, `area.height - 2` of text, 1 of stats; the text is two cells right
/// of `area.x` and ends one cell before the gutter (`area.right() - 1`), where the scrollbar
/// is. An idle pane shows `placeholder` in place of the text.
fn pane(f: &mut Frame, app: &App, idx: usize, area: Rect, name: &str, placeholder: &str, caret: bool) {
    let Some(pane) = app.panes.get(idx) else { return };
    let area = area.intersection(f.area());
    if area.width < 6 || area.height == 0 {
        return;
    }
    let tx = area.x + 2;
    let tw = (area.width - 3) as usize;
    let end = tx + tw as u16;

    // the title row, with the flag marks of a finished output at its end
    let (name, model) = (name.to_string(), pane.title.clone());
    let marks = flaggable(app, idx);
    let short = model.split(" (").next().unwrap_or(&model).to_string();
    let fixed = name.width() + meta_width(&title_meta("", &pane.sub));
    // the room for the model's name beside marks `mw` columns wide
    let room = |mw: usize| tw.saturating_sub(fixed + 2 + if mw > 0 { mw + 2 } else { 0 });
    let (full_w, short_w) = (flag_marks_width(true) as usize, flag_marks_width(false) as usize);
    let (shown_model, full_marks) = if !marks {
        (if model.width() <= room(0) { model.clone() } else { fit(&short, short.width().min(room(0))) }, false)
    } else if model.width() <= room(full_w) {
        (model.clone(), true)
    } else if short.width() <= room(full_w) {
        (short.clone(), true)
    } else {
        (fit(&short, short.width().min(room(short_w))), false)
    };
    let meta = title_meta(shown_model.trim_end(), &pane.sub);
    // a title with no model after its name (a pane another view named): the name gives way
    let name = if name.width() + meta_width(&meta) > tw { fit(&name, tw.saturating_sub(meta_width(&meta)).max(4)).trim_end().to_string() } else { name };
    let name_end = widgets::title_in(f, area.x, area.y, area.width - 1, &name, &meta, caret);
    // `?` with the output focused explains the pane
    app.regions.borrow_mut().tip(Rect { x: area.x, y: area.y, width: (tx + name.width() as u16).min(end) - area.x, height: 1 }, Tip::Action(TIP_OUTPUT));
    if marks {
        let x = end.saturating_sub(flag_marks_width(full_marks));
        if x >= name_end + 2 {
            draw_flag_marks(f, app, idx, x, area.y, full_marks);
        }
    }
    if area.height < 2 {
        return;
    }

    let stats_y = (area.height >= 3).then(|| area.bottom() - 1);
    let text_h = area.height - 1 - u16::from(stats_y.is_some());
    // text is kept to the longest line that reads well (the "Longest output line" setting)
    let measure = app.measure.map(|m| m as usize).unwrap_or(usize::MAX).max(20);
    let text = Rect { x: tx, y: area.y + 1, width: tw.min(measure) as u16, height: text_h };
    if !pane.active {
        f.render_widget(Paragraph::new(wrap_words(&[(placeholder.to_string(), fg(Role::Faint))], text.width as usize)), text);
        return;
    }
    let lines = pane_lines(app, pane, text.width as usize);
    let h = text.height as usize;
    let total = lines.len();
    let max_back = total.saturating_sub(h);
    let back = pane.scroll_back.min(max_back);
    app.regions.borrow_mut().scroll(text, Scroll::Pane(idx, max_back));
    let start = total.saturating_sub(h + back);
    let view: Vec<Line> = lines.into_iter().skip(start).take(h).collect();
    f.render_widget(Paragraph::new(view), text);
    widgets::scrollbar(f, app, area.right() - 1, text.y, text.height, total, h, start, Scroll::Pane(idx, max_back));
    let Some(y) = stats_y else { return };

    // the stats row keeps what matters most when the pane is narrow: speed, token count and
    // the N64 rate, then why it stopped, the scroll mark and last the prompt timing
    let muted = fg(Role::Muted);
    let value = fg(Role::Text);
    let s = |text: String, style: Style| Span::styled(text, style);
    let shown = pane.toks[..pane.shown()].iter().filter(|t| !t.marker).count();
    let count = pane.gen_count();
    let mut groups: Vec<(u8, Vec<Span<'static>>)> = vec![(0, vec![s(format!("{:.0}", pane.mac_tps), value), s(" tok/s Mac".into(), muted)])];
    if let Some(tps) = pane.n64_tps {
        groups.push((2, vec![s(format!("{tps:.1}"), fg(Role::N64)), s(" tok/s N64".into(), muted)]));
    }
    let mut tokens = vec![s(shown.to_string(), value)];
    if shown < count {
        tokens.push(s(format!("/{count}"), muted));
    }
    tokens.push(s(" tokens".into(), muted));
    groups.push((1, tokens));
    if let Some(r) = pane.done {
        if shown >= count {
            groups.push((3, vec![s(r.label().to_string(), value)]));
        }
    }
    if back > 0 {
        groups.push((4, vec![s(format!("↑{back}"), muted)]));
    }
    if let Some((n, secs, dropped)) = pane.prime {
        let mut v = vec![s("prompt ".into(), muted), s(n.to_string(), value), s(" tok in ".into(), muted), s(format!("{:.0} ms", secs * 1e3), value)];
        if dropped > 0 {
            v.push(s(format!("  ! {dropped} dropped"), fg(Role::Warn)));
        }
        groups.push((5, v));
    }
    let mut room = (end - tx) as usize;
    let gap = if tw >= 36 { 3 } else { 2 };
    // what is kept whatever else wants the row: the speed and the token count
    let first: usize = groups.iter().filter(|(p, _)| *p < 2).map(|(_, g)| g.iter().map(|sp| sp.content.width()).sum::<usize>() + gap).sum();
    if app.heat {
        // the legend of the heat steps, at the right end; it comes before the stop reason
        // and the prompt timing
        let legend = heat_legend();
        let lw: usize = legend.iter().map(|sp| sp.content.width()).sum();
        if first + lw <= room {
            f.render_widget(Paragraph::new(Line::from(legend)), Rect { x: end - lw as u16, y, width: lw as u16, height: 1 });
            room -= lw + gap;
        }
    }
    let spans = widgets::fit_parts_gap(groups, room, gap, value);
    f.render_widget(Paragraph::new(Line::from(spans)), Rect { x: tx, y, width: room as u16, height: 1 });
}

/// `p 0.5+ 0.1+ 0.01+ less`: the four steps of the log-prob colouring, each in its own.
fn heat_legend() -> Vec<Span<'static>> {
    vec![
        Span::styled("p ", fg(Role::Muted)),
        Span::styled("0.5+ ", fg(Role::Text)),
        Span::styled("0.1+ ", fg(Role::Heat1)),
        Span::styled("0.01+ ", fg(Role::Heat2)),
        Span::styled("less", fg(Role::Heat3)),
    ]
}

/// A character as a text box shows it, and its width: a newline is `¶`, a tab a blank.
fn shown_char(c: char) -> (char, usize) {
    match c {
        '\n' => (glyph::NEWLINE.chars().next().unwrap_or(' '), 1),
        '\t' => (' ', 1),
        c => (c, c.width().unwrap_or(0)),
    }
}

/// One row of a wrapped text box: the display columns of the text before it, and its text.
struct EditRow {
    col: usize,
    text: String,
    width: usize,
}

/// The text of a box wrapped to `w` columns. A row ends after a blank where it can (the
/// blank stays on the row it ends), in the middle of a word that is longer than a row, and
/// after a newline. The widths of the rows add up to the width of the text, so a display
/// column is a row and a place in it.
fn edit_rows(text: &str, w: usize) -> Vec<EditRow> {
    let w = w.max(1);
    let mut rows: Vec<EditRow> = Vec::new();
    let mut cur = String::new();
    let (mut cur_w, mut col) = (0usize, 0usize);
    // where the current row could end: (bytes, columns) up to and with its last blank
    let mut brk: Option<(usize, usize)> = None;
    let emit = |rows: &mut Vec<EditRow>, text: String, width: usize, col: &mut usize| {
        rows.push(EditRow { col: *col, text, width });
        *col += width;
    };
    for c in text.chars() {
        let (d, cw) = shown_char(c);
        if cw == 0 {
            continue;
        }
        if cur_w + cw > w {
            match brk.take() {
                Some((bytes, bw)) if bytes < cur.len() => {
                    let rest = cur.split_off(bytes);
                    emit(&mut rows, std::mem::replace(&mut cur, rest), bw, &mut col);
                    cur_w -= bw;
                }
                _ => {
                    emit(&mut rows, std::mem::take(&mut cur), cur_w, &mut col);
                    cur_w = 0;
                }
            }
            if cur_w + cw > w {
                emit(&mut rows, std::mem::take(&mut cur), cur_w, &mut col);
                cur_w = 0;
            }
        }
        cur.push(d);
        cur_w += cw;
        if d == ' ' {
            brk = Some((cur.len(), cur_w));
        }
        if c == '\n' {
            emit(&mut rows, std::mem::take(&mut cur), cur_w, &mut col);
            cur_w = 0;
            brk = None;
        }
    }
    rows.push(EditRow { col, text: cur, width: cur_w });
    rows
}

/// The display column of an edit's cursor, as `LineEdit::set_cursor_col` counts it.
fn cursor_col(edit: &LineEdit) -> usize {
    edit.text[..edit.cursor].chars().map(|c| shown_char(c).1).sum()
}

/// The rows the prompt needs in a column `width` cells wide (the width `draw_prompt` is
/// given). A view that lays the prompt out gives it one row more for its header rule.
pub(super) fn prompt_rows(app: &App, width: u16) -> u16 {
    edit_rows(&app.input.text, width.saturating_sub(3) as usize).len().min(u16::MAX as usize) as u16
}

/// A one-line text box in its column `area`: a header rule on the first row (the first
/// span of `label` is its name, the others follow it; with the focus it has the caret) and
/// the text on the second row, two cells right of `area.x` and ending one cell before the
/// gutter. An area one row high gets the text alone. Returns the display columns scrolled
/// off the left edge of the text: a click needs it, with the first text column
/// (`area.x + 2`), to find the cursor position.
pub(super) fn draw_input(f: &mut Frame, label: Vec<Span<'static>>, edit: &LineEdit, focused: bool, area: Rect, hint: &str) -> usize {
    let area = area.intersection(f.area());
    if area.width < 4 || area.height == 0 {
        return 0;
    }
    let mut y = area.y;
    if area.height >= 2 {
        let mut words = label.into_iter().map(|s| Span::styled(s.content.trim().to_string(), s.style)).filter(|s| !s.content.is_empty());
        let name = words.next().map(|s| s.content.into_owned()).unwrap_or_default();
        let meta: Vec<Span<'static>> = words.collect();
        widgets::header(f, area.x, y, area.width, &name, &meta, &[], focused);
        y += 1;
    }
    // while it is edited the field is on the raised surface
    widgets::text_row(f, edit, focused, Rect { x: area.x + 2, y, width: area.width.saturating_sub(3), height: 1 }, hint, if focused { Role::Raised } else { Role::Surface })
}

/// The prompt box of the playground and the arena in its column `area`, with its click
/// regions: the header rule `─ Prompt  raw completion ── no preset ─` on the first row and
/// the prompt on the rows under it (`area.height - 1` of them; `prompt_rows` says how many
/// it needs), wrapped at blanks. When it has more rows than fit, the rows around the cursor
/// show.
pub(super) fn draw_prompt(f: &mut Frame, app: &App, area: Rect) {
    let area = area.intersection(f.area());
    if area.width < 6 || area.height == 0 {
        return;
    }
    let focused = app.focus == Focus::Prompt;
    let mut text = Rect { x: area.x + 2, y: area.y, width: area.width - 3, height: area.height };
    if area.height >= 2 {
        let preset = app.preset_idx.and_then(|i| app.presets.get(i));
        let right = match preset {
            Some(p) => vec![Span::styled(format!("preset {}", p.id), fg(Role::Muted))],
            None => vec![Span::styled("no preset", fg(Role::Faint))],
        };
        widgets::header(f, area.x, area.y, area.width, "Prompt", &[Span::styled("raw completion", fg(Role::Muted))], &right, focused);
        app.regions.borrow_mut().tip(Rect { height: 1, ..area }, Tip::Action(TIP_PROMPT));
        text.y += 1;
        text.height -= 1;
    }
    let w = text.width as usize;
    let edit = &app.input;
    let mut reg = app.regions.borrow_mut();
    reg.tip(text, Tip::Action(TIP_PROMPT));
    let bg = if focused { Role::Raised } else { Role::Surface };
    if focused {
        for y in text.y..text.bottom() {
            f.render_widget(Paragraph::new(Span::styled(" ".repeat(w), on(Role::Text, bg))), Rect { y, height: 1, ..text });
        }
    }
    if edit.text.is_empty() && !focused {
        f.render_widget(Paragraph::new(Span::styled(fit("type a prompt", 13.min(w)), fg(Role::Faint))), Rect { height: 1, ..text });
        reg.hit(Rect { height: 1, ..text }, Hit::Input { which: InputBox::Prompt, x0: text.x, skipped: 0 });
        return;
    }
    let rows = edit_rows(&edit.text, w);
    let at = cursor_col(edit);
    let total: usize = rows.iter().map(|r| r.width).sum();
    // the row the cursor is on: the last one that starts at or before it
    let cur = rows.iter().rposition(|r| r.col <= at).unwrap_or(0);
    let visible = text.height as usize;
    // while it is edited the rows around the cursor show; at rest the prompt's beginning,
    // with the mark that it goes on
    let first = if focused { (cur + 1).saturating_sub(visible).min(rows.len().saturating_sub(visible)) } else { 0 };
    for (i, row) in rows.iter().enumerate().skip(first).take(visible) {
        let y = text.y + (i - first) as u16;
        let more = !focused && i + 1 == first + visible && i + 1 < rows.len();
        let shown = if more {
            // room for a blank and the mark at the end of the row
            let mut kept = String::new();
            let mut used = 0;
            for c in row.text.trim_end().chars() {
                let cw = c.width().unwrap_or(0);
                if used + cw + 2 > w {
                    break;
                }
                kept.push(c);
                used += cw;
            }
            format!("{} {}", kept.trim_end(), glyph::ELLIPSIS)
        } else {
            row.text.clone()
        };
        f.render_widget(Paragraph::new(Span::styled(shown, on(Role::Text, bg))), Rect { y, height: 1, ..text });
        if i + 1 == rows.len() {
            // right of the last row: the end of the text
            reg.hit(Rect { y, height: 1, ..text }, Hit::Input { which: InputBox::Prompt, x0: text.x, skipped: total });
        }
        // on a row: the character under the pointer, or the row's end
        reg.hit(Rect { y, height: 1, width: (row.width as u16 + 1).min(text.width), ..text }, Hit::Input { which: InputBox::Prompt, x0: text.x, skipped: row.col });
    }
    if focused && cur >= first && cur < first + visible {
        let x = text.x + (at - rows[cur].col).min(w.saturating_sub(1)) as u16;
        f.set_cursor_position((x, text.y + (cur - first) as u16));
    }
}
