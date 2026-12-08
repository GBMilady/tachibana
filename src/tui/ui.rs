//! One frame: `draw`, the `Layout` every part of it is placed by (`layout`, the one place
//! that decides where a row is), the two popups that belong to no view (the model's config,
//! the model actions), and the text helpers the views share. The rows around the view are
//! drawn by `chrome.rs`. Colours are never named here: every style comes from a role of the
//! active theme (`theme.rs`).

use super::mouse::{Hit, Overlay, Scroll};
use super::theme::Role;
use super::{arena, chat_view, chrome, eval_view, flag_view, glyph, lab, menu, playground, settings_view, theme, widgets, App, Cols, Density, Layout, View};
use ratatui::layout::Rect;
use ratatui::style::{Modifier, Style};
use ratatui::text::{Line, Span};
use ratatui::widgets::{Block, Paragraph};
use ratatui::Frame;
use unicode_width::{UnicodeWidthChar, UnicodeWidthStr};

pub(super) fn sp(s: impl Into<String>, style: Style) -> Span<'static> {
    Span::styled(s.into(), style)
}

/// Pads or truncates to `w` display columns.
pub(super) fn fit(s: &str, w: usize) -> String {
    let mut out = String::new();
    let mut used = 0;
    for c in s.chars() {
        // a control character of a model's text takes the cell of its picture
        let c = glyph::picture(c);
        let cw = c.width().unwrap_or(0);
        if used + cw > w {
            if w > 0 && used == w {
                out.pop();
                out.push('…');
            } else if used < w {
                out.push('…');
                used += 1;
            }
            break;
        }
        out.push(c);
        used += cw;
    }
    while used < w {
        out.push(' ');
        used += 1;
    }
    out
}

pub(super) fn rfit(s: &str, w: usize) -> String {
    let s: String = s.chars().map(glyph::picture).collect();
    let n = s.width();
    if n >= w {
        fit(&s, w)
    } else {
        format!("{}{}", " ".repeat(w - n), s)
    }
}

pub(super) fn opt(x: Option<f64>, d: usize) -> String {
    x.map(|v| format!("{v:.d$}")).unwrap_or_else(|| "-".into())
}

/// Character-wraps styled segments to `width`, honouring newlines.
pub(super) fn wrap(segs: &[(String, Style)], width: usize) -> Vec<Line<'static>> {
    let width = width.max(1);
    let mut lines: Vec<Line<'static>> = Vec::new();
    let mut cur: Vec<Span<'static>> = Vec::new();
    let mut buf = String::new();
    let mut buf_style = Style::default();
    let mut w = 0usize;
    let flush = |buf: &mut String, style: Style, cur: &mut Vec<Span<'static>>| {
        if !buf.is_empty() {
            cur.push(Span::styled(std::mem::take(buf), style));
        }
    };
    for (text, style) in segs {
        if *style != buf_style {
            flush(&mut buf, buf_style, &mut cur);
            buf_style = *style;
        }
        for c in text.chars() {
            if c == '\n' {
                flush(&mut buf, buf_style, &mut cur);
                lines.push(Line::from(std::mem::take(&mut cur)));
                w = 0;
                continue;
            }
            let c = if c == '\t' { ' ' } else { c };
            let cw = match c.width() {
                Some(cw) if cw > 0 => cw,
                _ => continue, // control or zero-width
            };
            if w + cw > width {
                flush(&mut buf, buf_style, &mut cur);
                lines.push(Line::from(std::mem::take(&mut cur)));
                w = 0;
            }
            buf.push(c);
            w += cw;
        }
    }
    flush(&mut buf, buf_style, &mut cur);
    lines.push(Line::from(cur));
    lines
}

/// Word-wraps styled segments to `width`, honouring newlines. A break falls at a space,
/// which is dropped; a word longer than a line falls back to character wrapping.
pub(super) fn wrap_words(segs: &[(String, Style)], width: usize) -> Vec<Line<'static>> {
    let width = width.max(1);
    let cw = |c: char| c.width().unwrap_or(0);
    let mut lines: Vec<Line<'static>> = Vec::new();
    let mut line: Vec<(char, Style)> = Vec::new();
    let mut w = 0usize;
    let emit = |line: &mut Vec<(char, Style)>, lines: &mut Vec<Line<'static>>| {
        let mut spans: Vec<Span<'static>> = Vec::new();
        let mut buf = String::new();
        let mut style = Style::default();
        for (c, st) in line.drain(..) {
            if st != style && !buf.is_empty() {
                spans.push(Span::styled(std::mem::take(&mut buf), style));
            }
            style = st;
            buf.push(c);
        }
        if !buf.is_empty() {
            spans.push(Span::styled(buf, style));
        }
        lines.push(Line::from(spans));
    };
    let mut spaces: Vec<(char, Style)> = Vec::new();
    let mut word: Vec<(char, Style)> = Vec::new();
    // places the pending spaces + word on the current line or the next
    let place = |spaces: &mut Vec<(char, Style)>, word: &mut Vec<(char, Style)>, line: &mut Vec<(char, Style)>, w: &mut usize, lines: &mut Vec<Line<'static>>| {
        let sw: usize = spaces.iter().map(|(c, _)| cw(*c)).sum();
        let ww: usize = word.iter().map(|(c, _)| cw(*c)).sum();
        if *w + sw + ww <= width {
            line.append(spaces);
            line.append(word);
            *w += sw + ww;
        } else if ww <= width {
            if *w > 0 {
                emit(line, lines);
                spaces.clear();
                *w = 0;
            } else if sw + ww > width {
                spaces.clear();
            }
            *w += spaces.iter().map(|(c, _)| cw(*c)).sum::<usize>() + ww;
            line.append(spaces);
            line.append(word);
        } else {
            // a word wider than the line: character wrap
            for cs in spaces.drain(..).chain(word.drain(..)) {
                let c = cw(cs.0);
                if *w + c > width {
                    emit(line, lines);
                    *w = 0;
                }
                line.push(cs);
                *w += c;
            }
        }
    };
    for (text, style) in segs {
        for c in text.chars() {
            if c == '\n' {
                place(&mut spaces, &mut word, &mut line, &mut w, &mut lines);
                emit(&mut line, &mut lines);
                w = 0;
                continue;
            }
            let c = if c == '\t' { ' ' } else { c };
            if cw(c) == 0 {
                continue; // control or zero-width
            }
            if c == ' ' {
                if !word.is_empty() {
                    place(&mut spaces, &mut word, &mut line, &mut w, &mut lines);
                }
                spaces.push((c, *style));
            } else {
                word.push((c, *style));
            }
        }
    }
    place(&mut spaces, &mut word, &mut line, &mut w, &mut lines);
    emit(&mut line, &mut lines);
    lines
}

/// Where everything is in a frame of this size, or `None` below the minimum size (70x18).
/// The one place that decides it: `draw` calls it once per frame and keeps the result in
/// `App::layout`.
///
/// Rows, top to bottom: the menu bar (1); a blank row under it when the density is roomy
/// and the frame has 40 rows or more; the tabs (1), their info line from 30 rows up unless
/// the density is compact, and the tab rule (1), which is also the top edge of the body;
/// the body; the strip (1); the status row (1). So the chrome takes 5 rows at 80x24 and 6
/// at 120x36 and 200x50.
pub fn layout(area: Rect, density: Density) -> Option<Layout> {
    if area.width < chrome::MIN_W || area.height < chrome::MIN_H {
        return None;
    }
    let tall = density != Density::Compact && area.height >= 30;
    let gap = u16::from(density == Density::Roomy && area.height >= 40);
    let row = |y: u16, height: u16| Rect { x: area.x, y, width: area.width, height };
    let menu = row(area.y, 1);
    let tabs = row(area.y + 1 + gap, 2 + u16::from(tall));
    let status = row(area.bottom() - 1, 1);
    let strip = row(area.bottom() - 2, 1);
    let body = row(tabs.bottom(), strip.y - tabs.bottom());
    Some(Layout { menu, tabs, body, strip, status, tall, cols: Cols::of(area.width) })
}

/// A column rule of a view: `│` down the body at column `x`, joined to the tab rule above
/// the body with `┬` (but under the active tab, whose heavy rule is not broken). A view draws its column rules with this, so the frame's top edge and
/// the view's columns meet. Nothing is drawn over a rule afterwards.
pub(super) fn column_rule(f: &mut Frame, x: u16, body: Rect) {
    let area = f.area();
    if x < body.x || x >= body.right() || x >= area.right() {
        return;
    }
    let style = theme::fg(Role::Rule);
    let buf = f.buffer_mut();
    if body.y > area.y {
        if let Some(cell) = buf.cell_mut((x, body.y - 1)) {
            // the heavy rule under the active tab stays whole: a column that starts under
            // it meets it as it is
            if cell.symbol() != glyph::RULE_HEAVY {
                cell.set_symbol("┬");
                cell.set_style(style);
            }
        }
    }
    for y in body.y..body.bottom().min(area.bottom()) {
        if let Some(cell) = buf.cell_mut((x, y)) {
            cell.set_symbol(glyph::VRULE);
            cell.set_style(style);
        }
    }
}

pub fn draw(f: &mut Frame, app: &mut App) {
    // the theme and depth every `theme::fg` / `theme::on` of this frame answers with
    theme::activate(app.theme, app.depth);
    draw_frame(f, app);
    // whatever a view drew of a model's text: no control character goes to the terminal
    glyph::show_controls(f.buffer_mut());
    if app.glyphs == glyph::GlyphSet::Ascii {
        glyph::to_ascii(f.buffer_mut());
    }
}

fn draw_frame(f: &mut Frame, app: &mut App) {
    let area = f.area();
    app.regions.borrow_mut().clear();
    // the page, in the theme's surface
    f.render_widget(Block::default().style(theme::fg(Role::Text)), area);
    let Some(lay) = layout(area, app.density) else {
        chrome::too_small(f, area);
        return;
    };
    app.layout = lay;
    chrome::menu_bar(f, app, &lay);
    chrome::tabs(f, app, &lay);
    // SEAM (shell to views): every view has one entry point and is handed the whole body;
    // the rest of the frame is in `app.layout`
    match app.view {
        View::Playground => playground::draw(f, app, lay.body),
        View::Arena => arena::draw(f, app, lay.body),
        View::Chat => chat_view::draw(f, app, lay.body),
        View::Eval => eval_view::draw(f, app, lay.body),
        View::Lab => lab::draw(f, app, lay.body),
        View::Settings => settings_view::draw(f, app, lay.body),
    }
    chrome::strip(f, app, &lay);
    chrome::status(f, app, &lay);
    // SEAM (shell to menus): whatever of the menu bar is open, above the page and under the dialogs
    menu::draw_overlays(f, app, area);
    if app.config_view.is_some() {
        draw_config(f, app, area);
    }
    if app.ctx_menu.is_some() {
        draw_ctx_menu(f, app, area);
    }
    if app.flag.dialog.is_some() {
        flag_view::draw_dialog(f, app, area);
    }
    if app.mem_warn.is_some() {
        arena::draw_mem_warn(f, app, area);
    }
    chrome::balloon(f, app);
}

pub(super) fn piece(s: &str, w: usize) -> String {
    let v: String = s.chars().map(|c| if c == '\n' { '¶' } else if c == ' ' { '·' } else if c == '\t' { '→' } else { c }).collect();
    fit(&v, w)
}

/// The keys of the current focus and view (generated from the keymap table).
#[cfg(test)]
pub fn hints(app: &App) -> Vec<super::keymap::Hint> {
    app.hints()
}

/// The model's config, pretty-printed (the model actions' "Show config"): a floating box,
/// the model's name on its border, its keys on its last row.
fn draw_config(f: &mut Frame, app: &App, area: Rect) {
    let Some((model, scroll)) = app.config_view else { return };
    let Some(e) = app.entries.get(model) else { return };
    let text = match &e.cfg {
        Some(c) => serde_json::to_string_pretty(c).unwrap_or_else(|err| format!("cannot show the config: {err}")),
        None => "this model has no readable config.json".to_string(),
    };
    let w = 76u16.min(area.width.saturating_sub(4));
    let h = area.height.saturating_sub(4).max(6);
    let rect = Rect { x: area.x + (area.width - w) / 2, y: area.y + (area.height - h) / 2, width: w, height: h };
    let inside = widgets::boxed(f, rect, &format!("Config  {}", e.id), Role::Muted);
    if inside.width < 4 || inside.height < 3 {
        return;
    }
    // one cell of margin, the text, the gutter for the scrollbar; the last row is the keys
    let body = Rect { x: inside.x + 1, y: inside.y, width: inside.width - 2, height: inside.height - 1 };
    let on = |role: Role| theme::on(role, Role::Raised);
    let tw = body.width as usize;
    let mut lines: Vec<Line> = vec![Line::from(sp(fit(&format!("{}  {}", e.display_name, e.geometry()), tw), on(Role::Text).add_modifier(Modifier::BOLD))), Line::from(sp(fit(&e.dir.display().to_string(), tw), on(Role::Muted)))];
    for l in text.lines() {
        // "key": value, the key as a label
        match l.split_once(": ") {
            Some((k, v)) => lines.push(Line::from(vec![sp(format!("{k}: "), on(Role::Muted)), sp(fit(v, tw.saturating_sub(k.width() + 2)).trim_end().to_string(), on(Role::Text))])),
            None => lines.push(Line::from(sp(l.to_string(), on(Role::Faint)))),
        }
    }
    let total = lines.len();
    let max_scroll = total.saturating_sub(body.height as usize);
    let scroll = scroll.min(max_scroll);
    {
        let mut reg = app.regions.borrow_mut();
        reg.hit(area, Hit::Backdrop(Overlay::Config));
        reg.hit(rect, Hit::OverlayBody(Overlay::Config));
        reg.scroll(area, Scroll::Config(max_scroll));
    }
    f.render_widget(Paragraph::new(lines.into_iter().skip(scroll).collect::<Vec<Line>>()).style(on(Role::Text)), body);
    let keys = Rect { x: body.x, y: inside.bottom() - 1, width: body.width, height: 1 };
    f.render_widget(Paragraph::new(Line::from(sp(fit("↑ ↓ PgUp PgDn scroll   any other key closes", tw), on(Role::Faint)))), keys);
    let gutter = inside.right() - 1;
    widgets::scrollbar(f, app, gutter, body.y, body.height, total, body.height as usize, scroll, Scroll::Config(max_scroll));
    widgets::fill(f, Rect { x: gutter, y: body.y, width: 1, height: body.height }, Role::Raised);
}

/// What can be done with one model: right click its row, or Space. A floating box with
/// the model's id on its border; the cursor row is filled and has the caret.
fn draw_ctx_menu(f: &mut Frame, app: &App, area: Rect) {
    let Some(m) = &app.ctx_menu else { return };
    let w = 24u16.min(area.width.saturating_sub(2));
    let labels = super::keymap::model_action_labels(&app.keymap);
    let h = (labels.len() as u16 + 2).min(area.height);
    let x = m.x.min(area.x + area.width - w);
    let y = m.y.min(area.y + area.height - h);
    let rect = Rect { x, y, width: w, height: h };
    let name = app.entries.get(m.model).map(|e| e.id.clone()).unwrap_or_default();
    let inner = widgets::boxed(f, rect, &name, Role::Muted);
    let mut reg = app.regions.borrow_mut();
    reg.hit(area, Hit::Backdrop(Overlay::Ctx));
    reg.hit(rect, Hit::OverlayBody(Overlay::Ctx));
    let buf = f.buffer_mut();
    for (i, label) in labels.iter().enumerate().take(inner.height as usize) {
        let row = Rect { x: inner.x, y: inner.y + i as u16, width: inner.width, height: 1 };
        reg.hit(row, Hit::CtxItem(i));
        let on_cursor = i == m.sel;
        let bg = if on_cursor { Role::Sel } else { Role::Raised };
        let style = if on_cursor { theme::on(Role::Text, bg).add_modifier(Modifier::BOLD) } else { theme::on(Role::Text, bg) };
        buf.set_stringn(row.x, row.y, fit("", row.width as usize), row.width as usize, style);
        if on_cursor {
            buf.set_stringn(row.x, row.y, glyph::CARET, 1, theme::on(Role::Focus, bg).add_modifier(Modifier::BOLD));
        }
        buf.set_stringn(row.x + 2, row.y, label, row.width.saturating_sub(2) as usize, style);
    }
}
