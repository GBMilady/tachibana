//! Rendering. Palette after the NAVI / server-rack look: obsidian background, crimson LED,
//! cold monitor blue, warm amber, pale CRT ivory.

pub use super::keymap::Hint;
use super::mouse::{Ctl, EvalCol, Hit, InputBox, Overlay, Scroll, CTX_ITEMS};
use super::mouse::LabHit;
use super::{arena, chat_view, flag_view, lab, App, Focus, LineEdit, Pane, View};
use lain_eval::eval::VariantResult;
use lain_eval::registry::{Entry, Support};
use ratatui::layout::{Constraint, Layout, Rect};
use ratatui::style::{Color, Modifier, Style};
use ratatui::text::{Line, Span};
use ratatui::widgets::{Block, Clear, Paragraph};
use ratatui::Frame;
use unicode_width::{UnicodeWidthChar, UnicodeWidthStr};

pub(super) const BG: Color = Color::Rgb(0x0b, 0x08, 0x0c);
pub(super) const CRIMSON: Color = Color::Rgb(0xe0, 0x3e, 0x44);
pub(super) const CRIMSON_DIM: Color = Color::Rgb(0x5e, 0x1c, 0x22);
pub(super) const BLUE: Color = Color::Rgb(0x8c, 0xd4, 0xff);
pub(super) const BLUE_DIM: Color = Color::Rgb(0x52, 0x7c, 0x98);
pub(super) const AMBER: Color = Color::Rgb(0xdf, 0xa8, 0x60);
pub(super) const AMBER_DIM: Color = Color::Rgb(0x7a, 0x5c, 0x34);
pub(super) const IVORY: Color = Color::Rgb(0xfa, 0xf4, 0xf0);
pub(super) const IVORY_DIM: Color = Color::Rgb(0x8c, 0x84, 0x88);
pub(super) const RULE: Color = Color::Rgb(0x2c, 0x22, 0x30);

pub(super) fn st(fg: Color) -> Style {
    Style::default().fg(fg).bg(BG)
}
pub(super) fn bold(fg: Color) -> Style {
    st(fg).add_modifier(Modifier::BOLD)
}
pub(super) fn sp(s: impl Into<String>, style: Style) -> Span<'static> {
    Span::styled(s.into(), style)
}

/// Pads or truncates to `w` display columns.
pub(super) fn fit(s: &str, w: usize) -> String {
    let mut out = String::new();
    let mut used = 0;
    for c in s.chars() {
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
    let n = s.width();
    if n >= w {
        fit(s, w)
    } else {
        format!("{}{}", " ".repeat(w - n), s)
    }
}

pub(super) fn opt(x: Option<f64>, d: usize) -> String {
    x.map(|v| format!("{v:.d$}")).unwrap_or_else(|| "—".into())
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

/// Keeps the most important segments that fit in `width` and returns them in their
/// original order. Each segment is (priority, spans); a lower number is kept first.
pub(super) fn fit_segments(segs: Vec<(u8, Vec<Span<'static>>)>, width: usize) -> Vec<Span<'static>> {
    let widths: Vec<usize> = segs.iter().map(|(_, sp)| sp.iter().map(|s| s.content.width()).sum()).collect();
    let mut order: Vec<usize> = (0..segs.len()).collect();
    order.sort_by_key(|&i| (segs[i].0, i));
    let mut keep = vec![false; segs.len()];
    let mut used = 0;
    for i in order {
        if used + widths[i] <= width {
            keep[i] = true;
            used += widths[i];
        }
    }
    segs.into_iter().zip(keep).filter(|(_, k)| *k).flat_map(|((_, sp), _)| sp).collect()
}

/// A scrollbar on screen column `col`, rows `top..top + len`, for a list of `total` rows of
/// which `visible` show starting at `first`. Drawn (over the panel's right border) only when
/// the content does not fit; a click or a drag on it moves `target`.
#[allow(clippy::too_many_arguments)]
pub(super) fn scrollbar(f: &mut Frame, app: &App, col: u16, top: u16, len: u16, total: usize, visible: usize, first: usize, target: Scroll) {
    let area = f.area();
    if len == 0 || total <= visible || col >= area.x + area.width || top + len > area.y + area.height {
        return;
    }
    // lists that scroll by moving a selection take a row index; the others a first row
    let by_selection = matches!(target, Scroll::Models | Scroll::EvalTable | Scroll::Palette | Scroll::Menu);
    let max = total - visible;
    let thumb = ((len as usize * visible).div_ceil(total)).clamp(1, len as usize);
    let free = len as usize - thumb;
    let start = if max == 0 { 0 } else { (first.min(max) * free + max / 2) / max };
    let buf = f.buffer_mut();
    for i in 0..len as usize {
        let on = i >= start && i < start + thumb;
        if let Some(cell) = buf.cell_mut((col, top + i as u16)) {
            cell.set_symbol(if on { "█" } else { "│" });
            cell.set_style(st(if on { CRIMSON } else { CRIMSON_DIM }));
        }
    }
    app.regions.borrow_mut().hit(Rect { x: col, y: top, width: 1, height: len }, Hit::Scrollbar { target, top, len, max: if by_selection { total - 1 } else { max } });
}

pub(super) fn panel(title: Vec<Span<'static>>, focused: bool) -> Block<'static> {
    Block::bordered()
        .title(Line::from(title))
        .border_style(st(if focused { CRIMSON } else { CRIMSON_DIM }))
        .style(st(IVORY))
}

pub(super) fn lp_color(lp: f32) -> Color {
    if lp > -0.7 {
        IVORY
    } else if lp > -2.3 {
        BLUE
    } else if lp > -4.6 {
        AMBER
    } else {
        CRIMSON
    }
}

pub fn draw(f: &mut Frame, app: &mut App) {
    let area = f.area();
    app.regions.borrow_mut().clear();
    f.render_widget(Block::default().style(st(IVORY)), area);
    if area.width < 70 || area.height < 18 {
        f.render_widget(Paragraph::new("terminal too small (need 70x18)").style(st(CRIMSON)), area);
        return;
    }
    let [top, body, controls, hints] = Layout::vertical([Constraint::Length(1), Constraint::Min(8), Constraint::Length(2), Constraint::Length(1)]).areas(area);
    let side_w = if area.width >= 130 { 44 } else if area.width >= 100 { 38 } else { 30 };
    let [side, main] = Layout::horizontal([Constraint::Length(side_w), Constraint::Min(30)]).areas(body);

    draw_title(f, app, top);
    if app.view == View::Chat {
        // the chat view trades the model browser for the STATE sidebar
        chat_view::draw(f, app, body);
    } else if app.view == View::Lab {
        // the lab trades it for the op browser
        lab::draw(f, app, body);
    } else {
        draw_sidebar(f, app, side);
        match app.view {
            View::Playground => draw_playground(f, app, main),
            View::Arena => arena::draw(f, app, main),
            View::Eval => draw_eval(f, app, main),
            View::Chat | View::Lab => {}
        }
    }
    draw_controls(f, app, controls);
    draw_hints(f, app, hints);
    if app.help {
        draw_help(f, app, area);
    }
    if app.menu.is_some() {
        draw_menu(f, app, area);
    }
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
}

fn draw_title(f: &mut Frame, app: &App, area: Rect) {
    let blink = app.running() && (app.started.elapsed().as_millis() / 300) % 2 == 0;
    let led = if app.running() { if blink { CRIMSON } else { CRIMSON_DIM } } else { CRIMSON_DIM };
    let mut spans = vec![sp(" ● ", st(led)), sp("NAVI", bold(CRIMSON))];
    // five tabs: a narrow terminal drops the product name so the buttons stay reachable
    if area.width >= 90 {
        spans.extend([sp(" // ", st(CRIMSON_DIM)), sp("lain-eval", bold(IVORY)), sp("   ", st(IVORY))]);
    } else {
        spans.push(sp(" ", st(IVORY)));
    }
    let mut x = area.x + spans.iter().map(|s| s.content.width()).sum::<usize>() as u16;
    let mut reg = app.regions.borrow_mut();
    // each button is recorded where it is drawn
    let mut button = |spans: &mut Vec<Span<'static>>, x: &mut u16, text: String, style: Style, hit: Hit| {
        let w = text.width() as u16;
        if *x + w <= area.x + area.width {
            reg.hit(Rect { x: *x, y: area.y, width: w, height: 1 }, hit);
        }
        *x += w;
        spans.push(sp(text, style));
    };
    for (name, v) in [("PLAYGROUND", View::Playground), ("ARENA", View::Arena), ("CHAT", View::Chat), ("EVAL", View::Eval), ("LAB", View::Lab)] {
        let style = if app.view == v { Style::default().fg(BG).bg(CRIMSON).add_modifier(Modifier::BOLD) } else { st(IVORY_DIM) };
        button(&mut spans, &mut x, format!(" {name} "), style, Hit::Tab(v));
    }
    spans.push(sp("  ", st(IVORY)));
    x += 2;
    let busy = app.busy();
    let run_style = Style::default().fg(BG).bg(if busy { CRIMSON } else { AMBER }).add_modifier(Modifier::BOLD);
    button(&mut spans, &mut x, format!(" {} ", app.run_label()), run_style, Hit::RunStop);
    spans.push(sp(" ", st(IVORY)));
    x += 1;
    let menu_style = Style::default().fg(BG).bg(if app.menu.is_some() { BLUE } else { BLUE_DIM }).add_modifier(Modifier::BOLD);
    button(&mut spans, &mut x, " ≡ MENU ".to_string(), menu_style, Hit::MenuButton);
    drop(reg);
    let root = format!("{} ", app.root.display());
    let used: usize = spans.iter().map(|s| s.content.width()).sum();
    if used + root.width() + 2 <= area.width as usize {
        let pad = area.width as usize - used - root.width();
        spans.push(sp(" ".repeat(pad), st(IVORY)));
        spans.push(sp(root, st(BLUE_DIM)));
    }
    f.render_widget(Paragraph::new(Line::from(spans)), area);
}

fn entry_badge(e: &Entry) -> (String, Color) {
    match &e.support {
        Support::Unsupported(_) => ("UNSUP".into(), CRIMSON),
        Support::Warn(_) => (format!("{}!", e.tag()), AMBER),
        Support::Ok => (e.tag().into(), if e.is_moe() { AMBER } else { BLUE }),
    }
}

fn draw_sidebar(f: &mut Frame, app: &App, area: Rect) {
    let detail_h = 12u16.min(area.height.saturating_sub(6));
    let [list_area, detail_area] = Layout::vertical([Constraint::Min(5), Constraint::Length(detail_h)]).areas(area);
    let block = panel(vec![sp(" MODELS ", bold(AMBER)), sp(format!("{} ", app.entries.len()), st(IVORY_DIM))], false);
    let inner = block.inner(list_area);
    f.render_widget(block, list_area);
    let w = inner.width as usize;
    let h = inner.height as usize;
    let n = app.entries.len();
    let arena = app.view == View::Arena;
    // columns right of the name: the arena's A / B / + buttons, then the architecture tag
    let name_w_of = |badge: &str| w.saturating_sub(2 + 1 + if arena { 3 } else { 0 } + 1 + badge.width());
    // three densities, the roomiest that fits: full names wrapped over two lines + a meta
    // line; one name line + meta; one line per model (the selected one keeps its meta line)
    let name_lines = |e: &Entry, cap: usize| -> Vec<String> {
        let nw = name_w_of(&entry_badge(e).0).max(4);
        let mut lines: Vec<String> = wrap_words(&[(e.display_name.clone(), Style::default())], nw).into_iter().map(|l| l.spans.iter().map(|s| s.content.as_ref()).collect::<String>()).collect();
        if lines.len() > cap {
            lines.truncate(cap);
            let last = lines.last_mut().unwrap();
            *last = fit(&format!("{last}…"), nw).trim_end().to_string();
        }
        lines
    };
    let roomy: usize = app.entries.iter().map(|e| name_lines(e, 2).len() + 1).sum();
    let density = if roomy <= h { 3 } else if n * 2 <= h { 2 } else { 1 };
    let rows_of = |i: usize| -> usize {
        match density {
            3 => name_lines(&app.entries[i], 2).len() + 1,
            2 => 2,
            _ => 1 + (i == app.sel) as usize,
        }
    };
    // keep the selection in view
    let mut first = 0;
    loop {
        let used: usize = (first..=app.sel.min(n.saturating_sub(1))).map(rows_of).sum();
        if used <= h || first >= app.sel {
            break;
        }
        first += 1;
    }
    app.regions.borrow_mut().scroll(inner, Scroll::Models);
    let mut lines: Vec<Line> = Vec::new();
    let mut shown = 0usize;
    for (i, e) in app.entries.iter().enumerate().skip(first) {
        let rows = rows_of(i);
        if lines.len() + rows > h && lines.len() + 1 > h {
            break;
        }
        shown += 1;
        let selected = i == app.sel;
        let (badge, bcolor) = entry_badge(e);
        let in_a = arena && app.arena.first().map(|s| s.model == e.id).unwrap_or(false);
        let in_b = arena && app.arena.get(1).map(|s| s.model == e.id).unwrap_or(false);
        let name_w = name_w_of(&badge);
        let name_style = if !e.runnable() { st(IVORY_DIM) } else if selected { bold(IVORY) } else { st(IVORY) };
        let names = if density == 3 { name_lines(e, 2) } else { name_lines(e, 1) };
        let y = inner.y + lines.len() as u16;
        let slot = |on: bool, c: &str| if on { sp(c.to_string(), bold(CRIMSON)) } else { sp(c.to_string(), st(CRIMSON_DIM)) };
        let mut head = vec![sp(if selected { "▸ " } else { "  " }, bold(CRIMSON)), sp(fit(&names[0], name_w), name_style), sp(" ", st(IVORY))];
        if arena {
            // A / B put the model in the first two slots, + adds it as a new slot
            head.push(slot(in_a, "A"));
            head.push(slot(in_b, "B"));
            head.push(sp("+", st(if e.runnable() { BLUE } else { CRIMSON_DIM })));
        }
        head.push(sp(format!(" {badge}"), bold(bcolor)));
        lines.push(Line::from(head));
        for extra in names.iter().skip(1) {
            lines.push(Line::from(vec![sp("  ", st(IVORY)), sp(fit(extra, w.saturating_sub(2)), name_style)]));
        }
        let params = e.params.map(|p| format!("{:.1}M", p as f64 / 1e6)).unwrap_or_else(|| "—".into());
        let meta = format!("{} tps · {} MB · CE {} · {}", opt(e.n64_tps, 1), opt(e.rdram_mb, 2), opt(e.val_ce, 3), params);
        if density >= 2 || selected {
            lines.push(Line::from(vec![sp("  ", st(IVORY)), sp(fit(&meta, w.saturating_sub(2)), st(if selected { BLUE } else { BLUE_DIM }))]));
        }
        {
            let mut reg = app.regions.borrow_mut();
            let height = ((inner.y + lines.len() as u16).min(inner.y + inner.height)).saturating_sub(y);
            reg.hit(Rect { x: inner.x, y, width: inner.width, height }, Hit::Model(i));
            if arena && e.runnable() && height > 0 {
                let sx = inner.x + (2 + name_w + 1) as u16;
                reg.hit(Rect { x: sx, y, width: 1, height: 1 }, Hit::ArenaSlot { model: i, slot: 0 });
                reg.hit(Rect { x: sx + 1, y, width: 1, height: 1 }, Hit::ArenaSlot { model: i, slot: 1 });
                reg.hit(Rect { x: sx + 2, y, width: 1, height: 1 }, Hit::ArenaAdd(i));
            }
        }
    }
    lines.truncate(h);
    if app.entries.is_empty() {
        lines.push(Line::from(sp("no models found", st(CRIMSON))));
        lines.push(Line::from(sp("export some, then press r", st(IVORY_DIM))));
    }
    f.render_widget(Paragraph::new(lines), inner);
    if n > 0 {
        scrollbar(f, app, list_area.x + list_area.width - 1, inner.y, inner.height, n, shown.clamp(1, n), first, Scroll::Models);
    }

    let block = panel(vec![sp(" DETAIL ", bold(AMBER))], false);
    let inner = block.inner(detail_area);
    f.render_widget(block, detail_area);
    let Some(e) = app.selected() else { return };
    let w = inner.width as usize;
    let kv = |k: &str, v: String, c: Color| Line::from(vec![sp(format!("{k:<7}"), st(IVORY_DIM)), sp(fit(&v, w.saturating_sub(7)), st(c))]);
    // the full name, however the list had to shorten it
    let mut lines: Vec<Line> = wrap_words(&[(e.display_name.clone(), bold(IVORY))], w);
    lines.extend([kv("id", e.id.clone(), IVORY), kv("family", e.family.clone(), AMBER), kv("stage", e.stage.clone(), IVORY_DIM), kv("geom", e.geometry(), BLUE)]);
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
        lines.push(kv("quant", feats.join(" · "), BLUE_DIM));
    }
    match &e.support {
        Support::Unsupported(why) => {
            for l in wrap(&[(format!("unsupported: {why}"), st(CRIMSON))], w) {
                lines.push(l);
            }
        }
        Support::Warn(why) => {
            for l in wrap(&[(format!("warning: {why}"), st(AMBER))], w) {
                lines.push(l);
            }
        }
        Support::Ok => {}
    }
    for l in wrap_words(&[(e.notes.clone(), st(IVORY_DIM))], w) {
        lines.push(l);
    }
    f.render_widget(Paragraph::new(lines), inner);
}

/// The stream of one pane as wrapped lines.
fn pane_lines(app: &App, pane: &Pane, width: usize) -> Vec<Line<'static>> {
    let mut segs: Vec<(String, Style)> = Vec::new();
    for (text, special) in &pane.prefix {
        segs.push((text.clone(), st(if *special { AMBER_DIM } else { BLUE_DIM })));
    }
    let shown = pane.shown();
    for t in &pane.toks[..shown] {
        let style = if t.marker {
            bold(CRIMSON)
        } else if t.special {
            st(AMBER)
        } else if app.heat {
            st(lp_color(t.stat.logprob))
        } else {
            st(IVORY)
        };
        segs.push((t.text.clone(), style));
    }
    if pane.active && (pane.done.is_none() || shown < pane.toks.len()) {
        let on = (app.started.elapsed().as_millis() / 400) % 2 == 0;
        segs.push((if on { "▌".into() } else { " ".into() }, st(CRIMSON)));
    }
    wrap_words(&segs, width)
}

/// One output pane. `mark` flags it as the focused arena slot.
pub(super) fn draw_pane(f: &mut Frame, app: &App, idx: usize, area: Rect, placeholder: &str, mark: bool) {
    let pane: &Pane = &app.panes[idx];
    let mut title = vec![sp(if mark { " ▸" } else { " " }, bold(CRIMSON))];
    if pane.title.is_empty() {
        title.push(sp("OUTPUT ", bold(AMBER)));
    } else {
        title.push(sp(format!("{} ", pane.title), bold(AMBER)));
        title.push(sp(format!("{} ", pane.sub), st(BLUE)));
    }
    let block = panel(title, pane.active && pane.done.is_none());
    let inner = block.inner(area);
    f.render_widget(block, area);
    if inner.height < 2 {
        return;
    }
    let [text_area, foot] = Layout::vertical([Constraint::Min(1), Constraint::Length(1)]).areas(inner);
    if !pane.active {
        f.render_widget(Paragraph::new(wrap_words(&[(placeholder.to_string(), st(IVORY_DIM))], text_area.width as usize)), text_area);
        return;
    }
    let lines = pane_lines(app, pane, text_area.width as usize);
    let h = text_area.height as usize;
    let total = lines.len();
    let max_back = total.saturating_sub(h);
    let back = pane.scroll_back.min(max_back);
    app.regions.borrow_mut().scroll(text_area, Scroll::Pane(idx, max_back));
    let start = total.saturating_sub(h + back);
    let view: Vec<Line> = lines.into_iter().skip(start).take(h).collect();
    f.render_widget(Paragraph::new(view), text_area);
    scrollbar(f, app, area.x + area.width - 1, text_area.y, text_area.height, total, h, start, Scroll::Pane(idx, max_back));

    // the footer keeps what matters most when the pane is narrow: speed, token count, why
    // it stopped, then the N64 rate, the scroll mark and last the prompt timing
    let shown = pane.toks[..pane.shown()].iter().filter(|t| !t.marker).count();
    let total = pane.gen_count();
    let mut segs: Vec<(u8, Vec<Span<'static>>)> = vec![(0, vec![sp(format!("{:.0} tok/s Mac", pane.mac_tps), bold(BLUE))])];
    if let Some(tps) = pane.n64_tps {
        segs.push((3, vec![sp(format!(" · N64 {tps:.1} tok/s"), st(if app.n64_pace { AMBER } else { IVORY_DIM }))]));
    }
    let mut count = vec![sp(format!(" · {shown}"), st(IVORY))];
    if shown < total {
        count.push(sp(format!("/{total}"), st(IVORY_DIM)));
    }
    count.push(sp(" tok", st(IVORY_DIM)));
    segs.push((1, count));
    if let Some((n, secs, dropped)) = pane.prime {
        let mut v = vec![sp(format!(" · prompt {n} tok in {:.0} ms", secs * 1e3), st(IVORY_DIM))];
        if dropped > 0 {
            v.push(sp(format!(" ({dropped} dropped)"), st(CRIMSON)));
        }
        segs.push((5, v));
    }
    if let Some(r) = pane.done {
        if shown >= total {
            segs.push((2, vec![sp(format!(" · {}", r.label()), st(AMBER))]));
        }
    }
    if back > 0 {
        segs.push((4, vec![sp(format!(" · ↑{back}"), st(CRIMSON))]));
    }
    f.render_widget(Paragraph::new(Line::from(fit_segments(segs, foot.width as usize))), foot);
    flag_view::draw_pane_markers(f, app, idx, area);
}

/// Draws a one-line text box and returns the display columns scrolled off its left edge
/// (a click needs it to find the cursor position).
pub(super) fn draw_input(f: &mut Frame, label: Vec<Span<'static>>, edit: &LineEdit, focused: bool, area: Rect, hint: &str) -> usize {
    let block = panel(label, focused);
    let inner = block.inner(area);
    f.render_widget(block, area);
    let w = inner.width as usize;
    if w < 4 {
        return 0;
    }
    if edit.text.is_empty() && !focused {
        f.render_widget(Paragraph::new(sp(hint.to_string(), st(IVORY_DIM))), inner);
        return 0;
    }
    // one display line; newlines shown as ⏎; scroll so the cursor stays visible
    let disp = |s: &str| s.replace('\n', "⏎").replace('\t', " ");
    let before = disp(&edit.text[..edit.cursor]);
    let after = disp(&edit.text[edit.cursor..]);
    let bw = before.width();
    let skip = if bw + 1 > w { bw + 1 - w } else { 0 };
    let mut shown = String::new();
    let mut used = 0usize;
    let mut skipped = 0usize;
    for c in before.chars().chain(after.chars()) {
        let cw = c.width().unwrap_or(0);
        if skipped < skip {
            skipped += cw;
            continue;
        }
        if used + cw > w {
            break;
        }
        shown.push(c);
        used += cw;
    }
    f.render_widget(Paragraph::new(sp(shown, st(IVORY))), inner);
    if focused {
        let x = inner.x + (bw.saturating_sub(skipped.min(bw))).min(w.saturating_sub(1)) as u16;
        f.set_cursor_position((x, inner.y));
    }
    skipped
}

/// The prompt box of the playground and arena, with its click region.
pub(super) fn draw_prompt(f: &mut Frame, app: &App, area: Rect) {
    let skipped = draw_input(f, prompt_label(app), &app.input, app.focus == Focus::Prompt, area, "click or press i to type a prompt");
    app.regions.borrow_mut().hit(area, Hit::Input { which: InputBox::Prompt, x0: area.x + 1, skipped });
}

fn prompt_label(app: &App) -> Vec<Span<'static>> {
    let mut v = vec![sp(" PROMPT ", bold(AMBER)), sp("RAW COMPLETION ", st(BLUE))];
    if let Some(i) = app.preset_idx {
        if let Some(p) = app.presets.get(i) {
            v.push(sp(format!("[{}] ", p.id), st(IVORY_DIM)));
        }
    }
    v
}

fn draw_playground(f: &mut Frame, app: &App, area: Rect) {
    let [out, input] = Layout::vertical([Constraint::Min(5), Constraint::Length(3)]).areas(area);
    draw_pane(
        f,
        app,
        0,
        out,
        "Pick a model (↑ ↓ or click), press Enter or ▶ RUN to generate from the prompt below.\ni edits the prompt · [ ] cycle the built-in prompts · c opens the multi-turn Lain-at-NAVI chat\nq FP32 ↔ N64-QAT · k MoE top-k · n N64 speed simulation · h logprob heat · ? all keys · F1 menu",
        false,
    );
    draw_prompt(f, app, input);
}

pub(super) fn piece(s: &str, w: usize) -> String {
    let v: String = s.chars().map(|c| if c == '\n' { '⏎' } else if c == ' ' { '·' } else if c == '\t' { '→' } else { c }).collect();
    fit(&v, w)
}

pub(super) fn bar(frac: f64, w: usize) -> String {
    let n = (frac.clamp(0.0, 1.0) * w as f64).round() as usize;
    format!("{}{}", "█".repeat(n), "░".repeat(w - n.min(w)))
}

fn draw_eval(f: &mut Frame, app: &App, area: Rect) {
    let ev = &app.eval;
    let [table, detail, files] = Layout::vertical([Constraint::Min(8), Constraint::Length(16.min(area.height / 2)), Constraint::Length(3)]).areas(area);
    let block = panel(vec![sp(" EVAL SUITE ", bold(AMBER)), sp("exact CE / PPL · ReLU² sparsity · MoE expert load ", st(IVORY_DIM))], ev.running);
    let inner = block.inner(table);
    f.render_widget(block, table);
    let w = inner.width as usize;
    let mut lines: Vec<Line> = Vec::new();
    let frac = if ev.total > 0 { ev.done as f64 / ev.total as f64 } else { 0.0 };
    let pw = w.saturating_sub(30).min(40);
    if ev.running || !ev.results.is_empty() {
        lines.push(Line::from(vec![
            sp(bar(frac, pw), st(if ev.running { CRIMSON } else { CRIMSON_DIM })),
            sp(format!(" {:>3.0}% ", frac * 100.0), bold(IVORY)),
            sp(fit(&ev.label, w.saturating_sub(pw + 7)), st(IVORY_DIM)),
        ]));
    } else {
        lines.push(Line::from(sp("Enter or ▶ RUN EVAL scores every model × {FP32, N64-QAT, MoE k} over eval_prompts.json and any added files.", st(IVORY_DIM))));
    }
    if let Some(e) = &ev.error {
        for l in wrap_words(&[(format!("error: {e}"), st(CRIMSON))], w) {
            lines.push(l);
        }
    }
    // the header row: every column title is a sort button
    let nw = w.saturating_sub(13 + 9 * 7 + 2).clamp(12, 30);
    let cols: [(EvalCol, usize, bool); 9] = [
        (EvalCol::Model, nw, false),
        (EvalCol::Variant, 12, false),
        (EvalCol::Ce, 8, true),
        (EvalCol::ValCe, 8, true),
        (EvalCol::Ppl, 8, true),
        (EvalCol::Relu, 8, true),
        (EvalCol::N64, 8, true),
        (EvalCol::Rdram, 8, true),
        (EvalCol::Mac, 8, true),
    ];
    let head_y = inner.y + lines.len() as u16;
    let mut head = vec![sp("  ", st(IVORY_DIM))];
    let mut x = inner.x + 2;
    for (col, cw, right) in cols {
        let mark = match app.eval_sort {
            Some((c, desc)) if c == col => if desc { "▼" } else { "▲" },
            _ => "",
        };
        let text = format!("{}{mark}", col.label());
        let cell = if right { rfit(&text, cw) } else { fit(&text, cw) };
        if head_y < inner.y + inner.height && x + cw as u16 <= inner.x + inner.width {
            app.regions.borrow_mut().hit(Rect { x, y: head_y, width: cw as u16, height: 1 }, Hit::EvalHeader(col));
        }
        head.push(sp(cell, if mark.is_empty() { st(IVORY_DIM) } else { bold(AMBER) }));
        head.push(sp(" ", st(IVORY_DIM)));
        x += cw as u16 + 1;
    }
    lines.push(Line::from(head));
    let order = app.eval_order();
    let rows = (inner.height as usize).saturating_sub(lines.len());
    let sel_pos = order.iter().position(|&i| i == ev.sel).unwrap_or(0);
    let first = if sel_pos >= rows && rows > 0 { sel_pos + 1 - rows } else { 0 };
    let best = ev.results.iter().filter(|r| r.quant != "FP32").map(|r| r.ce).fold(f64::INFINITY, f64::min);
    app.regions.borrow_mut().scroll(inner, Scroll::EvalTable);
    let body_y = inner.y + lines.len() as u16;
    for (line, &i) in order.iter().skip(first).take(rows).enumerate() {
        let r = &ev.results[i];
        let sel = i == ev.sel;
        app.regions.borrow_mut().hit(Rect { x: inner.x, y: body_y + line as u16, width: inner.width, height: 1 }, Hit::EvalRow(i));
        let base = if sel { bold(IVORY) } else { st(IVORY) };
        lines.push(Line::from(vec![
            sp(if sel { "▸ " } else { "  " }, bold(CRIMSON)),
            sp(fit(&r.model_id, nw), base),
            sp(format!(" {}", fit(&r.variant, 12)), st(if r.quant == "FP32" { BLUE_DIM } else { AMBER })),
            sp(format!(" {:>8.4}", r.ce), if r.ce == best { bold(CRIMSON) } else { base }),
            // the training run's own validation CE, for scale: a different, far larger set
            sp(format!(" {}", rfit(&opt(r.val_ce, 4), 8)), st(IVORY_DIM)),
            sp(format!(" {}", rfit(&format!("{:.1}", r.ppl), 8)), base),
            sp(format!(" {}", rfit(&opt(r.relu2_active_pct, 2), 8)), st(BLUE)),
            sp(format!(" {}", rfit(&opt(r.n64_tps, 1), 8)), st(AMBER)),
            sp(format!(" {}", rfit(&opt(r.rdram_mb, 2), 8)), st(IVORY_DIM)),
            sp(format!(" {:>8.0}", r.mac_tps), st(IVORY_DIM)),
        ]));
    }
    f.render_widget(Paragraph::new(lines), inner);
    scrollbar(f, app, table.x + table.width - 1, body_y, rows as u16, order.len(), rows, first, Scroll::EvalTable);

    let sel: Option<&VariantResult> = ev.results.get(ev.sel);
    let title = match sel {
        Some(r) => vec![sp(" DETAIL ", bold(AMBER)), sp(format!("{} · {} ", r.model_id, r.variant), st(BLUE))],
        None => vec![sp(" DETAIL ", bold(AMBER))],
    };
    let block = panel(title, false);
    let inner = block.inner(detail);
    f.render_widget(block, detail);
    let w = inner.width as usize;
    let mut lines: Vec<Line> = Vec::new();
    if let Some(r) = sel {
        let per: Vec<String> = r.prompts.iter().map(|p| format!("{} {:.3}", p.id, p.ce)).collect();
        for l in wrap_words(&[(format!("CE by prompt: {}", per.join(" · ")), st(IVORY_DIM))], w) {
            lines.push(l);
        }
        if let Some(v) = r.val_ce {
            lines.push(Line::from(sp(format!("training val CE {v:.4} (the training run's validation set; this suite's CE is over the prompts above)"), st(IVORY_DIM))));
        }
        let bw = w.saturating_sub(22).min(48);
        if let Some(load) = &r.expert_load {
            let total: u64 = load.iter().sum::<u64>().max(1);
            let max = load.iter().copied().max().unwrap_or(1).max(1);
            lines.push(Line::from(sp(
                format!("expert load, top-{} · per-layer share min {}% / max {}% (uniform {:.1}%)", r.top_k.unwrap_or(0), opt(r.expert_share_min.map(|x| x * 100.0), 1), opt(r.expert_share_max.map(|x| x * 100.0), 1), 100.0 / load.len() as f64),
                st(AMBER),
            )));
            for (e, &c) in load.iter().enumerate() {
                lines.push(Line::from(vec![
                    sp(format!("  E{e:<2} "), st(IVORY_DIM)),
                    sp(bar(c as f64 / max as f64, bw), st(CRIMSON)),
                    sp(format!(" {:>5.1}%", 100.0 * c as f64 / total as f64), st(IVORY)),
                ]));
            }
        }
        // per-layer ReLU² for every architecture: on a MoE, over the experts the router picked
        if r.relu2_active_pct.is_some() {
            lines.push(Line::from(sp(
                if r.expert_load.is_some() { "ReLU² active neurons by layer (hidden units of the selected experts with activation > 0)" } else { "ReLU² active neurons by layer (ternary / main hidden units with activation > 0)" },
                st(AMBER),
            )));
            for (i, a) in r.relu2_active_pct_by_layer.iter().enumerate() {
                if let Some(a) = a {
                    lines.push(Line::from(vec![sp(format!("  L{i:<2} "), st(IVORY_DIM)), sp(bar(a / 100.0, bw), st(BLUE)), sp(format!(" {a:>5.1}%"), st(IVORY))]));
                }
            }
        }
        if let Some(b) = r.block_active_pct {
            lines.push(Line::from(sp(format!("block-sparse: {b:.1}% of blocks active after the top-K cap"), st(BLUE))));
        }
    } else {
        lines.push(Line::from(sp("results appear here; ↑ ↓ or a click select a row, a click on a column title sorts", st(IVORY_DIM))));
    }
    let total = lines.len();
    let max_scroll = total.saturating_sub(inner.height as usize);
    let scroll = app.eval_detail_scroll.min(max_scroll);
    app.regions.borrow_mut().scroll(inner, Scroll::EvalDetail(max_scroll));
    f.render_widget(Paragraph::new(lines.into_iter().skip(scroll).collect::<Vec<Line>>()), inner);
    scrollbar(f, app, detail.x + detail.width - 1, inner.y, inner.height, total, inner.height as usize, scroll, Scroll::EvalDetail(max_scroll));

    if app.focus == Focus::Path {
        let skipped = draw_input(f, vec![sp(" ADD EVAL FILE ", bold(AMBER)), sp(".txt / .jsonl / .json ", st(IVORY_DIM))], &app.path_input, true, files, "");
        app.regions.borrow_mut().hit(files, Hit::Input { which: InputBox::Path, x0: files.x + 1, skipped });
    } else {
        let block = panel(vec![sp(" FILES ", bold(AMBER)), sp("click or f to add ", st(IVORY_DIM))], false);
        let inner = block.inner(files);
        f.render_widget(block, files);
        app.regions.borrow_mut().hit(files, Hit::EvalFiles);
        let mut s = "eval_prompts.json".to_string();
        for p in &ev.files {
            s.push_str(&format!(" + {}", p.file_name().map(|x| x.to_string_lossy().into_owned()).unwrap_or_default()));
        }
        let mut segs: Vec<(u8, Vec<Span<'static>>)> = Vec::new();
        if let Some((md, _)) = &ev.report {
            // the report path matters most: keep its tail when the line is short
            let text = format!("report → {} (+ .json)", md.display());
            let room = inner.width as usize;
            let chars: Vec<char> = text.chars().collect();
            let shown: String = if text.width() > room && room > 12 { format!("report → …{}", chars[chars.len().saturating_sub(room - 11)..].iter().collect::<String>()) } else { text };
            segs.push((0, vec![sp(shown, st(BLUE))]));
            segs.push((1, vec![sp(format!("   {s}"), st(IVORY))]));
        } else {
            segs.push((0, vec![sp(s, st(IVORY))]));
        }
        f.render_widget(Paragraph::new(Line::from(fit_segments(segs, inner.width as usize))), inner);
    }
}

fn draw_controls(f: &mut Frame, app: &App, area: Rect) {
    let [l1, l2] = Layout::vertical([Constraint::Length(1), Constraint::Length(1)]).areas(area);
    let chat = app.view == View::Chat;
    let random = app.seed_random[app.view_idx()];
    // only what the current view uses: the eval suite scores every variant itself, the
    // chat has no heat colouring, and top-k only exists on a MoE
    let moe = |id: Option<&str>| id.and_then(|id| app.entry(id)).map(|e| e.is_moe()).unwrap_or(false);
    let has_k = match app.view {
        View::Arena => app.arena.iter().any(|s| moe(Some(s.model.as_str()))) || app.selected().map(|e| e.is_moe()).unwrap_or(false),
        _ => app.selected().map(|e| e.is_moe()).unwrap_or(false),
    };
    let mut spans: Vec<Span> = Vec::new();
    let mut x = l1.x;
    let mut reg = app.regions.borrow_mut();
    let mut ctl = |spans: &mut Vec<Span<'static>>, x: &mut u16, key: &str, value: String, color: Color, key_hit: Ctl, value_hit: Ctl| {
        let k = format!(" {key} ");
        let v = format!(" {value}  ");
        let (kw, vw) = (k.width() as u16, v.width() as u16);
        if *x + kw + vw > l1.x + l1.width {
            return;
        }
        reg.hit(Rect { x: *x, y: l1.y, width: kw, height: 1 }, Hit::Ctl(key_hit));
        // the trailing gap belongs to nothing, so neighbours do not touch
        reg.hit(Rect { x: *x + kw, y: l1.y, width: vw.saturating_sub(1), height: 1 }, Hit::Ctl(value_hit));
        *x += kw + vw;
        spans.push(sp(k, Style::default().fg(BG).bg(AMBER_DIM)));
        spans.push(sp(v, bold(color)));
    };
    if app.view == View::Lab {
        drop(ctl);
        drop(reg);
        lab::draw_controls(f, app, l1);
    } else if app.view == View::Eval {
        drop(ctl);
        drop(reg);
        spans.push(sp(" the eval suite scores every model in FP32 and N64-QAT (and MoE k); sampling controls do not apply here", st(IVORY_DIM)));
    } else {
        ctl(&mut spans, &mut x, "c", "chat".into(), if chat { AMBER } else { IVORY_DIM }, Ctl::Chat, Ctl::Chat);
        ctl(&mut spans, &mut x, "t", format!("temp {:.1}", app.temperature), IVORY, Ctl::Temp, Ctl::Temp);
        ctl(&mut spans, &mut x, "p", format!("top-p {:.2}", app.top_p), IVORY, Ctl::TopP, Ctl::TopP);
        ctl(&mut spans, &mut x, "m", if chat { format!("reply {}", app.chat.conv.cfg.reply_budget()) } else { format!("max {}", app.max_tokens) }, IVORY, Ctl::Max, Ctl::Max);
        // the key chip switches random / fixed; the value steps the seed (which pins it)
        ctl(&mut spans, &mut x, "z", if random { "seed rnd".into() } else { format!("seed {}", app.seed) }, if random { AMBER } else { IVORY }, Ctl::SeedMode, Ctl::Seed);
        ctl(&mut spans, &mut x, "q", app.quant().label().to_string(), if app.qat { CRIMSON } else { BLUE }, Ctl::Quant, Ctl::Quant);
        if has_k {
            let k_text = match app.selected().and_then(|e| app.eff_k(e)) {
                Some(k) => format!("top-k {k}{}", if app.k_override.is_none() { " native" } else { "" }),
                None => match app.k_override {
                    Some(k) => format!("top-k {k}"),
                    None => "top-k native".into(),
                },
            };
            ctl(&mut spans, &mut x, "k", k_text, if app.k_override.is_some() { AMBER } else { IVORY }, Ctl::TopK, Ctl::TopK);
        }
        ctl(&mut spans, &mut x, "n", if app.n64_pace { "N64 speed ON".into() } else { "N64 speed off".into() }, if app.n64_pace { AMBER } else { IVORY_DIM }, Ctl::Pace, Ctl::Pace);
        if !chat {
            ctl(&mut spans, &mut x, "h", if app.heat { "heat on".into() } else { "heat off".into() }, if app.heat { AMBER } else { IVORY_DIM }, Ctl::Heat, Ctl::Heat);
        }
        drop(ctl);
        drop(reg);
    }
    if app.view != View::Lab {
        f.render_widget(Paragraph::new(Line::from(spans)), l1);
    }
    f.render_widget(Paragraph::new(Line::from(vec![sp(" ▸ ", st(CRIMSON)), sp(fit(&app.status, (l2.width as usize).saturating_sub(3)), st(IVORY_DIM))])), l2);
    // the memory guard, at the right end when the status leaves room: the policy in force
    // and reserved / available memory, from the last `resources` snapshot
    if let Some((text, loose)) = app.mem_line().filter(|_| app.view != View::Lab) {
        let w = text.width() as u16 + 2;
        if app.status.width() as u16 + 3 + w + 2 <= l2.width {
            let r = Rect { x: l2.x + l2.width - w, y: l2.y, width: w, height: 1 };
            f.render_widget(Paragraph::new(sp(format!(" {text} "), st(if loose { AMBER } else { BLUE_DIM }))), r);
            app.regions.borrow_mut().hit(r, Hit::Lab(LabHit::Mem));
        }
    }
}

/// The hints for the current focus and view (generated from the keymap table).
pub fn hints(app: &App) -> Vec<Hint> {
    app.hints()
}

fn draw_hints(f: &mut Frame, app: &App, area: Rect) {
    let mut spans: Vec<Span> = vec![sp(" ", st(BLUE_DIM))];
    let mut x = area.x + 1;
    let mut all = hints(app);
    // the menu and mouse entries close the line and always fit; the others fill what is
    // left, most important first, and an ellipsis marks what was dropped
    let tail = all.split_off(all.len().saturating_sub(2));
    let width = |h: &Hint| (h.keys.width() + 1 + h.label.width()) as u16;
    let tail_w: u16 = tail.iter().map(|h| width(h) + 3).sum();
    let end = (area.x + area.width).saturating_sub(tail_w + 2);
    let mut reg = app.regions.borrow_mut();
    let mut put = |spans: &mut Vec<Span<'static>>, x: &mut u16, h: &Hint| {
        let w = width(h);
        if let Some((code, mods)) = h.key {
            if *x + w <= area.x + area.width {
                reg.hit(Rect { x: *x, y: area.y, width: w, height: 1 }, Hit::Hint(code, mods));
            }
        }
        spans.push(sp(h.keys.to_string(), bold(BLUE)));
        spans.push(sp(format!(" {}", h.label), st(BLUE_DIM)));
        *x += w;
    };
    let mut dropped = false;
    for h in &all {
        if x + width(h) > end {
            dropped = true;
            break;
        }
        put(&mut spans, &mut x, h);
        spans.push(sp(" · ", st(RULE)));
        x += 3;
    }
    if dropped {
        spans.push(sp("… ", st(BLUE_DIM)));
        x += 2;
    }
    for (i, h) in tail.iter().enumerate() {
        if i > 0 {
            spans.push(sp(" · ", st(RULE)));
            x += 3;
        }
        put(&mut spans, &mut x, h);
    }
    drop(put);
    drop(reg);
    f.render_widget(Paragraph::new(Line::from(spans)), area);
}

fn draw_help(f: &mut Frame, app: &App, area: Rect) {
    let rows = app.help_rows();
    let w = 84u16.min(area.width.saturating_sub(4));
    let h = (rows.len() as u16 + 4).min(area.height.saturating_sub(2));
    let rect = Rect { x: area.x + (area.width - w) / 2, y: area.y + (area.height - h) / 2, width: w, height: h };
    f.render_widget(Clear, rect);
    let block = panel(vec![sp(" KEYS ", bold(AMBER)), sp("any key or a click outside closes · wheel scrolls ", st(IVORY_DIM))], true);
    let inner = block.inner(rect);
    f.render_widget(block, rect);
    let mut lines = vec![Line::from("")];
    for (k, d) in rows {
        lines.push(Line::from(vec![sp(format!("  {k:<8}"), bold(AMBER)), sp(fit(d, (inner.width as usize).saturating_sub(10)), st(IVORY))]));
    }
    let total = lines.len();
    let max_scroll = total.saturating_sub(inner.height as usize);
    let scroll = app.help_scroll.min(max_scroll);
    {
        let mut reg = app.regions.borrow_mut();
        reg.hit(area, Hit::Backdrop(Overlay::Help));
        reg.hit(rect, Hit::OverlayBody(Overlay::Help));
        reg.scroll(area, Scroll::Help(max_scroll));
    }
    f.render_widget(Paragraph::new(lines.into_iter().skip(scroll).collect::<Vec<Line>>()), inner);
    scrollbar(f, app, rect.x + rect.width - 1, inner.y, inner.height, total, inner.height as usize, scroll, Scroll::Help(max_scroll));
}

/// The model's config, pretty-printed (the context menu's "Show config").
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
    f.render_widget(Clear, rect);
    let block = panel(vec![sp(" CONFIG ", bold(AMBER)), sp(format!("{} ", e.id), st(BLUE)), sp("↑↓ PgUp PgDn scroll · any other key closes ", st(IVORY_DIM))], true);
    let inner = block.inner(rect);
    f.render_widget(block, rect);
    let mut lines: Vec<Line> = vec![Line::from(sp(format!("{}  ·  {}", e.display_name, e.geometry()), bold(IVORY))), Line::from(sp(e.dir.display().to_string(), st(IVORY_DIM)))];
    for l in text.lines() {
        // "key": value, with the key in amber
        match l.split_once(": ") {
            Some((k, v)) => lines.push(Line::from(vec![sp(format!("{k}: "), st(AMBER)), sp(fit(v, (inner.width as usize).saturating_sub(k.width() + 2)).trim_end().to_string(), st(IVORY))])),
            None => lines.push(Line::from(sp(l.to_string(), st(IVORY_DIM)))),
        }
    }
    let total = lines.len();
    let max_scroll = total.saturating_sub(inner.height as usize);
    let scroll = scroll.min(max_scroll);
    {
        let mut reg = app.regions.borrow_mut();
        reg.hit(area, Hit::Backdrop(Overlay::Config));
        reg.hit(rect, Hit::OverlayBody(Overlay::Config));
        reg.scroll(area, Scroll::Config(max_scroll));
    }
    f.render_widget(Paragraph::new(lines.into_iter().skip(scroll).collect::<Vec<Line>>()), inner);
    scrollbar(f, app, rect.x + rect.width - 1, inner.y, inner.height, total, inner.height as usize, scroll, Scroll::Config(max_scroll));
}

/// What can be done with one model: right click its row, or Space.
fn draw_ctx_menu(f: &mut Frame, app: &App, area: Rect) {
    let Some(m) = &app.ctx_menu else { return };
    let w = 24u16.min(area.width.saturating_sub(2));
    let h = (CTX_ITEMS.len() as u16 + 2).min(area.height);
    let x = m.x.min(area.x + area.width - w);
    let y = m.y.min(area.y + area.height - h);
    let rect = Rect { x, y, width: w, height: h };
    f.render_widget(Clear, rect);
    let name = app.entries.get(m.model).map(|e| e.id.clone()).unwrap_or_default();
    let block = panel(vec![sp(format!(" {} ", fit(&name, (w as usize).saturating_sub(4)).trim_end()), bold(AMBER))], true);
    let inner = block.inner(rect);
    f.render_widget(block, rect);
    let mut reg = app.regions.borrow_mut();
    reg.hit(area, Hit::Backdrop(Overlay::Ctx));
    reg.hit(rect, Hit::OverlayBody(Overlay::Ctx));
    let mut lines: Vec<Line> = Vec::new();
    for (i, label) in CTX_ITEMS.iter().enumerate().take(inner.height as usize) {
        reg.hit(Rect { x: inner.x, y: inner.y + i as u16, width: inner.width, height: 1 }, Hit::CtxItem(i));
        let style = if i == m.sel { Style::default().fg(BG).bg(AMBER) } else { st(IVORY) };
        lines.push(Line::from(sp(fit(&format!(" {label}"), inner.width as usize), style)));
    }
    drop(reg);
    f.render_widget(Paragraph::new(lines), inner);
}

/// The actions menu, hanging from its title-bar button.
fn draw_menu(f: &mut Frame, app: &App, area: Rect) {
    let items = app.menu_items();
    let sel = app.menu.unwrap_or(0).min(items.len().saturating_sub(1));
    let anchor = app.regions.borrow().find(&Hit::MenuButton);
    let w = 46u16.min(area.width.saturating_sub(2));
    let h = (items.len() as u16 + 2).min(area.height.saturating_sub(2));
    let x = anchor.map(|r| r.x).unwrap_or(area.x + 2).min(area.x + area.width - w);
    let rect = Rect { x, y: area.y + 1, width: w, height: h };
    f.render_widget(Clear, rect);
    let block = panel(vec![sp(" MENU ", bold(AMBER)), sp("click or Enter · Esc closes ", st(IVORY_DIM))], true);
    let inner = block.inner(rect);
    f.render_widget(block, rect);
    let rows = inner.height as usize;
    let first = if sel >= rows { sel + 1 - rows } else { 0 };
    let iw = inner.width as usize;
    let mut reg = app.regions.borrow_mut();
    reg.hit(area, Hit::Backdrop(Overlay::Menu));
    reg.hit(rect, Hit::OverlayBody(Overlay::Menu));
    reg.scroll(area, Scroll::Menu);
    // the button stays live under the backdrop so a second click closes the menu
    if let Some(r) = anchor {
        reg.hit(r, Hit::MenuButton);
    }
    let mut lines: Vec<Line> = Vec::new();
    for (line, (i, it)) in items.iter().enumerate().skip(first).take(rows).enumerate() {
        reg.hit(Rect { x: inner.x, y: inner.y + line as u16, width: inner.width, height: 1 }, Hit::MenuItem(i));
        let kw = it.key.width();
        let label = fit(&format!(" {}", it.label), iw.saturating_sub(kw + 2));
        let (ls, ks) = if i == sel { (Style::default().fg(BG).bg(AMBER), Style::default().fg(BG).bg(AMBER).add_modifier(Modifier::BOLD)) } else { (st(IVORY), bold(BLUE)) };
        lines.push(Line::from(vec![sp(label, ls), sp(format!(" {} ", it.key), ks)]));
    }
    drop(reg);
    f.render_widget(Paragraph::new(lines), inner);
    scrollbar(f, app, rect.x + rect.width - 1, inner.y, inner.height, items.len(), rows, first, Scroll::Menu);
}
