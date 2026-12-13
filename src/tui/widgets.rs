//! The parts every view is drawn with, so that a section title, a strip, a balloon or a
//! dialog looks and behaves the same wherever it is. Colours are roles (`theme`), and the
//! glyphs of the chrome have names (`glyph`).
//!
//! Conventions. `x` is always the **caret column** of a column of the page: the cell that
//! holds `▸` for the focused title and for the cursor row; text starts two cells right of
//! it. Only what floats above the page (a menu, a balloon, a dialog) gets a box, on the
//! `Raised` surface. Nothing here draws outside the frame, whatever it is asked.
//!
//! Text handed in as spans is styled by the caller: `theme::fg(role)` on the page,
//! `theme::on(role, Role::Raised)` inside a box or a bar.

use super::mouse::{Hit, Scroll, Tip};
use super::theme::{self, fg, on, Role};
use super::{glyph, App, Focus};
use ratatui::layout::Rect;
use ratatui::style::{Modifier, Style};
use ratatui::text::{Line, Span};
use ratatui::widgets::Clear;
use ratatui::Frame;
use unicode_width::UnicodeWidthStr;

/// Writes `s` at (x, y), cut at column `end` and at the frame. Returns the column after it.
fn put(f: &mut Frame, x: u16, y: u16, s: &str, style: Style, end: u16) -> u16 {
    let area = f.area();
    let end = end.min(area.right());
    if y < area.y || y >= area.bottom() || x < area.x || x >= end {
        return x;
    }
    f.buffer_mut().set_stringn(x, y, s, (end - x) as usize, style).0
}

/// One row of editable text, the one drawing of a one-line text field (the chat's message
/// and the value a State row edits, the eval view's file box, the lab's edit box): on the
/// surface `bg` (a field that is being edited stands on the raised one), the text scrolled
/// so that the text cursor stays in view, a newline shown as `¶`. The cursor is the
/// terminal's own, with `▌` drawn where it stands at the end of the text. Empty, the row
/// shows `hint` as a placeholder. Returns the display columns scrolled off the left edge:
/// a click needs it, with the row's first column, to find the position in the text.
pub fn text_row(f: &mut Frame, edit: &super::LineEdit, focused: bool, area: Rect, hint: &str, bg: Role) -> usize {
    use unicode_width::UnicodeWidthChar;
    let w = area.width as usize;
    let end = area.right();
    if w < 2 || area.height == 0 {
        return 0;
    }
    let text = on(Role::Text, bg);
    put(f, area.x, area.y, &" ".repeat(w), text, end);
    let cursor = on(Role::Focus, bg).add_modifier(Modifier::BOLD);
    if edit.text.is_empty() {
        if focused {
            put(f, area.x, area.y, glyph::CURSOR, cursor, end);
            f.set_cursor_position((area.x, area.y));
        }
        put(f, area.x + 2, area.y, hint, on(Role::Faint, bg), end);
        return 0;
    }
    let disp = |s: &str| s.replace('\n', glyph::NEWLINE).replace('\t', " ");
    let before = disp(&edit.text[..edit.cursor]);
    let after = disp(&edit.text[edit.cursor..]);
    let bw = before.width();
    let skip = if bw + 1 > w { bw + 1 - w } else { 0 };
    let mut shown = String::new();
    let mut used = 0usize;
    let mut skipped = 0usize;
    for ch in before.chars().chain(after.chars()) {
        let cw = ch.width().unwrap_or(0);
        if skipped < skip {
            skipped += cw;
            continue;
        }
        if used + cw > w {
            break;
        }
        shown.push(ch);
        used += cw;
    }
    put(f, area.x, area.y, &shown, text, end);
    if focused {
        let x = area.x + (bw.saturating_sub(skipped.min(bw))).min(w.saturating_sub(1)) as u16;
        if after.is_empty() {
            put(f, x, area.y, glyph::CURSOR, cursor, end);
        }
        f.set_cursor_position((x, area.y));
    }
    skipped
}

fn width(spans: &[Span<'static>]) -> u16 {
    spans.iter().map(|s| s.content.width()).sum::<usize>() as u16
}

/// Cuts `s` to `w` columns, with `…` where it was cut.
fn clip(s: &str, w: usize) -> String {
    if s.width() <= w {
        return s.to_string();
    }
    let mut out = String::new();
    let mut used = 0;
    for c in s.chars() {
        let cw = unicode_width::UnicodeWidthChar::width(c).unwrap_or(0);
        if used + cw + 1 > w {
            break;
        }
        out.push(c);
        used += cw;
    }
    if w > 0 {
        out.push_str(glyph::ELLIPSIS);
    }
    out
}

/// Word-wraps plain text to `w` columns; a word longer than a line is cut across lines.
fn wrap_plain(s: &str, w: usize) -> Vec<String> {
    let w = w.max(1);
    let mut out = Vec::new();
    for para in s.split('\n') {
        let mut line = String::new();
        for word in para.split(' ') {
            if line.is_empty() {
                line = word.to_string();
            } else if line.width() + 1 + word.width() <= w {
                line.push(' ');
                line.push_str(word);
            } else {
                out.push(std::mem::take(&mut line));
                line = word.to_string();
            }
            while line.width() > w {
                let mut head = String::new();
                let mut rest = String::new();
                for c in line.chars() {
                    if rest.is_empty() && head.width() + unicode_width::UnicodeWidthChar::width(c).unwrap_or(0) <= w {
                        head.push(c);
                    } else {
                        rest.push(c);
                    }
                }
                out.push(head);
                line = rest;
            }
        }
        out.push(line);
    }
    out
}

/// Gives the cells of `r` the background of a role and leaves what is drawn on them: the
/// cursor row of a list (`Sel` with the focus, `Raised` without), the open menu's name.
/// Without colour a `Sel` or `Accent` fill reverses the cells and a `Raised` one does nothing.
pub fn fill(f: &mut Frame, r: Rect, bg: Role) {
    let r = r.intersection(f.area());
    let (id, depth) = theme::active();
    let patch = match depth {
        theme::Depth::None if matches!(bg, Role::Sel | Role::Accent) => Style::default().add_modifier(Modifier::REVERSED),
        theme::Depth::None => return,
        _ => Style::default().bg(id.theme().color(bg, depth)),
    };
    let buf = f.buffer_mut();
    for y in r.y..r.bottom() {
        for x in r.x..r.right() {
            if let Some(cell) = buf.cell_mut((x, y)) {
                cell.set_style(patch);
            }
        }
    }
}

/// Keeps the most important groups that fit in `width` and returns them in their original
/// order, `gap` blank columns apart (a stats row: `968 tok/s Mac   32 tokens   max tokens`).
/// Each group is (priority, spans); a lower number is kept first. The gap is drawn in
/// `gap_style`.
pub fn fit_parts_gap(groups: Vec<(u8, Vec<Span<'static>>)>, width: usize, gap: usize, gap_style: Style) -> Vec<Span<'static>> {
    let widths: Vec<usize> = groups.iter().map(|(_, sp)| sp.iter().map(|s| s.content.width()).sum()).collect();
    let mut order: Vec<usize> = (0..groups.len()).collect();
    order.sort_by_key(|&i| (groups[i].0, i));
    let mut keep = vec![false; groups.len()];
    let mut used = 0;
    let mut kept = 0;
    for i in order {
        let w = widths[i] + if kept > 0 { gap } else { 0 };
        if used + w <= width {
            keep[i] = true;
            used += w;
            kept += 1;
        }
    }
    let mut out: Vec<Span<'static>> = Vec::new();
    for ((_, sp), k) in groups.into_iter().zip(keep) {
        if k {
            if !out.is_empty() {
                out.push(Span::styled(" ".repeat(gap), gap_style));
            }
            out.extend(sp);
        }
    }
    out
}

/// A section title on its own row, for the top section of a column: `▸ Models  4`, inside
/// `w` columns starting at the caret column `x`. Focused, it has the caret and is drawn in
/// the focus role; `meta` follows the name, two cells apart. Returns the column after the
/// last cell drawn.
pub fn title_in(f: &mut Frame, x: u16, y: u16, w: u16, name: &str, meta: &[Span<'static>], focused: bool) -> u16 {
    let end = x.saturating_add(w);
    if focused {
        put(f, x, y, glyph::CARET, fg(Role::Focus).add_modifier(Modifier::BOLD), end);
    }
    let name_style = fg(if focused { Role::Focus } else { Role::Text }).add_modifier(Modifier::BOLD);
    let mut cx = put(f, x.saturating_add(2), y, name, name_style, end);
    for m in meta {
        cx = put(f, cx.saturating_add(2), y, &m.content, m.style, end);
    }
    cx
}

/// A section header rule, for a section below another: `─ Prompt  raw completion ──── no
/// preset ─`, `w` columns from the caret column `x`. Focused, the caret takes the first cell
/// and the name the focus role. Where the rule meets a column rule (`│` just left of `x` or
/// just right of the last cell) it joins it with `├` / `┤`. `right` is dropped when it does
/// not fit beside the name.
#[allow(clippy::too_many_arguments)]
pub fn header(f: &mut Frame, x: u16, y: u16, w: u16, name: &str, meta: &[Span<'static>], right: &[Span<'static>], focused: bool) {
    let area = f.area();
    if w == 0 || y < area.y || y >= area.bottom() {
        return;
    }
    let end = x.saturating_add(w).min(area.right());
    let rule = fg(Role::Rule);
    for cx in x..end {
        put(f, cx, y, glyph::RULE, rule, end);
    }
    let meets = |f: &mut Frame, cx: u16| f.buffer_mut().cell((cx, y)).map(|c| c.symbol() == glyph::VRULE).unwrap_or(false);
    if x > area.x && meets(f, x - 1) {
        put(f, x - 1, y, "├", rule, x);
    }
    if end < area.right() && end == x.saturating_add(w) && meets(f, end) {
        put(f, end, y, "┤", rule, end + 1);
    }
    if focused {
        put(f, x, y, glyph::CARET, fg(Role::Focus).add_modifier(Modifier::BOLD), end);
    }
    let text = fg(Role::Text);
    put(f, x + 1, y, " ", text, end);
    let name_style = fg(if focused { Role::Focus } else { Role::Text }).add_modifier(Modifier::BOLD);
    let mut cx = put(f, x.saturating_add(2), y, name, name_style, end);
    for m in meta {
        cx = put(f, cx, y, "  ", text, end);
        cx = put(f, cx, y, &m.content, m.style, end);
    }
    cx = put(f, cx, y, " ", text, end);
    // ` right ─`: one blank each side, one cell of rule after it
    let total = width(right) + 2;
    if !right.is_empty() && end >= total + 1 && end - total - 1 > cx {
        let mut rx = put(f, end - total - 1, y, " ", text, end);
        for r in right {
            rx = put(f, rx, y, &r.content, r.style, end);
        }
        put(f, rx, y, " ", text, end);
    }
}

/// What a control of the strip is.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StripKind {
    /// A value that steps both ways: `temp 0.7`, and `temp ◂ 0.7 ▸` while focused or under
    /// the pointer.
    Stepper,
    /// `pace off` / `heat on`.
    Toggle,
    /// A text button: `add file`.
    Button,
    /// Words that do nothing: `files eval_prompts.json`.
    Text,
    /// Words at the right end of the strip: `report <path>`. Dropped when they do not fit.
    Right,
}

/// One item of the strip.
#[derive(Debug, Clone)]
pub struct StripItem {
    /// The id of the action behind it (`keymap::Action::id`): recorded as `Hit::Strip(id)`,
    /// and as `Tip::Action(id)` unless `tip` says otherwise. Empty for `Text` and `Right`.
    pub id: &'static str,
    /// Its name (`temp`); empty for a button and for a bare value (the short form below 100
    /// columns: `N64-QAT` without `precision`).
    pub name: String,
    /// Its value (`0.7`), the label of a button, or the words of a text.
    pub value: String,
    /// The role of the value: `Text`, `Muted` for a toggle that is off, `N64` / `Fp32` for
    /// the precision, `Faint` for a button that is not available.
    pub role: Role,
    pub kind: StripKind,
    /// A tip other than the action's own (computed text: the full form of a cut path).
    pub tip: Option<Tip>,
}

impl StripItem {
    #[cfg(test)]
    pub fn stepper(id: &'static str, name: &str, value: impl Into<String>) -> StripItem {
        StripItem { id, name: name.to_string(), value: value.into(), role: Role::Text, kind: StripKind::Stepper, tip: None }
    }
    #[cfg(test)]
    pub fn toggle(id: &'static str, name: &str, is_on: bool) -> StripItem {
        StripItem { id, name: name.to_string(), value: if is_on { "on" } else { "off" }.to_string(), role: if is_on { Role::Text } else { Role::Muted }, kind: StripKind::Toggle, tip: None }
    }
    pub fn button(id: &'static str, label: &str) -> StripItem {
        StripItem { id, name: String::new(), value: label.to_string(), role: Role::Text, kind: StripKind::Button, tip: None }
    }
    #[cfg(test)]
    pub fn text(words: impl Into<String>, role: Role) -> StripItem {
        StripItem { id: "", name: String::new(), value: words.into(), role, kind: StripKind::Text, tip: None }
    }
    pub fn right(words: impl Into<String>, role: Role) -> StripItem {
        StripItem { id: "", name: String::new(), value: words.into(), role, kind: StripKind::Right, tip: None }
    }
    /// The same item with its value in another role.
    pub fn role(mut self, role: Role) -> StripItem {
        self.role = role;
        self
    }
    /// The same item with a tip of its own.
    pub fn tip(mut self, tip: Tip) -> StripItem {
        self.tip = Some(tip);
        self
    }
    /// Whether `← →` in the strip stop on it.
    pub fn focusable(&self) -> bool {
        !matches!(self.kind, StripKind::Text | StripKind::Right)
    }
}

/// The strip: one row on the raised surface with the view's adjustable values and actions,
/// left to right from `area.x + 1`, three cells apart (two below 100 columns). Every
/// control is recorded as `Hit::Strip(id)` with its tip. The focused control (`Focus::Strip`,
/// `App::strip_sel` counted over `items`) is filled; it and the one under the pointer show
/// their arrows. Items that do not fit are dropped from the end and `…` marks it; `Right`
/// items are set against the right edge when the others leave room. Returns how many items
/// were drawn.
pub fn strip(f: &mut Frame, app: &App, area: Rect, items: &[StripItem]) -> usize {
    let area = area.intersection(f.area());
    if area.width == 0 || area.height == 0 {
        return 0;
    }
    let y = area.y;
    let end = area.right();
    let base = on(Role::Text, Role::Raised);
    for cx in area.x..end {
        put(f, cx, y, " ", base, end);
    }
    let gap = if area.width >= 100 { 3 } else { 2 };
    let hovered = match &app.hover {
        Some((Tip::Action(id), _, _)) => Some(*id),
        _ => None,
    };
    let mut x = area.x + 1;
    let mut drawn = 0;
    let mut reg = app.regions.borrow_mut();
    for (i, it) in items.iter().enumerate() {
        if it.kind == StripKind::Right {
            continue;
        }
        let focused = app.focus == Focus::Strip && app.strip_sel == i && it.focusable();
        let arrows = it.kind == StripKind::Stepper && (focused || (hovered == Some(it.id) && !it.id.is_empty()));
        let name_w = if it.name.is_empty() { 0 } else { it.name.width() as u16 + 1 };
        let w = name_w + it.value.width() as u16 + if arrows { 4 } else { 0 };
        // the last cells stay free for the mark that something was dropped
        if x + w > end.saturating_sub(3) {
            put(f, x, y, glyph::ELLIPSIS, on(Role::Muted, Role::Raised), end);
            break;
        }
        let bg = if focused { Role::Sel } else { Role::Raised };
        if focused {
            for cx in x.saturating_sub(1)..(x + w + 1).min(end) {
                put(f, cx, y, " ", on(Role::Text, Role::Sel), end);
            }
        }
        let mut cx = x;
        if !it.name.is_empty() {
            cx = put(f, cx, y, &it.name, on(Role::Muted, bg), end) + 1;
        }
        if arrows {
            cx = put(f, cx, y, glyph::BACK, on(Role::Muted, bg), end) + 1;
        }
        let mut value_style = on(it.role, bg);
        if focused {
            value_style = value_style.add_modifier(Modifier::BOLD);
        }
        cx = put(f, cx, y, &it.value, value_style, end);
        if arrows {
            put(f, cx + 1, y, glyph::CARET, on(Role::Muted, bg), end);
        }
        let r = Rect { x, y, width: w, height: 1 };
        if it.focusable() {
            reg.hit(r, Hit::Strip(it.id));
        }
        match &it.tip {
            Some(t) => reg.tip(r, t.clone()),
            None if !it.id.is_empty() => reg.tip(r, Tip::Action(it.id)),
            None => {}
        }
        x += w + gap;
        drawn += 1;
    }
    // what belongs at the right end, when the rest left room for all of it
    let right: Vec<(usize, &StripItem)> = items.iter().enumerate().filter(|(_, it)| it.kind == StripKind::Right).collect();
    let total: u16 = right.iter().map(|(_, it)| it.value.width() as u16).sum::<u16>() + right.len().saturating_sub(1) as u16 * gap;
    if !right.is_empty() && end >= total + 1 && end - 1 - total > x {
        let mut rx = end - 1 - total;
        for (_, it) in &right {
            let w = it.value.width() as u16;
            put(f, rx, y, &it.value, on(it.role, Role::Raised), end);
            if let Some(t) = &it.tip {
                reg.tip(Rect { x: rx, y, width: w, height: 1 }, t.clone());
            }
            rx += w + gap;
            drawn += 1;
        }
    }
    drawn
}

/// A floating box on the raised surface: clears `rect`, fills it, draws the border in
/// `border` and ` title ` on its top edge. Returns the inside (one cell in on every side).
/// Menus, balloons, dialogs and the popups that take the dialog's frame are drawn in one.
pub fn boxed(f: &mut Frame, rect: Rect, title: &str, border: Role) -> Rect {
    boxed_at(f, rect, title, 2, border)
}

/// `boxed` with the title `off` cells right of the box's corner.
fn boxed_at(f: &mut Frame, rect: Rect, title: &str, off: u16, border: Role) -> Rect {
    let rect = rect.intersection(f.area());
    if rect.width < 2 || rect.height < 2 {
        return Rect { x: rect.x, y: rect.y, width: 0, height: 0 };
    }
    f.render_widget(Clear, rect);
    let (x0, x1, y0, y1) = (rect.x, rect.right() - 1, rect.y, rect.bottom() - 1);
    let body = on(Role::Text, Role::Raised);
    let edge = on(border, Role::Raised);
    for y in y0..=y1 {
        for x in x0..=x1 {
            let s = match (x == x0, x == x1, y == y0, y == y1) {
                (true, _, true, _) => "┌",
                (_, true, true, _) => "┐",
                (true, _, _, true) => "└",
                (_, true, _, true) => "┘",
                (_, _, true, _) | (_, _, _, true) => glyph::RULE,
                (true, _, _, _) | (_, true, _, _) => glyph::VRULE,
                _ => " ",
            };
            let on_edge = x == x0 || x == x1 || y == y0 || y == y1;
            put(f, x, y, s, if on_edge { edge } else { body }, rect.right());
        }
    }
    if !title.is_empty() && rect.width >= off + 4 {
        let t = format!(" {} ", clip(title, (rect.width - off - 4) as usize));
        put(f, x0 + off, y0, &t, body.add_modifier(Modifier::BOLD), x1);
    }
    Rect { x: x0 + 1, y: y0 + 1, width: rect.width - 2, height: rect.height - 2 }
}

/// A rule across a box, joined to its sides: `├────┤` on row `y` of the box `rect`.
pub fn box_rule(f: &mut Frame, rect: Rect, y: u16, border: Role) {
    if rect.width < 2 || y <= rect.y || y + 1 >= rect.bottom() {
        return;
    }
    let edge = on(border, Role::Raised);
    let end = rect.right();
    put(f, rect.x, y, "├", edge, end);
    for x in rect.x + 1..end - 1 {
        put(f, x, y, glyph::RULE, edge, end);
    }
    put(f, end - 1, y, "┤", edge, end);
}

/// What a balloon says, already resolved from its `Tip` (the shell resolves: an action's tip and
/// value, an op's summary, a setting's definition).
#[derive(Debug, Clone, Default)]
pub struct TipText {
    /// On the border: the name of the thing.
    pub title: String,
    /// Two to four lines of plain words; wrapped to the balloon.
    pub text: Vec<String>,
    /// Label and value, in this order when they exist: `now`, `choices` or `range`, `key`,
    /// `mouse`, `default`. Set two to a line where they fit.
    pub rows: Vec<(String, String)>,
}

/// The widest and tallest a balloon gets.
pub const BALLOON_W: u16 = 66;
pub const BALLOON_H: u16 = 9;

/// Balloon help for the region `target`: a box below it when there is room, otherwise above,
/// its left edge near the target's and pulled inside the frame, with `▴` or `▾` on its
/// border pointing at the target. Never wider than 66 columns or taller than 9 rows, and it
/// never covers its target: with too little room on both sides it shrinks, and with none it
/// is not drawn. Returns where it was drawn (zero-sized when it was not).
pub fn balloon(f: &mut Frame, target: Rect, tip: &TipText) -> Rect {
    let area = f.area();
    let none = Rect { x: target.x, y: target.y, width: 0, height: 0 };
    if area.width < 24 {
        return none;
    }
    let max_w = BALLOON_W.min(area.width - 2);
    let inner_max = (max_w - 4) as usize;
    // the rows: two to a line where both fit, the second column aligned
    let label_w = tip.rows.iter().map(|(k, _)| k.width()).max().unwrap_or(0) + 2;
    let left_w = tip.rows.chunks(2).filter(|c| c.len() == 2).map(|c| c[0].1.width()).max().unwrap_or(0);
    let col2 = label_w + left_w + 4;
    let mut rows: Vec<Vec<(usize, &str, &str)>> = Vec::new();
    for pair in tip.rows.chunks(2) {
        let (k, v) = &pair[0];
        match pair.get(1) {
            Some((k2, v2)) if col2 + label_w.max(k2.width() + 1) + v2.width() <= inner_max => {
                rows.push(vec![(0, k.as_str(), v.as_str()), (col2, k2.as_str(), v2.as_str())]);
            }
            Some((k2, v2)) => {
                rows.push(vec![(0, k.as_str(), v.as_str())]);
                rows.push(vec![(0, k2.as_str(), v2.as_str())]);
            }
            None => rows.push(vec![(0, k.as_str(), v.as_str())]),
        }
    }
    // as wide as its longest line asks for, within the limits
    let wish = tip
        .text
        .iter()
        .map(|l| l.width())
        .chain(rows.iter().map(|r| r.last().map(|(off, k, v)| off + label_w.max(k.width() + 1) + v.width()).unwrap_or(0)))
        .chain(std::iter::once(tip.title.width() + 4))
        .max()
        .unwrap_or(0) as u16
        + 4;
    let w = wish.clamp(24.min(max_w), max_w);
    let inner = (w - 4) as usize;
    let text: Vec<String> = tip.text.iter().flat_map(|l| wrap_plain(l, inner)).collect();
    let blank = usize::from(!text.is_empty() && !rows.is_empty());
    let wish_h = (text.len() + blank + rows.len() + 2).min(BALLOON_H as usize) as u16;
    // below when it fits, else above, else the roomier side, shrunk
    let below = area.bottom().saturating_sub(target.bottom());
    let above = target.y.saturating_sub(area.y);
    let (under, h) = if below >= wish_h {
        (true, wish_h)
    } else if above >= wish_h {
        (false, wish_h)
    } else if below >= above {
        (true, below)
    } else {
        (false, above)
    };
    if h < 3 {
        return none;
    }
    let x = target.x.saturating_sub(4).max(area.x + 1).min(area.right() - 1 - w);
    let y = if under { target.bottom() } else { target.y - h };
    let rect = Rect { x, y, width: w, height: h };
    // the pointer, on the edge that faces the target; below its target a balloon has the
    // pointer on the edge its title is on, so the title starts right of it when it can
    let px = (target.x + 2.min(target.width.saturating_sub(1))).clamp(rect.x + 1, rect.right() - 2);
    let title_w = tip.title.width() as u16 + 2;
    let after = px - rect.x + 2;
    let title_off = if under && px >= rect.x + 1 && px < rect.x + 2 + title_w && after + title_w + 2 <= w { after } else { 2 };
    let inside = boxed_at(f, rect, &tip.title, title_off, Role::Muted);
    // the words first; the rows take what is left when the box had to shrink
    let room = inside.height as usize;
    let text_shown = text.len().min(room);
    let rows_shown = rows.len().min(room.saturating_sub(text_shown + blank));
    let end = inside.right().saturating_sub(1);
    let tx = inside.x + 1;
    let body = on(Role::Text, Role::Raised);
    let mut cy = inside.y;
    for (n, line) in text.iter().take(text_shown).enumerate() {
        let cut = n + 1 == text_shown && text.len() > text_shown;
        let shown = if cut { clip(&format!("{line} {}", glyph::ELLIPSIS), inner) } else { line.clone() };
        put(f, tx, cy, &shown, body, end);
        cy += 1;
    }
    if text_shown > 0 {
        cy += blank as u16;
    }
    for row in rows.iter().take(rows_shown) {
        for (off, k, v) in row {
            let kx = tx + *off as u16;
            let label = label_w.max(k.width() + 1);
            put(f, kx, cy, k, on(Role::Muted, Role::Raised), end);
            put(f, kx + label as u16, cy, &clip(v, inner.saturating_sub(off + label)), body, end);
        }
        cy += 1;
    }
    let free = |px: u16| !(px >= rect.x + title_off && px < rect.x + title_off + title_w);
    if under {
        if free(px) {
            put(f, px, rect.y, glyph::UP, body, rect.right());
        }
    } else {
        put(f, px, rect.bottom() - 1, glyph::DOWN, body, rect.right());
    }
    rect
}

/// One choice of a dialog: its key as shown (`1`, `Esc`), what it does, and whether the
/// cursor is on it.
#[derive(Debug, Clone)]
pub struct Choice {
    pub key: String,
    pub label: String,
    pub on: bool,
}

/// The widest a dialog gets.
pub const DIALOG_W: u16 = 76;

/// The columns a dialog's lines have in a frame of this size, for wrapping them before
/// they are handed to `dialog`.
pub fn dialog_text_width(area: Rect) -> u16 {
    DIALOG_W.min(area.width.saturating_sub(4)).saturating_sub(4)
}

/// A dialog in the middle of `area`: a box with ` title ` on its border, a blank row, the
/// `lines` (the first says what did not happen; the caller styles them with
/// `theme::on(role, Role::Raised)` and wraps them to `dialog_text_width`), a rule, and the
/// choices as a list with their keys, the cursor row filled. In a frame too short for all
/// of it the lines are cut from the end and the choices stay. Returns the box; choice `i`
/// is on the row `dialog_choice` gives.
pub fn dialog(f: &mut Frame, area: Rect, title: &str, lines: &[Line<'static>], choices: &[Choice]) -> Rect {
    let area = area.intersection(f.area());
    let w = DIALOG_W.min(area.width.saturating_sub(4));
    let n = choices.len() as u16;
    // border, blank, lines, blank, rule, choices, border
    let fixed = 2 + 1 + 1 + if n > 0 { 1 + n } else { 0 };
    let room = area.height.saturating_sub(2);
    if w < 20 || room < fixed {
        return Rect { x: area.x, y: area.y, width: 0, height: 0 };
    }
    let shown = (lines.len() as u16).min(room - fixed);
    let h = fixed + shown;
    let rect = Rect { x: area.x + (area.width - w) / 2, y: area.y + (area.height - h) / 2, width: w, height: h };
    let inside = boxed(f, rect, title, Role::Muted);
    let end = inside.right().saturating_sub(1);
    let tx = inside.x + 1;
    for (i, line) in lines.iter().take(shown as usize).enumerate() {
        let mut cx = tx;
        for s in &line.spans {
            cx = put(f, cx, inside.y + 1 + i as u16, &s.content, s.style, end);
        }
    }
    if n > 0 {
        box_rule(f, rect, rect.bottom() - 2 - n, Role::Muted);
        let key_w = choices.iter().map(|c| c.key.width()).max().unwrap_or(0).max(3) as u16 + 2;
        for (i, c) in choices.iter().enumerate() {
            let row = dialog_choice(rect, choices.len(), i);
            let bg = if c.on { Role::Sel } else { Role::Raised };
            if c.on {
                for cx in row.x..row.right() {
                    put(f, cx, row.y, " ", on(Role::Text, Role::Sel), row.right());
                }
                put(f, tx, row.y, glyph::CARET, on(Role::Focus, Role::Sel).add_modifier(Modifier::BOLD), end);
            }
            let text = on(Role::Text, bg);
            put(f, tx + 2, row.y, &c.key, text.add_modifier(Modifier::BOLD), end);
            put(f, tx + 2 + key_w, row.y, &c.label, if c.on { text.add_modifier(Modifier::BOLD) } else { text }, end);
        }
    }
    rect
}

/// The row of choice `i` of `n` in the dialog `dialog` returned as `rect`: for its click
/// region.
pub fn dialog_choice(rect: Rect, n: usize, i: usize) -> Rect {
    if rect.width < 2 || rect.height < n as u16 + 2 || i >= n {
        return Rect { x: rect.x, y: rect.y, width: 0, height: 0 };
    }
    Rect { x: rect.x + 1, y: rect.bottom() - 1 - n as u16 + i as u16, width: rect.width - 2, height: 1 }
}

/// A scrollbar in the gutter column `col` (the last cell of a column of the page, which
/// holds nothing else), rows `top..top + len`, for `total` rows of which `visible` show
/// starting at `first`. Drawn only when the content does not fit: thumb `█` in `Muted`,
/// track `│` in `Rule`. A click or a drag on it moves `target`.
#[allow(clippy::too_many_arguments)]
pub fn scrollbar(f: &mut Frame, app: &App, col: u16, top: u16, len: u16, total: usize, visible: usize, first: usize, target: Scroll) {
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
    let (thumb_style, track_style) = (fg(Role::Muted), fg(Role::Rule));
    let buf = f.buffer_mut();
    for i in 0..len as usize {
        let is_thumb = i >= start && i < start + thumb;
        if let Some(cell) = buf.cell_mut((col, top + i as u16)) {
            cell.set_symbol(if is_thumb { glyph::FULL } else { glyph::VRULE });
            cell.set_style(if is_thumb { thumb_style } else { track_style });
        }
    }
    app.regions.borrow_mut().hit(Rect { x: col, y: top, width: 1, height: len }, Hit::Scrollbar { target, top, len, max: if by_selection { total - 1 } else { max } });
}

/// A data or progress bar of `w` cells: the filled part `█` in `Bar`, the rest `░` in `Rule`.
pub fn bar(frac: f64, w: usize) -> Vec<Span<'static>> {
    let n = ((frac.clamp(0.0, 1.0) * w as f64).round() as usize).min(w);
    vec![Span::styled(glyph::FULL.repeat(n), fg(Role::Bar)), Span::styled(glyph::EMPTY.repeat(w - n), fg(Role::Rule))]
}
