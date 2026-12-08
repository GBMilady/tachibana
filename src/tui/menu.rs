//! The menu bar: its state, its drawing, the key reference, the About box.
//!
//! Everything in here that is marked SEAM is called by the shell (`ui.rs`, `chrome.rs`,
//! `mod.rs`, `mouse.rs`). The order of the calls in one frame is `ui::draw_frame`'s.
//!
//! Nothing here names an action. The entries of a menu, their values, keys and the words of
//! the foot come from the action table (`keymap.rs`: `App::menu_entries`), the groups of the
//! Tools menu from the ops registry, the themes from the theme module, the rows of the key
//! reference from the table's `help`. This file lays them out and moves a cursor over them.
//!
//! The state is `App`'s: `menu_open` (the open menu, as its place in the bar), `menu` (the
//! highlighted entry; `Some` exactly while a menu, the folded list or the theme list is
//! open), `menu_list` (the folded list of menu names, below 78 columns), `help` and
//! `help_scroll` (the key reference), `about`, and `menu_bar` (`MenuUi` below). Only this
//! file writes them. What an entry does goes through `App::act` (in `mouse.rs`):
//! this file never changes anything else of the app.

use super::keymap::{self, Does, MenuItem, Special};
use super::mouse::{adjust, Act, Hit, Overlay, Scroll};
use super::theme::{on, Role, ThemeId};
use super::widgets::{box_rule, boxed, scrollbar};
use super::{glyph, App};
use crossterm::event::{KeyCode, KeyEvent};
use ratatui::layout::Rect;
use ratatui::style::{Modifier, Style};
use ratatui::Frame;
use std::cell::Cell;
use unicode_width::{UnicodeWidthChar, UnicodeWidthStr};

/// State of the menu bar beyond what `App` holds (`menu_open`, `menu`, `menu_list`, `help`,
/// `help_scroll`, `about`). `App` builds it with `Default`.
#[derive(Default)]
pub struct MenuUi {
    /// The width of the last frame drawn (0: none yet): below `FOLD` the menus are folded.
    width: Cell<u16>,
    /// The largest useful scroll of the key reference in the last frame, and a page of it.
    help_max: Cell<usize>,
    help_page: Cell<usize>,
    /// The list of themes is open (View, Theme): the theme it was opened on, which `Esc`
    /// puts back.
    themes: Option<ThemeId>,
}

/// The menus of the bar, in order. `Hit::Menu(i)`, `App::menu_open` and
/// `App::menu_bar_open(Some(i))` count in this order; the fourth is named after the view.
pub const MENUS: [&str; 7] = ["Model", "Sampling", "View", "", "Flags", "Tools", "Help"];
/// The place of the view's own menu in `MENUS`: the one `F1` and `F10` open.
pub const OWN_MENU: usize = 3;
/// Below this many columns the menus fold into one button.
pub const FOLD: u16 = 78;
/// The folded button.
const FOLDED: &str = "Menu";
/// The widest the key reference gets.
const HELP_W: u16 = 110;
/// The narrowest inside of a menu that has a foot, the most lines its foot takes, and how
/// wide the inside may grow so that the longest foot fits in those lines.
const FOOT_MIN: usize = 46;
const FOOT_MAX: usize = 4;
const FOOT_WIDE: usize = 66;

/// Writes `s` at (x, y), cut at column `end` and at the frame. Returns the column after it.
fn put(f: &mut Frame, x: u16, y: u16, s: &str, style: Style, end: u16) -> u16 {
    let area = f.area();
    let end = end.min(area.right());
    if y < area.y || y >= area.bottom() || x < area.x || x >= end {
        return x;
    }
    f.buffer_mut().set_stringn(x, y, s, (end - x) as usize, style).0
}

/// Cuts `s` to `w` columns, with `…` where it was cut.
fn clip(s: &str, w: usize) -> String {
    if s.width() <= w {
        return s.to_string();
    }
    let mut out = String::new();
    let mut used = 0;
    for c in s.chars() {
        let cw = c.width().unwrap_or(0);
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
fn wrap(s: &str, w: usize) -> Vec<String> {
    let w = w.max(1);
    let mut out: Vec<String> = Vec::new();
    for para in s.split('\n') {
        let mut line = String::new();
        for word in para.split(' ').filter(|x| !x.is_empty()) {
            if !line.is_empty() && line.width() + 1 + word.width() <= w {
                line.push(' ');
                line.push_str(word);
                continue;
            }
            if !line.is_empty() {
                out.push(std::mem::take(&mut line));
            }
            let mut rest = word.to_string();
            while rest.width() > w {
                let mut head = String::new();
                let mut used = 0;
                for c in rest.chars() {
                    let cw = c.width().unwrap_or(0);
                    if used + cw > w {
                        break;
                    }
                    head.push(c);
                    used += cw;
                }
                rest = rest[head.len()..].to_string();
                out.push(head);
            }
            line = rest;
        }
        out.push(line);
    }
    out
}

/// The name of menu `i` of the bar: the fourth is the current view's.
fn menu_name(app: &App, i: usize) -> &'static str {
    if i == OWN_MENU {
        app.view_name(app.view)
    } else {
        MENUS.get(i).copied().unwrap_or("")
    }
}

/// SEAM (the shell calls, once per frame, while it draws the menu bar row). Draws the menu names
/// into `area`, the part of the menu bar row right of the wordmark: ` Model  Sampling  View
/// <view>  Flags  Tools  Help ` from `area.x`, each name with one blank on either side, on
/// the `Raised` surface; the open menu's name filled `Sel` and bold. When the frame is
/// narrower than 78 columns, the single button ` Menu ▾ ` instead.
///
/// Records `Hit::Menu(i)` over each name (blanks included, `i` as in `MENUS`), or
/// `Hit::MenuButton` over the folded button. Records no tip. Draws nothing outside `area`.
///
/// Returns the column after the last cell it drew (`area.x` when it drew nothing). The shell puts
/// the run button one blank right of that.
pub fn draw_bar(f: &mut Frame, app: &App, area: Rect) -> u16 {
    let frame = f.area();
    app.menu_bar.width.set(frame.width);
    let x0 = area.x;
    let area = area.intersection(frame);
    if area.width == 0 || area.height == 0 {
        return x0;
    }
    let (y, end) = (area.y, area.right());
    let idle = on(Role::Text, Role::Raised);
    let open = on(Role::Text, Role::Sel).add_modifier(Modifier::BOLD);
    if frame.width < FOLD {
        let text = format!(" {FOLDED} {} ", glyph::DOWN);
        let w = text.width() as u16;
        if area.x + w > end {
            return x0;
        }
        put(f, area.x, y, &text, if app.menu.is_some() { open } else { idle }, end);
        app.regions.borrow_mut().hit(Rect { x: area.x, y, width: w, height: 1 }, Hit::MenuButton);
        return area.x + w;
    }
    let mut x = area.x;
    for i in 0..MENUS.len() {
        let text = format!(" {} ", menu_name(app, i));
        let w = text.width() as u16;
        if x + w > end {
            break;
        }
        put(f, x, y, &text, if app.menu.is_some() && app.menu_open == Some(i) { open } else { idle }, end);
        app.regions.borrow_mut().hit(Rect { x, y, width: w, height: 1 }, Hit::Menu(i));
        x += w;
    }
    x
}

/// SEAM (the shell calls, once per frame, after the view, the strip and the status row and before
/// the dialogs and the balloon). Draws whatever of the menu bar is open, on top of the
/// page, `area` being the whole frame: the key reference (`App::help`), the About box
/// (`App::about`), the folded list of menu names (`App::menu_list`), the open menu
/// (`App::menu_open`) hanging from its name (found with `regions.find(&Hit::Menu(i))`), its
/// foot showing the highlighted entry's tip. Draws nothing when none of them is open.
///
/// Records, for what it draws: `Hit::Backdrop(Overlay::Menu)` (menus, the folded list),
/// `Hit::Backdrop(Overlay::Help)` (the key reference) or `Hit::Backdrop(Overlay::About)`
/// over `area`, then `Hit::OverlayBody(..)` over its box, `Hit::MenuEntry(i)` over each
/// entry row of the open menu (`i` counts the entries, separators left out),
/// `Hit::MenuItem(i)` over each theme of the theme list, `Hit::Menu(i)` over each row of
/// the folded list and again over the names of the bar (so
/// that a click on another name switches menus although the backdrop covers the bar), and
/// `Scroll::Help(max)` over `area` for the key reference. Records no tip: the foot of the
/// open menu already shows the highlighted entry's text, and a balloon would say it twice.
pub fn draw_overlays(f: &mut Frame, app: &App, area: Rect) {
    app.menu_bar.width.set(area.width);
    if app.help {
        draw_help(f, app, area);
    }
    if app.about {
        draw_about(f, app, area);
    }
    let Some(sel) = app.menu else { return };
    // the box hangs from the name of its menu; where the bar is folded (or, in a frame
    // without the bar, from the menu button), else from the left edge
    let anchor = |hit: &Hit| app.regions.borrow().find(hit).map(|r| r.x);
    let fallback = anchor(&Hit::MenuButton).unwrap_or(area.x + 1);
    if let Some(before) = app.menu_bar.themes {
        let x = app.menu_open.and_then(|m| anchor(&Hit::Menu(m))).unwrap_or(fallback);
        let title = app.keymap.iter().find(|a| a.special == Special::Themes).map(|a| a.label).unwrap_or("");
        draw_list(f, app, area, x, title, &app.theme_entries(before), sel, Hit::MenuItem);
    } else if let Some(m) = app.menu_open {
        let named = anchor(&Hit::Menu(m));
        // folded, the bar does not show which menu this is: the box says it
        let title = if named.is_some() { "" } else { menu_name(app, m) };
        draw_list(f, app, area, named.unwrap_or(fallback), title, &app.menu_entries(m), sel, Hit::MenuEntry);
    } else if app.menu_list {
        let names: Vec<MenuItem> = (0..MENUS.len()).map(|i| MenuItem { id: "", label: menu_name(app, i).to_string(), value: String::new(), role: Role::Text, key: "", does: Does::Nothing, enabled: true, sep: false, tip: String::new(), steps: false }).collect();
        draw_list(f, app, area, fallback, "", &names, sel, Hit::Menu);
    }
}

/// A menu: a box on the raised surface hanging under the bar at column `x`, one row per
/// entry (name, value, key), a rule where an entry starts a group, and a foot with the
/// words of the highlighted entry. In a frame too short for all of it the foot shrinks to
/// two lines, then the entries scroll. Row `i` is recorded as `hit(i)`: an entry of a menu
/// (`Hit::MenuEntry`), a theme of the theme list (`Hit::MenuItem`), a menu of the folded
/// list (`Hit::Menu`).
#[allow(clippy::too_many_arguments)]
fn draw_list(f: &mut Frame, app: &App, area: Rect, x: u16, title: &str, items: &[MenuItem], sel: usize, hit: fn(usize) -> Hit) {
    let top = area.y + 1;
    if items.is_empty() || area.width < 12 || area.bottom() < top + 3 {
        return;
    }
    let sel = sel.min(items.len() - 1);
    let col = |w: fn(&MenuItem) -> usize| items.iter().map(w).max().unwrap_or(0);
    // the two keys of a stepper stand two cells apart
    let keys_of = |i: &MenuItem| keymap::keys_shown(i.key, i.steps);
    let (label_w, value_w, key_w) = (col(|i| i.label.width()), col(|i| i.value.width()), col(|i| keymap::keys_shown(i.key, i.steps).width()));
    let has_foot = items.iter().any(|i| !i.tip.is_empty());
    let mut wish = 1 + label_w + if value_w > 0 { 2 + value_w } else { 0 } + if key_w > 0 { 2 + key_w } else { 0 } + 1;
    if has_foot {
        wish = wish.max(FOOT_MIN);
        // wider, up to a limit, when that keeps every entry's words whole in the foot
        let fits = |inner: usize| items.iter().all(|i| wrap(&i.tip, inner.saturating_sub(2)).len() <= FOOT_MAX);
        if let Some(wide) = (wish..=FOOT_WIDE.max(wish)).find(|inner| fits(*inner)) {
            wish = wide;
        }
    }
    wish = wish.max(title.width() + 6);
    let w = (wish as u16 + 2).min(area.width.saturating_sub(2));
    let inner = (w - 2) as usize;
    let text_w = inner.saturating_sub(2).max(1);
    let mut foot = if has_foot { items.iter().map(|i| wrap(&i.tip, text_w).len()).max().unwrap_or(1).clamp(1, FOOT_MAX) } else { 0 };
    // one line per entry, and one per separator
    let mut lines: Vec<Option<usize>> = Vec::new();
    for (i, it) in items.iter().enumerate() {
        if it.sep && i > 0 {
            lines.push(None);
        }
        lines.push(Some(i));
    }
    let avail = (area.bottom() - top) as usize;
    let fixed = |foot: usize| 2 + if foot > 0 { 1 + foot } else { 0 };
    while foot > 2 && fixed(foot) + lines.len() > avail {
        foot -= 1;
    }
    if avail < fixed(foot) + 1 {
        foot = 0;
    }
    let body = lines.len().min(avail.saturating_sub(fixed(foot)));
    if body == 0 {
        return;
    }
    let rect = Rect { x: x.min(area.right().saturating_sub(w)).max(area.x), y: top, width: w, height: (fixed(foot) + body) as u16 };
    // scrolled, the window ends on the cursor's line, and it never starts on a separator
    let sel_line = lines.iter().position(|l| *l == Some(sel)).unwrap_or(0);
    let mut first = if sel_line >= body { sel_line + 1 - body } else { 0 };
    if lines[first].is_none() {
        first += 1;
    }
    {
        let mut reg = app.regions.borrow_mut();
        // the bar stays live under the backdrop: another name switches menus, the open
        // one (or the folded button) closes
        let bar: Vec<(Rect, Hit)> = reg.hits.iter().filter(|(_, h)| matches!(h, Hit::Menu(_) | Hit::MenuButton)).cloned().collect();
        reg.hit(area, Hit::Backdrop(Overlay::Menu));
        reg.scroll(area, Scroll::Menu);
        for (r, h) in bar {
            reg.hit(r, h);
        }
        reg.hit(rect, Hit::OverlayBody(Overlay::Menu));
    }
    let inside = boxed(f, rect, title, Role::Muted);
    if inside.width == 0 {
        return;
    }
    let end = inside.right();
    // scrolled: a bar on the box's right side, under the rules that part the groups
    if lines.len() > body {
        let shown: Vec<usize> = lines.iter().skip(first).take(body).filter_map(|l| *l).collect();
        scrollbar(f, app, rect.right() - 1, inside.y, body as u16, items.len(), shown.len(), shown.first().copied().unwrap_or(0), Scroll::Menu);
    }
    // the columns: name, value, key against the right edge; a name gives way first
    let value_part = if value_w > 0 { 2 + value_w } else { 0 };
    let key_part = if key_w > 0 { 2 + key_w } else { 0 };
    let label_room = inner.saturating_sub(2 + value_part + key_part).min(label_w);
    for (n, line) in lines.iter().skip(first).take(body).enumerate() {
        let y = inside.y + n as u16;
        let Some(i) = *line else {
            box_rule(f, rect, y, Role::Muted);
            continue;
        };
        let it = &items[i];
        let bg = if i == sel { Role::Sel } else { Role::Raised };
        if i == sel {
            for cx in inside.x..end {
                put(f, cx, y, " ", on(Role::Text, Role::Sel), end);
            }
        }
        let ink = |r: Role| on(if it.enabled { r } else { Role::Faint }, bg);
        let name = if i == sel { ink(Role::Text).add_modifier(Modifier::BOLD) } else { ink(Role::Text) };
        put(f, inside.x + 1, y, &clip(&it.label, label_room), name, end);
        if value_w > 0 {
            put(f, inside.x + 1 + label_room as u16 + 2, y, &it.value, ink(it.role), end);
        }
        if !it.key.is_empty() {
            let keys = keys_of(it);
            put(f, end.saturating_sub(1 + keys.width() as u16), y, &keys, ink(if i == sel { Role::Muted } else { Role::Faint }), end);
        }
        app.regions.borrow_mut().hit(Rect { x: inside.x, y, width: inside.width, height: 1 }, hit(i));
    }
    if foot > 0 {
        let fy = inside.y + body as u16;
        box_rule(f, rect, fy, Role::Muted);
        let words = wrap(&items[sel].tip, text_w);
        for (n, line) in words.iter().take(foot).enumerate() {
            let cut = n + 1 == foot && words.len() > foot;
            let shown = if cut { clip(&format!("{line} {}", glyph::ELLIPSIS), text_w) } else { line.clone() };
            put(f, inside.x + 1, fy + 1 + n as u16, &shown, on(Role::Text, Role::Raised), end.saturating_sub(1));
        }
    }
}

/// One line of the key reference.
enum HelpLine {
    Blank,
    /// The name of a view: its keys follow.
    View(&'static str),
    /// The key (empty on a continuation line) and the words.
    Row(&'static str, String),
}

/// The key reference: every row of the table that has a `help`, the current view's first,
/// then the other views', in a box as wide as the terminal up to 110 columns. Long lines
/// wrap; nothing is cut. Its foot names its own keys.
fn draw_help(f: &mut Frame, app: &App, area: Rect) {
    let w = HELP_W.min(area.width.saturating_sub(4));
    let h = area.height.saturating_sub(2);
    if w < 30 || h < 6 {
        return;
    }
    let rect = Rect { x: area.x + (area.width - w) / 2, y: area.y + (area.height - h) / 2, width: w, height: h };
    let title = app.action("help.keys").map(|a| a.label).unwrap_or("");
    let sections = app.help_sections();
    let key_w = sections.iter().flat_map(|(_, rows)| rows.iter().map(|(k, _)| k.width())).max().unwrap_or(0).min(10);
    let inner = (w - 2) as usize;
    let text_w = inner.saturating_sub(key_w + 5).max(1);
    let mut lines: Vec<HelpLine> = Vec::new();
    for (name, rows) in sections {
        if !lines.is_empty() {
            lines.push(HelpLine::Blank);
        }
        lines.push(HelpLine::View(name));
        for (keys, words) in rows {
            for (n, part) in wrap(words, text_w).into_iter().enumerate() {
                lines.push(HelpLine::Row(if n == 0 { keys } else { "" }, part));
            }
        }
    }
    // the box: the lines, a rule, one line with the reference's own keys
    let body = (h - 4) as usize;
    let max = lines.len().saturating_sub(body);
    let scroll = app.help_scroll.min(max);
    app.menu_bar.help_max.set(max);
    app.menu_bar.help_page.set(body.saturating_sub(1).max(1));
    {
        let mut reg = app.regions.borrow_mut();
        reg.hit(area, Hit::Backdrop(Overlay::Help));
        reg.hit(rect, Hit::OverlayBody(Overlay::Help));
        reg.scroll(area, Scroll::Help(max));
    }
    let inside = boxed(f, rect, title, Role::Muted);
    let end = inside.right().saturating_sub(1);
    let text = on(Role::Text, Role::Raised);
    for (n, line) in lines.iter().skip(scroll).take(body).enumerate() {
        let y = inside.y + n as u16;
        match line {
            HelpLine::Blank => {}
            HelpLine::View(name) => {
                put(f, inside.x + 1, y, name, on(Role::Focus, Role::Raised).add_modifier(Modifier::BOLD), end);
            }
            HelpLine::Row(keys, words) => {
                put(f, inside.x + 2, y, &clip(keys, key_w), text.add_modifier(Modifier::BOLD), end);
                put(f, inside.x + 2 + key_w as u16 + 2, y, words, text, end);
            }
        }
    }
    let fy = inside.y + body as u16;
    box_rule(f, rect, fy, Role::Muted);
    // its own keys, from the table: every hint of the open reference but the two that always stay
    let hints = app.hints();
    let mut x = inside.x + 1;
    for hint in hints.iter().take(hints.len().saturating_sub(2)) {
        x = put(f, x, fy + 1, hint.keys, text.add_modifier(Modifier::BOLD), end);
        x = put(f, x + 1, fy + 1, &hint.label, on(Role::Muted, Role::Raised), end) + 3;
    }
    scrollbar(f, app, rect.right() - 1, inside.y, body as u16, lines.len(), body, scroll, Scroll::Help(max));
}

/// The About box: the version, then what `App::about_rows` says.
fn draw_about(f: &mut Frame, app: &App, area: Rect) {
    let rows = app.about_rows();
    let head = format!("tachibana {}", env!("CARGO_PKG_VERSION"));
    let label_w = rows.iter().map(|(k, _)| k.width()).max().unwrap_or(0);
    let wish = rows.iter().map(|(_, v)| label_w + 2 + v.width()).max().unwrap_or(0).max(head.width()) + 4;
    let w = (wish as u16).clamp(34, 100).min(area.width.saturating_sub(4));
    if w < 24 || area.height < 6 {
        return;
    }
    let value_w = (w as usize).saturating_sub(4 + label_w + 2).max(1);
    // a long path wraps under itself
    let mut lines: Vec<(&str, String)> = Vec::new();
    for (k, v) in &rows {
        for (n, part) in wrap(v, value_w).into_iter().enumerate() {
            lines.push((if n == 0 { k.as_str() } else { "" }, part));
        }
    }
    let h = (lines.len() as u16 + 4).min(area.height.saturating_sub(2));
    let rect = Rect { x: area.x + (area.width - w) / 2, y: area.y + (area.height - h) / 2, width: w, height: h };
    {
        let mut reg = app.regions.borrow_mut();
        reg.hit(area, Hit::Backdrop(Overlay::About));
        reg.hit(rect, Hit::OverlayBody(Overlay::About));
    }
    let title = app.action("help.about").map(|a| a.label).unwrap_or("");
    let inside = boxed(f, rect, title, Role::Muted);
    let end = inside.right().saturating_sub(1);
    put(f, inside.x + 1, inside.y, &head, on(Role::Text, Role::Raised).add_modifier(Modifier::BOLD), end);
    for (n, (k, v)) in lines.iter().take(inside.height.saturating_sub(2) as usize).enumerate() {
        let y = inside.y + 2 + n as u16;
        put(f, inside.x + 1, y, k, on(Role::Muted, Role::Raised), end);
        put(f, inside.x + 1 + label_w as u16 + 2, y, v, on(Role::Text, Role::Raised), end);
    }
}

impl App {
    /// Whether the menus are folded behind one button: the last frame was narrower than 78
    /// columns. Before any frame was drawn they are not.
    fn menu_folded(&self) -> bool {
        let w = self.menu_bar.width.get();
        w != 0 && w < FOLD
    }

    /// The entries the cursor is on: the themes, or the open menu's.
    fn menu_shown(&self) -> Vec<MenuItem> {
        match (self.menu_bar.themes, self.menu_open) {
            (Some(before), _) => self.theme_entries(before),
            (None, Some(m)) => self.menu_entries(m),
            (None, None) => Vec::new(),
        }
    }

    /// How many rows the open list has: themes, entries, or the seven names.
    fn menu_len(&self) -> usize {
        if self.menu_bar.themes.is_none() && self.menu_open.is_none() {
            MENUS.len()
        } else {
            self.menu_shown().len().max(1)
        }
    }

    /// Opens menu `m` of the bar on its first entry that applies.
    fn menu_show(&mut self, m: usize) {
        self.themes_cancel();
        let m = m.min(MENUS.len() - 1);
        self.menu_open = Some(m);
        self.menu_list = false;
        self.menu = Some(self.menu_entries(m).iter().position(|i| i.enabled).unwrap_or(0));
    }

    /// Leaves the theme list without choosing: the theme it was opened on is back.
    fn themes_cancel(&mut self) {
        if let Some(before) = self.menu_bar.themes.take() {
            if before != self.theme {
                self.act(Act::Theme(before));
            }
        }
    }

    /// Moves the cursor to row `to` of the open list. In the theme list the theme under
    /// the cursor is shown at once.
    fn menu_move(&mut self, to: usize) {
        let to = to.min(self.menu_len() - 1);
        if self.menu == Some(to) {
            return;
        }
        self.menu = Some(to);
        if self.menu_bar.themes.is_some() {
            if let Some(t) = ThemeId::ALL.get(to) {
                self.act(Act::Theme(*t));
            }
        }
    }

    /// Chooses row `i` of the open list; `d` is -1 for the right button, which steps a
    /// value back. An entry that does not apply stays highlighted, and its foot says why.
    fn menu_run(&mut self, i: usize, d: i32) {
        if self.menu_bar.themes.is_some() {
            let Some(t) = ThemeId::ALL.get(i).copied() else { return };
            self.menu_bar.themes = None;
            self.menu_bar_close();
            self.act(Act::Theme(t));
            return;
        }
        let Some(m) = self.menu_open else {
            // the folded list: a name opens its menu
            if self.menu_list && i < MENUS.len() {
                self.menu_show(i);
            }
            return;
        };
        let items = self.menu_entries(m);
        let Some(it) = items.get(i) else { return };
        if !it.enabled {
            self.menu = Some(i);
            return;
        }
        match it.does {
            Does::Themes => {
                self.menu_bar.themes = Some(self.theme);
                self.menu = Some(ThemeId::ALL.iter().position(|t| *t == self.theme).unwrap_or(0));
            }
            Does::Keys => self.help_open(),
            Does::Row(row) => {
                self.menu_bar_close();
                self.run_row(row, if it.steps { d } else { 1 });
            }
            Does::Act(act) => {
                self.menu_bar_close();
                self.act(act);
            }
            Does::Nothing => {}
        }
    }

    /// `+` and `-` on a stepper: its value changes and the menu stays open.
    fn menu_step(&mut self, d: i32) {
        // the cursor is on a theme, not on an entry of the menu the list hangs from
        if self.menu_bar.themes.is_some() {
            return;
        }
        let Some(m) = self.menu_open else { return };
        let items = self.menu_entries(m);
        let Some(it) = self.menu.and_then(|i| items.get(i)) else { return };
        if let (true, true, Does::Row(row)) = (it.steps, it.enabled, it.does) {
            // the row's key must reach the view, not this menu: shut for the moment
            let open = (self.menu_open.take(), self.menu.take());
            self.run_row(row, d);
            (self.menu_open, self.menu) = open;
        }
    }

    /// Moves the cursor to the next row after it whose name starts with `c`.
    fn menu_jump(&mut self, c: char) {
        let names: Vec<String> = if self.menu_bar.themes.is_none() && self.menu_open.is_none() { (0..MENUS.len()).map(|i| menu_name(self, i).to_string()).collect() } else { self.menu_shown().into_iter().map(|i| i.label).collect() };
        let (n, at) = (names.len(), self.menu.unwrap_or(0));
        let starts = |s: &str| s.chars().next().map(|x| x.eq_ignore_ascii_case(&c)).unwrap_or(false);
        if let Some(to) = (1..=n).map(|k| (at + k) % n).find(|i| starts(&names[*i])) {
            self.menu_move(to);
        }
    }

    /// SEAM (the shell calls first for every key, right after the memory, config, model-menu and
    /// flag dialogs had their turn). The keys of whatever of the menu bar is open:
    ///
    /// - a menu: `← →` the menu before / after, `↑ ↓` the entry, `Home` / `End`, `Enter`
    ///   runs the entry (closes the menu, then `App::act`), `+` / `-` step a value and
    ///   leave the menu open, a letter jumps to the next entry that starts with it, `Esc`,
    ///   `F1` and `F10` close (folded, `Esc` goes back to the list of menus);
    /// - the theme list: `↑ ↓` show each theme, `Enter` keeps it, `Esc` or `←` puts the
    ///   old one back and returns to the View menu;
    /// - the folded list: `↑ ↓`, `Enter` opens that menu, `Esc` closes;
    /// - the About box: any key closes;
    /// - the key reference: `↑ ↓ PgUp PgDn Home End` scroll, `Esc` and `?` close, `F1` and
    ///   `F10` go to the menus, every other key is swallowed.
    ///
    /// Returns true when the key was used: the shell then does nothing more with it. With nothing
    /// of the menu bar open it returns false and changes nothing; opening is the shell's to ask
    /// for (`menu_bar_open`, `help_open`).
    pub(super) fn menu_key(&mut self, k: &KeyEvent) -> bool {
        if let Some(sel) = self.menu {
            let n = self.menu_len();
            let themes = self.menu_bar.themes.is_some();
            match k.code {
                KeyCode::F(1) | KeyCode::F(10) => self.menu_bar_close(),
                KeyCode::Up => self.menu_move(sel.saturating_sub(1)),
                KeyCode::Down => self.menu_move(sel + 1),
                KeyCode::PageUp | KeyCode::Home => self.menu_move(0),
                KeyCode::PageDown | KeyCode::End => self.menu_move(n - 1),
                KeyCode::Enter => self.menu_run(sel, 1),
                KeyCode::Esc | KeyCode::Left if themes => {
                    self.themes_cancel();
                    let at = self.menu_open.map(|m| self.menu_entries(m)).and_then(|items| items.iter().position(|i| i.does == Does::Themes));
                    self.menu = Some(at.unwrap_or(0));
                }
                KeyCode::Right if themes => {}
                KeyCode::Esc => match self.menu_open {
                    Some(m) if self.menu_folded() => {
                        self.menu_open = None;
                        self.menu_list = true;
                        self.menu = Some(m);
                    }
                    _ => self.menu_bar_close(),
                },
                KeyCode::Left | KeyCode::Right => match self.menu_open {
                    Some(m) => self.menu_show((m + if k.code == KeyCode::Left { MENUS.len() - 1 } else { 1 }) % MENUS.len()),
                    None if k.code == KeyCode::Right => self.menu_show(sel),
                    None => self.menu_bar_close(),
                },
                KeyCode::Char('+') | KeyCode::Char('=') => self.menu_step(1),
                KeyCode::Char('-') => self.menu_step(-1),
                KeyCode::Char(c) if c.is_alphanumeric() => self.menu_jump(c),
                _ => {}
            }
            return true;
        }
        if self.about {
            self.about = false;
            return true;
        }
        if self.help {
            let (max, page) = (self.menu_bar.help_max.get(), self.menu_bar.help_page.get().max(1) as isize);
            match k.code {
                KeyCode::Esc | KeyCode::Char('?') => self.help = false,
                // the menus are one key away from anywhere
                KeyCode::F(1) | KeyCode::F(10) => self.menu_bar_open(None),
                KeyCode::Up => adjust(&mut self.help_scroll, max, -1),
                KeyCode::Down => adjust(&mut self.help_scroll, max, 1),
                KeyCode::PageUp => adjust(&mut self.help_scroll, max, -page),
                KeyCode::PageDown => adjust(&mut self.help_scroll, max, page),
                KeyCode::Home => self.help_scroll = 0,
                KeyCode::End => self.help_scroll = max,
                _ => {}
            }
            return true;
        }
        false
    }

    /// SEAM (the shell calls for `F1` and `F10` with `None`, and may call with `Some(i)`). Opens
    /// the menu bar: menu `i` of `MENUS`, or with `None` the view's own menu (`OWN_MENU`);
    /// below 78 columns `None` opens the folded list. The first entry that applies is
    /// highlighted. Closes the key reference and the About box.
    pub(super) fn menu_bar_open(&mut self, which: Option<usize>) {
        self.help = false;
        self.about = false;
        match which {
            Some(m) => self.menu_show(m),
            None if self.menu_folded() => {
                self.themes_cancel();
                self.menu_open = None;
                self.menu_list = true;
                self.menu = Some(OWN_MENU);
            }
            None => self.menu_show(OWN_MENU),
        }
    }

    /// SEAM (the shell calls when the view changes, and wherever else it needs the bar shut).
    /// Closes the open menu and the folded list; a theme list that was left without
    /// choosing puts its theme back. The key reference and the About box stay.
    pub(super) fn menu_bar_close(&mut self) {
        self.themes_cancel();
        self.menu = None;
        self.menu_open = None;
        self.menu_list = false;
    }

    /// SEAM (the shell calls for Help, "All keys": `?` pressed while its balloon is open, see
    /// `App::explain`). Opens the key reference at the current view's keys, scrolled to the
    /// top, and closes any menu.
    pub(super) fn help_open(&mut self) {
        self.menu_bar_close();
        self.about = false;
        self.help = true;
        self.help_scroll = 0;
    }

    /// SEAM (the shell's `App::act` calls it for `Act::About`). Opens the About box and closes any
    /// menu.
    pub(super) fn about_open(&mut self) {
        self.menu_bar_close();
        self.help = false;
        self.about = true;
    }

    /// SEAM (the shell's click handler calls it for `Hit::Menu(_)`, `Hit::MenuEntry(_)`,
    /// `Hit::MenuButton`, `Hit::MenuItem(_)` and `Hit::Backdrop` of `Overlay::Menu`,
    /// `Overlay::Help` and `Overlay::About`; `d` is +1 for the left button, -1 for the
    /// right). A menu's name opens it, or closes it when it is the open one; the folded
    /// button opens and closes the list; an entry runs (closes the menu, then `App::act`;
    /// the right button steps a value back); a backdrop closes what it lies behind.
    /// Returns true when the click was used.
    pub(super) fn menu_click(&mut self, hit: &Hit, d: i32) -> bool {
        match hit {
            // a row of the folded list, or a name of the bar
            Hit::Menu(i) if self.menu.is_some() && self.menu_open == Some(*i) => self.menu_bar_close(),
            Hit::Menu(i) => {
                self.help = false;
                self.about = false;
                self.menu_show(*i);
            }
            Hit::MenuButton if self.menu.is_some() => self.menu_bar_close(),
            Hit::MenuButton => self.menu_bar_open(None),
            Hit::MenuEntry(i) | Hit::MenuItem(i) => self.menu_run(*i, d),
            Hit::Backdrop(Overlay::Menu) => self.menu_bar_close(),
            Hit::Backdrop(Overlay::Help) => self.help = false,
            Hit::Backdrop(Overlay::About) => self.about = false,
            _ => return false,
        }
        true
    }

    /// SEAM (the shell's pointer-motion handler calls it with the region under the pointer, on
    /// every motion event, before it looks for a tip). While a menu is open, the pointer on
    /// another menu's name opens that one, and on an entry highlights it. Returns true
    /// when something changed, so that the shell redraws; false on every other motion, so that an
    /// idle pointer costs no frame.
    pub(super) fn menu_hover(&mut self, hit: Option<&Hit>) -> bool {
        if self.menu.is_none() {
            return false;
        }
        let listed = self.menu_bar.themes.is_none() && self.menu_open.is_none();
        match hit {
            // a row of the folded list
            Some(Hit::Menu(i)) if listed && self.menu != Some(*i) => self.menu_move(*i),
            // another name of the bar
            Some(Hit::Menu(i)) if !listed && self.menu_open != Some(*i) => self.menu_show(*i),
            Some(Hit::MenuEntry(i)) | Some(Hit::MenuItem(i)) if self.menu != Some(*i) => self.menu_move(*i),
            _ => return false,
        }
        true
    }

    /// SEAM (the shell's wheel handler calls it for `Scroll::Help(max)` and `Scroll::Menu`; `d` is
    /// +1 for wheel up). Scrolls the key reference three lines a notch, within `max`; moves
    /// the highlighted entry of the open menu one row. Returns true when `target` was one
    /// of the two.
    pub(super) fn menu_wheel(&mut self, target: Scroll, d: i32) -> bool {
        match target {
            Scroll::Help(max) => adjust(&mut self.help_scroll, max, -3 * d as isize),
            Scroll::Menu => {
                if let Some(sel) = self.menu {
                    self.menu_move((sel as isize - d as isize).max(0) as usize);
                }
            }
            _ => return false,
        }
        true
    }

    /// SEAM (the shell's scrollbar handler calls it for `Scroll::Help(_)` and `Scroll::Menu`, with
    /// the position the thumb was put at, already limited to the bar's range). Scrolls the
    /// key reference to line `pos`; highlights entry `pos` of the open menu. Returns true
    /// when `target` was one of the two.
    pub(super) fn menu_scroll_set(&mut self, target: Scroll, pos: usize) -> bool {
        match target {
            Scroll::Help(_) => self.help_scroll = pos,
            Scroll::Menu => {
                if self.menu.is_some() {
                    self.menu_move(pos);
                }
            }
            _ => return false,
        }
        true
    }
}
