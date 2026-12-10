//! The frame around every view: the menu bar row (lamp, wordmark, the menus, the run button,
//! the live readout), the tabs with their info line and the tab rule, the memory readout, the
//! strip row, the status row, the balloon, and the message of a terminal that is too small.
//! `ui::draw` calls these in order with the `Layout` it computed; nothing here decides where
//! a row is.
//!
//! Every colour is a role of the active theme. The rows that are bars (menu bar, strip,
//! status) are on the `Raised` surface; the tabs are on the page.

use super::keymap::{ID_MEMORY, ID_RUN, ID_VIEWS};
use super::mouse::{Hit, Tip};
use super::theme::{fg, on, Role};
use super::{glyph, menu, widgets, App, Layout, StatusKind, View};
use ratatui::layout::Rect;
use ratatui::style::{Modifier, Style};
use ratatui::Frame;
use unicode_width::UnicodeWidthStr;

/// The smallest terminal the frame is drawn in.
pub(super) const MIN_W: u16 = 70;
pub(super) const MIN_H: u16 = 18;
/// From this width the wordmark has the product's name beside `NAVI`.
const NAME_FROM: u16 = 90;
/// Blank columns between two keys of the status row.
const HINT_GAP: u16 = 3;
/// The cells that stay free between the status message and the first key of the focused
/// pane (the two keys that always stay may come closer).
const MSG_GAP: u16 = 8;
/// How many keys of the focused pane the status row shows, beside the two that always stay.
const HINTS_MAX: usize = 5;

/// Writes `s` at (x, y), cut at column `end` and at the frame. Returns the column after it.
fn put(f: &mut Frame, x: u16, y: u16, s: &str, style: Style, end: u16) -> u16 {
    let area = f.area();
    let end = end.min(area.right());
    if y < area.y || y >= area.bottom() || x < area.x || x >= end {
        return x;
    }
    f.buffer_mut().set_stringn(x, y, s, (end - x) as usize, style).0
}

/// One row of a bar: blank cells on the raised surface.
fn bar_row(f: &mut Frame, row: Rect) {
    let style = on(Role::Text, Role::Raised);
    for x in row.x..row.right() {
        put(f, x, row.y, " ", style, row.right());
    }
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

/// The whole screen of a terminal below 70x18: one line, and no region to click.
pub(super) fn too_small(f: &mut Frame, area: Rect) {
    let text = format!("terminal too small (need {MIN_W}x{MIN_H})");
    put(f, area.x, area.y, &text, fg(Role::Error).add_modifier(Modifier::BOLD), area.right());
}

/// The menu bar row: the lamp, `NAVI` (and `tachibana` from 90 columns), the menus
/// (`menu::draw_bar`), the run button one blank after them, the live readout.
pub(super) fn menu_bar(f: &mut Frame, app: &App, lay: &Layout) {
    let row = Rect { height: 1, ..lay.menu };
    bar_row(f, row);
    let end = row.right();
    // the lamp: alight and steady at rest, blinking between full and hollow while a job
    // runs, so that "running" does not depend on its colour
    let busy = app.busy();
    let hollow = busy && (app.started.elapsed().as_millis() / 300) % 2 == 1;
    let lamp_style = if busy { on(Role::Busy, Role::Raised).add_modifier(Modifier::BOLD) } else { on(Role::Faint, Role::Raised) };
    put(f, row.x + 1, row.y, if hollow { glyph::OFF } else { glyph::ON }, lamp_style, end);
    let mut x = put(f, row.x + 3, row.y, "NAVI", on(Role::Accent, Role::Raised).add_modifier(Modifier::BOLD), end);
    if row.width >= NAME_FROM {
        x = put(f, x + 1, row.y, "tachibana", on(Role::Text, Role::Raised).add_modifier(Modifier::BOLD), end) + 2;
    } else {
        x += 1;
    }
    // SEAM (shell to menus): the menu names, or the one folded button below 78 columns
    let after = menu::draw_bar(f, app, Rect { x, y: row.y, width: end.saturating_sub(x), height: 1 });
    let after = run_button(f, app, row, after.max(x));
    readout(f, app, row, after);
}

/// The run button, one blank right of `after` (the column the menus end at): `▸ Run`, or
/// `■ Stop` while something runs, the one filled control of the screen. When there is
/// nothing the view could run it is faint and not filled. Returns the column after it.
pub(super) fn run_button(f: &mut Frame, app: &App, row: Rect, after: u16) -> u16 {
    let busy = app.busy();
    let text = format!(" {} {} ", if busy { glyph::STOP } else { glyph::CARET }, app.run_label());
    let w = text.width() as u16;
    // never past the right edge: a frame too narrow for the menus and the button keeps the button
    let x = (after + 1).min(row.right().saturating_sub(w)).max(row.x);
    let style = if app.run_available() { on(Role::OnPrimary, Role::Accent).add_modifier(Modifier::BOLD) } else { on(Role::Faint, Role::Raised) };
    let stop = put(f, x, row.y, &text, style, row.right());
    let r = Rect { x, y: row.y, width: stop - x, height: 1 };
    let mut reg = app.regions.borrow_mut();
    reg.hit(r, Hit::RunStop);
    reg.tip(r, Tip::Action(ID_RUN));
    stop
}

/// The live readout after the run button: nothing at rest; while a run streams the time
/// it has taken and its rate, for the eval suite its progress and the variant being scored.
fn readout(f: &mut Frame, app: &App, row: Rect, after: u16) {
    let text = if app.eval.running {
        let pct = if app.eval.total > 0 { app.eval.done * 100 / app.eval.total } else { 0 };
        format!("{pct} %  {}", app.eval.label)
    } else if let Some(secs) = app.run_seconds() {
        // the rate of the fastest pane of this run (the chat streams no pane)
        let streams = matches!(app.view, View::Playground | View::Arena);
        let rate = app.panes.iter().filter(|p| streams && p.active && p.done.is_none() && p.mac_tps > 0.0).map(|p| p.mac_tps).fold(0.0, f64::max);
        if rate > 0.0 {
            format!("{secs:.1} s   {rate:.0} tok/s")
        } else {
            format!("{secs:.1} s")
        }
    } else {
        return;
    };
    let x = after + 2;
    let room = row.right().saturating_sub(x + 1) as usize;
    if room >= 6 {
        put(f, x, row.y, &clip(&text, room), on(Role::Muted, Role::Raised), row.right());
    }
}

/// What a tab's info line says (Appendix A of the design): (the view is busy, the words).
fn tab_info(app: &App, v: View) -> (bool, String) {
    let busy = app.view_busy(v);
    let text = match v {
        View::Playground if busy => "running".to_string(),
        View::Playground => app.selected().map(|e| e.display_name.split(" (").next().unwrap_or(&e.display_name).to_string()).unwrap_or_else(|| "no model".to_string()),
        View::Arena if busy => "running".to_string(),
        View::Arena => match app.arena.len() {
            1 => "1 slot".to_string(),
            n => format!("{n} slots"),
        },
        View::Chat if busy => "replying".to_string(),
        View::Chat => match app.chat.conv.turns.len() {
            0 => "no turns".to_string(),
            1 => "1 turn".to_string(),
            n => format!("{n} turns"),
        },
        View::Eval if busy => format!("{} %", if app.eval.total > 0 { app.eval.done * 100 / app.eval.total } else { 0 }),
        View::Eval => match app.eval.results.len() {
            0 => "not run".to_string(),
            1 => "1 row".to_string(),
            n => format!("{n} rows"),
        },
        View::Lab => {
            let jobs = app.lab_jobs();
            let running = jobs.iter().filter(|j| j.state == "running" || j.state == "queued").count();
            match (running, jobs.len()) {
                (0, 0) => "no jobs".to_string(),
                (0, n) => format!("{n} done"),
                (n, _) => format!("{n} running"),
            }
        }
        View::Settings => match app.settings_ui.changed {
            0 => app.with_settings(|s| s.profile_name().unwrap_or("default").to_string()),
            n => format!("{n} changed"),
        },
    };
    (busy, text)
}

/// The tabs (`1 Playground` to `6 Settings`), their info line when the frame is tall, the
/// tab rule with its heavy part under the active tab, and the memory readout at the right.
/// The digit of a tab is its key.
pub(super) fn tabs(f: &mut Frame, app: &App, lay: &Layout) {
    let area = lay.tabs;
    if area.height < 2 {
        return;
    }
    let (y, rule_y, end) = (area.y, area.bottom() - 1, area.right());
    let tall = lay.tall;
    for x in area.x..end {
        put(f, x, rule_y, glyph::RULE, fg(Role::Rule), end);
    }
    let hovered = match &app.hover {
        Some((Tip::Action(id), _, _)) => Some(*id),
        _ => None,
    };
    // tall: columns of one width, the info line under each name, when six of them fit;
    // else the names side by side, two blanks apart
    let col_w = if area.width >= 160 { 18 } else { 14 };
    let even = tall && 2 + 5 * col_w + "6 Settings".len() as u16 + 1 <= area.width;
    let mut x = area.x + if even { 2 } else { 1 };
    let mut used_to = x;
    for (i, v) in View::ALL.into_iter().enumerate() {
        let label = format!("{} {}", i + 1, v.name());
        let lw = label.width() as u16;
        let w = if even { col_w.max(lw + 2) } else { lw + 2 };
        if x + lw > end {
            break;
        }
        let active = app.view == v;
        let (busy, info) = tab_info(app, v);
        let style = if active {
            fg(Role::Text).add_modifier(Modifier::BOLD)
        } else if hovered == Some(ID_VIEWS[i]) {
            fg(Role::Text)
        } else {
            fg(Role::Muted)
        };
        let mut stop = put(f, x, y, &label, style, end);
        if tall {
            let mut ix = x + 2;
            if busy {
                ix = put(f, ix, y + 1, glyph::ON, fg(Role::Busy).add_modifier(Modifier::BOLD), end) + 1;
            }
            let room = (x + w).saturating_sub(ix + 1) as usize;
            stop = stop.max(put(f, ix, y + 1, &clip(&info, room), fg(Role::Muted), end));
        } else if busy {
            // the compact form: a running view has its dot right after its name
            stop = put(f, stop, y, glyph::ON, fg(Role::Busy).add_modifier(Modifier::BOLD), end);
        }
        // one cell either side of the column belongs to the tab: a click there is the tab's
        let x0 = x.saturating_sub(1).max(area.x);
        let x1 = (x + w - 1).min(end);
        let r = Rect { x: x0, y, width: x1 - x0, height: if tall { 2 } else { 1 } };
        {
            let mut reg = app.regions.borrow_mut();
            reg.hit(r, Hit::Tab(v));
            reg.tip(r, Tip::Action(ID_VIEWS[i]));
        }
        if active {
            for cx in x0.max(area.x + 1)..x1 {
                put(f, cx, rule_y, glyph::RULE_HEAVY, fg(Role::Accent).add_modifier(Modifier::BOLD), end);
            }
        }
        used_to = used_to.max(stop);
        x += w;
    }
    memory(f, app, lay, used_to);
}

fn mem_long(bytes: u64) -> String {
    if bytes >= 1 << 30 {
        format!("{:.1} GiB", bytes as f64 / (1u64 << 30) as f64)
    } else {
        format!("{} MiB", bytes >> 20)
    }
}

fn mem_short(bytes: u64) -> String {
    if bytes >= 1 << 30 {
        format!("{:.0}G", bytes as f64 / (1u64 << 30) as f64)
    } else {
        format!("{}M", bytes >> 20)
    }
}

/// The memory readout at the right end of the tab rows: the policy in force, the bytes
/// reserved, the bytes available (`128 MiB / 192.0 GiB`; below 100 columns `128M / 192G`).
/// It gives way to the tabs: first the policy word goes, then the numbers get short, then
/// it is not drawn. A click walks the until-exit policy, as `Ctrl-G` does. `tabs_end` is
/// the column after the last tab cell.
fn memory(f: &mut Frame, app: &App, lay: &Layout, tabs_end: u16) {
    let Some(res) = app.lab.res.as_ref() else { return };
    let area = lay.tabs;
    let policy = res["effective_policy"].as_str().unwrap_or("?").to_string();
    let reserved = res["status"]["reserved_bytes"].as_u64().unwrap_or(0);
    let avail = res["status"]["system"]["available_bytes"].as_u64();
    let long = format!("{} / {}", mem_long(reserved), avail.map(mem_long).unwrap_or_else(|| "?".into()));
    let short = format!("{} / {}", mem_short(reserved), avail.map(mem_short).unwrap_or_else(|| "?".into()));
    let numbers = if area.width >= 100 { vec![long, short] } else { vec![short] };
    // (the policy word or nothing, the numbers), the roomiest first
    let mut forms: Vec<(Option<&str>, &str)> = vec![(Some(policy.as_str()), numbers[0].as_str())];
    forms.extend(numbers.iter().map(|n| (None, n.as_str())));
    let end = area.right().saturating_sub(1);
    let room = end.saturating_sub(tabs_end + 3);
    let Some((word, nums)) = forms.into_iter().find(|(word, nums)| word.map(|w| w.width() + 2).unwrap_or(0) + nums.width() <= room as usize) else { return };
    let w = (word.map(|w| w.width() + 2).unwrap_or(0) + nums.width()) as u16;
    let x = end - w;
    // without colour a policy other than enforce is bold, and the word itself says which
    let word_style = if policy == "enforce" { fg(Role::Muted) } else { fg(Role::Warn) };
    let row = if lay.tall { area.y + 1 } else { area.y };
    let mut cx = x;
    if let Some(word) = word {
        cx = put(f, cx, row, word, word_style, end) + 2;
    }
    put(f, cx, row, nums, fg(Role::Text), end);
    let mut r = Rect { x, y: row, width: w, height: 1 };
    if lay.tall {
        // the tall frame names the readout on the tabs' own row
        let name = "Memory guard";
        let nw = name.width() as u16;
        if nw <= room {
            put(f, end - nw, area.y, name, fg(Role::Muted), end);
            let x0 = x.min(end - nw);
            r = Rect { x: x0, y: area.y, width: end - x0, height: 2 };
        }
    }
    let mut reg = app.regions.borrow_mut();
    reg.hit(r, Hit::Mem);
    reg.tip(r, Tip::Action(ID_MEMORY));
}

/// The strip row: the view's adjustable values and file-level actions, from the action
/// table (`App::strip_items`), drawn by `widgets::strip`.
pub(super) fn strip(f: &mut Frame, app: &App, lay: &Layout) {
    let items = app.strip_now(lay.strip.width);
    widgets::strip(f, app, lay.strip, &items);
}

/// The status row: the message at the left (a warning with `!`, an error with `×`), and
/// at the right the keys of the focused pane. The last two keys always stay; of the others
/// as many as fit from the front, five at most, and they give way to the message.
pub(super) fn status(f: &mut Frame, app: &App, lay: &Layout) {
    let row = lay.status;
    bar_row(f, row);
    let end = row.right();
    let (mark, role) = match app.status_kind() {
        StatusKind::Plain => ("", Role::Text),
        StatusKind::Warn => ("! ", Role::Warn),
        StatusKind::Error => ("× ", Role::Error),
    };
    let message = format!("{mark}{}", app.status);
    let mut hints = app.hints();
    let tail = hints.split_off(hints.len().saturating_sub(2));
    if !app.hints_on {
        hints.clear();
    }
    let width = |h: &super::keymap::Hint| (h.keys.width() + usize::from(!h.label.is_empty()) + h.label.width()) as u16;
    let tail_w: u16 = tail.iter().map(|h| width(h) + HINT_GAP).sum();
    // the message has what it needs, up to what the two fixed keys leave
    let msg_room = row.width.saturating_sub(2 + tail_w);
    let msg_w = (message.width() as u16).min(msg_room);
    // and it keeps its distance: a key is shown only where `MSG_GAP` cells stay free after
    // the message
    let apart = if msg_w > 0 { MSG_GAP - HINT_GAP } else { 0 };
    let mut room = row.width.saturating_sub(1 + msg_w + tail_w + 1 + apart);
    let mut shown: Vec<&super::keymap::Hint> = Vec::new();
    for h in hints.iter().take(HINTS_MAX) {
        let w = width(h) + HINT_GAP;
        if w > room {
            break;
        }
        room -= w;
        shown.push(h);
        // `Tab next pane` is the last key of the pane on this row
        if h.closes {
            break;
        }
    }
    shown.extend(tail.iter());
    put(f, row.x + 1, row.y, &clip(&message, msg_w as usize), on(role, Role::Raised), end);
    let total: u16 = shown.iter().map(|h| width(h)).sum::<u16>() + HINT_GAP * shown.len().saturating_sub(1) as u16;
    let mut x = end.saturating_sub(1 + total).max(row.x + 1 + msg_w + 1);
    let mut reg = app.regions.borrow_mut();
    for h in shown {
        let w = width(h);
        if x + w > end {
            break;
        }
        let stop = put(f, x, row.y, h.keys, on(Role::Text, Role::Raised), end);
        if !h.label.is_empty() {
            put(f, stop + 1, row.y, &h.label, on(Role::Muted, Role::Raised), end);
        }
        // a hint is a button: a click sends its key in the current focus (no tip: it
        // already is its key and its label)
        if let Some((code, mods)) = h.key {
            reg.hit(Rect { x, y: row.y, width: w, height: 1 }, Hit::Hint(code, mods));
        }
        x += w + HINT_GAP;
    }
}

/// The open balloon, last of the frame: the words of its tip, pointing at its region.
pub(super) fn balloon(f: &mut Frame, app: &App) {
    let Some((tip, target)) = &app.balloon else { return };
    if let Some(text) = app.tip_words(tip) {
        widgets::balloon(f, *target, &text);
    }
}
