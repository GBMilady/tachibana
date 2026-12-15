//! The action table and what is generated from it: the keys of the status row, the menu bar
//! and its seven menus, the strip, the balloons, the key reference, the About box.
//!
//! The menu bar is drawn here as the shell draws it (`menu::draw_bar` on the bar's row,
//! then `menu::draw_overlays` over the whole frame), and clicked through the regions that
//! frame recorded, so these tests hold whatever the rest of the screen looks like.

use super::support::*;
use crate::tui::glyph;
use crate::tui::keymap::{self, Ctl, Does, Menu};
use crate::tui::menu::{self, FOLD, MENUS, OWN_MENU};
use crate::tui::mouse::{Act, Overlay, Tip};
use crate::tui::theme::{self, Depth, ThemeId};
use crate::tui::widgets;
use ratatui::buffer::Buffer;
use ratatui::layout::Rect;
use ratatui::style::Color;
use tachibana::settings;

/// The sizes every view is held to, and the two either side of the fold.
const SIZES: [(u16, u16); 6] = [(70, 18), (77, 24), (78, 24), (80, 24), (120, 36), (200, 50)];

/// The app on the hermetic root, in a view.
fn in_view(v: View) -> App {
    let (_probe, mut a) = lab_app(64 * GIB);
    a.switch_view(v);
    assert_eq!(a.view, v);
    a.max_tokens = 8;
    a
}

/// Where the bar starts: right of the lamp and the wordmark, which loses `tachibana`
/// below 90 columns.
fn bar_x(w: u16) -> u16 {
    if w >= 90 {
        19
    } else {
        8
    }
}

/// One frame of the menu bar and of what is open of it, in the order of the shell's frame:
/// the regions are cleared, the bar is drawn on row 0, then the overlays over everything.
/// Returns the frame and what `draw_bar` returned.
fn bar_frame(a: &mut App, w: u16, h: u16) -> (Buffer, u16) {
    let mut t = Terminal::new(TestBackend::new(w, h)).unwrap();
    let mut end = 0;
    t.draw(|f| {
        theme::activate(a.theme, a.depth);
        a.regions.borrow_mut().clear();
        let area = f.area();
        end = menu::draw_bar(f, a, Rect { x: bar_x(w), y: 0, width: w.saturating_sub(bar_x(w)), height: 1 });
        menu::draw_overlays(f, a, area);
    })
    .unwrap();
    theme::activate(theme::DEFAULT, Depth::True);
    (t.backend().buffer().clone(), end)
}

/// The rows of a frame as text, trailing blanks cut.
fn rows(buf: &Buffer) -> Vec<String> {
    (0..buf.area.height).map(|y| (0..buf.area.width).map(|x| buf[(x, y)].symbol()).collect::<String>().trim_end().to_string()).collect()
}

fn frame(a: &mut App, w: u16, h: u16) -> String {
    rows(&bar_frame(a, w, h).0).join("\n")
}

/// Text without its blanks and without the sides of a box, so that words wrapped over the
/// rows of a box read as one run.
fn squeeze(s: &str) -> String {
    s.chars().filter(|c| !c.is_whitespace() && *c != '│' && *c != '█').collect()
}

/// Draws the bar's frame and presses a mouse button on the region `want`, at a cell where
/// the pointer resolves to it.
fn tap(a: &mut App, (w, h): (u16, u16), want: &Hit, right: bool) {
    let _ = bar_frame(a, w, h);
    let rects: Vec<Rect> = a.regions.borrow().hits.iter().rev().filter(|(_, hit)| hit == want).map(|(r, _)| *r).collect();
    for r in rects {
        for y in r.y..r.bottom() {
            for x in r.x..r.right() {
                if a.hit_at(x, y).as_ref() == Some(want) {
                    mouse(a, MouseEventKind::Down(if right { MouseButton::Right } else { MouseButton::Left }), x, y);
                    return;
                }
            }
        }
    }
    panic!("no region for {want:?} at {w}x{h}");
}

/// The place of an entry in a menu, by the id of its row.
fn entry(a: &App, m: usize, id: &str) -> usize {
    a.menu_entries(m).iter().position(|i| i.id == id).unwrap_or_else(|| panic!("menu {m} has no entry {id:?}"))
}

/// Opens menu `m` and chooses the entry of row `id` from the keyboard: the cursor to the
/// top, down to it, Enter.
fn choose(a: &mut App, m: usize, id: &str) {
    let i = entry(a, m, id);
    a.menu_bar_open(Some(m));
    key(a, KeyCode::Home);
    for _ in 0..i {
        key(a, KeyCode::Down);
    }
    assert_eq!(a.menu, Some(i));
    key(a, KeyCode::Enter);
}

const SAMPLING: usize = 1;
const VIEW: usize = 2;
const TOOLS: usize = 5;
const HELP: usize = 6;

/// `r` rescans; the key reference is drawn from the table; a terminal too small says so.
#[test]
fn rescan_and_help_render() {
    let mut a = app();
    key(&mut a, KeyCode::Char('r'));
    assert!(a.status.starts_with("rescanned"));
    a.help_open();
    let s = screen(&mut a, 120, 40);
    assert!(s.contains("All keys") && s.contains("n paces the output at the model's N64 speed"), "{s}");
    // a key that is not one of the reference's own does not close it any more
    key(&mut a, KeyCode::Char('x'));
    assert!(a.help);
    key(&mut a, KeyCode::Esc);
    assert!(!a.help);
    assert!(screen(&mut a, 60, 10).contains("terminal too small"));
}

/// The bar: seven names from the wordmark on, each a region; the fourth is the view's.
/// Below 78 columns one button stands for all of them.
#[test]
fn the_bar_names_seven_menus_and_folds_into_one_button_below_78_columns() {
    let mut a = in_view(View::Playground);
    let (buf, end) = bar_frame(&mut a, 120, 10);
    assert_eq!(rows(&buf)[0], format!("{} Model  Sampling  View  Playground  Flags  Tools  Help", " ".repeat(19)));
    {
        let reg = a.regions.borrow();
        let rects: Vec<Rect> = (0..MENUS.len()).map(|i| reg.find(&Hit::Menu(i)).unwrap_or_else(|| panic!("menu {i} has no region"))).collect();
        assert_eq!((rects[0].x, rects[0].width), (19, 7), "a name with one blank on either side");
        for pair in rects.windows(2) {
            assert_eq!(pair[1].x, pair[0].right(), "the names follow each other");
        }
        assert_eq!(end, rects[6].right(), "the column after the last cell drawn");
        assert!(reg.find(&Hit::MenuButton).is_none() && reg.tips.is_empty(), "no button, and no tip for a name");
        assert_eq!(reg.hits.len(), 7);
    }
    assert_eq!(MENUS.len(), Menu::ALL.len());
    // the fourth menu is named after the view
    for (v, name) in View::ALL.into_iter().zip(["Playground", "Arena", "Chat", "Eval", "Lab", "Settings"]) {
        a.switch_view(v);
        assert_eq!(a.view_name(v), name);
        assert!(frame(&mut a, 120, 10).contains(&format!("View  {name}  Flags")), "{v:?}");
    }
    a.switch_view(View::Playground);
    // the open menu's name is filled; nothing else is
    a.menu_bar_open(Some(SAMPLING));
    let (buf, _) = bar_frame(&mut a, 120, 30);
    let sel = a.theme.theme().color(theme::Role::Sel, a.depth);
    let r = a.regions.borrow().find(&Hit::Menu(SAMPLING)).unwrap();
    assert!((r.x..r.right()).all(|x| buf[(x, 0)].bg == sel), "the open name is on the selection fill");
    let model = a.regions.borrow().find(&Hit::Menu(0)).unwrap();
    assert!((model.x..model.right()).all(|x| buf[(x, 0)].bg != sel));
    a.menu_bar_close();
    // 78 columns still show the names; 77 fold them
    assert_eq!(FOLD, 78);
    let (buf, end) = bar_frame(&mut a, 78, 10);
    assert!(rows(&buf)[0].ends_with("Help") && end <= 78 - 8, "the run button still fits after the bar: {end}");
    let (buf, end) = bar_frame(&mut a, 77, 10);
    assert_eq!(rows(&buf)[0], format!("{} Menu ▾", " ".repeat(8)));
    let reg = a.regions.borrow();
    assert_eq!(reg.find(&Hit::MenuButton), Some(Rect { x: 8, y: 0, width: 8, height: 1 }));
    assert_eq!((end, reg.hits.len()), (16, 1));
    drop(reg);
    // an area that holds two names holds two whole names and nothing after them
    let mut t = Terminal::new(TestBackend::new(120, 3)).unwrap();
    let mut end = 0;
    t.draw(|f| {
        a.regions.borrow_mut().clear();
        end = menu::draw_bar(f, &a, Rect { x: 10, y: 1, width: 20, height: 1 });
        assert_eq!(menu::draw_bar(f, &a, Rect { x: 200, y: 0, width: 5, height: 1 }), 200, "nothing drawn: the column it was given");
    })
    .unwrap();
    let r = rows(t.backend().buffer());
    assert_eq!((r[0].as_str(), r[1].as_str(), r[2].as_str(), end), ("", "           Model  Sampling", "", 27));
}

/// A menu opens by `F1` and by a click on its name, moves by the arrows, runs an entry by
/// `Enter` or a click and closes; while it is open the keys are its own.
#[test]
fn mouse_menu_opens_by_click_and_key_and_runs_entries() {
    const AT: (u16, u16) = (120, 36);
    let mut a = in_view(View::Playground);
    let _ = frame(&mut a, AT.0, AT.1);
    // F1: the view's own menu, on its first entry; the foot explains that entry
    key(&mut a, KeyCode::F(1));
    assert_eq!((a.menu_open, a.menu), (Some(OWN_MENU), Some(0)));
    let s = frame(&mut a, AT.0, AT.1);
    assert!(s.contains("Edit prompt") && s.contains("Clear output") && s.contains("Ctrl-L"), "{s}");
    assert!(s.contains("Generates from the prompt with the"), "the foot says what Run does:\n{s}");
    // ← → walk the bar and wrap
    key(&mut a, KeyCode::Right);
    assert_eq!(a.menu_open, Some(4));
    for want in [OWN_MENU, VIEW, SAMPLING, 0, HELP] {
        key(&mut a, KeyCode::Left);
        assert_eq!(a.menu_open, Some(want));
    }
    key(&mut a, KeyCode::Right);
    key(&mut a, KeyCode::Right);
    assert_eq!(a.menu_open, Some(SAMPLING));
    let s = frame(&mut a, AT.0, AT.1);
    for want in ["Temperature", "0.7", "t  T", "Max new tokens", "Random seed every run", "○ off", "Precision", "N64-QAT", "Back to my defaults", "Save these as my defaults"] {
        assert!(s.contains(want), "the Sampling menu shows {want:?}:\n{s}");
    }
    assert!(s.contains("├") && s.contains("┤"), "groups are parted by rules");
    // Enter runs the entry and closes the menu
    let q = entry(&a, SAMPLING, "sampling.precision");
    let before = a.qat;
    key(&mut a, KeyCode::Home);
    for _ in 0..q {
        key(&mut a, KeyCode::Down);
    }
    key(&mut a, KeyCode::Enter);
    assert_eq!((a.qat, a.menu, a.menu_open), (!before, None, None), "choosing an entry closes the menu");
    choose(&mut a, SAMPLING, "sampling.precision");
    assert_eq!(a.qat, before);
    // while it is open a key is the menu's: `q` does not flip the precision, a letter jumps
    a.menu_bar_open(Some(SAMPLING));
    key(&mut a, KeyCode::Char('q'));
    assert_eq!((a.qat, a.menu), (before, Some(0)));
    let label = |a: &App| a.menu_entries(SAMPLING)[a.menu.unwrap()].label.clone();
    key(&mut a, KeyCode::Char('p'));
    assert_eq!(label(&a), "Precision");
    key(&mut a, KeyCode::Char('P'));
    assert_eq!(label(&a), "Pace output at N64 speed");
    key(&mut a, KeyCode::Char('p'));
    assert_eq!(label(&a), "Precision", "the jump goes round");
    key(&mut a, KeyCode::End);
    assert_eq!(label(&a), "Save these as my defaults");
    key(&mut a, KeyCode::Down);
    assert_eq!(label(&a), "Save these as my defaults", "the cursor stops at the last entry");
    // + and - step a value and leave the menu open
    key(&mut a, KeyCode::Home);
    assert_eq!((label(&a).as_str(), a.temperature), ("Temperature", 0.7));
    key(&mut a, KeyCode::Char('+'));
    key(&mut a, KeyCode::Char('+'));
    assert_eq!((a.temperature, a.menu_open, a.menu), (0.9, Some(SAMPLING), Some(0)));
    assert!(frame(&mut a, AT.0, AT.1).contains("0.9"), "and the menu shows the new value");
    key(&mut a, KeyCode::Char('-'));
    assert_eq!(a.temperature, 0.8);
    // Esc, F1 and F10 close
    for close in [KeyCode::Esc, KeyCode::F(1), KeyCode::F(10)] {
        a.menu_bar_open(Some(SAMPLING));
        key(&mut a, close);
        assert_eq!((a.menu, a.menu_open), (None, None), "{close:?}");
    }
    // the mouse: a name opens its menu, another name switches, the open name closes
    tap(&mut a, AT, &Hit::Menu(SAMPLING), false);
    assert_eq!((a.menu_open, a.menu), (Some(SAMPLING), Some(0)));
    tap(&mut a, AT, &Hit::Menu(VIEW), false);
    assert_eq!(a.menu_open, Some(VIEW));
    tap(&mut a, AT, &Hit::Menu(VIEW), false);
    assert_eq!((a.menu_open, a.menu), (None, None));
    // an entry runs on a click; the right button steps a value back
    tap(&mut a, AT, &Hit::Menu(SAMPLING), false);
    tap(&mut a, AT, &Hit::MenuEntry(q), false);
    assert_eq!((a.qat, a.menu), (!before, None));
    tap(&mut a, AT, &Hit::Menu(SAMPLING), false);
    tap(&mut a, AT, &Hit::MenuEntry(0), true);
    assert_eq!((a.temperature, a.menu), (0.7, None), "a right click on Temperature lowers it");
    tap(&mut a, AT, &Hit::Menu(SAMPLING), false);
    tap(&mut a, AT, &Hit::MenuEntry(0), false);
    assert_eq!(a.temperature, 0.8);
    // the pointer: over an entry it highlights it, over another name it opens that menu;
    // a motion that changes nothing asks for no frame
    assert!(!a.menu_hover(Some(&Hit::Menu(VIEW))), "nothing is open");
    a.menu_bar_open(Some(SAMPLING));
    assert!(a.menu_hover(Some(&Hit::MenuEntry(3))));
    assert_eq!(a.menu, Some(3));
    assert!(!a.menu_hover(Some(&Hit::MenuEntry(3))) && !a.menu_hover(None) && !a.menu_hover(Some(&Hit::Menu(SAMPLING))));
    assert!(a.menu_hover(Some(&Hit::Menu(VIEW))));
    assert_eq!(a.menu_open, Some(VIEW));
    // the wheel moves the cursor
    let _ = frame(&mut a, AT.0, AT.1);
    let at = a.menu.unwrap();
    mouse(&mut a, MouseEventKind::ScrollDown, 60, 20);
    assert_eq!(a.menu, Some(at + 1));
    mouse(&mut a, MouseEventKind::ScrollUp, 60, 20);
    assert_eq!(a.menu, Some(at));
    // a click outside closes it and does not reach what is behind
    let _ = frame(&mut a, AT.0, AT.1);
    assert_eq!(a.hit_at(AT.0 - 2, AT.1 - 2), Some(Hit::Backdrop(Overlay::Menu)));
    mouse(&mut a, MouseEventKind::Down(MouseButton::Left), AT.0 - 2, AT.1 - 2);
    assert_eq!((a.menu, a.menu_open, a.view), (None, None, View::Playground));
    // a view entry navigates, and marks the view in front
    a.menu_bar_open(Some(VIEW));
    let s = frame(&mut a, AT.0, AT.1);
    assert!(s.lines().any(|l| l.contains("Playground") && l.contains('●')) && !s.lines().any(|l| l.contains("Arena") && l.contains('●')), "{s}");
    choose(&mut a, VIEW, keymap::ID_VIEWS[2]);
    assert_eq!((a.view, a.menu), (View::Chat, None));
    // the chat's own menu lists the chat's actions
    key(&mut a, KeyCode::F(1));
    assert_eq!(a.menu_open, Some(OWN_MENU));
    let labels: Vec<String> = a.menu_entries(OWN_MENU).into_iter().map(|i| i.label).collect();
    assert_eq!(labels, ["Send", "Send as assistant (scripted reply)", "Regenerate the last reply", "Undo the last turn", "Token palette", "State panel", "New conversation"]);
    key(&mut a, KeyCode::Esc);
    choose(&mut a, OWN_MENU, "chat.palette");
    assert_eq!(a.focus, Focus::Palette);
}

/// Below 78 columns the one button opens a list of the seven menus, and a menu from it.
#[test]
fn the_folded_button_opens_a_list_of_the_menus_then_the_menu() {
    const AT: (u16, u16) = (77, 24);
    let mut a = in_view(View::Arena);
    let _ = frame(&mut a, AT.0, AT.1);
    key(&mut a, KeyCode::F(1));
    assert_eq!((a.menu_list, a.menu_open, a.menu), (true, None, Some(OWN_MENU)), "the list, on the view's own menu");
    let s = frame(&mut a, AT.0, AT.1);
    for name in ["Model", "Sampling", "View", "Arena", "Flags", "Tools", "Help"] {
        assert!(s.lines().skip(1).any(|l| l.contains(name)), "the list names {name}:\n{s}");
    }
    assert_eq!((0..MENUS.len()).filter(|i| a.regions.borrow().find(&Hit::Menu(*i)).is_some()).count(), 7, "every row of the list is a region");
    // ↑ ↓ and a letter move, Enter opens that menu, which now says its name on its box
    key(&mut a, KeyCode::Up);
    key(&mut a, KeyCode::Up);
    assert_eq!(a.menu, Some(SAMPLING));
    key(&mut a, KeyCode::Char('h'));
    assert_eq!(a.menu, Some(HELP));
    key(&mut a, KeyCode::Char('s'));
    key(&mut a, KeyCode::Enter);
    assert_eq!((a.menu_list, a.menu_open, a.menu), (false, Some(SAMPLING), Some(0)));
    let s = frame(&mut a, AT.0, AT.1);
    assert!(s.contains("─ Sampling ─") && s.contains("Temperature"), "{s}");
    // ← → still walk the menus; Esc returns to the list, Esc again closes
    key(&mut a, KeyCode::Right);
    assert_eq!(a.menu_open, Some(VIEW));
    key(&mut a, KeyCode::Esc);
    assert_eq!((a.menu_list, a.menu_open, a.menu), (true, None, Some(VIEW)));
    key(&mut a, KeyCode::Esc);
    assert_eq!((a.menu_list, a.menu), (false, None));
    // the mouse: the button opens and closes the list, a row opens its menu, an entry runs
    tap(&mut a, AT, &Hit::MenuButton, false);
    assert!(a.menu_list && a.menu.is_some());
    tap(&mut a, AT, &Hit::MenuButton, false);
    assert!(!a.menu_list && a.menu.is_none());
    tap(&mut a, AT, &Hit::MenuButton, false);
    tap(&mut a, AT, &Hit::Menu(OWN_MENU), false);
    assert_eq!((a.menu_list, a.menu_open), (false, Some(OWN_MENU)));
    let zoom = a.arena_zoom;
    key(&mut a, KeyCode::Esc);
    key(&mut a, KeyCode::Esc);
    choose(&mut a, VIEW, "arena.zoom");
    assert_eq!((a.arena_zoom, a.menu, a.menu_list), (!zoom, None, false));
    // in a wider frame F1 opens the menu itself again
    let _ = frame(&mut a, 78, 24);
    key(&mut a, KeyCode::F(1));
    assert_eq!((a.menu_list, a.menu_open), (false, Some(OWN_MENU)));
}

/// View, Theme opens the list of the theme module's themes, however many there are; moving
/// through it shows each at once, `Enter` keeps one, `Esc` puts the old one back.
#[test]
fn the_theme_list_is_the_theme_modules_and_shows_each_theme_as_the_cursor_moves() {
    let all = ThemeId::ALL;
    assert!(all.len() >= 2);
    let mut a = in_view(View::Playground);
    let start = a.theme;
    let at = all.iter().position(|t| *t == start).unwrap();
    choose(&mut a, VIEW, "view.theme");
    assert_eq!((a.menu_open, a.menu), (Some(VIEW), Some(at)), "the list is open on the theme in use");
    assert_eq!(a.theme_entries(start).len(), all.len());
    // tall enough for all of them: every theme is a row, by the label the theme module gives it
    let tall = all.len() as u16 + 12;
    let s = frame(&mut a, 120, tall);
    assert!(s.contains("─ Theme ─"), "{s}");
    for (i, t) in all.iter().enumerate() {
        assert!(s.contains(t.theme().label), "the list names {}:\n{s}", t.theme().label);
        assert!(a.regions.borrow().find(&Hit::MenuItem(i)).is_some(), "theme {i} is a region");
    }
    assert!(s.contains(start.about().split(' ').next().unwrap()), "the foot says what the theme is");
    // every step of the cursor is the theme on screen
    let next = (at + 1) % all.len();
    key(&mut a, if next > at { KeyCode::Down } else { KeyCode::Home });
    assert_eq!((a.menu, a.theme), (Some(next), all[next]));
    key(&mut a, KeyCode::End);
    assert_eq!(a.theme, all[all.len() - 1]);
    // + and - belong to the entries of a menu: in the list they step nothing behind it
    let density = a.density;
    for i in 0..all.len() {
        key(&mut a, if i == 0 { KeyCode::Home } else { KeyCode::Down });
        key(&mut a, KeyCode::Char('+'));
        key(&mut a, KeyCode::Char('-'));
    }
    assert_eq!((a.density, a.mouse_capture, a.menu), (density, true, Some(all.len() - 1)));
    // Esc: the theme it was opened on, and the View menu on its Theme entry
    key(&mut a, KeyCode::Esc);
    assert_eq!((a.theme, a.menu_open, a.menu), (start, Some(VIEW), Some(entry(&a, VIEW, "view.theme"))));
    // Enter keeps the theme under the cursor and closes everything
    key(&mut a, KeyCode::Enter);
    key(&mut a, KeyCode::Home);
    key(&mut a, KeyCode::Down);
    key(&mut a, KeyCode::Enter);
    assert_eq!((a.theme, a.menu, a.menu_open), (all[1], None, None));
    // the pointer shows a theme, a click keeps it; closing the bar without choosing puts
    // the old one back
    choose(&mut a, VIEW, "view.theme");
    assert!(a.menu_hover(Some(&Hit::MenuItem(0))));
    assert_eq!(a.theme, all[0]);
    a.menu_bar_close();
    assert_eq!((a.theme, a.menu), (all[1], None));
    choose(&mut a, VIEW, "view.theme");
    tap(&mut a, (120, tall), &Hit::MenuItem(0), false);
    assert_eq!((a.theme, a.menu), (all[0], None));
    // a frame too short for the list scrolls it: the cursor's theme is always on screen
    choose(&mut a, VIEW, "view.theme");
    for (i, t) in all.iter().enumerate() {
        key(&mut a, if i == 0 { KeyCode::Home } else { KeyCode::Down });
        let s = frame(&mut a, 70, 8);
        assert!(s.contains(t.theme().label), "theme {} is shown while the cursor is on it:\n{s}", t.theme().label);
    }
    key(&mut a, KeyCode::F(1));
    assert_eq!((a.theme, a.menu), (all[0], None), "F1 closes and puts the theme back");
    a.theme = start;
}

/// A menu taller than the frame scrolls its entries and keeps its foot: at 70x18 every
/// entry of every menu can be reached and read.
#[test]
fn a_menu_taller_than_the_frame_scrolls_and_keeps_its_foot() {
    let mut a = in_view(View::Playground);
    let mut scrolled = 0;
    for m in 0..MENUS.len() {
        a.menu_bar_open(Some(m));
        let items = a.menu_entries(m);
        key(&mut a, KeyCode::Home);
        for (i, it) in items.iter().enumerate() {
            assert_eq!(a.menu, Some(i));
            let s = frame(&mut a, 70, 18);
            let label: String = it.label.chars().take(24).collect();
            assert!(s.contains(&label), "{}: entry {i} {:?} is on screen while the cursor is on it:\n{s}", MENUS[m], it.label);
            let word = it.tip.split(' ').next().unwrap_or("");
            assert!(!word.is_empty() && s.contains(word), "{}: the foot of {:?} starts with its tip:\n{s}", MENUS[m], it.label);
            assert!(a.regions.borrow().find(&Hit::MenuEntry(i)).is_some());
            if a.regions.borrow().hits.iter().any(|(_, h)| matches!(h, Hit::Scrollbar { target: Scroll::Menu, .. })) {
                scrolled += 1;
            }
            key(&mut a, KeyCode::Down);
        }
        a.menu_bar_close();
    }
    assert!(scrolled > 0, "at 70x18 at least the Sampling and Tools menus scroll");
    // in a frame that has the room no foot is cut: every entry's words are whole, in every
    // view (a group of ops lists its ops as far as they fit)
    for v in View::ALL {
        a.switch_view(v);
        for m in 0..MENUS.len() {
            a.menu_bar_open(Some(m));
            for (i, it) in a.menu_entries(m).iter().enumerate() {
                key(&mut a, if i == 0 { KeyCode::Home } else { KeyCode::Down });
                let s = frame(&mut a, 120, 44);
                let foot = s.lines().rev().find(|l| !l.trim().is_empty() && !l.contains('└')).unwrap_or("");
                assert!(it.id == "tools.groups" || !foot.contains('…'), "{v:?} {}: the foot of {:?} is cut:\n{s}", MENUS[m], it.label);
                assert!(squeeze(&s).contains(&squeeze(&it.tip)) || it.id == "tools.groups", "{v:?} {}: {:?}\n{s}", MENUS[m], it.label);
            }
            a.menu_bar_close();
        }
    }
    a.switch_view(View::Playground);
    // and the Sampling menu is whole
    a.menu_bar_open(Some(SAMPLING));
    let s = frame(&mut a, 120, 36);
    assert!(!a.regions.borrow().hits.iter().any(|(_, h)| matches!(h, Hit::Scrollbar { .. })));
    assert!(squeeze(&s).contains(&squeeze("Sampling temperature; 0 is greedy. t raises it by 0.1, T lowers it.")), "{s}");
}

/// An entry that does not apply in the current view stays in its place, faint, says where
/// it applies, and does nothing. The bar keeps its shape in every view.
#[test]
fn an_entry_that_does_not_apply_stays_in_place_faint_and_says_where_it_applies() {
    let mut a = in_view(View::Playground);
    let shape: Vec<Vec<&'static str>> = [0, SAMPLING, VIEW, 4, HELP].iter().map(|m| a.menu_entries(*m).iter().map(|i| i.id).collect()).collect();
    for v in View::ALL {
        a.switch_view(v);
        let here: Vec<Vec<&'static str>> = [0, SAMPLING, VIEW, 4, HELP].iter().map(|m| a.menu_entries(*m).iter().map(|i| i.id).collect()).collect();
        assert_eq!(here, shape, "{v:?}: only the fourth menu changes with the view");
        assert!(a.menu_entries(OWN_MENU).iter().all(|i| i.does == Does::Nothing || i.enabled), "{v:?}: its own menu holds what applies to it");
    }
    a.switch_view(View::Eval);
    let items = a.menu_entries(SAMPLING);
    assert!(items.iter().all(|i| !i.enabled && i.tip.starts_with("Applies to the playground")), "sampling does not apply to the eval suite");
    assert_eq!(items[0].tip, "Applies to the playground, the arena and chat. Sampling temperature; 0 is greedy.");
    let heat = &items[entry(&a, SAMPLING, "sampling.heat")];
    assert_eq!(heat.label, "Colour tokens by log-prob");
    // chosen, it does nothing and the menu stays so that its foot can be read
    let (temp, qat) = (a.temperature, a.qat);
    a.menu_bar_open(Some(SAMPLING));
    assert_eq!(a.menu, Some(0), "no entry applies: the cursor is on the first");
    key(&mut a, KeyCode::Enter);
    key(&mut a, KeyCode::Char('+'));
    assert_eq!((a.temperature, a.qat, a.menu_open), (temp, qat, Some(SAMPLING)));
    let (buf, _) = bar_frame(&mut a, 120, 36);
    let s = rows(&buf).join("\n");
    assert!(s.contains("Applies to the playground, the arena and"), "{s}");
    let r = a.regions.borrow().find(&Hit::MenuEntry(1)).unwrap();
    assert_eq!(buf[(r.x + 1, r.y)].fg, a.theme.theme().color(theme::Role::Faint, a.depth), "an entry that does not apply is faint");
    a.menu_bar_close();
    // where some of a menu applies, the cursor starts on the first entry that does
    a.switch_view(View::Chat);
    a.menu_bar_open(Some(SAMPLING));
    assert_eq!(a.menu, Some(0));
    let items = a.menu_entries(SAMPLING);
    assert_eq!(items[entry(&a, SAMPLING, "sampling.max")].label, "Reply cap", "the chat's row of the same entry");
    let heat = &items[entry(&a, SAMPLING, "sampling.heat")];
    assert!(!heat.enabled && heat.tip.starts_with("Applies to the playground and the arena."), "{}", heat.tip);
    a.menu_bar_open(Some(0));
    assert_eq!(a.menu_entries(0)[a.menu.unwrap()].id, keymap::ID_MODEL_ACTIONS[0]);
    a.switch_view(View::Lab);
    a.menu_bar_open(Some(0));
    assert_eq!(a.menu_entries(0)[a.menu.unwrap()].id, "model.info", "in the lab the first Model entry that applies");
}

/// The key reference scrolls by the keyboard and the wheel, opens on the current view's
/// keys, and only `Esc`, `?` or a click outside close it. The token palette is a list the
/// mouse can use.
#[test]
fn mouse_help_and_palette_overlays() {
    let mut a = in_view(View::Chat);
    a.help_open();
    assert!(a.help && a.menu.is_none());
    let (w, h) = (100, 24);
    let top = frame(&mut a, w, h);
    assert!(top.contains("─ All keys ─"), "{top}");
    let first = top.lines().position(|l| l.contains("Chat")).expect("the current view's keys come first");
    assert!(top.lines().take(first).all(|l| !l.contains("Playground")), "{top}");
    // ↑ ↓ PgUp PgDn Home End scroll it, within what there is
    key(&mut a, KeyCode::Up);
    assert_eq!(a.help_scroll, 0);
    key(&mut a, KeyCode::Down);
    assert_eq!(a.help_scroll, 1);
    assert_ne!(frame(&mut a, w, h), top, "the text moved");
    key(&mut a, KeyCode::PageDown);
    let page = a.help_scroll - 1;
    assert!(page >= 10, "a page is most of the box: {page}");
    key(&mut a, KeyCode::PageUp);
    assert_eq!(a.help_scroll, 1);
    key(&mut a, KeyCode::End);
    let max = a.help_scroll;
    assert!(max > page, "the reference is longer than two pages at {w}x{h}");
    let end = frame(&mut a, w, h);
    assert!(end.contains("typing filters the settings by name"), "the last rows are on screen at the end:\n{end}");
    key(&mut a, KeyCode::Down);
    key(&mut a, KeyCode::PageDown);
    assert_eq!(a.help_scroll, max, "it does not scroll past its end");
    key(&mut a, KeyCode::Up);
    assert_eq!(a.help_scroll, max - 1, "and one line up from the end is one line");
    key(&mut a, KeyCode::Home);
    assert_eq!(a.help_scroll, 0);
    assert_eq!(frame(&mut a, w, h), top);
    // every other key is swallowed: it neither closes the reference nor reaches the view
    let (focus, qat) = (a.focus, a.qat);
    for c in ['x', 'q', 'i', '1'] {
        key(&mut a, KeyCode::Char(c));
    }
    key(&mut a, KeyCode::Enter);
    key(&mut a, KeyCode::Tab);
    assert_eq!((a.help, a.view, a.focus, a.qat), (true, View::Chat, focus, qat));
    // the wheel scrolls it three lines; a click inside keeps it, outside closes it
    let _ = frame(&mut a, w, h);
    mouse(&mut a, MouseEventKind::ScrollDown, 50, 12);
    assert_eq!(a.help_scroll, 3);
    mouse(&mut a, MouseEventKind::ScrollUp, 50, 12);
    assert_eq!(a.help_scroll, 0);
    mouse(&mut a, MouseEventKind::Down(MouseButton::Left), 50, 12);
    assert!(a.help, "a click on the reference itself keeps it open");
    assert_eq!(a.hit_at(0, 23), Some(Hit::Backdrop(Overlay::Help)));
    mouse(&mut a, MouseEventKind::Down(MouseButton::Left), 0, 23);
    assert!(!a.help, "a click outside closes it");
    // Esc and ? close it
    for close in [KeyCode::Esc, KeyCode::Char('?')] {
        a.help_open();
        key(&mut a, KeyCode::Down);
        key(&mut a, close);
        assert!(!a.help, "{close:?}");
        a.help_open();
        assert_eq!(a.help_scroll, 0, "it opens at its top");
        a.help = false;
    }
    // it uses the terminal's width up to 110 columns, and nothing in it is cut
    a.help_open();
    let _ = frame(&mut a, 200, 50);
    let body = a.regions.borrow().find(&Hit::OverlayBody(Overlay::Help)).unwrap();
    assert_eq!((body.width, body.x), (110, 45));
    let _ = frame(&mut a, 80, 24);
    assert_eq!(a.regions.borrow().find(&Hit::OverlayBody(Overlay::Help)).unwrap().width, 76);
    // line by line from the top: the first row of the box each time, then the rest of the last frame
    let mut seen = String::new();
    key(&mut a, KeyCode::Home);
    let mut last = usize::MAX;
    while a.help_scroll != last {
        last = a.help_scroll;
        let f = frame(&mut a, 80, 24);
        key(&mut a, KeyCode::Down);
        let body: Vec<&str> = f.lines().skip(2).take(18).collect();
        seen.push_str(&if a.help_scroll == last { body.join("\n") } else { body[0].to_string() });
        seen.push('\n');
    }
    let seen = squeeze(&seen);
    for (keys, words) in a.help_rows() {
        assert!(seen.contains(&squeeze(words)), "the reference at 80 columns holds all of {keys:?} {words:?}");
    }
    assert!(!seen.contains('…'), "no line of the reference is cut");
    a.help = false;
    // the Help menu's entry opens it, from a menu
    choose(&mut a, HELP, "help.keys");
    assert!(a.help && a.menu.is_none() && a.menu_open.is_none());
    // opening a menu closes it
    a.menu_bar_open(None);
    assert!(!a.help && a.menu.is_some());
    a.menu_bar_close();

    // palette: click inserts the token and returns to the message box
    let mut a = chat_app();
    ctrl(&mut a, 't');
    assert_eq!(a.focus, Focus::Palette);
    click(&mut a, &Hit::PaletteItem(4));
    assert_eq!(a.focus, Focus::Prompt);
    assert_eq!(a.chat.input.text, "<|lain|>");
    // the wheel moves through the list; a click outside closes it
    ctrl(&mut a, 't');
    let (x, y) = scroll_cell(&mut a, |s| matches!(s, Scroll::Palette));
    let before = a.chat.palette_sel;
    mouse(&mut a, MouseEventKind::ScrollDown, x, y);
    assert_eq!(a.chat.palette_sel, before + 3);
    let (x, y) = cell_of(&mut a, |h| matches!(h, Hit::Backdrop(Overlay::Palette))).expect("the palette has a backdrop");
    mouse(&mut a, MouseEventKind::Down(MouseButton::Left), x, y);
    assert_eq!(a.focus, Focus::Prompt);
    assert_eq!(a.chat.input.text, "<|lain|>", "closing inserts nothing");
}

/// Help, About tachibana: the version, the models root and where it came from, the
/// settings file, the size of the registry.
#[test]
fn about_says_the_version_the_models_root_the_settings_file_and_the_registry() {
    let mut a = in_view(View::Playground);
    choose(&mut a, HELP, "help.about");
    assert!(a.about && a.menu.is_none() && !a.help);
    let s = frame(&mut a, 120, 36);
    assert!(s.contains("─ About tachibana ─"), "{s}");
    assert!(s.contains(&format!("tachibana {}", env!("CARGO_PKG_VERSION"))), "{s}");
    assert!(squeeze(&s).contains(&squeeze(&a.root.display().to_string())), "the models root, whole:\n{s}");
    assert!(s.contains("found beside the binary (library/)"), "where the root came from, as the settings table words it:\n{s}");
    assert!(s.contains("none: this run reads and writes no settings file"), "{s}");
    assert!(s.contains(&format!("{} in the registry", ops::OPS.len())), "{s}");
    assert_eq!(a.about_rows().len(), 6);
    assert_eq!(a.hit_at(0, 0), Some(Hit::Backdrop(Overlay::About)));
    // a click on it keeps it, any key or a click outside closes it
    let body = a.regions.borrow().find(&Hit::OverlayBody(Overlay::About)).unwrap();
    mouse(&mut a, MouseEventKind::Down(MouseButton::Left), body.x + 2, body.y + 1);
    assert!(a.about);
    mouse(&mut a, MouseEventKind::Down(MouseButton::Left), 0, 0);
    assert!(!a.about);
    a.about_open();
    let view = a.view;
    key(&mut a, KeyCode::Char('2'));
    assert_eq!((a.about, a.view), (false, view), "the key closes it and goes no further");
    // it says where a root named on the command line came from
    a.change_settings(|s| s.outrank(settings::key::MODELS_ROOT, json!("/somewhere"), settings::Source::CommandLine));
    assert!(a.about_rows().iter().any(|(k, v)| k == "it comes from" && v == "command line"));
    // at the smallest frame it is inside it
    a.about_open();
    let _ = frame(&mut a, 70, 18);
    let body = a.regions.borrow().find(&Hit::OverlayBody(Overlay::About)).unwrap();
    assert!(body.right() <= 70 && body.bottom() <= 18);
}

/// What an app shows after a key or a menu entry: everything either can change.
fn fingerprint(a: &App) -> String {
    format!(
        "{:?}",
        (
            (a.view, a.focus, a.help, a.about, a.menu, a.menu_open, a.menu_list, a.sel, a.qat, a.k_override, a.n64_pace, a.heat),
            (a.seed_random, a.seed, a.temperature, a.top_p, a.max_tokens, a.preset_idx, &a.arena, a.arena_focus, a.arena_ref, a.arena_zoom, a.arena_nway),
            (a.chat.raw_view, a.chat.ctx_view, a.chat.conv.cfg.reply_cap, a.chat.conv.turns.len(), &a.chat.input.text, a.chat.side_sel, a.quit, a.running(), a.mouse_capture),
            (&a.input.text, a.eval_sort, a.eval.files.len(), a.theme, a.density, a.config_view, a.ctx_menu.is_some(), a.flag.dialog.is_some(), a.flag.count),
            (&a.lab.filter, &a.lab.form.op, a.lab.form_sel, a.lab.browser.is_some(), a.lab.editing.is_some(), a.lab.result.is_some(), a.mem_warn.is_some(), a.mem_exit_ok),
        )
    )
}

/// The focus a row's key is typed in, as the table's doc says: a plain key of one lab pane
/// or of the settings list in that pane, `Tab` where the keyboard is, the rest in key mode.
fn typed_in(a: &App, row: &Action) -> Focus {
    let plain = row.key.map(|(_, mods)| mods == KeyModifiers::NONE).unwrap_or(false);
    match (row.views, row.focus) {
        (keymap::LB, keymap::LFORM) if plain => Focus::LabForm,
        (keymap::LB, keymap::LRESULT) if plain => Focus::LabResult,
        (keymap::LB, keymap::LJOBS) if plain => Focus::LabJobs,
        (keymap::ST, keymap::SETTINGS) if plain => Focus::Settings,
        _ if row.here => a.focus,
        _ => Focus::Normal,
    }
}

/// The table walk. Every row that has an id has a tip; every row of a menu is an entry of
/// that menu in each view it applies to, and choosing the entry does exactly what typing
/// the row's key does, or performs the row's act. It runs on the built-in settings with no
/// save target, so "Save these as my defaults" has nowhere to write.
#[test]
fn every_row_has_a_tip_and_its_menu_entry_sends_its_key_or_performs_its_act() {
    let probe = in_view(View::Playground);
    let no_target = |s: &settings::Settings| s.save_to.is_none() && s.file().is_none() && s.mode() == "builtin";
    assert!(probe.with_settings(no_target) && probe.ctx.read_settings(no_target), "the walk runs on Settings::builtin(): no file, no save target");
    assert!(matches!(settings::Settings::builtin().save(), Ok(settings::Saved::NoTarget)), "a save without a target writes nothing");
    assert_ledger_is_temp(&probe);
    let table = probe.keymap.clone();
    drop(probe);
    let views = |mask: u8| View::ALL.into_iter().filter(move |v| mask & keymap::view_bit(*v) != 0);
    let (mut with_tip, mut by_key, mut by_act) = (0, 0, 0);
    let mut dirs: Vec<PathBuf> = Vec::new();

    // ids: one entry per id, and the rows that share an id are of different views
    for (i, row) in table.iter().enumerate() {
        assert!(row.menu.is_none() && row.strip.is_empty() || !row.id.is_empty(), "row {i} ({:?}) is in a menu or on the strip and has no id", row.label);
        assert!(row.id.is_empty() || !row.label.is_empty() || row.special == Special::Groups, "{}: no name", row.id);
        for other in table.iter().skip(i + 1).filter(|o| !row.id.is_empty() && o.id == row.id) {
            assert_eq!(row.views & other.views, 0, "{}: two rows for one view", row.id);
            assert!(row.menu == other.menu || row.menu.is_none() || other.menu.is_none(), "{}: the rows of one entry are in one menu", row.id);
        }
        // a stepper has a way back, or is the one whose way back is its cycle reversed
        assert!(row.back.is_none() || row.ctl == Ctl::Stepper, "{}: only a stepper has a second key", row.id);
    }

    for row in table.iter().filter(|r| !r.id.is_empty()) {
        for v in views(row.views) {
            // 1. the tip: a title, words, the key, and the value where the row has one
            let mut a = in_view(v);
            dirs.extend([a.report_dir.clone(), a.flag.dir.clone()]);
            if row.special != Special::Groups {
                let tip = a.tip_text(&Tip::Action(row.id)).unwrap_or_else(|| panic!("{} in {v:?}: no tip", row.id));
                assert_eq!(tip.title, a.label_of(row), "{}", row.id);
                assert!(!tip.title.is_empty() && !tip.text.is_empty() && tip.text.iter().all(|l| l.len() >= 12), "{} in {v:?}: {tip:?}", row.id);
                assert_eq!(tip.rows.iter().find(|(k, _)| k == "key").map(|(_, keys)| keys.as_str()), if row.keys.is_empty() { None } else { Some(row.keys) }, "{}", row.id);
                assert_eq!(tip.rows.iter().any(|(k, _)| k == "now"), row.value.is_some(), "{}", row.id);
                if let Some(f) = row.value {
                    assert!(!f(&a).is_empty(), "{}: its value", row.id);
                }
                if let Some(d) = settings::def(row.setting) {
                    assert_eq!(tip.text[0], d.tip, "{}: a row of a setting starts with the setting's own definition", row.id);
                    assert!(tip.rows.iter().any(|(k, w)| k == "default" && w == &format!("Settings, {}, {}", d.group.label(), d.name)), "{}: {tip:?}", row.id);
                    assert!(tip.rows.iter().any(|(k, _)| k == "choices" || k == "range"), "{}", row.id);
                } else {
                    assert!(row.setting.is_empty(), "{}: {:?} is not a setting", row.id, row.setting);
                }
                with_tip += 1;
            }
            let Some(m) = row.menu else { continue };
            let m = Menu::ALL.iter().position(|x| *x == m).unwrap();
            if row.special == Special::Groups {
                continue;
            }
            // 2. the entry: where the table puts it, named and keyed as the row says
            let items = a.menu_entries(m);
            let i = items.iter().position(|it| it.id == row.id).unwrap_or_else(|| panic!("{} in {v:?}: not in menu {m}", row.id));
            let it = &items[i];
            assert_eq!((it.label.as_str(), it.key), (a.label_of(row).as_str(), row.keys), "{} in {v:?}", row.id);
            assert!(!it.tip.is_empty() && !it.tip.starts_with("Applies to"), "{} in {v:?}: {}", row.id, it.tip);
            assert!(it.enabled, "{} in {v:?}: it applies here", row.id);
            // 3. choosing it against its key, or its act, on a twin
            let mut twin = in_view(v);
            dirs.extend([twin.report_dir.clone(), twin.flag.dir.clone()]);
            assert_eq!(fingerprint(&a), fingerprint(&twin), "two apps in {v:?} start alike");
            let planned = a.row_act(row, 1);
            choose(&mut a, m, row.id);
            match (row.special, row.act, row.key) {
                (Special::Themes, _, _) => {
                    assert_eq!((a.menu_open, a.menu.is_some()), (Some(m), true), "{}: the theme list is open", row.id);
                    a.menu_bar_close();
                    by_act += 1;
                }
                (Special::Keys, _, _) => {
                    assert!(a.help && a.menu.is_none(), "{}", row.id);
                    by_act += 1;
                }
                (special, act, key) => {
                    let expect = match (special, act, key) {
                        (Special::Go(to), _, _) => Act::View(to),
                        (Special::Mouse, _, _) => Act::Mouse,
                        (Special::Run, _, _) => Act::RunStop,
                        (Special::Density, _, _) => Act::Density(Density::Compact),
                        (_, Some(act), _) => act,
                        (_, None, Some((code, mods))) => Act::Key(code, mods, typed_in(&twin, row)),
                        (_, None, None) => panic!("{}: a menu entry with nothing to do", row.id),
                    };
                    assert_eq!(planned, Some(expect), "{} in {v:?}", row.id);
                    match expect {
                        // its key, typed where the table says
                        Act::Key(code, mods, focus) if act.is_none() && special == Special::None => {
                            twin.press(code, mods, focus);
                            by_key += 1;
                        }
                        other => {
                            twin.act(other);
                            by_act += 1;
                        }
                    }
                    assert_eq!((a.menu, a.menu_open), (None, None), "{} in {v:?}: the menu is closed", row.id);
                    assert_eq!(fingerprint(&a), fingerprint(&twin), "{} in {v:?}: the entry and {:?} differ", row.id, row.keys);
                }
            }
            a.cancel_job();
            twin.cancel_job();
        }
    }
    // what a few acts are, so that "the same on both" cannot mean "nothing on both"
    let mut a = in_view(View::Playground);
    choose(&mut a, 0, "model.info");
    assert_eq!((a.view, a.lab.form.op.as_str(), a.focus), (View::Lab, "model_info", Focus::LabForm));
    choose(&mut a, VIEW, keymap::ID_VIEWS[5]);
    assert_eq!(a.view, View::Settings);
    choose(&mut a, VIEW, "view.density");
    assert_eq!(a.density, Density::Compact);
    choose(&mut a, VIEW, "view.mouse");
    assert!(!a.mouse_capture);
    choose(&mut a, HELP, "help.quit");
    assert!(a.quit);
    // "Save these as my defaults" and "Back to my defaults" were chosen in three views:
    // there is still no file and no target
    assert!(a.with_settings(no_target) && a.ctx.read_settings(no_target));
    println!("{} rows, {} with an id; {with_tip} tips, {by_key} entries against their key, {by_act} against their act", table.len(), table.iter().filter(|r| !r.id.is_empty()).count());
    assert!(with_tip >= 150 && by_key >= 70 && by_act >= 60, "{with_tip} tips, {by_key} by key, {by_act} by act");
    for d in dirs {
        let _ = std::fs::remove_dir_all(d);
    }
}

/// The Tools menu has one entry per group of the lab's ops, whatever the registry holds,
/// and each opens the lab on its group.
#[test]
fn the_tools_menu_lists_the_groups_of_the_registry() {
    let mut a = in_view(View::Playground);
    let groups: Vec<usize> = (0..lab::GROUPS.len()).filter(|g| ops::OPS.iter().any(|o| lab::group_of(o.name) == *g)).collect();
    assert!(groups.len() >= 10);
    let items = a.menu_entries(TOOLS);
    assert_eq!(items.len(), 3 + groups.len(), "the memory guard, resources, the browser, and one entry per group");
    assert_eq!((items[0].id, items[0].key, items[0].value.as_str()), (keymap::ID_MEMORY, "Ctrl-G", "default"));
    let mut listed = 0;
    for (it, g) in items[3..].iter().zip(&groups) {
        assert_eq!((it.label.as_str(), it.does, it.enabled), (lab::GROUPS[*g], Does::Act(Act::LabGroup(*g)), true));
        let ops_of: Vec<&str> = ops::OPS.iter().filter(|o| lab::group_of(o.name) == *g).map(|o| o.name).collect();
        assert!(it.tip.ends_with(&format!("{}.", ops_of.join(", "))), "the foot names the group's ops: {}", it.tip);
        listed += ops_of.len();
    }
    assert_eq!(listed, ops::OPS.len(), "every op of the registry is in one group's entry");
    assert!(items[3].sep && !items[4].sep, "a rule before the groups");
    // an entry opens the lab on its group
    let g = groups[3];
    a.menu_bar_open(Some(TOOLS));
    key(&mut a, KeyCode::Home);
    for _ in 0..(3 + 3) {
        key(&mut a, KeyCode::Down);
    }
    key(&mut a, KeyCode::Enter);
    assert_eq!((a.view, a.menu, a.focus), (View::Lab, None, Focus::Normal));
    assert_eq!(lab::group_of(a.lab.form.op.as_str()), g);
    // an entry that opens an op: the lab on that op, and the foot ends with what the registry
    // says the op is (the first sentence of its summary)
    let resources = &a.menu_entries(TOOLS)[1];
    assert_eq!(resources.label, "Resources…");
    let summary = ops::find_op("resources").unwrap().summary;
    let said = resources.tip.split("resources: ").nth(1).expect("the op's name, then its summary");
    assert!(said.len() > 20 && summary.starts_with(said), "{}", resources.tip);
    choose(&mut a, TOOLS, "tools.resources");
    assert_eq!((a.view, a.lab.form.op.as_str()), (View::Lab, "resources"));
    // the memory guard entry is its key, in the lab where the key is known today
    assert_eq!(a.menu_entries(TOOLS)[0].value, "default");
    choose(&mut a, TOOLS, keymap::ID_MEMORY);
    assert!(a.status.starts_with("memory guard: off until exit"), "{}", a.status);
}

/// The hints of the status row, the menus, the key reference and the balloon are all
/// generated from one table: an action added to it shows up in all four.
#[test]
fn keymap_table_feeds_hints_menu_and_help() {
    let mut a = in_view(View::Playground);
    let tip = "Frobnicates the frob, which is what a frob is for.";
    // (a row of the shared table, bound as the app binds its own: the four interactive views, every pane)
    let row = tachibana::ui::Action {
        id: "test.frob",
        label: "Frobnicate now",
        menu: Some("Tools"),
        tip,
        keys: &["F12"],
        back: &[],
        web: None,
        views: &["playground", "arena", "chat", "eval"],
        panes: &tachibana::ui::PANES,
        ctl: "none",
        strip: None,
        setting: None,
        sep: false,
        rank: 0,
        hint: Some("frobnicate"),
        help: Some("frobnicates the frob"),
        effect: tachibana::ui::Effect::Local { name: "none" },
        shown: "F12",
        value: None,
        here: false,
        strip_first: false,
    };
    let action: Action = Action::of(Box::leak(Box::new(row)));
    assert_eq!(action.special, Special::None);
    assert!(!a.hints().iter().any(|h| h.keys == "F12") && !a.menu_items().iter().any(|i| i.label == "Frobnicate now"));
    a.keymap.insert(0, action);
    // the hints, first because it is ranked first
    let hints = a.hints();
    assert_eq!((hints[0].keys, hints[0].label.as_str(), hints[0].key), ("F12", "frobnicate", Some((KeyCode::F(12), KeyModifiers::NONE))));
    assert!(ui::hints(&a).iter().any(|h| h.keys == "F12" && h.label == "frobnicate"));
    // the menu: the first entry of Tools, with its key and its foot
    let items = a.menu_entries(TOOLS);
    assert_eq!((items[0].label.as_str(), items[0].key, items[0].tip.as_str(), items[0].enabled), ("Frobnicate now", "F12", tip, true));
    a.menu_bar_open(Some(TOOLS));
    let s = frame(&mut a, W, H);
    assert!(s.contains("Frobnicate now") && s.contains("F12") && s.contains("Frobnicates the frob, which is"), "menu:\n{s}");
    key(&mut a, KeyCode::Esc);
    // the key reference
    a.help_open();
    assert!(frame(&mut a, W, H).contains("frobnicates the frob"), "key reference");
    assert!(a.help_rows().contains(&("F12", "frobnicates the frob")));
    key(&mut a, KeyCode::Esc);
    // the balloon
    let t = a.tip_text(&Tip::Action("test.frob")).unwrap();
    assert_eq!((t.title.as_str(), t.text.as_slice(), t.rows.as_slice()), ("Frobnicate now", [tip.to_string()].as_slice(), [("key".to_string(), "F12".to_string())].as_slice()));
    // every view and focus: each hint and menu entry comes from a table row
    for v in View::ALL {
        a.switch_view(v);
        for f in [Focus::Normal, Focus::Prompt, Focus::Output, Focus::Strip, Focus::Table] {
            a.focus = f;
            for h in ui::hints(&a) {
                assert!(a.keymap.iter().any(|r| r.keys == h.keys && r.hint == h.label && r.key == h.key), "{v:?} {f:?}: hint {} {} has no table row", h.keys, h.label);
            }
        }
        a.focus = Focus::Normal;
        for i in a.menu_items() {
            assert!(a.keymap.iter().any(|r| r.id == i.id && r.keys == i.key), "{v:?}: menu entry {} has no table row", i.label);
        }
    }
    // the view keys
    a.switch_view(View::Playground);
    for (c, v) in [('2', View::Arena), ('3', View::Chat), ('4', View::Eval), ('1', View::Playground)] {
        a.focus = Focus::Normal;
        key(&mut a, KeyCode::Char(c));
        assert_eq!(a.view, v);
    }
}

/// The hints: the most important keys of the pane first, one hint per key, and the last
/// two always the menus and explain (`F9` where `?` is a character).
#[test]
fn hints_rank_the_keys_of_the_pane_and_always_end_with_the_menus_and_explain() {
    let texts = |a: &App| a.hints().into_iter().map(|h| format!("{} {}", h.keys, h.label)).collect::<Vec<_>>();
    let mut a = in_view(View::Playground);
    let h = texts(&a);
    assert_eq!(h[..4], ["Enter run", "i prompt", "↑↓ model", "Space model actions"], "{h:?}");
    assert_eq!(h[h.len() - 2..], ["F1 menus", "? explain"]);
    // the keys, their words and their order are the design's frames; `Tab next pane` comes
    // after them and closes the pane's keys on the status row (`Hint::closes`)
    assert_eq!(h[4], "Tab next pane");
    assert!(a.hints()[4].closes && a.hints().iter().filter(|x| x.closes).count() == 1);
    a.switch_view(View::Arena);
    assert_eq!(a.focus, Focus::Output, "the arena opens on its panes");
    assert_eq!(texts(&a)[..5], ["Enter run all", "← → slot", "+ - add, remove", "Z zoom", "F5 pick winner"]);
    a.switch_view(View::Chat);
    assert_eq!(texts(&a)[..5], ["Enter send", "Ctrl-R regenerate", "Ctrl-Z undo", "Ctrl-T tokens", "Ctrl-Y send as assistant"]);
    a.switch_view(View::Eval);
    assert_eq!(texts(&a)[..6], ["Enter run", "↑↓ row", "o sort", "f add file", "Space model actions", "Tab next pane"]);
    a.switch_view(View::Lab);
    a.focus = Focus::LabForm;
    assert_eq!(texts(&a)[..7], ["↑↓ field", "Enter edit", "Ctrl-R run", "Tab next pane", "b browse", "+ add item", "Del unset"]);
    a.switch_view(View::Settings);
    a.focus = Focus::Settings;
    assert_eq!(texts(&a), ["↑↓ setting", "← → change", "Enter edit", "Tab next pane", "Del default", "b browse", "F1 menus", "? explain"]);
    // every view and focus: two at least, each key once, the last two as promised
    let text = [Focus::Prompt, Focus::Path, Focus::SideEdit, Focus::LabEdit, Focus::SettingsEdit];
    let all = [Focus::Normal, Focus::Prompt, Focus::Path, Focus::Side, Focus::SideEdit, Focus::Palette, Focus::LabForm, Focus::LabResult, Focus::LabJobs, Focus::LabEdit, Focus::Output, Focus::Strip, Focus::Table, Focus::Detail, Focus::Settings, Focus::SettingsEdit];
    for v in View::ALL {
        a.switch_view(v);
        for f in all {
            a.focus = f;
            let h = a.hints();
            let n = h.len();
            assert!(n >= 2, "{v:?} {f:?}");
            assert_eq!((h[n - 2].keys, h[n - 2].label.as_str(), h[n - 2].key), ("F1", "menus", Some((KeyCode::F(1), KeyModifiers::NONE))), "{v:?} {f:?}");
            let explain = if text.contains(&f) { ("F9", KeyCode::F(9)) } else { ("?", KeyCode::Char('?')) };
            assert_eq!((h[n - 1].keys, h[n - 1].label.as_str(), h[n - 1].key), (explain.0, "explain", Some((explain.1, KeyModifiers::NONE))), "{v:?} {f:?}");
            for (i, x) in h.iter().enumerate() {
                assert!(!h[..i].iter().any(|y| y.keys == x.keys), "{v:?} {f:?}: {} is listed twice", x.keys);
            }
        }
    }
    // an open menu and the key reference have their own keys, whatever pane had the keyboard
    a.switch_view(View::Chat);
    a.focus = Focus::Prompt;
    a.menu_bar_open(None);
    assert_eq!(texts(&a), ["← → menu", "↑↓ entry", "Enter choose", "+ - step", "Esc close", "F1 menus"]);
    a.help_open();
    assert_eq!(texts(&a), ["↑↓ scroll", "PgUp PgDn page", "Home top", "End end", "Esc close", "F1 menus", "? close"]);
    // every key the two name does what it says
    key(&mut a, KeyCode::F(1));
    assert!(!a.help && a.menu_open == Some(OWN_MENU), "F1 goes from the reference to the menus");
    key(&mut a, KeyCode::F(1));
    assert!(a.menu.is_none());
    a.help_open();
    assert!(frame(&mut a, 120, 36).contains("↑↓ scroll   PgUp PgDn page   Home top   End end   Esc close"), "the reference's foot is its own keys");
    a.help = false;
    assert_eq!(texts(&a)[0], "Enter send");
}

/// `b` (browse) in the form, `↓` in a path's text box, `q` (FP32 / N64) and `a` (add a
/// site) in the result are hints of their focus, lines of the key reference and entries of
/// the lab's menu, and each of them does what the key does. A menu entry of one pane sends
/// its key in that pane: in the op browser a letter would be typed into the filter.
#[test]
fn lab_browse_sweep_and_site_keys_are_in_the_hints_the_help_and_the_menu() {
    let (_p, mut a) = lab_app(32 * GIB);
    let hint = |a: &mut App, f: Focus, keys: &str| {
        a.focus = f;
        ui::hints(a).into_iter().find(|h| h.keys == keys).map(|h| (h.label, h.key))
    };
    let none = KeyModifiers::NONE;
    assert_eq!(hint(&mut a, Focus::LabForm, "b"), Some(("browse".to_string(), Some((KeyCode::Char('b'), none)))));
    assert_eq!(hint(&mut a, Focus::LabEdit, "↓"), Some(("browse".to_string(), Some((KeyCode::Down, none)))));
    assert_eq!(hint(&mut a, Focus::LabResult, "q"), Some(("FP32 / N64".to_string(), Some((KeyCode::Char('q'), none)))));
    assert_eq!(hint(&mut a, Focus::LabResult, "a"), Some(("add site".to_string(), Some((KeyCode::Char('a'), none)))));
    // not where the key means something else: the op browser filters on letters
    assert_eq!((hint(&mut a, Focus::Normal, "b"), hint(&mut a, Focus::Normal, "q"), hint(&mut a, Focus::LabForm, "q"), hint(&mut a, Focus::LabResult, "b")), (None, None, None, None));
    let help = a.help_rows();
    assert!(help.iter().any(|(k, h)| *k == "b" && h.contains("directory browser") && h.contains("Space folds")), "{help:?}");
    assert!(help.iter().any(|(k, h)| *k == "q" && h.contains("FP32 and N64") && h.contains("adds a site") && h.contains("as a term")));
    // a hint sends its key in the focus it is shown in
    lab_goto(&mut a, "flags_list");
    let ledger = a.lab.form.rows().iter().position(|r| a.lab.form.name(&r.path) == "ledger").unwrap();
    a.focus = Focus::LabForm;
    a.lab.form_sel = ledger;
    let (_, Some((code, mods))) = hint(&mut a, Focus::LabForm, "b").unwrap() else { panic!("the b hint has a key") };
    a.on_key(KeyEvent::new(code, mods));
    assert!(a.lab.browser.is_some(), "the hint's key opens the browser: {}", a.status);
    key(&mut a, KeyCode::Esc);
    assert!(a.lab.browser.is_none());

    // the menu: the three entries, each run from the op browser
    a.focus = Focus::Normal;
    key(&mut a, KeyCode::F(1));
    assert_eq!(a.menu_open, Some(OWN_MENU));
    let text = frame(&mut a, W, H);
    key(&mut a, KeyCode::Esc);
    for (id, label, keys) in [("lab.form.browse", "Browse for a path", "b"), ("lab.sweep.precision", "Sweep: FP32 or N64", "q"), ("lab.projection.site", "Projection: add a site", "a")] {
        let it = &a.menu_entries(OWN_MENU)[entry(&a, OWN_MENU, id)];
        assert!(text.contains(label), "the menu lists {label:?}\n{text}");
        assert_eq!((it.label.as_str(), it.key), (label, keys));
        assert!(a.keymap.iter().any(|r| r.keys == keys && r.label == label && r.id == id));
    }
    let pick = |a: &mut App, id: &str| {
        a.focus = Focus::Normal;
        choose(a, OWN_MENU, id);
        assert_eq!(a.menu, None);
    };
    assert_eq!(a.lab.filter, "flags_list");
    pick(&mut a, "lab.form.browse");
    assert!(a.lab.browser.is_some(), "the entry opened the browser on the selected path field: {}", a.status);
    assert_eq!((a.lab.filter.as_str(), a.lab.form.op.as_str(), a.focus), ("flags_list", "flags_list", Focus::LabForm), "nothing was typed into the filter");
    key(&mut a, KeyCode::Esc);
    // on a field that is no path the entry says so, as the key does
    a.lab.form_sel = a.lab.form.rows().iter().position(|r| a.lab.form.node(&r.path).is_some_and(|n| n.kind != crate::tui::lab_form::Kind::Path)).expect("the form has a field that is no path");
    pick(&mut a, "lab.form.browse");
    assert!(a.lab.browser.is_none() && a.status.starts_with("b browses for a path field"), "{}", a.status);
    assert_eq!(a.lab.filter, "flags_list");
    // the result entries act in the result pane; with no sweep and no projection on
    // screen they change nothing but the status
    pick(&mut a, "lab.projection.site");
    assert_eq!((a.focus, a.lab.filter.as_str()), (Focus::LabResult, "flags_list"));
    assert!(a.status.starts_with("a adds a site to the scatter"), "{}", a.status);
    pick(&mut a, "lab.sweep.precision");
    assert_eq!((a.focus, a.lab.filter.as_str(), a.lab.form.op.as_str()), (Focus::LabResult, "flags_list", "flags_list"));
    // the Ctrl entries are sent in key mode, as they always were: one field as raw JSON
    // and back
    a.lab.form_sel = 0;
    let fields = a.lab.form.rows().len();
    pick(&mut a, "lab.form.raw");
    assert!(a.status.contains("raw JSON") && a.lab.form.rows().len() == fields && !a.lab.form.is_raw(), "{}", a.status);
    pick(&mut a, "lab.form.raw");
    // the whole form has an entry of its own (the form has no row for itself); as one raw
    // JSON object it is the form's one row, and the field's entry brings the fields back
    pick(&mut a, "lab.form.raw_all");
    assert_eq!((a.lab.filter.as_str(), a.lab.form.rows().len(), a.lab.form.is_raw(), a.focus), ("flags_list", 1, true, Focus::LabForm), "the whole form as raw JSON");
    pick(&mut a, "lab.form.raw");
    assert_eq!(a.lab.filter, "flags_list");
    // ↓ in the text box of a path field opens the browser on what is typed
    a.focus = Focus::LabForm;
    a.lab.form_sel = a.lab.form.rows().iter().position(|r| a.lab.form.name(&r.path) == "ledger").expect("the ledger field");
    key(&mut a, KeyCode::Enter);
    assert_eq!(a.focus, Focus::LabEdit);
    key(&mut a, KeyCode::Down);
    assert!(a.lab.browser.is_some(), "{}", a.status);
    key(&mut a, KeyCode::Esc);
    let _ = std::fs::remove_dir_all(&a.report_dir);
}

/// The strip of every view, as Appendix B of the design lists it, and a press on a control
/// is the control's key.
#[test]
fn the_strip_of_each_view_comes_from_the_table_and_a_press_is_the_key() {
    let names = |items: &[widgets::StripItem]| items.iter().map(|i| if i.name.is_empty() { i.value.clone() } else { format!("{} {}", i.name, i.value) }).collect::<Vec<_>>();
    let mut a = in_view(View::Playground);
    a.sel = a.entries.iter().position(|e| e.is_moe()).expect("the hermetic root has a MoE");
    a.max_tokens = 32;
    let k = a.eff_k(a.selected().unwrap()).expect("a MoE has a top-k");
    // 100 to 159 columns: full names
    let items = a.strip_items(120);
    assert_eq!(names(&items), ["temp 0.7", "top-p 0.90", "max 32", "seed 42 fixed", "precision N64-QAT", &format!("top-k {k} native"), "pace off", "heat off"]);
    assert_eq!(items.iter().map(|i| i.id).collect::<Vec<_>>(), ["sampling.temperature", "sampling.top_p", "sampling.max", "sampling.seed", "sampling.precision", "sampling.top_k", "sampling.pace", "sampling.heat"]);
    use widgets::StripKind::{Button, Right, Stepper, Text, Toggle};
    assert_eq!(items.iter().map(|i| i.kind).collect::<Vec<_>>(), [Stepper, Stepper, Stepper, Stepper, Toggle, Stepper, Toggle, Toggle]);
    assert_eq!((items[4].role, items[6].role, items[0].role), (theme::Role::N64, theme::Role::Muted, theme::Role::Text), "the precision in its own role, an off toggle muted");
    assert_eq!(names(&a.sampling_items()), names(&items), "the inspector's rows are the strip's");
    // below 100: the short forms
    assert_eq!(names(&a.strip_items(80)), ["temp 0.7", "top-p 0.90", "max 32", "seed 42", "N64-QAT", &format!("top-k {k}"), "pace off", "heat off"]);
    // from 160: the view's own actions, since the inspector has the values
    let wide = a.strip_items(160);
    assert_eq!(names(&wide), ["clear output", "previous prompt", "next prompt", "rescan models", "run settings are in the panel on the right"]);
    assert!(wide[..4].iter().all(|i| i.kind == Button && !i.id.is_empty()) && wide[4].kind == Right, "the buttons, and at the right where the values are");
    // top-k only where a MoE is involved
    a.sel = a.entries.iter().position(|e| !e.is_moe()).expect("the hermetic root has a dense model");
    assert_eq!(names(&a.strip_items(120)), ["temp 0.7", "top-p 0.90", "max 32", "seed 42 fixed", "precision N64-QAT", "pace off", "heat off"]);
    a.qat = false;
    a.seed_random[0] = true;
    a.heat = true;
    let items = a.strip_items(120);
    assert_eq!(names(&items), ["temp 0.7", "top-p 0.90", "max 32", "seed random", "precision FP32", "pace off", "heat on"]);
    assert_eq!((items[4].role, items[6].role), (theme::Role::Fp32, theme::Role::Text));
    // chat: the reply cap for max, no heat
    a.switch_view(View::Chat);
    let chat = names(&a.strip_items(120));
    assert_eq!(chat[2], format!("reply {}", a.chat.conv.cfg.reply_budget()));
    assert!(chat.iter().all(|n| !n.starts_with("heat") && !n.starts_with("max")), "{chat:?}");
    assert_eq!(names(&a.strip_items(200)), ["regenerate", "undo", "new conversation", "run settings are in the panel on the right"]);
    a.switch_view(View::Arena);
    assert_eq!(names(&a.strip_items(160)), ["clear output", "rescan models", "run settings are in the panel on the right"]);
    // eval: the files, two buttons, and the report at the right once there is one
    a.switch_view(View::Eval);
    assert!(!a.presets.is_empty(), "the hermetic root has built-in prompts");
    let items = a.strip_items(120);
    assert_eq!(names(&items), ["files eval_prompts.json", "add file", "clear files"]);
    assert_eq!(items.iter().map(|i| (i.kind, i.id)).collect::<Vec<_>>(), [(Text, ""), (Button, "eval.file.add"), (Button, "eval.file.clear")]);
    a.eval.files.push(PathBuf::from("/data/more/wired.jsonl"));
    a.eval.report = Some((PathBuf::from("/out/reports/eval-1/report.md"), PathBuf::from("/out/reports/eval-1/result.json")));
    let items = a.strip_items(200);
    assert_eq!(names(&items), ["files eval_prompts.json, wired.jsonl", "add file", "clear files", "report eval-1/report.md"]);
    assert_eq!((items[3].kind, items[3].tip.clone(), items[0].tip.clone()), (Right, Some(Tip::Text("/out/reports/eval-1/report.md".into())), Some(Tip::Text("/data/more/wired.jsonl".into()))), "a name that was cut says its whole path");
    // lab: the five buttons
    a.switch_view(View::Lab);
    let items = a.strip_items(120);
    assert_eq!(names(&items), ["run", "save form", "load form", "raw JSON", "open result", "nothing is written unless a path is given"]);
    assert_eq!(items[0].id, keymap::ID_RUN);
    // settings: the profile, the two buttons (they have their act, so they are not faint), where it is saved
    a.switch_view(View::Settings);
    let items = a.strip_items(120);
    assert_eq!(names(&items), ["profile default", "new profile", "reset this group", settings::NOT_SAVED]);
    assert_eq!((items[0].tip.clone(), items[1].role, items[3].kind), (Some(Tip::Setting(settings::key::PROFILE)), theme::Role::Text, Right));
    a.settings_ui.profile_name = "agent-eval".into();
    a.settings_ui.save_to = Some(PathBuf::from("/cfg/tachibana/settings.json"));
    assert_eq!(names(&a.strip_items(120)), ["profile agent-eval", "new profile", "reset this group", "saved to /cfg/tachibana/settings.json"]);

    // drawn by the shared strip: every control is a region with its action's tip
    a.switch_view(View::Playground);
    let items = a.strip_items(120);
    let mut t = Terminal::new(TestBackend::new(120, 3)).unwrap();
    t.draw(|f| {
        a.regions.borrow_mut().clear();
        assert_eq!(widgets::strip(f, &a, Rect { x: 0, y: 1, width: 120, height: 1 }, &items), items.len());
    })
    .unwrap();
    assert_eq!(rows(t.backend().buffer())[1], " temp 0.7   top-p 0.90   max 32   seed random   precision FP32   pace off   heat on");
    for it in &items {
        let r = a.regions.borrow().find(&Hit::Strip(it.id)).unwrap_or_else(|| panic!("{} is no region", it.id));
        assert_eq!(a.regions.borrow().tip_at(r.x, r.y).map(|(t, _)| t), Some(Tip::Action(it.id)));
        assert!(a.tip_text(&Tip::Action(it.id)).is_some());
    }

    // a press is the key: forward and back, on a twin that types the keys
    let moe = || {
        let mut x = in_view(View::Playground);
        x.sel = x.entries.iter().position(|e| e.is_moe()).unwrap();
        x.focus = Focus::Prompt;
        x.max_tokens = 32;
        x
    };
    let press = |id: &'static str, d: i32, code: char| {
        let (mut by_strip, mut by_key) = (moe(), moe());
        assert!(by_strip.strip_press(id, d), "{id}");
        by_key.press(KeyCode::Char(code), KeyModifiers::NONE, Focus::Normal);
        assert_eq!(fingerprint(&by_strip), fingerprint(&by_key), "{id} {d}");
        assert_eq!(by_strip.focus, Focus::Prompt, "{id}: the keyboard stays where it was");
        fingerprint(&by_strip)
    };
    let rest = fingerprint(&moe());
    for (id, fwd, back) in [("sampling.temperature", 't', 'T'), ("sampling.top_p", 'p', 'P'), ("sampling.max", 'm', 'M'), ("sampling.seed", 's', 'S')] {
        let (up, down) = (press(id, 1, fwd), press(id, -1, back));
        assert!(up != rest && down != rest && up != down, "{id} steps both ways");
    }
    // a toggle flips whatever the direction
    for (id, code) in [("sampling.precision", 'q'), ("sampling.pace", 'n'), ("sampling.heat", 'h')] {
        assert_eq!(press(id, 1, code), press(id, -1, code), "{id}");
        assert_ne!(press(id, 1, code), rest);
    }
    // the MoE top-k goes round its cycle both ways: back is forward's reverse
    let mut x = in_view(View::Playground);
    x.sel = x.entries.iter().position(|e| e.is_moe()).unwrap();
    assert_eq!(x.k_override, None);
    assert!(x.strip_press("sampling.top_k", 1));
    let fwd = x.k_override;
    assert_ne!(fwd, None);
    assert!(x.strip_press("sampling.top_k", -1));
    assert_eq!(x.k_override, None);
    assert!(x.strip_press("sampling.top_k", -1));
    assert_ne!(x.k_override, None, "back from native is the last of the cycle");
    // a button presses; an id no row has does nothing
    x.switch_view(View::Eval);
    assert!(x.strip_press("eval.file.add", -1));
    assert_eq!(x.focus, Focus::Path);
    assert!(!x.strip_press("no.such.action", 1) && !x.strip_press("", 1));
    // the chat's reply cap is the same control under the same id
    x.switch_view(View::Chat);
    let cap = x.chat.conv.cfg.reply_cap;
    assert!(x.strip_press("sampling.max", 1));
    assert!(x.chat.conv.cfg.reply_cap > cap);
}

/// What a balloon says: an action's row, an op of the registry, a setting's definition, an
/// eval column, computed text; and nothing for what nothing is known about.
#[test]
fn tips_come_from_the_table_the_registry_and_the_settings() {
    let mut a = in_view(View::Playground);
    a.sel = a.entries.iter().position(|e| e.is_moe()).unwrap();
    let row = |t: &widgets::TipText, k: &str| t.rows.iter().find(|(x, _)| x == k).map(|(_, v)| v.clone());
    // an action: the title, the setting's definition then the row's own words, and the rows
    let t = a.tip_text(&Tip::Action("sampling.top_k")).unwrap();
    assert_eq!(t.title, "MoE top-k");
    assert_eq!(t.text, [settings::def(settings::key::TOP_K).unwrap().tip, "Changing it while a run streams re-primes and continues."]);
    assert_eq!(t.rows.iter().map(|(k, _)| k.as_str()).collect::<Vec<_>>(), ["now", "choices", "key", "mouse", "default"]);
    let k = a.eff_k(a.selected().unwrap()).unwrap();
    assert_eq!((row(&t, "now").unwrap(), row(&t, "key").unwrap().as_str()), (format!("{k} native"), "k"));
    assert_eq!(row(&t, "default").unwrap(), "Settings, Sampling, MoE top-k");
    assert_eq!(row(&t, "mouse").unwrap(), "click next, right click back");
    let t = a.tip_text(&Tip::Action("sampling.temperature")).unwrap();
    assert_eq!((row(&t, "key").unwrap().as_str(), row(&t, "now").unwrap().as_str()), ("t T", "0.7"));
    assert!(row(&t, "range").is_some() && row(&t, "mouse").unwrap().contains("wheel"));
    // the themes a balloon names are the theme module's
    let theme = a.tip_text(&Tip::Action("view.theme")).unwrap();
    let choices = row(&theme, "choices").unwrap();
    assert!(ThemeId::ALL.iter().all(|t| choices.contains(t.name())) || choices == format!("{} themes", ThemeId::ALL.len()), "{choices}");
    assert_eq!(row(&theme, "default").unwrap(), "Settings, Display, Theme");
    // the same id in another view is that view's row
    a.switch_view(View::Chat);
    assert_eq!(a.tip_text(&Tip::Action("sampling.max")).unwrap().title, "Reply cap");
    a.switch_view(View::Arena);
    assert_eq!(a.tip_text(&Tip::Action("sampling.max")).unwrap().title, "Max new tokens");
    assert!(a.tip_text(&Tip::Action("flags.good")).unwrap().text[0].contains("the focused slot wins"));
    // the regions the shell draws itself: the run button, the six tabs, the memory readout
    for v in View::ALL {
        a.switch_view(v);
        for id in keymap::ID_VIEWS.into_iter().chain([keymap::ID_RUN, keymap::ID_MEMORY]) {
            let t = a.tip_text(&Tip::Action(id)).unwrap_or_else(|| panic!("{id} in {v:?}"));
            assert!(!t.title.is_empty() && !t.text.is_empty(), "{id} in {v:?}");
        }
    }
    for (v, title) in [(View::Playground, "Run"), (View::Arena, "Run both"), (View::Chat, "Send"), (View::Eval, "Run eval"), (View::Lab, "Run the selected op"), (View::Settings, "Run")] {
        a.switch_view(v);
        assert_eq!(a.tip_text(&Tip::Action(keymap::ID_RUN)).unwrap().title, title);
    }
    assert_eq!(a.tip_text(&Tip::Action(keymap::ID_VIEWS[4])).unwrap().title, "Lab");
    let guard = a.tip_text(&Tip::Action(keymap::ID_MEMORY)).unwrap();
    assert_eq!((guard.title.as_str(), row(&guard, "now").unwrap().as_str(), row(&guard, "key").unwrap().as_str()), ("Memory guard until exit", "default", "Ctrl-G"));
    // an entry that opens an op ends with the op's summary; an op has its own
    let info = a.tip_text(&Tip::Action("model.info")).unwrap();
    let said = info.text.last().unwrap().strip_prefix("model_info: ").expect("the op's name, then its summary");
    assert!(said.len() > 20 && ops::find_op("model_info").unwrap().summary.starts_with(said), "{said}");
    let op = a.tip_text(&Tip::Op("generate")).unwrap();
    assert_eq!((op.title.as_str(), op.text.as_slice()), ("generate", [ops::find_op("generate").unwrap().summary.to_string()].as_slice()));
    // a setting: its definition, where its value comes from, its range, its default
    for d in settings::DEFS {
        let t = a.tip_text(&Tip::Setting(d.key)).unwrap_or_else(|| panic!("{}", d.key));
        assert_eq!((t.title.as_str(), t.text.as_slice()), (d.name, [d.tip.to_string()].as_slice()));
        assert_eq!(row(&t, "comes from").unwrap(), "built in", "{}", d.key);
        assert_eq!(row(&t, "applies to").unwrap(), d.scope.label());
    }
    let t = a.tip_text(&Tip::Setting(settings::key::PRECISION)).unwrap();
    assert_eq!((row(&t, "now").unwrap().as_str(), row(&t, "choices").unwrap().as_str(), row(&t, "default").unwrap().as_str()), ("N64-QAT", "FP32, N64-QAT", "N64-QAT"));
    a.change_settings(|s| s.set_session(settings::key::TEMPERATURE, json!(1.2)).unwrap());
    let t = a.tip_text(&Tip::Setting(settings::key::TEMPERATURE)).unwrap();
    assert_eq!((row(&t, "now").unwrap().as_str(), row(&t, "comes from").unwrap().as_str()), ("1.2", "session"));
    // computed text is shown as it is; an eval column says what the view says about it
    let t = a.tip_text(&Tip::Text("/a/long/path\nsecond line".into())).unwrap();
    assert_eq!((t.title.as_str(), t.text.as_slice()), ("", ["/a/long/path".to_string(), "second line".to_string()].as_slice()));
    for col in EvalCol::ALL {
        let (name, words) = crate::tui::eval_view::column_tip(col);
        match a.tip_text(&Tip::Column(col)) {
            Some(t) => assert_eq!((t.title.as_str(), t.text[0].as_str()), (name, words)),
            None => assert!(words.is_empty(), "{col:?} has words and no balloon"),
        }
    }
    // nothing to say: no balloon
    assert!(a.tip_text(&Tip::Action("no.such.action")).is_none() && a.tip_text(&Tip::Action("")).is_none());
    assert!(a.tip_text(&Tip::Op("no_such_op")).is_none() && a.tip_text(&Tip::Setting("no.such.setting")).is_none() && a.tip_text(&Tip::Text(String::new())).is_none());
    // every tip of the table fits a balloon: drawn, it holds its title and its key
    for id in ["sampling.top_k", "sampling.precision", "model.info", "flags.export", keymap::ID_MEMORY] {
        let tip = a.tip_text(&Tip::Action(id)).unwrap();
        let mut t = Terminal::new(TestBackend::new(120, 36)).unwrap();
        let mut drawn = Rect::default();
        t.draw(|f| drawn = widgets::balloon(f, Rect { x: 40, y: 34, width: 10, height: 1 }, &tip)).unwrap();
        let s = rows(t.backend().buffer()).join("\n");
        assert!(drawn.height >= 4 && s.contains(&tip.title), "{id}:\n{s}");
    }
}

/// The model actions of the `Space` popup are rows of the table, in the order `Act::Model`
/// counts them, with the popup's words.
#[test]
fn the_model_actions_are_rows_in_the_order_of_the_popup() {
    let a = in_view(View::Playground);
    let labels = keymap::model_action_labels(&a.keymap);
    assert_eq!(labels, ["Run here", "Add to arena", "Open in chat", "Show config"], "the rows say what the popup says");
    let items = a.menu_entries(0);
    for (i, id) in keymap::ID_MODEL_ACTIONS.into_iter().enumerate() {
        assert_eq!((items[i].id, items[i].label.as_str()), (id, labels[i]));
        assert_eq!(a.keymap.iter().find(|r| r.id == id).unwrap().act, Some(Act::Model(i)));
    }
}

/// Everything the menus draw, in every view and at every size: only characters one cell
/// wide, every region inside the frame, and nothing where the terminal is too small
/// for it. So do all the words of the table.
#[test]
fn menus_stay_inside_the_frame_and_draw_one_cell_glyphs() {
    let a = in_view(View::Playground);
    for row in &a.keymap {
        let words = format!("{} {} {} {} {} {}", row.keys, row.hint, row.label, row.tip, row.help, row.strip);
        assert_eq!(glyph::not_one_cell(&words), Vec::<char>::new(), "the table's row {:?} {:?}", row.id, row.keys);
    }
    let opens: [(&str, fn(&mut App)); 12] = [
        ("Model", |a| a.menu_bar_open(Some(0))),
        ("Sampling", |a| a.menu_bar_open(Some(1))),
        ("View", |a| a.menu_bar_open(Some(2))),
        ("the view's own", |a| a.menu_bar_open(Some(3))),
        ("Flags", |a| a.menu_bar_open(Some(4))),
        ("Tools", |a| a.menu_bar_open(Some(5))),
        ("Help", |a| a.menu_bar_open(Some(6))),
        ("F1", |a| a.menu_bar_open(None)),
        ("themes", |a| choose(a, VIEW, "view.theme")),
        ("key reference", |a| a.help_open()),
        ("about", |a| a.about_open()),
        ("nothing open", |_| {}),
    ];
    for v in View::ALL {
        for (name, open) in opens {
            for (w, h) in SIZES {
                let mut a = in_view(v);
                // the width is known from the frame before: F1 folds below 78 columns
                let _ = bar_frame(&mut a, w, h);
                open(&mut a);
                // the last entry too: a scrolled menu, the end of the reference
                for end in [false, true] {
                    if end {
                        key(&mut a, KeyCode::End);
                    }
                    let (buf, _) = bar_frame(&mut a, w, h);
                    assert_eq!(glyph::not_one_cell_in(&buf), Vec::new(), "{v:?} {name} at {w}x{h}:\n{}", rows(&buf).join("\n"));
                    let reg = a.regions.borrow();
                    for r in reg.hits.iter().map(|(r, _)| *r).chain(reg.scrolls.iter().map(|(r, _)| *r)) {
                        assert!(r.width > 0 && r.height > 0 && r.right() <= w && r.bottom() <= h, "{v:?} {name} at {w}x{h}: {r:?} leaves the frame");
                    }
                    assert!(reg.tips.is_empty(), "a menu records no tip: its foot says it");
                    if name != "nothing open" && !(name == "about" && end) {
                        assert!(reg.hits.iter().any(|(_, hit)| matches!(hit, Hit::Backdrop(_))), "{v:?} {name} at {w}x{h} is drawn");
                    }
                }
            }
        }
    }
    // the same through the whole screen: the menus of every view at the smallest size
    for v in View::ALL {
        for m in 0..MENUS.len() {
            let mut a = in_view(v);
            let _ = screen(&mut a, 70, 18);
            a.menu_bar_open(Some(m));
            let _ = screen(&mut a, 70, 18);
            let reg = a.regions.borrow();
            assert!(reg.hits.iter().any(|(_, hit)| matches!(hit, Hit::MenuEntry(_))), "{v:?} menu {m} is drawn over the screen");
            for r in reg.hits.iter().map(|(r, _)| *r) {
                assert!(r.right() <= 70 && r.bottom() <= 18, "{v:?} menu {m}: {r:?}");
            }
        }
    }
}

/// Without colour a menu still shows its cursor, the open menu's name and an entry that
/// does not apply, and what the menus draw carries no colour at all.
#[test]
fn menus_show_their_cursor_and_what_does_not_apply_without_colour() {
    use ratatui::style::Modifier;
    let mut a = in_view(View::Eval);
    a.depth = Depth::None;
    a.menu_bar_open(Some(SAMPLING));
    let (first, _) = bar_frame(&mut a, 120, 36);
    assert!(first.content.iter().all(|c| c.fg == Color::Reset && c.bg == Color::Reset), "no cell is coloured when the depth is none");
    let entry_row = |a: &App, i: usize| a.regions.borrow().find(&Hit::MenuEntry(i)).unwrap();
    let (r0, r1) = (entry_row(&a, 0), entry_row(&a, 1));
    assert!(first[(r0.x + 1, r0.y)].modifier.contains(Modifier::REVERSED), "the cursor row is reversed");
    assert!(!first[(r1.x + 1, r1.y)].modifier.contains(Modifier::REVERSED));
    assert!(first[(r1.x + 1, r1.y)].modifier.contains(Modifier::DIM), "an entry that does not apply is dim");
    let name = a.regions.borrow().find(&Hit::Menu(SAMPLING)).unwrap();
    assert!(first[(name.x + 1, 0)].modifier.contains(Modifier::REVERSED), "the open menu's name is reversed");
    key(&mut a, KeyCode::Down);
    let (second, _) = bar_frame(&mut a, 120, 36);
    assert!(second[(r1.x + 1, r1.y)].modifier.contains(Modifier::REVERSED) && !second[(r0.x + 1, r0.y)].modifier.contains(Modifier::REVERSED), "one step of the cursor shows");
    // an entry that applies is not dim
    a.switch_view(View::Playground);
    a.menu_bar_open(Some(SAMPLING));
    let (buf, _) = bar_frame(&mut a, 120, 36);
    let r1 = entry_row(&a, 1);
    assert!(!buf[(r1.x + 1, r1.y)].modifier.contains(Modifier::DIM));
    // the key reference and the About box
    a.help_open();
    let (buf, _) = bar_frame(&mut a, 120, 36);
    assert!(buf.content.iter().all(|c| c.fg == Color::Reset && c.bg == Color::Reset));
    a.about_open();
    let (buf, _) = bar_frame(&mut a, 120, 36);
    assert!(buf.content.iter().all(|c| c.fg == Color::Reset && c.bg == Color::Reset));
}

/// No action is named outside the table: every entry of every menu, in every view, is a
/// row of the table, a group of the registry or a theme of the theme module, and the file
/// that draws the menus holds none of the table's words.
#[test]
fn no_action_text_exists_outside_the_table() {
    let mut a = in_view(View::Playground);
    for v in View::ALL {
        a.switch_view(v);
        for (m, menu) in Menu::ALL.into_iter().enumerate() {
            for it in a.menu_entries(m) {
                let row = a.keymap.iter().find(|r| r.id == it.id && r.menu == Some(menu)).unwrap_or_else(|| panic!("{v:?}: entry {:?} of menu {m} has no row", it.label));
                match row.special {
                    Special::Groups => assert!(lab::GROUPS.contains(&it.label.as_str()), "{}", it.label),
                    Special::Run => assert_eq!(it.label, a.label_of(a.action(keymap::ID_RUN).unwrap())),
                    _ => assert!(a.keymap.iter().any(|r| r.id == it.id && r.label == it.label && r.keys == it.key), "{v:?}: {:?} is not the label of a row", it.label),
                }
            }
        }
    }
    for t in a.theme_entries(a.theme) {
        assert!(ThemeId::ALL.iter().any(|x| x.theme().label == t.label && x.about() == t.tip));
    }
    // the drawing code: none of the table's labels, hints, tips or strip names in its strings
    let code: String = include_str!("../menu.rs").lines().filter(|l| !l.trim_start().starts_with("//")).collect::<Vec<_>>().join("\n");
    for row in &a.keymap {
        for words in [row.label, row.hint, row.tip, row.strip, row.help] {
            // a word or two can be anybody's (`Run`, `top`); a phrase of the table is the table's
            if words.len() >= 12 || words.contains(' ') && words.len() >= 8 {
                assert!(!code.contains(&format!("\"{words}")), "menu.rs repeats the table's {words:?}");
            }
        }
    }
    for (name, line) in [("menu.rs", &code)] {
        for row in a.keymap.iter().filter(|r| r.label.len() >= 8) {
            assert!(!line.contains(row.label), "{name} names the action {:?}", row.label);
        }
    }
}

/// The table every front end shares binds whole in the terminal: every key of it is a key
/// of a terminal, every view, pane, menu and kind of control it names is known here, and
/// every value it names has a readout.
#[test]
fn the_shared_table_binds_whole() {
    use tachibana::ui;
    let bound = keymap::bind();
    assert_eq!(bound.len(), ui::ACTIONS.len(), "one bound row per row of the table");
    for (row, a) in ui::ACTIONS.iter().zip(&bound) {
        let what = format!("{:?} {:?}", row.id, row.shown);
        for k in row.keys.iter().chain(row.back) {
            assert!(keymap::parse_key(k).is_some(), "{what}: {k:?} is no key of a terminal");
        }
        assert!(row.keys.len() <= 1 && row.back.len() <= 1, "{what}: one key each way");
        assert_eq!((a.key.is_some(), a.back.is_some()), (!row.keys.is_empty(), !row.back.is_empty()), "{what}");
        assert!(row.views.iter().all(|v| ui::view(v).is_some()) && row.panes.iter().all(|p| ui::PANES.contains(p)), "{what}: its views and panes are the table's");
        assert_eq!(a.views.count_ones() as usize, if row.views.is_empty() { ui::VIEWS.len() } else { row.views.len() }, "{what}");
        assert_eq!(a.focus.count_ones() as usize, row.panes.len(), "{what}");
        assert_eq!(a.menu.is_some(), row.menu.is_some(), "{what}: its menu is one of the bar");
        assert!(["none", "stepper", "toggle", "button"].contains(&row.ctl), "{what}: {:?}", row.ctl);
        assert_eq!(a.value.is_some(), row.value.is_some(), "{what}: a value the table names has a readout");
        assert_eq!((a.id, a.keys, a.label, a.tip, a.rank), (row.id, row.shown, row.label, row.tip, row.rank), "{what}: the row's own words");
    }
    // a pane of the table is the focus of its bit; an open menu and the key reference are none
    for (i, pane) in ui::PANES.iter().enumerate() {
        match keymap::focus_of(pane) {
            Some(f) => assert_eq!(keymap::focus_bit(f), 1 << i, "{pane}"),
            None => assert!(["menubar", "keyref"].contains(pane), "{pane}"),
        }
    }
    // the grammar of a key
    let (none, ctrl) = (KeyModifiers::NONE, KeyModifiers::CONTROL);
    assert_eq!(keymap::parse_key("Ctrl-R"), Some((KeyCode::Char('r'), ctrl)));
    assert_eq!(keymap::parse_key("Shift-Tab"), Some((KeyCode::BackTab, KeyModifiers::SHIFT)));
    assert_eq!((keymap::parse_key("Space"), keymap::parse_key("T"), keymap::parse_key("?")), (Some((KeyCode::Char(' '), none)), Some((KeyCode::Char('T'), none)), Some((KeyCode::Char('?'), none))));
    assert_eq!((keymap::parse_key("F12"), keymap::parse_key("Del"), keymap::parse_key("PgDn")), (Some((KeyCode::F(12), none)), Some((KeyCode::Delete, none)), Some((KeyCode::PageDown, none))));
    for no_key in ["", "Ctrl-", "Ctrl-RR", "F13", "F0", "Alt-L", "ab", "← →"] {
        assert_eq!(keymap::parse_key(no_key), None, "{no_key:?}");
    }
}

/// A sampling key steps its value as the settings table says the setting steps
/// (`Def::step`: the range, the step, where it stops), so that the strip of this front end
/// and a control of any other move alike. The key's handler still does the arithmetic:
/// this holds the two against each other, both ways and at both ends. One difference is
/// known and stays as it has always been in the terminal: `M` halves "Max new tokens" down
/// to 8 and stops there; the settings table lets it go on down to its own minimum.
#[test]
fn a_sampling_key_steps_as_the_settings_table_says() {
    let (_probe, mut a) = lab_app(64 * GIB);
    key(&mut a, KeyCode::Char('1'));
    let read: [(char, char, &str, fn(&App) -> f64); 3] = [
        ('t', 'T', settings::key::TEMPERATURE, |a| (a.temperature as f64 * 10.0).round() / 10.0),
        ('p', 'P', settings::key::TOP_P, |a| (a.top_p as f64 * 100.0).round() / 100.0),
        ('m', 'M', settings::key::MAX_TOKENS, |a| a.max_tokens as f64),
    ];
    for (fwd, back, k, value) in read {
        let d = settings::def(k).unwrap();
        for (ch, dir) in [(fwd, 1), (back, -1), (fwd, 1)] {
            for _ in 0..45 {
                let before = value(&a);
                let whole = k == settings::key::MAX_TOKENS;
                let said = d.step(&if whole { json!(before as u64) } else { json!(before) }, dir).as_f64().unwrap();
                // (the terminal's floor for `M`)
                let want = if whole && dir < 0 { said.max(8.0) } else { said };
                key(&mut a, KeyCode::Char(ch));
                assert!((value(&a) - want).abs() < 1e-6, "{k}: {ch:?} from {before} gives {}, the table says {want}", value(&a));
                assert_eq!(a.ctx.read_settings(|s| s.get(k)).as_f64().map(|x| (x * 100.0).round() / 100.0), Some(want), "{k}: the session's value is the context's");
            }
        }
    }
}

