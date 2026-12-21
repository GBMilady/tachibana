//! The frame around every view: its rows at every size and how they collapse, the tabs, the
//! run button, the memory readout, the status row, redraw-on-change, pointer motion with
//! tips and balloons, the focus cycle and the keys of the shell, scrollbars, text wrapping,
//! the memory-guard warnings on the status row, and the settings the app starts from.
//!
//! The menus, the strip's rows and the words of a balloon come from the action table
//! (`keymap.rs`, which has its own tests): where a test of the shell needs some it puts
//! stand-ins in (`App::test_strip`, `App::test_tips`), so these tests say the same whatever
//! the table holds.

use super::support::*;
use crate::tui::keymap::{ID_MEMORY, ID_RUN, ID_VIEWS};
use crate::tui::mouse::Act;
use crate::tui::theme::Depth;
use ratatui::layout::Rect;
use tachibana::settings::{self, key as skey, Settings, Source};

fn rows(a: &mut App, w: u16, h: u16) -> Vec<String> {
    screen(a, w, h).lines().map(|l| l.to_string()).collect()
}

/// The cells of one row, one string per cell (a screen line is not indexable by column).
fn cells(a: &mut App, w: u16, h: u16, y: u16) -> Vec<String> {
    let mut t = Terminal::new(TestBackend::new(w, h)).unwrap();
    t.draw(|f| ui::draw(f, a)).unwrap();
    let buf = t.backend().buffer().clone();
    (0..w).map(|x| buf[(x, y)].symbol().to_string()).collect()
}

/// A cell that is nobody's: the right end of the tab rule. The shell records nothing on
/// that row and no view draws there, so the pointer on it is on nothing.
fn nowhere(a: &App) -> (u16, u16) {
    (a.layout.tabs.right() - 1, a.layout.tabs.bottom() - 1)
}

/// Lets the pointer have rested for the dwell time, without waiting for it.
fn rest(a: &mut App) {
    if let Some(h) = a.hover.as_mut() {
        h.2 = Instant::now() - a.dwell - Duration::from_millis(1);
    }
    a.dwell_tick();
}

fn overlap(a: Rect, b: Rect) -> bool {
    a.x < b.x + b.width && b.x < a.x + a.width && a.y < b.y + b.height && b.y < a.y + a.height
}

/// Section 4 of the design: the rows of the frame, what the chrome costs, when the tab info
/// line exists, the minimum size and its message, at every size the design names and at
/// the boundaries either side of each rule.
#[test]
fn the_frame_has_its_rows_at_every_size() {
    let mut a = app();
    for (w, h, chrome, tall) in [(70u16, 18u16, 5u16, false), (77, 24, 5, false), (78, 24, 5, false), (80, 24, 5, false), (99, 29, 5, false), (100, 30, 6, true), (120, 36, 6, true), (160, 40, 6, true), (200, 50, 6, true)] {
        let lay = ui::layout(Rect::new(0, 0, w, h), Density::Auto).unwrap_or_else(|| panic!("{w}x{h} is drawn"));
        assert_eq!((h - lay.body.height, lay.tall, lay.cols), (chrome, tall, Cols::of(w)), "{w}x{h}");
        // the rows, top to bottom, each the frame's width, touching and not overlapping
        assert_eq!((lay.menu.y, lay.menu.height, lay.tabs.y, lay.tabs.height), (0, 1, 1, if tall { 3 } else { 2 }), "{w}x{h}");
        assert_eq!((lay.tabs.bottom(), lay.body.bottom(), lay.strip.bottom(), lay.status.bottom()), (lay.body.y, lay.strip.y, lay.status.y, h), "{w}x{h}");
        assert!([lay.menu, lay.tabs, lay.body, lay.strip, lay.status].iter().all(|r| r.x == 0 && r.width == w), "{w}x{h}");
        let text = rows(&mut a, w, h);
        assert_eq!(text.len(), h as usize);
        assert_eq!(a.layout, lay, "{w}x{h}: the frame was drawn by this layout");
        // menu bar row: the lamp, the wordmark (the product's name from 90 columns), the run button
        assert!(text[0].starts_with(" ● NAVI") && text[0].contains("▸ Run"), "{w}x{h}: {}", text[0]);
        assert_eq!(text[0].contains("NAVI tachibana"), w >= 90, "{w}x{h}: {}", text[0]);
        // the six numbered tabs, in order, whole
        let mut from = 0;
        for (i, v) in View::ALL.into_iter().enumerate() {
            let label = format!("{} {}", i + 1, v.name());
            from += text[1][from..].find(&label).unwrap_or_else(|| panic!("{w}x{h}: tab {label:?} is missing or out of order: {}", text[1])) + label.len();
        }
        // the info line, from 30 rows up
        if tall {
            for want in ["2 slots", "no turns", "not run", "no jobs", "default"] {
                assert!(text[2].contains(want), "{w}x{h}: the info line lacks {want:?}: {}", text[2]);
            }
        }
        // the tab rule: one row of rule, heavy exactly under the active tab
        let rule = cells(&mut a, w, h, lay.body.y - 1);
        assert!(rule.iter().all(|c| c == "─" || c == "━" || c == "┬"), "{w}x{h}: {}", rule.concat());
        let tab = a.regions.borrow().find(&Hit::Tab(View::Playground)).unwrap();
        let heavy: Vec<u16> = (0..w).filter(|x| rule[*x as usize] == "━").collect();
        assert!(heavy.len() >= "1 Playground".len() && heavy.iter().all(|x| *x >= tab.x && *x < tab.x + tab.width), "{w}x{h}: heavy at {heavy:?}, the tab is {tab:?}");
        // the status row is the last one and starts with the message
        assert!(text[h as usize - 1].starts_with(&format!(" {}", &a.status[..8])), "{w}x{h}: {}", text[h as usize - 1]);
    }
    // the numbers of the design's table: body rows at the three reference sizes and at the minimum
    let body = |w, h| ui::layout(Rect::new(0, 0, w, h), Density::Auto).unwrap().body.height;
    assert_eq!((body(70, 18), body(80, 24), body(120, 36), body(200, 50)), (13, 19, 30, 44));
    // the heavy rule follows the active tab
    for v in View::ALL {
        a.switch_view(v);
        let rule_y = ui::layout(Rect::new(0, 0, 120, 36), Density::Auto).unwrap().body.y - 1;
        let rule = cells(&mut a, 120, 36, rule_y);
        let tab = a.regions.borrow().find(&Hit::Tab(v)).unwrap();
        for x in 0..120u16 {
            if rule[x as usize] == "━" {
                assert!(x >= tab.x && x < tab.x + tab.width, "{v:?}: heavy rule at {x} outside {tab:?}");
            }
        }
        assert!((tab.x..tab.x + tab.width).filter(|x| rule[*x as usize] == "━").count() >= v.name().len() + 2, "{v:?}");
    }
    a.switch_view(View::Playground);
    // density: compact never has the info line; roomy adds a blank row under the menu bar from 40 rows up
    let compact = ui::layout(Rect::new(0, 0, 120, 36), Density::Compact).unwrap();
    assert_eq!((compact.tall, 36 - compact.body.height), (false, 5));
    let roomy = ui::layout(Rect::new(0, 0, 120, 36), Density::Roomy).unwrap();
    assert_eq!((roomy.tall, roomy.tabs.y, 36 - roomy.body.height), (true, 1, 6), "below 40 rows roomy is auto");
    let roomy = ui::layout(Rect::new(0, 0, 200, 50), Density::Roomy).unwrap();
    assert_eq!((roomy.tall, roomy.tabs.y, 50 - roomy.body.height), (true, 2, 7));
    a.density = Density::Roomy;
    let text = rows(&mut a, 200, 50);
    assert!(text[1].trim().is_empty() && text[2].contains("1 Playground") && text[3].contains("2 slots"), "{}
{}
{}", text[1], text[2], text[3]);
    a.density = Density::Compact;
    assert!(!rows(&mut a, 120, 36)[2].contains("2 slots"), "compact: no info line");
    a.density = Density::Auto;
    // the minimum size stays 70x18, with the same message, and nothing to click
    for (w, h) in [(69u16, 18u16), (70, 17), (40, 10)] {
        assert!(ui::layout(Rect::new(0, 0, w, h), Density::Auto).is_none());
        let text = rows(&mut a, w, h);
        assert_eq!(text[0], "terminal too small (need 70x18)", "{w}x{h}");
        assert!(text[1..].iter().all(|l| l.is_empty()), "{w}x{h}");
        let reg = a.regions.borrow();
        assert!(reg.hits.is_empty() && reg.tips.is_empty() && reg.scrolls.is_empty() && reg.panes.is_empty(), "{w}x{h}");
    }
}

/// The width ladder: at every width from the minimum up, in every view, with a short and
/// with an overlong status message, nothing of the frame is recorded outside it, no two
/// things of a chrome row share a cell, every tab is whole, the run button is whole, the
/// memory readout keeps clear of the tabs, and the keys keep clear of the message.
#[test]
fn width_ladder_nothing_overlaps_or_leaves_the_frame() {
    let long = "x".repeat(300);
    for w in [70u16, 76, 77, 78, 79, 80, 89, 90, 99, 100, 120, 159, 160, 180, 200] {
        for h in [18u16, 24, 30, 50] {
            for v in View::ALL {
                let mut a = app();
                a.switch_view(v);
                a.test_strip = Some(stand_in_strip());
                for status in ["ok", long.as_str()] {
                    a.status = status.to_string();
                    let text = rows(&mut a, w, h);
                    let at = format!("{w}x{h} {v:?} status {}", status.len());
                    let lay = a.layout;
                    let reg = a.regions.borrow();
                    for r in reg.hits.iter().map(|(r, _)| *r).chain(reg.tips.iter().map(|(r, _)| *r)).chain(reg.scrolls.iter().map(|(r, _)| *r)).chain(reg.panes.iter().map(|(r, _)| *r)) {
                        assert!(r.width > 0 && r.height > 0 && r.x + r.width <= w && r.y + r.height <= h, "{at}: {r:?} leaves the frame");
                    }
                    // the chrome rows: no two clickable things share a cell
                    let chrome: Vec<(Rect, Hit)> = reg.hits.iter().filter(|(r, _)| r.y < lay.body.y || r.y >= lay.strip.y).cloned().collect();
                    for (i, (r1, h1)) in chrome.iter().enumerate() {
                        for (r2, h2) in &chrome[i + 1..] {
                            assert!(!overlap(*r1, *r2), "{at}: {h1:?} {r1:?} and {h2:?} {r2:?} overlap");
                        }
                    }
                    // the run button: on the menu bar row, whole
                    let run = reg.find(&Hit::RunStop).unwrap_or_else(|| panic!("{at}: no run button"));
                    let shown: String = text[0].chars().skip(run.x as usize).take(run.width as usize).collect();
                    assert_eq!((run.y, shown.trim()), (0, format!("▸ {}", a.run_label()).as_str()), "{at}");
                    assert_eq!(reg.tip_at(run.x, run.y).map(|(t, _)| t), Some(Tip::Action(ID_RUN)), "{at}");
                    // the tabs: all six, whole, in their regions
                    let mut last_tab_end = 0;
                    for (i, t) in View::ALL.into_iter().enumerate() {
                        let r = reg.find(&Hit::Tab(t)).unwrap_or_else(|| panic!("{at}: no tab {t:?}"));
                        let shown: String = text[1].chars().skip(r.x as usize).take(r.width as usize).collect();
                        assert!(shown.contains(&format!("{} {}", i + 1, t.name())), "{at}: tab {t:?} is cut: {shown:?}");
                        last_tab_end = last_tab_end.max(r.x + r.width);
                    }
                    // the memory readout gives way to the tabs and never touches them
                    if let Some(mem) = reg.find(&Hit::Mem) {
                        assert!(mem.x > last_tab_end && mem.y >= lay.tabs.y && mem.y + mem.height < lay.tabs.bottom(), "{at}: memory readout {mem:?}, the tabs end at {last_tab_end}");
                        assert_eq!(reg.tip_at(mem.x, mem.y).map(|(t, _)| t), Some(Tip::Action(ID_MEMORY)), "{at}");
                    }
                    // the status row: the message, a gap, the keys
                    let status_row: Vec<char> = text[h as usize - 1].chars().collect();
                    let hints: Vec<Rect> = reg.hits.iter().filter(|(_, hit)| matches!(hit, Hit::Hint(..))).map(|(r, _)| *r).collect();
                    assert!(hints.iter().all(|r| r.y == h - 1), "{at}: the keys are on the status row");
                    if let Some(first) = hints.iter().map(|r| r.x).min() {
                        assert!(first >= 2 && status_row.get(first as usize - 1).copied().unwrap_or(' ') == ' ', "{at}: the keys touch the message");
                    }
                    // the strip is one row of its own, its controls inside it (a view may show
                    // the same controls as rows of its own, inside the body)
                    for (r, hit) in reg.hits.iter() {
                        if matches!(hit, Hit::Strip(_)) && !(r.y >= lay.body.y && r.y < lay.body.bottom()) {
                            assert_eq!(r.y, lay.strip.y, "{at}");
                        }
                    }
                }
            }
        }
    }
    // the run button goes one blank after the menus wherever they end: with the seven names
    // of the bar (the fourth is the view's) and the longest run label, from 78 columns up
    // the button is whole; below, the menus are one folded button
    for w in [78u16, 79, 80, 89, 90, 100, 120] {
        for v in View::ALL {
            let mut a = app();
            a.switch_view(v);
            let wordmark = if w >= 90 { " ● NAVI tachibana  ".chars().count() } else { " ● NAVI ".chars().count() } as u16;
            let bar: u16 = crate::tui::menu::MENUS.iter().enumerate().map(|(i, name)| if i == crate::tui::menu::OWN_MENU { v.name().len() } else { name.len() } as u16 + 2).sum();
            let after = wordmark + bar;
            let mut t = Terminal::new(TestBackend::new(w, 1)).unwrap();
            let mut stop = 0;
            t.draw(|f| stop = crate::tui::chrome::run_button(f, &a, f.area(), after)).unwrap();
            let r = a.regions.borrow().find(&Hit::RunStop).unwrap();
            let label = format!(" ▸ {} ", a.run_label());
            assert_eq!((r.x, r.width as usize, stop), (after + 1, label.chars().count(), r.x + r.width), "{w} columns, {v:?}: the run button after menus that end at {after}");
            assert!(r.x + r.width <= w, "{w} columns, {v:?}");
        }
    }
    let mut a = app();
    let folded = " ● NAVI ".chars().count() as u16 + " Menu ▾ ".chars().count() as u16;
    let mut t = Terminal::new(TestBackend::new(70, 1)).unwrap();
    t.draw(|f| {
        crate::tui::chrome::run_button(f, &a, f.area(), folded);
    })
    .unwrap();
    assert_eq!(a.regions.borrow().find(&Hit::RunStop).map(|r| r.x), Some(folded + 1));
    // a frame too narrow for whatever the menus took still has its button, whole
    a.switch_view(View::Eval);
    t.draw(|f| {
        crate::tui::chrome::run_button(f, &a, f.area(), 69);
    })
    .unwrap();
    let r = a.regions.borrow().find(&Hit::RunStop).unwrap();
    assert_eq!((r.x + r.width, r.width as usize), (70, " ▸ Run eval ".chars().count()));
}

/// What gives way first as the frame narrows (section 4): the keys of the status row from
/// the front while the last two stay, the memory readout's policy word and then its long
/// numbers, the product's name in the wordmark.
#[test]
fn the_chrome_collapses_in_the_designed_order() {
    let mut a = app();
    // the memory readout: named, with the policy in force, on the two tab rows of a tall frame
    let text = rows(&mut a, 120, 36);
    assert!(text[1].trim_end().ends_with("Memory guard") && text[2].trim_end().ends_with("enforce  0 MiB / 192.0 GiB"), "{}
{}", text[1], text[2]);
    // on the one tab row of a short frame; below 100 columns its numbers are short
    assert!(rows(&mut a, 120, 24)[1].trim_end().ends_with("enforce  0 MiB / 192.0 GiB"));
    assert!(rows(&mut a, 99, 24)[1].trim_end().ends_with("enforce  0M / 192G"));
    // the policy word goes first, then the readout itself, and the tabs never
    let widths: Vec<(u16, String)> = (70..=120u16).map(|w| (w, rows(&mut a, w, 24)[1].clone())).collect();
    let mut word_gone = false;
    for (w, row) in widths.iter().rev() {
        assert!(row.contains("6 Settings"), "{w}: {row}");
        let has_word = row.contains("enforce");
        assert!(!(word_gone && has_word), "{w}: the policy word came back as the frame narrowed: {row}");
        word_gone |= !has_word;
        assert!(row.contains("192G") || row.contains("192.0 GiB") || *w < 73, "{w}: {row}");
    }
    assert!(word_gone, "at 70 columns the policy word has given way");
    // a click on the readout walks the until-exit policy, as Ctrl-G does, in any view
    click(&mut a, &Hit::Mem);
    assert!(a.mem_exit_ok && a.status.starts_with("memory guard: off until exit"), "{}", a.status);
    a.status = "ok".into();
    assert!(rows(&mut a, 120, 36)[2].trim_end().ends_with("off  0 MiB / 192.0 GiB"));
    click(&mut a, &Hit::Mem);
    click(&mut a, &Hit::Mem);
    assert!(!a.mem_exit_ok);

    // the status row: the two keys at the end always stay; the others go from the front of
    // what does not fit, five at most; the message is never pushed out by them
    a.status = "ok".into();
    let mut all = a.hints();
    assert!(all.len() >= 3, "the playground has keys beside the two that always stay");
    let fixed: Vec<String> = all.split_off(all.len() - 2).iter().map(|h| format!("{} {}", h.keys, h.label)).collect();
    let shown = |a: &mut App, w: u16| count_hits_at(a, w, 24, |h| matches!(h, Hit::Hint(..)));
    let mut before = usize::MAX;
    for w in (70..=200u16).rev().step_by(10) {
        let row = rows(&mut a, w, 24)[23].clone();
        assert!(row.trim_end().ends_with(&format!("{}   {}", fixed[0], fixed[1])), "{w}: the two keys that always stay: {row}");
        assert!(row.starts_with(" ok "), "{w}: {row}");
        let n = shown(&mut a, w);
        assert!(n <= 7 && n <= before, "{w}: {n} keys, {before} on the wider frame");
        before = n;
    }
    // five keys of the pane at most, and the two that stay (a key that stands for several,
    // as ↑↓, is shown and is no button)
    let front = &all[..all.len().min(5)];
    let buttons = front.iter().filter(|h| h.key.is_some()).count() + 2;
    assert_eq!(shown(&mut a, 200), buttons, "{}", rows(&mut a, 200, 24)[23]);
    let row = rows(&mut a, 200, 24)[23].clone();
    for h in front {
        assert!(row.contains(&format!("{} {}", h.keys, h.label)), "{} {} in {row}", h.keys, h.label);
    }
    if let Some(sixth) = all.get(5) {
        assert!(!row.contains(&format!("   {} {}   ", sixth.keys, sixth.label)), "the sixth key of the pane is not shown: {row}");
    }
    // a long message takes the room of the pane's keys, never of the last two
    a.status = "m".repeat(400);
    let row = rows(&mut a, 120, 24)[23].clone();
    assert!(row.trim_end().ends_with(&format!("{}   {}", fixed[0], fixed[1])) && row.contains("mmm…"), "{row}");
    // "Keys in the status line" off: only the two that always stay
    a.status = "ok".into();
    a.hints_on = false;
    assert_eq!(shown(&mut a, 200), 2);
}

fn count_hits_at(a: &mut App, w: u16, h: u16, want: impl Fn(&Hit) -> bool) -> usize {
    let _ = screen(a, w, h);
    a.regions.borrow().hits.iter().filter(|(_, h)| want(h)).count()
}

/// The tab info line and the dots of busy views (Appendix A), and the lamp.
#[test]
fn tabs_report_their_views() {
    let mut a = app();
    let name = a.selected().unwrap().display_name.split(" (").next().unwrap().to_string();
    let info = |a: &mut App| rows(a, 120, 36)[2].clone();
    let line = info(&mut a);
    for want in [name.as_str(), "2 slots", "no turns", "not run", "no jobs", "default"] {
        assert!(line.contains(want), "{want:?} in {line}");
    }
    // a busy view has its dot: before its info when the line is there, after its name when not
    a.eval.running = true;
    a.eval.total = 100;
    a.eval.done = 22;
    assert!(info(&mut a).contains("● 22 %"), "{}", info(&mut a));
    assert!(rows(&mut a, 120, 24)[1].contains("4 Eval●"), "{}", rows(&mut a, 120, 24)[1]);
    // and the live readout after the run button says how far the suite is
    a.eval.label = "tiny-moe N64-QAT".into();
    assert!(rows(&mut a, 120, 36)[0].contains("22 %  tiny-moe N64-QAT"), "{}", rows(&mut a, 120, 36)[0]);
    a.eval.running = false;
    a.eval.results = vec![fake_result("tiny-dense", "FP32", 6.4, 3.1, 28.7), fake_result("tiny-dense", "N64-QAT", 5.2, 3.1, 28.7)];
    assert!(info(&mut a).contains("2 rows"));
    a.settings_ui.changed = 1;
    assert!(info(&mut a).contains("1 changed"));
    // the settings tab is there, reachable by its key and its tab, and runs nothing
    key(&mut a, KeyCode::Char('6'));
    assert_eq!(a.view, View::Settings);
    assert!(!a.run_available());
    key(&mut a, KeyCode::Enter);
    assert!(!a.running());
    key(&mut a, KeyCode::Esc);
    assert_eq!(a.view, View::Playground);
}

/// The status row marks a warning with `!` and an error with `×`, so neither is told by
/// its colour; a plain message has no mark.
#[test]
fn the_status_row_marks_warnings_and_errors() {
    let mut a = app();
    let last = |a: &mut App| rows(a, 120, 30)[29].clone();
    a.status = "finished: max tokens".into();
    assert!(last(&mut a).starts_with(" finished: max tokens "), "{}", last(&mut a));
    a.status = "memory guard: load tiny is short by 3.3 GiB; going ahead (policy warn), it may swap".into();
    assert!(last(&mut a).starts_with(" ! memory guard: load tiny is short by 3.3 GiB"), "{}", last(&mut a));
    a.status = "failed: loading tiny: model.safetensors is missing".into();
    assert!(last(&mut a).starts_with(" × failed: loading tiny"), "{}", last(&mut a));
    for row in [0usize, 28, 29] {
        assert!(!rows(&mut a, 120, 30)[row].contains("▶"), "the run button's glyph is the caret");
    }
}

#[test]
fn word_wrap_breaks_at_spaces_and_falls_back_for_long_words() {
    let st = ratatui::style::Style::default();
    let text = |lines: Vec<ratatui::text::Line>| -> Vec<String> { lines.iter().map(|l| l.spans.iter().map(|s| s.content.as_ref()).collect::<String>()).collect() };
    assert_eq!(text(ui::wrap_words(&[("aaa bbb ccc".into(), st)], 7)), vec!["aaa bbb", "ccc"]);
    assert_eq!(text(ui::wrap_words(&[("one\n  two three".into(), st)], 9)), vec!["one", "  two", "three"]);
    assert_eq!(text(ui::wrap_words(&[("abcdefghij kl".into(), st)], 4)), vec!["abcd", "efgh", "ij", "kl"]);
    assert_eq!(text(ui::wrap_words(&[("a ".into(), st), ("b".into(), st.add_modifier(ratatui::style::Modifier::BOLD))], 10)), vec!["a b"]);
    assert_eq!(text(ui::wrap_words(&[("".into(), st)], 10)), vec![""]);
}

/// Nothing is drawn while nothing changes; a stream still animates.
#[test]
fn redraws_only_when_something_changed() {
    let (_probe, mut a) = lab_app(64 * GIB);
    a.switch_view(View::Playground);
    a.max_tokens = 64;
    a.mem_exit_ok = true;
    let frames = |a: &mut App, loops: usize| -> usize {
        let mut n = 0;
        for _ in 0..loops {
            a.drain();
            a.tick();
            if a.needs_draw() {
                n += 1;
                let _ = screen(a, W, H);
            }
            std::thread::sleep(Duration::from_millis(2));
        }
        n
    };
    assert_eq!(frames(&mut a, 40), 1, "one frame at start, then idle");
    assert_eq!(frames(&mut a, 40), 0, "an idle screen is not redrawn");
    // an event asks for exactly one frame
    key(&mut a, KeyCode::Down);
    assert_eq!(frames(&mut a, 20), 1);
    mouse(&mut a, MouseEventKind::ScrollUp, 5, 5);
    assert_eq!(frames(&mut a, 20), 1);
    // the pointer: one frame when it comes to something that has a tip, none while it
    // moves inside that region, one when it leaves; nothing at all where there is no tip
    a.balloons = Balloons::KeyOnly; // no dwell in this test: `pointer_motion_tips_and_balloons` has it
    let tab = a.regions.borrow().find(&Hit::Tab(View::Arena)).unwrap();
    mouse(&mut a, MouseEventKind::Moved, tab.x, tab.y);
    assert_eq!(frames(&mut a, 20), 1, "the pointer entered a region");
    for x in tab.x..tab.x + tab.width {
        mouse(&mut a, MouseEventKind::Moved, x, tab.y);
    }
    assert_eq!(frames(&mut a, 20), 0, "the pointer moves inside one region: no redraw");
    let (nx, ny) = nowhere(&a);
    mouse(&mut a, MouseEventKind::Moved, nx, ny);
    assert_eq!(frames(&mut a, 20), 1, "the pointer left the region");
    for d in 0..5 {
        mouse(&mut a, MouseEventKind::Moved, nx - d, ny);
    }
    assert_eq!(frames(&mut a, 20), 0, "motion over nothing that has a tip");
    // a stream animates: many frames while it runs, then idle again
    a.n64_pace = true;
    key(&mut a, KeyCode::Enter);
    let mut during = 0;
    let t0 = Instant::now();
    while a.busy() && t0.elapsed() < Duration::from_secs(60) {
        during += frames(&mut a, 5);
        if during > 30 {
            break;
        }
    }
    assert!(during > 10, "only {during} frames while streaming");
    key(&mut a, KeyCode::Esc);
    // it settles: wait for a quiet stretch instead of a fixed time (on a loaded machine the
    // worker takes longer to see the stop and send its last messages), then it stays quiet
    let t0 = Instant::now();
    while frames(&mut a, 20) > 0 && t0.elapsed() < Duration::from_secs(60) {}
    assert_eq!(frames(&mut a, 40), 0, "idle again after the run");
}

#[test]
fn scrollbars_show_when_needed_and_drag() {
    let mut a = app();
    let bar = |a: &mut App| -> Option<(u16, u16, u16, usize)> {
        let _ = screen(a, W, H);
        a.regions.borrow().hits.iter().find_map(|(r, h)| match h {
            Hit::Scrollbar { target: Scroll::Pane(0, _), top, len, max } => Some((r.x, *top, *len, *max)),
            _ => None,
        })
    };
    assert!(bar(&mut a).is_none(), "nothing to scroll: no scrollbar");
    fill_pane(&mut a, 0);
    let (x, top, len, max) = bar(&mut a).expect("a long output gets a scrollbar");
    assert!(max > 100 && len > 5);
    // a click on the track jumps there; dragging follows the pointer
    mouse(&mut a, MouseEventKind::Down(MouseButton::Left), x, top);
    assert_eq!(a.panes[0].scroll_back, max, "top of the track is the start of the output");
    mouse(&mut a, MouseEventKind::Drag(MouseButton::Left), x, top + len / 2);
    let mid = a.panes[0].scroll_back;
    assert!(mid > max / 4 && mid < 3 * max / 4, "{mid} of {max}");
    mouse(&mut a, MouseEventKind::Drag(MouseButton::Left), x + 20, top + len + 3);
    assert_eq!(a.panes[0].scroll_back, 0, "dragged past the end: the latest output");
    mouse(&mut a, MouseEventKind::Up(MouseButton::Left), x, top);
    mouse(&mut a, MouseEventKind::Drag(MouseButton::Left), x, top);
    assert_eq!(a.panes[0].scroll_back, 0, "no drag after the button is released");
    // a list that scrolls by selection: the model list
    let proto = a.entries[0].clone();
    a.entries = (0..60)
        .map(|i| {
            let mut e = proto.clone();
            e.id = format!("m{i}");
            e
        })
        .collect();
    a.sel = 0;
    let _ = screen(&mut a, W, H);
    let (r, top, len) = a.regions.borrow().hits.iter().find_map(|(r, h)| match h {
        Hit::Scrollbar { target: Scroll::Models, top, len, .. } => Some((*r, *top, *len)),
        _ => None,
    }).expect("model list scrollbar");
    mouse(&mut a, MouseEventKind::Down(MouseButton::Left), r.x, top + len - 1);
    assert_eq!(a.sel, 59, "the end of the track selects the last model");
    mouse(&mut a, MouseEventKind::Up(MouseButton::Left), r.x, top);
    assert!(has(&mut a, &Hit::Model(59)));
}

#[test]
fn a_warning_is_one_readable_status_line() {
    let probe = Arc::new(FixedProbe::machine(64 * GIB, 1 << 20, 8));
    let gov = Governor::new(probe.clone(), GovernorConfig::default(), Some(Policy::Warn));
    let plan = tachibana::resources::Plan::new("load tiny-dense").item(tachibana::resources::Kind::Model, "tiny-dense", 3 * GIB);
    let v = gov.preflight(&plan, &Overrides::none());
    assert!(v.is_warn(), "{}", v.message());
    let line = warning_line(v.message());
    assert!(line.starts_with("memory guard: load tiny-dense is short by ") && line.ends_with("; going ahead (policy warn), it may swap"), "{line}");
    assert!(line.contains("GiB") && line.len() < 110, "the shortfall is on the line and the line fits a terminal: {line}");
    // the governor could not tell what is available: no shortfall to name, shown whole
    probe.update(|i| i.available_bytes = None);
    let gov = Governor::new(probe.clone(), GovernorConfig::default(), Some(Policy::Warn));
    let v = gov.preflight(&plan, &Overrides::none());
    assert!(v.is_warn() && v.report().shortfall_bytes.is_none());
    assert_eq!(warning_line(v.message()), v.message());
    assert_eq!(warning_line("anything else"), "anything else");
}

/// While the TUI runs, a `warn` verdict's text is shown on the status line instead of
/// being written to stderr across the screen: the sink `run` installs keeps it off
/// stderr, and the app shows it when its `warning` event arrives on the topic `resources`,
/// from whatever thread raised it. A run's progress line does not replace it; a key's
/// feedback does. Dropping the sink gives stderr back.
///
/// The sink is process-wide, so the whole of it is one test, and it only looks for its
/// own lines.
#[test]
fn memory_guard_warnings_are_shown_on_the_status_line_while_the_tui_runs() {
    let (probe, mut a) = warn_app(64 * GIB);
    let sink = WarningSink::install();
    // a warning as the core publishes it (`guard::warn_on`: the sink, then the event)
    let warn = |a: &App, message: &str| {
        guard::emit_warning(message);
        a.ctx.bus.publish(tachibana::bus::TOPIC_RESOURCES, "warning", json!({"message": message, "assessment": null}));
    };

    // 1. from another thread, as a call's load raises it
    let marker = "Memory guard: \"marker-7c1 load\" (1 item) needs 3.3 GiB new, but only 1.0 MiB is available without swapping (64.0 GiB RAM): short by 3.3 GiB. Running it risks thrashing to swap or an out-of-memory kill. Going ahead because the policy is \"warn\" (from environment).";
    let bus = a.ctx.bus.clone();
    std::thread::spawn(move || {
        guard::emit_warning(marker);
        bus.publish(tachibana::bus::TOPIC_RESOURCES, "warning", json!({"message": marker, "assessment": null}));
    })
    .join()
    .unwrap();
    pump(&mut a);
    assert_eq!(a.status, "memory guard: marker-7c1 load is short by 3.3 GiB; going ahead (policy warn), it may swap");
    assert!(a.needs_draw(), "a warning redraws the screen");
    assert!(screen(&mut a, 120, 30).contains("memory guard: marker-7c1 load is short by 3.3 GiB"), "{}", screen(&mut a, 120, 30));
    assert!(screen(&mut a, 120, 30).lines().last().unwrap().starts_with(" ! memory guard: marker-7c1"), "the status row marks a warning with ! and has no caret before it");
    // several in one pass: the last one, and how many more
    warn(&a, marker);
    warn(&a, &marker.replace("marker-7c1", "marker-7c2"));
    pump(&mut a);
    assert!(a.status.starts_with("memory guard: marker-7c2 load is short by") && a.status.ends_with("(+1 more)"), "{}", a.status);
    // the progress lines of the run that was current when it was raised do not replace
    // it; a later run's do, and so does a key's feedback
    a.job = Some(Job { id: 77, kind: JobKind::Playground });
    warn(&a, &marker.replace("marker-7c1", "marker-7c4"));
    pump(&mut a);
    let shown = a.status.clone();
    assert!(shown.starts_with("memory guard: marker-7c4 load is short by"), "{shown}");
    for line in ["loading tiny-dense …", "generating"] {
        a.run_progress(line.into());
        pump(&mut a);
        assert_eq!(a.status, shown, "{line:?} of the warned run does not replace the warning");
    }
    a.job = Some(Job { id: 78, kind: JobKind::Playground });
    a.run_progress("loading tiny-moe …".into());
    pump(&mut a);
    assert_eq!(a.status, "loading tiny-moe …", "the next run's progress is shown");
    a.job = None;
    warn(&a, marker);
    pump(&mut a);
    assert!(a.status.contains("marker-7c1"));
    key(&mut a, KeyCode::Char('n'));
    assert!(!a.status.contains("marker"), "{}", a.status);
    key(&mut a, KeyCode::Char('n'));

    // 2. a real run under policy `warn` that does not fit: the load and the session are
    // let through, and the warning is on the status line, where the run's own
    // "loading" / "generating" never replace it
    probe.update(|i| i.available_bytes = Some(1));
    select_model(&mut a, "tiny-dense");
    a.max_tokens = 48;
    a.input.set("the wired is");
    key(&mut a, KeyCode::Enter);
    assert!(a.running());
    let (mut shown, mut worker_line_after) = (false, false);
    let t0 = Instant::now();
    while a.running() {
        pump(&mut a);
        // the pass that takes the warning ends with it on the status line, whatever
        // else arrived in that pass
        shown |= a.status.starts_with("memory guard: ") && a.status.contains(" is short by ");
        worker_line_after |= shown && (a.status == "generating" || a.status.starts_with("loading "));
        std::thread::sleep(Duration::from_millis(1));
        assert!(t0.elapsed() < Duration::from_secs(120), "the run did not end (status: {})", a.status);
    }
    assert!(a.panes[0].gen_count() > 0, "the run went ahead: {}", a.status);
    assert!(shown, "the warning of the run was on the status line (status now: {})", a.status);
    assert!(!worker_line_after, "\"loading\" / \"generating\" did not replace it");
    // the run's own end replaces it, as any status that is not a worker's progress
    assert!(a.status.starts_with("finished: ") || a.status.starts_with("memory guard: "), "{}", a.status);
    await_sessions(&mut a, true, &[], "the run ended");

    // 3. the sink is gone with the guard: a warning's text is written to stderr again
    // (a warning that is raised outside a call is on no bus, so the app is not told)
    drop(sink);
    guard::emit_warning("marker-7c3: to stderr, the terminal is the shell's again");
    pump(&mut a);
    assert!(!a.status.contains("marker-7c3"));
    let _ = std::fs::remove_dir_all(&a.report_dir);
}

/// Section 7, the mouse route: the tip under the pointer, the dwell, the balloon, and what
/// closes it. (That motion inside one region costs no frame is in
/// `redraws_only_when_something_changed`.)
#[test]
fn pointer_motion_tips_and_balloons() {
    let mut a = app();
    a.test_tips = true;
    // a long dwell: the balloon opens only when the test says the pointer has rested (`rest`)
    a.dwell = Duration::from_secs(600);
    let _ = screen(&mut a, W, H);
    let _ = a.needs_draw();
    let tab = a.regions.borrow().find(&Hit::Tab(View::Arena)).unwrap();
    let off = nowhere(&a);
    // the pointer comes to a tab: its tip is the hover, and the dwell is counted from now
    mouse(&mut a, MouseEventKind::Moved, tab.x + 1, tab.y);
    assert!(matches!(&a.hover, Some((Tip::Action(id), r, _)) if *id == ID_VIEWS[1] && *r == tab), "{:?}", a.hover);
    assert!(a.balloon.is_none() && a.dwell_left().map(|d| d > Duration::from_secs(500) && d <= a.dwell).unwrap_or(false));
    assert!(a.needs_draw(), "entering redraws once (a tab under the pointer is drawn brighter)");
    // moving inside the region neither redraws nor starts the dwell again
    let since = a.hover.as_ref().unwrap().2;
    mouse(&mut a, MouseEventKind::Moved, tab.x + 2, tab.y);
    assert!(!a.needs_draw() && a.hover.as_ref().unwrap().2 == since);
    // not before the dwell time has passed
    a.dwell_tick();
    assert!(a.balloon.is_none() && !a.needs_draw());
    // it has rested: the balloon opens, with one redraw, pointing at the tab
    rest(&mut a);
    assert_eq!(a.balloon, Some((Tip::Action(ID_VIEWS[1]), tab)));
    assert!(a.needs_draw() && a.dwell_left().is_none());
    let text = screen(&mut a, W, H);
    assert!(text.contains("Stand-in words of a test.") && text.contains("┌") && text.contains("▴"), "the balloon is drawn, under its target\n{text}");
    let _ = a.needs_draw();
    rest(&mut a);
    assert!(!a.needs_draw(), "one redraw per rest");
    // any key closes it, and it stays closed while the pointer rests where it was
    key(&mut a, KeyCode::Down);
    assert!(a.balloon.is_none());
    rest(&mut a);
    mouse(&mut a, MouseEventKind::Moved, tab.x + 1, tab.y);
    rest(&mut a);
    assert!(a.balloon.is_none() && a.dwell_left().is_none(), "the same rest does not open it twice");
    // leaving and coming back is a new rest; leaving closes
    mouse(&mut a, MouseEventKind::Moved, off.0, off.1);
    assert!(a.hover.is_none());
    mouse(&mut a, MouseEventKind::Moved, tab.x, tab.y);
    rest(&mut a);
    assert!(a.balloon.is_some());
    mouse(&mut a, MouseEventKind::Moved, off.0, off.1);
    assert!(a.balloon.is_none(), "leaving the region closes the balloon");
    // the wheel and a click close it
    for kind in [MouseEventKind::ScrollUp, MouseEventKind::Down(MouseButton::Right)] {
        let _ = screen(&mut a, W, H);
        let run = a.regions.borrow().find(&Hit::RunStop).unwrap();
        mouse(&mut a, MouseEventKind::Moved, off.0, off.1);
        mouse(&mut a, MouseEventKind::Moved, run.x + 1, run.y);
        assert!(matches!(&a.hover, Some((Tip::Action(id), _, _)) if *id == ID_RUN));
        rest(&mut a);
        assert!(a.balloon.is_some());
        mouse(&mut a, kind, off.0, off.1);
        assert!(a.balloon.is_none(), "{kind:?} closes the balloon");
    }
    // a stepper of the strip under the pointer shows its arrows, which makes its region
    // wider: it is still one region, so moving on inside it costs no frame, does not start
    // the dwell again and does not close its balloon
    a.test_strip = Some(stand_in_strip());
    let _ = screen(&mut a, W, H);
    let step = a.regions.borrow().find(&Hit::Strip("w1.step")).unwrap();
    let strip_row = |a: &mut App| screen(a, W, H).lines().nth(step.y as usize).unwrap().to_string();
    assert!(strip_row(&mut a).contains("temp 0.7") && !strip_row(&mut a).contains("◂"));
    mouse(&mut a, MouseEventKind::Moved, step.x, step.y);
    assert!(a.needs_draw());
    assert!(strip_row(&mut a).contains("temp ◂ 0.7 ▸"), "{}", strip_row(&mut a));
    let wider = a.regions.borrow().find(&Hit::Strip("w1.step")).unwrap();
    assert!(wider.width > step.width && (wider.x, wider.y) == (step.x, step.y));
    let since = a.hover.as_ref().unwrap().2;
    mouse(&mut a, MouseEventKind::Moved, step.x + 1, step.y);
    mouse(&mut a, MouseEventKind::Moved, step.x + 2, step.y);
    assert!(!a.needs_draw() && a.hover.as_ref().unwrap().2 == since, "the stepper grew under the pointer: still one region");
    rest(&mut a);
    assert!(a.balloon.is_some());
    let _ = a.needs_draw();
    mouse(&mut a, MouseEventKind::Moved, wider.x + wider.width - 1, step.y);
    assert!(a.balloon.is_some() && !a.needs_draw(), "moving on over the arrows keeps the balloon");
    mouse(&mut a, MouseEventKind::Moved, off.0, off.1);
    assert!(!strip_row(&mut a).contains("◂"));
    // "on ? only" and "off": the pointer opens nothing
    for mode in [Balloons::KeyOnly, Balloons::Off] {
        a.balloons = mode;
        mouse(&mut a, MouseEventKind::Moved, off.0, off.1);
        mouse(&mut a, MouseEventKind::Moved, tab.x, tab.y);
        assert!(a.dwell_left().is_none());
        rest(&mut a);
        assert!(a.balloon.is_none(), "{mode:?}");
    }
    a.balloons = Balloons::HoverAndKey;
    // something floats above the page: what is behind it has no tip to give
    mouse(&mut a, MouseEventKind::Moved, off.0, off.1);
    a.config_view = Some((a.sel, 0));
    let _ = screen(&mut a, W, H);
    mouse(&mut a, MouseEventKind::Moved, tab.x, tab.y);
    assert!(a.hover.is_none());
    a.config_view = None;
    // the event loop waits no longer than the dwell still has to run
    assert_eq!(poll_timeout(false, None), Duration::from_millis(100));
    assert_eq!(poll_timeout(true, None), Duration::from_millis(16));
    assert_eq!(poll_timeout(false, Some(Duration::from_millis(30))), Duration::from_millis(30));
    assert_eq!(poll_timeout(true, Some(Duration::from_millis(30))), Duration::from_millis(16));
    assert_eq!(poll_timeout(false, Some(Duration::ZERO)), Duration::from_millis(1));
    // the dwell really is the setting: with 20 ms the balloon is due after 20 ms
    a.dwell = Duration::from_millis(20);
    mouse(&mut a, MouseEventKind::Moved, tab.x, tab.y);
    assert!(a.dwell_left().map(|d| d <= Duration::from_millis(20)).unwrap_or(false));
    std::thread::sleep(Duration::from_millis(25));
    assert_eq!(a.dwell_left(), Some(Duration::ZERO));
    a.dwell_tick();
    assert!(a.balloon.is_some());
    // with the mouse off no motion event is looked at
    key(&mut a, KeyCode::F(2));
    mouse(&mut a, MouseEventKind::Moved, off.0, off.1);
    mouse(&mut a, MouseEventKind::Moved, tab.x, tab.y);
    assert!(a.hover.is_none() && a.dwell_left().is_none());
}

/// Section 7, the keyboard route, with the mouse off as `TACHIBANA_MOUSE=0` leaves it:
/// every control of the strip is reached with `Tab` and the arrows in every view that has
/// one, `?` opens the balloon of the focused control, `?` again the key reference, `F9`
/// does what `?` does and works in a text box, where `?` is a character.
#[test]
fn every_balloon_is_reachable_by_key_with_the_mouse_off() {
    // as the binary folds the variable into the settings (`Settings::capture_env`)
    let mut st = Settings::builtin();
    st.capture_env(&|name| (name == "TACHIBANA_MOUSE").then(|| "0".to_string()));
    assert_eq!(st.lookup(skey::MOUSE), (json!(false), Source::Environment));
    for v in [View::Playground, View::Arena, View::Chat, View::Eval, View::Lab] {
        let (_probe, mut a) = lab_app(64 * GIB);
        a.use_settings(st.clone());
        assert!(!a.mouse_capture, "{v:?}");
        a.test_strip = Some(stand_in_strip());
        a.test_tips = true;
        a.switch_view(v);
        let _ = screen(&mut a, W, H);
        for _ in 0..8 {
            if a.focus == Focus::Strip {
                break;
            }
            key(&mut a, KeyCode::Tab);
            assert_eq!(a.view, v, "Tab stays in the view");
        }
        assert_eq!(a.focus, Focus::Strip, "{v:?}: Tab reaches the strip");
        for (n, id) in ["w1.step", "w1.toggle", "w1.button"].into_iter().enumerate() {
            let _ = screen(&mut a, W, H);
            let target = a.regions.borrow().find(&Hit::Strip(id)).unwrap();
            key(&mut a, if n % 2 == 0 { KeyCode::Char('?') } else { KeyCode::F(9) });
            assert_eq!(a.balloon, Some((Tip::Action(id), target)), "{v:?}: the balloon of {id}");
            assert!(!a.help, "{v:?}: the first ? explains");
            let text = screen(&mut a, W, H);
            assert!(text.contains("Stand-in words of a test.") && text.contains("▾"), "{v:?}: drawn above the strip, pointing down at it\n{text}");
            // again: the key reference
            key(&mut a, KeyCode::Char('?'));
            assert!(a.balloon.is_none() && a.help, "{v:?}: ? again opens the key reference");
            key(&mut a, KeyCode::Esc);
            assert!(!a.help && a.focus == Focus::Strip, "{v:?}");
            // the next control; any other key closes a balloon
            key(&mut a, KeyCode::F(9));
            assert!(a.balloon.is_some());
            key(&mut a, KeyCode::Right);
            assert!(a.balloon.is_none(), "{v:?}: a key closes the balloon");
        }
        // the pointer does nothing while the mouse is off
        let tab = a.regions.borrow().find(&Hit::Tab(View::Eval)).unwrap();
        mouse(&mut a, MouseEventKind::Moved, tab.x, tab.y);
        assert!(a.hover.is_none());
    }
    // in a text box `?` is a character; F9 explains from there too (here: nothing more
    // specific than the prompt is focused, so it is the prompt's own balloon), and again
    // it is the key reference
    let mut a = app();
    a.test_tips = true;
    let _ = screen(&mut a, W, H);
    key(&mut a, KeyCode::Char('i'));
    a.input.set("why");
    key(&mut a, KeyCode::Char('?'));
    assert_eq!((a.input.text.as_str(), a.help, a.balloon.is_some()), ("why?", false, false));
    let _ = screen(&mut a, W, H);
    key(&mut a, KeyCode::F(9));
    assert!(matches!(&a.balloon, Some((Tip::Action("prompt.edit"), _))) && !a.help && a.input.text == "why?");
    key(&mut a, KeyCode::F(9));
    assert!(a.help && a.input.text == "why?");
    key(&mut a, KeyCode::Esc);
    // balloons off: ? is the key reference at once
    let mut a = app();
    a.test_tips = true;
    a.test_strip = Some(stand_in_strip());
    a.balloons = Balloons::Off;
    let _ = screen(&mut a, W, H);
    a.set_focus(Focus::Strip);
    key(&mut a, KeyCode::Char('?'));
    assert!(a.help && a.balloon.is_none());
}

/// The status row of every frame the design draws: the message, at least eight blank cells,
/// then the keys of the focused pane in the design's words and order, and the two that
/// always stay. `Tab next pane` is the last key of a pane, and a key that would leave the
/// message fewer than eight cells is not shown.
#[test]
fn the_status_row_shows_the_keys_of_the_designs_frames() {
    let frames: [(View, Focus, &str, u16, u16, &str); 9] = [
        (View::Playground, Focus::Normal, "finished: max tokens", 70, 18, "Enter run   F1 menus   ? explain"),
        (View::Playground, Focus::Normal, "finished: max tokens", 80, 24, "Enter run   i prompt   F1 menus   ? explain"),
        (View::Playground, Focus::Normal, "finished: max tokens", 120, 36, "Enter run   i prompt   ↑↓ model   Space model actions   F1 menus   ? explain"),
        (View::Playground, Focus::Normal, "finished: max tokens", 200, 50, "Enter run   i prompt   ↑↓ model   Space model actions   Tab next pane   F1 menus   ? explain"),
        (View::Arena, Focus::Output, "arena run finished", 120, 36, "Enter run all   ← → slot   + - add, remove   Z zoom   F5 pick winner   F1 menus   ? explain"),
        (View::Chat, Focus::Prompt, "reply finished: max tokens", 120, 36, "Enter send   Ctrl-R regenerate   Ctrl-Z undo   Ctrl-T tokens   F1 menus   F9 explain"),
        (View::Eval, Focus::Table, "eval report written", 120, 36, "Enter run   ↑↓ row   o sort   f add file   Space model actions   F1 menus   ? explain"),
        (View::Lab, Focus::LabForm, "generate: done", 120, 36, "↑↓ field   Enter edit   Ctrl-R run   Tab next pane   F1 menus   ? explain"),
        (View::Settings, Focus::Settings, "saved: Colour tokens by log-prob = on", 120, 36, "↑↓ setting   ← → change   Enter edit   F1 menus   ? explain"),
    ];
    for (v, focus, message, w, h, keys) in frames {
        let (_probe, mut a) = lab_app(64 * GIB);
        a.switch_view(v);
        a.focus = focus;
        a.status = message.to_string();
        let row = rows(&mut a, w, h)[h as usize - 1].clone();
        let what = format!("{v:?} at {w}x{h}: {row:?}");
        let rest = row.strip_prefix(&format!(" {message}")).unwrap_or_else(|| panic!("the message first: {what}"));
        assert_eq!(rest.trim(), keys, "{what}");
        let gap = rest.chars().take_while(|c| *c == ' ').count();
        assert!(gap >= 8, "{gap} cells after the message: {what}");
    }
    // without a message the keys have the row: the arena at 80 columns
    let (_probe, mut a) = lab_app(64 * GIB);
    a.switch_view(View::Arena);
    a.status.clear();
    let row = rows(&mut a, 80, 24)[23].clone();
    assert_eq!(row.trim(), "Enter run all   ← → slot   + - add, remove   Z zoom   F1 menus   ? explain");
}

/// Section 8: `Tab` and `Shift-Tab` walk the panes of every view and never leave it, the
/// strip closes the ring where it has a control, `1` to `6` are the views, the letter keys
/// work from every pane that is no text box, and the focus shows without colour.
#[test]
fn tab_walks_the_panes_of_every_view() {
    use Focus::*;
    // (the view, the focus it opens with, its panes in Tab order without the strip)
    let rings: [(View, Focus, Vec<Focus>); 6] = [
        (View::Playground, Normal, vec![Normal, Output, Prompt]),
        (View::Arena, Output, vec![Normal, Output, Table, Prompt]),
        (View::Chat, Prompt, vec![Prompt, Normal, Side]),
        (View::Eval, Table, vec![Table, Detail]),
        (View::Lab, Normal, vec![Normal, LabForm, LabResult, LabJobs]),
        (View::Settings, Normal, vec![Normal, Focus::Settings]),
    ];
    for (v, start, ring) in rings {
        for with_strip in [false, true] {
            let (_probe, mut a) = lab_app(64 * GIB);
            a.switch_view(v);
            a.test_strip = Some(if with_strip { stand_in_strip() } else { Vec::new() });
            let _ = screen(&mut a, W, H);
            assert_eq!(a.focus, start, "{v:?}");
            let mut want = ring.clone();
            if with_strip && v != View::Settings {
                want.push(Strip);
            }
            // forward: from where the view opens, once round and back to the first pane
            let mut seen = Vec::new();
            for _ in 0..want.len() + 1 {
                key(&mut a, KeyCode::Tab);
                assert_eq!(a.view, v, "Tab never leaves the view");
                seen.push(a.focus);
            }
            let at = want.iter().position(|f| *f == seen[0]).unwrap_or_else(|| panic!("{v:?}: Tab went to {:?}, which is not a pane of {want:?}", seen[0]));
            let expect: Vec<Focus> = (0..seen.len()).map(|i| want[(at + i) % want.len()]).collect();
            assert_eq!(seen, expect, "{v:?} strip {with_strip}: Tab order");
            if start == want[0] {
                assert_eq!(seen[0], want[1 % want.len()], "{v:?}: the first Tab goes to the second pane");
            }
            // backward: the same ring the other way
            let from = a.focus;
            let mut back = Vec::new();
            for _ in 0..want.len() {
                key(&mut a, KeyCode::BackTab);
                assert_eq!(a.view, v);
                back.push(a.focus);
            }
            let at = want.iter().position(|f| *f == from).unwrap();
            let expect: Vec<Focus> = (1..=want.len()).map(|i| want[(at + want.len() - i) % want.len()]).collect();
            assert_eq!(back, expect, "{v:?} strip {with_strip}: Shift-Tab order");
        }
    }

    // the strip's own keys: ← → stop on controls only, ↑ + = Enter do it forward, ↓ - back
    let mut a = app();
    a.test_strip = Some(stand_in_strip());
    let _ = screen(&mut a, W, H);
    a.set_focus(Strip);
    assert_eq!(a.strip_sel, 0);
    let mut stops = vec![a.strip_sel];
    for _ in 0..4 {
        key(&mut a, KeyCode::Right);
        stops.push(a.strip_sel);
    }
    assert_eq!(stops, vec![0, 2, 3, 3, 3], "the words between the controls are skipped; the end holds");
    key(&mut a, KeyCode::Left);
    key(&mut a, KeyCode::Left);
    key(&mut a, KeyCode::Left);
    assert_eq!(a.strip_sel, 0);
    a.test_presses.clear();
    for c in [KeyCode::Up, KeyCode::Char('+'), KeyCode::Char('='), KeyCode::Enter, KeyCode::Down, KeyCode::Char('-')] {
        key(&mut a, c);
    }
    assert_eq!(a.test_presses, vec![("w1.step", 1), ("w1.step", 1), ("w1.step", 1), ("w1.step", 1), ("w1.step", -1), ("w1.step", -1)]);
    assert_eq!((a.focus, a.sel, a.running()), (Strip, a.sel, false), "the arrows and Enter of the strip are not the view's");
    // the focused control is filled, and bold without colour
    a.depth = Depth::None;
    let lit = |a: &mut App| -> Vec<bool> {
        let mut t = Terminal::new(TestBackend::new(W, H)).unwrap();
        t.draw(|f| ui::draw(f, a)).unwrap();
        let buf = t.backend().buffer().clone();
        let y = a.layout.strip.y;
        (0..W).map(|x| buf[(x, y)].modifier.contains(ratatui::style::Modifier::REVERSED)).collect()
    };
    let first = lit(&mut a);
    key(&mut a, KeyCode::Right);
    let second = lit(&mut a);
    assert!(first.iter().any(|b| *b) && second.iter().any(|b| *b) && first != second, "the strip's cursor shows without colour, and moves");
    a.depth = Depth::True;
    // the letter keys work from the strip, and the strip keeps the focus
    let t0 = a.temperature;
    key(&mut a, KeyCode::Char('t'));
    assert!((a.temperature - t0 - 0.1).abs() < 1e-6 && a.focus == Strip);
    // a control of the strip sends its key in key mode (`App::press`): the focus comes
    // back to the pane it was in, the strip and the output pane included
    for pane in [Strip, Output, Table, Detail] {
        a.focus = pane;
        let t0 = a.temperature;
        a.press(KeyCode::Char('t'), KeyModifiers::NONE, Normal);
        assert!((a.temperature - t0 - 0.1).abs() < 1e-6 && a.focus == pane, "{pane:?}: {:?}", a.focus);
    }
    a.focus = Strip;
    // the menu's "Next pane" goes on from the pane that has the focus, not from the first
    a.act(Act::Key(KeyCode::Tab, KeyModifiers::NONE, Normal));
    assert_eq!(a.focus, Normal, "from the strip, the last pane, round to the first");
    a.act(Act::Key(KeyCode::Tab, KeyModifiers::NONE, Normal));
    a.act(Act::Key(KeyCode::Tab, KeyModifiers::NONE, Normal));
    assert_eq!(a.focus, Prompt);
    a.act(Act::Key(KeyCode::BackTab, KeyModifiers::NONE, Normal));
    assert_eq!(a.focus, Output);
    a.set_focus(Strip);
    key(&mut a, KeyCode::Esc);
    assert_eq!(a.focus, Normal, "Esc leaves the strip for the first pane");

    // the letter keys work from the output pane too, and Enter still runs from there
    let mut a = app();
    a.test_strip = Some(Vec::new());
    key(&mut a, KeyCode::Tab);
    assert_eq!(a.focus, Output);
    let (t0, q0) = (a.temperature, a.qat);
    key(&mut a, KeyCode::Char('T'));
    key(&mut a, KeyCode::Char('q'));
    assert!((a.temperature - t0 + 0.1).abs() < 1e-6 && a.qat != q0 && a.focus == Output);
    // the prompt is a pane: Tab leaves the text box, a letter is text in it
    key(&mut a, KeyCode::Tab);
    assert_eq!(a.focus, Prompt);
    a.input.set("");
    key(&mut a, KeyCode::Char('2'));
    assert_eq!((a.input.text.as_str(), a.view), ("2", View::Playground));
    key(&mut a, KeyCode::Tab);
    assert_eq!(a.focus, Normal);

    // 1 to 6 are the views, from the key mode of every view (the lab's op browser included)
    for from in View::ALL {
        for (i, to) in View::ALL.into_iter().enumerate() {
            let (_probe, mut a) = lab_app(64 * GIB);
            a.switch_view(from);
            if from == View::Chat {
                key(&mut a, KeyCode::Esc); // out of the message box, where a digit is text
            }
            key(&mut a, KeyCode::Char((b'1' + i as u8) as char));
            assert_eq!(a.view, to, "{} from {from:?}", i + 1);
            assert!(a.lab.filter.is_empty(), "a digit is not filter text of the lab");
        }
    }

    // the focus shows without colour in the views that still draw their own panels: each
    // step of Tab changes the frame above the status row, attributes and characters only
    for v in [View::Playground, View::Arena, View::Eval] {
        let (_probe, mut a) = lab_app(64 * GIB);
        a.switch_view(v);
        a.test_strip = Some(stand_in_strip());
        a.depth = Depth::None;
        let plain = |a: &mut App| -> Vec<(String, ratatui::style::Modifier)> {
            let mut t = Terminal::new(TestBackend::new(120, 36)).unwrap();
            t.draw(|f| ui::draw(f, a)).unwrap();
            let buf = t.backend().buffer().clone();
            (0..35u16).flat_map(|y| (0..120u16).map(move |x| (x, y))).map(|(x, y)| (buf[(x, y)].symbol().to_string(), buf[(x, y)].modifier)).collect()
        };
        let mut before = plain(&mut a);
        for _ in 0..6 {
            let from = a.focus;
            key(&mut a, KeyCode::Tab);
            let after = plain(&mut a);
            assert!(a.focus != from && after != before, "{v:?}: {from:?} and {:?} look the same without colour", a.focus);
            before = after;
        }
    }
}

/// The settings the app starts from, and that a control in a view changes the session
/// only: nothing is saved except by "Save these as my defaults", and only to the save
/// target the settings were loaded with (here a temporary file; none: nothing is written).
#[test]
fn settings_are_applied_at_start_and_a_view_control_saves_nothing() {
    let dir = lab_tmp("shell-settings");
    let path = dir.join("settings.json");
    // built in: the Tokyo Night theme, 24-bit until `run` has asked the terminal, the mouse on
    let mut a = app();
    assert_eq!((a.theme.name(), a.depth, a.density, a.mouse_capture, a.hints_on, a.balloons, a.dwell), ("tokyo-night", Depth::True, Density::Auto, true, true, Balloons::HoverAndKey, Duration::from_millis(400)));
    assert_eq!((a.temperature, a.top_p, a.max_tokens, a.seed, a.seed_random, a.qat, a.k_override, a.n64_pace, a.heat), (0.7, 0.9, 128, 42, [false, false, true, false, false, false], true, None, false, false));
    assert_eq!((a.mem_limit, a.arena_nway, a.measure, a.double_click), (u64::MAX, None, Some(100), Duration::from_millis(400)));
    // what `run` found the terminal to have is what the depth `auto` means
    a.detected = Depth::Indexed;
    a.apply_settings();
    assert_eq!(a.depth, Depth::Indexed);

    // a saved file: every setting the shell reads
    std::fs::write(
        &path,
        r#"{"schema": "tachibana/settings/v1", "values": {"display.theme": "night", "display.depth": "none", "display.density": "compact", "display.glyphs": "ascii", "display.hints": false, "display.measure": 80, "display.start_view": "last", "mouse.capture": false, "mouse.balloons": "key", "mouse.dwell_ms": 900, "mouse.double_ms": 250, "sampling.temperature": 1.2, "sampling.top_p": 0.5, "sampling.max_tokens": 64, "sampling.seed": 7, "sampling.seed_random": true, "sampling.precision": "fp32", "tui.pace": true, "tui.heat": true, "chat.seed_random": false, "chat.reply_cap": 48, "memory.arena_limit_mb": 3, "arena.table": "all", "arena.table_rows": 9, "eval.sort": "ce desc"}, "tui": {"last_view": "eval"}}"#,
    )
    .unwrap();
    let st = Settings::load(&path, None).unwrap();
    assert!(st.problems().is_empty(), "{:?}", st.problems());
    let before = std::fs::read_to_string(&path).unwrap();
    let mut a = app();
    a.use_settings(st);
    assert_eq!((a.theme.name(), a.depth, a.density, a.glyphs == crate::tui::glyph::GlyphSet::Ascii, a.hints_on, a.measure), ("night", Depth::None, Density::Compact, true, false, Some(80)));
    assert_eq!((a.mouse_capture, a.balloons, a.dwell, a.double_click), (false, Balloons::KeyOnly, Duration::from_millis(900), Duration::from_millis(250)));
    assert_eq!((a.temperature, a.top_p, a.max_tokens, a.seed, a.seed_random, a.qat, a.n64_pace, a.heat), (1.2, 0.5, 64, 7, [true, true, false, true, true, false], false, true, true));
    assert_eq!((a.mem_limit, a.arena_nway, a.arena_table_rows, a.eval_sort, a.chat.conv.cfg.reply_cap), (3 << 20, Some(true), Some(9), Some((EvalCol::Ce, true)), 48));
    assert_eq!(a.view, View::Eval, "Open on: the last view used");
    // the frame is drawn in it: the ASCII glyph set, no info line, no keys but the two that stay
    let text = rows(&mut a, 120, 36);
    assert!(text[0].starts_with(" * NAVI") && !text[2].contains("2 slots"), "{}\n{}", text[0], text[2]);

    // a control in a view: the session's value, shown as such, and nothing written
    a.switch_view(View::Playground);
    key(&mut a, KeyCode::Char('t'));
    key(&mut a, KeyCode::Char('q'));
    key(&mut a, KeyCode::Char('h'));
    assert_eq!((a.temperature, a.qat, a.heat), (1.3, true, false));
    assert_eq!(a.ctx.settings().lookup(skey::TEMPERATURE), (json!(1.3), Source::Session));
    assert_eq!(a.ctx.settings().lookup(skey::PRECISION), (json!("n64-qat"), Source::Session));
    assert_eq!(a.ctx.settings().lookup(skey::HEAT), (json!(false), Source::Session));
    assert_eq!(a.ctx.settings().lookup(skey::TOP_P).1, Source::Saved, "what no control touched is not a session value");
    assert_eq!(a.ctx.settings().saved_value(skey::TEMPERATURE), Some(&json!(1.2)));
    assert_eq!(std::fs::read_to_string(&path).unwrap(), before, "a control in a view saves nothing");
    // a strip control and a menu entry go the same way (a click, `App::act`)
    a.act(Act::Density(Density::Roomy));
    a.act(Act::Theme(crate::tui::theme::ThemeId::from_name("silver").unwrap()));
    assert_eq!((a.ctx.settings().lookup(skey::DENSITY), a.ctx.settings().lookup(skey::THEME)), ((json!("roomy"), Source::Session), (json!("silver"), Source::Session)));
    assert_eq!(std::fs::read_to_string(&path).unwrap(), before);
    // applying the settings again (the Settings tab does after a change) keeps the session's values
    a.apply_settings();
    assert_eq!((a.temperature, a.qat, a.heat, a.theme.name()), (1.3, true, false, "silver"));

    // Sampling, "Back to my defaults": the saved values again
    a.act(Act::SamplingReset);
    assert_eq!((a.temperature, a.qat, a.heat), (1.2, false, true));
    assert_eq!(a.ctx.settings().lookup(skey::TEMPERATURE), (json!(1.2), Source::Saved));
    assert_eq!(a.theme.name(), "silver", "only the sampling values go back");
    assert_eq!(std::fs::read_to_string(&path).unwrap(), before);

    // Sampling, "Save these as my defaults": written, to the file this run was loaded from
    key(&mut a, KeyCode::Char('T'));
    key(&mut a, KeyCode::Char('n'));
    a.act(Act::SamplingSave);
    assert!(a.status.starts_with("saved: ") && a.status.ends_with(&path.display().to_string()), "{}", a.status);
    let saved = Settings::load(&path, None).unwrap();
    // (pacing went back to its default, off, and a default is not stored)
    assert_eq!((saved.lookup(skey::TEMPERATURE), saved.lookup(skey::PACE)), ((json!(1.1), Source::Saved), (json!(false), Source::BuiltIn)));
    assert_eq!(saved.lookup(skey::THEME), (json!("night"), Source::Saved), "the theme of this session was not saved with them");
    assert_eq!(a.ctx.settings().lookup(skey::TEMPERATURE), (json!(1.1), Source::Saved));
    assert_eq!(std::fs::read_dir(&dir).unwrap().count(), 1, "one file, no leftovers");

    // without a save target nothing is written, and the status line says so
    let mut b = app();
    key(&mut b, KeyCode::Char('t'));
    b.act(Act::SamplingSave);
    assert_eq!(b.status, settings::NOT_SAVED);
    assert!(rows(&mut b, 120, 30)[29].starts_with(" ! not saved"), "{}", rows(&mut b, 120, 30)[29]);

    // a file that cannot be read does not stop the app: the built-in defaults, no save
    // target, the reason on the status line, the file as it was
    std::fs::write(&path, "{ nope").unwrap();
    let refused = Settings::load_or_refuse(&path, None);
    let mut c = app();
    c.use_settings(refused);
    assert!(c.status.starts_with("settings: ") && c.status.contains("not valid JSON"), "{}", c.status);
    assert!(rows(&mut c, 160, 30)[29].starts_with(" ! settings: "));
    assert_eq!((c.theme.name(), c.ctx.settings().save_to.is_none(), c.view), ("tokyo-night", true, View::Playground));
    key(&mut c, KeyCode::Char('t'));
    c.act(Act::SamplingSave);
    assert_eq!(c.status, settings::NOT_SAVED);
    assert_eq!(std::fs::read_to_string(&path).unwrap(), "{ nope");

    // what the app remembers on exit is written only when a setting asks for it
    let fresh = dir.join("fresh.json");
    let mut d = app();
    d.use_settings(Settings::load(&fresh, None).unwrap());
    d.switch_view(View::Arena);
    key(&mut d, KeyCode::Char('t'));
    d.remember();
    assert!(!fresh.exists(), "the built-in defaults never write a file");
    d.change_settings(|s| s.set(skey::START_VIEW, json!("last")).unwrap());
    d.remember();
    let again = Settings::load(&fresh, None).unwrap();
    assert_eq!(again.state("last_view"), Some(&json!("arena")));
    assert_eq!(again.lookup(skey::TEMPERATURE).1, Source::BuiltIn, "the session's values are not written with it");
    let _ = std::fs::remove_dir_all(&dir);
}

/// A settings file in the home directory never reaches an app built the way tests build
/// it: with a file that sets every setting the shell reads to another value (the models
/// root included) and with the environment variables that used to configure the TUI, the
/// first frame is the same as with an empty home, and the file is not touched. The app is
/// built in a child process, because the home directory is the process's.
#[test]
fn a_hostile_settings_file_never_reaches_an_app_built_for_a_test() {
    const HOSTILE: &str = r#"{"schema": "tachibana/settings/v1", "values": {"display.theme": "silver", "display.depth": "none", "display.density": "compact", "display.glyphs": "ascii", "display.hints": false, "display.start_view": "last", "mouse.capture": false, "mouse.balloons": "off", "mouse.dwell_ms": 2000, "sampling.temperature": 1.5, "sampling.top_p": 0.5, "sampling.max_tokens": 8, "sampling.precision": "fp32", "tui.pace": true, "tui.heat": true, "memory.arena_limit_mb": 1, "memory.policy": "off", "arena.table": "all", "eval.builtin": false, "paths.models_root": "/nonexistent/hostile-models-root", "paths.reports": "/nonexistent/hostile-reports", "paths.flags": "/nonexistent/hostile-flags"}, "tui": {"last_view": "settings"}}"#;
    let base = scratch(std::env::temp_dir().join(format!("tachibana-hermetic-{}", std::process::id())));
    let _ = std::fs::remove_dir_all(&base);
    let exe = std::env::current_exe().unwrap();
    let home_of = |name: &str| base.join(name);
    let file_of = |name: &str| {
        let home = home_of(name);
        settings::user_path_from(&|var| match var {
            "XDG_CONFIG_HOME" => Some(home.join(".config").display().to_string()),
            "HOME" => Some(home.display().to_string()),
            _ => None,
        })
        .expect("a settings path under the temporary home")
    };
    let dump = |name: &str, file: Option<&str>, lures: bool| -> String {
        let home = home_of(name);
        std::fs::create_dir_all(home.join(".config")).unwrap();
        if let Some(text) = file {
            let path = file_of(name);
            std::fs::create_dir_all(path.parent().unwrap()).unwrap();
            std::fs::write(&path, text).unwrap();
        }
        let mut c = std::process::Command::new(&exe);
        c.args(["--exact", "tui::tests::chrome::first_frame_dump", "--ignored", "--nocapture", "--test-threads=1"]);
        c.env("HOME", &home).env("XDG_CONFIG_HOME", home.join(".config")).env_remove("APPDATA");
        for var in ["TACHIBANA_MOUSE", "NO_COLOR", "COLORTERM", "TACHIBANA_MEM_LIMIT_MB", "TACHIBANA_SETTINGS", "TACHIBANA_PROFILE"] {
            c.env_remove(var);
        }
        if lures {
            c.env("TACHIBANA_MOUSE", "0").env("NO_COLOR", "1").env("COLORTERM", "").env("TACHIBANA_MEM_LIMIT_MB", "1");
            c.env("TACHIBANA_SETTINGS", file_of(name)).env("TACHIBANA_PROFILE", "nobody");
        }
        let o = c.output().unwrap();
        let out = String::from_utf8_lossy(&o.stdout).into_owned();
        assert!(o.status.success(), "{name}: the child failed\n{out}\n{}", String::from_utf8_lossy(&o.stderr));
        let begin = out.find("FRAMES-BEGIN").unwrap_or_else(|| panic!("{name}: no frames\n{out}"));
        let end = out.find("FRAMES-END").unwrap();
        out[begin..end].to_string()
    };
    let clean = dump("clean", None, false);
    let hostile = dump("hostile", Some(HOSTILE), true);
    let corrupt = dump("corrupt", Some("{ nope"), true);
    assert!(clean.contains("theme tokyo-night depth True") && clean.contains("mouse true hints true density Auto balloons HoverAndKey"), "{clean}");
    assert!(clean == hostile, "a settings file reached a test app:\n--- no file\n{clean}\n--- hostile file\n{hostile}");
    assert_eq!(clean, corrupt, "a file that cannot be read reached a test app");
    // the files are as they were, and nothing else appeared beside them
    assert_eq!(std::fs::read_to_string(file_of("hostile")).unwrap(), HOSTILE);
    assert_eq!(std::fs::read_to_string(file_of("corrupt")).unwrap(), "{ nope");
    assert_eq!(std::fs::read_dir(file_of("hostile").parent().unwrap()).unwrap().count(), 1);
    assert!(!file_of("clean").exists() && !file_of("clean").parent().unwrap().exists(), "an app built for a test creates no settings directory");
    // the hostile file is a real one: loaded on purpose it does change the app, so the
    // comparison above would have seen it
    let st = Settings::load(&file_of("hostile"), None).unwrap();
    assert!(st.problems().is_empty(), "{:?}", st.problems());
    let mut a = app();
    a.use_settings(st);
    assert_eq!((a.theme.name(), a.depth, a.mouse_capture, a.hints_on, a.view, a.temperature, a.mem_limit), ("silver", Depth::None, false, false, View::Settings, 1.5, 1 << 20));
    assert_eq!(std::fs::read_to_string(file_of("hostile")).unwrap(), HOSTILE, "loading and applying writes nothing");
    let _ = std::fs::remove_dir_all(&base);
}

/// What the shell itself draws (the menu bar row, the tab rows, the start-up message, the
/// two popups that belong to no view, the helpers every view calls) holds only characters
/// one cell wide, is plain ASCII under the ASCII glyph set, carries no colour when
/// the depth is none, and shows its cursor row without colour.
#[test]
fn the_shell_draws_one_cell_glyphs_and_no_colour_alone() {
    use crate::tui::glyph;
    use ratatui::style::Color;
    let frame = |a: &mut App, w: u16, h: u16| {
        let mut t = Terminal::new(TestBackend::new(w, h)).unwrap();
        t.draw(|f| ui::draw(f, a)).unwrap();
        t.backend().buffer().clone()
    };
    let bad = |s: &str| s.chars().filter(|c| !glyph::one_cell(*c)).collect::<String>();
    let mut a = app();
    assert_eq!(bad(&a.status), "", "the start-up message: {}", a.status);
    assert_eq!((ui::opt(None, 2).as_str(), ui::piece("a\nb c", 5).as_str()), ("-", "a¶b·c"), "a missing value and a newline in one-line cells");
    for v in View::ALL {
        a.switch_view(v);
        a.status = "ok".into();
        for (w, h) in [(70u16, 18u16), (80, 24), (120, 36), (200, 50)] {
            for (set, depth) in [(glyph::GlyphSet::Full, Depth::True), (glyph::GlyphSet::Ascii, Depth::True), (glyph::GlyphSet::Full, Depth::None), (glyph::GlyphSet::Full, Depth::Indexed)] {
                a.glyphs = set;
                a.depth = depth;
                let buf = frame(&mut a, w, h);
                let top = a.layout.body.y;
                for y in 0..top {
                    for x in 0..w {
                        let c = &buf[(x, y)];
                        assert_eq!(bad(c.symbol()), "", "{v:?} {w}x{h} row {y}: {:?} is not one cell wide", c.symbol());
                        if set == glyph::GlyphSet::Ascii {
                            assert!(c.symbol().is_ascii(), "{v:?} {w}x{h} row {y}: {:?} under the ASCII glyph set", c.symbol());
                        }
                        if depth == Depth::None {
                            assert!(c.fg == Color::Reset && c.bg == Color::Reset, "{v:?} {w}x{h} ({x}, {y}): coloured although the depth is none");
                        }
                        if depth == Depth::Indexed {
                            assert!(matches!(c.fg, Color::Indexed(_)) && matches!(c.bg, Color::Indexed(_)), "{v:?} {w}x{h} ({x}, {y}): {:?} on {:?} in 256 colours", c.fg, c.bg);
                        }
                    }
                }
                // the message of the status row, and the row's own cells
                let y = h - 1;
                assert!((0..4).all(|x| glyph::one_cell(buf[(x, y)].symbol().chars().next().unwrap())));
                if depth == Depth::None {
                    assert!((0..w).all(|x| buf[(x, y)].fg == Color::Reset && buf[(x, y)].bg == Color::Reset), "{v:?} {w}x{h}: the status row is coloured");
                }
            }
        }
    }
    a.glyphs = glyph::GlyphSet::Full;
    a.depth = Depth::None;
    a.switch_view(View::Playground);
    // without colour the active tab is bold over a heavy rule, and the run button is reversed
    let buf = frame(&mut a, 120, 36);
    let tab = a.regions.borrow().find(&Hit::Tab(View::Playground)).unwrap();
    let idle = a.regions.borrow().find(&Hit::Tab(View::Arena)).unwrap();
    let bold = |r: Rect| (r.x..r.x + r.width).any(|x| buf[(x, r.y)].modifier.contains(ratatui::style::Modifier::BOLD));
    assert!(bold(tab) && !bold(idle), "the active tab is bold, the others are not");
    let run = a.regions.borrow().find(&Hit::RunStop).unwrap();
    assert!((run.x..run.x + run.width).all(|x| buf[(x, 0)].modifier.contains(ratatui::style::Modifier::REVERSED)), "the one filled control is reversed without colour");
    // the two popups: floating boxes, glyphs one cell wide, no colour, and the cursor row shows
    key(&mut a, KeyCode::Char(' '));
    let popup = |a: &mut App| -> Vec<(String, ratatui::style::Modifier)> {
        let buf = frame(a, 120, 36);
        let r = a.regions.borrow().hits.iter().rev().find(|(_, h)| matches!(h, Hit::OverlayBody(_))).map(|(r, _)| *r).expect("a popup is up");
        let mut v = Vec::new();
        for y in r.y..r.y + r.height {
            for x in r.x..r.x + r.width {
                let c = &buf[(x, y)];
                assert!(c.symbol().chars().all(glyph::one_cell), "{:?} in a popup", c.symbol());
                assert!(c.fg == Color::Reset && c.bg == Color::Reset, "a popup cell is coloured although the depth is none");
                v.push((c.symbol().to_string(), c.modifier));
            }
        }
        v
    };
    let first = popup(&mut a);
    assert!(first.iter().any(|(s, _)| s == "┌") && first.iter().filter(|(s, _)| s == "▸").count() == 1, "a box, with the caret on the cursor row");
    key(&mut a, KeyCode::Down);
    assert!(popup(&mut a) != first, "moving the cursor shows without colour");
    key(&mut a, KeyCode::Down);
    key(&mut a, KeyCode::Down);
    key(&mut a, KeyCode::Enter);
    assert!(a.config_view.is_some());
    let config = popup(&mut a);
    assert!(config.iter().map(|(s, _)| s.as_str()).collect::<String>().contains("Config  "), "the config viewer has its title on its border");
}

/// How a view tells the shell about its panes (`Regions::pane`), with stand-in
/// declarations made after a frame as a rebuilt view will make them while it draws: `?`
/// with nothing more specific focused explains the pane, and a click on a part of the
/// pane that does nothing else gives it the focus.
#[test]
fn a_declared_pane_explains_itself_and_takes_the_focus_on_a_click() {
    let mut a = app();
    a.test_tips = true;
    a.test_strip = Some(Vec::new());
    let _ = screen(&mut a, W, H);
    let body = a.layout.body;
    // what the view itself recorded in its body is put aside: the stand-ins are the view
    let clear_body = |a: &mut App| {
        let mut reg = a.regions.borrow_mut();
        reg.hits.retain(|(r, _)| r.y < body.y || r.y >= body.y + body.height);
        reg.tips.retain(|(r, _)| r.y < body.y || r.y >= body.y + body.height);
        reg.panes.clear();
    };
    clear_body(&mut a);
    let pane = Rect { x: body.x + 40, y: body.y, width: 60, height: 6 };
    let title = Rect { x: pane.x + 2, y: pane.y, width: 6, height: 1 };
    {
        let mut reg = a.regions.borrow_mut();
        reg.pane(pane, Focus::Output);
        reg.tip(title, Tip::Text("The output of the last run.".into()));
    }
    // a click inside the pane, where nothing else is: the pane has the focus
    let (x, y) = (pane.x + pane.width / 2, pane.y + 3);
    assert!(a.hit_at(x, y).is_none(), "nothing clickable there");
    assert_eq!(a.focus, Focus::Normal);
    mouse(&mut a, MouseEventKind::Down(MouseButton::Left), x, y);
    assert_eq!(a.focus, Focus::Output);
    // a click outside every pane changes nothing
    a.focus = Focus::Normal;
    mouse(&mut a, MouseEventKind::Down(MouseButton::Left), body.x + 2, body.y + 10);
    assert_eq!(a.focus, Focus::Normal);
    // ? explains the focused pane: the first tip recorded inside it, pointing at it
    a.focus = Focus::Output;
    key(&mut a, KeyCode::Char('?'));
    assert_eq!(a.balloon, Some((Tip::Text("The output of the last run.".into()), title)));
    // the cursor row of a list is more specific than its pane
    key(&mut a, KeyCode::Esc);
    a.focus = Focus::Normal;
    let _ = screen(&mut a, W, H);
    clear_body(&mut a);
    let list = Rect { x: body.x, y: body.y, width: 30, height: 8 };
    let row = Rect { x: body.x + 1, y: body.y + 2, width: 28, height: 1 };
    {
        let mut reg = a.regions.borrow_mut();
        reg.pane(list, Focus::Normal);
        reg.tip(Rect { height: 1, ..list }, Tip::Text("the list".into()));
        reg.hit(row, Hit::Model(a.sel));
        reg.tip(row, Tip::Text("this model".into()));
    }
    key(&mut a, KeyCode::Char('?'));
    assert_eq!(a.balloon, Some((Tip::Text("this model".into()), row)));
}

/// Prints the first frame of an app built the way tests build it, at three sizes, between
/// two marker lines. Not a test by itself: `a_hostile_settings_file_never_reaches_an_app_built_for_a_test`
/// runs it in a child process under a home directory of its own.
#[test]
#[ignore = "a helper: run by the hermetic test in a child process"]
fn first_frame_dump() {
    let mut a = app();
    println!("FRAMES-BEGIN");
    for (w, h) in [(70, 18), (80, 24), (120, 36), (200, 50)] {
        println!("{w}x{h} theme {} depth {:?}", a.theme.name(), a.depth);
        print!("{}", screen(&mut a, w, h));
    }
    println!("mouse {} hints {} density {:?} balloons {:?} dwell {:?} root {}", a.mouse_capture, a.hints_on, a.density, a.balloons, a.dwell, a.root.display());
    println!("FRAMES-END");
}

/// Each view shows its own message on the status line, or none: what one view said does not
/// stay on screen in the next, a view that comes back shows what it said last, and work
/// that goes on behind another view (the eval suite, a job of the lab) says what it has to
/// say where it belongs.
#[test]
fn each_view_shows_its_own_status_message_or_none() {
    let mut a = app();
    // a report directory of its own: this test runs the suite, as one other test does
    a.report_dir = lab_tmp("status");
    let last = |a: &mut App| screen(a, 120, 36).lines().last().unwrap().to_string();
    let first = a.status.clone();
    assert!(first.contains("models under") && last(&mut a).contains("models under"), "{first}");
    // the chat says what it holds when it opens; the eval view and the settings tab say
    // nothing, and the chat's words are not theirs
    key(&mut a, KeyCode::Char('3'));
    let chat = a.status.clone();
    assert!(chat.starts_with("chat: Enter sends") && last(&mut a).contains("chat: Enter sends"), "{chat}");
    for (v, digit) in [(View::Eval, '4'), (View::Settings, '6')] {
        a.switch_view(View::Chat);
        // from key mode: in the message box a digit is a character
        a.focus = Focus::Normal;
        key(&mut a, KeyCode::Char(digit));
        assert_eq!(a.view, v);
        assert_eq!(a.status, "", "{v:?} has said nothing yet");
        let row = last(&mut a);
        assert!(!row.contains("chat:") && !row.contains("models under"), "{v:?}: {row:?}");
    }
    key(&mut a, KeyCode::Char('5'));
    assert!(a.status.starts_with("lab: ") && !last(&mut a).contains("chat:"), "{}", a.status);
    // each comes back with its own
    a.switch_view(View::Chat);
    assert_eq!(a.status, chat);
    a.switch_view(View::Playground);
    assert_eq!(a.status, first);
    a.switch_view(View::Eval);
    key(&mut a, KeyCode::Char('o'));
    let sorted = a.status.clone();
    assert!(sorted.starts_with("eval table sorted by model"), "the column as its header names it: {sorted}");
    a.switch_view(View::Lab);
    assert!(a.status.starts_with("lab: "));
    a.switch_view(View::Eval);
    assert_eq!(a.status, sorted);
    // Esc goes back to the playground, with the playground's message
    key(&mut a, KeyCode::Esc);
    assert_eq!((a.view, a.status.as_str()), (View::Playground, first.as_str()));
    // the lab's news while another view is in front waits for the lab
    a.with_status_of(View::Lab, |a| a.status = "generate: done".into());
    assert_eq!(a.status, first);
    a.switch_view(View::Lab);
    assert_eq!(a.status, "generate: done");
    // the eval suite goes on behind another view: its report is announced in the eval view
    a.switch_view(View::Eval);
    key(&mut a, KeyCode::Enter);
    assert!(a.eval.running, "{:?}", a.eval.error);
    a.switch_view(View::Lab);
    assert!(a.eval.running, "the suite keeps running behind the lab");
    wait(&mut a);
    assert!(a.eval.error.is_none() && a.eval.report.is_some(), "{:?}", a.eval.error);
    assert_eq!(a.status, "generate: done", "the lab keeps its own message");
    assert!(!last(&mut a).contains("eval report"));
    a.switch_view(View::Eval);
    assert!(a.status.starts_with("eval report written: "), "{}", a.status);
    let _ = std::fs::remove_dir_all(&a.report_dir);
}

/// A click on a row gives its pane the keyboard: a model row the model list, in the
/// playground and in the arena.
#[test]
fn a_click_on_a_model_row_gives_the_list_the_focus() {
    for v in [View::Playground, View::Arena] {
        let (_probe, mut a) = lab_app(64 * GIB);
        a.switch_view(v);
        // the playground opens on its model list, the arena on its panes
        if a.focus == Focus::Normal {
            key(&mut a, KeyCode::Tab);
        }
        assert_eq!(a.focus, Focus::Output, "{v:?}");
        let other = (0..a.entries.len()).find(|i| *i != a.sel).expect("the hermetic root has two models");
        click(&mut a, &Hit::Model(other));
        assert_eq!((a.sel, a.focus), (other, Focus::Normal), "{v:?}");
        // and the title of the list has the caret again
        let text = screen(&mut a, 120, 36);
        assert!(text.contains(" ▸ Models  "), "{v:?}:\n{text}");
    }
}

/// The three side columns that are popups below 100 columns have a menu entry each: the
/// arena's model list, the chat's State panel, the lab's operations. The entry gives the
/// pane the keyboard at any width.
#[test]
fn the_side_columns_have_a_menu_entry_that_gives_them_the_keyboard() {
    use crate::tui::menu::OWN_MENU;
    for (v, id, label, pane) in [(View::Arena, "arena.models", "Model list", Focus::Normal), (View::Chat, "chat.state", "State panel", Focus::Side), (View::Lab, "lab.ops", "Operations", Focus::Normal)] {
        for (w, h) in [(80u16, 24u16), (120, 36)] {
            let (_probe, mut a) = lab_app(64 * GIB);
            a.switch_view(v);
            let _ = screen(&mut a, w, h);
            // from another pane of the view
            a.focus = match v {
                View::Arena => Focus::Output,
                View::Chat => Focus::Prompt,
                _ => Focus::LabForm,
            };
            let _ = screen(&mut a, w, h);
            let entry = a.menu_entries(OWN_MENU).into_iter().find(|e| e.id == id).unwrap_or_else(|| panic!("{v:?}: no entry {id}"));
            assert!(entry.enabled && entry.label == label, "{v:?}: {}", entry.label);
            let act = a.row_act(a.action(id).unwrap(), 1).unwrap();
            a.act(act);
            assert_eq!(a.focus, pane, "{v:?} at {w}x{h}");
            let text = screen(&mut a, w, h);
            let title = match v {
                View::Arena => "Models  ",
                View::Chat => "State",
                _ => "Operations  ",
            };
            assert!(text.contains(title), "{v:?} at {w}x{h}: the pane is on screen\n{text}");
        }
    }
}

/// A saved number the control shows rounded (a temperature of 0.75 as `0.8`) is not a change
/// of the session: nothing becomes a session value until a key steps the control.
#[test]
fn a_saved_value_between_two_steps_is_no_session_value() {
    use tachibana::settings::{key as k, Source};
    let mut a = app();
    let mut st = a.ctx.settings();
    st.set(k::TEMPERATURE, serde_json::json!(0.75)).unwrap();
    st.set(k::TOP_P, serde_json::json!(0.93)).unwrap();
    a.use_settings(st);
    key(&mut a, KeyCode::Down);
    key(&mut a, KeyCode::Up);
    assert_eq!((a.ctx.settings().source(k::TEMPERATURE), a.ctx.settings().source(k::TOP_P)), (Source::Saved, Source::Saved));
    assert_eq!(a.ctx.settings().get(k::TEMPERATURE), serde_json::json!(0.75));
    key(&mut a, KeyCode::Char('t'));
    assert_eq!(a.ctx.settings().source(k::TEMPERATURE), Source::Session, "a key steps it: now it is the session's");
}
