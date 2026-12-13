//! Arena: slots, panes, the token table and the summary, pacing per slot, the winner pick,
//! and the view's frame at every size: both slots at 80 columns, the slot bar only while
//! panes are hidden, the model list as a popup below 100 columns.

use super::support::*;
use crate::tui::arena::{areas, slot_label};
use crate::tui::glyph;
use crate::tui::theme::Depth;
use ratatui::buffer::Buffer;
use ratatui::layout::Rect;
use ratatui::style::{Color, Modifier};

/// The six sizes the view is held to.
const SIZES: [(u16, u16); 6] = [(70, 18), (80, 24), (100, 30), (120, 36), (160, 40), (200, 50)];

/// The prompt of the design's frames, which the design counts as 87 characters on two rows.
const PROMPT: &str = "The Wired is not merely a network of computers; it is a second layer of reality where";

fn frame(a: &mut App, w: u16, h: u16) -> Buffer {
    let mut t = Terminal::new(TestBackend::new(w, h)).unwrap();
    t.draw(|f| ui::draw(f, a)).unwrap();
    t.backend().buffer().clone()
}

/// What a rectangle of a frame shows, row by row.
fn text_in(buf: &Buffer, r: Rect) -> String {
    let mut s = String::new();
    for y in r.y..r.bottom() {
        for x in r.x..r.right() {
            s.push_str(buf[(x, y)].symbol());
        }
        if y + 1 < r.bottom() {
            s.push('\n');
        }
    }
    s
}

/// The text under the last region recorded for `want` in a frame of this size.
fn under(a: &mut App, w: u16, h: u16, want: &Hit) -> String {
    let buf = frame(a, w, h);
    let r = a.regions.borrow().find(want).unwrap_or_else(|| panic!("{w}x{h}: no region for {want:?}"));
    text_in(&buf, r)
}

/// The arena on the hermetic root: two slots (a dense model and a MoE), nothing run.
fn arena_app() -> App {
    let (_probe, mut a) = lab_app(64 * GIB);
    a.switch_view(View::Arena);
    assert_eq!((a.view, a.arena.len()), (View::Arena, 2));
    a.input.set(PROMPT);
    a
}

/// Output in the first `n` panes as a run leaves it, without a model: 32 tokens each, the
/// same for ten tokens and then different from pane to pane, log-probs on every heat step.
fn fake_run(a: &mut App, n: usize) {
    while a.panes.len() < n {
        a.panes.push(Pane::empty());
    }
    let words = [" computers", ";", " it", " is", " a", " second", " layer", " of", " reality", " where", " people", " are", " required", " to", " share", " their", " own", " secrets", " and", " experience", " the", " same", " things", " they", " are", " capable", " of", " doing", ".", "\n", "The", " Wired"];
    for i in 0..n {
        let p = &mut a.panes[i];
        *p = Pane::empty();
        p.active = true;
        p.title = format!("{} · fixture", slot_label(i));
        p.sub = "N64-QAT".into();
        p.prefix = vec![("The Wired is not merely a network of".into(), false)];
        p.done = Some(StopReason::MaxTokens);
        p.mac_tps = 903.0 - i as f64 * 69.0;
        p.n64_tps = Some(42.1);
        p.prime = Some((9, 0.009, 0));
        for (t, w) in words.iter().enumerate() {
            let id = if t < 10 { t as u32 } else { (t * (i + 2)) as u32 };
            let stat = TokenStat { id, logprob: -((t % 7) as f32) * 0.9 - 0.05 * i as f32, entropy: 1.5 + (t % 5) as f32, rank: 0 };
            p.toks.push(Tok { text: w.to_string(), stat, special: false, marker: false });
        }
    }
    a.arena_run = n;
    // no run of the core stands behind this output: its comparison is figured here
    a.arena_ui.test_compare = Some(fake_compare);
}

#[test]
fn arena_runs_two_sides_in_lockstep() {
    let mut a = app();
    a.max_tokens = 48;
    key(&mut a, KeyCode::Char('2'));
    assert_eq!(a.view, View::Arena);
    let plan = a.arena_plan().expect("a runnable model");
    if a.entries.iter().filter(|e| e.runnable()).count() >= 2 {
        assert_ne!(plan[0]["model_id"], plan[1]["model_id"]);
    }
    key(&mut a, KeyCode::Enter);
    wait(&mut a);
    assert!(a.panes[0].gen_count() > 0 && a.panes[1].gen_count() > 0);
    assert!(a.panes.iter().all(|p| p.done.is_some()));
    let text = screen(&mut a, 150, 46);
    println!("{text}");
    assert!(text.contains("same token ") && !text.contains("Run the arena to compare the slots token by token."), "the pair table has the run's rows");
    // Ctrl-L blanks the panes and has the core forget the run they showed: the table has
    // nothing to compare
    ctrl(&mut a, 'l');
    assert!(a.panes.iter().all(|p| !p.active) && a.arena_ui.run.is_none());
    let text = screen(&mut a, 150, 46);
    assert!(text.contains("Run the arena to compare the slots token by token.") && !text.contains("same token "), "{text}");

    // the same MoE in both slots becomes k=2 vs k=4
    if let Some(moe) = a.entries.iter().find(|e| e.runnable() && e.is_moe()).map(|e| e.id.clone()) {
        a.arena = vec![arena::Slot::auto(&moe), arena::Slot::auto(&moe)];
        let plan = a.arena_plan().unwrap();
        assert_eq!((plan[0]["variant"]["top_k"].as_u64(), plan[1]["variant"]["top_k"].as_u64()), (Some(2), Some(4)));
        key(&mut a, KeyCode::Enter);
        wait(&mut a);
        assert!(a.panes[0].sub.contains("k=2") && a.panes[1].sub.contains("k=4"));
    }
}

#[test]
fn mouse_arena_panes_scroll_independently_and_slots_are_clickable() {
    let mut a = app();
    key(&mut a, KeyCode::Char('2'));
    assert_eq!(a.view, View::Arena);
    fill_pane(&mut a, 0);
    fill_pane(&mut a, 1);
    let (x, y) = scroll_cell(&mut a, |s| matches!(s, Scroll::Pane(0, _)));
    wheel(&mut a, x, y, true);
    assert_eq!((a.panes[0].scroll_back, a.panes[1].scroll_back), (3, 0), "only the pane under the pointer scrolls");
    let (x, y) = scroll_cell(&mut a, |s| matches!(s, Scroll::Pane(1, _)));
    wheel(&mut a, x, y, true);
    wheel(&mut a, x, y, true);
    assert_eq!((a.panes[0].scroll_back, a.panes[1].scroll_back), (3, 6));
    // scrolling back down ends at the tail and never goes past it
    for _ in 0..5 {
        wheel(&mut a, x, y, false);
    }
    assert_eq!(a.panes[1].scroll_back, 0);
    // Home / End on the keyboard: top of the output, then the latest again
    key(&mut a, KeyCode::Home);
    assert!(a.panes[0].scroll_back > 100 && a.panes[0].scroll_back == a.pane_max(0).unwrap());
    key(&mut a, KeyCode::End);
    assert_eq!((a.panes[0].scroll_back, a.panes[1].scroll_back), (0, 0));

    // a pane's first row is its slot: a click on it focuses the slot
    click(&mut a, &Hit::Slot { slot: 1, part: SlotPart::Focus });
    assert_eq!(a.arena_focus, 1);
    click(&mut a, &Hit::Slot { slot: 0, part: SlotPart::Focus });
    assert_eq!(a.arena_focus, 0);
    // a model picked in the list goes to slot A or B with `a` / `b`
    if a.entries.iter().filter(|e| e.runnable()).count() >= 2 {
        let ids: Vec<(usize, String)> = a.entries.iter().enumerate().filter(|(_, e)| e.runnable()).map(|(i, e)| (i, e.id.clone())).collect();
        let (m0, id0) = ids[0].clone();
        let (m1, id1) = ids[1].clone();
        click(&mut a, &Hit::Model(m1));
        key(&mut a, KeyCode::Char('a'));
        click(&mut a, &Hit::Model(m0));
        key(&mut a, KeyCode::Char('b'));
        assert_eq!(a.arena.iter().map(|s| s.model.clone()).collect::<Vec<_>>(), vec![id1, id0]);
    }
}

/// Five slots run on one prompt and seed; the summary has a row per slot and a 5x5
/// agreement matrix, and a model against itself with the same settings agrees fully.
#[test]
fn arena_five_slots_run_and_summarise() {
    let (_probe, mut a) = lab_app(64 * GIB);
    let ids = runnable_ids(&a);
    a.max_tokens = 24;
    a.mem_exit_ok = true;
    key(&mut a, KeyCode::Char('2'));
    let m = |i: usize| ids[i % ids.len()].clone();
    a.arena = vec![
        Slot { model: m(0), quant: Some(QuantMode::N64), k: None },
        Slot { model: m(0), quant: Some(QuantMode::N64), k: None },
        Slot { model: m(0), quant: Some(QuantMode::FP32), k: None },
        Slot::auto(&m(1)),
        Slot::auto(&m(2)),
    ];
    let plan = a.arena_plan().expect("plan");
    assert_eq!(plan.len(), 5);
    assert_eq!(plan[0]["variant"], plan[1]["variant"], "identical explicit settings stay identical");
    assert_eq!(a.run_label(), "Run all");
    key(&mut a, KeyCode::Enter);
    assert!(a.running());
    wait(&mut a);
    assert!(a.panes.len() >= 5);
    for (i, p) in a.panes[..5].iter().enumerate() {
        assert!(p.active && p.gen_count() > 0 && p.done.is_some(), "pane {i} has output");
        assert!(p.title.starts_with(&crate::tui::arena::slot_label(i)), "pane {i} title {}", p.title);
    }
    let s = a.arena_summary();
    assert_eq!(s.rows.len(), 5);
    assert!(s.agreement.len() == 5 && s.agreement.iter().all(|r| r.len() == 5), "5x5 agreement matrix");
    assert_eq!(s.agreement[0][1], Some(1.0), "the same model, settings and seed agree on every token");
    assert_eq!(s.rows[1].first_div, None);
    for i in 0..5 {
        assert_eq!(s.agreement[i][i], Some(1.0));
        assert!(s.rows[i].n > 0 && s.rows[i].ppl.is_finite() && s.rows[i].mac_tps > 0.0);
        for j in 0..5 {
            assert_eq!(s.agreement[i][j], s.agreement[j][i]);
        }
    }
    // more than two slots: the table opens on the summary of all slots
    assert!(a.arena_nway_shown());
    let text = screen(&mut a, W, H);
    assert!(text.contains("all slots") && text.contains("% same token as the slot of the column") && text.contains("differs at"), "{text}");
    // a row per slot, and the two slots that ran the same thing agree on every token
    let buf = frame(&mut a, W, H);
    let table = a.regions.borrow().pane_of(Focus::Table).expect("the token table is a pane");
    let rows: Vec<String> = text_in(&buf, table).lines().map(|l| l.trim().to_string()).collect();
    for i in 0..5 {
        assert!(rows.iter().any(|l| l.starts_with(&format!("{}  ", slot_label(i))) && l.contains('%')), "a row for slot {}\n{text}", slot_label(i));
    }
    assert!(rows.iter().any(|l| l.starts_with("B  ") && l.contains("100% 100%")), "A and B agree\n{text}");
    assert!(rows.iter().any(|l| l.starts_with("C  ") && l.contains("FP32")), "a row says what its slot ran\n{text}");
    println!("{text}");
    // every slot has a pane on screen (a 3x2 grid here) and the pair view takes any pair
    assert_eq!(count_hits(&mut a, |h| matches!(h, Hit::Pane(_))), 5);
    click(&mut a, &Hit::ArenaTab(false));
    assert!(!a.arena_nway_shown());
    a.arena_ref = 1;
    a.arena_focus = 3;
    assert_eq!(a.arena_pair(), (1, 3));
    assert!(screen(&mut a, W, H).contains("pair B/D"));
    assert_eq!(under(&mut a, W, H, &Hit::ArenaTab(false)), "pair B/D");
    key(&mut a, KeyCode::Char('y'));
    assert!(a.arena_nway_shown());
}

#[test]
fn arena_slots_add_remove_reorder_zoom_by_key_and_mouse() {
    let mut a = app();
    let ids = runnable_ids(&a);
    key(&mut a, KeyCode::Char('2'));
    assert_eq!(a.arena.len(), 2);
    let model = |a: &App, i: usize| a.arena[i].model.clone();
    // keys: + adds the highlighted model, , . move the focus, < > reorder, - removes
    a.sel = a.entries.iter().position(|e| e.id == ids[ids.len() - 1]).unwrap();
    key(&mut a, KeyCode::Char('+'));
    assert_eq!((a.arena.len(), a.arena_focus), (3, 2));
    assert_eq!(model(&a, 2), ids[ids.len() - 1]);
    key(&mut a, KeyCode::Char('<'));
    assert_eq!((model(&a, 1), a.arena_focus), (ids[ids.len() - 1].clone(), 1), "the slot moved left and the focus followed");
    key(&mut a, KeyCode::Char('>'));
    assert_eq!((model(&a, 2), a.arena_focus), (ids[ids.len() - 1].clone(), 2));
    key(&mut a, KeyCode::Char(','));
    assert_eq!(a.arena_focus, 1);
    key(&mut a, KeyCode::Char('.'));
    key(&mut a, KeyCode::Char('.'));
    assert_eq!(a.arena_focus, 0, "the focus wraps");
    key(&mut a, KeyCode::Char('Q'));
    assert_eq!(a.arena[0].quant, Some(QuantMode::FP32));
    key(&mut a, KeyCode::Char('Q'));
    key(&mut a, KeyCode::Char('Q'));
    assert_eq!(a.arena[0].quant, None, "quant cycles auto -> FP32 -> N64-QAT -> auto");
    key(&mut a, KeyCode::Char('-'));
    assert_eq!(a.arena.len(), 2);
    // zoom: one pane on screen, then all again
    assert_eq!(count_hits(&mut a, |h| matches!(h, Hit::Pane(_))), 2);
    key(&mut a, KeyCode::Char('Z'));
    assert!(a.arena_zoom);
    assert_eq!(count_hits(&mut a, |h| matches!(h, Hit::Pane(_))), 1);
    key(&mut a, KeyCode::Char('Z'));
    assert_eq!(count_hits(&mut a, |h| matches!(h, Hit::Pane(_))), 2);

    // mouse: the + of the slot bar (there while a pane is zoomed) and the model actions
    // add; a pane's first row and foot focus, cycle, move and remove its slot
    a.sel = a.entries.iter().position(|e| e.id == ids[0]).unwrap();
    assert!(!has(&mut a, &Hit::SlotAdd), "every pane is on screen: no slot bar");
    key(&mut a, KeyCode::Char('Z'));
    click(&mut a, &Hit::SlotAdd);
    assert_eq!((a.arena.len(), model(&a, 2)), (3, ids[0].clone()));
    key(&mut a, KeyCode::Char('Z'));
    assert!(!a.arena_zoom);
    let row = a.entries.iter().position(|e| e.id == ids[ids.len() - 1]).unwrap();
    right_click(&mut a, &Hit::Model(row));
    assert!(screen(&mut a, W, H).contains("Add to arena"));
    click(&mut a, &Hit::CtxItem(1));
    assert_eq!((a.arena.len(), model(&a, 3)), (4, ids[ids.len() - 1].clone()));
    click(&mut a, &Hit::Slot { slot: 1, part: SlotPart::Focus });
    assert_eq!(a.arena_focus, 1);
    let before = model(&a, 1);
    click(&mut a, &Hit::Slot { slot: 1, part: SlotPart::Right });
    assert_eq!((model(&a, 2), a.arena_focus), (before.clone(), 2), "the arrow of a pane's foot moves the slot");
    click(&mut a, &Hit::Slot { slot: 2, part: SlotPart::Left });
    assert_eq!((model(&a, 1), a.arena_focus), (before, 1));
    click(&mut a, &Hit::Slot { slot: 1, part: SlotPart::Quant });
    assert_eq!(a.arena[1].quant, Some(QuantMode::FP32));
    right_click(&mut a, &Hit::Slot { slot: 1, part: SlotPart::Quant });
    assert_eq!(a.arena[1].quant, None, "right click cycles back");
    click(&mut a, &Hit::Slot { slot: 3, part: SlotPart::Remove });
    assert_eq!(a.arena.len(), 3);
    // a click on a pane focuses its slot; a double click zooms it
    click(&mut a, &Hit::Pane(2));
    assert_eq!((a.arena_focus, a.arena_zoom), (2, false));
    click(&mut a, &Hit::Pane(2));
    assert!(a.arena_zoom, "double click zooms");
    a.arena_zoom = false;
    // the wheel still scrolls the pane under the pointer, whatever the count
    fill_pane(&mut a, 0);
    a.panes.push(Pane::empty());
    fill_pane(&mut a, 2);
    let (x, y) = scroll_cell(&mut a, |s| matches!(s, Scroll::Pane(2, _)));
    wheel(&mut a, x, y, true);
    assert_eq!((a.panes[0].scroll_back, a.panes[2].scroll_back), (0, 3));
    // more slots than fit page by the focus
    for _ in 0..20 {
        key(&mut a, KeyCode::Char('+'));
    }
    assert_eq!(a.arena.len(), 23);
    let on_screen = count_hits(&mut a, |h| matches!(h, Hit::Pane(_)));
    assert!(on_screen >= 2 && on_screen < 23, "{on_screen} panes on one page");
    assert!(has(&mut a, &Hit::Pane(22)), "the page with the focused slot is shown");
    a.arena_focus = 0;
    assert!(has(&mut a, &Hit::Pane(0)) && !has(&mut a, &Hit::Pane(22)));
    // the arena keeps one slot at least
    a.arena.truncate(1);
    a.arena_focus = 0;
    key(&mut a, KeyCode::Char('-'));
    assert_eq!(a.arena.len(), 1);
}

/// The N64-paced reveal runs per slot, at each slot's own speed, for any number of slots,
/// and the screen keeps animating after the worker is done until every pane has caught up.
#[test]
fn arena_paces_every_slot_at_its_own_n64_speed() {
    let mut a = app();
    let ids = runnable_ids(&a);
    a.max_tokens = 12;
    a.mem_exit_ok = true;
    a.n64_pace = true;
    key(&mut a, KeyCode::Char('2'));
    a.arena = (0..3).map(|i| Slot::auto(&ids[i % ids.len()])).collect();
    key(&mut a, KeyCode::Enter);
    assert!(a.running());
    let t0 = Instant::now();
    let mut done_at: [Option<f64>; 3] = [None; 3];
    let mut frames = 0;
    while a.busy() {
        a.drain();
        a.tick();
        if a.needs_draw() {
            frames += 1;
            let _ = screen(&mut a, W, H);
        }
        for i in 0..3 {
            if done_at[i].is_none() && a.panes[i].done.is_some() {
                done_at[i] = Some(t0.elapsed().as_secs_f64());
            }
        }
        std::thread::sleep(Duration::from_millis(2));
        assert!(t0.elapsed() < Duration::from_secs(120), "the paced reveal did not finish");
    }
    assert!(frames > 10, "{frames} frames while the run was shown");
    for i in 0..3 {
        let p = &a.panes[i];
        assert!(p.active && p.gen_count() > 0 && p.queued == 0, "pane {i} fully revealed");
        let tps = p.n64_tps.expect("measured N64 speed");
        let floor = (p.gen_count() as f64 - 1.0) / tps * 0.6;
        let took = done_at[i].unwrap_or_else(|| t0.elapsed().as_secs_f64());
        assert!(took >= floor, "pane {i}: {} tokens at {tps} tok/s shown in {took:.3}s (< {floor:.3}s)", p.gen_count());
    }
    assert!(!a.needs_draw(), "idle once every pane has caught up");
}

#[test]
fn arena_winner_pick_writes_one_preference_per_loser() {
    let (_probe, mut a) = lab_app(64 * GIB);
    assert_ledger_is_temp(&a);
    let ids = runnable_ids(&a);
    a.max_tokens = 12;
    a.mem_exit_ok = true;
    key(&mut a, KeyCode::Char('2'));
    key(&mut a, KeyCode::Char('w'));
    assert!(!a.flag.dir.exists(), "no run, no winner: {}", a.status);
    let m = |i: usize| ids[i % ids.len()].clone();
    a.arena = vec![Slot { model: m(0), quant: Some(QuantMode::N64), k: None }, Slot { model: m(0), quant: Some(QuantMode::FP32), k: None }, Slot::auto(&m(1))];
    key(&mut a, KeyCode::Enter);
    wait(&mut a);
    // the focused slot wins by key
    a.arena_focus = 1;
    key(&mut a, KeyCode::Char('w'));
    let recs = flags(&a);
    assert_eq!(recs.len(), 1, "{}", a.status);
    let ar = recs[0].arena.as_ref().expect("an arena record");
    assert_eq!((recs[0].kind.as_str(), ar.winner, ar.slots.len()), ("arena", 1, 3));
    assert_eq!(ar.preferences.iter().map(|p| (p.chosen, p.rejected)).collect::<Vec<_>>(), vec![(1, 0), (1, 2)], "one preference per loser");
    for (i, s) in ar.slots.iter().enumerate() {
        assert_eq!((s.seed, s.prompt.as_str(), s.max_new), (a.seed, a.input.text.as_str(), 12), "slot {i}");
        assert!(!s.tokens.is_empty() && s.reward.is_some() && s.model.weights_sha256.is_some(), "slot {i}");
    }
    assert_eq!((ar.slots[0].quant.as_str(), ar.slots[1].quant.as_str()), ("N64-QAT", "FP32"));
    assert_eq!(ar.slots[2].model.id, m(1));
    // the mark is the button on every pane and says which one won, in words and a glyph
    assert_eq!(under(&mut a, W, H, &Hit::ArenaWin(1)), "◆ winner");
    assert_eq!(under(&mut a, W, H, &Hit::ArenaWin(0)), "winner");
    assert_eq!(under(&mut a, W, H, &Hit::ArenaWin(2)), "winner");
    assert!(!screen(&mut a, W, H).contains("[win]"));
    // by the marker on another pane, and by F5 on the focused one
    click(&mut a, &Hit::ArenaWin(2));
    fkey(&mut a, 5);
    let recs = flags(&a);
    assert_eq!(recs.iter().map(|r| r.arena.as_ref().unwrap().winner).collect::<Vec<_>>(), vec![1, 2, 2]);
    assert_eq!(recs[1].arena.as_ref().unwrap().preferences.len(), 2);
    // exported: a pair for each loser whose output differs from the winner's
    let d = flag::export::derive(&recs[..1], None);
    let distinct = [0usize, 2].iter().filter(|&&i| ar.slots[i].output != ar.slots[1].output).map(|&i| ar.slots[i].output.clone()).collect::<std::collections::BTreeSet<_>>().len();
    assert_eq!(d.pairs.len(), distinct);
    assert!(d.pairs.iter().all(|p| p.source == "arena" && p.chosen.starts_with(&ar.slots[1].output)));
    let _ = std::fs::remove_dir_all(&a.flag.dir);
}

/// The view is whole at the six sizes, idle, after a run of two slots (the pair table) and
/// of five (the summary): its parts are inside the body and apart, both slots of two have a
/// pane at every size, every character is one cell wide, nothing is coloured without a
/// theme role, and the text under every region is what the region does.
#[test]
fn arena_is_whole_at_every_size() {
    type Scene = (&'static str, fn(&mut App));
    let scenes: [Scene; 4] = [
        ("idle", |_| {}),
        ("two slots ran", |a| fake_run(a, 2)),
        ("five slots ran", |a| {
            for _ in 0..3 {
                key(a, KeyCode::Char('+'));
            }
            fake_run(a, 5);
            a.panes[1].flagged = Some("winner");
        }),
        ("five slots, one zoomed", |a| {
            for _ in 0..3 {
                key(a, KeyCode::Char('+'));
            }
            fake_run(a, 5);
            a.arena_nway = Some(false);
            a.arena_zoom = true;
        }),
    ];
    for (name, set) in scenes {
        for (w, h) in SIZES {
            let at = format!("{name} at {w}x{h}");
            let mut a = arena_app();
            set(&mut a);
            let buf = frame(&mut a, w, h);
            let body = a.layout.body;
            let ar = areas(&a, body);
            let n = a.arena.len();

            // the parts: inside the body, none over another
            let mut parts: Vec<(&str, Rect)> = vec![("panes", ar.panes), ("table", ar.table), ("prompt", ar.prompt)];
            parts.extend(ar.models.map(|r| ("models", r)));
            parts.extend(ar.bar.map(|r| ("slot bar", r)));
            parts.extend(ar.run.map(|r| ("run settings", r)));
            for (what, r) in &parts {
                assert!(r.width > 0 && r.height > 0 && r.x >= body.x && r.right() <= body.right() && r.y >= body.y && r.bottom() <= body.bottom(), "{at}: {what} {r:?} is not inside the body {body:?}");
            }
            for (i, (wa, ra)) in parts.iter().enumerate() {
                for (wb, rb) in &parts[i + 1..] {
                    assert!(ra.intersection(*rb).area() == 0, "{at}: {wa} {ra:?} and {wb} {rb:?} overlap");
                }
            }
            assert_eq!(ar.models.is_some(), w >= 100, "{at}: the pick column is there from 100 columns");
            assert_eq!((ar.beside, ar.run.is_some()), (w >= 160, w >= 160), "{at}: the token table is beside the panes from 160 columns, the run settings under it");
            assert_eq!(ar.bar.is_some(), ar.last - ar.first < n, "{at}: the slot bar is there exactly while a pane is hidden");

            // what is the arena's own to draw: all of the body but the model list and the
            // prompt, which the playground's code draws in the rectangles the arena gives it
            let theirs: Vec<Rect> = parts.iter().filter(|(what, _)| matches!(*what, "models" | "prompt")).map(|(_, r)| *r).collect();
            let mine = |x: u16, y: u16| y >= body.y && y < body.bottom() && !theirs.iter().any(|r| x >= r.x && x < r.right() && y >= r.y && y < r.bottom());
            let own: Vec<(u16, u16)> = (body.y..body.bottom()).flat_map(|y| (body.x..body.right()).map(move |x| (x, y))).filter(|(x, y)| mine(*x, *y)).collect();
            for &(x, y) in &own {
                for c in buf[(x, y)].symbol().chars() {
                    assert!(glyph::one_cell(c), "{at}: {c:?} (U+{:04X}) at ({x}, {y}) is not one cell wide", c as u32);
                }
            }

            // regions: inside the frame, and each says what it does
            let regions: Vec<(Rect, Hit)> = a.regions.borrow().hits.clone();
            let mut panes = Vec::new();
            for (r, hit) in &regions {
                assert!(r.right() <= w && r.bottom() <= h, "{at}: {hit:?} {r:?} leaves the frame");
                if !mine(r.x, r.y) {
                    continue;
                }
                let text = text_in(&buf, *r);
                match hit {
                    Hit::Pane(i) => panes.push(*i),
                    Hit::Slot { slot, part: SlotPart::Focus } => assert!(text.contains(&slot_label(*slot)), "{at}: slot {slot}'s name is {text:?}"),
                    Hit::Slot { part: SlotPart::Quant, .. } => assert!(text == "FP32" || text == "N64-QAT", "{at}: a precision is {text:?}"),
                    Hit::Slot { part: SlotPart::K, .. } => assert!(text.starts_with("k="), "{at}: a top-k is {text:?}"),
                    Hit::Slot { part: SlotPart::Left, .. } => assert!(text.contains('◂'), "{at}: move left is {text:?}"),
                    Hit::Slot { part: SlotPart::Right, .. } => assert!(text.contains('▸'), "{at}: move right is {text:?}"),
                    Hit::Slot { part: SlotPart::Remove, .. } => assert!(text.contains('×'), "{at}: remove is {text:?}"),
                    Hit::ArenaWin(_) => assert!(text == "winner" || text == "◆ winner", "{at}: the winner mark is {text:?}"),
                    Hit::ArenaTab(false) => assert!(text.starts_with("pair ") && text.contains('/'), "{at}: the pair mode is {text:?}"),
                    Hit::ArenaTab(true) => assert_eq!(text, "all slots", "{at}"),
                    Hit::SlotAdd => assert_eq!(text, "+", "{at}"),
                    Hit::Strip(id) => {
                        // a row of the run settings: the action's name, its value, its keys
                        let row = a.action(id).unwrap_or_else(|| panic!("{at}: {id} is no action"));
                        let value = row.value.map(|v| v(&a)).unwrap_or_default();
                        assert!(text.trim_start().starts_with(row.label) && text.contains(crate::tui::keymap::seed_alone(&value)), "{at}: {id} is {text:?}");
                    }
                    Hit::Scrollbar { .. } => {}
                    other => panic!("{at}: {other:?} in the arena's own area"),
                }
            }
            panes.sort();
            assert_eq!(panes, (ar.first..ar.last).collect::<Vec<_>>(), "{at}: one pane per slot on screen");
            // every balloon of the arena's own has words: an action of the table, or computed text
            let tips: Vec<(Rect, Tip)> = a.regions.borrow().tips.clone();
            for (r, tip) in tips.iter().filter(|(r, _)| mine(r.x, r.y)) {
                assert!(a.tip_text(tip).is_some_and(|t| !t.text.is_empty()), "{at}: the tip {tip:?} at {r:?} has no words");
            }
            assert!(tips.iter().any(|(r, _)| mine(r.x, r.y)), "{at}: the view has balloons");
            if n == 2 {
                assert_eq!(panes, vec![0, 1], "{at}: both slots are on screen");
            }
            // each pane's first row is its slot: letter, model, variant
            for i in ar.first..ar.last {
                let r = regions.iter().rev().find(|(_, h)| *h == Hit::Pane(i)).unwrap().0;
                let title = text_in(&buf, Rect { height: 1, ..r });
                let precision = if title.contains("FP32") { "FP32" } else { "N64-QAT" };
                assert!(title.contains(&format!(" {}  ", slot_label(i))) && title.contains("Tiny") && title.contains(precision), "{at}: pane {i} starts with {title:?}");
            }
            // every sampling control is on screen: on the strip, or from 160 columns in the view
            if w >= 160 {
                for it in a.sampling_items() {
                    assert!(regions.iter().any(|(r, h)| *h == Hit::Strip(it.id) && mine(r.x, r.y)), "{at}: {} is not in the run settings", it.name);
                }
            }

            // no colour that is not a role of the theme: without colour no cell has one
            a.depth = Depth::None;
            let mono = frame(&mut a, w, h);
            for &(x, y) in &own {
                let c = &mono[(x, y)];
                assert!(c.fg == Color::Reset && c.bg == Color::Reset, "{at}: the cell at ({x}, {y}) ({:?}) is coloured although the depth is none", c.symbol());
            }
        }
    }
}

/// The numbers of the design's table for the arena ("What pays for it"): text rows of a
/// pane and rows of the token table at the three sizes, the seven columns of the pair
/// table whole at 80 columns, room for the 87 characters of the prompt on two rows, and
/// the "Token table height" setting.
#[test]
fn arena_rows_are_the_designs() {
    let rows = |a: &mut App, w: u16, h: u16| {
        let _ = frame(a, w, h);
        let reg = a.regions.borrow();
        let height = |want: &dyn Fn(&Scroll) -> bool| reg.scrolls.iter().rev().find(|(_, s)| want(s)).map(|(r, _)| r.height).unwrap_or(0);
        (height(&|s| matches!(s, Scroll::Pane(0, _))), height(&|s| matches!(s, Scroll::ArenaTable(_))))
    };
    let mut a = arena_app();
    fake_run(&mut a, 2);
    assert_eq!(rows(&mut a, 80, 24), (7, 4), "80x24: pane text rows, token table rows");
    assert_eq!(rows(&mut a, 120, 36), (12, 10), "120x36");
    // 200x50: the table is beside the panes and shows every one of the 32 tokens
    let (pane, table) = rows(&mut a, 200, 50);
    assert!(pane == 39 && table >= 32, "200x50: {pane} rows of text, {table} rows of table");
    assert!(screen(&mut a, 200, 50).contains("rows 0 to 31 of 32"));
    // 7 of 7 columns at 80: the header row names them all, and no row is cut
    let buf = frame(&mut a, 80, 24);
    let table = a.regions.borrow().pane_of(Focus::Table).expect("the token table is a pane");
    let head = text_in(&buf, Rect { y: table.y + 1, height: 1, ..table });
    let cols: Vec<&str> = head.split('│').map(str::trim).collect();
    assert_eq!(cols, vec!["#  A token         log-p       H", "B token         log-p       H", "B - A"], "{head:?}");
    let last = text_in(&buf, Rect { y: table.y + 5, height: 1, ..table });
    assert!(last.contains("31  ·Wired") && last.trim_end().ends_with("-0.05█"), "the last token's row is whole: {last:?}");
    assert!(text_in(&buf, Rect { y: table.bottom() - 1, height: 1, ..table }).contains("same token 10 of 32     first difference at #10     rows 28 to 31 of 32"));
    // the prompt: its header and two rows, wide enough for the 87 characters
    for (w, h) in [(80, 24), (120, 36)] {
        let _ = frame(&mut a, w, h);
        let ar = areas(&a, a.layout.body);
        assert_eq!(ar.prompt.height, 3, "{w}x{h}: a header and two rows");
        assert!(2 * (ar.prompt.width as usize - 3) >= 87 + 10, "{w}x{h}: 87 characters word-wrap into two rows of {}", ar.prompt.width - 3);
        // whoever draws the prompt draws it where the arena placed it
        let inputs: Vec<Rect> = a.regions.borrow().hits.iter().filter(|(_, hit)| matches!(hit, Hit::Input { which: InputBox::Prompt, .. })).map(|(r, _)| *r).collect();
        assert!(!inputs.is_empty(), "{w}x{h}: the prompt is on screen and can be clicked");
        for r in inputs {
            assert_eq!(r.intersection(ar.prompt), r, "{w}x{h}: the prompt's region {r:?} is inside {:?}", ar.prompt);
        }
    }
    // the setting is a wish: honoured where the panes keep seven rows, else down to four
    a.arena_table_rows = Some(6);
    assert_eq!(rows(&mut a, 120, 36).1, 6);
    a.arena_table_rows = Some(12);
    assert_eq!(rows(&mut a, 120, 36), (10, 12));
    assert_eq!(rows(&mut a, 80, 24), (7, 4));
    // from 160 columns the table is beside the panes, and at every width from there a
    // pane's foot says everything (the speed, the count, `winner`, the three marks) and no
    // token of the table is cut: the two panes stand one above the other until the work
    // column holds them abreast beside the whole table (from 198 columns), and the pick
    // column takes its wide form only where that still holds (from 219)
    a.arena_table_rows = None;
    for (w, h, cols, pick) in [(160, 40, 1, 37), (180, 45, 1, 37), (197, 50, 1, 37), (198, 50, 2, 37), (200, 50, 2, 37), (218, 50, 2, 37), (219, 50, 2, 58), (240, 60, 2, 58)] {
        let buf = frame(&mut a, w, h);
        let ar = areas(&a, a.layout.body);
        let panes: Vec<Rect> = (0..2).map(|i| a.regions.borrow().find(&Hit::Pane(i)).unwrap()).collect();
        assert!(ar.beside && ar.cols == cols, "{w}x{h}: {} columns of panes", ar.cols);
        assert_eq!(ar.models.map(|m| m.width - 2), Some(pick), "{w}x{h}: the pick column");
        assert_eq!(panes[0].width, panes[1].width, "{w}x{h}: two panes of one width");
        for p in &panes {
            let foot = text_in(&buf, Rect { y: p.bottom() - 1, height: 1, ..*p });
            assert!(p.width >= 39 && foot.contains("tok/s Mac") && foot.contains("32 tok") && foot.contains("winner") && foot.contains("◂ ▸") && foot.trim_end().ends_with('×'), "{w}x{h}: a pane {} wide, its foot {foot:?}", p.width);
        }
        let table = text_in(&buf, ar.table);
        assert!(table.contains("log-p       H") && !table.contains('…'), "{w}x{h}: seven columns and whole tokens\n{table}");
    }
    // 200x50, the size the design counts: 39 rows of text in a pane, 32 rows of the table
    // over a header rule and eight rows of run settings (the seed's toggle in the seed's row)
    assert_eq!(rows(&mut a, 200, 50), (39, 32));
    let ar = areas(&a, a.layout.body);
    assert_eq!(ar.run.map(|r| r.height), Some(9), "a header rule and eight settings");
    let run = text_in(&frame(&mut a, 200, 50), ar.run.unwrap());
    assert!(run.contains("Run settings") && run.contains("42 fixed") && !run.contains("Random seed every run"), "{run}");
    // a taller frame has the row to spare: the toggle gets its own, the seed its number
    let _ = frame(&mut a, 200, 60);
    let ar = areas(&a, a.layout.body);
    let run = text_in(&frame(&mut a, 200, 60), ar.run.unwrap());
    assert!(run.contains("Random seed every run") && !run.contains("42 fixed"), "{run}");
    // at the smallest size everything is still there
    let (pane, table) = rows(&mut a, 70, 18);
    assert!(pane >= 2 && table == 4, "70x18: {pane} rows of text, {table} rows of table");
}

/// The slot bar is there only while panes are hidden: zoomed, or more slots than the grid
/// holds. With every pane on screen the panes' first rows are the only place a slot is named.
#[test]
fn arena_slot_bar_only_when_panes_are_hidden() {
    let mut a = arena_app();
    for (w, h) in SIZES {
        let buf = frame(&mut a, w, h);
        let ar = areas(&a, a.layout.body);
        assert!(ar.bar.is_none() && a.regions.borrow().find(&Hit::SlotAdd).is_none(), "{w}x{h}: two slots, two panes, no bar");
        // the first row under the tab rule is the panes' own
        assert!(text_in(&buf, Rect { height: 1, ..ar.panes }).contains(" A  Tiny"), "{w}x{h}");
    }
    // zoomed: one pane, and the bar names every slot, the focused one in brackets
    a.arena_focus = 1;
    key(&mut a, KeyCode::Char('Z'));
    for (w, h) in SIZES {
        let buf = frame(&mut a, w, h);
        let ar = areas(&a, a.layout.body);
        let bar = ar.bar.unwrap_or_else(|| panic!("{w}x{h}: zoomed, so the bar is there"));
        let text = text_in(&buf, bar);
        assert!(text.trim_start().starts_with("A  [B]  +") && text.trim_end().ends_with("zoomed"), "{w}x{h}: {text:?}");
        assert_eq!((ar.first, ar.last), (1, 2));
    }
    // a letter of the bar focuses its slot, so the zoom follows
    click(&mut a, &Hit::Slot { slot: 0, part: SlotPart::Focus });
    assert_eq!(a.arena_focus, 0);
    assert!(has(&mut a, &Hit::Pane(0)) && !has(&mut a, &Hit::Pane(1)));
    key(&mut a, KeyCode::Char('Z'));
    assert!(!has(&mut a, &Hit::SlotAdd));
    // more slots than the grid holds: the bar again, with the page it shows
    for _ in 0..7 {
        key(&mut a, KeyCode::Char('+'));
    }
    assert_eq!((a.arena.len(), a.arena_focus), (9, 8));
    for (w, h) in SIZES {
        let buf = frame(&mut a, w, h);
        let ar = areas(&a, a.layout.body);
        let on_screen = ar.last - ar.first;
        if on_screen == 9 {
            assert!(ar.bar.is_none(), "{w}x{h}: all nine fit");
            continue;
        }
        let text = text_in(&buf, ar.bar.unwrap_or_else(|| panic!("{w}x{h}: {on_screen} of 9 panes, so the bar is there")));
        assert!(text.contains("[I]") && text.contains("  +") && text.contains("of 9"), "{w}x{h}: {text:?}");
        assert!((ar.first..ar.last).contains(&8), "{w}x{h}: the page holds the focused slot");
        assert_eq!(ar.last, 9, "{w}x{h}: the last page is a full one");
    }
}

/// Below 100 columns the arena has no pick column, which is what keeps both slots on
/// screen: the model list is a popup that comes up when the focus reaches it (Tab) or a
/// model is picked (↑ ↓), and goes with Esc, Enter, Tab or a click beside it.
#[test]
fn arena_model_list_is_a_popup_below_100_columns() {
    let (w, h) = (80, 24);
    let mut a = arena_app();
    a.test_strip = Some(Vec::new());
    let models = |a: &mut App| {
        let _ = frame(a, w, h);
        a.regions.borrow().hits.iter().any(|(_, hit)| matches!(hit, Hit::Model(_)))
    };
    let panes = |a: &mut App| {
        let _ = frame(a, w, h);
        let reg = a.regions.borrow();
        (reg.hit_at(4, a.layout.body.y + 2), reg.hit_at(w - 4, a.layout.body.y + 2))
    };
    // the view opens with both slots in sight and no list over them
    assert_eq!(a.focus, Focus::Output);
    assert!(!models(&mut a));
    assert_eq!(panes(&mut a), (Some(Hit::Pane(0)), Some(Hit::Pane(1))));
    // the keyboard is on the panes: the focused slot has the bold caret
    let buf = frame(&mut a, w, h);
    let title = a.regions.borrow().find(&Hit::Slot { slot: 0, part: SlotPart::Focus }).unwrap();
    assert_eq!(buf[(title.x, title.y)].symbol(), "▸");
    assert!(buf[(title.x, title.y)].modifier.contains(Modifier::BOLD));
    // Tab goes on from the panes, and round the ring to the model list: the popup
    key(&mut a, KeyCode::Tab);
    assert_eq!(a.focus, Focus::Table);
    assert!(!models(&mut a));
    key(&mut a, KeyCode::Tab);
    assert_eq!(a.focus, Focus::Prompt);
    assert!(!models(&mut a));
    key(&mut a, KeyCode::Tab);
    assert_eq!(a.focus, Focus::Normal);
    assert!(models(&mut a), "the focus came to the model list: it is up");
    assert!(screen(&mut a, w, h).contains("┌─ Models "));
    // its keys are the model list's: ↑ ↓ pick, + adds
    let sel = a.sel;
    key(&mut a, KeyCode::Down);
    assert_eq!(a.sel, sel + 1);
    assert!(models(&mut a));
    key(&mut a, KeyCode::Char('+'));
    assert_eq!(a.arena.len(), 3);
    key(&mut a, KeyCode::Char('-'));
    // Esc closes it and leaves the view where it is, the keyboard on the panes
    key(&mut a, KeyCode::Esc);
    assert_eq!((a.view, a.focus), (View::Arena, Focus::Output));
    assert!(!models(&mut a));
    assert_eq!(panes(&mut a), (Some(Hit::Pane(0)), Some(Hit::Pane(1))));
    // ↑ ↓ pick a model, so they bring the list up
    key(&mut a, KeyCode::Up);
    assert_eq!((a.sel, a.focus), (sel, Focus::Normal));
    assert!(models(&mut a));
    // a click beside it closes it and does nothing else
    let focus = a.arena_focus;
    let beside = (w - 4, a.layout.body.y + 2);
    mouse(&mut a, MouseEventKind::Down(MouseButton::Left), beside.0, beside.1);
    assert_eq!((a.focus, a.arena_focus, a.view), (Focus::Output, focus, View::Arena));
    assert!(!models(&mut a));
    // Shift-Tab from the panes reaches it too, and Tab leaves it
    key(&mut a, KeyCode::BackTab);
    assert_eq!(a.focus, Focus::Normal);
    assert!(models(&mut a));
    key(&mut a, KeyCode::Tab);
    assert_eq!(a.focus, Focus::Output);
    assert!(!models(&mut a));
    // leaving the view and coming back: closed again
    key(&mut a, KeyCode::BackTab);
    assert!(models(&mut a));
    key(&mut a, KeyCode::Char('1'));
    key(&mut a, KeyCode::Char('2'));
    assert!(!models(&mut a));
    // with controls on the strip the ring ends there, and Tab from the strip reaches the
    // list: the way in that never passes the arena's own keys
    a.test_strip = Some(stand_in_strip());
    for want in [Focus::Table, Focus::Prompt, Focus::Strip] {
        key(&mut a, KeyCode::Tab);
        assert_eq!(a.focus, want);
        assert!(!models(&mut a), "{want:?}: no list yet");
    }
    key(&mut a, KeyCode::Tab);
    assert_eq!(a.focus, Focus::Normal);
    assert!(models(&mut a), "Tab from the strip came to the model list: it is up");
    a.test_strip = Some(Vec::new());
    // Enter runs every slot and closes the list: the keyboard is on the panes
    a.max_tokens = 8;
    key(&mut a, KeyCode::Enter);
    assert!(a.running() && a.mem_warn.is_none(), "{}", a.status);
    assert_eq!(a.focus, Focus::Output);
    assert!(!models(&mut a));
    wait(&mut a);
    assert!(a.panes[..2].iter().all(|p| p.gen_count() > 0));
    // a run started with the mouse while the list is up closes it too
    key(&mut a, KeyCode::Down);
    assert!(models(&mut a));
    let run = a.regions.borrow().find(&Hit::RunStop).expect("the run button");
    mouse(&mut a, MouseEventKind::Down(MouseButton::Left), run.x + 1, run.y);
    assert!(a.running(), "{}", a.status);
    assert!(!models(&mut a), "the panes are in sight while they fill");
    wait(&mut a);
    // from 100 columns the list is a column and nothing floats
    let _ = frame(&mut a, 120, 36);
    assert!(a.regions.borrow().hits.iter().any(|(_, hit)| matches!(hit, Hit::Model(_))));
    assert!(!screen(&mut a, 120, 36).contains("┌─ Models "));
    key(&mut a, KeyCode::Up);
    assert_eq!(a.focus, Focus::Normal, "with a pick column ↑ ↓ move nothing but the model");
}

/// The two things the arena focuses show without colour, each in its own way: the focused
/// slot has the caret on its first row, and the caret is bold while the panes have the
/// keyboard and dim while another pane has it. The token table's title takes the caret too.
#[test]
fn arena_shows_the_slot_and_the_keyboard_focus_without_colour() {
    let mut a = arena_app();
    a.depth = Depth::None;
    let carets = |a: &mut App| -> Vec<Option<Modifier>> {
        let buf = frame(a, 120, 36);
        let reg = a.regions.borrow();
        (0..a.arena.len())
            .map(|i| {
                let r = reg.find(&Hit::Slot { slot: i, part: SlotPart::Focus }).unwrap();
                let c = &buf[(r.x, r.y)];
                (c.symbol() == "▸").then_some(c.modifier)
            })
            .collect()
    };
    let table_caret = |a: &mut App| {
        let buf = frame(a, 120, 36);
        let t = a.regions.borrow().pane_of(Focus::Table).unwrap();
        buf[(t.x, t.y)].symbol() == "▸"
    };
    // the view opens with the keyboard on the panes: slot A is the focused slot, its caret bold
    assert_eq!(a.focus, Focus::Output);
    let c = carets(&mut a);
    assert!(c[0].is_some_and(|m| m.contains(Modifier::BOLD)) && c[1].is_none(), "{c:?}");
    // the keyboard on the model list: the same caret, dim
    key(&mut a, KeyCode::BackTab);
    assert_eq!(a.focus, Focus::Normal);
    let c = carets(&mut a);
    assert!(c[0].is_some_and(|m| m.contains(Modifier::DIM) && !m.contains(Modifier::BOLD)) && c[1].is_none(), "{c:?}");
    // and on the panes again: bold
    key(&mut a, KeyCode::Tab);
    assert_eq!(a.focus, Focus::Output);
    let c = carets(&mut a);
    assert!(c[0].is_some_and(|m| m.contains(Modifier::BOLD)) && c[1].is_none(), "{c:?}");
    assert!(!table_caret(&mut a));
    // another slot: the caret moves
    key(&mut a, KeyCode::Right);
    let c = carets(&mut a);
    assert!(c[0].is_none() && c[1].is_some_and(|m| m.contains(Modifier::BOLD)), "{c:?}");
    // the keyboard on the token table: its title has the caret, the slot's is dim again
    key(&mut a, KeyCode::Tab);
    assert_eq!(a.focus, Focus::Table);
    assert!(table_caret(&mut a));
    let c = carets(&mut a);
    assert!(c[1].is_some_and(|m| m.contains(Modifier::DIM)), "{c:?}");
    // a slot with a setting of its own shows it bold
    let variant = |a: &mut App, i: usize| {
        let buf = frame(a, 120, 36);
        let r = a.regions.borrow().find(&Hit::Slot { slot: i, part: SlotPart::Quant }).unwrap();
        (text_in(&buf, r), buf[(r.x, r.y)].modifier.contains(Modifier::BOLD))
    };
    assert_eq!(variant(&mut a, 1), ("N64-QAT".to_string(), false));
    key(&mut a, KeyCode::Char('Q'));
    assert_eq!(variant(&mut a, 1), ("FP32".to_string(), true));
    // `?` with the panes focused explains the focused slot
    a.depth = Depth::True;
    a.focus = Focus::Output;
    let _ = frame(&mut a, 120, 36);
    key(&mut a, KeyCode::Char('?'));
    let text = screen(&mut a, 120, 36);
    assert!(a.balloon.is_some() && text.contains("Slot B  Tiny MoE (fixture)") && text.contains("tiny-moe  FP32"), "{text}");
}

/// With no slot the view still draws: one empty pane that says so. With no model either,
/// the model list (a popup here) says there is nothing to pick.
#[test]
fn arena_draws_with_no_slot_and_no_model() {
    let mut a = arena_app();
    a.arena.clear();
    for (w, h) in SIZES {
        let text = screen(&mut a, w, h);
        assert!(text.contains("× no runnable model in this slot") && text.contains("Token compare"), "{w}x{h}\n{text}");
    }
    a.entries.clear();
    a.sel = 0;
    let _ = frame(&mut a, 80, 24);
    key(&mut a, KeyCode::Up);
    let text = screen(&mut a, 80, 24);
    assert!(text.contains("┌─ Models  0 ") && text.contains("no models found"), "{text}");
}

/// From 160 columns the sampling values are rows under the token table, in the one look the
/// run settings have (the playground's inspector, the chat's State column), and each row is
/// the control it names: a click steps it forward, a right click back, the wheel both ways,
/// as on the strip below 160 columns.
#[test]
fn arena_run_settings_are_controls_from_160_columns() {
    let mut a = arena_app();
    let row = |a: &mut App, id: &'static str| {
        let buf = frame(a, 160, 40);
        let body = a.layout.body;
        let r = a.regions.borrow().hits.iter().rev().find(|(r, h)| *h == Hit::Strip(id) && r.y >= body.y && r.y < body.bottom()).map(|(r, _)| *r).unwrap_or_else(|| panic!("no row for {id} in the view"));
        (r, text_in(&buf, r))
    };
    // the strip itself holds only the view's buttons at this width
    let _ = frame(&mut a, 160, 40);
    let strip_y = a.layout.strip.y;
    assert!(!a.regions.borrow().hits.iter().any(|(r, h)| *h == Hit::Strip("sampling.temperature") && r.y == strip_y));
    let (r, text) = row(&mut a, "sampling.temperature");
    assert!(text.trim_start().starts_with("Temperature") && text.contains(" 0.7 ") && text.ends_with("t  T"), "{text:?}");
    let t0 = a.temperature;
    mouse(&mut a, MouseEventKind::Down(MouseButton::Left), r.x + 1, r.y);
    assert!((a.temperature - (t0 + 0.1)).abs() < 1e-6, "a click steps it forward: {}", a.temperature);
    assert!(row(&mut a, "sampling.temperature").1.contains(" 0.8 "));
    mouse(&mut a, MouseEventKind::Down(MouseButton::Right), r.x + 1, r.y);
    assert!((a.temperature - t0).abs() < 1e-6, "a right click steps it back: {}", a.temperature);
    wheel(&mut a, r.x + 1, r.y, true);
    assert!((a.temperature - (t0 + 0.1)).abs() < 1e-6, "the wheel steps it: {}", a.temperature);
    wheel(&mut a, r.x + 1, r.y, false);
    assert!((a.temperature - t0).abs() < 1e-6);
    // a toggle flips on a click and ignores the wheel
    let (r, text) = row(&mut a, "sampling.heat");
    assert!(text.trim_start().starts_with("Colour tokens by log-prob") && text.contains(" off ") && text.ends_with('h'), "{text:?}");
    wheel(&mut a, r.x + 1, r.y, true);
    assert!(!a.heat);
    mouse(&mut a, MouseEventKind::Down(MouseButton::Left), r.x + 1, r.y);
    assert!(a.heat && row(&mut a, "sampling.heat").1.contains(" on "));
    // the precision is a word in its role's place
    let (_, text) = row(&mut a, "sampling.precision");
    assert!(text.trim_start().starts_with("Precision") && text.contains("N64-QAT") && text.ends_with('q'), "{text:?}");
    // the rows have their balloons
    let tip = a.regions.borrow().tip_at(r.x + 1, r.y).map(|(t, _)| t);
    assert_eq!(tip, Some(Tip::Action("sampling.heat")));
}
