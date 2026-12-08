//! Mouse: tabs, the model list, the strip, the run button, hints, capture, and the rule that
//! no region is recorded outside the frame.
//!
//! The strip's own rows are the action table's (`App::strip_items`, tested with the
//! table); these tests put stand-in items in the strip (`support::stand_in_strip`) and check
//! what the shell asks of `App::strip_press`, so they hold whatever the table says.

use super::support::*;

#[test]
fn mouse_tabs_switch_views_and_eval_tab_starts_nothing() {
    let mut a = app();
    for v in [View::Arena, View::Chat, View::Eval, View::Lab, View::Settings, View::Playground] {
        click(&mut a, &Hit::Tab(v));
        assert_eq!(a.view, v);
        assert!(!a.running(), "switching to {v:?} must not start a job");
    }
    // every tab is a region with its balloon, at the smallest size too
    for (w, h) in [(W, H), (70, 18)] {
        let _ = screen(&mut a, w, h);
        let reg = a.regions.borrow();
        for (i, v) in View::ALL.into_iter().enumerate() {
            let r = reg.find(&Hit::Tab(v)).unwrap_or_else(|| panic!("{w}x{h}: no tab for {v:?}"));
            assert_eq!(reg.tip_at(r.x, r.y).map(|(t, _)| t), Some(Tip::Action(crate::tui::keymap::ID_VIEWS[i])), "{w}x{h}: the tip of tab {v:?}");
        }
    }
    click(&mut a, &Hit::Tab(View::Eval));
    assert!(!a.eval.running && a.eval.results.is_empty() && !a.report_dir.exists());
    // the chat tab focuses the message box, as the key does
    click(&mut a, &Hit::Tab(View::Chat));
    assert_eq!(a.focus, Focus::Prompt);
}

#[test]
fn mouse_model_list_selects_scrolls_and_double_click_runs() {
    let mut a = app();
    if a.entries.len() >= 2 {
        click(&mut a, &Hit::Model(1));
        assert_eq!(a.sel, 1);
        assert!(!a.running(), "a single click only selects");
    }
    // a long list scrolls with the wheel
    let proto = a.entries[0].clone();
    a.entries = (0..30)
        .map(|i| {
            let mut e = proto.clone();
            e.id = format!("m{i}");
            e
        })
        .collect();
    a.sel = 0;
    let (x, y) = scroll_cell(&mut a, |s| matches!(s, Scroll::Models));
    for _ in 0..25 {
        wheel(&mut a, x, y, false);
    }
    assert_eq!(a.sel, 25);
    assert!(has(&mut a, &Hit::Model(25)), "the list followed the selection");
    wheel(&mut a, x, y, true);
    assert_eq!(a.sel, 24);

    // double click runs the model
    let mut a = app();
    a.max_tokens = 16;
    let i = a.sel;
    click(&mut a, &Hit::Model(i));
    assert!(!a.running());
    click(&mut a, &Hit::Model(i));
    assert!(a.running(), "double click starts a generation");
    wait(&mut a);
    assert!(a.panes[0].gen_count() > 0);
}

/// A control of the strip does its action forward on a left click and back on a right
/// click; the wheel steps a stepper and leaves a toggle and a button alone; words are no
/// control. And what the controls stand for still steps both ways: a control sends its
/// key in key mode (`App::press`), which is what is driven here.
#[test]
fn mouse_controls_step_both_ways_and_toggles_flip() {
    let mut a = app();
    a.test_strip = Some(stand_in_strip());
    let asked = |a: &mut App| std::mem::take(&mut a.test_presses);
    click(&mut a, &Hit::Strip("w1.step"));
    right_click(&mut a, &Hit::Strip("w1.step"));
    assert_eq!(asked(&mut a), vec![("w1.step", 1), ("w1.step", -1)], "left click forward, right click back");
    wheel_on(&mut a, &Hit::Strip("w1.step"), true);
    wheel_on(&mut a, &Hit::Strip("w1.step"), false);
    assert_eq!(asked(&mut a), vec![("w1.step", 1), ("w1.step", -1)], "the wheel steps a stepper both ways");
    for id in ["w1.toggle", "w1.button"] {
        wheel_on(&mut a, &Hit::Strip(id), true);
        wheel_on(&mut a, &Hit::Strip(id), false);
        assert_eq!(asked(&mut a), vec![], "the wheel leaves {id} alone: it would fire whichever way it turned");
        click(&mut a, &Hit::Strip(id));
        right_click(&mut a, &Hit::Strip(id));
        assert_eq!(asked(&mut a), vec![(id, 1), (id, -1)]);
    }
    // words are not a control, and every control has its balloon
    let _ = screen(&mut a, W, H);
    {
        let reg = a.regions.borrow();
        assert_eq!(reg.hits.iter().filter(|(_, h)| matches!(h, Hit::Strip(_))).count(), 3, "three controls, two pieces of text");
        for id in ["w1.step", "w1.toggle", "w1.button"] {
            let r = reg.find(&Hit::Strip(id)).unwrap();
            assert_eq!(r.y, a.layout.strip.y, "the strip is on its own row");
            assert_eq!(reg.tip_at(r.x, r.y).map(|(t, _)| t), Some(Tip::Action(id)));
        }
    }
    // a click on a control leaves the focus where it was
    a.focus = Focus::Prompt;
    click(&mut a, &Hit::Strip("w1.step"));
    assert_eq!(a.focus, Focus::Prompt);
    a.focus = Focus::Normal;

    // what the sampling controls do, by the keys they send
    let send = |a: &mut App, c: char| a.press(KeyCode::Char(c), KeyModifiers::NONE, Focus::Normal);
    let t0 = a.temperature;
    send(&mut a, 't');
    assert!((a.temperature - (t0 + 0.1)).abs() < 1e-6);
    send(&mut a, 'T');
    send(&mut a, 'T');
    assert!((a.temperature - (t0 - 0.1)).abs() < 1e-6);
    send(&mut a, 't');
    let p0 = a.top_p;
    send(&mut a, 'P');
    assert!((a.top_p - (p0 - 0.05)).abs() < 1e-6);
    send(&mut a, 'p');
    assert!((a.top_p - p0).abs() < 1e-6);
    let m0 = a.max_tokens;
    send(&mut a, 'm');
    assert_eq!(a.max_tokens, m0 * 2);
    send(&mut a, 'M');
    send(&mut a, 'M');
    assert_eq!(a.max_tokens, m0 / 2);
    // stepping the seed pins it; z switches random / fixed
    let s0 = a.seed;
    a.seed_random[0] = true;
    send(&mut a, 's');
    assert_eq!((a.seed, a.seed_random[0]), (s0 + 1, false));
    send(&mut a, 'S');
    send(&mut a, 'S');
    assert_eq!(a.seed, s0 - 1);
    send(&mut a, 'z');
    assert!(a.seed_random[0]);
    send(&mut a, 'z');
    assert!(!a.seed_random[0]);
    for (c, get) in [('q', (|a: &App| a.qat) as fn(&App) -> bool), ('n', |a: &App| a.n64_pace), ('h', |a: &App| a.heat)] {
        let before = get(&a);
        send(&mut a, c);
        assert_ne!(get(&a), before, "{c} flips");
        send(&mut a, c);
        assert_eq!(get(&a), before, "{c} flips back");
    }
    // top-k steps both ways on a MoE and wraps
    if let Some(i) = a.entries.iter().position(|e| e.runnable() && e.cfg.as_ref().map(|c| c.is_moe() && c.n_experts >= 4).unwrap_or(false)) {
        a.sel = i;
        assert_eq!(a.k_override, None);
        send(&mut a, 'k');
        assert!(a.k_override.is_some());
        a.cycle_k_by(-1);
        assert_eq!(a.k_override, None, "one step back");
        a.cycle_k_by(-1);
        let native = a.entries[i].cfg.as_ref().unwrap().n_experts_active;
        let last = [4usize, 2].into_iter().find(|k| *k != native);
        assert_eq!(a.k_override, last, "and wraps the other way");
        a.k_override = None;
    }
    // in chat the max control is the reply cap, and the message box keeps the focus
    key(&mut a, KeyCode::Char('3'));
    assert_eq!((a.view, a.focus), (View::Chat, Focus::Prompt));
    let r0 = a.chat.conv.cfg.reply_cap;
    send(&mut a, 'm');
    assert!(a.chat.conv.cfg.reply_cap > r0, "in chat the max control is the reply cap");
    assert_eq!(a.focus, Focus::Prompt, "a control gives the focus back");
}

#[test]
fn mouse_run_button_starts_and_stops() {
    let mut a = app();
    a.max_tokens = 512;
    a.n64_pace = true; // keeps the run open long enough to stop it
    assert_eq!(a.run_label(), "Run");
    assert!(screen(&mut a, W, H).lines().next().unwrap().contains("▸ Run"), "the run button is on the menu bar row");
    click(&mut a, &Hit::RunStop);
    assert!(a.running() && a.busy());
    assert_eq!(a.run_label(), "Stop");
    assert!(screen(&mut a, W, H).lines().next().unwrap().contains("■ Stop"));
    click(&mut a, &Hit::RunStop);
    assert!(!a.busy(), "the stop button ends the run");
    assert_eq!(a.panes[0].done, Some(StopReason::Cancelled));
    // the prompt box takes the focus and the cursor where it was clicked
    a.input.set("hello world");
    let (x, y) = cell_of(&mut a, |h| matches!(h, Hit::Input { which: InputBox::Prompt, .. })).expect("prompt box");
    let x0 = match a.hit_at(x, y) {
        Some(Hit::Input { x0, .. }) => x0,
        _ => unreachable!(),
    };
    mouse(&mut a, MouseEventKind::Down(MouseButton::Left), x0 + 5, y);
    assert_eq!((a.focus, a.input.cursor), (Focus::Prompt, 5));
    mouse(&mut a, MouseEventKind::Down(MouseButton::Left), x0 + 60, y);
    assert_eq!(a.input.cursor, 11, "past the end is the end");
}

#[test]
fn mouse_capture_toggle_and_shift_are_respected() {
    let mut a = app();
    assert!(a.mouse_capture, "the mouse is on by default");
    let (x, y) = cell_of(&mut a, |h| *h == Hit::Tab(View::Arena)).unwrap();
    // Shift is left to the terminal
    a.on_mouse(MouseEvent { kind: MouseEventKind::Down(MouseButton::Left), column: x, row: y, modifiers: KeyModifiers::SHIFT });
    assert_eq!(a.view, View::Playground);
    key(&mut a, KeyCode::F(2));
    assert!(!a.mouse_capture);
    assert!(screen(&mut a, W, H).lines().last().unwrap().contains("mouse off: the terminal's own text selection works again"), "the status row says so");
    mouse(&mut a, MouseEventKind::Down(MouseButton::Left), x, y);
    assert_eq!(a.view, View::Playground, "mouse events are ignored while capture is off");
    // F2 works from any focus, including a text box
    a.focus = Focus::Prompt;
    let text = a.input.text.clone();
    key(&mut a, KeyCode::F(2));
    assert!(a.mouse_capture && a.input.text == text);
    mouse(&mut a, MouseEventKind::Down(MouseButton::Left), x, y);
    assert_eq!(a.view, View::Arena);
}

/// Every hint shown is a button, and clicking it does exactly what its key does.
#[test]
fn mouse_hints_do_what_their_keys_do() {
    fn fingerprint(a: &App) -> String {
        format!(
            "{:?}",
            (
                (a.view, a.focus, a.help, a.menu, a.sel, a.qat, a.n64_pace, a.heat, a.seed_random),
                (a.temperature, a.top_p, a.max_tokens, a.preset_idx, &a.arena, a.chat.raw_view, a.chat.ctx_view, a.quit),
                (a.running(), a.mouse_capture, &a.input.text, a.chat.side_sel, a.chat.conv.cfg.reply_cap, a.chat.conv.memory.affinity),
                (a.eval.files.len(), a.chat.editing.is_some(), a.chat.conv.turns.len(), a.chat.conv.memory.entries.len(), &a.chat.input.text),
            )
        )
    }
    let states: [(&str, fn(&mut App)); 8] = [
        ("playground", |_| {}),
        ("playground prompt", |a| a.focus = Focus::Prompt),
        ("arena", |a| key(a, KeyCode::Char('2'))),
        ("eval", |a| key(a, KeyCode::Char('e'))),
        ("eval path", |a| {
            key(a, KeyCode::Char('e'));
            key(a, KeyCode::Char('f'));
        }),
        ("chat message", |a| key(a, KeyCode::Char('c'))),
        ("chat keys", |a| {
            key(a, KeyCode::Char('c'));
            key(a, KeyCode::Esc);
        }),
        ("chat sidebar", |a| {
            key(a, KeyCode::Char('c'));
            key(a, KeyCode::Tab);
            assert!(a.chat_select(&Field::Aff));
        }),
    ];
    let mut checked = 0;
    for (name, setup) in states {
        let mut probe = app();
        probe.max_tokens = 8;
        setup(&mut probe);
        let _ = screen(&mut probe, W, H);
        let all = ui::hints(&probe);
        assert!(all.len() >= 3, "{name}");
        for h in all {
            let Some((code, mods)) = h.key else { continue };
            let hit = Hit::Hint(code, mods);
            let mut by_mouse = app();
            by_mouse.max_tokens = 8;
            setup(&mut by_mouse);
            if !has(&mut by_mouse, &hit) {
                continue; // did not fit on the line at this width
            }
            let mut by_key = app();
            by_key.max_tokens = 8;
            setup(&mut by_key);
            click(&mut by_mouse, &hit);
            // drawn like the other: `?` explains what the last frame recorded
            let _ = screen(&mut by_key, W, H);
            by_key.on_key(KeyEvent::new(code, mods));
            assert_eq!(fingerprint(&by_mouse), fingerprint(&by_key), "{name}: hint {} {}", h.keys, h.label);
            by_mouse.cancel_job();
            by_key.cancel_job();
            checked += 1;
        }
    }
    println!("{checked} hints checked against their keys");
    // the status row shows at most five keys of the pane and the two that always stay
    assert!(checked >= 20, "only {checked} hints were clickable");
}

/// Nothing is registered outside the frame at any size, overlays included, and a
/// terminal too small to draw registers nothing at all.
#[test]
fn mouse_regions_stay_inside_the_frame() {
    let setups: [(&str, fn(&mut App)); 10] = [
        ("playground", |_| {}),
        ("arena", |a| key(a, KeyCode::Char('2'))),
        ("eval", |a| key(a, KeyCode::Char('e'))),
        ("chat", |a| key(a, KeyCode::Char('c'))),
        ("lab", |a| key(a, KeyCode::Char('5'))),
        ("settings", |a| key(a, KeyCode::Char('6'))),
        ("balloon", |a| {
            a.test_strip = Some(stand_in_strip());
            a.test_tips = true;
            let _ = screen(a, W, H);
            key(a, KeyCode::Tab);
            key(a, KeyCode::Tab);
            key(a, KeyCode::Tab);
            assert_eq!(a.focus, Focus::Strip);
            key(a, KeyCode::Char('?'));
            assert!(a.balloon.is_some());
        }),
        ("chat palette", |a| {
            key(a, KeyCode::Char('c'));
            ctrl(a, 't');
        }),
        ("help", |a| key(a, KeyCode::Char('?'))),
        ("menu", |a| key(a, KeyCode::F(1))),
    ];
    for (name, setup) in setups {
        for (w, h) in [(200u16, 50u16), (150, 46), (120, 36), (100, 30), (80, 24), (70, 18)] {
            let mut a = app();
            setup(&mut a);
            fill_pane(&mut a, 0);
            let _ = screen(&mut a, w, h);
            let reg = a.regions.borrow();
            assert!(!reg.hits.is_empty(), "{name} {w}x{h}: nothing clickable");
            assert!(!reg.tips.is_empty(), "{name} {w}x{h}: nothing has a balloon");
            for r in reg.hits.iter().map(|(r, _)| *r).chain(reg.scrolls.iter().map(|(r, _)| *r)).chain(reg.tips.iter().map(|(r, _)| *r)).chain(reg.panes.iter().map(|(r, _)| *r)) {
                assert!(r.width > 0 && r.height > 0 && r.x + r.width <= w && r.y + r.height <= h, "{name} {w}x{h}: {r:?} leaves the frame");
            }
        }
        let mut a = app();
        setup(&mut a);
        let _ = screen(&mut a, 60, 10);
        assert!(a.regions.borrow().hits.is_empty() && a.regions.borrow().scrolls.is_empty() && a.regions.borrow().tips.is_empty(), "{name}: regions on a too-small terminal");
        let view = a.view;
        mouse(&mut a, MouseEventKind::Down(MouseButton::Left), 20, 0);
        assert_eq!(a.view, view);
    }
}
