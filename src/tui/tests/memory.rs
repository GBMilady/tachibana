//! The memory guard as the views see it: the dialog and its scopes, session reservations of
//! the chat and of the panes, reloading a model that was exported again.

use super::support::*;
use crate::tui::glyph;
use crate::tui::theme::Depth;
use ratatui::buffer::Buffer;
use ratatui::layout::Rect;
use ratatui::style::{Color, Modifier};

fn frame(a: &mut App, w: u16, h: u16) -> Buffer {
    let mut t = Terminal::new(TestBackend::new(w, h)).unwrap();
    t.draw(|f| ui::draw(f, a)).unwrap();
    t.backend().buffer().clone()
}

fn row_of(buf: &Buffer, r: Rect) -> String {
    (r.x..r.right()).map(|x| buf[(x, r.y)].symbol()).collect()
}

/// The dialog is the design's box at every size, for the ask-first budget of the arena and
/// for a refusal of the governor: its title on the border, what did not happen first, the
/// numbers, a rule, and the four choices whole, each a region on its own row. In a frame
/// too short for all of it the words give way, never the numbers or the choices. It draws
/// characters one cell wide only and no colour that is not a role, and its cursor shows without
/// colour.
#[test]
fn memory_dialog_is_whole_at_every_size() {
    let budget = || {
        let (_probe, mut a) = lab_app(64 * GIB);
        a.switch_view(View::Arena);
        a.mem_limit = 1;
        key(&mut a, KeyCode::Enter);
        assert!(a.mem_warn.as_ref().is_some_and(|w| w.assessment.is_none()), "{}", a.status);
        a
    };
    let refusal = || {
        let (_probe, mut a) = lab_app(1024);
        a.switch_view(View::Arena);
        key(&mut a, KeyCode::Enter);
        assert!(a.mem_warn.as_ref().is_some_and(|w| w.assessment.is_some()), "{}", a.status);
        a
    };
    let labels = ["Run anyway (this run)", "Run anyway (this session: until you leave the arena)", "Run anyway (until exit)", "Cancel"];
    // (which dialog, the app, what its numbers are, the rows from which its words are whole)
    for (name, mut a, numbers, whole_from) in [("the arena's budget", budget(), vec!["tiny-dense", "tiny-moe", "GiB"], 24), ("a refusal", refusal(), vec!["needs", "available", "short by", "policy", "enforce"], 30)] {
        for (w, h) in [(70, 18), (80, 24), (100, 30), (120, 36), (160, 40), (200, 50)] {
            let at = format!("{name} at {w}x{h}");
            let buf = frame(&mut a, w, h);
            let rows: Vec<Rect> = (0..4).map(|i| a.regions.borrow().find(&Hit::MemChoice(i)).unwrap_or_else(|| panic!("{at}: no region for choice {i}"))).collect();
            // the box: from the row its title is on to the row under the last choice
            let (x0, x1, y1) = (rows[0].x - 1, rows[0].right(), rows[3].y + 1);
            let y0 = (0..rows[0].y).rev().find(|&y| buf[(x0, y)].symbol() == "┌").unwrap_or_else(|| panic!("{at}: the box has no top"));
            let whole = Rect { x: x0, y: y0, width: x1 + 1 - x0, height: y1 + 1 - y0 };
            assert!(whole.right() <= w && whole.bottom() <= h && whole.width <= 76, "{at}: {whole:?}");
            let line = |y: u16| row_of(&buf, Rect { x: whole.x, y, width: whole.width, height: 1 });
            assert!(line(y0).starts_with("┌─ Memory guard ─") && line(y0).ends_with('┐'), "{at}: {:?}", line(y0));
            assert!(line(y1).starts_with('└') && line(y1).ends_with('┘'), "{at}: {:?}", line(y1));
            assert_eq!(line(y0 + 2).trim_matches(|c| c == '│' || c == ' '), "This run was not started.", "{at}: what did not happen comes first");
            assert!(buf[(x0 + 2, y0 + 2)].modifier.contains(Modifier::BOLD), "{at}: and is bold");
            assert!(line(rows[0].y - 1).starts_with('├') && line(rows[0].y - 1).ends_with('┤'), "{at}: a rule above the choices");
            // the choices: in order, whole, with their keys, the cursor on the first
            for (i, (r, label)) in rows.iter().zip(labels).enumerate() {
                assert_eq!(r.y, rows[0].y + i as u16, "{at}: one row each");
                let text = row_of(&buf, *r);
                let key_shown = if i < 3 { (i + 1).to_string() } else { "Esc".to_string() };
                assert!(text.contains(&format!("{key_shown} ")) && text.trim_end().ends_with(label), "{at}: choice {i} is {text:?}");
                assert_eq!(text.contains('▸'), i == 0, "{at}: the cursor is on the first choice");
            }
            // the numbers are there at every size
            let body: String = (y0..rows[0].y).map(line).collect::<Vec<_>>().join("\n");
            for want in &numbers {
                assert!(body.contains(want), "{at}: {want:?} is missing\n{body}");
            }
            if h >= whole_from {
                assert!(!body.contains('…'), "{at}: nothing is cut\n{body}");
            } else {
                assert!(!body.contains("……"), "{at}: one mark where the words were cut\n{body}");
            }
            for y in whole.y..whole.bottom() {
                for x in whole.x..whole.right() {
                    for c in buf[(x, y)].symbol().chars() {
                        assert!(glyph::one_cell(c), "{at}: {c:?} at ({x}, {y}) is not one cell wide");
                    }
                }
            }
            // it blocks: every cell of the frame is its own or does nothing
            let reg = a.regions.borrow();
            for (x, y) in [(2, 0), (w - 2, h - 1), (whole.x + 3, whole.y + 2)] {
                assert!(matches!(reg.hit_at(x, y), Some(Hit::OverlayBody(_))), "{at}: ({x}, {y}) is {:?}", reg.hit_at(x, y));
            }
            drop(reg);
            // without colour: no cell of the box is coloured, and the cursor row is reversed
            a.depth = Depth::None;
            let mono = frame(&mut a, w, h);
            for y in whole.y..whole.bottom() {
                for x in whole.x..whole.right() {
                    let c = &mono[(x, y)];
                    assert!(c.fg == Color::Reset && c.bg == Color::Reset, "{at}: the cell at ({x}, {y}) is coloured although the depth is none");
                }
            }
            assert!(mono[(rows[0].x + 5, rows[0].y)].modifier.contains(Modifier::REVERSED) && !mono[(rows[1].x + 5, rows[1].y)].modifier.contains(Modifier::REVERSED), "{at}: the cursor row shows without colour");
            a.depth = Depth::True;
        }
    }
    // the cursor moves, and the choice under it is the one Enter takes
    let mut a = budget();
    key(&mut a, KeyCode::Down);
    let buf = frame(&mut a, 120, 36);
    let second = a.regions.borrow().find(&Hit::MemChoice(1)).unwrap();
    assert!(row_of(&buf, second).contains("▸ 2"));
    key(&mut a, KeyCode::Enter);
    assert!(a.mem_warn.is_none() && a.mem_session_ok && a.running());
    wait(&mut a);
}

/// The memory warning blocks a run that would load more than the limit, and each
/// "run anyway" answer lasts as long as it says.
#[test]
fn arena_memory_warning_blocks_and_scopes_hold() {
    let mut a = app();
    a.max_tokens = 8;
    key(&mut a, KeyCode::Char('2'));
    a.mem_limit = 1; // one byte: any model is over
    // (the models of a run are the context's to hold: the views keep no handles)
    let unload = |a: &mut App| {
        ops::run_op(&a.ctx, "model_unload", json!({"all": true}), &JobCtl::new("test")).unwrap();
    };
    let run = |a: &mut App| {
        key(a, KeyCode::Enter);
        a.mem_warn.is_some()
    };
    assert!(run(&mut a), "over the limit: the warning comes up");
    assert!(!a.running(), "and nothing was started");
    let text = screen(&mut a, W, H);
    assert!(text.contains("Memory guard") && text.contains("This run was not started.") && text.contains("Run anyway (this run)") && text.contains("until exit") && text.contains("GiB"), "{text}");
    let check = a.mem_warn.as_ref().unwrap().check.clone();
    assert!(check.need > check.limit && !check.items.is_empty());
    // it blocks: other keys and clicks do nothing
    let qat = a.qat;
    key(&mut a, KeyCode::Char('q'));
    let (tx, ty) = (2, 0);
    mouse(&mut a, MouseEventKind::Down(MouseButton::Left), tx, ty);
    assert_eq!((a.qat, a.view, a.mem_warn.is_some()), (qat, View::Arena, true));
    // cancel: no run
    key(&mut a, KeyCode::Esc);
    assert!(a.mem_warn.is_none() && !a.running());

    // this run only
    assert!(run(&mut a));
    click(&mut a, &Hit::MemChoice(0));
    assert!(a.running() && a.mem_warn.is_none());
    wait(&mut a);
    assert!(a.panes[0].gen_count() > 0);
    // models already loaded cost nothing more: no warning
    assert!(!run(&mut a));
    wait(&mut a);
    unload(&mut a);
    assert!(run(&mut a), "the next run asks again");
    // this session: until the arena is left
    key(&mut a, KeyCode::Char('2'));
    assert!(a.running() && a.mem_session_ok);
    wait(&mut a);
    unload(&mut a);
    assert!(!run(&mut a), "same session: no question");
    wait(&mut a);
    key(&mut a, KeyCode::Char('1'));
    key(&mut a, KeyCode::Char('2'));
    assert_eq!(a.view, View::Arena);
    unload(&mut a);
    assert!(run(&mut a), "a new arena session asks again");
    // until exit: survives leaving the view
    key(&mut a, KeyCode::Down);
    key(&mut a, KeyCode::Down);
    key(&mut a, KeyCode::Enter);
    assert!(a.running() && a.mem_exit_ok);
    wait(&mut a);
    key(&mut a, KeyCode::Char('1'));
    key(&mut a, KeyCode::Char('2'));
    unload(&mut a);
    assert!(!run(&mut a));
    wait(&mut a);
    // the estimate itself, which is the core's now (`run_plan`'s `ask_first`): 2x the
    // weights file per distinct model not loaded
    let e = a.entries.iter().find(|e| e.runnable()).unwrap().clone();
    let size = std::fs::metadata(e.dir.join("model.safetensors")).unwrap().len();
    let ask = |a: &App| a.client.call(Some("arena"), "run_plan", json!({"slots": [{"model": e.id}, {"model": e.id}]})).unwrap()["ask_first"].clone();
    unload(&mut a);
    let c = ask(&a);
    assert_eq!((c["estimate_bytes"].as_u64(), c["models"].as_array().map(|m| m.len())), (Some(2 * size), Some(1)));
    assert_eq!((c["limit_bytes"].as_u64(), c["exceeded"].as_bool()), (Some(1 << 20), Some(true)), "the app's budget of one byte is the context's smallest: 1 MiB");
    // a loaded model costs nothing more
    a.ctx.load(&e).unwrap();
    assert_eq!((ask(&a)["estimate_bytes"].as_u64(), ask(&a)["exceeded"].as_bool()), (Some(0), Some(false)));
    // at the budget is not over it
    unload(&mut a);
    a.mem_limit = 2 * size.div_ceil(1 << 20) << 20;
    a.arena = vec![Slot::auto(&e.id), Slot::auto(&e.id)];
    assert!(!run(&mut a), "{}", a.status);
    wait(&mut a);
}

/// A refused load opens the dialog with the governor's numbers; each choice sets exactly
/// the scope it names, as the `resources` op reports it.
#[test]
fn lab_refusal_dialog_sets_the_scope_each_choice_names() {
    // one KiB free: any load is refused
    let (_probe, mut a) = lab_app(1024);
    // (policy in force for the lab, where it comes from, the lab scope's own policy,
    //  the until-exit policy, the policy in force for the other views)
    let books = |a: &App| {
        let (lab, other) = (lab_resources(a, &scope_of(a, Some("lab"))), lab_resources(a, &a.ctx.session));
        let s = |v: &Value| v.as_str().unwrap_or("-").to_string();
        (s(&lab["effective_policy"]), s(&lab["effective_scope"]), s(&lab["session"]["policy"]), s(&lab["status"]["policy"]["process"]), s(&other["effective_policy"]))
    };
    let t = |a: &str, b: &str, c: &str, d: &str, e: &str| (a.to_string(), b.to_string(), c.to_string(), d.to_string(), e.to_string());
    let unload = |a: &App| {
        ops::run_op(&a.ctx, "model_unload", json!({"all": true}), &JobCtl::new("test")).unwrap();
    };
    let refused = |a: &mut App| {
        a.lab.result = None;
        ctrl(a, 'r');
        lab_wait(a, "the refusal", |a| a.mem_warn.is_some() || a.lab.result.is_some());
        a.mem_warn.is_some()
    };
    let ran = |a: &mut App| {
        lab_wait(a, "the run", |a| a.lab.result.is_some() || a.mem_warn.is_some());
        a.mem_warn.is_none() && a.lab.result.as_ref().map(|r| r.schema == "lain-eval/generate/v1").unwrap_or(false)
    };
    lab_goto(&mut a, "generate");
    a.lab.form.load(&json!({"model": "tiny-dense", "prompt": "the wired is", "max_tokens": 4, "seed": 1}));
    assert_eq!(books(&a), t("enforce", "default", "-", "-", "enforce"));

    assert!(refused(&mut a), "the load does not fit: the dialog comes up ({})", a.status);
    let text = screen(&mut a, W, H);
    for want in ["┌─ Memory guard ", "This run was not started.", "needs", "available", "short by", "policy", "enforce", "Run anyway (this run)", "this session: the lab tab", "Run anyway (until exit)", "Cancel"] {
        assert!(text.contains(want), "missing {want:?}\n{text}");
    }
    let w = a.mem_warn.as_ref().unwrap();
    assert!(w.check.need > w.check.limit && w.assessment.as_ref().unwrap()["error"] == "resource_refused");
    // it blocks: other keys and clicks do nothing
    key(&mut a, KeyCode::Char('q'));
    mouse(&mut a, MouseEventKind::Down(MouseButton::Left), 2, 0);
    assert!(a.mem_warn.is_some() && a.view == View::Lab);
    // cancel: nothing runs, nothing is set
    key(&mut a, KeyCode::Esc);
    pump(&mut a);
    assert!(a.mem_warn.is_none() && a.lab.result.is_none() && a.lab.runs.is_empty());
    assert_eq!(books(&a), t("enforce", "default", "-", "-", "enforce"));

    // this run: an override on that call only
    assert!(refused(&mut a));
    click(&mut a, &Hit::MemChoice(0));
    assert!(ran(&mut a), "{}", a.status);
    assert_eq!(books(&a), t("enforce", "default", "-", "-", "enforce"), "this run sets no lasting scope");
    unload(&a);
    assert!(refused(&mut a), "the next run asks again");

    // this session: the lab tab's scope, and only it
    key(&mut a, KeyCode::Char('2'));
    assert!(ran(&mut a), "{}", a.status);
    assert_eq!(books(&a), t("off", "session", "off", "-", "enforce"), "the lab scope is off; the other views still enforce");
    unload(&a);
    assert!(!refused(&mut a), "same session: no question");
    assert!(ran(&mut a));
    scope_of(&a, Some("lab")).set_policy(None);
    unload(&a);
    assert!(refused(&mut a), "the scope cleared: it asks again");

    // until exit: the process policy
    key(&mut a, KeyCode::Down);
    key(&mut a, KeyCode::Down);
    key(&mut a, KeyCode::Enter);
    assert!(ran(&mut a), "{}", a.status);
    assert_eq!(books(&a), t("off", "process", "-", "off", "off"), "until exit covers every view; no session scope was touched");
    assert!(a.mem_exit_ok);
    let text = screen(&mut a, W, H);
    let mem = a.regions.borrow().find(&Hit::Mem).expect("the memory readout");
    assert!(text.lines().nth(mem.y as usize + 1).unwrap().contains("off  "), "the memory readout shows the policy in force\n{text}");
    // the readout's toggle walks the until-exit policy: off -> enforce -> default
    click(&mut a, &Hit::Mem);
    assert_eq!(books(&a), t("enforce", "process", "-", "enforce", "enforce"));
    click(&mut a, &Hit::Mem);
    assert_eq!(books(&a), t("enforce", "default", "-", "-", "enforce"));
    let text = screen(&mut a, W, H);
    assert!(text.lines().nth(mem.y as usize + 1).unwrap().contains("enforce  "), "{text}");

    // a job that could never fit is refused at submit: the same dialog; "this run" is
    // stored on the job and covers everything it starts
    unload(&a);
    lab_goto(&mut a, "bench");
    a.lab.form.load(&json!({"models": ["tiny-dense"], "new_tokens": 4, "prompt_tokens": [4], "repeats": 1, "warmup": 0, "seed": 1}));
    a.lab.result = None;
    ctrl(&mut a, 'r');
    lab_wait(&mut a, "the job's refusal", |a| a.mem_warn.is_some());
    assert!(screen(&mut a, W, H).contains("bench job"), "the plan is named");
    click(&mut a, &Hit::MemChoice(0));
    lab_wait(&mut a, "the job", |a| a.ctx.jobs.list().iter().any(|j| matches!(j.state(), ops::jobs::JobState::Done(_))));
    let job = a.ctx.jobs.list().into_iter().find(|j| matches!(j.state(), ops::jobs::JobState::Done(_))).unwrap();
    assert_eq!(job.status(false, false)["mem_guard"], "off");
    assert_eq!(books(&a), t("enforce", "default", "-", "-", "enforce"));
}

/// The other views load through the same context: a refused playground load opens the
/// dialog, and "this run" starts it.
#[test]
fn views_load_through_the_governor_and_a_refusal_opens_the_dialog() {
    let (_probe, mut a) = lab_app(1024);
    key(&mut a, KeyCode::Char('1'));
    a.max_tokens = 8;
    a.sel = a.entries.iter().position(|e| e.id == "tiny-dense").unwrap();
    a.input.set("the wired is");
    key(&mut a, KeyCode::Enter);
    lab_wait(&mut a, "the playground refusal", |a| a.mem_warn.is_some() || (!a.running() && a.panes[0].gen_count() > 0));
    assert!(a.mem_warn.is_some(), "the load went through the governor and was refused");
    assert!(!a.running() && a.ctx.loaded().is_empty());
    assert!(screen(&mut a, W, H).contains("this session: playground, chat and eval"));
    click(&mut a, &Hit::MemChoice(0));
    wait(&mut a);
    assert!(a.panes[0].gen_count() > 0, "{}", a.status);
    // the model now lives in the context's cache, on the governor's books
    assert_eq!(a.ctx.loaded().len(), 1);
    let res = lab_resources(&a, &a.ctx.session);
    assert!(res["status"]["reserved_bytes"].as_u64().unwrap() > 0);
    assert_eq!(res["effective_policy"], "enforce");
    // the arena asks the governor before it loads anything
    ops::run_op(&a.ctx, "model_unload", json!({"all": true}), &JobCtl::new("test")).unwrap();
    key(&mut a, KeyCode::Char('2'));
    assert_eq!(a.view, View::Arena);
    key(&mut a, KeyCode::Enter);
    assert!(a.mem_warn.is_some() && !a.running(), "{}", a.status);
    assert!(a.mem_warn.as_ref().unwrap().assessment.is_some(), "the governor's assessment, not the ask-first budget");
    key(&mut a, KeyCode::Char('2'));
    assert!(a.running() && a.mem_session_ok);
    wait(&mut a);
    assert_eq!(lab_resources(&a, &scope_of(&a, Some("arena")))["session"]["policy"], "off");
    // leaving the arena ends its session scope
    key(&mut a, KeyCode::Char('1'));
    assert!(lab_resources(&a, &scope_of(&a, Some("arena")))["session"]["policy"].is_null() && !a.mem_session_ok);

    // chat: the refused turn is taken back, and "this run" sends it once
    ops::run_op(&a.ctx, "model_unload", json!({"all": true}), &JobCtl::new("test")).unwrap();
    key(&mut a, KeyCode::Char('c'));
    assert_eq!(a.view, View::Chat);
    a.max_tokens = 8;
    type_text(&mut a, "hello lain");
    key(&mut a, KeyCode::Enter);
    lab_wait(&mut a, "the chat refusal", |a| a.mem_warn.is_some() || (!a.busy() && !a.chat.conv.turns.is_empty()));
    assert!(a.mem_warn.is_some() && a.chat.conv.turns.is_empty(), "the turn was not started");
    assert_eq!(a.chat.input.text, "hello lain", "the message is back in the box");
    key(&mut a, KeyCode::Char('1'));
    wait_chat(&mut a);
    assert_eq!(a.chat.conv.turns.len(), 1, "sent once");
    assert!(!a.mem_run_ok, "this run does not outlive its run");
    // eval, through the same dialog: the model the chat loaded is still cached (its
    // session went when the view was left), so that one is scored; the next model's
    // load is refused
    a.focus = Focus::Normal;
    key(&mut a, KeyCode::Char('4'));
    assert_eq!(a.view, View::Eval);
    key(&mut a, KeyCode::Enter);
    lab_wait(&mut a, "the eval refusal", |a| a.mem_warn.is_some() || !a.eval.running);
    assert!(a.mem_warn.is_some() && !a.eval.running, "{} / {:?}", a.status, a.eval.error);
    assert!(a.eval.results.iter().all(|r| r.model_id == "tiny-dense"), "the model that did not fit was not scored");
    assert_eq!(a.ctx.loaded().len(), 1);
    key(&mut a, KeyCode::Esc);
    assert!(a.mem_warn.is_none() && !a.running());
}

/// The chat session is on the governor's books at its context cap from its first turn,
/// follows the cap both ways, and is gone when the model is switched, the view is left
/// or the app quits. A raise that does not fit opens the memory dialog and leaves the
/// cap, and the books, as they were.
#[test]
fn chat_session_is_reserved_at_its_cap_and_a_refused_raise_changes_nothing() {
    use tachibana::chat::CTX_PRESETS;
    let (probe, mut a) = lab_app(64 * GIB);
    let free = |n: u64| probe.update(|i| i.available_bytes = Some(n));
    let step_cap = |a: &mut App, right: bool| {
        a.focus = Focus::Side;
        assert!(a.chat_select(&Field::CtxCap));
        key(a, if right { KeyCode::Right } else { KeyCode::Left });
    };
    let chat = |a: &mut App, text: &str| {
        a.focus = Focus::Prompt;
        say(a, text);
    };
    key(&mut a, KeyCode::Char('3'));
    assert_eq!(a.view, View::Chat);
    select_model(&mut a, "tiny-dense");
    a.chat.conv.cfg.reply_cap = 32;
    let sized = |a: &App, id: &str| {
        let cfg = a.entry(id).and_then(|e| e.cfg.clone()).unwrap();
        move |cap: usize| tachibana::resources::estimate_session(&cfg, cap).total_bytes
    };
    let (dense, moe) = (sized(&a, "tiny-dense"), sized(&a, "tiny-moe"));
    let cap0 = a.chat.conv.cfg.ctx_cap;
    let at = CTX_PRESETS.iter().position(|&c| c == cap0).expect("the cap starts on a preset");
    let (cap1, cap2, cap3) = (CTX_PRESETS[at + 1], CTX_PRESETS[at + 2], CTX_PRESETS[at + 3]);

    // no turn yet: no session, nothing reserved; a raise is still asked about
    assert!(sessions(&a).is_empty());
    free(dense(cap1) - 1);
    step_cap(&mut a, true);
    assert!(matches!(a.mem_warn.as_ref().map(|w| &w.pending), Some(crate::tui::arena::MemPending::ChatCap(c)) if *c == cap1), "{}", a.status);
    assert_eq!(a.chat.conv.cfg.ctx_cap, cap0, "refused: the cap is unchanged");
    let text = screen(&mut a, W, H);
    for want in ["┌─ Memory guard ", "The context cap was not raised.", "needs", "short by", "Raise anyway (this change)", "Raise anyway (until exit)", "Cancel"] {
        assert!(text.contains(want), "missing {want:?}\n{text}");
    }
    // the dialog blocks; Esc leaves everything as it was
    key(&mut a, KeyCode::Right);
    assert_eq!(a.chat.conv.cfg.ctx_cap, cap0);
    key(&mut a, KeyCode::Esc);
    assert!(a.mem_warn.is_none() && a.chat.conv.cfg.ctx_cap == cap0 && sessions(&a).is_empty());

    // the first turn opens the session: one reservation, the KV cache at the cap
    free(64 * GIB);
    chat(&mut a, "hello lain");
    assert_eq!(a.chat.conv.turns.len(), 1);
    await_sessions(&mut a, true, &[("tiny-dense", dense(cap0))], "the first turn");
    assert_eq!(a.chat.reserved_bytes(), dense(cap0));
    assert!(screen(&mut a, W, H).contains("for the KV cache"), "the State panel shows what the session holds");

    // a raise that fits grows that one reservation
    step_cap(&mut a, true);
    assert!(a.mem_warn.is_none());
    assert_eq!(a.chat.conv.cfg.ctx_cap, cap1);
    assert_eq!(sessions(&a), vec![("tiny-dense session".to_string(), dense(cap1))]);

    // a raise past what fits: the dialog, and nothing changed
    free(dense(cap2) - 1);
    step_cap(&mut a, true);
    let w = a.mem_warn.as_ref().expect("the raise does not fit: the dialog comes up");
    assert!(matches!(w.pending, crate::tui::arena::MemPending::ChatCap(c) if c == cap2));
    assert_eq!(w.assessment.as_ref().unwrap()["error"], "resource_refused");
    assert_eq!(a.chat.conv.cfg.ctx_cap, cap1, "refused: the cap is unchanged");
    assert_eq!(sessions(&a), vec![("tiny-dense session".to_string(), dense(cap1))], "and so is the reservation");
    key(&mut a, KeyCode::Esc);
    assert!(a.mem_warn.is_none() && a.chat.conv.cfg.ctx_cap == cap1);
    assert_eq!(sessions(&a), vec![("tiny-dense session".to_string(), dense(cap1))]);

    // "this change": the cap and the reservation go up; no lasting scope is set
    step_cap(&mut a, true);
    assert!(a.mem_warn.is_some());
    key(&mut a, KeyCode::Char('1'));
    assert!(a.mem_warn.is_none(), "{}", a.status);
    assert_eq!(a.chat.conv.cfg.ctx_cap, cap2);
    assert_eq!(sessions(&a), vec![("tiny-dense session".to_string(), dense(cap2))]);
    let res = lab_resources(&a, &a.ctx.session);
    assert!(res["effective_policy"] == "enforce" && res["session"]["policy"].is_null() && res["status"]["policy"]["process"].is_null());
    step_cap(&mut a, true);
    assert!(a.mem_warn.is_some(), "the next raise asks again");
    key(&mut a, KeyCode::Esc);
    assert_eq!(a.chat.conv.cfg.ctx_cap, cap2);

    // lowering needs no room: the difference is back at once
    step_cap(&mut a, false);
    assert!(a.mem_warn.is_none());
    assert_eq!(a.chat.conv.cfg.ctx_cap, cap1);
    assert_eq!(sessions(&a), vec![("tiny-dense session".to_string(), dense(cap1))]);

    // "this session": the scope the playground, chat and eval share is off
    free(dense(cap2));
    step_cap(&mut a, true);
    assert!(a.mem_warn.is_none() && a.chat.conv.cfg.ctx_cap == cap2);
    step_cap(&mut a, true);
    assert!(a.mem_warn.is_some() && a.chat.conv.cfg.ctx_cap == cap2, "{} fits what is free, {} does not", cap2, cap3);
    key(&mut a, KeyCode::Char('2'));
    assert_eq!(a.chat.conv.cfg.ctx_cap, cap3);
    assert_eq!(lab_resources(&a, &scope_of(&a, None))["session"]["policy"], "off");
    assert_eq!(sessions(&a), vec![("tiny-dense session".to_string(), dense(cap3))]);

    // a turn at the cap in force adds nothing: still the one session
    free(64 * GIB);
    chat(&mut a, "are you there");
    assert_eq!(a.chat.conv.turns.last().unwrap().stats.ctx_cap, cap3);
    await_sessions(&mut a, true, &[("tiny-dense", dense(cap3))], "the second turn");
    // a cap set behind the view's back is brought in line by the next turn
    a.chat.conv.cfg.ctx_cap = cap0;
    chat(&mut a, "still there");
    await_sessions(&mut a, true, &[("tiny-dense", dense(cap0))], "the turn at the lowered cap");

    // another model: the session and its reservation go at once
    a.focus = Focus::Normal;
    key(&mut a, KeyCode::Char(']'));
    assert_eq!(a.selected().unwrap().id, "tiny-moe");
    await_sessions(&mut a, true, &[], "the model was switched");
    assert_eq!(a.chat.reserved_bytes(), 0);
    chat(&mut a, "hello again");
    await_sessions(&mut a, true, &[("tiny-moe", moe(cap0))], "a turn on the other model");
    // picked in the model list rather than cycled: the same
    select_model(&mut a, "tiny-dense");
    await_sessions(&mut a, true, &[], "another model was picked");
    chat(&mut a, "and again");
    await_sessions(&mut a, true, &[("tiny-dense", dense(cap0))], "a turn after the pick");
    // while the session lives its KV prefix is reused, as before
    chat(&mut a, "and once more");
    assert!(a.chat.conv.turns.last().unwrap().stats.reused > 0);

    // leaving the view
    a.focus = Focus::Normal;
    key(&mut a, KeyCode::Char('1'));
    assert_eq!(a.view, View::Playground);
    await_sessions(&mut a, true, &[], "the chat view was left");
    // the conversation is kept; the next turn opens a new session from the transcript
    key(&mut a, KeyCode::Char('3'));
    let turns = a.chat.conv.turns.len();
    chat(&mut a, "back");
    assert_eq!(a.chat.conv.turns.len(), turns + 1);
    let t = a.chat.conv.turns.last().unwrap();
    assert!(t.notice.is_none() && t.stats.reused == 0, "primed from scratch: {:?} reused", t.stats.reused);
    await_sessions(&mut a, true, &[("tiny-dense", dense(cap0))], "back in the chat");
    // Esc leaves the view by its own path
    a.focus = Focus::Normal;
    key(&mut a, KeyCode::Esc);
    assert_eq!(a.view, View::Playground);
    await_sessions(&mut a, true, &[], "Esc left the chat view");

    // quitting
    key(&mut a, KeyCode::Char('3'));
    chat(&mut a, "one more");
    await_sessions(&mut a, true, &[("tiny-dense", dense(cap0))], "before quitting");
    ctrl(&mut a, 'q');
    assert!(a.quit);
    await_sessions(&mut a, false, &[], "the app quit");
    let _ = std::fs::remove_dir_all(&a.report_dir);
}

/// A chat turn whose session does not fit is not started, although its model is loaded
/// already: the dialog comes up, the message is back in the box, nothing is reserved.
/// "This run" opens the session, and later turns ask for nothing more.
#[test]
fn a_chat_turn_whose_session_does_not_fit_is_not_started() {
    let (probe, mut a) = lab_app(64 * GIB);
    // a playground run loads the model, so the chat's load asks for nothing
    key(&mut a, KeyCode::Char('1'));
    select_model(&mut a, "tiny-dense");
    a.max_tokens = 8;
    a.input.set("the wired is");
    key(&mut a, KeyCode::Enter);
    wait(&mut a);
    await_sessions(&mut a, true, &[], "the playground run ended");
    assert_eq!(a.ctx.loaded().len(), 1);
    key(&mut a, KeyCode::Char('c'));
    assert_eq!(a.view, View::Chat);
    a.chat.conv.cfg.reply_cap = 32;
    let held = session_bytes(&a, "tiny-dense", a.chat.conv.cfg.ctx_cap);
    probe.update(|i| i.available_bytes = Some(held - 1));
    type_text(&mut a, "hello lain");
    key(&mut a, KeyCode::Enter);
    lab_wait(&mut a, "the refused turn", |a| a.mem_warn.is_some() || (!a.busy() && !a.chat.conv.turns.is_empty()));
    let w = a.mem_warn.as_ref().expect("the session does not fit: the dialog comes up");
    assert!(matches!(w.pending, crate::tui::arena::MemPending::Rerun));
    let refusal = w.assessment.as_ref().unwrap();
    assert_eq!(refusal["assessment"]["plan"], "chat on tiny-dense");
    assert_eq!(refusal["assessment"]["needed_bytes"].as_u64(), Some(held));
    assert!(a.chat.conv.turns.is_empty(), "the turn was not started");
    assert_eq!(a.chat.input.text, "hello lain", "the message is back in the box");
    await_sessions(&mut a, true, &[], "the refused turn holds nothing");
    assert_eq!(a.chat.reserved_bytes(), 0);
    // "this run": the turn is sent once, and its session is on the books
    key(&mut a, KeyCode::Char('1'));
    wait_chat(&mut a);
    assert_eq!(a.chat.conv.turns.len(), 1, "{}", a.status);
    await_sessions(&mut a, true, &[("tiny-dense", held)], "the turn ran anyway");
    // the session is reserved now: the next turn asks for nothing
    say(&mut a, "are you there");
    assert!(a.mem_warn.is_none() && a.chat.conv.turns.len() == 2, "{}", a.status);
    await_sessions(&mut a, true, &[("tiny-dense", held)], "still the one session");
    let _ = std::fs::remove_dir_all(&a.report_dir);
}

/// A playground run holds one session, an arena run one per pane, at each model's own
/// context length, from before the first token. The run of the core holds them while its
/// worker lives (the books during a run are pinned where the run is: `tests/runs.rs`);
/// what the app owes is that nothing is left once a run has ended, was stopped, had a
/// slot edited or its view left. A pane whose session does not fit starts nothing and
/// opens the dialog, with that pane's session as what was refused.
#[test]
fn panes_hold_one_session_each_while_their_run_lives() {
    let (probe, mut a) = lab_app(64 * GIB);
    let free = |n: u64| probe.update(|i| i.available_bytes = Some(n));
    let dense = session_bytes(&a, "tiny-dense", 0);
    a.max_tokens = 8;
    a.input.set("the wired is");

    // the playground: one pane
    key(&mut a, KeyCode::Char('1'));
    select_model(&mut a, "tiny-dense");
    key(&mut a, KeyCode::Enter);
    assert!(a.running());
    wait(&mut a);
    assert!(a.panes[0].gen_count() > 0);
    await_sessions(&mut a, true, &[], "the playground run ended");

    // the arena: one per pane, the same model twice included
    key(&mut a, KeyCode::Char('2'));
    assert_eq!(a.view, View::Arena);
    a.arena_set_model(0, "tiny-dense");
    a.arena_set_model(1, "tiny-moe");
    a.arena_add("tiny-dense");
    key(&mut a, KeyCode::Enter);
    assert!(a.running() && a.mem_warn.is_none(), "{}", a.status);
    wait(&mut a);
    assert!(a.panes[..3].iter().all(|p| p.gen_count() > 0));
    await_sessions(&mut a, true, &[], "the arena run ended");

    // the next three runs are ended from outside while they go: paced at the models' N64
    // speeds they are still being shown a second after their start has answered
    a.n64_pace = true;
    a.max_tokens = 32;
    let going = |a: &mut App| {
        lab_wait(a, "the run is going", |a| a.arena_ui.run.is_some() || !a.running());
        assert!(a.running(), "the run is still being shown: {}", a.status);
    };
    // stopped by the user
    key(&mut a, KeyCode::Enter);
    going(&mut a);
    key(&mut a, KeyCode::Esc);
    assert!(!a.running());
    await_sessions(&mut a, false, &[], "the run was stopped");
    // stopped before its start has answered
    key(&mut a, KeyCode::Enter);
    assert!(a.running());
    key(&mut a, KeyCode::Esc);
    assert!(!a.running());
    await_sessions(&mut a, true, &[], "the start was given up");
    // whether the start had made its run or not, the app's client is left with none: not
    // the one the panes showed before either, which the start would have closed
    lab_wait(&mut a, "the start that was given up has answered", |a| a.ctx.runs.of_client(crate::tui::client::CLIENT).is_empty());
    // a slot given another model
    key(&mut a, KeyCode::Enter);
    going(&mut a);
    a.arena_set_model(2, "tiny-moe");
    assert!(!a.running() && a.arena_ui.run.is_none(), "the run is closed with its panes: {}", a.status);
    await_sessions(&mut a, false, &[], "a slot changed its model");
    // the view left
    key(&mut a, KeyCode::Enter);
    going(&mut a);
    key(&mut a, KeyCode::Char('1'));
    assert_eq!(a.view, View::Playground);
    assert!(!a.running());
    await_sessions(&mut a, false, &[], "the arena was left");
    a.n64_pace = false;
    a.max_tokens = 8;

    // two panes on one model, room for one session: the model is loaded already, so it
    // is the second pane's session the governor refuses. (A start that is refused releases
    // the models nobody uses and is tried once more, and what that frees is room. Here it
    // frees nothing: both models are in use, held as a chat would hold them.)
    key(&mut a, KeyCode::Char('2'));
    a.arena_remove(2);
    a.arena_set_model(1, "tiny-dense");
    let in_use = ["tiny-dense", "tiny-moe"].map(|id| a.ctx.load(&a.entry(id).unwrap().clone()).unwrap());
    free(2 * dense - 1);
    key(&mut a, KeyCode::Enter);
    lab_wait(&mut a, "the refused pane", |a| a.mem_warn.is_some() || !a.running());
    let w = a.mem_warn.as_ref().unwrap_or_else(|| panic!("the second session does not fit: the dialog comes up (status: {}, loaded: {:?})", a.status, a.ctx.loaded()));
    assert!(matches!(w.pending, crate::tui::arena::MemPending::Arena));
    let refusal = w.assessment.as_ref().unwrap();
    assert_eq!(refusal["assessment"]["plan"], "arena pane B on tiny-dense");
    assert_eq!(refusal["assessment"]["needed_bytes"].as_u64(), Some(dense));
    assert!(!a.running() && a.panes.iter().all(|p| p.gen_count() == 0), "nothing was generated");
    await_sessions(&mut a, true, &[], "the refused run holds nothing");
    // "this run" runs it past the check
    key(&mut a, KeyCode::Char('1'));
    assert!(a.running());
    wait(&mut a);
    assert!(a.panes[..2].iter().all(|p| p.gen_count() > 0));
    await_sessions(&mut a, true, &[], "and ended");
    assert_eq!(lab_resources(&a, &scope_of(&a, Some("arena")))["effective_policy"], "enforce", "this run set no lasting scope");
    drop(in_use);
    let _ = std::fs::remove_dir_all(&a.report_dir);
}

/// An export written again under the same ID is loaded again, without a rescan: the
/// views key their handles by directory and file time, and let go of the old weights.
#[test]
fn a_model_exported_again_is_reloaded() {
    let root = lab_tmp("reexport");
    copy_tree(&tiny_root(), &root);
    let probe = Arc::new(FixedProbe::machine(64 * GIB, 64 * GIB, 8));
    let cfg = GovernorConfig { headroom_bytes: Some(0), safety_factor: 1.0, worker_overhead_bytes: 0, probe_ttl_ms: 0, ..Default::default() };
    let mut a = owned(App::with_ctx(Ctx::open_with(root.clone(), Governor::new(probe, cfg, None)).unwrap()).unwrap());
    a.report_dir = root.join("reports");
    select_model(&mut a, "tiny-dense");
    let dir = a.selected().unwrap().dir.clone();
    assert!(dir.starts_with(&root));
    a.max_tokens = 8;
    a.input.set("the wired is");
    // neither a run of the playground nor the chat keeps a handle in the app: the weights
    // they ran on are the ones the context serves for the model as it is on disk
    let served = |a: &App| {
        let e = a.selected().unwrap().clone();
        a.ctx.load(&e).unwrap()
    };
    let run = |a: &mut App| {
        key(a, KeyCode::Enter);
        wait(a);
        assert!(a.panes[0].gen_count() > 0, "{}", a.status);
        a.panes[0].toks.iter().map(|t| (t.stat.id, t.stat.logprob)).collect::<Vec<_>>()
    };
    let first = run(&mut a);
    let m1 = served(&a);
    assert_eq!(run(&mut a), first, "same seed, same weights: the same tokens");
    assert!(Arc::ptr_eq(&m1, &served(&a)), "an unchanged export is not loaded twice");

    reexport(&dir, 1);
    let second = run(&mut a);
    let m2 = served(&a);
    assert!(!Arc::ptr_eq(&m1, &m2), "the new export was loaded");
    assert_ne!(second, first, "and it is the one that ran");
    assert_eq!(a.ctx.loaded().len(), 1, "the context holds the new export only");
    await_sessions(&mut a, true, &[], "the run ended");
    assert_eq!(Arc::strong_count(&m1), 1, "nothing in the app holds the old weights");
    drop(m1);

    // the chat: its session is the core's and runs on the weights the context serves. A
    // session that gave its KV cache back (the view was left) asks for its model again
    // before its next turn, so the export that is on disk then is the one that runs.
    key(&mut a, KeyCode::Char('c'));
    a.chat.conv.cfg.reply_cap = 32;
    say(&mut a, "hello lain");
    let held = session_bytes(&a, "tiny-dense", a.chat.conv.cfg.ctx_cap);
    await_sessions(&mut a, true, &[("tiny-dense", held)], "the chat session");
    assert!(Arc::ptr_eq(&m2, &served(&a)));
    reexport(&dir, 2);
    a.switch_view(View::Playground);
    await_sessions(&mut a, true, &[], "the chat view was left");
    a.switch_view(View::Chat);
    say(&mut a, "hello again");
    let m3 = served(&a);
    assert!(!Arc::ptr_eq(&m2, &m3), "the chat loaded the new export");
    let t = a.chat.conv.turns.last().unwrap();
    assert!(t.notice.is_none() && t.stats.reused == 0, "its KV was primed from scratch");
    await_sessions(&mut a, true, &[("tiny-dense", held)], "one session, on the new export");
    assert_eq!(a.ctx.loaded().len(), 1);
    assert_eq!(Arc::strong_count(&m2), 1, "the old session went with the old weights");
    drop(a);
    let _ = std::fs::remove_dir_all(&root);
}
