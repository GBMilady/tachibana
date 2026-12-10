//! Playground: streaming, live retune, N64 pacing, the pane footer, the model list and its
//! context menu.

use super::support::*;

#[test]
fn playground_streams() {
    let mut a = app();
    a.max_tokens = 96;
    key(&mut a, KeyCode::Enter);
    assert!(a.running());
    wait(&mut a);
    let p = &a.panes[0];
    assert!(p.gen_count() > 0 && p.gen_count() <= 96);
    assert!(p.done.is_some());
    assert!(p.mac_tps > 0.0);
    assert!(!a.busy());
    let text = screen(&mut a, 150, 42);
    println!("{text}");
    // the output's title row names the model and the variant it ran in; the stats row has
    // its figures with their units, three blanks apart and no separator
    let title = text.lines().find(|l| l.contains("  Output  ")).expect("the output's title row");
    assert!(title.contains(&a.panes[0].title) && title.contains(a.quant().label()), "{title}");
    // (right of the column rule: a model's notes may hold a middle dot)
    let stats = text.lines().find(|l| l.contains("tok/s Mac")).and_then(|l| l.split('│').next_back()).expect("the stats row");
    let count = a.panes[0].gen_count();
    assert!(stats.contains(&format!("{:.0} tok/s Mac   ", a.panes[0].mac_tps)) && stats.contains(&format!("   {count} tokens")), "{stats}");
    assert!(!stats.contains('·') && !stats.contains(" tok ·"), "{stats}");
}

/// Pumps the event loop until pane 0 holds `n` generated tokens or the run has ended.
fn until_shown(a: &mut App, n: usize) {
    let t0 = Instant::now();
    while a.panes[0].gen_count() < n && a.running() {
        pump(a);
        std::thread::sleep(Duration::from_millis(2));
        assert!(t0.elapsed() < Duration::from_secs(120), "no {n} tokens in two minutes (status: {})", a.status);
    }
}

/// The run pane 0 shows, as the core has it now (`run_state`).
fn run_now(a: &App) -> Value {
    let run = a.arena_ui.run.clone().expect("the pane shows a run");
    a.client.call(None, "run_state", json!({"run_id": run})).expect("run_state answers")
}

/// With N64 pacing the core samples long before it shows. `q` must act on what is on
/// screen: what was sampled and not shown is dropped, and the run continues under the new
/// mode from there.
#[test]
fn live_retune_under_n64_pacing() {
    let mut a = app();
    if !select_paced(&mut a) {
        println!("SKIP: no runnable model with n64_tps");
        return;
    }
    a.max_tokens = 96;
    key(&mut a, KeyCode::Char('n'));
    key(&mut a, KeyCode::Enter);
    until_shown(&mut a, 5);
    let ahead = run_now(&a)["sides"][0]["pending"].as_u64().unwrap_or(0);
    if !a.running() || ahead < 3 {
        println!("SKIP: generation stopped after {} tokens ({ahead} waiting to be shown)", a.panes[0].toks.len());
        return;
    }
    assert!(a.busy() && a.running(), "the run goes on while it is being shown");
    let head: Vec<u32> = a.panes[0].toks.iter().map(|t| t.stat.id).collect();
    let prompt_len = a.panes[0].prime.expect("the prompt was fed").0;
    let was_qat = a.qat;
    key(&mut a, KeyCode::Char('q'));
    assert_ne!(a.qat, was_qat);
    assert!(a.running(), "generation continues under the new mode");
    // the mark is where the run was when the key was pressed: at most a token or two past
    // what this test had seen, far from the tokens that were waiting
    let t0 = Instant::now();
    while !a.panes[0].toks.iter().any(|t| t.marker) {
        pump(&mut a);
        assert!(t0.elapsed() < Duration::from_secs(60), "no marker (status: {})", a.status);
    }
    let at = a.panes[0].toks.iter().position(|t| t.marker).unwrap();
    assert!(at >= head.len() && at < head.len() + ahead as usize, "buffered tokens dropped, marker appended: {at} tokens kept of {} seen and {ahead} waiting", head.len());
    // the rest at once: the pace control reaches a run that is going
    key(&mut a, KeyCode::Char('n'));
    wait(&mut a);
    let p = &a.panes[0];
    let ids: Vec<u32> = p.toks.iter().filter(|t| !t.marker).map(|t| t.stat.id).collect();
    assert_eq!(&ids[..head.len()], &head[..], "shown tokens are kept");
    assert_eq!(p.prime.unwrap().0, prompt_len + at, "KV cache re-primed from prompt + shown tokens");
    assert!(p.gen_count() <= 96);
    assert!(p.sub.contains(a.quant().label()));
    assert_eq!(p.toks.iter().filter(|t| t.marker).count(), 1);
    println!("{}", screen(&mut a, 150, 30));
}

#[test]
fn live_retune_mid_stream_without_pacing() {
    let mut a = app();
    a.max_tokens = 400;
    key(&mut a, KeyCode::Enter);
    let t0 = Instant::now();
    while a.panes[0].gen_count() < 12 && a.running() {
        pump(&mut a);
        assert!(t0.elapsed() < Duration::from_secs(60));
    }
    if !a.running() {
        println!("SKIP: generation ended before the toggle ({} tokens)", a.panes[0].gen_count());
        return;
    }
    let before = a.panes[0].gen_count();
    key(&mut a, KeyCode::Char('q'));
    wait(&mut a);
    let p = &a.panes[0];
    assert!(p.toks.iter().any(|t| t.marker));
    assert!(p.gen_count() >= before && p.gen_count() <= 400);
    assert!(p.done.is_some());
}

#[test]
fn esc_stops_a_paced_reveal() {
    let mut a = app();
    if !select_paced(&mut a) {
        println!("SKIP: no runnable model with n64_tps");
        return;
    }
    a.max_tokens = 48;
    key(&mut a, KeyCode::Char('n'));
    key(&mut a, KeyCode::Enter);
    until_shown(&mut a, 3);
    let ahead = run_now(&a)["sides"][0]["pending"].as_u64().unwrap_or(0);
    if !a.running() || ahead < 3 {
        println!("SKIP: generation stopped after {} tokens ({ahead} waiting to be shown)", a.panes[0].toks.len());
        return;
    }
    let seen = a.panes[0].toks.len();
    key(&mut a, KeyCode::Esc);
    // the pane keeps what the run had shown when it was stopped; what waited is gone
    let now = run_now(&a);
    let kept = a.panes[0].toks.len();
    assert!(kept >= seen && kept < seen + ahead as usize, "{kept} tokens kept of {seen} seen and {ahead} waiting");
    assert_eq!((now["state"].as_str(), now["sides"][0]["generated"].as_u64(), now["sides"][0]["pending"].as_u64()), (Some("stopped"), Some(kept as u64), Some(0)), "the pane holds what the stopped run holds");
    assert_eq!(a.panes[0].done, Some(StopReason::Cancelled));
    assert!(!a.busy());
}

#[test]
fn n64_pacing_reveals_at_model_speed() {
    let mut a = app();
    if !select_paced(&mut a) {
        println!("SKIP: no runnable model with n64_tps");
        return;
    }
    a.max_tokens = 64;
    key(&mut a, KeyCode::Char('n'));
    key(&mut a, KeyCode::Enter);
    let start = Instant::now();
    // generation is long done before the paced display is
    until_shown(&mut a, 1);
    let side = run_now(&a)["sides"][0].clone();
    assert!(side["pending"].as_u64().unwrap_or(0) > 0, "paced display lags generation ({} shown, {} waiting)", side["generated"], side["pending"]);
    // the pane knows how far behind it is, and its stats row says so: shown/sampled
    let (shown, sampled) = (a.panes[0].gen_count(), a.panes[0].sampled());
    assert!(a.panes[0].queued > 0 && sampled > shown, "{shown} shown of {sampled}");
    let text = screen(&mut a, 150, 42);
    assert!(text.contains(&format!("{shown}/{sampled} tokens")), "{text}");
    // (drained only: the pace is the core's, no tick of the app makes it)
    wait_job(&mut a);
    let p = &a.panes[0];
    let tps = p.n64_tps.expect("model has n64_tps");
    let total = p.toks.len();
    let secs = start.elapsed().as_secs_f64();
    println!("N64 pacing: {total} tokens at {tps} tok/s, shown in {:.2}s", secs);
    assert!(secs > 0.3 * total as f64 / tps, "reveal was not paced");
}

#[test]
fn model_context_menu_and_compact_browser() {
    let mut a = app();
    let ids = runnable_ids(&a);
    let i = a.entries.iter().position(|e| e.id == ids[ids.len() - 1]).unwrap();
    right_click(&mut a, &Hit::Model(i));
    assert!(a.ctx_menu.is_some() && a.sel == i);
    let text = screen(&mut a, W, H);
    assert!(text.contains("Run here") && text.contains("Add to arena") && text.contains("Open in chat") && text.contains("Show config"));
    // show config
    click(&mut a, &Hit::CtxItem(3));
    assert!(a.ctx_menu.is_none() && a.config_view.is_some());
    let text = screen(&mut a, W, H);
    assert!(text.contains("Config  ") && text.contains("\"n_layers\"") && text.contains(&ids[ids.len() - 1]), "{text}");
    key(&mut a, KeyCode::Esc);
    assert!(a.config_view.is_none());
    // from the keyboard: Space, arrows, Enter
    key(&mut a, KeyCode::Char(' '));
    assert!(a.ctx_menu.is_some());
    key(&mut a, KeyCode::Down);
    key(&mut a, KeyCode::Enter);
    assert_eq!(a.view, View::Arena);
    assert_eq!(a.arena.last().map(|s| s.model.clone()), Some(ids[ids.len() - 1].clone()), "added to the arena");
    // open in chat
    key(&mut a, KeyCode::Char(' '));
    click(&mut a, &Hit::CtxItem(2));
    assert_eq!((a.view, a.focus), (View::Chat, Focus::Prompt));
    // a click outside closes it; run here runs
    a.switch_view(View::Playground);
    a.max_tokens = 8;
    key(&mut a, KeyCode::Char(' '));
    let _ = screen(&mut a, W, H);
    mouse(&mut a, MouseEventKind::Down(MouseButton::Left), W - 3, H - 8);
    assert!(a.ctx_menu.is_none() && !a.running());
    right_click(&mut a, &Hit::Model(i));
    click(&mut a, &Hit::CtxItem(0));
    assert!(a.running());
    wait(&mut a);
    assert_eq!(a.panes[0].model_id, ids[ids.len() - 1]);

    // the browser: the list cuts a name that is too long for its column, and the detail of
    // the highlighted model has it whole; one line per model when rows are short
    let mut a = app();
    let (at, long) = a.entries.iter().map(|e| e.display_name.clone()).enumerate().max_by_key(|(_, n)| n.len()).unwrap();
    a.sel = at;
    let text = screen(&mut a, W, H);
    let detail = text.lines().skip_while(|l| !l.contains("─ Detail ─")).map(|l| l.chars().skip(3).take(34).collect::<String>().trim().to_string()).collect::<Vec<_>>().join(" ");
    assert!(detail.contains(&long), "the detail has the longest name whole, wrapped: {long:?} in {detail:?}");
    let proto = a.entries[0].clone();
    a.entries = (0..40)
        .map(|i| {
            let mut e = proto.clone();
            e.id = format!("m{i}");
            e
        })
        .collect();
    let rows = count_hits(&mut a, |h| matches!(h, Hit::Model(_)));
    let roomy = count_hits(&mut app(), |h| matches!(h, Hit::Model(_)));
    assert!(rows > 20 && rows > roomy, "{rows} models on screen in the compact list");
}

/// Footers keep their most important parts when the pane is narrow.
#[test]
fn footers_drop_the_least_important_first() {
    let st = ratatui::style::Style::default();
    let seg = |p: u8, t: &str| (p, vec![ratatui::text::Span::styled(t.to_string(), st)]);
    let text = |spans: Vec<ratatui::text::Span>| spans.iter().map(|s| s.content.as_ref()).collect::<String>();
    let segs = || vec![seg(0, "speed"), seg(3, " n64"), seg(1, " count"), seg(5, " prompt-timing"), seg(2, " stop")];
    assert_eq!(text(widgets::fit_parts_gap(segs(), 80, 0, st)), "speed n64 count prompt-timing stop");
    assert_eq!(text(widgets::fit_parts_gap(segs(), 20, 0, st)), "speed n64 count stop");
    assert_eq!(text(widgets::fit_parts_gap(segs(), 16, 0, st)), "speed count stop");
    assert_eq!(text(widgets::fit_parts_gap(segs(), 5, 0, st)), "speed");
    // on a real pane: the speed and the count survive a narrow arena pane
    let mut a = app();
    a.max_tokens = 16;
    a.mem_exit_ok = true;
    key(&mut a, KeyCode::Char('2'));
    key(&mut a, KeyCode::Enter);
    wait(&mut a);
    let text = screen(&mut a, 100, 30);
    assert!(text.contains("tok/s Mac") && text.contains("16 tok"), "{text}");
}

// ---- the redesigned view: its grid, its title and stats rows, the prompt, the model list
// and the inspector. These run on the hermetic root with made-up output.

fn frame(a: &mut App, w: u16, h: u16) -> ratatui::buffer::Buffer {
    let mut t = Terminal::new(TestBackend::new(w, h)).unwrap();
    t.draw(|f| ui::draw(f, a)).unwrap();
    t.backend().buffer().clone()
}

fn row(buf: &ratatui::buffer::Buffer, y: u16) -> String {
    (0..buf.area.width).map(|x| buf[(x, y)].symbol().to_string()).collect()
}

/// The playground on the hermetic root.
fn playground() -> App {
    let (_probe, mut a) = lab_app(64 * GIB);
    a.switch_view(View::Playground);
    a
}

/// Output as a finished run leaves it, without a model.
fn fake_run(a: &mut App) {
    let p = &mut a.panes[0];
    p.active = true;
    p.title = "k4-MoE (Phase 1 A10)".into();
    p.sub = "N64-QAT · k=4".into();
    p.model_id = "k4".into();
    p.prefix = vec![("The Wired is".into(), false)];
    p.done = Some(StopReason::MaxTokens);
    p.mac_tps = 968.0;
    p.n64_tps = Some(42.1);
    p.prime = Some((9, 0.009, 0));
    for n in 0..32u32 {
        let stat = TokenStat { id: n, logprob: -((n % 7) as f32), entropy: 1.5, rank: 0 };
        p.toks.push(Tok { text: " word".into(), stat, special: false, marker: false });
    }
}

/// A click on a region of the frame drawn at this size (`support::click` draws at 150x46,
/// where there is no third column).
fn click_at(a: &mut App, w: u16, h: u16, want: &Hit, button: MouseButton) {
    let _ = frame(a, w, h);
    let r = a.regions.borrow().find(want).unwrap_or_else(|| panic!("no region for {want:?} at {w}x{h}"));
    mouse(a, MouseEventKind::Down(button), r.x + r.width / 2, r.y);
}

fn overlap(a: Rect, b: Rect) -> bool {
    a.x < b.x + b.width && b.x < a.x + a.width && a.y < b.y + b.height && b.y < a.y + a.height
}

/// Section 4 of the design: the columns of the playground at the three drawn sizes and at
/// the boundaries between them, with the numbers of its table: the pick column is 28, 37
/// and 58 cells, the output has 9, 15, 26 and 40 rows of 37, 47, 78 and 89 columns, and
/// the inspector is there from 160 columns.
#[test]
fn the_playground_has_the_columns_and_rows_of_the_design() {
    // (frame, pick width, output rows, output columns)
    let sizes: [((u16, u16), u16, u16, u16); 9] =
        [((70, 18), 28, 9, 37), ((80, 24), 28, 15, 47), ((99, 29), 28, 20, 66), ((100, 30), 37, 20, 58), ((120, 36), 37, 26, 78), ((159, 40), 37, 30, 100), ((160, 40), 37, 30, 70), ((179, 50), 37, 40, 89), ((200, 50), 58, 40, 89)];
    for ((w, h), pick_w, out_rows, out_cols) in sizes {
        let mut a = playground();
        fake_run(&mut a);
        a.input.set("The Wired is not merely a network of");
        let buf = frame(&mut a, w, h);
        let at = format!("{w}x{h}");
        let body = a.layout.body;
        let reg = a.regions.borrow();
        // the three panes, inside the body, side by side or one under the other
        let panes: Vec<Rect> = [Focus::Normal, Focus::Output, Focus::Prompt].into_iter().map(|p| reg.pane_of(p).unwrap_or_else(|| panic!("{at}: no pane {p:?}"))).collect();
        for (i, p) in panes.iter().enumerate() {
            assert!(p.y >= body.y && p.bottom() <= body.bottom() && p.right() <= body.right(), "{at}: {p:?} leaves the body {body:?}");
            assert!(panes[i + 1..].iter().all(|q| !overlap(*p, *q)), "{at}: panes overlap: {panes:?}");
        }
        let (pick, out, prompt) = (panes[0], panes[1], panes[2]);
        assert_eq!((pick.x, pick.width, pick.height), (1, pick_w, body.height), "{at}: the pick column");
        // its rule: `│` down the body, joined to the tab rule and to the header rules
        let rule = pick.right();
        assert_eq!(buf[(rule, body.y - 1)].symbol(), "┬", "{at}");
        for y in body.y..body.bottom() {
            assert!(["│", "├", "┤", "┼"].contains(&buf[(rule, y)].symbol()), "{at}: row {y} of the column rule is {:?}", buf[(rule, y)].symbol());
        }
        assert_eq!((out.x, prompt.x, out.bottom(), prompt.bottom()), (rule + 1, rule + 1, prompt.y, body.bottom()), "{at}: the work column");
        // the output: a title row, the text, a stats row; the prompt: its rule and one row
        let text = reg.scrolls.iter().find(|(_, s)| matches!(s, Scroll::Pane(0, _))).map(|(r, _)| *r).unwrap();
        assert_eq!((text.x, text.y, text.height, text.width), (out.x + 2, out.y + 1, out_rows, out_cols), "{at}: the output's text");
        assert_eq!((out.height, prompt.height), (out_rows + 2, 2), "{at}");
        assert!(row(&buf, out.y).contains("  Output  ") && row(&buf, out.bottom() - 1).contains("tok/s Mac") && row(&buf, prompt.y).contains("─ Prompt  raw completion ─"), "{at}");
        // the third column: from 160, with the sampling values as rows; below, none
        let inspector = reg.hits.iter().find(|(r, hit)| matches!(hit, Hit::Strip("sampling.temperature")) && r.y < a.layout.strip.y).map(|(r, _)| *r);
        match inspector {
            Some(r) => {
                assert!(w >= 160, "{at}: an inspector below 160 columns");
                assert_eq!((r.x, r.right()), (w - 47, w - 2), "{at}: the inspect column is 46 cells with a margin");
                assert_eq!(buf[(r.x - 1, body.y - 1)].symbol(), "┬", "{at}");
                assert!(out.right() < r.x && row(&buf, body.y).contains("Run settings"), "{at}");
            }
            None => assert!(w < 160 && out.right() == w, "{at}: no inspector"),
        }
        // every region the view recorded is inside the frame
        for r in reg.hits.iter().map(|(r, _)| *r).chain(reg.tips.iter().map(|(r, _)| *r)).chain(reg.scrolls.iter().map(|(r, _)| *r)) {
            assert!(r.right() <= w && r.bottom() <= h, "{at}: {r:?} leaves the frame");
        }
    }
}

/// The output's title row has the flag marks of a finished run (`+ good   - bad`, their
/// signs alone where the title needs the room), the stats row keeps speed, token count and
/// the N64 rate before the stop reason and the prompt timing, and an idle output says one
/// line.
#[test]
fn the_output_has_its_title_its_flag_marks_and_its_stats() {
    let mut a = playground();
    let idle = screen(&mut a, 120, 36);
    assert!(idle.contains("Pick a model and press Run."), "{idle}");
    for gone in ["F1 menu ", "cycle the built-in prompts", "↔", "▶", "OUTPUT", "MODELS", "DETAIL", "RAW COMPLETION", "[+]", "[-]"] {
        assert!(!idle.contains(gone), "{gone:?} is still on screen:\n{idle}");
    }
    assert!(!has(&mut a, &Hit::FlagPane { pane: 0, good: true }), "nothing to flag before a run");
    fake_run(&mut a);
    // 120 columns: the model's full name, the marks in words, every figure but the last
    let buf = frame(&mut a, 120, 36);
    let out = a.regions.borrow().pane_of(Focus::Output).unwrap();
    let title = row(&buf, out.y);
    assert!(title.contains("  Output  k4-MoE (Phase 1 A10)  N64-QAT  k=4 ") && title.trim_end().ends_with("+ good   - bad"), "{title:?}");
    assert_eq!(row(&buf, out.bottom() - 1).trim_end().split('│').next_back().unwrap(), "  968 tok/s Mac   42.1 tok/s N64   32 tokens   max tokens   prompt 9 tok in 9 ms");
    // the marks are regions with their balloons, on the title row
    for good in [true, false] {
        let reg = a.regions.borrow();
        let r = reg.find(&Hit::FlagPane { pane: 0, good }).expect("a flag mark");
        assert_eq!((r.y, r.width), (out.y, if good { 6 } else { 5 }));
        assert_eq!(reg.tip_at(r.x, r.y).map(|(t, _)| t), Some(Tip::Action(if good { "flags.good" } else { "flags.bad" })));
    }
    // 80 columns: the model's short name, the marks whole, the stop reason gives way
    let buf = frame(&mut a, 80, 24);
    let out = a.regions.borrow().pane_of(Focus::Output).unwrap();
    assert!(row(&buf, out.y).trim_end().ends_with("│  Output  k4-MoE  N64-QAT  k=4     + good   - bad"), "{:?}", row(&buf, out.y));
    assert!(row(&buf, out.bottom() - 1).trim_end().ends_with("│  968 tok/s Mac   42.1 tok/s N64   32 tokens"), "{:?}", row(&buf, out.bottom() - 1));
    // 70 columns: the signs alone, clear of the title; the N64 rate gives way too
    let buf = frame(&mut a, 70, 18);
    let out = a.regions.borrow().pane_of(Focus::Output).unwrap();
    assert!(row(&buf, out.y).trim_end().ends_with("│  Output  k4-MoE  N64-QAT  k=4     +  -"), "{:?}", row(&buf, out.y));
    assert!(row(&buf, out.bottom() - 1).trim_end().ends_with("│  968 tok/s Mac   32 tokens"), "{:?}", row(&buf, out.bottom() - 1));
    assert_eq!(a.regions.borrow().find(&Hit::FlagPane { pane: 0, good: false }).map(|r| r.width), Some(1));
    // with the log-prob colours on, their legend is the right end of the stats row
    a.heat = true;
    let buf = frame(&mut a, 120, 36);
    let out = a.regions.borrow().pane_of(Focus::Output).unwrap();
    assert!(row(&buf, out.bottom() - 1).trim_end().ends_with("│  968 tok/s Mac   42.1 tok/s N64   32 tokens              p 0.5+ 0.1+ 0.01+ less"), "{:?}", row(&buf, out.bottom() - 1));
    // a flag shows on the mark without colour: the one that was given is bold, the other dim
    a.panes[0].flagged = Some("good");
    a.depth = crate::tui::theme::Depth::None;
    let buf = frame(&mut a, 120, 36);
    let reg = a.regions.borrow();
    let (g, b) = (reg.find(&Hit::FlagPane { pane: 0, good: true }).unwrap(), reg.find(&Hit::FlagPane { pane: 0, good: false }).unwrap());
    use ratatui::style::Modifier;
    assert!(buf[(g.x, g.y)].modifier.contains(Modifier::BOLD) && buf[(b.x, b.y)].modifier.contains(Modifier::DIM));
}

/// The prompt wraps at blanks to as many rows as it needs, three at most, and one in a
/// frame too short for more; at rest it shows its beginning and while it is edited the rows
/// around the cursor; a click finds the character under it on any row; a newline is drawn
/// as `¶`.
#[test]
fn the_prompt_wraps_to_three_rows_and_a_click_finds_the_cursor() {
    let mut a = playground();
    let words = "alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu nu xi omicron pi rho sigma tau upsilon phi chi psi omega";
    // one row when it fits, and the output has the rest
    a.input.set("alpha beta");
    let _ = frame(&mut a, 100, 30);
    assert_eq!(a.regions.borrow().pane_of(Focus::Prompt).unwrap().height, 2);
    // 123 characters in 58 columns: three rows, all of it, nothing cut
    a.input.set(words);
    let buf = frame(&mut a, 100, 30);
    let prompt = a.regions.borrow().pane_of(Focus::Prompt).unwrap();
    assert_eq!(prompt.height, 4, "the header rule and three rows");
    let shown: String = (1..4).map(|i| row(&buf, prompt.y + i).chars().skip(prompt.x as usize + 2).collect::<String>().trim_end().to_string() + " ").collect();
    assert_eq!(shown.trim_end(), words, "the rows end at blanks and hold the whole prompt");
    // a frame of 24 rows keeps one row, so that the output has its fifteen: the prompt's
    // beginning, and the mark that it goes on
    for (w, h, rows) in [(80u16, 24u16, 15u16), (70, 18, 9)] {
        let buf = frame(&mut a, w, h);
        let prompt = a.regions.borrow().pane_of(Focus::Prompt).unwrap();
        let one = row(&buf, prompt.y + 1);
        assert!(prompt.height == 2 && one.contains("  alpha beta gamma") && one.trim_end().ends_with(" …"), "{w}x{h}: {one:?}");
        assert_eq!(a.regions.borrow().scrolls.iter().find(|(_, s)| matches!(s, Scroll::Pane(0, _))).map(|(r, _)| r.height), None, "{w}x{h}: an idle output records no scroll");
        assert_eq!(a.regions.borrow().pane_of(Focus::Output).unwrap().height, rows + 2, "{w}x{h}: the output keeps its rows");
    }
    // a click on the second row of three puts the cursor on the character under it
    let _ = frame(&mut a, 100, 30);
    let rows: Vec<(Rect, usize)> = {
        let reg = a.regions.borrow();
        let mut v: Vec<(Rect, usize)> = reg.hits.iter().filter_map(|(r, h)| if let Hit::Input { which: InputBox::Prompt, skipped, .. } = h { Some((*r, *skipped)) } else { None }).collect();
        v.sort_by_key(|(r, s)| (r.y, *s));
        v
    };
    let (second, before) = *rows.iter().find(|(r, _)| r.y == prompt_row(&a, 2)).expect("a region on the second row");
    assert!(before > 30, "the second row starts after the first: {before}");
    mouse(&mut a, MouseEventKind::Down(MouseButton::Left), second.x + 4, second.y);
    assert_eq!((a.focus, a.input.cursor), (Focus::Prompt, before + 4));
    assert_eq!(&words[a.input.cursor..a.input.cursor + 3], &row(&frame(&mut a, 100, 30), second.y).chars().skip(second.x as usize + 4).take(3).collect::<String>());
    // right of the last row: the end of the text
    let _ = frame(&mut a, 100, 30);
    let last_y = prompt_row(&a, 3);
    mouse(&mut a, MouseEventKind::Down(MouseButton::Left), 98, last_y);
    assert_eq!(a.input.cursor, words.len());
    // while it is edited the terminal's cursor is in the box, on the row the cursor is on,
    // and the box is on the raised surface
    let mut t = Terminal::new(TestBackend::new(100, 30)).unwrap();
    t.draw(|f| ui::draw(f, &mut a)).unwrap();
    assert_eq!(t.get_cursor_position().unwrap().y, last_y);
    assert_eq!(t.backend().buffer()[(second.x, last_y)].bg, crate::tui::theme::color(Role::Raised));
    // in the short frame the one row is the row the cursor is on
    let buf = frame(&mut a, 80, 24);
    let prompt = a.regions.borrow().pane_of(Focus::Prompt).unwrap();
    assert!(prompt.height == 2 && row(&buf, prompt.y + 1).trim_end().ends_with("omega"), "{:?}", row(&buf, prompt.y + 1));
    // a prompt of more rows than fit: the rows around the cursor while editing
    a.input.set(&format!("{words} {words}"));
    let buf = frame(&mut a, 100, 30);
    let prompt = a.regions.borrow().pane_of(Focus::Prompt).unwrap();
    assert!(prompt.height == 4 && row(&buf, prompt.bottom() - 1).trim_end().ends_with("omega"), "{:?}", row(&buf, prompt.bottom() - 1));
    // a newline and a tab on one row each: `¶`, and a blank
    a.input.set("one line\nand a second\twith a tab");
    let buf = frame(&mut a, 100, 30);
    let prompt = a.regions.borrow().pane_of(Focus::Prompt).unwrap();
    assert!(row(&buf, prompt.y + 1).contains("  one line¶") && row(&buf, prompt.y + 2).contains("  and a second with a tab"), "{:?}", row(&buf, prompt.y + 1));
    // the header rule: the name, what kind of prompt it is, the built-in prompt it holds
    key(&mut a, KeyCode::Esc);
    a.preset_idx = None;
    let head = row(&frame(&mut a, 100, 30), prompt.y);
    assert!(head.contains("├─ Prompt  raw completion ──") && head.trim_end().ends_with("── no preset ─"), "{head:?}");
    if let Some(p) = a.presets.first().map(|p| p.id.clone()) {
        a.preset_idx = Some(0);
        assert!(row(&frame(&mut a, 100, 30), prompt.y).trim_end().ends_with(&format!(" preset {p} ─")));
    }
    a.input.set("");
    let buf = frame(&mut a, 100, 30);
    let prompt = a.regions.borrow().pane_of(Focus::Prompt).unwrap();
    assert!(row(&buf, prompt.y + 1).contains("  type a prompt"));
    assert_eq!(a.regions.borrow().tip_at(prompt.x + 3, prompt.y).map(|(t, _)| t), Some(Tip::Action("prompt.edit")));
}

/// The screen row of row `n` (from 1) of the prompt's text in the last frame.
fn prompt_row(a: &App, n: u16) -> u16 {
    a.regions.borrow().pane_of(Focus::Prompt).unwrap().y + n
}

/// The model list: a name line and a line of figures per model where the detail still fits
/// whole, else one line per model; the cursor row has the caret and is filled, raised when
/// another pane has the keyboard; the detail wraps and cuts nothing; in the arena a row
/// shows the letters of the slots its model is in.
#[test]
fn the_model_list_has_its_cursor_row_its_detail_and_its_slot_letters() {
    use ratatui::style::Modifier;
    let mut a = playground();
    let n = a.entries.len();
    assert!(n >= 2, "the hermetic root has models");
    let buf = frame(&mut a, 120, 36);
    let pick = a.regions.borrow().pane_of(Focus::Normal).unwrap();
    assert!(row(&buf, pick.y).starts_with(&format!(" ▸ Models  {n} ")), "{:?}", row(&buf, pick.y));
    // every model is a row with the balloon of the model actions; two lines each here
    for i in 0..n {
        let reg = a.regions.borrow();
        let r = reg.find(&Hit::Model(i)).unwrap();
        assert_eq!((r.x, r.width, r.height), (pick.x, pick.width, 2));
        assert_eq!(reg.tip_at(r.x + 2, r.y).map(|(t, _)| t), Some(Tip::Action("model.actions")));
    }
    // the cursor row: the caret, and the fill of the list that has the keyboard
    a.depth = crate::tui::theme::Depth::None;
    let buf = frame(&mut a, 120, 36);
    let cur = a.regions.borrow().find(&Hit::Model(a.sel)).unwrap();
    assert_eq!(buf[(cur.x, cur.y)].symbol(), "▸");
    assert!(buf[(cur.x + 2, cur.y)].modifier.contains(Modifier::REVERSED), "filled while the list has the focus");
    key(&mut a, KeyCode::Tab);
    assert_eq!(a.focus, Focus::Output);
    let buf = frame(&mut a, 120, 36);
    assert_eq!(buf[(cur.x, cur.y)].symbol(), "▸");
    assert!(!buf[(cur.x + 2, cur.y)].modifier.contains(Modifier::REVERSED), "only raised when another pane has it");
    assert!(row(&buf, pick.y).starts_with("   Models") && row(&buf, pick.y).contains("│▸ Output"), "the caret moved to the output's title: {:?}", row(&buf, pick.y));
    // the detail: under its header rule, which meets the column rule; nothing is cut
    let e = a.entries[a.sel].clone();
    let text = screen(&mut a, 120, 36);
    let detail: Vec<String> = text.lines().skip_while(|l| !l.starts_with(" ─ Detail ─")).map(|l| l.chars().take(pick.right() as usize).collect()).collect();
    assert!(detail[0].ends_with('─') && text.lines().any(|l| l.starts_with(" ─ Detail ─") && l.chars().nth(pick.right() as usize) == Some('┤')), "{:?}", detail[0]);
    let all = detail[1..].join("\n");
    assert!(all.contains(&format!("   id     {}", e.id)) && all.contains("   family ") && all.contains("   shape  "), "{all}");
    assert!(!all.contains('…'), "the detail wraps and cuts nothing:\n{all}");
    // a narrow, short frame: one line per model, the cursor row keeps its figures
    let _ = frame(&mut a, 70, 18);
    for i in 0..n {
        assert_eq!(a.regions.borrow().find(&Hit::Model(i)).map(|r| r.height), Some(if i == a.sel { 2 } else { 1 }), "model {i}");
    }
    // the arena: the letters of the slots a model is in, before its badge
    key(&mut a, KeyCode::Char('2'));
    let ids: Vec<String> = a.arena.iter().map(|s| s.model.clone()).collect();
    let buf = frame(&mut a, 120, 36);
    for (slot, id) in ids.iter().enumerate().take(2) {
        let i = a.entries.iter().position(|e| &e.id == id).unwrap();
        let r = a.regions.borrow().find(&Hit::Model(i)).unwrap();
        let letters: String = ids.iter().enumerate().filter(|(_, x)| *x == id).map(|(s, _)| crate::tui::arena::slot_label(s)).collect();
        assert!(row(&buf, r.y).chars().take(pick.right() as usize).collect::<String>().contains(&format!(" {letters} ")), "slot {slot}: {:?}", row(&buf, r.y));
    }
    // a root with no model: the list says so, in the playground at any size and in the arena
    // wherever it has a pick column (below 100 columns the arena's model list is a popup,
    // which the arena's own tests cover: there the frame only has to draw)
    for view in [View::Playground, View::Arena] {
        let mut a = playground();
        a.switch_view(view);
        a.entries.clear();
        a.sel = 0;
        for (w, h) in [(70u16, 18u16), (120, 36), (200, 50)] {
            let text = screen(&mut a, w, h);
            if view == View::Arena && w < 100 {
                assert!(!text.contains("Models  0"), "{view:?} {w}x{h}: no pick column below 100 columns\n{text}");
                continue;
            }
            // the playground opens on its model list, the arena on its panes
            let title = if view == View::Arena { "   Models  0" } else { " ▸ Models  0" };
            assert!(text.contains(title) && text.contains("   × no models found") && !text.contains("─ Detail"), "{view:?} {w}x{h}:\n{text}");
        }
    }
}

/// From 160 columns the sampling values are rows of the inspector: one per control of the
/// strip, named and keyed from the action table, each the strip control of its action (a
/// click steps it, a right click steps back); under them the run in the output, the legend
/// of the log-prob colours and the flag marks.
#[test]
fn the_inspector_has_the_sampling_values_as_rows_that_act() {
    let mut a = playground();
    a.sel = a.entries.iter().position(|e| e.is_moe() && e.runnable()).unwrap_or(0);
    let text = screen(&mut a, 160, 40);
    let mut ids: Vec<&'static str> = a.sampling_items().iter().map(|it| it.id).collect();
    ids.push("sampling.seed_random");
    for id in &ids {
        let row = a.action(id).unwrap_or_else(|| panic!("{id} is a row of the action table"));
        let label: String = row.label.chars().take(25).collect();
        let line = text.lines().find(|l| l.contains(&format!("│  {label}"))).unwrap_or_else(|| panic!("no row for {id} ({label}):\n{text}"));
        assert!(line.trim_end().ends_with(&crate::tui::keymap::keys_shown(row.keys, row.back.is_some())), "{id}: its keys end the row: {line:?}");
        let reg = a.regions.borrow();
        let r = reg.find(&Hit::Strip(id)).unwrap();
        assert!(r.x >= 160 - 47 && r.y < a.layout.strip.y, "{id}: its row is in the inspect column");
        assert_eq!(reg.tip_at(r.x + 2, r.y).map(|(t, _)| t), Some(Tip::Action(id)));
    }
    // a row is the control: left click forward, right click back, as the key does
    let t0 = a.temperature;
    click_at(&mut a, 160, 40, &Hit::Strip("sampling.temperature"), MouseButton::Left);
    assert!((a.temperature - (t0 + 0.1)).abs() < 1e-4);
    click_at(&mut a, 160, 40, &Hit::Strip("sampling.temperature"), MouseButton::Right);
    assert!((a.temperature - t0).abs() < 1e-4);
    let (qat, random) = (a.qat, a.seed_random[0]);
    click_at(&mut a, 160, 40, &Hit::Strip("sampling.precision"), MouseButton::Left);
    click_at(&mut a, 160, 40, &Hit::Strip("sampling.seed_random"), MouseButton::Left);
    assert_eq!((a.qat, a.seed_random[0]), (!qat, !random));
    assert!(screen(&mut a, 160, 40).contains(if a.qat { "│  Precision                 N64-QAT" } else { "│  Precision                 FP32" }));
    // a stepper under the pointer shows its arrows, as on the strip
    let r = {
        let _ = frame(&mut a, 160, 40);
        a.regions.borrow().find(&Hit::Strip("sampling.top_p")).unwrap()
    };
    assert!(!screen(&mut a, 160, 40).contains("◂ 0.90 ▸"));
    mouse(&mut a, MouseEventKind::Moved, r.x + 30, r.y);
    assert!(matches!(&a.hover, Some((Tip::Action("sampling.top_p"), _, _))));
    assert!(screen(&mut a, 160, 40).contains("│  Top-p                     ◂ 0.90 ▸ "));
    mouse(&mut a, MouseEventKind::Moved, 2, r.y);
    // the sections under the settings
    let idle = screen(&mut a, 160, 40);
    assert!(idle.contains("├─ This run ─") && idle.contains("│  nothing has run yet") && idle.contains("├─ Log-prob colours  off ─") && idle.contains("├─ Flag this output ─") && idle.contains("│  nothing to flag yet"), "{idle}");
    fake_run(&mut a);
    a.heat = true;
    let ran = screen(&mut a, 160, 40);
    for want in ["│  Model           k4-MoE (Phase 1 A10)", "│  Variant         N64-QAT  k=4", "│  Prompt          9 tokens in 9 ms", "│  Generated       32 tokens", "│  Speed here      968 tok/s Mac", "│  Speed on N64    42.1 tok/s", "│  Stopped at      max tokens", "├─ Log-prob colours  on ─", "│  ■ p above 0.5", "│  ■ below 0.01", "│  + good   - bad", "│  nothing flagged yet"] {
        assert!(ran.contains(want), "{want:?} is missing:\n{ran}");
    }
    // the marks there are the marks of the title row
    let _ = frame(&mut a, 160, 40);
    assert_eq!(a.regions.borrow().hits.iter().filter(|(_, h)| matches!(h, Hit::FlagPane { pane: 0, good: true })).count(), 2);
    // below 160 columns there is no third column, and the strip has the values
    let narrow = screen(&mut a, 159, 40);
    assert!(!narrow.contains("Run settings") && narrow.lines().rev().nth(1).unwrap().contains("temp "), "{narrow}");
}

/// What the other views get from the two functions they borrow (the arena's prompt; the
/// text box of the eval view): each draws in the column it is handed and nowhere else, its
/// first cell the caret column, its text two cells in, its last cell the gutter.
#[test]
fn the_borrowed_prompt_and_text_box_keep_to_the_column_they_are_handed() {
    use crate::tui::playground::{draw_input, draw_prompt, prompt_rows};
    use ratatui::text::Span;
    let mut a = playground();
    a.switch_view(View::Arena);
    a.input.set("The Wired is not merely a network of computers; it is a second layer of reality where");
    let prompt = Rect { x: 10, y: 12, width: 40, height: 3 };
    let input = Rect { x: 10, y: 16, width: 40, height: 2 };
    assert_eq!(prompt_rows(&a, prompt.width), 3, "86 characters in 37 columns");
    let mut edit = LineEdit::default();
    for c in "a message that is longer than the thirty-seven columns of its box".chars() {
        edit.key(&KeyEvent::new(KeyCode::Char(c), KeyModifiers::NONE));
    }
    let mut skipped = 0;
    let mut t = Terminal::new(TestBackend::new(70, 20)).unwrap();
    a.regions.borrow_mut().clear();
    t.draw(|f| {
        draw_prompt(f, &a, prompt);
        skipped = draw_input(f, vec![Span::raw(" Message "), Span::raw("to Lain ")], &edit, true, input, "");
    })
    .unwrap();
    let buf = t.backend().buffer().clone();
    let text = |y: u16| row(&buf, y);
    // nothing outside the two columns
    for y in 0..20 {
        for x in (0..10).chain(50..70) {
            assert_eq!(buf[(x, y)].symbol(), " ", "({x}, {y}) is outside every column");
        }
    }
    let reg = a.regions.borrow();
    // the prompt: its header rule, then the rows the area leaves (two of its three), at
    // rest from the beginning with the mark that it goes on
    assert!(text(12).chars().skip(10).collect::<String>().starts_with("─ Prompt  raw completion ─") && text(13).chars().skip(10).collect::<String>().starts_with("  The Wired is not merely a network of"), "{:?}", text(12));
    assert!(text(14).trim_end().ends_with(" …") && text(15).trim().is_empty(), "{:?}", text(14));
    assert!(reg.hits.iter().any(|(r, h)| matches!(h, Hit::Input { which: InputBox::Prompt, x0: 12, skipped: 0 }) && r.y == 13));
    // the text box: the first span of its label is the name of its header rule, the others
    // follow it; the text is scrolled so that the cursor shows, and says by how much
    assert!(text(16).chars().skip(10).collect::<String>().starts_with("▸ Message  to Lain ─"), "{:?}", text(16));
    assert_eq!(skipped, 65 + 1 - 37);
    assert!(text(17).chars().skip(12).collect::<String>().trim_end().ends_with("columns of its box▌"), "the end of the text and the cursor's mark: {:?}", text(17));
    // one row high: the text alone
    drop(reg);
    let mut t = Terminal::new(TestBackend::new(70, 20)).unwrap();
    t.draw(|f| {
        draw_input(f, vec![Span::raw(" Message ")], &edit, false, Rect { height: 1, ..input }, "");
    })
    .unwrap();
    assert!(row(t.backend().buffer(), 16).chars().skip(12).collect::<String>().trim_end().ends_with("columns of its box") && row(t.backend().buffer(), 17).trim().is_empty());
}

/// A random seed is the core's draw at every run, also now that the controls of the views
/// are session values in the core: the seed a run was given becomes "last used" in the
/// app, and with it the session's value of the seed setting, and the next run is still
/// not handed it (a seed left out is filled from the settings only where "random seed
/// every run" was set to off). The same for the turns of a chat.
#[test]
fn a_random_seed_is_drawn_for_every_run_whatever_the_session_holds() {
    let (_probe, mut a) = lab_app(64 * GIB);
    key(&mut a, KeyCode::Char('1'));
    select_model(&mut a, "tiny-dense");
    a.max_tokens = 8;
    a.input.set("the wired is");
    key(&mut a, KeyCode::Char('z'));
    assert!(a.seed_random[0], "{}", a.status);
    let mut seeds = Vec::new();
    for _ in 0..3 {
        key(&mut a, KeyCode::Enter);
        wait(&mut a);
        assert!(a.panes[0].gen_count() > 0, "{}", a.status);
        seeds.push(a.panes[0].seed.expect("the run says its seed"));
        assert_eq!(a.seed, *seeds.last().unwrap(), "the seed used is the app's last used");
        // a key between two runs: what the controls hold goes to the core, the seed too
        key(&mut a, KeyCode::Char('h'));
        assert_eq!(a.ctx.read_settings(|s| (s.get(settings::key::SEED), s.get(settings::key::SEED_RANDOM))), (json!(a.seed), json!(true)));
    }
    assert!(seeds[0] != seeds[1] && seeds[1] != seeds[2], "three runs, three draws: {seeds:?}");
    // fixed again: the next two runs have the seed that is shown
    key(&mut a, KeyCode::Char('z'));
    let fixed = a.seed;
    for _ in 0..2 {
        key(&mut a, KeyCode::Enter);
        wait(&mut a);
        assert_eq!(a.panes[0].seed, Some(fixed));
    }

    // the chat draws per turn (its own switch is on unless somebody set it off)
    key(&mut a, KeyCode::Char('c'));
    a.chat.conv.cfg.reply_cap = 8;
    assert!(a.seed_random[2]);
    let mut turns = Vec::new();
    for text in ["hello", "and again", "once more"] {
        say(&mut a, text);
        turns.push(a.chat.conv.turns.last().unwrap().stats.seed);
        key(&mut a, KeyCode::Tab);
        key(&mut a, KeyCode::BackTab);
    }
    assert!(turns[0] != turns[1] && turns[1] != turns[2], "three turns, three draws: {turns:?}");
}

