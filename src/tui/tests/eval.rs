//! Eval suite view: the run and its report, the table and its sorting.

use super::support::*;

#[test]
fn eval_suite_writes_report() {
    let mut a = app();
    // a report directory of its own, not made yet: the job writes its status there from
    // its first moment, and other tests look at the directory every test app starts with
    a.report_dir = scratch(std::env::temp_dir().join(format!("tachibana-test-{}-eval-suite", std::process::id())));
    let _ = std::fs::remove_dir_all(&a.report_dir);
    // `e` only navigates: nothing runs and nothing is written until Enter
    key(&mut a, KeyCode::Char('e'));
    assert_eq!(a.view, View::Eval);
    assert!(!a.running() && !a.eval.running && a.eval.results.is_empty());
    assert!(!a.report_dir.exists());
    key(&mut a, KeyCode::Enter);
    assert!(a.eval.running);
    wait(&mut a);
    assert!(a.eval.error.is_none(), "{:?}", a.eval.error);
    let min_rows: usize = a.entries.iter().filter(|e| e.runnable()).map(|e| if e.cfg.as_ref().map(|c| c.precision_capabilities(e.fp_counterpart.clone()).supports_fp32).unwrap_or(true) { 2 } else { 1 }).sum();
    assert!(a.eval.results.len() >= min_rows, "got {} results, expected >= {min_rows}", a.eval.results.len());
    // the report is the `eval` job's: `<reports>/<job_id>/report.md`, `result.json`, `status.json`
    let (md, json) = a.eval.report.clone().expect("report paths");
    assert!(md.is_file() && json.is_file());
    let dir = md.parent().unwrap();
    assert_eq!((md.file_name().unwrap().to_str(), json.file_name().unwrap().to_str(), json.parent(), dir.parent()), (Some("report.md"), Some("result.json"), Some(dir), Some(a.report_dir.as_path())));
    let job = dir.file_name().unwrap().to_str().unwrap();
    assert!(job.starts_with("eval-") && dir.join("status.json").is_file(), "{job}");
    assert_eq!(a.status, format!("eval report written: {job}/report.md"));
    let v: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(&json).unwrap()).unwrap();
    assert_eq!((v["job_id"].as_str(), v["report"]["results"].as_array().unwrap().len()), (Some(job), a.eval.results.len()));
    // the rows on screen are the rows of the report, in its order, and the run is whole
    for (shown, written) in a.eval.results.iter().zip(v["report"]["results"].as_array().unwrap()) {
        assert_eq!((shown.model_id.as_str(), shown.variant.as_str(), shown.ce, shown.prompts.len()), (written["model_id"].as_str().unwrap(), written["variant"].as_str().unwrap(), written["ce"].as_f64().unwrap(), written["prompts"].as_array().unwrap().len()));
    }
    assert!(a.eval.total > 0 && a.eval.done == a.eval.total && a.eval.label == "done" && !a.eval.running, "{} of {}, {}", a.eval.done, a.eval.total, a.eval.label);
    println!("{}", screen(&mut a, 150, 46));
    // rows are clickable and the wheel walks the table
    if a.eval.results.len() >= 3 {
        click(&mut a, &Hit::EvalRow(2));
        assert_eq!(a.eval.sel, 2);
        let (x, y) = scroll_cell(&mut a, |s| matches!(s, Scroll::EvalTable));
        wheel(&mut a, x, y, true);
        assert_eq!(a.eval.sel, 1);
        wheel(&mut a, x, y, false);
        wheel(&mut a, x, y, false);
        assert_eq!(a.eval.sel, 3.min(a.eval.results.len() - 1));
    }
    let _ = std::fs::remove_dir_all(&a.report_dir);
}

#[test]
fn eval_table_sorts_by_header_click_and_key_and_shows_val_ce() {
    let mut a = app();
    key(&mut a, KeyCode::Char('e'));
    a.eval.results = vec![fake_result("m-b", "N64-QAT", 5.2, 3.11, 28.0), fake_result("m-a", "N64-QAT", 5.0, 3.12, 42.0), fake_result("m-c", "FP32", 6.9, 3.10, 30.0)];
    let rows_top_down = |a: &mut App| -> Vec<usize> {
        let _ = screen(a, W, H);
        let mut rows: Vec<(u16, usize)> = a.regions.borrow().hits.iter().filter_map(|(r, h)| if let Hit::EvalRow(i) = h { Some((r.y, *i)) } else { None }).collect();
        rows.sort();
        rows.into_iter().map(|(_, i)| i).collect()
    };
    assert_eq!(rows_top_down(&mut a), vec![0, 1, 2], "run order");
    let text = screen(&mut a, W, H);
    assert!(text.contains("val CE") && text.contains("3.1200"), "the training val CE sits beside the suite's CE");
    // the header is in lower case but for the names that are capitals, nothing is sorted yet
    assert!(text.contains("   model ") && text.contains(" variant ") && text.contains("  CE    val CE ") && !text.contains("MODEL") && !text.contains('▴') && !text.contains('▾'), "{text}");
    // a MoE result shows expert load and per-layer ReLU² together
    assert!(text.contains("Expert load, top-") && text.contains("ReLU² active neurons by layer"));
    click(&mut a, &Hit::EvalHeader(EvalCol::Ce));
    assert_eq!(a.eval_sort, Some((EvalCol::Ce, false)));
    assert_eq!(rows_top_down(&mut a), vec![1, 0, 2], "ascending CE");
    let text = screen(&mut a, W, H);
    assert!(text.contains(" CE ▴ ") && !text.contains('▲'), "the sorted column has the mark:\n{text}");
    click(&mut a, &Hit::EvalHeader(EvalCol::Ce));
    assert_eq!(rows_top_down(&mut a), vec![2, 0, 1], "descending CE");
    let text = screen(&mut a, W, H);
    assert!(text.contains(" CE ▾ ") && !text.contains('▼'), "{text}");
    click(&mut a, &Hit::EvalHeader(EvalCol::Ce));
    assert_eq!((a.eval_sort, rows_top_down(&mut a)), (None, vec![0, 1, 2]));
    click(&mut a, &Hit::EvalHeader(EvalCol::N64));
    assert_eq!(rows_top_down(&mut a), vec![0, 2, 1]);
    // the selection keeps its row and moves through the table as shown
    a.eval.sel = 0;
    key(&mut a, KeyCode::Down);
    assert_eq!(a.eval.sel, 2);
    key(&mut a, KeyCode::Down);
    assert_eq!(a.eval.sel, 1);
    // by key: o walks the columns, O reverses
    a.eval_sort = None;
    key(&mut a, KeyCode::Char('o'));
    assert_eq!(a.eval_sort, Some((EvalCol::Model, false)));
    assert_eq!(rows_top_down(&mut a), vec![1, 0, 2]);
    key(&mut a, KeyCode::Char('O'));
    assert_eq!(rows_top_down(&mut a), vec![2, 0, 1]);
}

// ---- the redesigned view. These run on the hermetic root with made-up results.

fn frame(a: &mut App, w: u16, h: u16) -> ratatui::buffer::Buffer {
    let mut t = Terminal::new(TestBackend::new(w, h)).unwrap();
    t.draw(|f| ui::draw(f, a)).unwrap();
    t.backend().buffer().clone()
}

fn row(buf: &ratatui::buffer::Buffer, y: u16) -> String {
    (0..buf.area.width).map(|x| buf[(x, y)].symbol().to_string()).collect()
}

/// The ids and variants of a real models root: four models, the first a MoE that is also
/// scored at k=2. Nine rows.
const SUITE: [(&str, &str, f64); 9] = [
    ("A10-R2C-k4-MoE", "FP32", 6.4507),
    ("A10-R2C-k4-MoE", "N64-QAT", 5.2433),
    ("A10-R2C-k4-MoE", "N64-QAT k=2", 5.2994),
    ("A10-R2F-8L-Wide1600", "FP32", 6.9762),
    ("A10-R2F-8L-Wide1600", "N64-QAT", 5.0542),
    ("A10-R2F-BF8-ScaleFree", "FP32", 6.6),
    ("A10-R2F-BF8-ScaleFree", "N64-QAT", 5.2233),
    ("A10-R2F-NoAnchor-1408", "FP32", 6.4888),
    ("A10-R2F-NoAnchor-1408", "N64-QAT", 5.1853),
];

/// The eval view on the hermetic root with the nine rows of `SUITE`.
fn suite() -> App {
    let (_probe, mut a) = lab_app(64 * GIB);
    a.switch_view(View::Eval);
    a.eval.results = SUITE
        .iter()
        .map(|&(id, variant, ce)| {
            let mut r = fake_result(id, variant, ce, 3.1078, 42.1);
            r.quant = variant.split(' ').next().unwrap().to_string();
            r.top_k = variant.contains("k=2").then_some(2);
            r.prompts = ["wired_intro", "n64_silicon", "story_logic"].iter().map(|p| tachibana::eval::PromptScore { id: p.to_string(), tokens_scored: 20, windows: 1, ce, ppl: ce.exp() }).collect();
            r
        })
        .collect();
    a.eval.total = 9;
    a.eval.done = 9;
    a.eval.label = "done".into();
    a
}

/// Which columns the header shows, left to right.
fn columns(a: &App) -> Vec<EvalCol> {
    let reg = a.regions.borrow();
    let mut v: Vec<(u16, EvalCol)> = reg.hits.iter().filter_map(|(r, h)| if let Hit::EvalHeader(c) = h { Some((r.x, *c)) } else { None }).collect();
    v.sort_by_key(|(x, _)| *x);
    v.into_iter().map(|(_, c)| c).collect()
}

/// Section 4's numbers for the eval view: nine of nine columns at 120 with the model id
/// whole, seven at 80 with the id whole (today four, cut), and no id cut at the minimum
/// size either; the columns go from the end, and the detail keeps what they said.
#[test]
fn eval_shows_nine_columns_at_120_seven_at_80_and_the_model_id_whole() {
    let mut a = suite();
    let ids: Vec<&str> = SUITE.iter().map(|r| r.0).collect();
    let whole = |a: &mut App, w: u16, h: u16| {
        let text = screen(a, w, h);
        // every row on screen has its model id whole (a short frame scrolls the rows)
        let rows: Vec<(u16, usize)> = a.regions.borrow().hits.iter().filter_map(|(r, hit)| if let Hit::EvalRow(i) = hit { Some((r.y, *i)) } else { None }).collect();
        assert!(rows.len() >= 4, "{w}x{h}: {} rows", rows.len());
        for (y, i) in rows {
            let line = text.lines().nth(y as usize).unwrap();
            assert!(line.contains(&format!(" {} ", ids[i])), "{w}x{h}: {} is cut: {line:?}", ids[i]);
        }
        assert!(!text.lines().skip_while(|l| !l.contains("Eval suite")).take_while(|l| !l.contains("─ Detail")).any(|l| l.contains('…')), "{w}x{h}: something of the table is cut:\n{text}");
        text
    };
    // 120x36: everything, with the headers in full and the mock's spacing
    let text = whole(&mut a, 120, 36);
    assert_eq!(columns(&a), EvalCol::ALL.to_vec());
    assert!(text.contains("   model                      variant              CE    val CE       PPL   ReLU² %   N64 tok/s   RDRAM MB   Mac tok/s"), "{text}");
    assert!(text.contains(" ▸ A10-R2C-k4-MoE             FP32             6.4507    3.1078     633.1     10.00        42.1       4.80        1000"), "{text}");
    assert!(text.contains(" ▸ Eval suite  9 rows  4 models in FP32 and N64-QAT, a MoE also at k=2") && text.lines().any(|l| l.contains("Eval suite") && l.trim_end().ends_with("done  100 %")), "{text}");
    // 80x24: seven, the last two gone, the id still whole
    let text = whole(&mut a, 80, 24);
    assert_eq!(columns(&a), EvalCol::ALL[..7].to_vec(), "{text}");
    // what the table dropped is in the detail of the cursor row
    a.eval_detail_scroll = 3;
    let text = screen(&mut a, 80, 24);
    assert!(text.contains("   RDRAM  ") && text.contains("4.80 MB") && text.contains("1000 tok/s Mac"), "{text}");
    a.eval_detail_scroll = 0;
    // 70x18: fewer columns before a cut id
    let _ = whole(&mut a, 70, 18);
    assert!(columns(&a).len() >= 6 && columns(&a).starts_with(&[EvalCol::Model, EvalCol::Variant, EvalCol::Ce]));
    // wide: all nine again, the detail beside the table
    for (w, h) in [(160, 40), (200, 50)] {
        let _ = whole(&mut a, w, h);
        assert_eq!(columns(&a), EvalCol::ALL.to_vec(), "{w}x{h}");
    }
    // every column is a sort button with a balloon that has words
    let _ = frame(&mut a, 120, 36);
    for col in EvalCol::ALL {
        let reg = a.regions.borrow();
        let r = reg.find(&Hit::EvalHeader(col)).unwrap();
        assert_eq!(reg.tip_at(r.x, r.y).map(|(t, _)| t), Some(Tip::Column(col)));
        let (name, words) = crate::tui::eval_view::column_tip(col);
        assert!(name.len() > 2 && words.len() > 30 && words.ends_with('.'), "{col:?}: {name:?} {words:?}");
        assert!(a.tip_text(&Tip::Column(col)).is_some(), "{col:?} has a balloon");
    }
}

/// The eval view at every size: the table and the detail are two panes that do not
/// overlap, under each other below 160 columns and side by side from there; `Tab` moves
/// the caret from one title to the other; the cursor row is filled only while the table
/// has the keyboard; nothing is recorded outside the frame.
#[test]
fn eval_has_its_table_over_its_detail_and_beside_it_from_160_columns() {
    use ratatui::style::Modifier;
    for (w, h) in [(70u16, 18u16), (80, 24), (100, 30), (120, 36), (160, 40), (200, 50)] {
        let mut a = suite();
        let buf = frame(&mut a, w, h);
        let at = format!("{w}x{h}");
        let body = a.layout.body;
        let (table, detail) = {
            let reg = a.regions.borrow();
            for r in reg.hits.iter().map(|(r, _)| *r).chain(reg.tips.iter().map(|(r, _)| *r)).chain(reg.scrolls.iter().map(|(r, _)| *r)).chain(reg.panes.iter().map(|(r, _)| *r)) {
                assert!(r.right() <= w && r.bottom() <= h, "{at}: {r:?} leaves the frame");
            }
            (reg.pane_of(Focus::Table).unwrap(), reg.pane_of(Focus::Detail).unwrap())
        };
        assert!(table.y == body.y && table.x == 1 && detail.bottom() == body.bottom() && detail.right() == w - 1, "{at}: {table:?} {detail:?} in {body:?}");
        if w >= 160 {
            assert_eq!((detail.y, detail.width, table.bottom(), table.right() + 1), (body.y, 46, body.bottom(), detail.x), "{at}: side by side");
            assert_eq!(buf[(detail.x - 1, body.y - 1)].symbol(), "┬", "{at}");
            assert!(row(&buf, detail.y).contains("│  Detail  A10-R2C-k4-MoE  FP32"), "{at}: {:?}", row(&buf, detail.y));
        } else {
            assert_eq!((detail.y, detail.x, detail.width), (table.bottom(), table.x, table.width), "{at}: one under the other");
            assert!(row(&buf, detail.y).starts_with(" ─ Detail  A10-R2C-k4-MoE  FP32 ─") && row(&buf, detail.y).trim_end().ends_with(" row 1 of 9 ─"), "{at}: {:?}", row(&buf, detail.y));
            // from 100 columns the figures are left of an inner rule and the bars right of it
            assert_eq!(row(&buf, detail.y).contains('┬'), w >= 100, "{at}");
        }
        assert!(row(&buf, table.y).starts_with(" ▸ Eval suite  9 rows"), "{at}: {:?}", row(&buf, table.y));
        // the focus: the view opens on its table, whose title has the caret; Tab: the detail
        let cur = a.regions.borrow().find(&Hit::EvalRow(0)).unwrap();
        a.depth = crate::tui::theme::Depth::None;
        assert_eq!(a.focus, Focus::Table);
        let buf = frame(&mut a, w, h);
        assert!(row(&buf, table.y).starts_with(" ▸ Eval suite") && buf[(cur.x, cur.y)].symbol() == "▸" && buf[(cur.x + 2, cur.y)].modifier.contains(Modifier::REVERSED), "{at}");
        key(&mut a, KeyCode::Tab);
        assert_eq!(a.focus, Focus::Detail);
        let buf = frame(&mut a, w, h);
        assert!(row(&buf, table.y).starts_with("   Eval suite") && buf[(cur.x, cur.y)].symbol() == "▸" && !buf[(cur.x + 2, cur.y)].modifier.contains(Modifier::REVERSED), "{at}");
        assert!(row(&buf, detail.y).contains("▸ Detail"), "{at}: {:?}", row(&buf, detail.y));
    }
}

/// The lowest CE on the N64 has the mark `◆` and the legend says so (it was bold crimson,
/// which read as an error); the FP32 rows never have it. The detail has the figures of the
/// cursor row and its bars, and it scrolls as a whole.
#[test]
fn eval_marks_the_best_row_and_details_the_cursor_row() {
    let mut a = suite();
    let text = screen(&mut a, 120, 36);
    let marked: Vec<&str> = text.lines().filter(|l| l.contains('◆') && l.contains("A10-")).collect();
    assert!(marked.len() == 1 && marked[0].contains("A10-R2F-8L-Wide1600        N64-QAT      ◆   5.0542"), "{marked:?}");
    assert!(text.contains("   ◆ lowest CE on the N64    val CE is the training run's own validation set, shown for scale"), "{text}");
    // the detail of row 1: figures left, bars right
    for want in ["   CE by prompt                      │  Expert load, top-", "     wired_intro             6.451   │    E0  ", "   training val CE          3.1078   │", "   ReLU² active            10.00 %   │", "   speed on N64         42.1 tok/s   │", "   RDRAM                   4.80 MB   │"] {
        assert!(text.contains(want), "{want:?} is missing:\n{text}");
    }
    // the speed on this machine is a column of the table at this width, so the detail does
    // not say it again; where the table had to drop the column the detail has it
    assert!(text.contains("Mac tok/s") && !text.contains("speed here"), "{text}");
    let narrow = screen(&mut a, 80, 44);
    assert!(!narrow.contains("Mac t") && narrow.lines().any(|l| l.contains("   speed here") && l.contains("1000 tok/s Mac")), "{narrow}");
    assert!(text.contains("ReLU² active neurons by layer") && text.contains("    L0  ") && text.contains("█") && text.contains("   9.0 %"), "{text}");
    // each figure has the balloon of its column (the speed here where the detail has it)
    for (w, h, cols) in [(120, 36, vec![EvalCol::Ce, EvalCol::ValCe, EvalCol::Relu, EvalCol::N64, EvalCol::Rdram]), (80, 44, vec![EvalCol::Mac])] {
        let _ = frame(&mut a, w, h);
        for col in cols {
            let detail = a.regions.borrow().pane_of(Focus::Detail).unwrap();
            assert!(a.regions.borrow().tips.iter().any(|(r, t)| *t == Tip::Column(col) && r.y > detail.y), "{col:?} at {w}x{h}");
        }
    }
    // another row: the header rule and the figures follow the cursor
    key(&mut a, KeyCode::Down);
    let text = screen(&mut a, 120, 36);
    assert!(text.contains(" ─ Detail  A10-R2C-k4-MoE  N64-QAT ─") && text.contains(" row 2 of 9 ─") && text.contains("     wired_intro             5.243   │"), "{text}");
    // a short frame: the wheel scrolls the detail to its last line
    let before = screen(&mut a, 80, 24);
    assert!(!before.contains("    L1  "), "{before}");
    let (x, y) = {
        let _ = frame(&mut a, 80, 24);
        let reg = a.regions.borrow();
        let (r, _) = reg.scrolls.iter().find(|(_, s)| matches!(s, Scroll::EvalDetail(max) if *max > 0)).expect("the detail scrolls");
        (r.x + 3, r.y + 1)
    };
    for _ in 0..30 {
        let _ = frame(&mut a, 80, 24);
        mouse(&mut a, MouseEventKind::ScrollDown, x, y);
    }
    let after = String::from_iter((0..24).map(|y| row(&frame(&mut a, 80, 24), y) + "\n"));
    assert!(after.contains("    L1  ") && !after.contains("CE by prompt"), "{after}");
}

/// Before a run the view says one line; while the suite runs the title row has a bar, the
/// percentage and what is being scored; an error is said once, with `×`; the box that adds
/// a file opens under the detail and a click in it finds the cursor.
#[test]
fn eval_says_what_it_is_doing_and_adds_a_file_in_a_box() {
    let (_probe, mut a) = lab_app(64 * GIB);
    a.switch_view(View::Eval);
    let idle = screen(&mut a, 120, 36);
    assert!(idle.contains(" ▸ Eval suite  not run  ") && idle.contains("   Press Run eval to score every model.") && idle.contains(" ─ Detail ─"), "{idle}");
    assert_eq!(idle.matches("scores every model").count() + idle.matches("score every model").count(), 1, "said once in the body:\n{idle}");
    for gone in ["EVAL SUITE", "FILES", "DETAIL", "▶", "×"] {
        assert!(!idle.lines().skip(4).take(30).any(|l| l.contains(gone)), "{gone:?} is in the body:\n{idle}");
    }
    // running
    let mut a = suite();
    a.eval.running = true;
    a.eval.done = 2;
    a.eval.label = "A10-R2C-k4-MoE N64-QAT k=2".into();
    let text = screen(&mut a, 120, 36);
    let title = text.lines().find(|l| l.contains("Eval suite")).unwrap();
    assert!(title.contains("██░░░░░░░░ 22 %  A10-R2C-k4-MoE N64-QAT k=2"), "{title:?}");
    // an error
    a.eval.running = false;
    a.eval.error = Some("no prompt file could be read".into());
    let text = screen(&mut a, 120, 36);
    assert_eq!(text.matches("× no prompt file could be read").count(), 1, "{text}");
    a.eval.error = None;
    // the box
    key(&mut a, KeyCode::Char('f'));
    assert_eq!(a.focus, Focus::Path);
    a.path_input.set("prompts/extra.jsonl");
    for (w, h) in [(80u16, 24u16), (120, 36), (160, 40)] {
        let buf = frame(&mut a, w, h);
        let (r, x0) = a.regions.borrow().hits.iter().find_map(|(r, hit)| if let Hit::Input { which: InputBox::Path, x0, .. } = hit { Some((*r, *x0)) } else { None }).expect("the box");
        assert_eq!((r.bottom(), r.height, x0), (a.layout.body.bottom(), 2, r.x + 2), "{w}x{h}");
        assert!(row(&buf, r.y).contains("▸ Add eval file  .txt / .jsonl / .json ─") && row(&buf, r.y + 1).contains("  prompts/extra.jsonl"), "{w}x{h}: {:?}", row(&buf, r.y));
        mouse(&mut a, MouseEventKind::Down(MouseButton::Left), x0 + 8, r.y + 1);
        assert_eq!((a.focus, a.path_input.cursor), (Focus::Path, 8), "{w}x{h}");
    }
    key(&mut a, KeyCode::Esc);
    assert!(a.focus == Focus::Table && !screen(&mut a, 120, 36).contains("Add eval file"));
}

/// The eval view opens with its table focused; the model actions are about the model of
/// the cursor row (`Space`, a right click on a row, the Model menu); a click on a row gives
/// the table the keyboard; `PgUp` and `PgDn` scroll the detail.
#[test]
fn eval_model_actions_follow_the_cursor_row_and_the_detail_scrolls_by_key() {
    let (_probe, mut a) = lab_app(64 * GIB);
    let ids: Vec<String> = a.entries.iter().map(|e| e.id.clone()).collect();
    assert!(ids.len() >= 2, "the hermetic root has two models");
    a.switch_view(View::Eval);
    assert_eq!(a.focus, Focus::Table, "the view opens on its table");
    assert!(a.hints().iter().any(|h| h.keys == "Space" && h.label == "model actions"), "the table's keys name the model actions");
    a.eval.results = vec![fake_result(&ids[0], "FP32", 6.4, 3.1, 28.7), fake_result(&ids[0], "N64-QAT", 5.2, 3.1, 28.7), fake_result(&ids[1], "FP32", 6.9, 3.1, 42.1), fake_result(&ids[1], "N64-QAT", 5.0, 3.1, 42.1)];
    a.eval.total = 4;
    a.eval.done = 4;
    let _ = screen(&mut a, 120, 36);
    // the cursor moves to a row of the second model: the highlighted model follows it
    key(&mut a, KeyCode::Down);
    key(&mut a, KeyCode::Down);
    assert_eq!((a.eval.sel, a.sel), (2, 1));
    let _ = screen(&mut a, 120, 36);
    key(&mut a, KeyCode::Char(' '));
    assert_eq!(a.ctx_menu.as_ref().map(|m| m.model), Some(1), "Space opens the actions of the row's model");
    let row = a.regions.borrow().find(&Hit::EvalRow(2)).unwrap();
    let m = a.ctx_menu.as_ref().unwrap();
    assert!(m.y == row.y + 1, "at the row: {} against {row:?}", m.y);
    assert!(screen(&mut a, 120, 36).contains(&ids[1]), "the box is named after the model");
    key(&mut a, KeyCode::Esc);
    // the wheel and the scrollbar move the cursor the same way
    let (x, y) = scroll_cell(&mut a, |s| matches!(s, Scroll::EvalTable));
    mouse(&mut a, MouseEventKind::ScrollUp, x, y);
    mouse(&mut a, MouseEventKind::ScrollUp, x, y);
    assert_eq!((a.eval.sel, a.sel), (0, 0));
    // a click on a row: the cursor, the model, and the keyboard for the table
    key(&mut a, KeyCode::Tab);
    assert_eq!(a.focus, Focus::Detail);
    let _ = screen(&mut a, 120, 36);
    let r = a.regions.borrow().find(&Hit::EvalRow(3)).unwrap();
    mouse(&mut a, MouseEventKind::Down(MouseButton::Left), r.x + 4, r.y);
    assert_eq!((a.eval.sel, a.sel, a.focus), (3, 1, Focus::Table));
    assert!(!a.eval.running, "a click, also a second one, starts nothing");
    // a right click on a row opens the actions of its model
    let _ = screen(&mut a, 120, 36);
    let r = a.regions.borrow().find(&Hit::EvalRow(0)).unwrap();
    mouse(&mut a, MouseEventKind::Down(MouseButton::Right), r.x + 4, r.y);
    assert_eq!((a.eval.sel, a.ctx_menu.as_ref().map(|m| m.model)), (0, Some(0)));
    key(&mut a, KeyCode::Esc);
    // the Model menu's first entry is about the row's model too
    a.eval.sel = 2;
    a.act(crate::tui::mouse::Act::Model(3));
    assert_eq!(a.config_view.map(|c| c.0), Some(1), "Show config of the row's model");
    key(&mut a, KeyCode::Esc);
    // PgDn and PgUp scroll the detail, in a frame too short for all of it
    let _ = screen(&mut a, 80, 24);
    let max = a.regions.borrow().scrolls.iter().find_map(|(_, s)| if let Scroll::EvalDetail(max) = s { Some(*max) } else { None }).unwrap_or(0);
    assert!(max > 0, "the detail does not fit at 80x24");
    key(&mut a, KeyCode::PageDown);
    assert_eq!(a.eval_detail_scroll, 5.min(max));
    for _ in 0..40 {
        key(&mut a, KeyCode::PageDown);
    }
    assert_eq!(a.eval_detail_scroll, max, "it stops at the end");
    key(&mut a, KeyCode::PageUp);
    assert_eq!(a.eval_detail_scroll, max.saturating_sub(5));
}

/// The suite is the `eval` job of the core: an error of the op is said in the view, Esc
/// cancels the job and frees the view at once, what the stopped job still says changes
/// nothing, and the suite's jobs are this view's runs, not rows of the lab's jobs panel.
#[test]
fn eval_runs_as_the_eval_job_says_what_failed_and_stops() {
    let (_probe, mut a) = lab_app(64 * GIB);
    a.switch_view(View::Eval);
    let eval_jobs = |a: &App| a.ctx.jobs.list().iter().filter(|j| j.op == "eval").count();
    // a file that cannot be read: the job fails, the view says why and is free again
    a.eval.files = vec![PathBuf::from("no-such-eval-dir/no-such-prompts.jsonl")];
    key(&mut a, KeyCode::Enter);
    assert!(a.eval.running && a.running(), "{:?}", a.eval.error);
    wait(&mut a);
    let said = a.eval.error.clone().expect("the op's error");
    assert!(said.contains("no-such-prompts.jsonl") && !a.eval.running && a.eval.results.is_empty() && a.eval.report.is_none(), "{said}");
    assert_eq!(screen(&mut a, 120, 36).matches("no-such-prompts.jsonl").count(), 2, "on the strip and, once, under the title");
    // an output directory that is the models root is refused before any job is made
    let (jobs, reports) = (eval_jobs(&a), a.report_dir.clone());
    a.eval.files.clear();
    a.report_dir = a.root.clone();
    key(&mut a, KeyCode::Enter);
    assert!(!a.eval.running && !a.running() && a.eval.error.is_some() && eval_jobs(&a) == jobs, "{:?}", a.eval.error);
    a.report_dir = reports;
    // a run: the rows arrive as the job scores them, the report is the job's
    key(&mut a, KeyCode::Enter);
    assert!(a.eval.running && a.eval.error.is_none() && a.eval.label == "starting");
    wait(&mut a);
    assert!(a.eval.error.is_none() && a.eval.results.len() >= 4 && a.eval.report.is_some(), "{:?}", a.eval.error);
    let (rows, report) = (a.eval.results.len(), a.eval.report.clone());
    // Esc: the view is free at once; the job is told to stop and what it still says is not shown
    key(&mut a, KeyCode::Enter);
    assert!(a.eval.running && a.eval.results.is_empty());
    key(&mut a, KeyCode::Esc);
    assert!(!a.eval.running && !a.running() && a.eval.label == "cancelled");
    lab_wait(&mut a, "the stopped job ends", |a| a.ctx.jobs.list().iter().all(|j| j.state().finished()));
    for _ in 0..20 {
        pump(&mut a);
        std::thread::sleep(Duration::from_millis(2));
    }
    assert!(!a.eval.running && a.eval.label == "cancelled" && a.eval.report.is_none(), "a job the view let go of says nothing in the view");
    let last = a.ctx.jobs.list().into_iter().rev().find(|j| j.op == "eval").unwrap();
    assert!(matches!(last.state().name(), "cancelled" | "done"), "{}", last.state().name());
    // the next run is whole again
    key(&mut a, KeyCode::Enter);
    wait(&mut a);
    assert_eq!((a.eval.results.len(), a.eval.report.is_some(), a.eval.report == report), (rows, true, false));
    // four jobs of the core were made, and none is a row of the lab's jobs
    assert_eq!((eval_jobs(&a), a.lab_jobs().len()), (jobs + 3, 0));
    a.switch_view(View::Lab);
    pump(&mut a);
    let text = screen(&mut a, 120, 36);
    assert!(a.lab_jobs().is_empty() && text.contains("no jobs") && text.contains("none running"), "{text}");
    let _ = std::fs::remove_dir_all(&a.report_dir);
}
