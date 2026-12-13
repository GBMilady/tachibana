//! Shared by every file of the TUI tests: the app builders, the screen, the key and mouse
//! drivers, the waits. Drives the app headless (ratatui `TestBackend`) against the real models
//! root; the lab helpers use the hermetic root (`tests/fixtures/root_tiny`).
//! `cargo test --bin tachibana -- --nocapture` prints the rendered screens.
//!
//! Every test file starts with `use super::support::*;`, which also brings in the items of
//! `crate::tui` (what `use super::*;` gave the tests while they lived in `tui/mod.rs`).

pub(super) use crate::tui::*;
pub(super) use ratatui::backend::TestBackend;
pub(super) use ratatui::Terminal;
pub(super) use crate::tui::chat_view::Field;
pub(super) use crate::tui::playground::TokenStat;
pub(super) use tachibana::agent::MOODS;
pub(super) use tachibana::chat::{CardMode, KvMode, Stop};
pub(super) use crate::tui::mouse::{Hit, InputBox, Scroll, Tip};
pub(super) use crate::tui::theme::Role;
pub(super) use crate::tui::widgets::StripItem;
pub(super) use crossterm::event::{MouseButton, MouseEvent, MouseEventKind};
pub(super) use crate::tui::arena::Slot;
pub(super) use crate::tui::keymap::{Action, Special};
pub(super) use crate::tui::mouse::{EvalCol, SlotPart};
pub(super) use crate::tui::flag_view::{Mark, R_CANCEL, R_CORRECTED, R_LABEL, R_LEDGER, R_SCOPE, R_TAGS};
pub(super) use tachibana::flag::{self, Label, Ledger, Scope};
pub(super) use crate::tui::lab_form::{self, Form, Kind};
pub(super) use crate::tui::lab_render::{self, Widget};
pub(super) use crate::tui::mouse::LabHit;
pub(super) use tachibana::ops::{self, JobCtl};
pub(super) use tachibana::resources::{FixedProbe, GovernorConfig};
pub(super) use serde_json::{json, Value};
// what the tests reached through the shell's own imports while the shell had workers
pub(super) use std::sync::atomic::Ordering;
pub(super) use tachibana::eval::VariantResult;
pub(super) use tachibana::resources::{Overrides, Policy, SessionScope};

// ---- the directories a test makes ------------------------------------------------------------

/// The directories one test made, or named for an app to write to, under the system's
/// temporary directory. Dropping the list removes every one of them with what it holds.
struct Scratch(Vec<PathBuf>);

/// Whether a directory may be removed as a test's own: it lies directly in the system's
/// temporary directory and carries this crate's name. Nothing else is ever removed
/// (an app built on a models root starts with its reports under that root).
fn is_scratch(dir: &std::path::Path) -> bool {
    dir.parent() == Some(std::env::temp_dir().as_path()) && dir.file_name().and_then(|n| n.to_str()).map(|n| n.starts_with("tachibana-")).unwrap_or(false)
}

impl Drop for Scratch {
    fn drop(&mut self) {
        for dir in self.0.drain(..).filter(|d| is_scratch(d)) {
            let _ = std::fs::remove_dir_all(dir);
        }
    }
}

thread_local! {
    /// The list of the test that runs on this thread. The harness runs every test on a
    /// thread of its own and waits for that thread, so the list is dropped when the test
    /// has ended, whether it passed or failed, and after everything the test held (its
    /// apps) is gone.
    static SCRATCH: std::cell::RefCell<Scratch> = const { std::cell::RefCell::new(Scratch(Vec::new())) };
}

/// Makes `dir` this test's own: it is removed when the test ends, also when it fails. A
/// directory that was never made, or that the test removed itself, costs nothing. Returns
/// `dir`.
pub(in crate::tui) fn scratch(dir: PathBuf) -> PathBuf {
    assert!(is_scratch(&dir), "{} is not a test's directory: tachibana-.. in the system's temporary directory", dir.display());
    // (a thread that is already ending has no list left: such a directory stays)
    let _ = SCRATCH.try_with(|list| list.borrow_mut().0.push(dir.clone()));
    dir
}

/// An app built for a test, with the two places it writes to by itself made the test's
/// own: its flag ledger (`FlagUi::new` names one under the temporary directory for every
/// test app) and its reports.
pub(in crate::tui) fn owned(a: App) -> App {
    for dir in [&a.flag.dir, &a.report_dir] {
        if is_scratch(dir) {
            scratch(dir.clone());
        }
    }
    a
}

/// The guard itself, on threads that stand for a test each: what a test made is gone when
/// its thread has ended, whether the test passed or failed, and only a test's directory
/// can be made one.
#[test]
fn what_a_test_made_under_the_temporary_directory_goes_when_it_ends_also_when_it_fails() {
    for fails in [false, true] {
        let (tell, told) = std::sync::mpsc::channel();
        let test = std::thread::spawn(move || {
            let made = lab_tmp("guard");
            std::fs::create_dir_all(made.join("deep")).unwrap();
            std::fs::write(made.join("deep").join("left.txt"), "x").unwrap();
            // (named for an app to write to, and never made)
            let named = scratch(std::env::temp_dir().join(format!("tachibana-guard-{}-never-made-{fails}", std::process::id())));
            assert!(made.is_dir() && !named.exists());
            tell.send(made).unwrap();
            if fails {
                // (an unwind as a failed assertion makes one, without its message)
                std::panic::resume_unwind(Box::new("a test that fails"));
            }
        });
        assert_eq!(test.join().is_err(), fails);
        let made = told.recv().unwrap();
        assert!(!made.exists(), "{} outlived its test (failed: {fails})", made.display());
    }
    // nothing but a test's own directory: not the models root an app starts with its
    // reports under, not a directory deeper in the temporary directory, not another name
    let temp = std::env::temp_dir();
    assert!(is_scratch(&temp.join("tachibana-x")));
    assert!(!is_scratch(&tiny_root().join("reports")) && !is_scratch(&temp.join("tachibana-x").join("y")) && !is_scratch(&temp.join("other")) && !is_scratch(&temp));
    let refused = std::thread::spawn(|| scratch(tiny_root().join("reports"))).join();
    assert!(refused.is_err(), "a directory under a models root was taken for a test's own");
}

/// The app as every test builds it: on the built-in settings (`Settings::builtin()`, which
/// `App::new` starts from) with no save target, so no test reads or writes a settings file
/// whatever the home directory holds, and nothing on the way reads the environment for a
/// setting. (`chrome::a_hostile_settings_file_never_reaches_an_app_built_for_a_test` proves it.)
pub(super) fn app() -> App {
    let mut a = App::new(registry::resolve_root(None).unwrap()).unwrap();
    assert!(a.ctx.settings().save_to.is_none() && a.ctx.settings().file().is_none(), "a test app has no settings file");
    // (a directory of this app alone, not made until something is written: a test that
    // asserts nothing was written is not answered by another test's report)
    static N: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    a.report_dir = std::env::temp_dir().join(format!("tachibana-test-{}-{}", std::process::id(), N.fetch_add(1, Ordering::Relaxed)));
    owned(a)
}

/// Stand-in items for the strip, for tests of the shell: a stepper, a toggle, a button,
/// words, and words at the right end. Their ids are no action's, so `App::strip_press`
/// does nothing with them whatever the action table holds; `App::test_presses` records
/// what the shell asked for.
pub(super) fn stand_in_strip() -> Vec<StripItem> {
    vec![
        StripItem::stepper("w1.step", "temp", "0.7"),
        StripItem::text("files none", Role::Muted),
        StripItem::toggle("w1.toggle", "pace", false),
        StripItem::button("w1.button", "add file"),
        StripItem::right("report none", Role::Muted),
    ]
}

pub(super) fn screen(app: &mut App, w: u16, h: u16) -> String {
    let mut t = Terminal::new(TestBackend::new(w, h)).unwrap();
    t.draw(|f| ui::draw(f, app)).unwrap();
    let buf = t.backend().buffer().clone();
    let mut s = String::new();
    for y in 0..h {
        let mut line = String::new();
        for x in 0..w {
            line.push_str(buf[(x, y)].symbol());
        }
        s.push_str(line.trim_end());
        s.push('\n');
    }
    s
}

pub(super) fn pump(app: &mut App) {
    app.drain();
    app.tick();
}

pub(super) fn wait(app: &mut App) {
    let t0 = Instant::now();
    while app.running() {
        pump(app);
        std::thread::sleep(Duration::from_millis(2));
        assert!(t0.elapsed() < Duration::from_secs(180), "job did not finish");
    }
    pump(app);
}

pub(super) fn key(app: &mut App, c: KeyCode) {
    app.on_key(KeyEvent::new(c, KeyModifiers::NONE));
}

/// Waits for the run to end by draining the bus only (no tick: the pace is the core's).
pub(super) fn wait_job(app: &mut App) {
    let t0 = Instant::now();
    while app.running() {
        app.drain();
        std::thread::sleep(Duration::from_millis(2));
        assert!(t0.elapsed() < Duration::from_secs(180), "job did not finish");
    }
    app.drain();
}

/// Selects a runnable model that has an N64 speed; false when there is none.
pub(super) fn select_paced(a: &mut App) -> bool {
    match a.entries.iter().position(|e| e.runnable() && e.n64_tps.map(|t| t > 0.0).unwrap_or(false)) {
        Some(i) => {
            a.sel = i;
            true
        }
        None => false,
    }
}

pub(super) fn ctrl(app: &mut App, c: char) {
    app.on_key(KeyEvent::new(KeyCode::Char(c), KeyModifiers::CONTROL));
}

pub(super) fn type_text(app: &mut App, s: &str) {
    for ch in s.chars() {
        key(app, KeyCode::Char(ch));
    }
}

pub(super) fn wait_chat(app: &mut App) {
    let t0 = Instant::now();
    while app.chat_busy() {
        pump(app);
        std::thread::sleep(Duration::from_millis(2));
        assert!(t0.elapsed() < Duration::from_secs(180), "chat turn did not finish");
    }
    pump(app);
}

/// Opens the chat view with a short reply budget.
pub(super) fn chat_app() -> App {
    let mut a = app();
    key(&mut a, KeyCode::Char('c'));
    assert_eq!(a.view, View::Chat);
    assert_eq!(a.focus, Focus::Prompt);
    a.chat.conv.cfg.reply_cap = 32;
    a
}

pub(super) fn say(a: &mut App, text: &str) {
    type_text(a, text);
    key(a, KeyCode::Enter);
    wait_chat(a);
}

/// Leaves the chat with an open turn: either the worker is still running, or (paced) the
/// worker is done and its tokens are queued behind the N64-speed display. False when
/// that state could not be reached with the models at hand.
pub(super) fn open_turn(a: &mut App, paced: bool) -> bool {
    if paced {
        if !select_paced(a) {
            return false;
        }
        a.n64_pace = true;
        a.chat.conv.cfg.reply_cap = 32;
    } else {
        a.chat.conv.cfg.reply_cap = 256;
    }
    type_text(a, "tell me about the wired");
    key(a, KeyCode::Enter);
    if paced {
        let t0 = Instant::now();
        while a.running() {
            a.drain();
            std::thread::sleep(Duration::from_millis(2));
            assert!(t0.elapsed() < Duration::from_secs(60));
        }
        a.drain();
        a.chat.pending.len() >= 3 && a.chat.conv.busy()
    } else {
        a.running() && a.chat.conv.busy()
    }
}

pub(super) const W: u16 = 150;

pub(super) const H: u16 = 46;

pub(super) fn mouse(a: &mut App, kind: MouseEventKind, x: u16, y: u16) {
    a.on_mouse(MouseEvent { kind, column: x, row: y, modifiers: KeyModifiers::NONE });
}

/// Draws a frame and returns a cell where a click resolves to a region matching `want`
/// (the last one drawn), found from the recorded regions rather than from coordinates.
pub(super) fn cell_of(a: &mut App, want: impl Fn(&Hit) -> bool) -> Option<(u16, u16)> {
    let _ = screen(a, W, H);
    let rects: Vec<ratatui::layout::Rect> = a.regions.borrow().hits.iter().rev().filter(|(_, h)| want(h)).map(|(r, _)| *r).collect();
    for r in rects {
        for y in r.y..r.y + r.height {
            for x in r.x..r.x + r.width {
                if a.hit_at(x, y).map(|h| want(&h)).unwrap_or(false) {
                    return Some((x, y));
                }
            }
        }
    }
    None
}

pub(super) fn click(a: &mut App, want: &Hit) {
    let (x, y) = cell_of(a, |h| h == want).unwrap_or_else(|| panic!("no clickable region for {want:?}"));
    mouse(a, MouseEventKind::Down(MouseButton::Left), x, y);
}

pub(super) fn right_click(a: &mut App, want: &Hit) {
    let (x, y) = cell_of(a, |h| h == want).unwrap_or_else(|| panic!("no clickable region for {want:?}"));
    mouse(a, MouseEventKind::Down(MouseButton::Right), x, y);
}

pub(super) fn has(a: &mut App, want: &Hit) -> bool {
    cell_of(a, |h| h == want).is_some()
}

/// A cell where the wheel resolves to a scroll region matching `want`.
pub(super) fn scroll_cell(a: &mut App, want: impl Fn(&Scroll) -> bool) -> (u16, u16) {
    let _ = screen(a, W, H);
    let rects: Vec<ratatui::layout::Rect> = a.regions.borrow().scrolls.iter().rev().filter(|(_, s)| want(s)).map(|(r, _)| *r).collect();
    for r in rects {
        let (x, y) = (r.x + r.width / 2, r.y + r.height / 2);
        if a.regions.borrow().scroll_at(x, y).map(|s| want(&s)).unwrap_or(false) {
            return (x, y);
        }
    }
    panic!("no scroll region");
}

pub(super) fn wheel(a: &mut App, x: u16, y: u16, up: bool) {
    mouse(a, if up { MouseEventKind::ScrollUp } else { MouseEventKind::ScrollDown }, x, y);
}

pub(super) fn wheel_on(a: &mut App, want: &Hit, up: bool) {
    let (x, y) = cell_of(a, |h| h == want).unwrap_or_else(|| panic!("no region for {want:?}"));
    wheel(a, x, y, up);
}

/// Fills an output pane with enough lines to scroll.
pub(super) fn fill_pane(a: &mut App, i: usize) {
    a.panes[i].active = true;
    a.panes[i].done = Some(StopReason::MaxTokens);
    for n in 0..200 {
        a.panes[i].toks.push(Tok { text: format!("line {n}\n"), stat: TokenStat::default(), special: false, marker: false });
    }
}

pub(super) fn runnable_ids(a: &App) -> Vec<String> {
    a.entries.iter().filter(|e| e.runnable()).map(|e| e.id.clone()).collect()
}

pub(super) fn count_hits(a: &mut App, want: impl Fn(&Hit) -> bool) -> usize {
    let _ = screen(a, W, H);
    a.regions.borrow().hits.iter().filter(|(_, h)| want(h)).count()
}

pub(super) fn fake_result(id: &str, variant: &str, ce: f64, val_ce: f64, n64: f64) -> VariantResult {
    VariantResult {
        model_id: id.into(),
        display_name: id.into(),
        family: "test".into(),
        variant: variant.into(),
        quant: variant.into(),
        top_k: None,
        n64_tps: Some(n64),
        rdram_mb: Some(4.8),
        val_ce: Some(val_ce),
        params: 1,
        tokens_scored: 10,
        ce,
        ppl: ce.exp(),
        relu2_active_pct: Some(10.0),
        relu2_active_pct_by_layer: vec![Some(9.0), Some(11.0)],
        block_active_pct: None,
        expert_load: Some(vec![3, 5, 2, 6]),
        expert_load_by_layer: None,
        expert_share_min: Some(0.1),
        expert_share_max: Some(0.4),
        mac_tps: 1000.0,
        seconds: 0.1,
        prompts: Vec::new(),
    }
}

pub(super) fn flags(a: &App) -> Vec<flag::FlagRecord> {
    let loaded = Ledger::at(&a.flag.dir).load().unwrap();
    assert_eq!(loaded.skipped, 0);
    loaded.records
}

pub(super) fn fkey(a: &mut App, n: u8) {
    key(a, KeyCode::F(n));
}

/// The ledger of a test app is under the system temp dir, never under the models root.
pub(super) fn assert_ledger_is_temp(a: &App) {
    assert!(a.flag.dir.starts_with(std::env::temp_dir()), "{}", a.flag.dir.display());
    assert!(!a.flag.dir.starts_with(&a.root), "{}", a.flag.dir.display());
}

/// A chat whose context is too small for its log: scripted turns, then a generated one.
pub(super) fn long_chat_app() -> App {
    let mut a = chat_app();
    a.chat.conv.cfg.ctx_cap = 192;
    a.chat.conv.cfg.kv_mode = KvMode::Prefix;
    let tok = a.tok.clone();
    for i in 0..9 {
        a.chat.conv.scripted_turn(&tok, &format!("uniq{i:02}q is the topic"), &format!("<mood:idle>reply {i}, with a few more words in it.")).unwrap();
    }
    say(&mut a, "uniq09q is the topic");
    assert_eq!(a.chat.conv.turns.len(), 10);
    a
}

pub(super) const GIB: u64 = 1 << 30;

pub(super) const TEXT_A: &str = "The Wired is not merely a network of computers";

pub(super) const TEXT_B: &str = "Present day, present time. The girl sat in front";

pub(super) fn tiny_root() -> PathBuf {
    PathBuf::from(format!("{}/tests/fixtures/root_tiny", env!("CARGO_MANIFEST_DIR")))
}

/// A fresh, empty directory of this test's own under the system's temporary directory. It
/// is removed when the test ends (`scratch`).
pub(super) fn lab_tmp(name: &str) -> PathBuf {
    static N: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    let d = std::env::temp_dir().join(format!("tachibana-lab-{}-{name}-{}", std::process::id(), N.fetch_add(1, Ordering::Relaxed)));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    scratch(d)
}

/// The app on the hermetic root over a fake machine with `available` bytes free: no
/// headroom, no safety margin, every probe sample fresh (as `tests/ops_wave3.rs`).
pub(super) fn lab_app(available: u64) -> (Arc<FixedProbe>, App) {
    let probe = Arc::new(FixedProbe::machine(64 * GIB, available, 8));
    let cfg = GovernorConfig { headroom_bytes: Some(0), safety_factor: 1.0, worker_overhead_bytes: 0, probe_ttl_ms: 0, ..Default::default() };
    let ctx = Ctx::open_with(tiny_root(), Governor::new(probe.clone(), cfg, None)).unwrap();
    let mut a = App::with_ctx(ctx).unwrap();
    a.report_dir = lab_tmp("reports");
    let mut a = owned(a);
    key(&mut a, KeyCode::Char('5'));
    assert_eq!(a.view, View::Lab);
    (probe, a)
}

pub(super) fn lab_wait(a: &mut App, what: &str, done: impl Fn(&mut App) -> bool) {
    let t0 = Instant::now();
    loop {
        pump(a);
        if done(a) {
            return;
        }
        std::thread::sleep(Duration::from_millis(2));
        assert!(t0.elapsed() < Duration::from_secs(180), "timed out: {what} (status: {})", a.status);
    }
}

/// Selects an op by typing its name into the browser, as a user would.
pub(super) fn lab_goto(a: &mut App, op: &str) {
    a.focus = Focus::Normal;
    while !a.lab.filter.is_empty() {
        key(a, KeyCode::Backspace);
    }
    type_text(a, op);
    let i = a.lab.visible().iter().position(|o| o.name == op).unwrap_or_else(|| panic!("{op} is not listed"));
    a.lab_select(i);
    assert_eq!(a.lab.form.op, op);
}

/// Sets a field of the form through the keyboard: select its row, Enter, type, Enter.
pub(super) fn lab_set(a: &mut App, field: &str, value: &str) {
    let row = a.lab.form.rows().iter().position(|r| a.lab.form.name(&r.path) == field).unwrap_or_else(|| panic!("no field {field}"));
    a.focus = Focus::LabForm;
    a.lab.form_sel = row;
    key(a, KeyCode::Enter);
    assert_eq!(a.focus, Focus::LabEdit, "{field} opens the edit box");
    ctrl(a, 'u');
    type_text(a, value);
    key(a, KeyCode::Enter);
    assert_eq!(a.focus, Focus::LabForm);
}

/// Types a model ID (or a directory) through the picker's last row.
pub(super) fn lab_pick_typed(a: &mut App, field: &str, value: &str) {
    let row = a.lab.form.rows().iter().position(|r| a.lab.form.name(&r.path) == field).unwrap_or_else(|| panic!("no field {field}"));
    a.focus = Focus::LabForm;
    a.lab.form_sel = row;
    key(a, KeyCode::Enter);
    assert!(a.lab.picker.is_some(), "{field} opens the model picker");
    key(a, KeyCode::End);
    key(a, KeyCode::Enter);
    assert_eq!(a.focus, Focus::LabEdit);
    type_text(a, value);
    key(a, KeyCode::Enter);
    assert!(a.lab.picker.is_none() && a.focus == Focus::LabForm);
}

/// The memory-guard scope the bus keeps for the app's calls under `label` (`"arena"`,
/// `"lab"`; none: the scope the playground, the chat and the eval view share).
pub(super) fn scope_of(a: &App, label: Option<&str>) -> SessionScope {
    a.ctx.scope_of(&a.client.caller(label))
}

pub(super) fn lab_resources(a: &App, scope: &SessionScope) -> Value {
    ops::run_op(&a.ctx, "resources", json!({}), &JobCtl::new("test").in_session(scope)).unwrap()
}

/// A valid sample for every field the schema requires (`all`: for every field).
pub(super) fn fill(n: &mut lab_form::Node, all: bool, model: &str, dir: &str) {
    let want = n.required || all;
    if !want {
        return;
    }
    let bound = |k: &str| n.schema.get(k).and_then(|x| x.as_f64());
    match n.kind {
        Kind::Object => {
            for c in &mut n.children {
                fill(c, all, model, dir);
            }
        }
        Kind::Array => {
            if n.children.is_empty() {
                n.add_item();
            }
            for c in &mut n.children {
                fill(c, all, model, dir);
            }
        }
        Kind::Str => n.text = "x".into(),
        Kind::Path => n.text = dir.into(),
        Kind::Model => n.text = model.into(),
        Kind::Models => n.picks = vec![model.to_string()],
        Kind::Int => n.text = format!("{}", (bound("minimum").unwrap_or(1.0).max(1.0)).min(bound("maximum").unwrap_or(f64::MAX)) as i64),
        Kind::Num => n.text = format!("{}", 0.5f64.max(bound("minimum").unwrap_or(0.5)).min(bound("maximum").unwrap_or(0.5).max(bound("minimum").unwrap_or(0.5)))),
        Kind::Bool => n.flag = true,
        Kind::Enum => n.sel = 0,
        Kind::Raw => {
            let t = lab_form::type_names(&n.schema);
            let has = |x: &str| t.iter().any(|y| y == x);
            n.text = if has("object") || t.is_empty() { "{}" } else if has("array") { "[]" } else if has("string") { "x" } else if has("boolean") { "true" } else { "1" }.into();
        }
    }
    n.set = true;
}

/// One fixture result per schema an adapter claims, each produced by the op itself on
/// the hermetic root: (the report's schema, the result, the arguments).
pub(super) fn lab_fixtures(a: &App, dir: &std::path::Path) -> Vec<(String, Value, Value)> {
    use tachibana::latent::{direction, neighbors};
    use tachibana::steer::vector::{ApplySpec, FitSpec, Positions, SweepSpec};
    use tachibana::steer::{GenSpec, Quant};
    let ctx = &a.ctx;
    let toks = |t: &str| ctx.tok.encode(t, true, false);
    let texts = [TEXT_A, TEXT_B, "People say the network is only a medium"];
    let docs: Vec<Vec<u32>> = texts.iter().map(|t| toks(t)).collect();
    let mut out: Vec<(String, Value, Value)> = Vec::new();
    let mut run = |op: &str, args: Value| -> Value {
        let r = ops::run_op(ctx, op, args.clone(), &JobCtl::new("fixture")).unwrap_or_else(|e| panic!("{op}: {e:#}"));
        let (_, schema) = lab_render::report_of(&r);
        out.push((schema, r.clone(), args));
        r
    };
    let path = |p: &str| dir.join(p).to_str().unwrap().to_string();
    run("generate", json!({"model": "tiny-dense", "prompt": "the wired is", "max_tokens": 6, "seed": 3, "per_token": true}));
    run("score", json!({"model": "tiny-dense", "text": TEXT_A, "per_token": true}));
    run("compare", json!({"a": {"model": "tiny-dense"}, "b": {"model": "tiny-moe"}, "prompt": "the wired is", "max_tokens": 6, "seed": 3, "per_token": true}));
    run("trace_lens", json!({"model": "tiny-dense", "text": TEXT_A}));
    run("trace_dla", json!({"model": "tiny-dense", "text": TEXT_A}));
    run("trace_attn", json!({"model": "tiny-dense", "text": TEXT_A}));
    run("trace_flow", json!({"model": "tiny-dense", "text": TEXT_A, "spec": {"lens_top_k": 2, "top_neurons": 4, "neuron_bins": 8, "embed_cloud": 8}}));
    let (clean, mut corrupt) = (docs[0].clone(), docs[0].clone());
    let last = corrupt.len() - 2;
    corrupt[last] = corrupt[last] % 200 + 20;
    run("trace_patch", json!({"model": "tiny-dense", "spec": {"clean": clean, "corrupt": corrupt, "metric": {"kind": "target_logprob", "token": clean[clean.len() - 1]}, "threads": 2, "top": 5}}));
    run("precision_matrix", json!({"models": ["tiny-dense"], "spec": {"threads": 2}}));
    run("precision_whatif", json!({"models": ["tiny-dense"], "spec": {"threads": 2, "roles": null}}));
    run("precision_kv", json!({"models": ["tiny-dense"], "spec": {"threads": 2}}));
    run("precision_report", json!({"models": ["tiny-dense"], "spec": {"matrix": {"threads": 2}, "whatif": null, "kv": {"threads": 2}}}));
    let found = run("neuron_find", json!({"model": "tiny-dense", "texts": texts}));
    let top = &found["report"]["units"][0];
    run("neuron_edit", json!({"model": "tiny-dense", "doc_texts": texts, "prompt_texts": [TEXT_A], "spec": {"interventions": [{"kind": "ablate", "layer": top["layer"], "indices": [top["index"]]}], "targets": [20], "generate": {"max_tokens": 8}}}));
    let gen = GenSpec { max_tokens: 8, ..GenSpec::default() };
    let mut fit = serde_json::to_value(FitSpec { site: "resid_post.0".into(), quant: Quant::Fp32, positions: Positions::Last, top_k: None, model_sha256: None }).unwrap();
    fit.as_object_mut().unwrap().remove("model_sha256");
    let vpath = path("vector.json");
    run("steer_fit", json!({"model": "tiny-dense", "pos_texts": [texts[0], texts[2]], "neg_texts": [texts[1]], "spec": fit, "out_path": vpath}));
    run("steer_apply", json!({"model": "tiny-dense", "vector_path": vpath, "spec": ApplySpec { scale: 4.0, norm_matched: true, quants: Quant::BOTH.to_vec(), prompts: vec![docs[0].clone()], include_prompt: false, generate: gen.clone(), top_k: None }}));
    run("steer_sweep", json!({"model": "tiny-dense", "vector_path": vpath, "spec": SweepSpec { scales: vec![-2.0, 0.0, 2.0], norm_matched: true, quants: vec![Quant::Fp32], prompts: vec![docs[0].clone()], targets: vec![40, 41], pos_docs: vec![docs[0].clone(), docs[2].clone()], neg_docs: vec![docs[1].clone()], generate: gen, top_k: None }}));
    let store = path("store");
    run("latent_capture", json!({"model": "tiny-dense", "texts": texts, "spec": {"sites": ["embed", "resid_post.0"], "positions": "all", "threads": 2, "covariance": true}, "out_dir": store}));
    run("latent_stats", json!({"store": store}));
    run("latent_project", json!({"store": store, "spec": {"site": "resid_post.0", "components": 2, "points": 8, "seed": 1}}));
    let ns = neighbors::NeighborSpec { space: neighbors::Space::Embedding { projected: false }, query: neighbors::Query::Token { token: 5 }, metric: neighbors::Metric::Cosine, k: 4, quant: tachibana::model::QuantPlan::FP32, exclude_query: true };
    run("latent_neighbors", json!({"model": "tiny-dense", "spec": ns}));
    let ds = direction::DirectionSpec { space: neighbors::Space::Store { site: "resid_post.0".into() }, terms: vec![direction::Term::Row { row: 1, weight: 1.0 }, direction::Term::Mean { weight: -1.0 }], metric: neighbors::Metric::Cosine, k: 2, lens_top: 4, hist_bins: 4, quant: tachibana::model::QuantPlan::FP32, write_vector: None, label: None };
    run("latent_direction", json!({"model": "tiny-dense", "store": store, "spec": ds}));
    out
}

/// The session reservations on the governor's books, as the `resources` op shows them:
/// (label, bytes), sorted.
pub(super) fn sessions(a: &App) -> Vec<(String, u64)> {
    let res = lab_resources(a, &a.ctx.session);
    let mut v: Vec<(String, u64)> = res["status"]["reservations"].as_array().unwrap().iter().filter(|r| r["kind"] == "session").map(|r| (r["label"].as_str().unwrap().to_string(), r["bytes"].as_u64().unwrap())).collect();
    assert_eq!(res["status"]["by_kind"]["session"]["count"].as_u64().unwrap_or(0) as usize, v.len());
    v.sort();
    v
}

/// Waits for the books to show exactly these sessions. `drain`: let the app take what
/// the bus has for it meanwhile (a run's sessions go back when its worker in the core ends).
pub(super) fn await_sessions(a: &mut App, drain: bool, want: &[(&str, u64)], what: &str) {
    let mut want: Vec<(String, u64)> = want.iter().map(|(l, b)| (format!("{l} session"), *b)).collect();
    want.sort();
    let t0 = Instant::now();
    loop {
        if drain {
            pump(a);
        }
        let have = sessions(a);
        if have == want {
            return;
        }
        std::thread::sleep(Duration::from_millis(2));
        assert!(t0.elapsed() < Duration::from_secs(120), "{what}: the books show {have:?}, expected {want:?} (status: {})", a.status);
    }
}

/// What one session of a model costs at a context cap (0: its own context length).
pub(super) fn session_bytes(a: &App, id: &str, cap: usize) -> u64 {
    let cfg = a.entry(id).and_then(|e| e.cfg.as_ref()).unwrap();
    tachibana::resources::estimate_session(cfg, if cap == 0 { cfg.seq_len } else { cap }).total_bytes
}

pub(super) fn select_model(a: &mut App, id: &str) {
    a.sel = a.entries.iter().position(|e| e.id == id).unwrap();
}

pub(super) fn copy_tree(from: &std::path::Path, to: &std::path::Path) {
    std::fs::create_dir_all(to).unwrap();
    for e in std::fs::read_dir(from).unwrap() {
        let e = e.unwrap();
        let dest = to.join(e.file_name());
        if e.file_type().unwrap().is_dir() {
            copy_tree(&e.path(), &dest);
        } else {
            std::fs::copy(e.path(), &dest).unwrap();
        }
    }
}

/// Writes a model's weights again with one tensor negated, as a new export would: the
/// same names and shapes, other values, a later file time.
pub(super) fn reexport(dir: &std::path::Path, stamp: u64) {
    let path = dir.join("model.safetensors");
    let mut bytes = std::fs::read(&path).unwrap();
    let n = u64::from_le_bytes(bytes[..8].try_into().unwrap()) as usize;
    let header: Value = serde_json::from_slice(&bytes[8..8 + n]).unwrap();
    let t = &header["tok_emb.weight"];
    assert_eq!(t["dtype"], "F32");
    let (from, to) = (t["data_offsets"][0].as_u64().unwrap() as usize, t["data_offsets"][1].as_u64().unwrap() as usize);
    for i in (8 + n + from..8 + n + to).step_by(4) {
        bytes[i + 3] ^= 0x80;
    }
    std::fs::write(&path, &bytes).unwrap();
    let f = std::fs::File::options().write(true).open(&path).unwrap();
    f.set_modified(std::time::SystemTime::now() + Duration::from_secs(60 * stamp)).unwrap();
}

/// As `lab_app`, in the playground, with `warn` as the environment's policy: a load
/// that does not fit goes ahead with a warning.
pub(super) fn warn_app(available: u64) -> (Arc<FixedProbe>, App) {
    let probe = Arc::new(FixedProbe::machine(64 * GIB, available, 8));
    let cfg = GovernorConfig { headroom_bytes: Some(0), safety_factor: 1.0, worker_overhead_bytes: 0, probe_ttl_ms: 0, ..Default::default() };
    let ctx = Ctx::open_with(tiny_root(), Governor::new(probe.clone(), cfg, Some(Policy::Warn))).unwrap();
    let mut a = App::with_ctx(ctx).unwrap();
    a.report_dir = lab_tmp("warn-reports");
    (probe, owned(a))
}

/// The comparison of made-up output as `run_state` gives it for a run (`compare`: the pair
/// table of two sides, the summary of every side, the agreement of every two), figured
/// from the panes by the same definitions. The view shows it as it shows the core's.
pub(super) fn fake_compare(a: &App, pa: usize, pb: usize) -> Value {
    let n = a.arena_run.min(a.panes.len());
    let toks: Vec<Vec<&Tok>> = a.panes.iter().map(|p| if p.active { p.toks.iter().filter(|t| !t.marker).collect() } else { Vec::new() }).collect();
    let none: Vec<&Tok> = Vec::new();
    let of = |i: usize| toks.get(i).unwrap_or(&none);
    let same = |x: &[&Tok], y: &[&Tok]| (0..x.len().min(y.len())).filter(|&i| x[i].stat.id == y[i].stat.id).count();
    let differs = |x: &[&Tok], y: &[&Tok]| (0..x.len().min(y.len())).find(|&i| x[i].stat.id != y[i].stat.id);
    let summary: Vec<Value> = (0..n)
        .map(|i| {
            let t = of(i);
            let len = t.len().max(1) as f64;
            let lp = t.iter().map(|x| x.stat.logprob as f64).sum::<f64>() / len;
            let h = t.iter().map(|x| x.stat.entropy as f64).sum::<f64>() / len;
            json!({"side": i, "n": t.len(), "mean_logprob": lp, "ppl": (-lp).exp(), "mean_entropy": h, "mac_tps": a.panes[i].mac_tps, "n64_tps": a.panes[i].n64_tps, "differs_at": differs(t, of(0))})
        })
        .collect();
    let agreement: Vec<Vec<Option<f64>>> = (0..n)
        .map(|i| {
            (0..n)
                .map(|j| {
                    let common = of(i).len().min(of(j).len());
                    (common > 0).then(|| same(of(i), of(j)) as f64 / common as f64)
                })
                .collect()
        })
        .collect();
    let (ta, tb) = (of(pa), of(pb));
    let cell = |t: &Tok| json!({"id": t.stat.id, "piece": t.text, "special": t.special, "logprob": t.stat.logprob, "entropy": t.stat.entropy});
    let rows: Vec<Value> = (0..ta.len().max(tb.len()))
        .map(|i| {
            let mut row = json!({"index": i});
            if let Some(t) = ta.get(i) {
                row["a"] = cell(t);
            }
            if let Some(t) = tb.get(i) {
                row["b"] = cell(t);
            }
            if let (Some(x), Some(y)) = (ta.get(i), tb.get(i)) {
                row["delta"] = json!(y.stat.logprob - x.stat.logprob);
            }
            row
        })
        .collect();
    json!({"pair": {"a": pa, "b": pb, "common": ta.len().min(tb.len()), "same_tokens": same(ta, tb), "first_difference": differs(ta, tb), "rows": rows}, "summary": summary, "agreement": agreement})
}
