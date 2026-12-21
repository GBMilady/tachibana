//! The settings tab: what it draws at every size, that every row of `settings::DEFS` can be
//! changed from it, that a change is applied and saved at once and only to the save target
//! handed in, what "comes from" says when something outranks the file, and the profiles.
//!
//! Every app here is on the built-in settings (`support::app`, `lab_app`) and gets its
//! save target, when a test wants one, under a directory of its own in the temporary
//! directory. No test reads or writes a settings file of the user.

use super::support::*;
use crate::tui::mouse::{Act, SettingsCmd};
use crate::tui::settings_view::{self, Modal, N, P_BACK, P_BACKDROP, P_FWD, P_POP_ROW, P_VALUE};
use crate::tui::glyph;
use crate::tui::theme::{Depth, ThemeId};
use ratatui::layout::Rect;
use tachibana::settings::{self, key, Extends, Kind, Settings, Source, DEFS};

/// The app on the hermetic root, in the settings tab.
fn tab() -> App {
    let (_probe, mut a) = lab_app(64 * GIB);
    a.switch_view(View::Settings);
    assert_eq!((a.view, a.focus), (View::Settings, Focus::Normal));
    assert!(a.ctx.settings().save_to.is_none() && a.ctx.settings().file().is_none(), "a test app has no settings file");
    a
}


/// The same, on the settings of a file that does not exist yet in a directory of its own:
/// the save target of that app. Returns the app and the file.
fn tab_with_file(name: &str) -> (App, PathBuf) {
    let path = lab_tmp(name).join("settings.json");
    let mut a = tab();
    a.use_settings(Settings::load(&path, None).unwrap());
    assert_eq!(a.ctx.settings().save_to.as_deref(), Some(path.as_path()));
    assert!(!path.exists(), "loading writes nothing");
    (a, path)
}

/// Changes the settings of the run under the tab, as a test sets a scene up: in the
/// context, which is what the tab reads and changes (the shell's copy with it, through
/// `App::change_settings`), and the tab is told that the run has other settings now, as
/// `App::use_settings` tells it.
fn set_up<R>(a: &mut App, change: impl FnOnce(&mut Settings) -> R) -> R {
    let r = a.change_settings(change);
    a.settings_mirror();
    r
}

fn idx(k: &str) -> usize {
    DEFS.iter().position(|d| d.key == k).unwrap_or_else(|| panic!("{k} is not a setting"))
}

/// Puts the list's cursor on a setting with the keyboard: the list, its first row, down.
fn goto(a: &mut App, k: &str) -> usize {
    let i = idx(k);
    if a.focus == Focus::Normal {
        key(a, KeyCode::Tab);
    }
    assert_eq!(a.focus, Focus::Settings);
    key(a, KeyCode::Home);
    for _ in 0..i {
        key(a, KeyCode::Down);
    }
    assert_eq!(a.settings_ui.sel, i, "{k}");
    i
}

fn region(a: &App, hit: &Hit) -> Option<Rect> {
    a.regions.borrow().find(hit)
}

/// The screen row a setting is drawn on, at a size.
fn row_text(a: &mut App, w: u16, h: u16, i: usize) -> String {
    let s = screen(a, w, h);
    let r = region(a, &Hit::Setting(i)).unwrap_or_else(|| panic!("{} is not on screen at {w}x{h}:\n{s}", DEFS[i].key));
    s.lines().nth(r.y as usize).unwrap().to_string()
}

fn inside(r: Rect, of: Rect) -> bool {
    r.x >= of.x && r.y >= of.y && r.right() <= of.right() && r.bottom() <= of.bottom()
}

fn reload(path: &std::path::Path) -> Settings {
    Settings::load(path, None).unwrap()
}

const SIZES: [(u16, u16); 6] = [(70, 18), (80, 24), (100, 30), (120, 36), (160, 40), (200, 50)];

/// Section 10 at the six sizes: the groups with their counts and the profiles at the left,
/// the list with its columns, the panel about the cursor row under it and, from 160
/// columns, beside it. Everything the tab records is inside the body; the cursor row of
/// every setting can be brought on screen; nothing of the list reaches into the panel.
#[test]
fn the_tab_is_whole_at_every_size() {
    let mut a = tab();
    for (w, h) in SIZES {
        key(&mut a, KeyCode::Home);
        let s = screen(&mut a, w, h);
        let body = a.layout.body;
        let lines: Vec<&str> = s.lines().collect();
        assert!(lines.iter().all(|l| l.chars().count() <= w as usize) && lines.len() == h as usize, "{w}x{h}");
        // the left column: its title, every group with the number of its settings, About, the profiles
        assert!(lines[body.y as usize].contains("Settings"), "{w}x{h}\n{s}");
        for (g, group) in settings::GROUPS.iter().enumerate() {
            let n = DEFS.iter().filter(|d| d.group == *group).count();
            let r = region(&a, &Hit::SettingGroup(g)).unwrap_or_else(|| panic!("{w}x{h}: group {g}\n{s}"));
            let line: String = lines[r.y as usize].chars().take(r.right() as usize).collect();
            assert!(line.contains(group.label()) && line.trim_end().ends_with(&n.to_string()), "{w}x{h}: {line:?}");
        }
        assert!(region(&a, &Hit::SettingGroup(N)).is_some() && s.contains("About"), "{w}x{h}\n{s}");
        // the column rule, on every row of the body, and the tab rule above it
        let rule = region(&a, &Hit::Setting(0)).unwrap().x - 1;
        for y in body.y..body.bottom() {
            let c = lines[y as usize].chars().nth(rule as usize).unwrap_or(' ');
            assert!("│├┤┼".contains(c), "{w}x{h}: row {y} has {c:?} on the column rule\n{s}");
        }
        assert_eq!(lines[body.y as usize - 1].chars().nth(rule as usize), Some('┬'), "{w}x{h}");
        assert!(lines[body.y as usize - 1].chars().all(|c| "─━┬".contains(c)), "{w}x{h}: {}", lines[body.y as usize - 1]);
        // the list: its group title, its column header with a gap before every column
        let head = lines[body.y as usize + 1];
        assert!(lines[body.y as usize].contains("Sampling  what a new session starts with"), "{w}x{h}\n{s}");
        assert!(head.contains("  setting") && head.contains("  value") && head.contains("  comes from"), "{w}x{h}: {head}");
        assert_eq!(head.contains("  applies to"), w >= 100, "{w}x{h}: {head}");
        // the panel: under the list below 160 columns, a third column from 160
        let third = w >= 160;
        if third {
            let side = (w - 47) as usize;
            assert!((body.y..body.bottom()).all(|y| "│├┤┼".contains(lines[y as usize].chars().nth(side).unwrap_or(' '))), "{w}x{h}\n{s}");
            assert!(lines[body.y as usize].chars().skip(side).collect::<String>().contains("Temperature"), "{w}x{h}\n{s}");
            assert!(lines[body.y as usize + 1].chars().skip(side).collect::<String>().contains("sampling.temperature   setting 1 of 9"), "{w}x{h}\n{s}");
        } else {
            assert!(lines.iter().any(|l| l.contains("─ Temperature ") && l.contains(" setting 1 of 9 ─")), "{w}x{h}\n{s}");
        }
        assert!(s.contains("Sampling temperature; 0 is greedy."), "{w}x{h}\n{s}");
        // what the tab records: inside the body, the two panes side by side
        {
            let reg = a.regions.borrow();
            let mine = |h: &Hit| matches!(h, Hit::Setting(_) | Hit::SettingGroup(_) | Hit::Profile(_));
            assert!(reg.hits.iter().filter(|(_, h)| mine(h)).all(|(r, _)| inside(*r, body)), "{w}x{h}");
            assert!(reg.scrolls.iter().filter(|(_, sc)| matches!(sc, Scroll::Settings(_))).all(|(r, _)| inside(*r, body)), "{w}x{h}");
            assert!(reg.tips.iter().filter(|(_, t)| matches!(t, Tip::Setting(k) if *k != key::PROFILE) || matches!(t, Tip::Text(_))).all(|(r, _)| inside(*r, body)), "{w}x{h}");
            let (groups, list) = (reg.pane_of(Focus::Normal).unwrap(), reg.pane_of(Focus::Settings).unwrap());
            assert!(inside(groups, body) && inside(list, body) && groups.right() <= list.x, "{w}x{h}: {groups:?} {list:?}");
        }
        // every setting: its cursor row comes on screen, with its name, above or beside the panel
        key(&mut a, KeyCode::Tab);
        for (i, d) in DEFS.iter().enumerate() {
            let line = row_text(&mut a, w, h, i);
            let r = region(&a, &Hit::Setting(i)).unwrap();
            let cells: String = line.chars().skip(r.x as usize).take(r.width as usize).collect();
            let shown: String = d.name.chars().take(12).collect();
            assert!(cells.starts_with(&format!("▸ {shown}")), "{w}x{h}: {} is drawn as {cells:?}", d.key);
            let s = screen(&mut a, w, h);
            // the panel's header rule starts on the column rule: the setting's name, then its key or the rule
            let header = |l: &str| {
                let from_rule: String = l.chars().skip(rule as usize + 1).collect();
                from_rule.starts_with(&format!("─ {} ─", d.name)) || from_rule.starts_with(&format!("─ {}  {} ", d.name, d.key))
            };
            let panel_top = if third { body.bottom() } else { s.lines().position(header).unwrap_or_else(|| panic!("{w}x{h}: no panel for {}\n{s}", d.key)) as u16 };
            assert!(r.y >= body.y + 2 && r.y < panel_top, "{w}x{h}: {} at row {} reaches the panel at {panel_top}", d.key, r.y);
            if third {
                assert!(r.right() <= w - 47, "{w}x{h}: {}", d.key);
            }
            key(&mut a, KeyCode::Down);
        }
        key(&mut a, KeyCode::Home);
        key(&mut a, KeyCode::BackTab);
        assert_eq!(a.focus, Focus::Normal);
    }
    // About: read only, at the end of the list, reached from the groups and by the wheel
    let mut a = tab();
    for _ in 0..N {
        key(&mut a, KeyCode::Down);
    }
    assert_eq!(a.settings_ui.group, N);
    for (w, h) in [(80, 24), (120, 36), (200, 50)] {
        let s = screen(&mut a, w, h);
        for want in ["─ About  read only ", &format!("tachibana {}", env!("CARGO_PKG_VERSION")), "models root", "settings file   none: this run reads and writes no se", &format!("{} in the registry", ops::OPS.len()), "strict root", "glyphs          ─│┌┐└┘├┤┬┴┼━█░▒▌▀▄←↑→↓■□▲▼▸◂▴▾●○◆◇×·²"] {
            assert!(s.contains(want), "{w}x{h}: {want:?}\n{s}");
        }
    }
    let mut a = tab();
    let (x, y) = scroll_cell(&mut a, |sc| *sc == Scroll::Settings(1));
    for _ in 0..40 {
        wheel(&mut a, x, y, false);
    }
    assert!(screen(&mut a, W, H).contains("in the registry") && a.settings_ui.sel == 0, "the wheel scrolls the list to its end and leaves the cursor");
    key(&mut a, KeyCode::Tab);
    key(&mut a, KeyCode::Down);
    assert!(region(&a, &Hit::Setting(1)).is_none() && row_text(&mut a, W, H, 1).contains("Top-p"), "an arrow key brings the cursor row back");
}

/// Focus and selection show without colour: the focused column's title has the caret and
/// every cursor row has one, and `?` explains the cursor row.
#[test]
fn focus_and_cursor_show_without_colour_and_explain_themselves() {
    let mut a = tab();
    a.depth = Depth::None;
    let frame = |a: &mut App| screen(a, 120, 36);
    let groups = frame(&mut a);
    assert!(groups.contains(" ▸ Settings") && groups.contains(" ▸ Sampling") && groups.contains("│  Sampling  what a new session"), "{groups}");
    key(&mut a, KeyCode::Down);
    let chat = frame(&mut a);
    assert!(chat.contains(" ▸ Chat ") && chat.contains("│▸ Context cap") && chat.contains("─ Context cap  chat.ctx_cap "), "the list follows the group cursor\n{chat}");
    key(&mut a, KeyCode::Tab);
    let list = frame(&mut a);
    assert_eq!(a.focus, Focus::Settings);
    assert!(list.contains("   Settings") && list.contains("│▸ Chat  what a new conversation") && list.contains("│▸ Context cap"), "{list}");
    key(&mut a, KeyCode::Down);
    assert!(frame(&mut a).contains("│▸ Reply cap                   ◂ 128 ▸"), "the arrows of a stepper show on the focused cursor row\n{}", frame(&mut a));
    key(&mut a, KeyCode::Tab);
    assert_eq!(a.focus, Focus::Normal, "Tab goes round the two panes");
    // ? on the cursor row of the list, and of the groups
    key(&mut a, KeyCode::Tab);
    key(&mut a, KeyCode::Char('?'));
    assert_eq!(a.balloon.as_ref().map(|(t, _)| t.clone()), Some(Tip::Setting(key::CHAT_REPLY_CAP)));
    let s = frame(&mut a);
    assert!(s.contains("─ Reply cap ─") && s.contains("New tokens at most per reply."), "{s}");
    // any key closes the balloon; Shift-Tab also goes back to the groups
    key(&mut a, KeyCode::BackTab);
    assert!(a.balloon.is_none() && a.focus == Focus::Normal);
    key(&mut a, KeyCode::Char('?'));
    assert!(matches!(a.balloon.as_ref().map(|(t, _)| t.clone()), Some(Tip::Text(t)) if t.starts_with("Chat: what a new conversation starts with.")), "{:?}", a.balloon);
}

/// The two rules of the redesign, for every state of the tab (the scenes of `rules.rs`
/// hold the tab as it opens only): every cell drawn holds one character one cell wide, and
/// without colour no cell carries one, at the four sizes of those tests and in ASCII.
#[test]
fn every_state_of_the_tab_keeps_the_glyph_and_colour_rules() {
    type Scene = (&'static str, fn(&mut App));
    let scenes: [Scene; 10] = [
        ("the groups", |_| {}),
        ("the list", |a| {
            goto(a, key::PRECISION);
        }),
        ("about", |a| {
            for _ in 0..N {
                key(a, KeyCode::Down);
            }
        }),
        ("no match", |a| type_text(a, "zzz")),
        ("outranked", |a| {
            set_up(a, |s| {
                s.capture_env(&|n| (n == "TACHIBANA_MEM_GUARD").then(|| "warn".to_string()));
                s.set(key::MEM_POLICY, json!("off")).unwrap();
            });
            goto(a, key::MEM_POLICY);
        }),
        ("a value being typed", |a| {
            goto(a, key::CHAT_SYSTEM);
            key(a, KeyCode::Enter);
            a.settings_ui.edit.insert("one line\nand a second\twith a tab");
        }),
        ("the theme's choices", |a| {
            goto(a, key::THEME);
            key(a, KeyCode::Left);
        }),
        ("new profile", |a| {
            a.act(Act::Settings(SettingsCmd::NewProfile));
            type_text(a, "agent-eval");
        }),
        ("delete profile", |a| {
            set_up(a, |s| s.profile_create("agent-eval", Extends::Shared)).unwrap();
            key(a, KeyCode::End);
            key(a, KeyCode::Delete);
        }),
        ("the directory browser", |a| {
            goto(a, key::REPORTS);
            key(a, KeyCode::Char('b'));
        }),
    ];
    for (name, open) in scenes {
        let mut a = tab();
        open(&mut a);
        for (w, h) in [(70, 18), (80, 24), (120, 36), (200, 50)] {
            for (depth, ascii) in [(Depth::True, false), (Depth::None, false), (Depth::Indexed, true)] {
                a.depth = depth;
                a.glyphs = if ascii { glyph::GlyphSet::Ascii } else { glyph::GlyphSet::Full };
                let mut t = Terminal::new(TestBackend::new(w, h)).unwrap();
                t.draw(|f| ui::draw(f, &mut a)).unwrap();
                let buf = t.backend().buffer().clone();
                let off = glyph::not_one_cell_in(&buf);
                assert!(off.is_empty(), "{name} at {w}x{h}: {off:?}");
                if ascii {
                    assert!(buf.content.iter().all(|c| c.symbol().is_ascii()), "{name} at {w}x{h}: the ASCII set");
                }
                if depth == Depth::None {
                    let coloured = buf.content.iter().filter(|c| c.fg != ratatui::style::Color::Reset || c.bg != ratatui::style::Color::Reset).count();
                    assert_eq!(coloured, 0, "{name} at {w}x{h}: cells coloured although the depth is none");
                }
            }
        }
    }
    // a popup holds the keyboard: its cursor row shows without colour, and so does a moved cursor
    let mut a = tab();
    a.depth = Depth::None;
    set_up(&mut a, |s| s.profile_create("agent-eval", Extends::Shared)).unwrap();
    key(&mut a, KeyCode::End);
    key(&mut a, KeyCode::Delete);
    let cancel = screen(&mut a, 120, 36);
    key(&mut a, KeyCode::Up);
    let delete = screen(&mut a, 120, 36);
    assert!(cancel.contains("▸ Esc  Cancel") && delete.contains("▸ 1    Delete agent-eval") && cancel != delete);
}

/// A control of a view changes the session only, and the tab shows that as `session`. A
/// change in the tab then replaces the session's value, also when it puts the setting
/// back to the value the app started with: the control follows and nothing comes back.
#[test]
fn a_change_in_the_tab_replaces_what_a_view_control_set_for_the_session() {
    let (mut a, path) = tab_with_file("settings-session");
    // in the playground: the temperature and the precision by their keys, the theme by the View menu
    a.switch_view(View::Playground);
    key(&mut a, KeyCode::Char('t'));
    key(&mut a, KeyCode::Char('t'));
    key(&mut a, KeyCode::Char('q'));
    a.act(Act::Theme(ThemeId::of("nord")));
    assert!((a.temperature - 0.9).abs() < 1e-6 && !a.qat && a.theme == ThemeId::of("nord") && !path.exists(), "a control saves nothing");
    a.switch_view(View::Settings);
    for (k, value) in [(key::TEMPERATURE, "0.9"), (key::PRECISION, "FP32"), (key::THEME, "Nord")] {
        let i = goto(&mut a, k);
        let line = row_text(&mut a, 120, 36, i);
        assert!(line.contains(value) && line.contains("session"), "{k}: {line}");
        assert!(screen(&mut a, 120, 36).contains(&format!("in force    {value} from session; the saved value is")), "{k}");
    }
    // Del: back to the built-in, although that is what the shell applied last
    for k in [key::TEMPERATURE, key::PRECISION, key::THEME] {
        goto(&mut a, k);
        key(&mut a, KeyCode::Delete);
        assert!(a.status.starts_with("saved: "), "{k}: {}", a.status);
        key(&mut a, KeyCode::Down);
        key(&mut a, KeyCode::Up);
        assert_eq!((a.ctx.settings().source(k), a.ctx.settings().session_values().contains_key(k)), (Source::BuiltIn, false), "{k}: it does not come back as a session value");
    }
    assert!((a.temperature - 0.7).abs() < 1e-6 && a.qat && a.theme == ThemeId::of("tokyo-night"));
    assert!(reload(&path).is_plain());
    // the same for a whole group
    a.switch_view(View::Playground);
    key(&mut a, KeyCode::Char('t'));
    key(&mut a, KeyCode::Char('q'));
    a.switch_view(View::Settings);
    assert_eq!(a.ctx.settings().source(key::PRECISION), Source::Session);
    goto(&mut a, key::SEED);
    a.act(Act::Settings(SettingsCmd::ResetGroup));
    assert_eq!(a.status, "saved: Sampling is back to the built-in defaults (2 settings changed)");
    key(&mut a, KeyCode::Down);
    assert!((a.temperature - 0.7).abs() < 1e-6 && a.qat && a.ctx.settings().session_values().is_empty(), "{}", a.status);
    // and an arrow on a session value steps from it
    a.switch_view(View::Playground);
    key(&mut a, KeyCode::Char('t'));
    a.switch_view(View::Settings);
    goto(&mut a, key::TEMPERATURE);
    key(&mut a, KeyCode::Right);
    assert_eq!((a.status.as_str(), a.ctx.settings().source(key::TEMPERATURE), reload(&path).get(key::TEMPERATURE)), ("saved: Temperature = 0.9", Source::Saved, json!(0.9)));
    let _ = std::fs::remove_dir_all(path.parent().unwrap());
}

/// The value typed for a setting that the arrows do not step.
fn typed_for(d: &settings::Def, dir: &std::path::Path) -> String {
    match d.kind {
        Kind::Text => "be brief, be kind".to_string(),
        Kind::Dir { .. } => {
            let sub = dir.join(d.key.replace('.', "-"));
            std::fs::create_dir_all(&sub).unwrap();
            sub.display().to_string()
        }
        Kind::Paths => {
            let file = dir.join("extra.json");
            std::fs::write(&file, "[]").unwrap();
            file.display().to_string()
        }
        Kind::Sort => "ce asc".to_string(),
        other => panic!("{}: {other:?} is stepped, not typed", d.key),
    }
}

/// Every row of `DEFS` can be changed from the tab by keys alone. Each change is applied
/// at once (the app and the operations context follow), saved at once and atomically to
/// the save target and nowhere else, comes from `saved` and not from the session; `Del`
/// puts it back to the built-in default, which is then no longer in the file.
#[test]
fn every_setting_is_edited_in_place_applied_and_saved_at_once() {
    let (mut a, path) = tab_with_file("settings-every");
    let dir = path.parent().unwrap().to_path_buf();
    let data = lab_tmp("settings-every-data");
    set_up(&mut a, |s| s.profile_create("lab", Extends::Shared)).unwrap();
    let _ = screen(&mut a, 120, 36);
    for (i, d) in DEFS.iter().enumerate() {
        assert_eq!(goto(&mut a, d.key), i);
        let before = a.ctx.settings().get(d.key);
        assert_eq!((&before, a.ctx.settings().source(d.key)), (&d.default_value(), Source::BuiltIn), "{}", d.key);
        let stepped = !matches!(d.kind, Kind::Text | Kind::Dir { .. } | Kind::Paths | Kind::Sort);
        if stepped {
            key(&mut a, KeyCode::Right);
        } else {
            key(&mut a, KeyCode::Right);
            assert!(a.status.contains("has no steps") && a.ctx.settings().get(d.key) == before, "{}: {}", d.key, a.status);
            key(&mut a, KeyCode::Enter);
            assert_eq!((a.focus, a.settings_ui.edit.text.clone()), (Focus::SettingsEdit, settings_view::raw_text(d, &before)), "{}: the box starts with what is stored", d.key);
            ctrl(&mut a, 'u');
            type_text(&mut a, &typed_for(d, &data));
            assert!(screen(&mut a, 120, 36).contains(&format!("{}▌", typed_for(d, &data).chars().rev().take(8).collect::<String>().chars().rev().collect::<String>())), "{}: the text is typed in the row", d.key);
            key(&mut a, KeyCode::Enter);
        }
        let now = a.ctx.settings().get(d.key);
        assert_eq!(a.focus, Focus::Settings, "{}", d.key);
        assert!(now != before, "{}: {now} is still the default ({})", d.key, a.status);
        assert!(a.status.starts_with(&format!("saved: {} = ", d.name)), "{}: {}", d.key, a.status);
        assert_eq!(a.ctx.settings().source(d.key), Source::Saved, "{}: a change in the tab is saved, not a session value", d.key);
        assert!(!a.ctx.settings().session_values().contains_key(d.key), "{}", d.key);
        assert_eq!(a.ctx.read_settings(|s| s.get(d.key)), now, "{}: the operations context has its copy", d.key);
        let on_disk = reload(&path);
        assert_eq!((on_disk.get(d.key), on_disk.source(d.key)), (now.clone(), Source::Saved), "{}: saved at once", d.key);
        // the row says so
        let line = row_text(&mut a, 120, 36, i);
        assert!(line.contains(" saved") && !line.contains("built in"), "{}: {line}", d.key);
        // one file in the target's directory: the temporary file of the atomic write is gone
        let names: Vec<String> = std::fs::read_dir(&dir).unwrap().map(|e| e.unwrap().file_name().to_string_lossy().into_owned()).collect();
        assert_eq!(names, vec!["settings.json".to_string()], "{}", d.key);
    }
    assert_eq!(a.settings_ui.changed, DEFS.len(), "the tab's info line counts each setting once");
    // applied at once: what the app itself reads, and what the operations layer reads
    assert_eq!((a.theme, a.density, a.hints_on, a.mouse_capture, a.mem_limit, a.qat, a.max_tokens), (ThemeId::of("rose-pine"), Density::Compact, false, false, 1 << 20, false, 256));
    assert!((a.temperature - 0.8).abs() < 1e-6 && (a.top_p - 0.95).abs() < 1e-6 && a.seed == 43 && a.heat && a.n64_pace);
    assert_eq!(a.report_dir, data.join("paths-reports"));
    assert_eq!(a.flag.dir, data.join("paths-flags"));
    assert_eq!(a.eval.files, vec![data.join("extra.json")]);
    assert_eq!(a.ctx.read_settings(|s| s.threads_default()), settings::Threads::All);
    assert_eq!(a.lab.res.as_ref().and_then(|r| r["effective_policy"].as_str()), Some("warn"), "the memory guard follows the saved policy");
    assert_eq!((a.ctx.settings().profile_name(), a.settings_ui.profile_name.as_str()), (Some("lab"), "lab"));
    assert!(std::fs::read_dir(&data).unwrap().count() >= 4 && !data.join("settings.json").exists(), "nothing was written where the paths point");

    // Del: back to the built-in default, and out of the file
    for d in DEFS.iter() {
        goto(&mut a, d.key);
        key(&mut a, KeyCode::Delete);
        assert_eq!((a.ctx.settings().get(d.key), a.ctx.settings().source(d.key)), (d.default_value(), Source::BuiltIn), "{}: {}", d.key, a.status);
        assert!(a.status.starts_with(&format!("saved: {} = ", d.name)), "{}: {}", d.key, a.status);
        key(&mut a, KeyCode::Delete);
        assert!(a.status.contains("is unchanged"), "{}: {}", d.key, a.status);
    }
    let on_disk = reload(&path);
    assert!(DEFS.iter().all(|d| on_disk.saved_value(d.key).is_none()) && on_disk.profile_name().is_none() && on_disk.profile_names() == vec!["lab".to_string()]);
    assert_eq!((a.theme, a.density, a.hints_on, a.mouse_capture, a.qat), (ThemeId::of("tokyo-night"), Density::Auto, true, true, true));
    let _ = std::fs::remove_dir_all(dir);
    let _ = std::fs::remove_dir_all(data);
}

/// Enter on a row and Enter again stores nothing: the box starts from the stored value,
/// not from the words the list shows for it. A value that cannot be read leaves the box
/// open and says why; `Esc` leaves everything as it was.
#[test]
fn an_untouched_edit_box_stores_nothing_and_a_bad_value_is_refused() {
    let (mut a, path) = tab_with_file("settings-untouched");
    let _ = screen(&mut a, 120, 36);
    let typed = DEFS.iter().filter(|d| !matches!(d.kind, Kind::Bool | Kind::Choice(_)));
    for d in typed.clone() {
        goto(&mut a, d.key);
        key(&mut a, KeyCode::Enter);
        assert_eq!(a.focus, Focus::SettingsEdit, "{}", d.key);
        key(&mut a, KeyCode::Enter);
        assert!(a.focus == Focus::Settings && a.status.contains("is unchanged"), "{}: {}", d.key, a.status);
        assert!(a.ctx.settings().is_plain() && !path.exists(), "{}: nothing is stored and no file is made", d.key);
    }
    // the same with values in the file: its bytes stay
    for (k, v) in [(key::MEM_SAFETY, json!(1.123456)), (key::CHAT_SYSTEM, json!("two\nlines")), (key::REPORTS, json!("~/reports of mine")), (key::EVAL_FILES, json!(["a.json", "b c.json"])), (key::EVAL_SORT, json!("ppl desc")), (key::CHAT_CTX_CAP, json!(512)), (key::THREADS, json!("all"))] {
        set_up(&mut a, |s| s.set(k, v)).unwrap();
    }
    set_up(&mut a, |s| s.save().map(|_| ())).unwrap();
    a.apply_settings();
    let bytes = std::fs::read(&path).unwrap();
    for d in typed {
        goto(&mut a, d.key);
        key(&mut a, KeyCode::Enter);
        key(&mut a, KeyCode::Enter);
        assert!(a.focus == Focus::Settings && a.status.contains("is unchanged"), "{}: {}", d.key, a.status);
        assert_eq!(std::fs::read(&path).unwrap(), bytes, "{}", d.key);
    }
    assert_eq!(a.settings_ui.changed, 0);
    // a value out of range: refused, the box stays, the reason is a warning on the status row
    goto(&mut a, key::TOP_P);
    key(&mut a, KeyCode::Enter);
    ctrl(&mut a, 'u');
    type_text(&mut a, "7");
    key(&mut a, KeyCode::Enter);
    assert!(a.focus == Focus::SettingsEdit && a.status.starts_with("settings: sampling.top_p must be a number, 0.05 to 1"), "{}", a.status);
    assert!(screen(&mut a, 120, 36).contains("! settings: sampling.top_p must be"));
    key(&mut a, KeyCode::Esc);
    assert_eq!((a.focus, a.ctx.settings().get(key::TOP_P)), (Focus::Settings, json!(0.9)));
    assert_eq!(std::fs::read(&path).unwrap(), bytes);
    // a number the app's control holds more coarsely is stored as the app holds it, so
    // that it does not come back as a session value
    goto(&mut a, key::MEM_SAFETY);
    key(&mut a, KeyCode::Enter);
    assert_eq!(a.settings_ui.edit.text, "1.123456", "the box has the number as it is stored, not as the list rounds it");
    key(&mut a, KeyCode::Esc);
    goto(&mut a, key::TEMPERATURE);
    key(&mut a, KeyCode::Enter);
    ctrl(&mut a, 'u');
    type_text(&mut a, "0.75");
    key(&mut a, KeyCode::Enter);
    assert_eq!(a.status, "saved: Temperature = 0.8");
    key(&mut a, KeyCode::Down);
    key(&mut a, KeyCode::Up);
    assert_eq!((a.ctx.settings().get(key::TEMPERATURE), a.ctx.settings().source(key::TEMPERATURE), reload(&path).get(key::TEMPERATURE)), (json!(0.8), Source::Saved, json!(0.8)));
    // a click elsewhere takes what was typed, as leaving a field does
    goto(&mut a, key::SEED);
    key(&mut a, KeyCode::Enter);
    ctrl(&mut a, 'u');
    type_text(&mut a, "7");
    click(&mut a, &Hit::Setting(idx(key::TOP_P)));
    assert_eq!((a.focus, a.settings_ui.sel, a.ctx.settings().get(key::SEED), a.seed), (Focus::Settings, idx(key::TOP_P), json!(7), 7));
    let _ = std::fs::remove_dir_all(path.parent().unwrap());
}

/// Without a save target (every test app, `--no-settings`, a file that was refused) a
/// change holds for the run, nothing is written anywhere, and the status line and the
/// strip say so.
#[test]
fn without_a_save_target_nothing_is_written_and_the_status_says_so() {
    let mut a = tab();
    goto(&mut a, key::TEMPERATURE);
    key(&mut a, KeyCode::Right);
    assert_eq!(a.status, format!("{}; Temperature = 0.8 holds until the app exits", settings::NOT_SAVED));
    assert!((a.temperature - 0.8).abs() < 1e-6 && a.ctx.settings().get(key::TEMPERATURE) == json!(0.8) && a.ctx.settings().source(key::TEMPERATURE) == Source::Saved);
    assert!(a.ctx.settings().save_to.is_none() && a.ctx.settings().file().is_none() && a.settings_ui.save_to.is_none() && a.settings_ui.changed == 0);
    let s = screen(&mut a, 120, 36);
    assert!(s.contains("! not saved: this run has no settings file; Temperature = 0.8") && s.lines().rev().nth(1).unwrap().contains(settings::NOT_SAVED), "{s}");
    a.act(Act::Settings(SettingsCmd::ShowFile));
    assert_eq!(a.status, "this run has no settings file: nothing is read and nothing is saved");

    // a file that cannot be read: the built-ins, no target, and the file is left alone
    let dir = lab_tmp("settings-refused");
    let path = dir.join("settings.json");
    std::fs::write(&path, "{ this is not JSON").unwrap();
    let mut a = tab();
    a.use_settings(Settings::load_or_refuse(&path, None));
    assert!(a.ctx.settings().save_to.is_none() && a.status.starts_with("settings: "), "{}", a.status);
    goto(&mut a, key::HEAT);
    key(&mut a, KeyCode::Enter);
    assert!(a.heat && a.status.starts_with(settings::NOT_SAVED), "{}", a.status);
    a.act(Act::Settings(SettingsCmd::ResetGroup));
    assert!(!a.heat && a.status.starts_with(settings::NOT_SAVED), "{}", a.status);
    assert_eq!(std::fs::read_to_string(&path).unwrap(), "{ this is not JSON");
    assert_eq!(std::fs::read_dir(&dir).unwrap().count(), 1);
    let _ = std::fs::remove_dir_all(dir);
}

/// "Comes from" when something outranks the file: an environment variable, a flag, the
/// session, a profile. The row shows the value in force, says which, and shows the saved
/// value after it; a change in the tab moves the saved value and says what stays in force.
#[test]
fn comes_from_names_what_outranks_the_saved_value() {
    let dir = lab_tmp("settings-outranked");
    let path = dir.join("settings.json");
    std::fs::write(&path, r#"{"schema": "tachibana/settings/v1", "values": {"memory.policy": "warn", "sampling.top_p": 0.5, "paths.models_root": "/saved/root", "mouse.capture": true},
        "profiles": {"agent-eval": {"extends": "shared", "values": {"sampling.top_p": 0.3, "sampling.seed": 42}}}, "tui": {"profile": null}}"#)
    .unwrap();
    let mut st = Settings::load(&path, Some("agent-eval")).unwrap();
    // what `main.rs` does: the variables the table names, through a lookup that is handed in
    let env = [("TACHIBANA_MEM_GUARD", "off"), ("TACHIBANA_MEM_HEADROOM_MB", "4096"), ("TACHIBANA_MEM_SAFETY", "1.5"), ("TACHIBANA_MEM_LIMIT_MB", "512"), ("LAIN_MODELS_ROOT", "/env/root"), ("TACHIBANA_MOUSE", "0"), ("NO_COLOR", "1")];
    st.capture_env(&|name| env.iter().find(|(k, _)| *k == name).map(|(_, v)| v.to_string()));
    st.outrank(key::MODELS_ROOT, json!("/flag/root"), Source::CommandLine);
    let mut a = tab();
    a.use_settings(st);
    // a control of a view: the session's value
    a.temperature = 1.2;
    a.depth = Depth::True;
    let expect = [
        (key::MEM_POLICY, "off (saved warn)", "environment"),
        (key::MEM_HEADROOM_MB, "4096", "environment"),
        (key::MEM_SAFETY, "1.5", "environment"),
        (key::ARENA_LIMIT_MB, "512", "environment"),
        (key::MOUSE, "○ off (saved ● on)", "environment"),
        (key::DEPTH, "none", "environment"),
        (key::MODELS_ROOT, "/flag/root (saved /", "command line"),
        (key::PROFILE, "agent-eval", "command line"),
        (key::TOP_P, "0.3 (saved 0.5)", "profile agent-eval"),
        (key::SEED, "42", "profile agent-eval"),
        (key::TEMPERATURE, "1.2", "session"),
        (key::MAX_TOKENS, "128", "built in"),
    ];
    for (k, value, from) in expect {
        let i = goto(&mut a, k);
        let line = row_text(&mut a, 120, 36, i);
        let cells: String = line.chars().skip(28).collect();
        assert!(cells.contains(value) && cells.trim_end_matches(|c| " │█".contains(c)).ends_with(from), "{k}: {cells:?}");
        let s = screen(&mut a, 120, 36);
        if from != "built in" && k != key::PROFILE {
            assert!(s.contains(&format!("in force    {} from {from}", value.split(" (").next().unwrap().trim_start_matches("○ ").trim_start_matches("● "))) || k == key::MOUSE, "{k}\n{s}");
        }
    }
    let s = screen(&mut a, 120, 36);
    assert!(s.contains("order       the call's argument, the session, a profile, this saved value, the built-in"), "{s}");
    goto(&mut a, key::MEM_POLICY);
    let s = screen(&mut a, 120, 36);
    assert!(s.contains("in force    off from environment (TACHIBANA_MEM_GUARD); the saved value is warn"), "{s}");
    // at 80 columns the list has no "applies to" column; "comes from" stays
    let line = row_text(&mut a, 80, 24, idx(key::MEM_POLICY));
    assert!(line.contains("Policy") && line.contains("environment"), "{line}");

    // the environment outranks: the arrow moves the saved value, the value in force stays
    key(&mut a, KeyCode::Right);
    assert_eq!(a.status, "saved: Policy = off", "the saved value is now what the environment holds: nothing to add");
    assert_eq!(a.ctx.settings().source(key::MEM_POLICY), Source::Environment);
    key(&mut a, KeyCode::Left);
    key(&mut a, KeyCode::Left);
    assert_eq!(a.status, "saved: Policy = enforce; environment keeps off in force");
    assert_eq!((a.ctx.settings().get(key::MEM_POLICY), a.ctx.settings().source(key::MEM_POLICY), a.ctx.settings().saved_value(key::MEM_POLICY)), (json!("off"), Source::Environment, None));
    assert!(reload(&path).saved_value(key::MEM_POLICY).is_none());
    assert!(row_text(&mut a, 120, 36, idx(key::MEM_POLICY)).contains("◂ off ▸ "), "a value at its default has nothing faint after it");
    // a profile outranks: the same
    goto(&mut a, key::TOP_P);
    key(&mut a, KeyCode::Right);
    assert_eq!(a.status, "saved: Top-p = 0.55; profile agent-eval keeps 0.3 in force");
    assert!((a.top_p - 0.3).abs() < 1e-6 && reload(&path).saved_value(key::TOP_P) == Some(&json!(0.55)));
    assert!(row_text(&mut a, 120, 36, idx(key::TOP_P)).contains("0.3 (saved 0.55)"));
    // the session: a change in the tab replaces the session's value with a saved one
    goto(&mut a, key::TEMPERATURE);
    key(&mut a, KeyCode::Right);
    assert_eq!(a.status, "saved: Temperature = 1.3");
    assert_eq!((a.ctx.settings().source(key::TEMPERATURE), a.ctx.settings().session_values().contains_key(key::TEMPERATURE), reload(&path).get(key::TEMPERATURE)), (Source::Saved, false, json!(1.3)));
    // the profile named on the command line: choosing another in the tab stores the choice
    goto(&mut a, key::PROFILE);
    key(&mut a, KeyCode::Right);
    assert_eq!(a.status, "saved: Profile this app uses = none");
    assert_eq!((a.ctx.settings().profile_name(), a.ctx.settings().source(key::TOP_P), reload(&path).profile_name()), (None, Source::Saved, None));
    assert!((a.top_p - 0.55).abs() < 1e-6, "the saved value is in force once no profile is");

    // a profile that extends the built-in defaults does not read the saved shared values:
    // the built-in is in force, the row and the status say so, and the app's own settings
    // are not the profile's to replace
    set_up(&mut a, |s| s.profile_create("bare", Extends::Builtin)).unwrap();
    set_up(&mut a, |s| s.profile_set("bare", key::SEED, json!(42))).unwrap();
    goto(&mut a, key::PROFILE);
    key(&mut a, KeyCode::Left);
    assert_eq!((a.ctx.settings().profile_name(), a.ctx.settings().source(key::TOP_P), a.ctx.settings().get(key::TOP_P)), (Some("bare"), Source::BuiltIn, json!(0.9)));
    let i = goto(&mut a, key::TOP_P);
    assert!((a.top_p - 0.9).abs() < 1e-6);
    let line = row_text(&mut a, 120, 36, i);
    assert!(line.contains("0.9 (saved 0.55)") && line.contains("built in"), "{line}");
    let s = screen(&mut a, 120, 36);
    assert!(s.contains("in force    0.9 the built-in: the profile in use extends the built-in defaults; the saved") && s.contains("value is 0.55"), "{s}");
    key(&mut a, KeyCode::Right);
    assert_eq!(a.status, "saved: Top-p = 0.6; the profile in use (it extends the built-in defaults) keeps 0.9 in force");
    assert!((a.top_p - 0.9).abs() < 1e-6 && reload(&path).saved_value(key::TOP_P) == Some(&json!(0.6)));
    key(&mut a, KeyCode::Down);
    assert_eq!((a.ctx.settings().source(key::TOP_P), a.ctx.settings().session_values().contains_key(key::TOP_P)), (Source::BuiltIn, false));
    goto(&mut a, key::HEAT);
    key(&mut a, KeyCode::Enter);
    assert!(a.heat && a.status == "saved: Colour tokens by log-prob = on" && a.ctx.settings().source(key::HEAT) == Source::Saved, "{}", a.status);
    let _ = std::fs::remove_dir_all(dir);
}

/// The theme is one long choice: the arrows walk every theme of the theme module, each is
/// shown at once and saved, and the panel shows the choices around the one in force.
#[test]
fn the_theme_row_walks_every_theme_and_applies_each_at_once() {
    let (mut a, path) = tab_with_file("settings-theme");
    let i = goto(&mut a, key::THEME);
    assert_eq!((a.theme, DEFS[i].choices().len()), (ThemeId::of("tokyo-night"), ThemeId::ALL.len()));
    for (w, h) in [(80, 24), (120, 36), (160, 40)] {
        let mut seen = vec![a.theme];
        for _ in 0..ThemeId::ALL.len() {
            key(&mut a, KeyCode::Right);
            let now = a.theme;
            assert_eq!(a.ctx.settings().text(key::THEME).as_deref(), Some(now.name()));
            assert_eq!(reload(&path).text(key::THEME).as_deref(), Some(now.name()), "saved at once");
            let s = screen(&mut a, w, h);
            // the row has the name (cut where the value column is narrow: the panel then has it whole)
            let line = row_text(&mut a, w, h, i);
            assert!(line.contains(&format!("◂ {} ▸", now.label())) || (line.contains(&format!("◂ {}", now.label().chars().take(10).collect::<String>())) && s.contains(&format!("value       {}", now.label()))), "{w}x{h}\n{s}");
            // the panel: what the theme is, and its name among the choices
            let panel: String = if w >= 160 { s.lines().map(|l| l.chars().skip(w as usize - 46).collect::<String>() + "\n").collect() } else { s.lines().skip_while(|l| !l.contains("─ Theme ")).map(|l| format!("{l}\n")).collect() };
            let panel = panel.split_whitespace().collect::<Vec<_>>().join(" ");
            let first: String = now.about().split(' ').take(3).collect::<Vec<_>>().join(" ");
            assert!(panel.contains("choices") && panel.contains(&first), "{w}x{h}: {}\n{s}", now.name());
            assert!(panel.split("choices").nth(1).unwrap().contains(now.label()), "{w}x{h}: {} is not among the choices shown\n{s}", now.label());
            seen.push(now);
        }
        assert_eq!(a.theme, ThemeId::of("tokyo-night"), "the choice goes round");
        assert_eq!(seen.len(), ThemeId::ALL.len() + 1);
        assert!(ThemeId::ALL.iter().all(|t| seen.contains(t)));
    }
    key(&mut a, KeyCode::Left);
    assert_eq!(a.theme, ThemeId::of("gruvbox-light"));
    let _ = std::fs::remove_dir_all(path.parent().unwrap());
}

/// The mouse: a click selects, a click on a value changes it (the right button the other
/// way), the arrows of the cursor row step, a second click edits, a group goes to its
/// settings, the wheel moves the left cursor.
#[test]
fn the_mouse_selects_steps_and_edits() {
    let (mut a, path) = tab_with_file("settings-mouse");
    let (heat, temp, system) = (idx(key::HEAT), idx(key::TEMPERATURE), idx(key::CHAT_SYSTEM));
    click(&mut a, &Hit::Setting(heat));
    assert_eq!((a.focus, a.settings_ui.sel, a.heat), (Focus::Settings, heat, false), "a click on a row selects it");
    click(&mut a, &Hit::Setting(P_VALUE + heat));
    assert!(a.heat && a.status == "saved: Colour tokens by log-prob = on" && reload(&path).bool(key::HEAT));
    right_click(&mut a, &Hit::Setting(P_VALUE + heat));
    assert!(!a.heat);
    // the arrows of the cursor row, and the value itself
    click(&mut a, &Hit::Setting(temp));
    click(&mut a, &Hit::Setting(P_FWD + temp));
    click(&mut a, &Hit::Setting(P_FWD + temp));
    click(&mut a, &Hit::Setting(P_BACK + temp));
    assert_eq!((a.status.as_str(), a.ctx.settings().get(key::TEMPERATURE)), ("saved: Temperature = 0.8", json!(0.8)));
    click(&mut a, &Hit::Setting(P_VALUE + temp));
    right_click(&mut a, &Hit::Setting(P_VALUE + temp));
    right_click(&mut a, &Hit::Setting(P_VALUE + temp));
    assert_eq!(a.ctx.settings().get(key::TEMPERATURE), json!(0.7));
    assert!(!has(&mut a, &Hit::Setting(P_FWD + heat)), "only the cursor row has arrows");
    // a text: a click on its value, or a second click on its row, opens the box
    click(&mut a, &Hit::Setting(P_VALUE + system));
    assert_eq!((a.focus, a.settings_ui.sel), (Focus::SettingsEdit, system));
    type_text(&mut a, "be brief");
    key(&mut a, KeyCode::Enter);
    assert_eq!(reload(&path).get(key::CHAT_SYSTEM), json!("be brief"));
    click(&mut a, &Hit::Setting(system));
    click(&mut a, &Hit::Setting(system));
    assert!(a.focus == Focus::SettingsEdit && a.settings_ui.edit.text == "be brief" && matches!(a.settings_ui.modal, Some(Modal::Value)));
    key(&mut a, KeyCode::Esc);
    // the groups: a click goes to the group's settings, the wheel moves the cursor
    click(&mut a, &Hit::SettingGroup(7));
    assert_eq!((a.focus, a.settings_ui.group, a.settings_ui.sel), (Focus::Normal, 7, idx(key::THEME)));
    assert!(screen(&mut a, 80, 24).contains("│  Display  theme, colour and layout"), "the group's first setting is the list's first line");
    let (x, y) = scroll_cell(&mut a, |sc| *sc == Scroll::Settings(0));
    wheel(&mut a, x, y, true);
    assert_eq!((a.settings_ui.group, a.settings_ui.sel), (6, idx(key::THREADS)));
    // what a drag on a scrollbar of the tab asks for (the shell does not call it yet)
    a.settings_scroll_set(1, 30, 40);
    assert!(a.settings_ui.scroll.get() == 30 && !screen(&mut a, 80, 24).contains("Temperature") && a.settings_ui.sel == idx(key::THREADS), "the list scrolls, its cursor stays");
    a.settings_scroll_set(0, 0, 5);
    assert_eq!(a.settings_ui.group, 0);
    a.settings_scroll_set(0, 5, 5);
    assert_eq!(a.settings_ui.group, N + 1, "the end of the left column: the last profile");
    click(&mut a, &Hit::SettingGroup(6));
    let (x, y) = scroll_cell(&mut a, |sc| *sc == Scroll::Settings(0));
    wheel(&mut a, x, y, false);
    wheel(&mut a, x, y, false);
    assert_eq!(a.settings_ui.group, 8);
    click(&mut a, &Hit::SettingGroup(2));
    click(&mut a, &Hit::SettingGroup(2));
    assert_eq!((a.focus, a.settings_ui.sel), (Focus::Settings, idx(key::ARENA_START_SLOTS)), "a second click goes into the list");
    let _ = std::fs::remove_dir_all(path.parent().unwrap());
}

/// Typing in the groups column filters the settings by name; the counts follow.
#[test]
fn typing_in_the_groups_column_filters_the_settings_by_name() {
    let mut a = tab();
    type_text(&mut a, "Seed");
    assert_eq!((a.focus, a.settings_ui.filter.as_str(), a.status.as_str()), (Focus::Normal, "Seed", "3 of 49 settings have \"Seed\" in their name"));
    assert_eq!(settings_view::visible(&a.settings_ui.filter).len(), 3);
    let s = screen(&mut a, 120, 36);
    assert!(s.contains("Settings  Seed▌") && s.contains("Seed  ") && s.contains("Random seed every run") && s.contains("Random seed every turn") && !s.contains("Temperature") && !s.contains("About  read only"), "{s}");
    let count = |a: &App, s: &str, g: usize| s.lines().nth(region(a, &Hit::SettingGroup(g)).unwrap().y as usize).unwrap().chars().take(24).collect::<String>().trim_end().chars().last();
    assert_eq!((count(&a, &s, 0), count(&a, &s, 1), count(&a, &s, 2)), (Some('2'), Some('1'), Some('0')));
    assert_eq!(a.settings_ui.sel, idx(key::SEED), "the cursor goes to the first match");
    // the list's keys work on what is left
    key(&mut a, KeyCode::Tab);
    key(&mut a, KeyCode::End);
    assert_eq!(a.settings_ui.sel, idx(key::CHAT_SEED_RANDOM));
    key(&mut a, KeyCode::Enter);
    assert!(a.status.contains("Random seed every turn = off"), "{}", a.status);
    key(&mut a, KeyCode::BackTab);
    key(&mut a, KeyCode::Backspace);
    assert_eq!(a.settings_ui.filter, "See");
    type_text(&mut a, "zz");
    let s = screen(&mut a, 120, 36);
    assert!(s.contains("no setting has \"Seezz\" in its name") && s.contains("─ No setting ─"), "{s}");
    key(&mut a, KeyCode::Esc);
    let s = screen(&mut a, 120, 36);
    assert!(a.settings_ui.filter.is_empty() && a.view == View::Settings && s.contains("Reply cap") && s.contains("Chat               13"), "{s}");
    // a digit is the shell's: it opens a view and is no filter text
    key(&mut a, KeyCode::Char('4'));
    assert_eq!(a.view, View::Eval);
}

/// Profiles: made from what is set now, listed, put in use, renamed, deleted, each saved
/// at once; the commands of the Settings menu and of the strip are these.
#[test]
fn profiles_are_listed_made_selected_renamed_and_deleted() {
    let (mut a, path) = tab_with_file("settings-profiles");
    // what is set now: a saved shared value, a session value, the app's own theme
    goto(&mut a, key::TEMPERATURE);
    key(&mut a, KeyCode::Left);
    goto(&mut a, key::THEME);
    key(&mut a, KeyCode::Right);
    // a control of a view: a session value, as soon as the shell has seen a key
    a.max_tokens = 64;
    key(&mut a, KeyCode::Up);
    assert_eq!(a.ctx.settings().source(key::MAX_TOKENS), Source::Session);
    set_up(&mut a, |s| s.outrank(key::MODELS_ROOT, json!("/flag/root"), Source::CommandLine));
    assert_eq!(a.ctx.read_settings(|s| s.snapshot()), vec![(key::TEMPERATURE, json!(0.6)), (key::MAX_TOKENS, json!(64))], "shared values that are set; not the theme, not what a flag holds");
    let s = screen(&mut a, 120, 36);
    assert!(s.contains("─ Profiles ─") && s.contains("● default      in use") && s.contains("a profile is a named"), "{s}");

    // New profile: a prompt for its name
    a.act(Act::Settings(SettingsCmd::NewProfile));
    assert!(a.focus == Focus::SettingsEdit && matches!(a.settings_ui.modal, Some(Modal::NewProfile)));
    for (w, h) in SIZES {
        let s = screen(&mut a, w, h);
        assert!(s.contains("┌─ New profile ─") && s.contains("name  ▌") && s.contains("starts with the 2 shared values set now"), "{w}x{h}\n{s}");
    }
    key(&mut a, KeyCode::Enter);
    assert!(a.focus == Focus::SettingsEdit && a.status.starts_with("settings: \"\" cannot be a profile name"), "{}", a.status);
    type_text(&mut a, "shared");
    key(&mut a, KeyCode::Enter);
    assert!(a.focus == Focus::SettingsEdit && a.status.starts_with("settings: "), "a name that means something else is refused: {}", a.status);
    ctrl(&mut a, 'u');
    type_text(&mut a, "agent-eval 2");
    key(&mut a, KeyCode::Enter);
    assert_eq!(a.status, "saved: profile agent-eval 2, made from 2 values set now");
    assert_eq!((a.focus, a.settings_ui.group, a.ctx.settings().profile_name()), (Focus::Normal, N + 2, None), "the cursor is on the new profile; it is not in use yet");
    let made = reload(&path);
    let p = made.profile("agent-eval 2").unwrap();
    assert_eq!((p.extends, p.values.len(), p.values.get(key::TEMPERATURE), p.values.get(key::MAX_TOKENS)), (Extends::Shared, 2, Some(&json!(0.6)), Some(&json!(64))));
    let s = screen(&mut a, 120, 36);
    assert!(s.lines().nth(2).unwrap().contains("3 changed"), "the tab's info line counts what was saved: two settings and the profile\n{s}");
    assert!(s.contains(" ▸ ○ agent-eval 2") && s.contains("─ Profile agent-eval 2 ─") && s.contains("sets        Temperature 0.6, Max new tokens 64") && s.contains("in use      no"), "{s}");
    assert_eq!(region(&a, &Hit::Profile(1)), region(&a, &Hit::SettingGroup(N + 2)), "a profile row is a region of both kinds");

    // Enter on it: this app uses it from now on
    key(&mut a, KeyCode::Enter);
    assert_eq!(a.status, "saved: Profile this app uses = agent-eval 2");
    assert_eq!((a.ctx.settings().profile_name(), reload(&path).profile_name(), a.settings_ui.profile_name.as_str()), (Some("agent-eval 2"), Some("agent-eval 2"), "agent-eval 2"));
    assert_eq!((a.max_tokens, a.ctx.settings().source(key::MAX_TOKENS)), (64, Source::Session));
    let s = screen(&mut a, 120, 36);
    assert!(s.contains("○ default") && s.contains("● agent-eval 2") && s.contains("profile agent-eval 2 ") && s.contains("in use      yes"), "{s}");
    goto(&mut a, key::TEMPERATURE);
    assert!(row_text(&mut a, 120, 36, idx(key::TEMPERATURE)).contains("profile agent-eval 2"));
    // the row of the setting says the same, and its arrows walk none and every profile
    goto(&mut a, key::PROFILE);
    assert!(row_text(&mut a, 120, 36, idx(key::PROFILE)).contains("◂ agent-eval 2 ▸"));
    key(&mut a, KeyCode::Right);
    assert_eq!(a.ctx.settings().profile_name(), None);
    key(&mut a, KeyCode::Left);
    assert_eq!(a.ctx.settings().profile_name(), Some("agent-eval 2"));
    key(&mut a, KeyCode::Enter);
    ctrl(&mut a, 'u');
    type_text(&mut a, "nobody");
    key(&mut a, KeyCode::Enter);
    assert!(a.focus == Focus::SettingsEdit && a.status.starts_with("settings: no profile \"nobody\""), "{}", a.status);
    key(&mut a, KeyCode::Esc);

    // Rename: the profile in use when the cursor is on none
    a.act(Act::Settings(SettingsCmd::RenameProfile));
    assert!(matches!(&a.settings_ui.modal, Some(Modal::RenameProfile(from)) if from == "agent-eval 2") && a.settings_ui.edit.text == "agent-eval 2");
    assert!(screen(&mut a, 80, 24).contains("┌─ Rename profile ─"));
    ctrl(&mut a, 'w');
    type_text(&mut a, "strict");
    key(&mut a, KeyCode::Enter);
    assert_eq!(a.status, "saved: profile agent-eval 2 is now agent-eval strict");
    let now = reload(&path);
    assert_eq!((now.profile_names(), now.profile_name(), a.focus), (vec!["agent-eval strict".to_string()], Some("agent-eval strict"), Focus::Settings));

    // Delete: asked first; Esc and Cancel leave it
    key(&mut a, KeyCode::BackTab);
    key(&mut a, KeyCode::End);
    assert_eq!(a.settings_ui.group, N + 2);
    key(&mut a, KeyCode::Delete);
    assert!(matches!(&a.settings_ui.modal, Some(Modal::DeleteProfile(name, 1)) if name == "agent-eval strict"));
    for (w, h) in SIZES {
        let s = screen(&mut a, w, h);
        assert!(s.contains("┌─ Delete profile ─") && s.contains("Delete the profile agent-eval strict?") && s.contains("It sets 2 values.") && s.contains("▸ Esc  Cancel") && s.contains("1    Delete agent-eval strict"), "{w}x{h}\n{s}");
        assert!(inside(region(&a, &Hit::Setting(P_POP_ROW)).unwrap(), a.layout.body) && inside(region(&a, &Hit::Setting(P_POP_ROW + 1)).unwrap(), a.layout.body), "{w}x{h}");
    }
    key(&mut a, KeyCode::Enter);
    assert!(a.focus == Focus::Normal && reload(&path).profile("agent-eval strict").is_some(), "Enter on Cancel");
    key(&mut a, KeyCode::Delete);
    click(&mut a, &Hit::Setting(P_BACKDROP));
    assert!(a.settings_ui.modal.is_none() && a.focus == Focus::Normal && reload(&path).profile("agent-eval strict").is_some(), "a click outside closes the question");
    a.act(Act::Settings(SettingsCmd::DeleteProfile));
    key(&mut a, KeyCode::Up);
    assert!(screen(&mut a, 80, 24).contains("▸ 1    Delete agent-eval strict"));
    key(&mut a, KeyCode::Enter);
    assert_eq!(a.status, "saved: profile agent-eval strict is deleted");
    let now = reload(&path);
    assert!(now.profile_names().is_empty() && now.profile_name().is_none() && a.ctx.settings().profile_name().is_none() && a.settings_ui.profile_name.is_empty());
    assert_eq!(now.saved_value(key::TEMPERATURE), Some(&json!(0.6)), "the saved settings stay as they are");
    // with no profile the commands say so
    a.act(Act::Settings(SettingsCmd::RenameProfile));
    assert!(a.settings_ui.modal.is_none() && a.status.starts_with("no profile is selected"), "{}", a.status);
    // a second click on a profile row uses it; `default` is no profile
    set_up(&mut a, |s| s.profile_create("b", Extends::Builtin)).unwrap();
    click(&mut a, &Hit::Profile(1));
    click(&mut a, &Hit::Profile(1));
    assert_eq!(a.ctx.settings().profile_name(), Some("b"));
    click(&mut a, &Hit::Profile(0));
    click(&mut a, &Hit::Profile(0));
    assert_eq!((a.ctx.settings().profile_name(), a.status.as_str()), (None, "saved: Profile this app uses = none"));
    // changing views closes a popup
    a.act(Act::Settings(SettingsCmd::NewProfile));
    key(&mut a, KeyCode::F(1));
    key(&mut a, KeyCode::Esc);
    a.switch_view(View::Lab);
    a.switch_view(View::Settings);
    assert!(!screen(&mut a, 120, 36).contains("New profile ─") && a.focus == Focus::Normal);
    let _ = std::fs::remove_dir_all(path.parent().unwrap());
}

/// The other commands: "Reset this group" and "Show the settings file".
#[test]
fn reset_this_group_and_show_the_settings_file() {
    let (mut a, path) = tab_with_file("settings-reset");
    a.act(Act::Settings(SettingsCmd::ShowFile));
    assert_eq!(a.status, format!("the settings file will be {} (nothing is saved yet)", path.display()));
    goto(&mut a, key::TOP_P);
    key(&mut a, KeyCode::Left);
    goto(&mut a, key::PRECISION);
    key(&mut a, KeyCode::Right);
    goto(&mut a, key::CHAT_REPLY_CAP);
    key(&mut a, KeyCode::Right);
    a.seed = 7;
    a.act(Act::Settings(SettingsCmd::ShowFile));
    assert_eq!(a.status, format!("the settings file is {}", path.display()));
    // the group of the list's cursor row is Chat
    a.act(Act::Settings(SettingsCmd::ResetGroup));
    assert_eq!(a.status, "saved: Chat is back to the built-in defaults (1 setting changed)");
    assert!(a.ctx.settings().saved_value(key::CHAT_REPLY_CAP).is_none() && a.ctx.settings().saved_value(key::TOP_P).is_some());
    // from the groups column: the group under the cursor
    key(&mut a, KeyCode::BackTab);
    key(&mut a, KeyCode::Home);
    a.act(Act::Settings(SettingsCmd::ResetGroup));
    assert_eq!(a.status, "saved: Sampling is back to the built-in defaults (3 settings changed)");
    assert!(reload(&path).is_plain() && a.ctx.settings().is_plain() && a.qat && a.seed == 42 && (a.top_p - 0.9).abs() < 1e-6);
    a.act(Act::Settings(SettingsCmd::ResetGroup));
    assert_eq!(a.status, "Sampling: every setting is at its built-in default already");
    // the strip's two buttons are these commands, and it names the file
    let s = screen(&mut a, 160, 40);
    let strip = s.lines().rev().nth(1).unwrap();
    assert!(strip.contains("profile ") && strip.contains("new profile") && strip.contains("reset this group"), "{strip}");
    assert_eq!(a.strip_items(160).last().map(|it| it.value.clone()), Some(format!("saved to {}", path.display())));
    // Esc outside a popup is the shell's, as in every view
    key(&mut a, KeyCode::Tab);
    key(&mut a, KeyCode::Esc);
    assert_eq!(a.view, View::Playground);
    let _ = std::fs::remove_dir_all(path.parent().unwrap());
}

/// A path setting has a directory browser: it only reads, a directory setting takes the
/// directory picked, a list of files gains the file picked.
#[test]
fn a_path_setting_is_picked_in_the_directory_browser() {
    let (mut a, path) = tab_with_file("settings-browse");
    let tree = lab_tmp("settings-browse-tree");
    for d in ["alpha", "beta/inner", ".hidden"] {
        std::fs::create_dir_all(tree.join(d)).unwrap();
    }
    std::fs::write(tree.join("beta/prompts.json"), "[]").unwrap();
    std::fs::write(tree.join("notes.txt"), "x").unwrap();
    let listing = |p: &std::path::Path| -> Vec<String> {
        let mut v: Vec<String> = std::fs::read_dir(p).unwrap().map(|e| e.unwrap().file_name().to_string_lossy().into_owned()).collect();
        v.sort();
        v
    };
    let before = (listing(&tree), listing(&tree.join("beta")));
    set_up(&mut a, |s| s.set(key::BROWSE, json!(tree.display().to_string()))).unwrap();
    let browser = |a: &App| match &a.settings_ui.modal {
        Some(Modal::Browse(b)) => (b.dir.clone(), b.sel, b.entries.iter().map(|e| e.0.clone()).collect::<Vec<_>>()),
        _ => panic!("the browser is not open"),
    };
    // a directory: only directories are listed
    goto(&mut a, key::REPORTS);
    key(&mut a, KeyCode::Char('b'));
    assert_eq!(a.focus, Focus::SettingsEdit);
    assert_eq!(browser(&a), (tree.clone(), 0, vec!["alpha".to_string(), "beta".to_string()]), "it opens where file browsers open");
    for (w, h) in SIZES {
        let s = screen(&mut a, w, h);
        assert!(s.contains("┌─ Browse  Reports directory ─") && s.contains("▸ use this directory") && s.contains("../") && s.contains("alpha/") && s.contains("beta/"), "{w}x{h}\n{s}");
        let reg = a.regions.borrow();
        assert!(reg.hits.iter().filter(|(_, h)| matches!(h, Hit::Setting(n) if *n >= P_POP_ROW)).all(|(r, _)| inside(*r, a.layout.body)), "{w}x{h}");
    }
    key(&mut a, KeyCode::Char('.'));
    assert_eq!(browser(&a).2, vec![".hidden".to_string(), "alpha".to_string(), "beta".to_string()]);
    key(&mut a, KeyCode::Char('.'));
    key(&mut a, KeyCode::End);
    key(&mut a, KeyCode::Enter);
    assert_eq!(browser(&a), (tree.join("beta"), 0, vec!["inner".to_string()]));
    key(&mut a, KeyCode::Left);
    assert_eq!(browser(&a), (tree.clone(), 3, vec!["alpha".to_string(), "beta".to_string()]), "back up, on the directory that was left");
    key(&mut a, KeyCode::Esc);
    assert!(a.focus == Focus::Settings && a.ctx.settings().saved_value(key::REPORTS).is_none(), "Esc changes nothing");
    key(&mut a, KeyCode::Char('b'));
    key(&mut a, KeyCode::Down);
    key(&mut a, KeyCode::Down);
    key(&mut a, KeyCode::Char(' '));
    assert_eq!(a.status, format!("saved: Reports directory = {}", tree.join("alpha").display()));
    assert_eq!((a.focus, a.report_dir.clone(), reload(&path).get(key::REPORTS)), (Focus::Settings, tree.join("alpha"), json!(tree.join("alpha").display().to_string())));
    // open again: on the directory that is set; the mouse picks "use this directory" of its parent
    key(&mut a, KeyCode::Char('b'));
    assert_eq!(browser(&a).0, tree.join("alpha"));
    click(&mut a, &Hit::Setting(P_POP_ROW + 1));
    assert_eq!(browser(&a).1, 1, "one click selects");
    click(&mut a, &Hit::Setting(P_POP_ROW + 1));
    assert_eq!(browser(&a), (tree.clone(), 2, vec!["alpha".to_string(), "beta".to_string()]), "the second goes up");
    let (x, y) = scroll_cell(&mut a, |sc| *sc == Scroll::Settings(2));
    wheel(&mut a, x, y, true);
    wheel(&mut a, x, y, true);
    assert_eq!(browser(&a).1, 0);
    key(&mut a, KeyCode::Enter);
    assert_eq!(a.report_dir, tree);
    // from the edit box of a path: Down opens the browser on what is typed so far
    key(&mut a, KeyCode::Enter);
    assert_eq!(a.settings_ui.edit.text, tree.display().to_string());
    type_text(&mut a, "/beta/inn");
    key(&mut a, KeyCode::Down);
    assert_eq!(browser(&a), (tree.join("beta"), 0, vec!["inner".to_string()]));
    key(&mut a, KeyCode::Esc);
    // a list of files: files are listed too, and the one picked is added
    goto(&mut a, key::EVAL_FILES);
    key(&mut a, KeyCode::Char('b'));
    assert_eq!(browser(&a).2, vec!["alpha".to_string(), "beta".to_string(), "notes.txt".to_string()]);
    key(&mut a, KeyCode::Down);
    key(&mut a, KeyCode::Down);
    key(&mut a, KeyCode::Enter);
    key(&mut a, KeyCode::End);
    assert_eq!(browser(&a).2, vec!["inner".to_string(), "prompts.json".to_string()]);
    key(&mut a, KeyCode::Enter);
    assert_eq!((a.eval.files.clone(), reload(&path).get(key::EVAL_FILES)), (vec![tree.join("beta/prompts.json")], json!([tree.join("beta/prompts.json").display().to_string()])));
    // a right click on a path row opens the browser too
    right_click(&mut a, &Hit::Setting(idx(key::FLAGS)));
    assert_eq!((a.focus, a.settings_ui.sel, browser(&a).0), (Focus::SettingsEdit, idx(key::FLAGS), tree.clone()));
    key(&mut a, KeyCode::Esc);
    // a setting that is no path has nothing to browse for
    goto(&mut a, key::TEMPERATURE);
    key(&mut a, KeyCode::Char('b'));
    assert!(a.focus == Focus::Settings && a.status.contains("is not a path"), "{}", a.status);
    assert_eq!((listing(&tree), listing(&tree.join("beta"))), before, "the browser only reads");
    let _ = std::fs::remove_dir_all(path.parent().unwrap());
    let _ = std::fs::remove_dir_all(tree);
}

/// The shell is a client of the settings as well, and keeps no copy of them: the settings
/// file has one writer, the core. A control of a view is one `settings_set {scope:
/// "session"}` made with the key; "Save these as my defaults" is `settings_set {scope:
/// "saved", from: "session"}`; a change another client of the same context makes (a page
/// saves a theme, sets a value for the session) is applied when its event arrives, with no
/// key; and the event of a call the app made itself is not applied a second time.
#[test]
fn the_shell_changes_the_settings_through_the_bus_and_follows_other_clients() {
    use tachibana::bus::Caller;
    let (mut a, path) = tab_with_file("shell-bus");
    key(&mut a, KeyCode::Char('1'));
    pump(&mut a);
    a.test_events.clear();
    let sets = |a: &App| a.test_events.iter().filter(|e| e.kind == "started" && e.data["op"] == "settings_set" && e.data["client"] == "tui").count();

    // a control: one call, the session's value is the context's at once, nothing is written
    key(&mut a, KeyCode::Char('t'));
    pump(&mut a);
    assert_eq!((sets(&a), a.ctx.read_settings(|s| s.session_values().get(key::TEMPERATURE).cloned()), path.exists()), (1, Some(json!(0.8)), false));
    // a key that changes no control makes no call
    key(&mut a, KeyCode::Down);
    pump(&mut a);
    assert_eq!(sets(&a), 1);
    // the app's own call comes back as an event and is not applied again: "random seed
    // every run" is per view, and applying the setting would give it to every view
    key(&mut a, KeyCode::Char('z'));
    pump(&mut a);
    assert_eq!((a.seed_random[0], a.seed_random[1], a.ctx.read_settings(|s| s.get(key::SEED_RANDOM))), (true, false, json!(true)));

    // another client saves a theme: the app draws in it after the next pass, with no key
    let page = Caller::web("page");
    let before = a.theme;
    a.ctx.call(&page, &a.ctx.bus.new_call_id(&page.client), "settings_set", json!({"values": {key::THEME: "night"}, "scope": "saved"})).unwrap();
    assert!(a.theme == before && before != ThemeId::of("night"));
    pump(&mut a);
    assert!(a.theme == ThemeId::of("night") && a.needs_draw(), "the theme another client saved is applied");
    // and a value it sets for the session reaches the control
    a.ctx.call(&page, &a.ctx.bus.new_call_id(&page.client), "settings_set", json!({"values": {key::TEMPERATURE: 1.5}, "scope": "session"})).unwrap();
    pump(&mut a);
    assert!((a.temperature - 1.5).abs() < 1e-6, "{}", a.temperature);
    // the app sends nothing back for what it was told
    a.test_events.clear();
    key(&mut a, KeyCode::Down);
    pump(&mut a);
    assert_eq!(sets(&a), 0);

    // a settings op run from the lab's form is a call of the app that nobody has acted
    // on (it is spawned, and answers later): its change is followed like anybody's
    let call = a.client.spawn(Some(View::Lab), Some("lab"), "settings_set", json!({"values": {key::THEME: "silver"}, "scope": "saved"}));
    let t0 = Instant::now();
    while a.theme != ThemeId::of("silver") {
        pump(&mut a);
        assert!(t0.elapsed() < Duration::from_secs(30), "the theme a spawned settings_set ({call}) saved was not applied");
        std::thread::sleep(Duration::from_millis(1));
    }
    key(&mut a, KeyCode::Char('6'));
    let i = goto(&mut a, key::THEME);
    let line = row_text(&mut a, 120, 36, i);
    assert!(line.to_lowercase().contains("silver") && line.contains("saved"), "{line}");
    key(&mut a, KeyCode::Char('1'));
    assert_eq!(a.ctx.read_settings(|s| (s.get(key::THEME), s.session_values().contains_key(key::THEME))), (json!("silver"), false), "no control wrote its old value back");

    // "Save these as my defaults": the core stores the session's sampling values and
    // writes the file, beside what the other client saved
    a.act(Act::SamplingSave);
    assert!(a.status.starts_with("saved: ") && a.status.contains(" sampling settings to "), "{}", a.status);
    let on_disk = reload(&path);
    assert_eq!((on_disk.saved_value(key::TEMPERATURE), on_disk.saved_value(key::THEME), on_disk.saved_value(key::SEED_RANDOM)), (Some(&json!(1.5)), Some(&json!("silver")), Some(&json!(true))));
    assert!(a.ctx.read_settings(|s| s.session_values().get(key::TEMPERATURE).is_none()), "what was saved is no session value any more");
    let _ = std::fs::remove_dir_all(path.parent().unwrap());
}

/// The tab is a client of the bus: a change is a call of `settings_set` or
/// `settings_profile` made as the TUI, announced on the topic `settings`, and stored and
/// saved by the context; what the tab shows is what `settings_get` answers, so a change
/// another client makes on the same context appears without a key, and a later change of
/// the tab does not undo it; what a control of a view set for the session is the
/// context's too. The view's source saves nothing itself and writes no file.
#[test]
fn the_tab_is_a_client_of_the_bus() {
    use tachibana::bus::{self, Caller};
    let (mut a, path) = tab_with_file("settings-bus");
    let dir = path.parent().unwrap().to_path_buf();
    let _ = screen(&mut a, 120, 36);
    pump(&mut a);
    a.test_events.clear();
    // the calls a pass of the event loop saw begin, by op, and what was said on `settings`
    let calls = |a: &App| -> Vec<(String, String)> { a.test_events.iter().filter(|e| e.kind == "started" && e.topic.starts_with("call:")).map(|e| (e.data["op"].as_str().unwrap_or_default().to_string(), e.data["client"].as_str().unwrap_or_default().to_string())).collect() };
    let said = |a: &App| -> Vec<(Vec<String>, String)> { a.test_events.iter().filter(|e| e.topic == bus::TOPIC_SETTINGS && e.kind == "changed").map(|e| (e.data["keys"].as_array().unwrap().iter().map(|k| k.as_str().unwrap().to_string()).collect(), e.data["scope"].as_str().unwrap().to_string())).collect() };
    let tui = |op: &str| (op.to_string(), "tui".to_string());

    // a value: one settings_set with scope saved, the context stores and writes it
    goto(&mut a, key::TEMPERATURE);
    a.test_events.clear();
    key(&mut a, KeyCode::Right);
    pump(&mut a);
    assert_eq!(a.status, "saved: Temperature = 0.8");
    assert!(calls(&a).iter().filter(|c| **c == tui("settings_set")).count() == 1 && calls(&a).contains(&tui("settings_get")), "{:?}", calls(&a));
    assert_eq!(said(&a), [(vec![key::TEMPERATURE.to_string()], "saved".to_string())]);
    assert_eq!((a.ctx.read_settings(|s| s.get(key::TEMPERATURE)), reload(&path).get(key::TEMPERATURE)), (json!(0.8), json!(0.8)));
    // a value that is what the file holds: no call at all
    a.test_events.clear();
    key(&mut a, KeyCode::Enter);
    key(&mut a, KeyCode::Enter);
    pump(&mut a);
    assert!(a.status.contains("is unchanged") && calls(&a).is_empty() && said(&a).is_empty(), "{}: {:?}", a.status, calls(&a));

    // the profiles: settings_profile, by op
    a.test_events.clear();
    a.act(Act::Settings(SettingsCmd::NewProfile));
    type_text(&mut a, "p");
    key(&mut a, KeyCode::Enter);
    key(&mut a, KeyCode::Enter);
    pump(&mut a);
    assert_eq!(a.status, "saved: Profile this app uses = p");
    assert_eq!(calls(&a).iter().filter(|c| c.0 == "settings_profile").count(), 2, "create, then use: {:?}", calls(&a));
    assert!(calls(&a).iter().all(|c| c.1 == "tui" && c.0 != "settings_set" && c.0 != "settings_write"), "{:?}", calls(&a));
    assert_eq!(said(&a), [(vec!["profiles.p".to_string()], "saved".to_string()), (vec!["profiles.p".to_string(), key::PROFILE.to_string()], "saved".to_string())]);
    let made = reload(&path);
    assert_eq!((made.profile_name(), made.profile("p").map(|p| (p.extends, p.values.get(key::TEMPERATURE).cloned()))), (Some("p"), Some((Extends::Shared, Some(json!(0.8))))));

    // another client of the same context saves a value: the tab shows it after the next
    // pass of the event loop, with no key
    let page = Caller::web("page");
    a.ctx.call(&page, &a.ctx.bus.new_call_id(&page.client), "settings_set", json!({"values": {key::CHAT_REPLY_CAP: 64}, "scope": "saved"})).unwrap();
    pump(&mut a);
    let i = idx(key::CHAT_REPLY_CAP);
    a.settings_scroll_set(1, 9, 40);
    let line = row_text(&mut a, 120, 36, i);
    assert!(line.contains("64") && line.contains("saved"), "{line}");
    // and the tab's next change leaves it in the context and in the file
    goto(&mut a, key::SEED);
    key(&mut a, KeyCode::Right);
    let on_disk = reload(&path);
    assert_eq!((a.status.as_str(), on_disk.saved_value(key::SEED), on_disk.saved_value(key::CHAT_REPLY_CAP), a.ctx.read_settings(|s| s.get(key::CHAT_REPLY_CAP))), ("saved: Seed = 43", Some(&json!(43)), Some(&json!(64)), json!(64)));

    // a control of a view: the shell sends the session's value with the key (one
    // `settings_set {scope: "session"}`), and the tab shows it when it is next drawn
    key(&mut a, KeyCode::Char('1'));
    pump(&mut a);
    a.test_events.clear();
    key(&mut a, KeyCode::Char('q'));
    assert!(!a.qat);
    assert_eq!(a.ctx.read_settings(|s| s.session_values().get(key::PRECISION).cloned()), Some(json!("fp32")));
    key(&mut a, KeyCode::Char('6'));
    pump(&mut a);
    let line = row_text(&mut a, 120, 36, idx(key::PRECISION));
    pump(&mut a);
    assert!(line.contains("FP32") && line.contains("session"), "{line}");
    assert_eq!(said(&a), [(vec![key::PRECISION.to_string()], "session".to_string())]);
    // "Back to my defaults" is the shell's: the context drops the value with the call
    a.act(Act::SamplingReset);
    let line = row_text(&mut a, 120, 36, idx(key::PRECISION));
    assert!(a.qat && line.contains("N64-QAT") && !line.contains("session"), "{line}");
    assert!(a.ctx.read_settings(|s| s.session_values().is_empty()));

    // "Save these as my defaults" is the shell's as well (`settings_set {scope: "saved",
    // from: "session"}`), made on a value the tab was never shown as the session's: the
    // tab reads again
    key(&mut a, KeyCode::Char('1'));
    key(&mut a, KeyCode::Char('m'));
    a.act(Act::SamplingSave);
    assert!(a.max_tokens == 256 && a.status.starts_with("saved: 1 sampling setting to "), "{}", a.status);
    key(&mut a, KeyCode::Char('6'));
    a.settings_scroll_set(1, 0, 40);
    let line = row_text(&mut a, 120, 36, idx(key::MAX_TOKENS));
    assert!(line.contains("256") && line.contains("saved"), "{line}");
    goto(&mut a, key::MAX_TOKENS);
    key(&mut a, KeyCode::Right);
    assert_eq!((a.status.as_str(), reload(&path).get(key::MAX_TOKENS)), ("saved: Max new tokens = 512", json!(512)), "the step starts from the value that was saved");

    // one file, in the save target's directory
    let names: Vec<String> = std::fs::read_dir(&dir).unwrap().map(|e| e.unwrap().file_name().to_string_lossy().into_owned()).collect();
    assert_eq!(names, vec!["settings.json".to_string()]);
    // the view itself saves nothing, writes no file and hands the context no settings
    // (what it still reads of the context and of the shell's copy is named in its module doc)
    let source = include_str!("../settings_view.rs");
    for gone in ["std::fs", "read_dir", ".save(", "save_as", "save_into", "set_settings", "update_settings", "Settings::", "std::thread"] {
        assert!(!source.contains(gone), "settings_view.rs has {gone:?}");
    }
    let _ = std::fs::remove_dir_all(dir);
}

fn show(title: &str, a: &mut App, w: u16, h: u16) {
    println!("--- {title} {w}x{h}\n{}", screen(a, w, h));
}

#[test]
#[ignore = "prints the frames of the tab for a person to read: run with --ignored --nocapture; asserts nothing"]
fn settings_frames_dump() {
    let mut a = tab();
    key(&mut a, KeyCode::Tab);
    for _ in 0..5 {
        key(&mut a, KeyCode::Down);
    }
    a.status = "saved: Colour tokens by log-prob = on".into();
    for (w, h) in [(70, 18), (80, 24), (100, 30), (120, 36), (160, 40), (200, 50)] {
        show("list", &mut a, w, h);
    }
    // more states, at two sizes
    let mut a = tab();
    type_text(&mut a, "seed");
    show("filter", &mut a, 80, 24);
    let mut a = tab();
    for _ in 0..N {
        key(&mut a, KeyCode::Down);
    }
    show("about", &mut a, 120, 36);
    show("about", &mut a, 80, 24);
    let mut a = tab();
    set_up(&mut a, |s| {
        s.capture_env(&|n| (n == "TACHIBANA_MEM_GUARD").then(|| "warn".to_string()));
        s.set(key::MEM_POLICY, json!("off")).unwrap();
        s.set_session(key::TEMPERATURE, json!(1.2)).unwrap();
    });
    key(&mut a, KeyCode::Tab);
    let at = DEFS.iter().position(|d| d.key == key::MEM_POLICY).unwrap();
    while a.settings_ui.sel != at {
        key(&mut a, KeyCode::Down);
    }
    show("outranked", &mut a, 120, 36);
    show("outranked", &mut a, 80, 24);
    let at = DEFS.iter().position(|d| d.key == key::THEME).unwrap();
    while a.settings_ui.sel != at {
        key(&mut a, KeyCode::Down);
    }
    key(&mut a, KeyCode::Right);
    show("theme", &mut a, 120, 36);
    show("theme", &mut a, 80, 24);
    show("theme", &mut a, 160, 40);
    let at = DEFS.iter().position(|d| d.key == key::MODELS_ROOT).unwrap();
    while a.settings_ui.sel != at {
        key(&mut a, KeyCode::Up);
    }
    key(&mut a, KeyCode::Enter);
    type_text(&mut a, "~/models/of mine");
    show("edit", &mut a, 80, 24);
    key(&mut a, KeyCode::Esc);
    key(&mut a, KeyCode::Char('b'));
    show("browse", &mut a, 80, 24);
    show("browse", &mut a, 70, 18);
    key(&mut a, KeyCode::Esc);
    a.act(Act::Settings(SettingsCmd::NewProfile));
    type_text(&mut a, "agent-eval");
    show("new profile", &mut a, 80, 24);
    key(&mut a, KeyCode::Enter);
    show("profile made", &mut a, 120, 36);
    key(&mut a, KeyCode::Enter);
    show("profile in use", &mut a, 120, 36);
    key(&mut a, KeyCode::Delete);
    show("delete", &mut a, 80, 24);
    show("delete", &mut a, 70, 18);
}
