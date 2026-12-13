//! Lab view. Everything here runs on the hermetic root (`tests/fixtures/root_tiny`) over a
//! fixed memory probe, and writes only under the system temp dir.

use super::support::*;

/// The fifth view: its key, its tab, its menu entry; the browser groups the ops and
/// filters by typing; selecting an op shows what it does once, in the form's foot, and its
/// argument schema one tab away; every hint and menu entry comes from the keymap table;
/// every region stays inside the frame.
#[test]
fn lab_view_browses_filters_and_is_wired_through_keymap_and_mouse() {
    let (_p, mut a) = lab_app(32 * GIB);
    let text = screen(&mut a, W, H);
    // the four sections by their titles (no box, no capitals), on the first op of the list
    let first = a.lab.ops[0];
    for want in ["5 Lab".to_string(), format!("Operations  {}", ops::OPS.len()), format!("Arguments  {}", first.name), format!("Result  {}", first.name), "Jobs  none running".to_string(), "type to filter".to_string(), "enforce  ".to_string(), "▸ Run op".to_string(), "Run the op to see its result here.".to_string()] {
        assert!(text.contains(&want), "missing {want:?}\n{text}");
    }
    assert!(!text.contains('┌') && !text.contains('└'), "a section is a title or a rule, not a box\n{text}");
    // what the op does is on screen once (the form's foot), not again in the empty result
    let says: String = first.summary.chars().take(24).collect();
    assert_eq!(text.matches(&says).count(), 1, "{says:?}\n{text}");
    // every op is listed, each under a group
    assert_eq!(a.lab.ops.len(), ops::OPS.len());
    assert!(a.lab.ops.iter().all(|o| lab::group_of(o.name) < lab::GROUPS.len()));
    assert_eq!(lab::GROUPS[lab::group_of("trace_lens")], "Trace");
    assert_eq!(lab::GROUPS[lab::group_of("resources")], "Memory governor");
    assert_eq!(lab::GROUPS[lab::group_of("an_op_added_later")], "Other tools");
    // the names are labels (the Tools menu shows them): sentence case, no middle dot
    for g in lab::GROUPS {
        assert!(!g.contains('·'), "{g:?}");
        for part in g.split(" & ") {
            let rest: String = part.chars().skip(1).collect();
            assert!(part.chars().next().unwrap().is_uppercase() && (part.len() <= 2 || rest == rest.to_lowercase()), "{g:?}");
        }
    }
    // the adapter ops have a group of their own, between the tools and the governor
    for op in ["adapter_load", "adapters", "adapter_unload", "adapter_route"] {
        assert!(ops::find_op(op).is_some(), "{op} is registered");
        assert_eq!(lab::GROUPS[lab::group_of(op)], "Adapters", "{op}");
    }
    assert_eq!(a.lab.ops.iter().filter(|o| lab::GROUPS[lab::group_of(o.name)] == "Adapters").count(), 4);
    // the settings ops have theirs, and are no longer among the other tools
    for op in ["settings_get", "settings_set", "settings_write"] {
        assert!(ops::find_op(op).is_some(), "{op} is registered");
        assert_eq!(lab::GROUPS[lab::group_of(op)], "Settings", "{op}");
    }
    assert_eq!(a.lab.ops.iter().filter(|o| lab::GROUPS[lab::group_of(o.name)] == "Settings").map(|o| o.name).collect::<Vec<_>>(), ["settings_get", "settings_set", "settings_write", "settings_profile"]);
    assert_eq!(lab::GROUPS.len(), 22);
    let groups: Vec<usize> = a.lab.ops.iter().map(|o| lab::group_of(o.name)).collect();
    assert!(groups.windows(2).all(|w| w[0] <= w[1]), "the browser lists the ops group by group");
    type_text(&mut a, "adapter");
    assert_eq!(a.lab.visible().iter().map(|o| o.name).collect::<Vec<_>>(), ["adapter_load", "adapters", "adapter_unload", "adapter_route"]);
    let text = screen(&mut a, W, H);
    assert!(text.contains("   Adapters") && !text.contains("Other tools") && text.contains("Operations  4 of "), "the four are listed under their header\n{text}");
    for _ in 0.."adapter".len() {
        key(&mut a, KeyCode::Backspace);
    }
    assert!(a.lab.filter.is_empty());
    // typing filters; the selection follows; the summary and the schema are shown
    type_text(&mut a, "trace_l");
    assert_eq!(a.lab.visible().iter().map(|o| o.name).collect::<Vec<_>>(), ["trace_lens"]);
    assert_eq!(a.lab.form.op, "trace_lens");
    let text = screen(&mut a, W, H);
    assert!(text.contains("/trace_l") && text.contains("Logit lens") && text.contains("   Trace"), "{text}");
    // the argument schema the form is built from is the second tab of the empty result
    assert!(text.contains("not run    argument schema"), "{text}");
    click(&mut a, &Hit::Lab(LabHit::Section(1)));
    assert_eq!(a.focus, Focus::LabResult);
    let text = screen(&mut a, W, H);
    assert!(text.contains("properties") && text.contains("mem_guard"), "the schema tree\n{text}");
    // digits are view keys even while the browser filters; Esc clears the filter first
    a.focus = Focus::Normal;
    for (c, v) in [('2', View::Arena), ('3', View::Chat), ('4', View::Eval), ('1', View::Playground), ('5', View::Lab)] {
        a.focus = Focus::Normal;
        key(&mut a, KeyCode::Char(c));
        assert_eq!(a.view, v);
    }
    key(&mut a, KeyCode::Esc);
    assert!(a.lab.filter.is_empty() && a.view == View::Lab);
    // the sampling keys of the other views do nothing here
    let (qat, temp) = (a.qat, a.temperature);
    a.focus = Focus::LabResult;
    for c in ['q', 't', 'k', 'n', 'c', 'e', 'r'] {
        key(&mut a, KeyCode::Char(c));
    }
    assert_eq!((a.qat, a.temperature, a.view), (qat, temp, View::Lab));
    // mouse: ops, panes, the tab bar, the wheel
    let near = a.lab.sel - 2;
    click(&mut a, &Hit::Lab(LabHit::Op(near)));
    assert_eq!((a.lab.sel, a.focus), (near, Focus::Normal));
    let op = a.lab.form.op.clone();
    wheel_on(&mut a, &Hit::Lab(LabHit::Op(near)), false);
    assert_eq!(a.lab.sel, near + 1);
    assert_ne!(a.lab.form.op, op);
    click(&mut a, &Hit::Lab(LabHit::Pane(lab::JOBS)));
    assert_eq!(a.focus, Focus::LabJobs);
    key(&mut a, KeyCode::Tab);
    // the strip closes the ring when it has controls
    if a.focus == Focus::Strip {
        key(&mut a, KeyCode::Tab);
    }
    assert_eq!(a.focus, Focus::Normal);
    key(&mut a, KeyCode::Tab);
    assert_eq!(a.focus, Focus::LabForm);
    click(&mut a, &Hit::Tab(View::Playground));
    assert_eq!(a.view, View::Playground);
    assert!(a.menu_items().iter().any(|i| i.label == "Lab"));
    click(&mut a, &Hit::Tab(View::Lab));
    assert_eq!(a.view, View::Lab);
    // hints and menu entries of every lab focus come from table rows; the help lists them
    for f in [Focus::Normal, Focus::LabForm, Focus::LabResult, Focus::LabJobs, Focus::LabEdit] {
        a.focus = f;
        let hints = ui::hints(&a);
        assert!(hints.len() >= 3, "{f:?}");
        for h in &hints {
            assert!(a.keymap.iter().any(|r| r.keys == h.keys), "{f:?}: hint {} has no table row", h.keys);
        }
        for i in a.menu_items().iter().skip(1) {
            assert!(a.keymap.iter().any(|r| r.keys == i.key), "menu entry {} has no table row", i.label);
        }
    }
    a.focus = Focus::LabForm;
    // the status row gives the message its room first: a short one leaves it to the keys
    a.status = "ready".into();
    assert!(count_hits(&mut a, |h| matches!(h, Hit::Hint(..))) >= 3, "the keys on the status row are buttons\n{}", screen(&mut a, W, H));
    assert!(a.menu_items().iter().any(|i| i.label == "Run the selected op" && i.key == "Ctrl-R"));
    assert!(a.help_rows().iter().any(|(_, h)| h.starts_with("lab:")));
    // regions stay inside the frame at every size; none on a too-small terminal
    for (w, h) in [(150u16, 46u16), (100, 30), (70, 18)] {
        let _ = screen(&mut a, w, h);
        let reg = a.regions.borrow();
        assert!(reg.hits.iter().any(|(_, h)| matches!(h, Hit::Lab(_))), "{w}x{h}");
        for r in reg.hits.iter().map(|(r, _)| *r).chain(reg.scrolls.iter().map(|(r, _)| *r)).chain(reg.tips.iter().map(|(r, _)| *r)).chain(reg.panes.iter().map(|(r, _)| *r)) {
            assert!(r.width > 0 && r.height > 0 && r.x + r.width <= w && r.y + r.height <= h, "{w}x{h}: {r:?} leaves the frame");
        }
    }
    let _ = screen(&mut a, 60, 10);
    assert!(a.regions.borrow().hits.is_empty());
}

/// Table-driven over the registry: every op's form renders at both sizes, and its
/// arguments round-trip to JSON the op's schema accepts. A new op needs no new test.
#[test]
fn lab_form_renders_and_round_trips_for_every_op() {
    let (_p, mut a) = lab_app(32 * GIB);
    let dir = lab_tmp("forms");
    let model = a.entries.iter().find(|e| e.runnable()).unwrap().id.clone();
    let n = a.lab.visible().len();
    assert_eq!(n, ops::OPS.len());
    for i in 0..n {
        a.lab_select(i);
        let op = a.lab.op().unwrap();
        let schema = ops::op_schema(op);
        for (w, h) in [(150u16, 46u16), (100, 30)] {
            let text = screen(&mut a, w, h);
            let stem: String = op.name.chars().take(12).collect();
            assert!(text.contains(&format!("Arguments  {stem}")), "{} at {w}x{h}\n{text}", op.name);
            // the kind of a field is said in words: no symbol for a range, no dash for nothing
            assert!(!text.contains('≥') && !text.contains('≤') && !text.contains('—') && !text.contains(".."), "{} at {w}x{h}\n{text}", op.name);
            // every row of the form that is on screen is clickable
            assert!(has(&mut a, &Hit::Lab(LabHit::Field(0))), "{}: the form has rows", op.name);
        }
        for all in [false, true] {
            let mut form = Form::new(op.name, &schema);
            fill(&mut form.root, all, &model, dir.to_str().unwrap());
            let args = form.arguments().unwrap_or_else(|e| panic!("{} (all fields: {all}): {e}", op.name));
            lab_form::validate(&schema, &args, op.name).unwrap_or_else(|e| panic!("{} (all fields: {all}): {e}\n{args}", op.name));
            // through a saved file and back: the same arguments
            let file = form.file();
            let (name, loaded) = lab_form::parse_file(&file);
            assert_eq!(name.as_deref(), Some(op.name));
            let mut again = Form::new(op.name, &schema);
            again.load(&loaded);
            assert_eq!(again.arguments().unwrap(), args, "{} (all fields: {all}) does not round-trip", op.name);
            // every row survives the trip to raw JSON and back
            if all {
                a.lab.form = form;
                // the form has no row for itself: the Lab menu's entry switches the whole of it
                a.lab.form_sel = 0;
                a.focus = Focus::LabForm;
                assert!(a.lab.form.rows().iter().all(|r| !r.path.is_empty()) || a.lab.form.rows().len() == 1, "{}: the root is a row only when it is the one row", op.name);
                a.act(crate::tui::mouse::Act::LabFormRaw);
                if a.lab.form.root.native != Kind::Raw {
                    assert_eq!(a.lab.form.root.kind, Kind::Raw, "{}: {}", op.name, a.status);
                    assert_eq!(a.lab.form.arguments().unwrap(), args, "{}: raw JSON of the whole form", op.name);
                    let _ = screen(&mut a, 100, 30);
                    ctrl(&mut a, 'e');
                    assert_eq!(a.lab.form.root.kind, a.lab.form.root.native);
                }
                assert_eq!(a.lab.form.arguments().unwrap(), args, "{}: back from raw JSON", op.name);
                let _ = screen(&mut a, 70, 18);
            }
        }
    }
}

/// What the generated form cannot express falls back to raw JSON node by node, and
/// nothing a file holds is lost.
#[test]
fn lab_form_falls_back_to_raw_json_per_node() {
    let schema = json!({
        "type": "object",
        "required": ["model", "nested"],
        "properties": {
            "model": {"type": "string"},
            "models": {"type": "array", "items": {"type": "string"}},
            "out_dir": {"type": "string"},
            "count": {"type": "integer", "minimum": 1, "default": 4},
            "ratio": {"type": "number"},
            "flag": {"type": "boolean"},
            "mode": {"type": "string", "enum": ["a", "b"], "default": "b"},
            "maybe": {"type": ["string", "null"], "enum": ["x", null]},
            "either": {"type": ["string", "object"]},
            "ref": {"$ref": "#/$defs/thing"},
            "one": {"oneOf": [{"type": "string"}, {"type": "integer"}]},
            "map": {"type": "object", "additionalProperties": {"type": "integer"}},
            "spec": {"type": "object"},
            "sides": {"type": "array", "items": {"type": "object", "required": ["model"], "properties": {"model": {"type": "string"}, "variant": {"type": "object", "properties": {"quant": {"type": "string", "enum": ["fp32", "n64"]}}}}}},
            "nested": {"type": "object", "required": ["inner"], "properties": {"inner": {"type": "string"}, "deep": {"type": "object", "properties": {"x": {"type": "integer"}}}}}
        },
        "additionalProperties": false
    });
    let mut f = Form::new("synthetic", &schema);
    let kind = |f: &Form, k: &str| f.root.children.iter().find(|c| c.key == k).unwrap().kind;
    for (k, want) in [("model", Kind::Model), ("models", Kind::Models), ("out_dir", Kind::Path), ("count", Kind::Int), ("ratio", Kind::Num), ("flag", Kind::Bool), ("mode", Kind::Enum), ("maybe", Kind::Enum), ("either", Kind::Raw), ("ref", Kind::Raw), ("one", Kind::Raw), ("map", Kind::Raw), ("spec", Kind::Raw), ("sides", Kind::Array), ("nested", Kind::Object)] {
        assert_eq!(kind(&f, k), want, "{k}");
    }
    // required fields first; defaults shown but not sent
    assert_eq!(f.root.children[0].key, "model");
    assert!(f.arguments().unwrap_err().contains("model"), "a required field that is empty is named");
    let args = json!({
        "model": "tiny-dense", "models": ["tiny-dense", "tiny-moe", "/some/dir"], "count": 7, "ratio": 0.25, "flag": true, "mode": "a", "maybe": null,
        "either": "just text", "ref": {"a": [1, 2]}, "one": 3, "map": {"k": 1}, "spec": {"threads": 2, "nested": {"x": null}},
        "sides": [{"model": "tiny-dense"}, {"model": "tiny-moe", "variant": {"quant": "fp32"}}],
        "nested": {"inner": "v", "deep": {"x": 1}}
    });
    lab_form::validate(&schema, &args, "synthetic").unwrap();
    f.load(&args);
    assert_eq!(f.arguments().unwrap(), args);
    assert_eq!(f.root.children.iter().find(|c| c.key == "sides").unwrap().children.len(), 2);
    // values a field cannot hold become raw JSON instead of being dropped
    let odd = json!({"model": 5, "count": "many", "flag": "yes", "mode": "zzz", "models": [1, 2], "nested": [1], "sides": {"not": "a list"}, "unknown_key": {"kept": true}});
    f.load(&odd);
    assert_eq!(f.arguments().unwrap(), odd);
    assert_eq!(kind(&f, "count"), Kind::Raw);
    assert!(f.root.children.iter().any(|c| c.key == "unknown_key" && c.extra));
    // defaults: shown, left out until set
    let fresh = Form::new("synthetic", &schema);
    let count = fresh.root.children.iter().find(|c| c.key == "count").unwrap();
    assert_eq!((count.text.as_str(), count.set), ("4", false));
    assert_eq!(fresh.partial(), json!({"nested": {}}));
    // a schema that is no object at all is one raw node
    let loose = Form::new("loose", &json!({"oneOf": [{"type": "object"}]}));
    assert_eq!((loose.root.kind, loose.rows().len()), (Kind::Raw, 1));
    // the validator rejects what the schema rejects
    for bad in [json!({"nested": {"inner": "v"}}), json!({"model": "m", "nested": {"inner": "v"}, "count": 0}), json!({"model": "m", "nested": {"inner": "v"}, "extra": 1}), json!({"model": "m", "nested": {"inner": "v"}, "mode": "c"}), json!({"model": "m", "nested": {}})] {
        assert!(lab_form::validate(&schema, &bad, "synthetic").is_err(), "{bad}");
    }
}

/// Real ops, run from the form by key and mouse on a worker thread: fields, the model
/// picker, the raw JSON fallback, saving and loading a form.
#[test]
fn lab_runs_ops_from_the_form_and_saves_and_loads_forms() {
    let (_p, mut a) = lab_app(32 * GIB);
    let dir = lab_tmp("run");
    // the status line is the lab's own from the moment it is in front
    assert_eq!(a.status, format!("lab: {} operations in {} groups", ops::OPS.len(), (0..lab::GROUPS.len()).filter(|g| ops::OPS.iter().any(|o| lab::group_of(o.name) == *g)).count()));
    // tokenize: a text field, typed
    lab_goto(&mut a, "tokenize");
    lab_set(&mut a, "text", "the wired");
    ctrl(&mut a, 'r');
    assert_eq!(a.lab.runs.len(), 1, "it runs off the UI thread");
    assert!(!a.busy(), "a lab run is not the view's job");
    lab_wait(&mut a, "tokenize", |a| a.lab.result.is_some());
    let r = a.lab.result.as_ref().unwrap();
    assert_eq!(r.schema, "lain-eval/tokenize/v1");
    assert_eq!(r.value["text"], "the wired");
    assert!(screen(&mut a, W, H).contains("tokenize: done"));
    // what another view says does not follow into the lab: the lab says what it said last
    key(&mut a, KeyCode::Char('1'));
    a.status = "something of the playground".into();
    key(&mut a, KeyCode::Char('5'));
    assert_eq!((a.view, a.status.as_str()), (View::Lab, "tokenize: done"));
    // generate: the model picker by mouse, a bool by click, numbers by key
    lab_goto(&mut a, "generate");
    let row = |a: &App, name: &str| a.lab.form.rows().iter().position(|r| a.lab.form.name(&r.path) == name).unwrap();
    let r = row(&a, "model");
    click(&mut a, &Hit::Lab(LabHit::Field(r)));
    click(&mut a, &Hit::Lab(LabHit::Field(r)));
    assert!(a.lab.picker.is_some(), "a second click on the model field opens the picker");
    assert!(screen(&mut a, W, H).contains("tiny-moe"));
    let pick = a.entries.iter().position(|e| e.id == "tiny-dense").unwrap();
    click(&mut a, &Hit::Lab(LabHit::Pick(pick)));
    assert!(a.lab.picker.is_none());
    lab_set(&mut a, "prompt", "the wired is");
    lab_set(&mut a, "max_tokens", "6");
    lab_set(&mut a, "seed", "7");
    let r = row(&a, "per_token");
    a.lab.form_sel = r;
    key(&mut a, KeyCode::Enter);
    let args = a.lab.form.arguments().unwrap();
    assert_eq!(args, json!({"model": "tiny-dense", "prompt": "the wired is", "max_tokens": 6, "seed": 7, "per_token": true}));
    // the key the strip's run control sends
    ctrl(&mut a, 'r');
    lab_wait(&mut a, "generate", |a| a.lab.result.as_ref().map(|r| r.schema == "lain-eval/generate/v1").unwrap_or(false));
    let r = a.lab.result.as_ref().unwrap();
    assert_eq!((r.value["generated"].as_u64(), r.value["seed"].as_u64()), (Some(6), Some(7)));
    // it opens on its summary; the per-token output is a token strip, one tab on
    assert_eq!((r.tab, r.section().widget.name()), (0, "summary"));
    assert!(matches!(r.sections[1].widget, Widget::Strip { .. }) && r.sections[1].name == "tokens", "per-token output is a token strip");
    // save the form; change it; load it back. Tab completes the path from the file system
    let path = dir.join("generate.json");
    std::fs::create_dir_all(dir.join("forms-here")).unwrap();
    ctrl(&mut a, 's');
    assert_eq!(a.focus, Focus::LabEdit);
    ctrl(&mut a, 'u');
    a.on_paste(&format!("{}/form", dir.display()));
    key(&mut a, KeyCode::Tab);
    assert_eq!(a.lab.edit.text, format!("{}/forms-here/", dir.display()));
    ctrl(&mut a, 'u');
    a.on_paste(path.to_str().unwrap());
    key(&mut a, KeyCode::Enter);
    let saved: Value = serde_json::from_str(&std::fs::read_to_string(&path).unwrap()).unwrap();
    assert_eq!((saved["schema"].as_str(), saved["op"].as_str(), &saved["arguments"]), (Some(lab_form::FORM_SCHEMA), Some("generate"), &args));
    lab_goto(&mut a, "score");
    ctrl(&mut a, 'o');
    ctrl(&mut a, 'u');
    a.on_paste(path.to_str().unwrap());
    key(&mut a, KeyCode::Enter);
    assert_eq!((a.lab.form.op.as_str(), a.lab.form.arguments().unwrap()), ("generate", args.clone()), "{}", a.status);
    // any number of models: the multi-select picker has no limit
    lab_goto(&mut a, "verify");
    let r = row(&a, "models");
    a.focus = Focus::LabForm;
    a.lab.form_sel = r;
    key(&mut a, KeyCode::Enter);
    assert!(a.lab.picker.as_ref().map(|p| p.multi).unwrap_or(false));
    for _ in 0..a.entries.len() {
        key(&mut a, KeyCode::Char(' '));
        key(&mut a, KeyCode::Down);
    }
    key(&mut a, KeyCode::Home);
    key(&mut a, KeyCode::Enter);
    assert!(a.lab.picker.is_none());
    assert_eq!(a.lab.form.arguments().unwrap()["models"].as_array().unwrap().len(), a.entries.len());
    // a wrapped tool: text by field, the spec as raw JSON when its schema is loose
    lab_goto(&mut a, "trace_lens");
    lab_pick_typed(&mut a, "model", "tiny-dense");
    lab_set(&mut a, "text", "the wired is");
    // the title bar's run button runs the op too
    click(&mut a, &Hit::RunStop);
    lab_wait(&mut a, "trace_lens", |a| a.lab.result.as_ref().map(|r| r.schema == "lain-eval/trace-lens/v1").unwrap_or(false));
    assert!(matches!(a.lab.result.as_ref().unwrap().sections[1].widget, Widget::Heat { .. }));
    // an op that fails says why, in the status line and the result panel
    lab_goto(&mut a, "model_info");
    lab_pick_typed(&mut a, "model", "no-such-model");
    ctrl(&mut a, 'r');
    lab_wait(&mut a, "model_info", |a| a.lab.result.as_ref().map(|r| r.title.contains("failed")).unwrap_or(false));
    assert!(a.status.contains("no-such-model"), "{}", a.status);
    // a required field left empty is named and nothing runs
    lab_goto(&mut a, "chat_send");
    ctrl(&mut a, 'r');
    assert!(a.status.contains("not run") && a.lab.runs.is_empty(), "{}", a.status);
}

/// Every renderer draws a real report of every schema it claims, at both sizes, and
/// takes its keys and clicks; a schema nobody claims falls back to tables and the tree.
#[test]
fn lab_renderers_draw_every_claimed_schema_and_fall_back_to_the_tree() {
    let (_p, mut a) = lab_app(32 * GIB);
    let dir = lab_tmp("fixtures");
    let fixtures = lab_fixtures(&a, &dir);
    let mut kinds: Vec<&str> = Vec::new();
    for (schema, widgets, _) in lab_render::ADAPTERS {
        let (_, value, args) = fixtures.iter().find(|(s, _, _)| s == schema).unwrap_or_else(|| panic!("no fixture report of {schema}"));
        a.lab_show(schema.to_string(), value.clone(), Some(args.clone()));
        a.focus = Focus::LabResult;
        let names: Vec<&str> = a.lab.result.as_ref().unwrap().sections.iter().map(|s| s.widget.name()).collect();
        assert_eq!(a.lab.result.as_ref().unwrap().schema, *schema);
        assert_eq!((names.first(), a.lab.result.as_ref().unwrap().tab), (Some(&"summary"), 0), "{schema}: a result opens on its summary");
        assert_eq!(names.last(), Some(&"tree"), "{schema}: the JSON tree is always there");
        // (the library names the kinds of section; two of them are other words on this screen)
        for w in widgets.split(' ').map(|w| match w {
            "text_pair" => "side",
            "tokens" => "strip",
            w => w,
        }) {
            assert!(names.contains(&w), "{schema} claims a {w} and has {names:?}");
            if !kinds.contains(&w) {
                kinds.push(w);
            }
        }
        // every section draws at both sizes and survives its keys
        for i in 0..names.len() {
            a.lab.result.as_mut().unwrap().set_tab(i);
            let name = a.lab.result.as_ref().unwrap().sections[i].name.clone();
            for (w, h) in [(150u16, 46u16), (100, 30), (70, 18)] {
                let text = screen(&mut a, w, h);
                let stem: String = name.chars().take(6).collect();
                assert!(w < 100 || text.contains(&stem), "{schema}: section {name} at {w}x{h}\n{text}");
            }
            for c in [KeyCode::Down, KeyCode::Right, KeyCode::Char('o'), KeyCode::Char('O'), KeyCode::PageDown, KeyCode::End, KeyCode::Home, KeyCode::Up, KeyCode::Left] {
                key(&mut a, c);
                let _ = screen(&mut a, 100, 30);
            }
        }
        a.lab_show(schema.to_string(), value.clone(), Some(args.clone()));
        // the result's title names the schema (the summary does not say it again); the
        // renderer the schema selects is the next tab
        let text = screen(&mut a, W, H);
        assert!(text.contains("summary    ") && text.lines().any(|l| l.contains("Result  ") && l.contains(&schema[..schema.len().min(20)])) && !text.lines().any(|l| l.contains("  schema  ")), "{schema}\n{text}");
        a.lab.result.as_mut().unwrap().set_tab(1);
        let text = screen(&mut a, W, H);
        if std::env::var("TACHIBANA_SHOW").map(|v| schema.contains(&v)).unwrap_or(false) {
            // `TACHIBANA_SHOW=trace-lens cargo test --bin tachibana lab_renderers -- --nocapture`
            for i in 0..names.len().saturating_sub(1) {
                a.lab.result.as_mut().unwrap().set_tab(i);
                println!("{}", screen(&mut a, 124, 26).lines().map(|l| l.chars().skip(63).collect::<String>()).collect::<Vec<_>>().join("\n"));
            }
            a.lab.result.as_mut().unwrap().set_tab(0);
        }
        match *schema {
            "lain-eval/trace-lens/v1" => {
                assert!(text.contains("KL to the final layer") && text.contains("resid_post.0"), "{text}");
                // a click selects a cell; its top-k is listed below
                click(&mut a, &Hit::Lab(LabHit::Cell(2, 3)));
                assert_eq!(a.lab.result.as_ref().unwrap().section().cur, (2, 3));
            }
            "lain-eval/trace-dla/v1" => assert!(text.contains("residual error") && text.contains("█"), "{text}"),
            "lain-eval/trace-attn/v1" => {
                // Enter opens the selected head as a query x key heatmap; Backspace returns
                key(&mut a, KeyCode::Enter);
                let r = a.lab.result.as_ref().unwrap();
                assert!(r.section().child && matches!(r.section().widget, Widget::Heat { row_bars: true, .. }));
                assert!(screen(&mut a, W, H).contains("L0 H0"));
                key(&mut a, KeyCode::Backspace);
                assert!(!a.lab.result.as_ref().unwrap().section().child);
            }
            "lain-eval/trace-patch/v1" => {
                // both prompts' token rows above the heatmap
                let rows: Vec<&str> = text.lines().filter(|l| l.contains("0:<|bos|>")).collect();
                assert!(rows.len() == 2 && rows[0].contains("clean") && rows[1].contains("corrupt"), "{text}");
            }
            "lain-eval/precision-matrix/v1" | "lain-eval/precision/v1" => assert!(text.contains("G-QAT") && text.contains("interaction"), "{text}"),
            "lain-eval/precision-whatif/v1" => {
                let r = a.lab.result.as_ref().unwrap();
                let Widget::Table { cols, .. } = &r.section().widget else { panic!("what-if is a table") };
                assert_eq!(r.section().sort.map(|(c, d)| (cols[c].as_str(), d)), Some(("nats_per_saved_kib", false)));
                // a header click sorts by that column; a second one reverses
                click(&mut a, &Hit::Lab(LabHit::Col(0)));
                assert_eq!(a.lab.result.as_ref().unwrap().section().sort, Some((0, false)));
                click(&mut a, &Hit::Lab(LabHit::Col(0)));
                assert_eq!(a.lab.result.as_ref().unwrap().section().sort, Some((0, true)));
            }
            "lain-eval/precision-kv/v1" => {
                // the CE by position bucket: columns of their own, reached with the column cursor
                // where the table is wider than the pane (a mark at the edge says there are more)
                assert!(text.contains("KV 2x2") && text.contains("corner") && text.contains("ci hi"), "{text}");
                let Widget::Table { cols, .. } = &a.lab.result.as_ref().unwrap().section().widget else { panic!("the 2x2 is a table") };
                let (n, pos) = (cols.len(), cols.iter().position(|c| c.starts_with("pos ")).expect("a position bucket"));
                let mut seen = text.contains("pos ");
                for _ in 0..n {
                    key(&mut a, KeyCode::Right);
                    seen |= screen(&mut a, W, H).contains("pos ");
                }
                assert!(seen && pos > 0, "{}", screen(&mut a, W, H));
                assert_eq!(a.lab.result.as_ref().unwrap().section().cur.1, n - 1);
            }
            "lain-eval/steer-find/v1" => assert!(text.contains("top examples") && text.contains("ffn_hidden") && text.contains("mean_in"), "{text}"),
            "lain-eval/steer-edit/v1" => {
                assert!(text.contains("CE base") && text.contains("delta") && text.contains("target-logit shift") && text.contains("KL(base || edited)"), "{text}");
                // the generations side by side, split where they first differ
                let r = a.lab.result.as_ref().unwrap();
                let gen = &r.value["report"]["modes"][0]["generations"][0];
                let side = r.sections.iter().find_map(|s| match &s.widget {
                    Widget::Side { left, right, common } => Some((left.1.len(), right.1.len(), *common)),
                    _ => None,
                });
                assert_eq!(side, Some((gen["base"].as_array().unwrap().len(), gen["edited"].as_array().unwrap().len(), gen["first_divergence"].as_u64().unwrap_or(gen["common"].as_u64().unwrap()) as usize)));
            }
            "lain-eval/latent-direction/v1" => {
                let names: Vec<String> = a.lab.result.as_ref().unwrap().sections.iter().map(|s| s.name.clone()).collect();
                assert_eq!(names, ["summary", "neighbours", "logit lens", "projection", "json"]);
            }
            "lain-eval/steer-apply/v1" => assert!(text.contains("steered") && text.contains("┆"), "{text}"),
            "lain-eval/latent-pca/v1" => {
                assert!(text.chars().any(|c| ('\u{2801}'..='\u{28ff}').contains(&c)), "braille points\n{text}");
                assert!(text.contains("nearest:") && text.contains("colour: class"), "{text}");
                let before = a.lab.result.as_ref().unwrap().section().cur.0;
                key(&mut a, KeyCode::Right);
                key(&mut a, KeyCode::Left);
                key(&mut a, KeyCode::Down);
                let _ = before;
                let plot = cell_of(&mut a, |h| matches!(h, Hit::Lab(LabHit::Plot { .. }))).expect("the plot is clickable");
                mouse(&mut a, MouseEventKind::Down(MouseButton::Left), plot.0 + 3, plot.1 + 2);
            }
            "lain-eval/latent-neighbors/v1" => {
                // Enter on a row queries again from it, through the op
                let first = a.lab.result.as_ref().unwrap().value["report"]["neighbors"][0]["token"].clone();
                a.lab.result.as_mut().unwrap().title = "old".into();
                key(&mut a, KeyCode::Enter);
                lab_wait(&mut a, "re-query", |a| a.lab.result.as_ref().map(|r| r.title != "old").unwrap_or(false));
                let r = a.lab.result.as_ref().unwrap();
                assert_eq!(r.schema, "lain-eval/latent-neighbors/v1", "{}", a.status);
                let spec = &r.args.as_ref().unwrap()["spec"];
                assert_eq!((&spec["query"], &spec["token"], &spec["k"]), (&json!("token"), &first, &json!(4)));
                // the answer to a question asked from the table opens on the table again
                assert_eq!(r.section().name, "neighbours");
            }
            "lain-eval/compare/v1" => assert!(text.contains("┆") && text.contains("tiny-moe"), "{text}"),
            _ => {}
        }
    }
    for w in ["heatmap", "bars", "table", "scatter", "strip", "side"] {
        assert!(kinds.contains(&w), "no claimed schema exercises the {w} renderer");
    }
    // a MoE has experts: their share per layer is a bar section
    let moe = ops::run_op(&a.ctx, "neuron_find", json!({"model": "tiny-moe", "texts": [TEXT_A, TEXT_B]}), &JobCtl::new("fixture")).unwrap();
    a.lab_show("moe".into(), moe, None);
    let r = a.lab.result.as_ref().unwrap();
    let share = r.sections.iter().position(|s| s.name == "expert share").expect("expert share bars");
    assert!(matches!(&r.sections[share].widget, Widget::Bars { items } if !items.is_empty() && items.iter().all(|b| b.label.starts_with('L'))));
    a.lab.result.as_mut().unwrap().set_tab(share);
    assert!(screen(&mut a, W, H).contains("L0 E0"));
    // unclaimed: a table for every array of objects, and the tree
    a.lab_show("unknown".into(), json!({"schema": "lain-eval/unknown/v9", "rows": [{"a": 1, "b": "x", "deep": {"k": 1}}, {"a": 2, "b": "y"}], "nested": {"more": [{"n": 1}]}, "note": "n"}), None);
    let names: Vec<(String, &str)> = a.lab.result.as_ref().unwrap().sections.iter().map(|s| (s.name.clone(), s.widget.name())).collect();
    assert_eq!(names, [("summary".to_string(), "summary"), ("nested.more".to_string(), "table"), ("rows".to_string(), "table"), ("json".to_string(), "tree")]);
    a.lab_show("unknown".into(), json!({"schema": "lain-eval/unknown/v9", "value": 3, "inner": {"list": [1, 2, 3], "deep": {"deeper": {"x": 1}}}}), None);
    assert_eq!(a.lab.result.as_ref().unwrap().sections.iter().map(|s| s.widget.name()).collect::<Vec<_>>(), ["summary", "tree"]);
    a.focus = Focus::LabResult;
    key(&mut a, KeyCode::Char(']'));
    assert_eq!(a.lab.result.as_ref().unwrap().section().name, "json");
    let text = screen(&mut a, W, H);
    assert!(text.contains("result") && text.contains("lain-eval/unknown/v9") && text.contains("[1,2,3]") && !text.contains("deeper"), "{text}");
    // Enter (or a click on the selected row) opens a closed node
    let r = a.lab.result.as_ref().unwrap();
    let deep = lab_render::tree_lines(&r.value, &r.flipped).iter().position(|l| l.key == "deep").unwrap();
    click(&mut a, &Hit::Lab(LabHit::Row(deep)));
    click(&mut a, &Hit::Lab(LabHit::Row(deep)));
    assert!(screen(&mut a, W, H).contains("deeper"));
    // the eval-suite comparison shares a schema string with `compare` but not its shape
    a.lab_show("suite compare".into(), json!({"report": {"schema": "lain-eval/compare/v1", "rows": [{"model": "m", "delta": 0.1}]}}), None);
    assert_eq!(a.lab.result.as_ref().unwrap().sections.iter().map(|s| s.widget.name()).collect::<Vec<_>>(), ["summary", "table", "tree"]);
    let _ = std::fs::remove_dir_all(&dir);
}

/// A lab job shows in the jobs panel with its state, progress and what it waits on, can
/// be cancelled by key and by mouse, and its result reopens from its out_dir.
#[test]
fn lab_jobs_panel_shows_cancels_and_reopens_results_from_disk() {
    // one worker's reservation fits, two do not: the second job queues on memory
    let probe = Arc::new(FixedProbe::machine(64 * GIB, GIB + GIB / 2, 8));
    let cfg = GovernorConfig { headroom_bytes: Some(0), safety_factor: 1.0, worker_overhead_bytes: GIB, probe_ttl_ms: 0, ..Default::default() };
    let mut a = owned(App::with_ctx(Ctx::open_with(tiny_root(), Governor::new(probe, cfg, None)).unwrap()).unwrap());
    key(&mut a, KeyCode::Char('5'));
    let out = lab_tmp("jobs");
    let slow = |seed: u64| json!({"models": ["tiny-dense"], "new_tokens": 48, "prompt_tokens": [16], "repeats": 400, "warmup": 0, "seed": seed});
    let state = |a: &App, i: usize| a.lab_jobs().get(i).map(|r| r.state.clone()).unwrap_or_default();
    lab_goto(&mut a, "bench");
    a.lab.form.load(&slow(1));
    ctrl(&mut a, 'r');
    lab_wait(&mut a, "the first job", |a| a.lab_jobs().len() == 1);
    assert!(!a.busy(), "a lab job is not the view's job: the other views stay usable");
    a.lab.form.load(&slow(2));
    click(&mut a, &Hit::RunStop);
    lab_wait(&mut a, "the second job queues on memory", |a| a.lab_jobs().len() == 2 && a.lab_jobs()[0].waiting.contains("waits: memory"));
    lab_wait(&mut a, "progress", |a| a.lab_jobs()[1].state == "running" && a.lab_jobs()[1].total > 0);
    let text = screen(&mut a, W, H);
    assert!(text.lines().any(|l| l.contains(" Jobs  2 running ")) && text.contains("queued") && text.contains("waits: memory") && text.contains("5 Lab") && text.contains("2 running"), "{text}");
    // a state is a word on its row: the queued job's, then the running one's
    let state_rows: Vec<&str> = text.lines().filter(|l| l.contains("bench ") && (l.contains(" queued ") || l.contains(" running "))).collect();
    assert!(state_rows.len() == 2 && state_rows[0].contains(" queued ") && state_rows[1].contains(" running "), "{text}");
    assert_eq!((state(&a, 0), state(&a, 1)), ("queued".to_string(), "running".to_string()));
    // the queued job, by its ✕; the running one, by key
    click(&mut a, &Hit::Lab(LabHit::JobCancel(0)));
    assert_eq!(state(&a, 0), "cancelled");
    a.focus = Focus::LabJobs;
    key(&mut a, KeyCode::Down);
    assert_eq!(a.lab.job_sel, 1);
    key(&mut a, KeyCode::Char('c'));
    lab_wait(&mut a, "the running job stops", |a| a.lab_jobs()[1].state == "cancelled");
    assert!(!has(&mut a, &Hit::Lab(LabHit::JobCancel(1))), "a finished job has no cancel button");
    key(&mut a, KeyCode::Enter);
    assert!(a.status.contains("cancelled"), "{}", a.status);

    // a job that writes: its result reopens from <out_dir>/<job_id>/result.json
    a.lab.form.load(&json!({"models": ["tiny-dense"], "new_tokens": 4, "prompt_tokens": [4], "repeats": 1, "warmup": 0, "seed": 1, "out_dir": out.to_str().unwrap()}));
    ctrl(&mut a, 'r');
    lab_wait(&mut a, "the third job", |a| a.lab_jobs().len() == 3 && a.lab_jobs()[0].state == "done" && a.lab.result.is_some());
    let row = a.lab_jobs()[0].clone();
    assert_eq!(row.out_dir.as_deref(), out.to_str());
    let file = out.join(&row.id).join("result.json");
    assert!(file.is_file(), "{}", file.display());
    // prove the next open reads the file: mark the copy on disk
    let mut disk: Value = serde_json::from_str(&std::fs::read_to_string(&file).unwrap()).unwrap();
    disk["marker"] = json!("from-disk");
    std::fs::write(&file, disk.to_string()).unwrap();
    a.focus = Focus::LabResult;
    key(&mut a, KeyCode::Char('x'));
    assert!(a.lab.result.is_none());
    click(&mut a, &Hit::Lab(LabHit::Job(0)));
    assert_eq!((a.focus, a.lab.job_sel), (Focus::LabJobs, 0));
    key(&mut a, KeyCode::Enter);
    let r = a.lab.result.as_ref().expect("the result reopens");
    assert_eq!(r.value["marker"], "from-disk");
    assert!(r.title.contains("result.json") && a.status.contains("reopened from"), "{} / {}", r.title, a.status);
    assert_eq!(r.schema, "lain-eval/bench/v1");
    assert!(r.section().widget.name() == "summary" && matches!(r.sections[1].widget, Widget::Table { .. }), "it opens on its summary; bench rows are a table");
    // and by path: Ctrl-P offers the selected job's directory
    a.lab.result = None;
    ctrl(&mut a, 'p');
    assert_eq!(a.focus, Focus::LabEdit);
    assert_eq!(a.lab.edit.text, out.join(&row.id).display().to_string());
    key(&mut a, KeyCode::Enter);
    assert_eq!(a.lab.result.as_ref().unwrap().value["marker"], "from-disk", "{}", a.status);
    // a double click on a job opens it too
    a.lab.result = None;
    click(&mut a, &Hit::Lab(LabHit::Job(0)));
    click(&mut a, &Hit::Lab(LabHit::Job(0)));
    assert!(a.lab.result.is_some());
    a.ctx.jobs.cancel_all();
    let _ = std::fs::remove_dir_all(&out);
}

/// `TACHIBANA_SHOW=lab cargo test --bin tachibana lab_frames -- --nocapture --ignored` prints
/// the lab at the sizes of the design, as text.
#[test]
#[ignore = "prints frames for a person to read; asserts nothing"]
fn lab_frames() {
    let (_p, mut a) = lab_app(32 * GIB);
    lab_goto(&mut a, "generate");
    a.lab.form.load(&json!({"model": "tiny-dense", "prompt": "the wired is", "max_tokens": 6, "seed": 7}));
    ctrl(&mut a, 'r');
    lab_wait(&mut a, "generate", |a| a.lab.result.is_some());
    a.focus = Focus::LabForm;
    a.lab.form_sel = a.lab.form.rows().iter().position(|r| a.lab.form.name(&r.path) == "max_tokens").unwrap();
    for (w, h) in [(70u16, 18u16), (80, 24), (100, 30), (120, 36), (160, 40), (200, 50)] {
        println!("---- {w}x{h}\n{}", screen(&mut a, w, h));
    }
    a.focus = Focus::Normal;
    println!("---- 80x24, the op browser\n{}", screen(&mut a, 80, 24));
    // the text box, the model picker, the directory browser
    a.focus = Focus::LabForm;
    key(&mut a, KeyCode::Enter);
    println!("---- 80x24, a field being typed\n{}", screen(&mut a, 80, 24));
    key(&mut a, KeyCode::Esc);
    a.lab.form_sel = a.lab.form.rows().iter().position(|r| a.lab.form.name(&r.path) == "model").unwrap();
    key(&mut a, KeyCode::Enter);
    println!("---- 80x24, the model picker\n{}", screen(&mut a, 80, 24));
    key(&mut a, KeyCode::End);
    key(&mut a, KeyCode::Enter);
    type_text(&mut a, "models/tiny");
    println!("---- 80x24, the model picker, a directory being typed\n{}", screen(&mut a, 80, 24));
    key(&mut a, KeyCode::Esc);
    key(&mut a, KeyCode::Esc);
    lab_goto(&mut a, "flags_list");
    a.focus = Focus::LabForm;
    a.lab.form_sel = a.lab.form.rows().iter().position(|r| a.lab.form.name(&r.path) == "ledger").unwrap();
    key(&mut a, KeyCode::Char('b'));
    println!("---- 120x36, the directory browser\n{}", screen(&mut a, 120, 36));
    key(&mut a, KeyCode::Esc);
    // one result of every renderer, and the tree
    let dir = lab_tmp("frames");
    let fixtures = lab_fixtures(&a, &dir);
    for schema in ["lain-eval/trace-lens/v1", "lain-eval/trace-patch/v1", "lain-eval/precision-matrix/v1", "lain-eval/steer-sweep/v1", "lain-eval/latent-pca/v1", "lain-eval/compare/v1", "lain-eval/steer-find/v1"] {
        let (_, value, args) = fixtures.iter().find(|(s, _, _)| s == schema).unwrap();
        a.lab_show(schema.to_string(), value.clone(), Some(args.clone()));
        a.focus = Focus::LabResult;
        a.lab.result.as_mut().unwrap().set_tab(1);
        println!("---- 120x36, {schema}\n{}", screen(&mut a, 120, 36));
    }
    let last = a.lab.result.as_ref().unwrap().sections.len() - 1;
    a.lab.result.as_mut().unwrap().set_tab(last);
    println!("---- 120x36, the tree\n{}", screen(&mut a, 120, 36));
    let _ = std::fs::remove_dir_all(&dir);
}

/// The sizes the design is held to.
const SIZES: [(u16, u16); 6] = [(70, 18), (80, 24), (100, 30), (120, 36), (160, 40), (200, 50)];

fn lab_buffer(a: &mut App, w: u16, h: u16) -> ratatui::buffer::Buffer {
    let mut t = Terminal::new(TestBackend::new(w, h)).unwrap();
    t.draw(|f| ui::draw(f, a)).unwrap();
    t.backend().buffer().clone()
}

fn lab_text(buf: &ratatui::buffer::Buffer) -> String {
    (0..buf.area.height).map(|y| (0..buf.area.width).map(|x| buf[(x, y)].symbol()).collect::<String>() + "\n").collect()
}

/// The app with a result of `generate` on screen and its form filled.
fn lab_with_a_result() -> (Arc<FixedProbe>, App) {
    let (p, mut a) = lab_app(32 * GIB);
    lab_goto(&mut a, "generate");
    a.lab.form.load(&json!({"model": "tiny-dense", "prompt": "the wired is", "max_tokens": 6, "seed": 7}));
    ctrl(&mut a, 'r');
    lab_wait(&mut a, "generate", |a| a.lab.result.is_some());
    (p, a)
}

/// The lab at every size of the design: its panes are where the layout says, inside the
/// body and beside each other; the op browser is a column from 100 columns and a popup
/// below; the jobs are beside the result from 160; nothing is drawn over a column rule; and
/// a form row has the text columns the design counts (36 at 80x24, 39 at 120x36, 66 at
/// 200x50).
#[test]
fn lab_is_whole_at_every_size_and_keeps_the_widths_of_the_design() {
    let (_p, mut a) = lab_with_a_result();
    a.test_strip = Some(Vec::new());
    for (w, h) in SIZES {
        for focus in [Focus::LabForm, Focus::LabResult, Focus::LabJobs, Focus::Normal] {
            a.focus = focus;
            let buf = lab_buffer(&mut a, w, h);
            let text = lab_text(&buf);
            let body = a.layout.body;
            let p = lab::places(body);
            let popup = w < 100 && focus == Focus::Normal;
            let reg = a.regions.borrow();
            let within = |r: &Rect| r.width > 0 && r.height > 0 && r.x >= body.x && r.right() <= body.right() && r.y >= body.y && r.bottom() <= body.bottom();
            // every region of the view is inside the body
            for (r, hit) in reg.hits.iter().filter(|(_, hit)| matches!(hit, Hit::Lab(_) | Hit::Input { .. })) {
                assert!(within(r), "{w}x{h} {focus:?}: {hit:?} at {r:?} leaves the body {body:?}");
            }
            for (r, sc) in reg.scrolls.iter().filter(|(_, sc)| matches!(sc, Scroll::Lab(_))) {
                assert!(within(r), "{w}x{h} {focus:?}: {sc:?} at {r:?} leaves the body {body:?}");
            }
            for (r, f) in reg.panes.iter() {
                assert!(within(r), "{w}x{h} {focus:?}: the pane {f:?} at {r:?} leaves the body {body:?}");
            }
            // the panes: where the layout puts them, each with its title
            let pane = |f: Focus| reg.pane_of(f);
            assert_eq!((pane(Focus::LabForm), pane(Focus::LabResult), pane(Focus::LabJobs)), (Some(p.form), Some(p.result), Some(p.jobs)), "{w}x{h}");
            assert_eq!(p.ops.is_some(), w >= 100, "{w}x{h}: the op browser is a column from 100 columns");
            match p.ops {
                Some(ops) => assert_eq!(pane(Focus::Normal), Some(ops)),
                None => assert_eq!(pane(Focus::Normal).is_some(), popup, "{w}x{h} {focus:?}: the browser is up while it has the focus"),
            }
            // (the popup floats over the form and the jobs: it is put away to see them)
            for want in ["Arguments  generate", "Result  generate", "Jobs  none running"] {
                assert!(text.contains(want) || (popup && !want.starts_with("Result")), "{w}x{h} {focus:?}: missing {want:?}\n{text}");
            }
            assert_eq!(text.contains("Operations  "), w >= 100 || popup, "{w}x{h} {focus:?}\n{text}");
            // side by side, none over another
            let mut cols: Vec<Rect> = vec![p.form, p.jobs, p.result];
            cols.extend(p.ops);
            for (i, x) in cols.iter().enumerate() {
                assert!(within(x), "{w}x{h}: {x:?}");
                for y in &cols[..i] {
                    assert!(!x.intersects(*y), "{w}x{h}: {x:?} and {y:?} overlap");
                }
            }
            // the jobs: a column beside the result from 160, else a section under the form
            assert_eq!(p.jobs_beside, w >= 160);
            if p.jobs_beside {
                assert!(p.jobs.x > p.result.right() && (p.jobs.y, p.jobs.height, p.form.height) == (body.y, body.height, body.height), "{w}x{h}: {p:?}");
            } else {
                assert!((p.jobs.x, p.jobs.width, p.jobs.y) == (p.form.x, p.form.width, p.form.bottom()) && p.jobs.height >= 3, "{w}x{h}: {p:?}");
            }
            // a rule is a rule down the whole body: no pane draws over it
            if !popup {
                for x in &p.rules {
                    for y in body.y..body.bottom() {
                        assert!(["│", "├", "┤"].contains(&buf[(*x, y)].symbol()), "{w}x{h} {focus:?}: column {x} row {y} holds {:?}\n{text}", buf[(*x, y)].symbol());
                    }
                    // (under the active tab the heavy rule is left whole)
                    assert!(["┬", "━"].contains(&buf[(*x, body.y - 1)].symbol()), "the rule meets the tab rule: {:?}", buf[(*x, body.y - 1)].symbol());
                }
            }
            // the chrome rows are the shell's: the view draws on none of them
            assert!(text.lines().nth(a.layout.status.y as usize).unwrap().contains("F1 menus"), "{w}x{h}\n{text}");
        }
    }
    // the widths the design counts for a form row, measured on the cursor row: the key
    // starts at the first text column and the kind of the field ends at the last
    a.lab.form_sel = a.lab.form.rows().iter().position(|r| a.lab.form.name(&r.path) == "max_tokens").unwrap();
    for ((w, h), want) in [((80u16, 24u16), 36u16), ((120, 36), 39), ((200, 50), 66)] {
        a.focus = Focus::LabForm;
        let buf = lab_buffer(&mut a, w, h);
        assert_eq!(lab::places(a.layout.body).form_text(), want, "{w}x{h}");
        let row = a.regions.borrow().find(&Hit::Lab(LabHit::Field(a.lab.form_sel))).expect("the cursor row is on screen");
        let cells: String = (row.x + 2..row.x + 2 + want).map(|x| buf[(x, row.y)].symbol()).collect();
        assert!(cells.starts_with("max_tokens ") && cells.ends_with(" 1 or more") && cells.contains(" 6 "), "{w}x{h}: {cells:?}");
        assert_eq!((buf[(row.x, row.y)].symbol(), row.width), ("▸", want + 3), "the caret column, the text, the gutter");
    }
    // below 100 columns the browser is reached by Tab, or by a click on the op's name in
    // the form's title; Enter and Esc put it away
    a.focus = Focus::LabForm;
    let text = screen(&mut a, 80, 24);
    assert!(!text.contains("Operations  ") && !text.contains('┌'), "{text}");
    let name = a.regions.borrow().find(&Hit::Lab(LabHit::Pane(lab::OPS))).expect("the op's name in the title is a region");
    assert!((name.y, name.height, name.width as usize) == (a.layout.body.y, 1, "generate".len()), "{name:?}");
    mouse(&mut a, MouseEventKind::Down(MouseButton::Left), name.x, name.y);
    assert_eq!(a.focus, Focus::Normal);
    let text = screen(&mut a, 80, 24);
    assert!(text.contains("Operations  ") && text.contains('┌') && text.contains("/generate"), "{text}");
    let sel = a.lab.sel;
    assert!(a.regions.borrow().find(&Hit::Lab(LabHit::Op(sel))).is_some(), "the popup's rows are clickable");
    key(&mut a, KeyCode::Esc);
    assert_eq!((a.focus, a.lab.filter.as_str()), (Focus::Normal, ""), "Esc clears the filter first");
    key(&mut a, KeyCode::Esc);
    assert_eq!(a.focus, Focus::LabForm, "then it puts the browser away");
    assert!(!screen(&mut a, 80, 24).contains('┌'));
    for _ in 0..4 {
        key(&mut a, KeyCode::Tab);
        let _ = screen(&mut a, 80, 24);
    }
    assert_eq!(a.focus, Focus::LabForm, "Tab walks the four panes, the popup among them");
    key(&mut a, KeyCode::BackTab);
    assert!(a.focus == Focus::Normal && screen(&mut a, 80, 24).contains("Operations  "));
    key(&mut a, KeyCode::Enter);
    assert_eq!(a.focus, Focus::LabForm);
    // from 100 columns there is nothing to put away: Esc in the browser is the shell's,
    // and a click on the form's title stays in the form
    let _ = screen(&mut a, 120, 36);
    let form = a.regions.borrow().pane_of(Focus::LabForm).unwrap();
    assert_eq!(a.regions.borrow().hit_at(form.x + 13, form.y), Some(Hit::Lab(LabHit::Pane(lab::FORM))));
    a.focus = Focus::Normal;
    assert!(!a.lab_key(&crossterm::event::KeyEvent::new(KeyCode::Esc, KeyModifiers::NONE)), "the lab leaves it to the caller");
    assert_eq!((a.focus, a.view), (Focus::Normal, View::Lab));
}

/// Every colour of the lab comes from a role: drawn without colour no cell carries one, and
/// in 256 colours none carries a 24-bit value. Over every renderer's every section, the
/// summary, the tree, the popups, the text box and a job row. Focus and cursor still show
/// without colour, in every pane.
#[test]
fn lab_draws_with_roles_only_and_shows_focus_and_cursor_without_colour() {
    use crate::tui::theme::Depth;
    use ratatui::style::Color;
    fn check(a: &mut App, what: &str) {
        for (w, h) in [(70u16, 18u16), (80, 24), (120, 36), (200, 50)] {
            a.depth = Depth::None;
            let buf = lab_buffer(a, w, h);
            // nothing of the view outside its rectangle, whatever is shown
            let body = a.layout.body;
            let within = |r: &Rect| r.width > 0 && r.height > 0 && r.x >= body.x && r.right() <= body.right() && r.y >= body.y && r.bottom() <= body.bottom();
            {
                let reg = a.regions.borrow();
                for (r, hit) in reg.hits.iter().filter(|(_, hit)| matches!(hit, Hit::Lab(_) | Hit::Input { .. })) {
                    assert!(within(r), "{what} at {w}x{h}: {hit:?} at {r:?} leaves the body {body:?}");
                }
                for (r, sc) in reg.scrolls.iter().filter(|(_, sc)| matches!(sc, Scroll::Lab(_))) {
                    assert!(within(r), "{what} at {w}x{h}: {sc:?} at {r:?} leaves the body {body:?}");
                }
            }
            let coloured = buf.content.iter().filter(|c| c.fg != Color::Reset || c.bg != Color::Reset).count();
            assert_eq!(coloured, 0, "{what} at {w}x{h}: cells are coloured although the depth is none\n{}", lab_text(&buf));
            a.depth = Depth::Indexed;
            let buf = lab_buffer(a, w, h);
            let rgb = buf.content.iter().filter(|c| matches!(c.fg, Color::Rgb(..)) || matches!(c.bg, Color::Rgb(..))).count();
            assert_eq!(rgb, 0, "{what} at {w}x{h}: 24-bit colours in 256-colour depth");
            assert!(buf.content.iter().any(|c| matches!(c.fg, Color::Indexed(_))), "{what}: drawn in the palette");
        }
        a.depth = Depth::True;
    }
    let (_p, mut a) = lab_with_a_result();
    let dir = lab_tmp("roles");
    check(&mut a, "the summary");
    // the renderers
    for (schema, value, args) in lab_fixtures(&a, &dir) {
        a.lab_show(schema.clone(), value, Some(args));
        a.focus = Focus::LabResult;
        for i in 0..a.lab.result.as_ref().unwrap().sections.len() {
            a.lab.result.as_mut().unwrap().set_tab(i);
            key(&mut a, KeyCode::Down);
            let name = a.lab.result.as_ref().unwrap().sections[i].name.clone();
            check(&mut a, &format!("{schema}, section {name}"));
        }
    }
    // a failure, the op browser as a popup, the text box, the picker, the browser
    a.lab.result = Some(lab_render::ResultView::message("failed", vec!["it failed".into()], json!({"error": "x"})));
    a.focus = Focus::Normal;
    check(&mut a, "the op browser");
    a.focus = Focus::LabForm;
    a.lab.form_sel = a.lab.form.rows().iter().position(|r| a.lab.form.name(&r.path) == "prompt").unwrap();
    key(&mut a, KeyCode::Enter);
    assert_eq!(a.focus, Focus::LabEdit);
    check(&mut a, "the text box");
    key(&mut a, KeyCode::Esc);
    a.lab.form_sel = a.lab.form.rows().iter().position(|r| a.lab.form.name(&r.path) == "model").unwrap();
    key(&mut a, KeyCode::Enter);
    assert!(a.lab.picker.is_some());
    check(&mut a, "the model picker");
    key(&mut a, KeyCode::End);
    key(&mut a, KeyCode::Enter);
    check(&mut a, "the model picker, typing");
    key(&mut a, KeyCode::Esc);
    key(&mut a, KeyCode::Esc);
    assert!(a.lab.picker.is_none());
    lab_goto(&mut a, "flags_list");
    a.focus = Focus::LabForm;
    a.lab.form_sel = a.lab.form.rows().iter().position(|r| a.lab.form.name(&r.path) == "ledger").unwrap();
    key(&mut a, KeyCode::Char('b'));
    assert!(a.lab.browser.is_some());
    check(&mut a, "the directory browser");
    key(&mut a, KeyCode::Esc);
    // a job row
    lab_goto(&mut a, "bench");
    a.lab.form.load(&json!({"models": ["tiny-dense"], "new_tokens": 4, "prompt_tokens": [4], "repeats": 1, "warmup": 0, "seed": 1}));
    ctrl(&mut a, 'r');
    lab_wait(&mut a, "the job", |a| a.lab_jobs().len() == 1 && a.lab_jobs()[0].state == "done" && a.lab.result.is_some());
    a.focus = Focus::LabJobs;
    check(&mut a, "a job row");
    assert!(screen(&mut a, 120, 36).lines().any(|l| l.contains("bench") && l.contains(" done ")), "the state is a word");

    // without colour: Tab shows at every step, and so does one step of every cursor
    let above = |b: &ratatui::buffer::Buffer| -> Vec<(String, ratatui::style::Modifier)> { b.content[..b.content.len() - b.area.width as usize].iter().map(|c| (c.symbol().to_string(), c.modifier)).collect() };
    a.test_strip = Some(Vec::new());
    a.depth = Depth::None;
    a.focus = Focus::Normal;
    while !a.lab.filter.is_empty() {
        key(&mut a, KeyCode::Backspace);
    }
    for (w, h) in [(80u16, 24u16), (120, 36), (200, 50)] {
        a.lab_show("a result".into(), json!({"text": "one", "n": 1, "m": 2, "inner": {"k": 1}}), None);
        a.focus = Focus::Normal;
        let mut before = above(&lab_buffer(&mut a, w, h));
        for _ in 0..4 {
            let from = a.focus;
            key(&mut a, KeyCode::Tab);
            let after = above(&lab_buffer(&mut a, w, h));
            assert!(a.focus != from && after != before, "{w}x{h}: {from:?} and {:?} look the same without colour", a.focus);
            // the focused pane's title has the caret
            let pane = a.regions.borrow().pane_of(a.focus).unwrap_or_else(|| panic!("{w}x{h}: {:?} is no pane on screen", a.focus));
            let buf = lab_buffer(&mut a, w, h);
            assert_eq!(buf[(pane.x, pane.y)].symbol(), "▸", "{w}x{h} {:?}", a.focus);
            assert!(buf[(pane.x, pane.y)].modifier.contains(ratatui::style::Modifier::BOLD));
            before = after;
        }
        assert_eq!(a.focus, Focus::Normal);
        // (the browser last: another op puts the result away)
        for focus in [Focus::LabForm, Focus::LabResult, Focus::Normal] {
            a.focus = focus;
            let before = above(&lab_buffer(&mut a, w, h));
            key(&mut a, KeyCode::Down);
            assert!(above(&lab_buffer(&mut a, w, h)) != before, "{w}x{h}: one step of the cursor in {focus:?} changes nothing without colour");
            key(&mut a, KeyCode::Up);
        }
    }
    a.ctx.jobs.cancel_all();
    let _ = std::fs::remove_dir_all(&dir);
}

/// A result opens on its summary: the text first as a paragraph, then every field that
/// fits a line with numbers at four significant digits, then what is nested, folded and
/// unfolded in place. The tree, one tab away, has every digit: rounding is display only.
#[test]
fn lab_result_opens_on_a_summary_with_rounded_numbers_and_folds() {
    let (_p, mut a) = lab_app(32 * GIB);
    let value = json!({
        "schema": "lain-eval/unknown/v1",
        "text": "connected connections, but a shared sense of belonging, where all users share a sense of the Wired",
        "generated": 32, "seed": 838969247u64, "mac_tps": 978.8123, "n64_est_seconds": 0.97391, "prime_ms": 7.7299, "mean_logprob": -2.13149, "temperature": 0.7, "n64_tps": 42.1,
        "stop_reason": "max tokens", "nothing": null, "ok": true, "stop": [1, 5],
        "provenance": {"models": ["a"], "tokenizer": {"sha": "x", "vocab": 4096}},
        "rows": [{"a": 1.23456, "b": "x"}]
    });
    a.lab_show("generate".into(), value.clone(), None);
    let r = a.lab.result.as_ref().unwrap();
    assert_eq!((r.tab, r.sections.iter().map(|s| s.name.as_str()).collect::<Vec<_>>()), (0, vec!["summary", "rows", "json"]));
    a.focus = Focus::LabResult;
    let text = screen(&mut a, 120, 36);
    assert!(text.contains("summary    rows    json"), "{text}");
    // a field of the result: read in the result's column, the last one of the frame
    let field = |text: &str, k: &str| text.lines().filter_map(|l| l.rsplit('│').find(|part| !part.trim().is_empty())).find_map(|l| l.split_once(&format!(" {k}  ")).map(|(_, v)| v.trim().trim_end_matches('█').trim().to_string())).unwrap_or_else(|| panic!("no field {k}\n{text}"));
    let row_of = |text: &str, what: &str| text.lines().position(|l| l.contains(what)).unwrap_or_else(|| panic!("no {what:?}\n{text}"));
    // the text, whole, before the fields
    assert!(row_of(&text, "connected connections") < row_of(&text, " generated  ") && text.contains("the Wired"), "{text}");
    for (k, v) in [("generated", "32"), ("seed", "838969247"), ("mac_tps", "978.8"), ("n64_est_seconds", "0.9739"), ("prime_ms", "7.73"), ("mean_logprob", "-2.131"), ("temperature", "0.7"), ("n64_tps", "42.1"), ("stop_reason", "max tokens"), ("nothing", "-"), ("ok", "true"), ("stop", "1, 5")] {
        assert_eq!(field(&text, k), v, "{k}");
    }
    // what is nested: folded, after the fields
    assert!(text.contains("▸ provenance   2 fields") && text.contains("▸ rows   1 item") && !text.contains("tokenizer"), "{text}");
    assert!(row_of(&text, " temperature  ") < row_of(&text, "▸ provenance"));
    // Enter on a fold shows what it holds; a click on the row and another does the same
    let at = |a: &App, key: &str| lab_render::summary_lines(&a.lab.result.as_ref().unwrap().value, &a.lab.result.as_ref().unwrap().unfolded, 47).iter().position(|l| l.key == key).unwrap_or_else(|| panic!("no line {key}"));
    let row = at(&a, "provenance");
    for _ in 0..row {
        key(&mut a, KeyCode::Down);
    }
    assert_eq!(a.lab.result.as_ref().unwrap().section().cur.0, row);
    key(&mut a, KeyCode::Enter);
    let text = screen(&mut a, 120, 36);
    assert!(text.contains("▾ provenance   2 fields") && text.contains("▸ tokenizer   2 fields") && field(&text, "models") == "a", "{text}");
    let inner = at(&a, "tokenizer");
    // (clicked in the frame the rows were counted in: the paragraph wraps to the pane)
    for _ in 0..2 {
        let _ = screen(&mut a, 120, 36);
        let r = a.regions.borrow().find(&Hit::Lab(LabHit::Row(inner))).expect("the row is on screen");
        mouse(&mut a, MouseEventKind::Down(MouseButton::Left), r.x + 4, r.y);
    }
    let text = screen(&mut a, 120, 36);
    assert!(text.contains("▾ tokenizer") && field(&text, "vocab") == "4096", "{text}");
    for _ in 0..(inner - row) {
        key(&mut a, KeyCode::Up);
    }
    key(&mut a, KeyCode::Enter);
    assert!(screen(&mut a, 120, 36).contains("▸ provenance   2 fields"));
    // the tree has the numbers as they are, and the value was never touched
    key(&mut a, KeyCode::Char(']'));
    key(&mut a, KeyCode::Char(']'));
    assert_eq!(a.lab.result.as_ref().unwrap().section().name, "json");
    let text = screen(&mut a, 120, 36);
    assert!(text.contains("0.97391") && text.contains("7.7299") && text.contains("978.8123") && text.contains("-2.13149"), "{text}");
    assert_eq!(a.lab.result.as_ref().unwrap().value, value);
    // a wrapped tool: the report's message and fields first, then what is around it
    a.lab_show("wrapped".into(), json!({"report": {"schema": "lain-eval/x/v1", "message": "all of it went well", "n": 3}, "tool": {"name": "t"}, "generated_utc": "2026-01-01T00:00:00Z"}), None);
    let text = screen(&mut a, 120, 36);
    assert!(row_of(&text, "all of it went well") < row_of(&text, " n  ") && row_of(&text, " n  ") < row_of(&text, " generated_utc  ") && text.contains("▸ tool   t"), "a fold of a few words says them: {text}");
    // a failure is a message, not a summary; what failed is one tab away
    a.lab.result = Some(lab_render::ResultView::message("generate · failed", vec!["no such model".into()], json!({"error": "no such model"})));
    let text = screen(&mut a, 120, 36);
    assert!(text.contains("message    json") && text.contains("no such model"), "{text}");
    // small frames draw, and the summary scrolls with its cursor
    a.lab_show("generate".into(), value, None);
    for (w, h) in SIZES {
        a.lab.result.as_mut().unwrap().set_tab(0);
        let top = screen(&mut a, w, h);
        key(&mut a, KeyCode::End);
        let end = screen(&mut a, w, h);
        assert!(top.contains("summary") && end.contains("rows   1 item"), "{w}x{h}\n{end}");
        key(&mut a, KeyCode::Home);
    }
}

/// The two ways into the lab from a menu: on an op, with the highlighted model in its
/// `model` field; and on a group, with only that group's ops listed until a filter is typed.
#[test]
fn lab_opens_on_an_op_with_the_model_filled_and_on_a_group_filtered() {
    let (_p, mut a) = lab_app(32 * GIB);
    let model = |a: &App, id: &str| a.entries.iter().position(|e| e.id == id).unwrap();
    a.switch_view(View::Playground);
    a.sel = model(&a, "tiny-moe");
    a.lab_open_op("model_info");
    assert_eq!((a.view, a.lab.form.op.as_str(), a.focus), (View::Lab, "model_info", Focus::LabForm));
    assert_eq!(a.lab.form.arguments().unwrap(), json!({"model": "tiny-moe"}));
    assert_eq!(a.lab.form.name(&a.lab.form.rows()[a.lab.form_sel].path), "model", "the cursor is on what was filled");
    assert!(screen(&mut a, W, H).contains("tiny-moe"));
    // what is in the field already is not replaced
    a.switch_view(View::Playground);
    a.sel = model(&a, "tiny-dense");
    a.lab_open_op("model_info");
    assert_eq!(a.lab.form.arguments().unwrap(), json!({"model": "tiny-moe"}));
    // an op without a model field gets nothing
    a.switch_view(View::Arena);
    a.lab_open_op("resources");
    assert_eq!((a.view, a.lab.form.op.as_str(), a.lab.form.arguments().unwrap()), (View::Lab, "resources", json!({})));
    // a group: its ops only, the first selected, the browser in front
    let g = lab::group_of("trace_lens");
    a.switch_view(View::Playground);
    a.lab_open_group(g);
    assert_eq!((a.view, a.focus, a.lab.group), (View::Lab, Focus::Normal, Some(g)));
    let listed: Vec<&str> = a.lab.visible().iter().map(|o| o.name).collect();
    assert!(listed.len() >= 4 && listed.iter().all(|o| lab::group_of(o) == g) && listed.contains(&"trace_lens"), "{listed:?}");
    assert_eq!((a.lab.sel, a.lab.form.op.as_str()), (0, listed[0]));
    let text = screen(&mut a, W, H);
    assert!(text.contains(&format!("Operations  {} of {}", listed.len(), ops::OPS.len())) && text.contains("Trace  only") && !text.contains("   Operations  \n") && !text.contains("     generate"), "{text}");
    assert!(a.status.starts_with("Trace: "), "{}", a.status);
    key(&mut a, KeyCode::Down);
    assert_eq!(a.lab.form.op, listed[1]);
    // typing filters every op, not the group
    type_text(&mut a, "gen");
    assert!(a.lab.group.is_none() && a.lab.visible().iter().any(|o| o.name == "generate"), "{:?}", a.lab.visible().iter().map(|o| o.name).collect::<Vec<_>>());
    // Esc and Backspace list every op again
    for k in [KeyCode::Esc, KeyCode::Backspace] {
        while !a.lab.filter.is_empty() {
            key(&mut a, KeyCode::Backspace);
        }
        a.lab_open_group(g);
        assert_eq!(a.lab.visible().len(), listed.len());
        key(&mut a, k);
        assert_eq!((a.lab.group, a.lab.visible().len(), a.view, a.focus), (None, ops::OPS.len(), View::Lab, Focus::Normal));
    }
    // the selected op stays selected when its group is opened
    lab_goto(&mut a, "trace_patch");
    while !a.lab.filter.is_empty() {
        key(&mut a, KeyCode::Backspace);
    }
    a.lab_open_group(g);
    assert_eq!(a.lab.form.op, "trace_patch");
    // every group of the Tools menu opens on its own ops; one that holds none lists all
    for g in 0..lab::GROUPS.len() {
        a.lab_open_group(g);
        let ops_of = ops::OPS.iter().filter(|o| lab::group_of(o.name) == g).count();
        assert_eq!(a.lab.visible().len(), if ops_of == 0 { ops::OPS.len() } else { ops_of }, "{}", lab::GROUPS[g]);
    }
    a.lab_open_group(99);
    assert_eq!((a.lab.group, a.lab.visible().len()), (None, ops::OPS.len()));
    // opening an op leaves the group
    a.lab_open_group(g);
    a.lab_open_op("generate");
    assert_eq!((a.lab.group, a.lab.form.op.as_str()), (None, "generate"));
}

/// No colour constant is left in the lab's files: every colour is asked of the theme.
#[test]
fn lab_files_name_no_colour_constant() {
    let files = [("lab.rs", include_str!("../lab.rs")), ("lab_form.rs", include_str!("../lab_form.rs")), ("lab_render.rs", include_str!("../lab_render.rs")), ("tests/lab.rs", include_str!("lab.rs"))];
    // spelled in halves so that this file does not name them either
    let names: Vec<String> = [("CRIM", "SON"), ("AM", "BER"), ("IVO", "RY"), ("BL", "UE"), ("B", "G"), ("RU", "LE")].iter().map(|(a, b)| format!("{a}{b}")).collect();
    for (file, text) in files {
        for name in &names {
            let word = |c: Option<char>| c.map(|c| c.is_ascii_alphanumeric()).unwrap_or(false);
            let found = text.match_indices(name.as_str()).any(|(i, _)| !word(text[..i].chars().next_back()) && !word(text[i + name.len()..].chars().next()));
            assert!(!found, "{file} names {name}");
        }
        for raw in ["Color::Rgb(0x", "ui::st(", "ui::bold(", "lp_color", "ui::panel"] {
            assert!(file == "tests/lab.rs" || !text.contains(raw), "{file} uses {raw}");
        }
    }
}

/// The lab explains itself: `?` on the op under the cursor says what the registry says of
/// it, on a form row what the field is (its kind, its description, its value, whole), on
/// the result what is shown; and a job row carries its whole status.
#[test]
fn lab_rows_and_panes_have_balloons() {
    let (_p, mut a) = lab_with_a_result();
    a.test_strip = Some(Vec::new());
    a.lab.form_sel = a.lab.form.rows().iter().position(|r| a.lab.form.name(&r.path) == "max_tokens").unwrap();
    let explain = |a: &mut App, focus: Focus, w: u16, h: u16| -> (Tip, Rect) {
        a.balloon = None;
        a.help = false;
        a.focus = focus;
        let _ = screen(a, w, h);
        key(a, KeyCode::Char('?'));
        let found = a.balloon.clone().unwrap_or_else(|| panic!("{w}x{h}: ? explains nothing in {focus:?}"));
        assert!(!a.help && found.1.right() <= w && found.1.bottom() <= h, "{w}x{h} {focus:?}: {found:?}");
        found
    };
    for (w, h) in [(80u16, 24u16), (120, 36), (200, 50)] {
        // the op: its name and the registry's summary
        let (tip, _) = explain(&mut a, Focus::Normal, w, h);
        assert_eq!(tip, Tip::Op("generate"));
        let words = a.tip_words(&tip).expect("an op has words");
        assert_eq!((words.title.as_str(), words.text[0].as_str()), ("generate", ops::find_op("generate").unwrap().summary));
        // a field
        let (tip, at) = explain(&mut a, Focus::LabForm, w, h);
        let Tip::Text(text) = &tip else { panic!("{tip:?}") };
        let lines: Vec<&str> = text.lines().collect();
        assert_eq!((lines[0], lines.last().copied()), ("max_tokens  (1 or more)", Some("now  6")), "{text}");
        assert!(lines.len() == 3 && lines[1].len() > 10 && a.tip_words(&tip).is_some(), "{text}");
        assert_eq!(Some(at), a.regions.borrow().find(&Hit::Lab(LabHit::Field(a.lab.form_sel))), "the balloon points at the row");
        // the result
        let (tip, _) = explain(&mut a, Focus::LabResult, w, h);
        assert_eq!(tip, Tip::Text("generate\nlain-eval/generate/v1".to_string()));
    }
    // the title of the form explains the op too (the pointer resting on it)
    let _ = screen(&mut a, 120, 36);
    let form = a.regions.borrow().pane_of(Focus::LabForm).unwrap();
    assert_eq!(a.regions.borrow().tip_at(form.x + 2, form.y).map(|(t, _)| t), Some(Tip::Op("generate")));
    // a job row: the op, the job, its state, where it writes
    let out = lab_tmp("tips");
    lab_goto(&mut a, "bench");
    a.lab.form.load(&json!({"models": ["tiny-dense"], "new_tokens": 4, "prompt_tokens": [4], "repeats": 1, "warmup": 0, "seed": 1, "out_dir": out.to_str().unwrap()}));
    ctrl(&mut a, 'r');
    lab_wait(&mut a, "the job", |a| a.lab_jobs().len() == 1 && a.lab_jobs()[0].state == "done");
    let (tip, _) = explain(&mut a, Focus::LabJobs, 120, 36);
    let Tip::Text(text) = &tip else { panic!("{tip:?}") };
    let row = a.lab_jobs()[0].clone();
    assert!(text.starts_with(&format!("bench  {}  done", row.id)) && text.contains(&format!("out_dir  {}", out.display())), "{text}");
    a.ctx.jobs.cancel_all();
    let _ = std::fs::remove_dir_all(&out);
}

/// The lab's scrollbars are live: a click on the track of the op list puts the cursor in
/// the same part of the list; and a click in the text box of a field finds the character
/// under the pointer.
#[test]
fn lab_scrollbars_move_their_cursor_and_a_click_in_the_text_box_finds_the_cursor() {
    let (_probe, mut a) = lab_app(64 * GIB);
    let _ = screen(&mut a, 120, 36);
    let n = a.lab.visible().len();
    let bar = a.regions.borrow().hits.iter().find_map(|(r, h)| if let Hit::Scrollbar { target: Scroll::Lab(0), .. } = h { Some(*r) } else { None }).expect("the op list does not fit: it has a scrollbar");
    assert_eq!(a.lab.sel, 0);
    mouse(&mut a, MouseEventKind::Down(MouseButton::Left), bar.x, bar.bottom() - 1);
    mouse(&mut a, MouseEventKind::Up(MouseButton::Left), bar.x, bar.bottom() - 1);
    assert_eq!(a.lab.sel, n - 1, "the foot of the track is the last op");
    assert_eq!(a.lab.form.op, a.lab.visible()[n - 1].name, "and the form follows the cursor");
    mouse(&mut a, MouseEventKind::Down(MouseButton::Left), bar.x, bar.y);
    mouse(&mut a, MouseEventKind::Up(MouseButton::Left), bar.x, bar.y);
    assert_eq!(a.lab.sel, 0, "the head of the track is the first");
    // the text box of a field: the text starts where the click region says it does
    lab_goto(&mut a, "generate");
    a.focus = Focus::LabForm;
    a.lab.form_sel = a.lab.form.rows().iter().position(|r| a.lab.form.name(&r.path) == "prompt").unwrap();
    key(&mut a, KeyCode::Enter);
    assert_eq!(a.focus, Focus::LabEdit);
    ctrl(&mut a, 'u');
    type_text(&mut a, "The Wired");
    let buf = lab_buffer(&mut a, 120, 36);
    let (r, x0) = a.regions.borrow().hits.iter().find_map(|(r, h)| if let Hit::Input { which: InputBox::Lab, x0, .. } = h { Some((*r, *x0)) } else { None }).expect("the text box");
    assert_eq!((0..3).map(|i| buf[(x0 + i, r.y)].symbol().to_string()).collect::<String>(), "The", "the first text column is where the text is");
    mouse(&mut a, MouseEventKind::Down(MouseButton::Left), x0 + 4, r.y);
    assert_eq!((a.focus, a.lab.edit.cursor), (Focus::LabEdit, 4), "the cursor is on the W");
}

/// What the lab runs is on the bus: a sync op in flight is a call of the app that the
/// jobs panel lists and `c` stops through the bus; the memory readout follows the books
/// by their `changed` events, with nothing running in the lab and no timer.
#[test]
fn lab_runs_are_calls_on_the_bus_and_the_readout_follows_the_books() {
    let (_probe, mut a) = lab_app(64 * GIB);
    // a call that would wait twenty seconds for an event that never comes
    let t0 = Instant::now();
    a.lab_start(ops::find_op("events").unwrap(), json!({"topics": ["no such topic"], "wait_ms": 20_000}));
    pump(&mut a);
    let rows = a.lab_jobs();
    assert_eq!((rows.len(), rows[0].op.as_str(), rows[0].state.as_str(), rows[0].sync.is_some(), a.lab.runs.len()), (1, "events", "running", true, 1));
    let call = rows[0].id.clone();
    assert!(a.ctx.bus.calls().iter().any(|c| c.call_id == call && c.op == "events" && c.origin == "tui"), "the run is a call of the TUI on the bus");
    assert!(screen(&mut a, W, H).contains(" Jobs  1 running "));
    a.focus = Focus::LabJobs;
    key(&mut a, KeyCode::Char('c'));
    assert_eq!(a.status, "events: cancel requested");
    lab_wait(&mut a, "the cancelled call answers", |a| a.lab.runs.is_empty());
    assert!(t0.elapsed() < Duration::from_secs(10) && a.lab_jobs().is_empty() && !a.ctx.bus.calls().iter().any(|c| c.call_id == call), "{:?}", t0.elapsed());
    // the readout: a model loaded by a run of the lab is on it when the run has answered
    let reserved = |a: &App| a.lab.res.as_ref().and_then(|r| r["status"]["reserved_bytes"].as_u64()).unwrap_or(0);
    assert_eq!(reserved(&a), 0);
    lab_goto(&mut a, "generate");
    a.lab.form.load(&json!({"model": "tiny-dense", "prompt": "the wired is", "max_tokens": 4, "seed": 1}));
    ctrl(&mut a, 'r');
    lab_wait(&mut a, "generate", |a| a.lab.result.is_some());
    let held = reserved(&a);
    assert!(held > 0 && held == lab_resources(&a, &scope_of(&a, Some("lab")))["status"]["reserved_bytes"].as_u64().unwrap());
    // and when another caller changes the books, with the lab idle, the next pass shows it
    a.client.call(None, "model_unload", json!({"all": true})).unwrap();
    assert_eq!(reserved(&a), held, "not before the event loop has turned");
    pump(&mut a);
    assert_eq!(reserved(&a), 0, "the `changed` event of the books was read");
}
