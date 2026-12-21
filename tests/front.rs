//! The ops a front end is built from, and the tables they serve: `describe`, forms from an
//! op's schema, result views, form files, `fs_list`, and the model figures a list shows.
//!
//! Three kinds of test:
//!
//! - behaviour, once per door (`door_tests!`): what an op answers in process is what it
//!   answers over MCP;
//! - equality with the terminal's own tables, for as long as `src/tui` still has them: the
//!   rows of `default_keymap` are read from `src/tui/keymap.rs` as text, statement by
//!   statement, and compared with what `describe` returns, row for row and field for
//!   field; the themes, the dialog choices, the eval columns and the moved form and view
//!   code are compared the same way. When the terminal's test suite has written its own
//!   dump of these tables (`tui_tables_dump`), `describe` is compared with that too;
//! - the docs: the tables of `docs/tui.md` and `docs/tui-lab.md` that list menus, keys and
//!   groups hold nothing `describe` does not return.
//!
//! Hermetic: every door opens `tests/fixtures/root_tiny` on built-in settings; files are
//! written only under each door's temporary directory; and no door asks the machine how
//! much memory it has free (`pinned_in_process`, `pinned_mcp`), so a busy machine cannot
//! make a test fail.

mod common;

use common::doors::{self, as_read, settle, Door, InProcess, Mcp, Outcome, Through};
use common::rows;
use serde_json::{json, Map, Value};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use tachibana::ops::{self, form, view, Ctx, OpKind};
use tachibana::resources::{FixedProbe, Governor};
use tachibana::{bus, settings, themes, ui};

const TEXT_A: &str = rows::TEXT_A;
const TEXT_B: &str = rows::TEXT_B;

/// The door of the user's own front end, as `InProcess::open` opens it (the fixture root
/// named on the command line, built-in settings, origin `tui`), on a machine of its own:
/// 64 GiB of which 32 are free, whatever this one has.
fn pinned_in_process(tag: &str) -> InProcess {
    const GIB: u64 = 1 << 30;
    let governor = Governor::from_env_lookup(Arc::new(FixedProbe::machine(64 * GIB, 32 * GIB, 8)), &|_| None);
    let ctx = Ctx::open_with(rows::root(), governor).expect("the fixture root opens");
    let mut st = settings::Settings::builtin();
    st.capture_env(&|_| None);
    st.outrank(settings::key::MODELS_ROOT, json!(rows::root().to_str().unwrap()), settings::Source::CommandLine);
    ctx.set_settings(st);
    InProcess::on(ctx, bus::Caller::tui(doors::IN_PROCESS_CLIENT), doors::door_dir("in-process", tag))
}

/// The spawned MCP server, as `Mcp::open` starts it, with the memory guard switched off by
/// its documented override: the binary has only the real machine to ask.
fn pinned_mcp(tag: &str) -> Mcp {
    Mcp::start(tag, &[], &[("TACHIBANA_MEM_GUARD", "off")])
}

/// `door_tests!` on those two doors: `name::in_process`, `name::mcp`, and `name::web` once
/// the web door is there.
macro_rules! pinned_door_tests {
    ($($name:ident => $body:path),* $(,)?) => {
        $(
            mod $name {
                #[allow(unused_imports)]
                use super::*;
                #[test]
                fn in_process() {
                    let mut door = pinned_in_process(stringify!($name));
                    $body(&mut door);
                }
                #[test]
                fn mcp() {
                    let mut door = pinned_mcp(stringify!($name));
                    $body(&mut door);
                }
                $crate::web_door_test!($name, $body);
            }
        )*
    };
}

/// A file of the crate as text; `None` when it is not there (any more).
fn source(rel: &str) -> Option<String> {
    std::fs::read_to_string(format!("{}/{rel}", env!("CARGO_MANIFEST_DIR"))).ok()
}

fn skip_moved(what: &str) {
    println!("SKIP(moved): {what}: src/tui no longer has its own copy, so there is nothing to compare with");
}

fn describe(d: &mut dyn Door, what: &[&str], op: Option<&str>) -> Value {
    let mut a = json!({"what": what});
    if let Some(op) = op {
        a["op"] = json!(op);
    }
    d.call("describe", a).ok("describe")
}

fn strs(v: &Value) -> Vec<String> {
    v.as_array().map(|a| a.iter().filter_map(|x| x.as_str().map(String::from)).collect()).unwrap_or_default()
}

// ---- describe ------------------------------------------------------------------------------------

/// `describe` returns every table, each under its own key, and only what was asked for.
fn describe_returns_every_table(d: &mut dyn Door) {
    let all = describe(d, &ops::front_ops::WHAT, Some("eval"));
    for w in ops::front_ops::WHAT {
        assert!(!all[w].is_null(), "{}: no {w}", d.name());
    }
    assert_eq!((all["schema"].as_str(), all["tool"]["name"].as_str()), (Some("lain-eval/describe/v1"), Some("tachibana")));
    let one = describe(d, &["groups"], None);
    assert_eq!(one["groups"], json!(ui::GROUPS));
    assert!(ops::front_ops::WHAT.iter().filter(|w| **w != "groups").all(|w| one.get(*w).is_none()), "only what was asked for");

    // actions: the table, row for row
    let actions = all["actions"].as_array().unwrap();
    assert_eq!(actions.len(), ui::ACTIONS.len());
    for (a, row) in actions.iter().zip(ui::ACTIONS) {
        assert_eq!(a, &as_read(&row.to_json()));
    }
    let of = |id: &str| actions.iter().filter(|a| a["id"] == id).cloned().collect::<Vec<_>>();
    let temp = &of("sampling.temperature")[0];
    assert_eq!((&temp["label"], &temp["menu"], &temp["shown"], &temp["keys"], &temp["back"], &temp["ctl"], &temp["strip"], &temp["setting"], &temp["value"]), (&json!("Temperature"), &json!("Sampling"), &json!("t T"), &json!(["t"]), &json!(["T"]), &json!("stepper"), &json!("temp"), &json!("sampling.temperature"), &json!("setting")));
    assert_eq!(temp["effect"], json!({"kind": "setting", "key": "sampling.temperature", "scope": "session"}));
    assert_eq!(of("sampling.max").iter().map(|a| (a["label"].as_str().unwrap().to_string(), strs(&a["views"]))).collect::<Vec<_>>(), [("Max new tokens".to_string(), vec!["playground".to_string(), "arena".into()]), ("Reply cap".to_string(), vec!["chat".to_string()])]);
    assert_eq!(of("tools.memory_guard")[0]["effect"], json!({"kind": "cycle", "op": "resources_policy", "arguments": {"scope": "process"}, "arg": "policy", "values": ["clear", "off", "enforce"]}));
    assert_eq!(of("model.info")[0]["effect"], json!({"kind": "lab", "op": "model_info", "fill": ["model"]}));
    assert_eq!(of("model.config")[0]["effect"], json!({"kind": "op", "op": "model_info", "arguments": {"model": "$model", "weights": false}}));
    assert_eq!(of("output.clear")[0]["web"], json!({"other": ["Alt-L"]}));
    assert_eq!(of("help.quit")[0]["web"], json!({"none": true, "label": "Stop the server", "tip": "Stops what is running and stops the server. The page then has nothing to talk to."}), "no key in a browser, and the row's own words there");
    assert_eq!(of("run").len(), 6, "one run row per view");

    // views
    let views = all["views"].as_array().unwrap();
    assert_eq!(views.iter().map(|v| (v["id"].as_str().unwrap(), v["key"].as_str().unwrap(), v["run_label"].as_str().unwrap())).collect::<Vec<_>>(), [("playground", "1", "Run"), ("arena", "2", "Run all"), ("chat", "3", "Send"), ("eval", "4", "Run eval"), ("lab", "5", "Run op"), ("settings", "6", "Run")]);
    assert_eq!(views[2]["panes"], json!([{"id": "prompt", "name": "message", "text": true}, {"id": "normal", "name": "transcript", "text": false}, {"id": "side", "name": "State panel", "text": false}, {"id": "strip", "name": "strip", "text": false}]));
    assert_eq!((&views[1]["menus"], &views[1]["run_label_two"], &views[4]["strip_note"]), (&json!(["Model", "Sampling", "View", "Arena", "Flags", "Tools", "Help"]), &json!("Run both"), &json!("nothing is written unless a path is given")));

    // ops and groups: the registry, and with `op` that op's schema as its door shows it
    let listed = all["ops"].as_array().unwrap();
    assert_eq!(listed.len(), ops::OPS.len());
    for (row, op) in listed.iter().zip(ops::OPS) {
        assert_eq!((row["name"].as_str(), row["kind"].as_str(), row["group"].as_u64(), row["summary"].as_str()), (Some(op.name), Some(if op.kind == OpKind::Job { "job" } else { "sync" }), Some(ui::group_of(op.name) as u64), Some(op.summary)));
        assert_eq!(row.get("schema").is_some(), op.name == "eval", "{}", op.name);
    }
    let eval = listed.iter().find(|o| o["name"] == "eval").unwrap();
    assert_eq!(eval["schema"], as_read(&bus::call_schema(ops::find_op("eval").unwrap())));
    assert!(eval["schema"]["properties"]["wait_ms"].is_object(), "a job op is shown with the door's wait_ms");
    assert_eq!(all["groups"].as_array().unwrap().len(), 22);

    // the form of the op that was named
    assert_eq!((all["form"]["op"].as_str(), all["form"]["fields"]["kind"].as_str()), (Some("eval"), Some("object")));
    assert_eq!(all["form"]["fields"], as_read(&form::fields(ops::find_op("eval").unwrap()).unwrap()));

    // themes: the eighteen, as tools/themes.json has them
    let file: Value = serde_json::from_str(&source("tools/themes.json").expect("tools/themes.json")).unwrap();
    assert_eq!((&all["themes"]["themes"], &all["themes"]["roles"], all["themes"]["default"].as_str()), (&file["themes"], &file["roles"], Some("tokyo-night")));
    assert_eq!(all["themes"]["themes"].as_array().unwrap().len(), 18);
    assert_eq!(json!(settings::def(settings::key::THEME).unwrap().default_value()), all["themes"]["default"]);

    // tokens: the specials of the tokenizer, the moods, the colour steps
    let tok = &all["tokens"];
    assert_eq!((tok["specials"].as_array().unwrap().len(), tok["moods"].as_array().unwrap().len(), &tok["heat"]), (32, 26, &json!([-0.7, -2.3, -4.6])));
    assert_eq!((&tok["specials"][0]["id"], &tok["space"], &tok["newline"], &tok["tab"], &tok["empty"]), (&json!(0), &json!("·"), &json!("¶"), &json!("→"), &json!("∅")));
    let pieces = d.call("tokenize", json!({"ids": (0..32).collect::<Vec<u32>>()})).ok("tokenize");
    assert_eq!(tok["specials"].as_array().unwrap().iter().map(|s| s["text"].clone()).collect::<Vec<_>>(), pieces["pieces"].as_array().unwrap().clone());
    assert!(strs(&tok["specials"].as_array().unwrap().iter().map(|s| s["text"].clone()).collect::<Vec<_>>().into()).contains(&"<|lain|>".to_string()));

    // columns and dialogs
    assert_eq!(strs(&all["columns"]["eval"].as_array().unwrap().iter().map(|c| c["label"].clone()).collect::<Vec<_>>().into()), ["model", "variant", "CE", "val CE", "PPL", "ReLU² %", "N64 tok/s", "RDRAM MB", "Mac tok/s"]);
    assert_eq!((all["columns"]["arena_pair"].as_array().unwrap().len(), all["columns"]["arena_summary"].as_array().unwrap().len()), (5, 10));
    let guard = &all["dialogs"]["memory_guard"];
    for set in ["arena", "lab", "rerun", "chat_cap"] {
        assert_eq!(strs(&guard[set].as_array().unwrap().iter().map(|c| c["key"].clone()).collect::<Vec<_>>().into()), ["1", "2", "3", "Esc"], "{set}");
    }
    assert_eq!((&guard["arena"][1]["label"], &guard["arena"][1]["scope"], &guard["lab"][1]["scope"], guard["rerun"][1].get("scope")), (&json!("Run anyway (this session: until you leave the arena)"), &json!("arena"), &json!("lab"), None));

    // about
    let about = &all["about"];
    assert_eq!((about["name"].as_str(), about["version"].as_str(), about["operations"].as_u64(), about["root"].as_str()), (Some("tachibana"), Some(ops::TOOL_VERSION), Some(ops::OPS.len() as u64), Some(rows::root().to_str().unwrap())));
    assert_eq!((about["root_source"].as_str(), about["strict_root"].as_bool()), (Some("command line"), Some(common::root_required())));

    // what it refuses, before anything is done
    for (bad, says) in [
        (json!({}), "what"),
        (json!({"what": []}), "at least one"),
        (json!({"what": ["actions", "nothing"]}), "\"nothing\" is not one of"),
        (json!({"what": ["form"]}), "op is required with form"),
        (json!({"what": ["ops"], "op": "no_such_op"}), "unknown operation"),
        (json!({"what": ["ops"], "extra": 1}), "extra"),
        (json!({"what": "actions"}), "expected a sequence"),
    ] {
        assert!(matches!(d.call("describe", bad.clone()), Outcome::BadArgs(m) if m.contains(says)), "{}: {bad} should be refused naming {says:?}", d.name());
    }
}

// ---- forms ---------------------------------------------------------------------------------------

/// What a front end sends for a field of the tree `describe` returned, filled in with a
/// valid sample: by the one rule (a field is sent when it is set or required), from the
/// tree alone. `all`: every field is filled; else only what is required.
fn sample(node: &Value, all: bool, model: &str, dir: &str) -> Option<Value> {
    if !(node["required"] == true || all) {
        return None;
    }
    let bound = |k: &str| node.get(k).and_then(|x| x.as_f64());
    let filled = |nodes: &Value| -> Value { Value::Object(nodes.as_array().into_iter().flatten().filter_map(|c| sample(c, all, model, dir).map(|v| (c["key"].as_str().unwrap().to_string(), v))).collect::<Map<String, Value>>()) };
    // (a list that starts with its default's items has each of them filled in; an empty one gets one)
    let items = node["default"].as_array().map(|a| a.len()).unwrap_or(0).max(1);
    let each_item = |item: Option<Value>| -> Value { Value::Array(item.into_iter().cycle().take(items).collect()) };
    Some(match node["kind"].as_str().expect("a field has a kind") {
        // (a union starts as its first alternative: its tag is the first choice)
        "object" | "union" => filled(&node["children"]),
        "array" | "numbers" | "sum" => each_item(sample(&node["item"], all, model, dir)),
        "choices" => each_item(Some(node["choices"][0].clone())),
        "str" => json!("x"),
        "path" => json!(dir),
        "model" => json!(model),
        "models" => json!([model]),
        "int" => json!(bound("minimum").unwrap_or(1.0).max(1.0).min(bound("maximum").unwrap_or(f64::MAX)) as i64),
        "num" => {
            // (a whole number is sent as one, as a form that was typed into sends it)
            let x = 0.5f64.max(bound("minimum").unwrap_or(0.5)).min(bound("maximum").unwrap_or(0.5).max(bound("minimum").unwrap_or(0.5)));
            if x.fract() == 0.0 {
                json!(x as i64)
            } else {
                json!(x)
            }
        }
        "bool" => json!(true),
        "enum" => node["choices"][0].clone(),
        "raw" => {
            let t = strs(&node["types"]);
            let has = |x: &str| t.iter().any(|y| y == x);
            if has("object") || t.is_empty() {
                json!({})
            } else if has("array") {
                json!([])
            } else if has("string") {
                json!("x")
            } else if has("boolean") {
                json!(true)
            } else {
                json!(1)
            }
        }
        other => panic!("{}: a field of kind {other:?}", node["key"]),
    })
}

/// The same sample put into the library's own form, field by field.
fn fill(n: &mut form::Node, all: bool, model: &str, dir: &str) {
    use form::Kind;
    if !(n.required || all) {
        return;
    }
    let bound = |k: &str| n.schema.get(k).and_then(|x| x.as_f64());
    match n.kind {
        Kind::Object => n.children.iter_mut().for_each(|c| fill(c, all, model, dir)),
        Kind::Array => {
            if n.children.is_empty() {
                n.add_item();
            }
            n.children.iter_mut().for_each(|c| fill(c, all, model, dir));
        }
        Kind::Str => n.text = "x".into(),
        Kind::Path => n.text = dir.into(),
        Kind::Model => n.text = model.into(),
        Kind::Models => n.picks = vec![model.to_string()],
        Kind::Int => n.text = format!("{}", bound("minimum").unwrap_or(1.0).max(1.0).min(bound("maximum").unwrap_or(f64::MAX)) as i64),
        Kind::Num => n.text = format!("{}", 0.5f64.max(bound("minimum").unwrap_or(0.5)).min(bound("maximum").unwrap_or(0.5).max(bound("minimum").unwrap_or(0.5)))),
        Kind::Bool => n.flag = true,
        Kind::Enum => n.sel = 0,
        Kind::Raw => {
            let t = form::type_names(&n.schema);
            let has = |x: &str| t.iter().any(|y| y == x);
            n.text = if has("object") || t.is_empty() { "{}" } else if has("array") { "[]" } else if has("string") { "x" } else if has("boolean") { "true" } else { "1" }.into();
        }
    }
    n.set = true;
}

/// Takes out of what the library's form sends the lists that are there only because their
/// schema has a default: the fields of `node` that are lists with a default that is not
/// empty, where the arguments built from the tree alone do not have them.
fn without_untouched_defaults(sent: &mut Value, args: &Value, node: &Value) {
    match node["kind"].as_str() {
        Some("object" | "union") => {
            for c in node["children"].as_array().into_iter().flatten() {
                let k = c["key"].as_str().unwrap();
                let defaulted = c.get("item").is_some() && c["default"].as_array().map(|a| !a.is_empty()).unwrap_or(false);
                if defaulted && args.get(k).is_none() {
                    if let Some(o) = sent.as_object_mut() {
                        o.remove(k);
                    }
                } else if let (Some(s), Some(a)) = (sent.get_mut(k), args.get(k)) {
                    without_untouched_defaults(s, a, c);
                }
            }
        }
        Some("array" | "sum") => {
            for (s, a) in sent.as_array_mut().into_iter().flatten().zip(args.as_array().into_iter().flatten()) {
                without_untouched_defaults(s, a, &node["item"]);
            }
        }
        _ => {}
    }
}

/// For every op of the registry: the form `describe` returns yields arguments the op's
/// schema accepts, from the tree alone; the library's own form yields the same; and they
/// come back unchanged through a saved file (`form_save`, `form_load`).
fn forms_round_trip_for_every_op(d: &mut dyn Door) {
    const KINDS: [&str; 15] = ["str", "int", "num", "bool", "enum", "model", "models", "path", "numbers", "choices", "sum", "array", "object", "union", "raw"];
    let dir = d.dir().join("forms");
    let (model, sample_dir) = ("tiny-dense", d.dir().to_str().unwrap().to_string());
    let mut seen: Vec<String> = Vec::new();
    let mut n = 0;
    for op in ops::OPS {
        n += 1;
        let schema = bus::call_schema(op);
        let described = describe(d, &["form"], Some(op.name));
        assert_eq!(described["form"]["op"], op.name);
        let tree = &described["form"]["fields"];
        // every field says what a front end needs of it, in the kinds there are
        fn walk(node: &Value, op: &str, kinds: &[&str], seen: &mut Vec<String>) {
            let kind = node["kind"].as_str().unwrap_or_else(|| panic!("{op}: {node}"));
            assert!(kinds.contains(&kind), "{op}.{}: kind {kind}", node["key"]);
            assert!(node["key"].is_string() && node["tag"].is_string() && node["required"].is_boolean() && node["description"].is_string() && node["open"].is_boolean(), "{op}: {node}");
            if !seen.iter().any(|k| k == kind) {
                seen.push(kind.to_string());
            }
            match kind {
                "enum" | "choices" => assert!(node["choices"].as_array().map(|c| !c.is_empty()).unwrap_or(false), "{op}.{}", node["key"]),
                "union" => assert!(node["tag_key"].is_string() && node["alternatives"].as_array().map(|a| a.len() >= 2).unwrap_or(false), "{op}.{}", node["key"]),
                _ => {}
            }
            assert_eq!(node.get("item").is_some(), matches!(kind, "array" | "numbers" | "choices" | "sum"), "{op}.{}: a list has the field of an item", node["key"]);
            for c in node["children"].as_array().into_iter().flatten().chain(node.get("item")) {
                walk(c, op, kinds, seen);
            }
            for alt in node["alternatives"].as_array().into_iter().flatten() {
                for c in alt["children"].as_array().expect("an alternative has its fields") {
                    walk(c, op, kinds, seen);
                }
            }
        }
        walk(tree, op.name, &KINDS, &mut seen);
        for all in [false, true] {
            let what = format!("{} through {} (all fields: {all})", op.name, d.name());
            let args = sample(tree, all, model, &sample_dir).unwrap_or_else(|| json!({}));
            form::validate(&schema, &args, op.name).unwrap_or_else(|e| panic!("{what}: {e}\n{args}"));
            // the library's own form, filled the same way, sends the same
            let mut own = form::Form::new(op.name, &schema);
            fill(&mut own.root, all, model, &sample_dir);
            let own_sent = own.arguments().unwrap_or_else(|e| panic!("{what}: {e}"));
            let mut sent = own_sent.clone();
            form::validate(&schema, &sent, op.name).unwrap_or_else(|e| panic!("{what}: {e}\n{sent}"));
            // (the one difference: a list whose schema gives it a default that is not empty is
            // sent by the form whether it was touched or not, its items being required of it;
            // the tree says so as `default`)
            without_untouched_defaults(&mut sent, &args, tree);
            assert_eq!(sent, args, "{what}: the tree as data and the form disagree");
            // through a saved file and back: the same arguments, for the same op
            let path = dir.join(format!("{}-{all}.json", op.name)).to_str().unwrap().to_string();
            let saved = d.call("form_save", json!({"op": op.name, "arguments": args, "path": path})).ok(&what);
            assert_eq!((saved["path"].as_str(), saved["bytes"].as_u64()), (Some(path.as_str()), Some(std::fs::metadata(&path).unwrap().len())));
            let file: Value = serde_json::from_str(&std::fs::read_to_string(&path).unwrap()).unwrap();
            assert_eq!(file, as_read(&form::file(op.name, &args)), "{what}: the file is {{schema, op, arguments}}");
            let loaded = d.call("form_load", json!({"path": path})).ok(&what);
            assert_eq!((loaded["op"].as_str(), &loaded["arguments"]), (Some(op.name), &as_read(&args)), "{what}");
            let mut again = form::Form::new(op.name, &schema);
            again.load(&loaded["arguments"]);
            assert_eq!(as_read(&again.arguments().unwrap()), as_read(&own_sent), "{what}: does not round-trip");
        }
    }
    assert_eq!(n, ops::OPS.len());
    // the registry exercises every kind of field but one: no op takes a bare list of fixed
    // choices today (the unit tests of ops::form build one)
    for k in KINDS.iter().filter(|k| **k != "choices") {
        assert!(seen.iter().any(|s| s == k), "{}: no op has a field of kind {k} (seen: {seen:?})", d.name());
    }
}

/// Form files: what `form_save` and `form_load` refuse, and what they read that the op did
/// not write.
fn form_files_are_read_and_refused(d: &mut dyn Door) {
    let dir = d.dir().to_path_buf();
    let p = |name: &str| dir.join(name).to_str().unwrap().to_string();
    // a bare argument object is arguments without an op; a file of the older shape reads too
    std::fs::write(p("bare.json"), r#"{"model": "tiny-dense", "prompt": "x"}"#).unwrap();
    let bare = d.call("form_load", json!({"path": p("bare.json")})).ok("bare");
    assert_eq!((&bare["op"], &bare["arguments"], bare["path"].as_str()), (&Value::Null, &json!({"model": "tiny-dense", "prompt": "x"}), Some(p("bare.json").as_str())));
    std::fs::write(p("plain.json"), r#"{"op": "score", "arguments": {"text": "t"}}"#).unwrap();
    assert_eq!(d.call("form_load", json!({"path": p("plain.json")})).ok("plain")["op"], "score");
    // an incomplete form is saved as it is: saving checks nothing but the op's name
    let partial = d.call("form_save", json!({"op": "generate", "arguments": {}, "path": p("deep/er/partial.json")})).ok("partial");
    assert!(Path::new(partial["path"].as_str().unwrap()).is_file(), "the directories are made");
    std::fs::write(p("other.json"), r#"{"schema": "lain-eval/lab-form/v1", "op": "no_such_op", "arguments": {}}"#).unwrap();
    std::fs::write(p("broken.json"), "{ not json").unwrap();
    std::fs::write(p("list.json"), "[1, 2]").unwrap();
    for (op, bad, says) in [
        ("form_load", json!({"path": p("other.json")}), "not an operation of this build"),
        ("form_load", json!({"path": p("broken.json")}), "not JSON"),
        ("form_load", json!({"path": p("list.json")}), "not a form file"),
        ("form_load", json!({"path": p("missing.json")}), "reading"),
        ("form_load", json!({"path": " "}), "path is empty"),
        ("form_load", json!({}), "path"),
        ("form_save", json!({"op": "no_such_op", "arguments": {}, "path": p("x.json")}), "unknown operation"),
        ("form_save", json!({"op": "generate", "arguments": [1], "path": p("x.json")}), "arguments must be an object"),
        ("form_save", json!({"op": "generate", "arguments": {}, "path": ""}), "path is empty"),
        ("form_save", json!({"op": "generate", "arguments": {}}), "path"),
    ] {
        assert!(matches!(d.call(op, bad.clone()), Outcome::BadArgs(m) if m.contains(says)), "{}: {op} {bad} should be refused naming {says:?}", d.name());
    }
    assert!(!Path::new(&p("x.json")).exists(), "a refused save writes nothing");
}

/// A form is never written over the settings file a run protects, under any spelling of
/// its path, whoever asks; the file stays as it was.
#[test]
fn a_form_is_never_saved_over_the_settings_file() {
    let own = pinned_in_process("form-settings");
    let file = own.dir().join("config/settings.json");
    std::fs::create_dir_all(file.parent().unwrap()).unwrap();
    std::fs::write(&file, "{\"keep\": true}\n").unwrap();
    own.ctx.protect_settings_file(Some(file.clone()));
    let spellings = [file.to_str().unwrap().to_string(), own.dir().join("config/../config/./settings.json").to_str().unwrap().to_string()];
    let mut headless = InProcess::on(own.ctx.clone(), bus::Caller::mcp(), doors::door_dir("in-process", "form-settings-mcp"));
    let mut own = own;
    for path in &spellings {
        for door in [&mut own as &mut dyn Door, &mut headless] {
            let out = door.call("form_save", json!({"op": "generate", "arguments": {"prompt": "x"}, "path": path}));
            assert!(matches!(&out, Outcome::BadArgs(m) if m.contains("refused") && m.contains("settings file")), "{} saving to {path}: {out:?}", door.origin());
        }
    }
    assert_eq!(std::fs::read_to_string(&file).unwrap(), "{\"keep\": true}\n", "the settings file is as it was");
    // beside it, a form is saved as anywhere
    let beside = own.dir().join("config/form.json").to_str().unwrap().to_string();
    assert_eq!(own.call("form_save", json!({"op": "generate", "arguments": {}, "path": beside})).ok("beside")["path"].as_str(), Some(beside.as_str()));
}

// ---- result views --------------------------------------------------------------------------------

/// What every view has, whatever it shows.
fn check_view(v: &Value, what: &str) {
    assert_eq!(v["schema"], "lain-eval/result_view/v1", "{what}");
    assert!(v["result_schema"].is_string() && v["title"].is_string(), "{what}: {v}");
    let s = &v["summary"];
    assert!(s["fields"].is_array() && s["folded"].is_array(), "{what}: a summary always");
    assert!(!s["fields"].as_array().unwrap().is_empty() || !s["folded"].as_array().unwrap().is_empty() || s["text"].is_string(), "{what}: the summary says something");
    for f in s["fields"].as_array().unwrap() {
        assert!(f["key"].is_string() && f["display"].is_string() && f["path"].is_string() && f.get("value").is_some() && f["group"].as_u64().map(|g| g <= 1).unwrap_or(false), "{what}: {f}");
    }
    for f in s["folded"].as_array().unwrap() {
        assert!(f["key"].is_string() && matches!(f["kind"].as_str(), Some("object" | "array")) && f["count"].is_u64() && f["display"].is_string(), "{what}: {f}");
    }
    let sections = v["sections"].as_array().unwrap_or_else(|| panic!("{what}: sections"));
    for sec in sections {
        let kind = sec["kind"].as_str().unwrap_or_else(|| panic!("{what}: {sec}"));
        assert!(view::SECTION_KINDS.contains(&kind), "{what}: a section of kind {kind}");
        assert!(sec["title"].is_string() && sec["header"].is_array() && sec["footer"].is_array(), "{what}: {kind}");
        let has = |keys: &[&str]| keys.iter().all(|k| !sec[*k].is_null());
        let whole = match kind {
            "heatmap" => has(&["rows", "cols", "cells", "scale"]) && sec["cells"].as_array().unwrap().len() == sec["rows"].as_array().unwrap().len() && sec["cells"].as_array().unwrap().iter().all(|r| r.as_array().unwrap().len() == sec["cols"].as_array().unwrap().len()),
            "bars" => has(&["items", "min", "max"]) && sec["items"].as_array().unwrap().iter().all(|b| b["label"].is_string() && b["value"].is_number() && b["display"].is_string() && themes::Role::from_name(b["tone"].as_str().unwrap_or("")).is_some()),
            "table" => has(&["columns", "rows", "text"]) && sec["rows"].as_array().unwrap().len() == sec["text"].as_array().unwrap().len() && sec["rows"].as_array().unwrap().iter().all(|r| r.as_array().unwrap().len() == sec["columns"].as_array().unwrap().len()),
            "scatter" => has(&["points", "by", "groups", "mode", "roles"]) && sec["groups"].as_array().unwrap().len() == sec["by"].as_array().unwrap().len(),
            "text_pair" => has(&["a", "b", "common"]) && sec["a"]["text"].is_string() && sec["b"]["tokens"].is_array(),
            "tokens" => has(&["rows", "tokens"]),
            _ => has(&["lines"]),
        };
        assert!(whole, "{what}: the {kind} section {} is not whole: {sec}", sec["title"]);
        for line in sec["header"].as_array().unwrap().iter().chain(sec["footer"].as_array().unwrap()) {
            for word in line.as_array().unwrap_or_else(|| panic!("{what}: a line is a list of words")) {
                assert!(word["text"].is_string() && themes::Role::from_name(word["role"].as_str().unwrap_or("")).is_some(), "{what}: {word}");
            }
        }
    }
    for a in v["actions"].as_array().unwrap_or_else(|| panic!("{what}: actions")) {
        assert!(a["id"].is_string() && a["label"].is_string() && a["arguments"].is_object(), "{what}: {a}");
        assert!(ops::find_op(a["op"].as_str().unwrap_or("")).is_some(), "{what}: {a}");
        assert!((a["section"].as_u64().unwrap() as usize) < sections.len(), "{what}: {a}");
    }
}

/// Equal, but for a number that went through text once more (reading a number back may
/// land one unit in the last place away).
fn same_but_for_the_last_place(a: &Value, b: &Value) -> bool {
    match (a, b) {
        (Value::Number(x), Value::Number(y)) => x == y || matches!((x.as_f64(), y.as_f64()), (Some(p), Some(q)) if (p - q).abs() <= 4.0 * f64::EPSILON * p.abs().max(q.abs())),
        (Value::Array(x), Value::Array(y)) => x.len() == y.len() && x.iter().zip(y).all(|(p, q)| same_but_for_the_last_place(p, q)),
        (Value::Object(x), Value::Object(y)) => x.len() == y.len() && x.iter().all(|(k, p)| y.get(k).map(|q| same_but_for_the_last_place(p, q)).unwrap_or(false)),
        _ => a == b,
    }
}

fn kinds_of(v: &Value) -> Vec<String> {
    v["sections"].as_array().unwrap().iter().map(|s| s["kind"].as_str().unwrap().to_string()).collect()
}

fn section<'a>(v: &'a Value, title: &str) -> &'a Value {
    v["sections"].as_array().unwrap().iter().find(|s| s["title"].as_str().map(|t| t.starts_with(title)).unwrap_or(false)).unwrap_or_else(|| panic!("no section {title:?} among {:?}", v["sections"].as_array().unwrap().iter().map(|s| s["title"].clone()).collect::<Vec<_>>()))
}

fn words(lines: &Value) -> String {
    lines.as_array().into_iter().flatten().map(|l| l.as_array().into_iter().flatten().filter_map(|w| w["text"].as_str()).collect::<String>()).collect::<Vec<_>>().join("\n")
}

/// `result_view` over a result of every op of the registry (the known-good rows, run
/// through this door): a summary always, sections a front end can draw, the result itself.
/// Then one real report per schema an adapter claims, each made by the op itself: the
/// kinds of section the adapter names, and what each offers from there.
fn every_result_has_a_view(d: &mut dyn Door) {
    let dir = d.dir().to_path_buf();
    let table = rows::good_arguments(&mut Through(d), &dir);
    let (mut viewed, mut skipped) = (0, Vec::new());
    for row in &table {
        let def = ops::find_op(row.op).unwrap();
        let out = settle(d, row.op, row.args.clone());
        if out.is_pending() {
            common::skip_pending(format!("{} has no body yet: no result to view", row.op));
            skipped.push(row.op);
            continue;
        }
        if rows::BY_PERMISSION.contains(&row.op) && !out.is_ok() {
            skipped.push(row.op);
            continue;
        }
        let what = format!("{} through {}", row.op, d.name());
        let mut result = out.ok(&what);
        if def.kind == OpKind::Job {
            result = result["result"].clone();
        }
        let v = d.call("result_view", json!({"result": result, "op": row.op, "arguments": row.args})).ok(&what);
        check_view(&v, &what);
        assert!(same_but_for_the_last_place(&v["result"], &result), "{what}: the result is handed back as it came");
        assert_eq!(v["op"].as_str(), Some(row.op), "{what}");
        viewed += 1;
    }
    assert_eq!(viewed + skipped.len(), table.len());
    println!("{}: {viewed} results viewed, of {} ops with a known-good row ({} ops in the registry)", d.name(), table.len(), ops::OPS.len());
    assert!(viewed >= 76, "{}: {viewed} results viewed", d.name());

    // ---- one report per schema an adapter claims
    use tachibana::latent::{direction, neighbors};
    use tachibana::steer::vector::{ApplySpec, FitSpec, Positions, SweepSpec};
    use tachibana::steer::{GenSpec, Quant};
    let path = |p: &str| dir.join(p).to_str().unwrap().to_string();
    let texts = [TEXT_A, TEXT_B, "People say the network is only a medium"];
    let ids = |d: &mut dyn Door, t: &str| -> Vec<u32> { d.call("tokenize", json!({"text": t, "bos": true})).ok("tokenize")["ids"].as_array().unwrap().iter().map(|x| x.as_u64().unwrap() as u32).collect() };
    let docs: Vec<Vec<u32>> = texts.iter().map(|t| ids(d, t)).collect();
    let mut fixtures: Vec<(String, Value, Value, &'static str)> = Vec::new();
    let mut run = |d: &mut dyn Door, op: &'static str, args: Value| -> Value {
        let what = format!("{op} through {}", d.name());
        let mut r = settle(d, op, args.clone()).ok(&what);
        if ops::find_op(op).unwrap().kind == OpKind::Job {
            assert_eq!(r["state"], "done", "{what}: {r}");
            r = r["result"].clone();
        }
        let (_, schema) = view::report_of(&r);
        fixtures.push((schema, r.clone(), args, op));
        r
    };
    run(d, "generate", json!({"model": "tiny-dense", "prompt": "the wired is", "max_tokens": 6, "seed": 3, "per_token": true}));
    run(d, "score", json!({"model": "tiny-dense", "text": TEXT_A, "per_token": true}));
    run(d, "compare", json!({"a": {"model": "tiny-dense"}, "b": {"model": "tiny-moe"}, "prompt": "the wired is", "max_tokens": 6, "seed": 3, "per_token": true}));
    run(d, "trace_lens", json!({"model": "tiny-dense", "text": TEXT_A}));
    run(d, "trace_dla", json!({"model": "tiny-dense", "text": TEXT_A}));
    run(d, "trace_attn", json!({"model": "tiny-dense", "text": TEXT_A}));
    run(d, "trace_flow", json!({"model": "tiny-dense", "text": TEXT_A, "spec": {"lens_top_k": 2, "top_neurons": 4, "neuron_bins": 8, "embed_cloud": 8}}));
    let (clean, mut corrupt) = (docs[0].clone(), docs[0].clone());
    let last = corrupt.len() - 2;
    corrupt[last] = corrupt[last] % 200 + 20;
    run(d, "trace_patch", json!({"model": "tiny-dense", "spec": {"clean": clean, "corrupt": corrupt, "metric": {"kind": "target_logprob", "token": clean[clean.len() - 1]}, "threads": 2, "top": 5}}));
    run(d, "precision_matrix", json!({"models": ["tiny-dense"], "spec": {"threads": 2}}));
    run(d, "precision_whatif", json!({"models": ["tiny-dense"], "spec": {"threads": 2, "roles": null}}));
    run(d, "precision_kv", json!({"models": ["tiny-dense"], "spec": {"threads": 2}}));
    run(d, "precision_report", json!({"models": ["tiny-dense"], "spec": {"matrix": {"threads": 2}, "whatif": null, "kv": {"threads": 2}}}));
    let found = run(d, "neuron_find", json!({"model": "tiny-dense", "texts": texts}));
    let top = found["report"]["units"][0].clone();
    run(d, "neuron_edit", json!({"model": "tiny-dense", "doc_texts": texts, "prompt_texts": [TEXT_A], "spec": {"interventions": [{"kind": "ablate", "layer": top["layer"], "indices": [top["index"]]}], "targets": [20], "generate": {"max_tokens": 8}}}));
    let gen = GenSpec { max_tokens: 8, ..GenSpec::default() };
    let mut fit = serde_json::to_value(FitSpec { site: "resid_post.0".into(), quant: Quant::Fp32, positions: Positions::Last, top_k: None, model_sha256: None }).unwrap();
    fit.as_object_mut().unwrap().remove("model_sha256");
    let vpath = path("vector.json");
    run(d, "steer_fit", json!({"model": "tiny-dense", "pos_texts": [texts[0], texts[2]], "neg_texts": [texts[1]], "spec": fit, "out_path": vpath}));
    run(d, "steer_apply", json!({"model": "tiny-dense", "vector_path": vpath, "spec": ApplySpec { scale: 4.0, norm_matched: true, quants: Quant::BOTH.to_vec(), prompts: vec![docs[0].clone()], include_prompt: false, generate: gen.clone(), top_k: None }}));
    run(d, "steer_sweep", json!({"model": "tiny-dense", "vector_path": vpath, "spec": SweepSpec { scales: vec![-2.0, 0.0, 2.0], norm_matched: true, quants: Quant::BOTH.to_vec(), prompts: vec![docs[0].clone()], targets: vec![40, 41], pos_docs: vec![docs[0].clone(), docs[2].clone()], neg_docs: vec![docs[1].clone()], generate: gen, top_k: None }}));
    let store = path("view-store");
    run(d, "latent_capture", json!({"model": "tiny-dense", "texts": texts, "spec": {"sites": ["embed", "resid_post.0"], "positions": "all", "threads": 2, "covariance": true}, "out_dir": store}));
    run(d, "latent_stats", json!({"store": store}));
    run(d, "latent_project", json!({"store": store, "spec": {"site": "resid_post.0", "components": 2, "points": 8, "seed": 1}}));
    let ns = neighbors::NeighborSpec { space: neighbors::Space::Embedding { projected: false }, query: neighbors::Query::Token { token: 5 }, metric: neighbors::Metric::Cosine, k: 4, quant: tachibana::model::QuantPlan::FP32, exclude_query: true };
    run(d, "latent_neighbors", json!({"model": "tiny-dense", "spec": ns}));
    let ds = direction::DirectionSpec { space: neighbors::Space::Store { site: "resid_post.0".into() }, terms: vec![direction::Term::Row { row: 1, weight: 1.0 }, direction::Term::Mean { weight: -1.0 }], metric: neighbors::Metric::Cosine, k: 2, lens_top: 4, hist_bins: 4, quant: tachibana::model::QuantPlan::FP32, write_vector: None, label: None };
    run(d, "latent_direction", json!({"model": "tiny-dense", "store": store, "spec": ds}));

    let mut drawn: Vec<&str> = Vec::new();
    for (schema, claimed, _) in view::ADAPTERS {
        let (_, result, args, op) = fixtures.iter().find(|(s, ..)| s == schema).unwrap_or_else(|| panic!("no fixture report of {schema}"));
        let what = format!("{schema} through {}", d.name());
        let call = json!({"result": result, "op": op, "arguments": args});
        let v = d.call("result_view", call.clone()).ok(&what);
        check_view(&v, &what);
        assert_eq!(v["result_schema"], *schema, "{what}");
        let kinds = kinds_of(&v);
        for k in claimed.split(' ') {
            assert!(kinds.iter().any(|x| x == k), "{what} claims a {k} section and has {kinds:?}");
            if !drawn.contains(&k) {
                drawn.push(k);
            }
        }
        let first = &v["sections"][0];
        match *schema {
            "lain-eval/trace-lens/v1" => {
                assert!(first["cells"][2][3]["detail"][0].as_str().unwrap().starts_with("KL to the final layer"), "{what}");
                assert!(strs(&first["rows"]).contains(&"resid_post.0".to_string()) && first["cells"][0][0]["text"].is_string());
            }
            "lain-eval/trace-dla/v1" => assert!(words(&first["footer"]).contains("residual error") && !first["items"].as_array().unwrap().is_empty(), "{what}"),
            "lain-eval/trace-attn/v1" => {
                // a head opens as a query x key map of its own, after the map of heads
                assert_eq!(first["drill"], true, "{what}");
                let mut opened = call.clone();
                opened["drill"] = json!({"section": 0, "row": 0, "col": 0});
                let o = d.call("result_view", opened.clone()).ok(&what);
                check_view(&o, &what);
                assert_eq!((kinds_of(&o), o["sections"][1]["title"].as_str(), &o["sections"][1]["child"], &o["sections"][1]["row_bars"]), (vec!["heatmap".to_string(), "heatmap".into()], Some("L0 H0"), &json!(true), &json!(true)), "{what}");
                assert!(o["sections"][1]["rows"][0].as_str().unwrap().starts_with("0 "), "the rows of a head are the prompt's tokens: {}", o["sections"][1]["rows"]);
                opened["drill"] = json!({"section": 9, "row": 0, "col": 0});
                assert!(matches!(d.call("result_view", opened), Outcome::BadArgs(m) if m.contains("section 9")), "{what}");
            }
            "lain-eval/trace-patch/v1" => {
                // both prompts' token rows above the heatmap
                let head = words(&first["header"]);
                let rows: Vec<&str> = head.lines().filter(|l| l.contains("0:<|bos|>")).collect();
                assert!(rows.len() == 2 && rows[0].contains("clean") && rows[1].contains("corrupt") && first["scale"]["diverging"] == true, "{what}: {head}");
            }
            "lain-eval/precision-matrix/v1" | "lain-eval/precision/v1" => assert!(words(&first["header"]).contains("G-QAT") && words(&first["footer"]).contains("interaction"), "{what}"),
            "lain-eval/precision-whatif/v1" => {
                let col = first["sort"]["column"].as_u64().unwrap() as usize;
                assert_eq!((first["columns"][col]["key"].as_str(), &first["sort"]["descending"]), (Some("nats_per_saved_kib"), &json!(false)), "{what}");
            }
            "lain-eval/precision-kv/v1" => {
                let cols: Vec<String> = first["columns"].as_array().unwrap().iter().map(|c| c["label"].as_str().unwrap().to_string()).collect();
                assert!(first["title"].as_str().unwrap().starts_with("KV 2x2") && cols[0] == "corner" && cols.contains(&"ci hi".to_string()) && cols.iter().any(|c| c.starts_with("pos ")), "{what}: {cols:?}");
            }
            "lain-eval/steer-find/v1" => assert!(words(&first["detail"][0]).contains("top examples") && first["detail"][0][0].as_array().unwrap().iter().any(|w| w["level"].is_number()), "{what}"),
            "lain-eval/steer-edit/v1" => {
                let head = words(&first["header"]);
                assert!(head.contains("CE base") && head.contains("delta") && head.contains("target-logit shift") && words(&first["footer"]).contains("KL(base || edited)"), "{what}: {head}");
                // the generations side by side, split where they first differ
                let gen = &result["report"]["modes"][0]["generations"][0];
                let pair = v["sections"].as_array().unwrap().iter().find(|s| s["kind"] == "text_pair").unwrap();
                assert_eq!((pair["a"]["tokens"].as_array().unwrap().len(), pair["b"]["tokens"].as_array().unwrap().len(), pair["common"].as_u64()), (gen["base"].as_array().unwrap().len(), gen["edited"].as_array().unwrap().len(), gen["first_divergence"].as_u64().or(gen["common"].as_u64())), "{what}");
            }
            "lain-eval/steer-apply/v1" => assert_eq!(first["b"]["label"], "steered", "{what}"),
            "lain-eval/steer-sweep/v1" => {
                // one table per quant mode under a selector line of the scales, and every row in one
                assert_eq!(v["sections"].as_array().unwrap().iter().map(|s| s["title"].as_str().unwrap()).collect::<Vec<_>>(), ["FP32", "N64", "all rows"], "{what}");
                assert_eq!((&first["select"]["items"], &first["select"]["label"], &first["select"]["group"], v["sections"][2].get("select")), (&json!(["-2", "0", "2"]), &json!("scale"), &json!("quant"), None), "{what}");
                assert!(words(&first["detail"][0]).starts_with("sample  "), "{what}");
            }
            "lain-eval/latent-pca/v1" => {
                assert_eq!((first["points"].as_array().unwrap().len(), &first["mode"]), (8, &json!(0)), "{what}");
                // the action is a whole call: the next layer is offered; another site of the
                // store is drawn in by viewing the first result with the second over it
                let act = &v["actions"][0];
                assert_eq!((act["id"].as_str(), act["op"].as_str(), act["ask"].as_str(), &act["arguments"]["spec"]["site"], &act["sites"]), (Some("add_site"), Some("latent_project"), Some("spec.site"), &json!("resid_post.1"), &json!(["resid_post.0"])), "{what}");
                let mut more = act["arguments"].clone();
                more["spec"]["site"] = json!("embed");
                let second = d.call("latent_project", more).ok(&what);
                let mut both = call.clone();
                both["overlay"] = json!([second]);
                let o = d.call("result_view", both.clone()).ok(&what);
                check_view(&o, &what);
                assert_eq!((o["sections"][0]["points"].as_array().unwrap().len(), &o["sections"][0]["mode"], &o["actions"][0]["sites"], &o["sections"][0]["groups"][2]), (16, &json!(2), &json!(["resid_post.0", "embed"]), &json!(["L0 resid_post.0", "embed"])), "{what}");
                both["overlay"] = json!([result]);
                assert!(matches!(d.call("result_view", both), Outcome::BadArgs(m) if m.contains("in the plot already")), "{what}");
            }
            "lain-eval/latent-neighbors/v1" => {
                // a row queries again from itself, through the op, with the spec of this run
                let act = v["actions"].as_array().unwrap().iter().find(|a| a["id"] == "requery").expect("requery");
                let token = result["report"]["neighbors"][0]["token"].clone();
                assert_eq!((act["op"].as_str(), &act["rows"][0]["spec"]["query"], &act["rows"][0]["spec"]["token"], &act["rows"][0]["spec"]["k"]), (Some("latent_neighbors"), &json!("token"), &token, &json!(4)), "{what}");
                let again = d.call("latent_neighbors", act["rows"][0].clone()).ok(&what);
                assert_eq!(view::report_of(&again).1, "lain-eval/latent-neighbors/v1", "{what}");
                let term = v["actions"].as_array().unwrap().iter().find(|a| a["id"] == "add_term").expect("add_term");
                assert_eq!((term["op"].as_str(), &term["terms"][0], &term["arguments"]["model"]), (Some("latent_direction"), &json!({"term": "token", "token": token, "weight": 1.0}), &json!("tiny-dense")), "{what}");
            }
            "lain-eval/latent-direction/v1" => assert_eq!(v["sections"].as_array().unwrap().iter().map(|s| s["title"].as_str().unwrap()).collect::<Vec<_>>(), ["neighbours", "logit lens", "projection"], "{what}"),
            "lain-eval/compare/v1" => assert!(first["b"]["label"].as_str().unwrap().contains("tiny-moe") && first["common"].is_u64(), "{what}"),
            _ => {}
        }
    }
    for k in view::SECTION_KINDS.iter().filter(|k| **k != "lines") {
        assert!(drawn.contains(k), "no claimed schema exercises the {k} section");
    }
    // a MoE has experts: their share per layer is a bar section
    let moe = d.call("neuron_find", json!({"model": "tiny-moe", "texts": [TEXT_A, TEXT_B], "wait_ms": 25000})).ok("neuron_find");
    let share = d.call("result_view", json!({"result": moe["result"]})).ok("moe");
    assert!(section(&share, "expert share")["items"].as_array().unwrap().iter().all(|b| b["label"].as_str().unwrap().starts_with('L')));
    // unclaimed: a table for every array of objects
    let unknown = d.call("result_view", json!({"result": {"schema": "lain-eval/unknown/v9", "rows": [{"a": 1, "b": "x", "deep": {"k": 1}}, {"a": 2, "b": "y"}], "nested": {"more": [{"n": 1}]}, "note": "n"}})).ok("unknown");
    assert_eq!(unknown["sections"].as_array().unwrap().iter().map(|s| (s["title"].as_str().unwrap(), s["kind"].as_str().unwrap())).collect::<Vec<_>>(), [("nested.more", "table"), ("rows", "table")]);
    assert_eq!(d.call("result_view", json!({"result": {"schema": "lain-eval/unknown/v9", "value": 3, "inner": {"list": [1, 2, 3]}}})).ok("plain")["sections"], json!([]));
    // the eval-suite comparison shares a schema string with `compare` but not its shape
    assert_eq!(kinds_of(&d.call("result_view", json!({"result": {"report": {"schema": "lain-eval/compare/v1", "rows": [{"model": "m", "delta": 0.1}]}}})).ok("suite compare")), ["table"]);
}

/// The three places a result comes from: a result object, a file, a job of this process.
fn a_view_comes_from_a_result_a_file_or_a_job(d: &mut dyn Door) {
    let out_dir = d.dir().join("eval").to_str().unwrap().to_string();
    let status = settle(d, "eval", json!({"models": ["tiny-dense"], "out_dir": out_dir})).ok("eval");
    assert_eq!(status["state"], "done", "{status}");
    let (job, result) = (status["job_id"].as_str().unwrap().to_string(), status["result"].clone());
    // the eval result names its best row: the lowest cross-entropy that is not FP32
    let rows = result["report"]["results"].as_array().unwrap();
    let best = rows.iter().enumerate().filter(|(_, r)| r["quant"] != "FP32").min_by(|a, b| a.1["ce"].as_f64().unwrap().partial_cmp(&b.1["ce"].as_f64().unwrap()).unwrap()).map(|(i, _)| i).expect("an N64 row");
    assert_eq!(result["best"], json!({"n64_ce": best}), "{}", d.name());
    assert!(rows[best]["quant"] != "FP32" && rows.len() >= 2);
    // a row of the report has what every column of the eval table shows
    let cols = describe(d, &["columns"], None);
    for c in cols["columns"]["eval"].as_array().unwrap() {
        assert!(rows[0].get(c["id"].as_str().unwrap()).is_some(), "an eval row has no {}", c["id"]);
    }
    let by_job = d.call("result_view", json!({"job_id": job})).ok("job");
    check_view(&by_job, "job");
    assert_eq!((by_job["title"].as_str(), by_job["op"].as_str(), &by_job["result"]), (Some(job.as_str()), Some("eval"), &result));
    // the file it wrote, and its directory
    let file = result["artifacts"]["json"].as_str().unwrap().to_string();
    let by_file = d.call("result_view", json!({"path": file})).ok("file");
    check_view(&by_file, "file");
    // (the file is the op's result; what the job manager adds to a job's result is not in it)
    let mut written = result.clone();
    written.as_object_mut().unwrap().remove("oversubscribed");
    assert_eq!((by_file["title"].as_str(), by_file["op"].as_str(), &by_file["result"]), (Some(file.as_str()), Some("eval"), &written));
    let by_dir = d.call("result_view", json!({"path": result["artifacts"]["dir"]})).ok("directory");
    assert_eq!(by_dir["result"], written);
    let by_result = d.call("result_view", json!({"result": result})).ok("result");
    // (the same view wherever the result comes from; a number that went through text once
    // more may be one unit in the last place away, also where a line quotes it)
    let shape = |v: &Value| v["sections"].as_array().unwrap().iter().map(|s| (s["kind"].clone(), s["title"].clone(), s["columns"].clone(), s["text"].clone())).collect::<Vec<_>>();
    assert_eq!(shape(&by_result), shape(&by_job));
    assert!(same_but_for_the_last_place(&by_result["summary"], &by_job["summary"]), "{:?}", doors::first_diff(&by_result["summary"], &by_job["summary"], "summary"));
    assert_eq!(by_result["title"].as_str(), Some("lain-eval/eval/v1"));
    // a job that failed is its message
    let failed = settle(d, "eval", json!({"models": ["no-such-model"], "out_dir": out_dir})).ok("a failing eval");
    assert_eq!(failed["state"], "failed", "{failed}");
    let v = d.call("result_view", json!({"job_id": failed["job_id"]})).ok("a failed job");
    check_view(&v, "a failed job");
    assert_eq!((kinds_of(&v), v["op"].as_str()), (vec!["lines".to_string()], Some("eval")));
    assert!(v["title"].as_str().unwrap().ends_with("failed") && v["sections"][0]["lines"][0].as_str().unwrap().contains("no-such-model"), "{v}");
    // what it refuses
    std::fs::write(d.dir().join("broken.json"), "{ nope").unwrap();
    for (bad, says) in [
        (json!({}), "give one of job_id, result and path"),
        (json!({"result": result, "path": file}), "give one of job_id, result and path"),
        (json!({"job_id": "no-such-job"}), "no job"),
        (json!({"path": d.dir().join("missing.json").to_str().unwrap()}), "reading"),
        (json!({"path": d.dir().join("broken.json").to_str().unwrap()}), "not JSON"),
        (json!({"path": " "}), "path is empty"),
        (json!({"result": {"a": 1}, "op": "no_such_op"}), "unknown operation"),
        (json!({"result": {"a": 1}, "drill": {"section": 0, "row": 0, "col": 0}}), "section 0"),
        (json!({"result": {"a": 1}, "overlay": [{"schema": "lain-eval/score/v1"}]}), "not a projection"),
        (json!({"result": {"a": 1}, "nope": 1}), "nope"),
    ] {
        assert!(matches!(d.call("result_view", bad.clone()), Outcome::BadArgs(m) if m.contains(says)), "{}: {bad} should be refused naming {says:?}", d.name());
    }
}

// ---- lists typed as one line -----------------------------------------------------------------

/// A list of numbers and a weighted sum are typed as one line, and the core reads and
/// writes that line: `describe {what: ["form"], op, line}` answers `form.line`, so no
/// front end parses one. The form tree says which arguments are the door's and what a
/// path field names.
fn a_list_is_read_and_written_as_one_line(d: &mut dyn Door) {
    let line = |d: &mut dyn Door, op: &str, l: Value| d.call("describe", json!({"what": ["form"], "op": op, "line": l}));
    let ok = |d: &mut dyn Door, op: &str, l: Value| line(d, op, l).ok("describe line")["form"]["line"].clone();
    // numbers, with ranges
    let scales = ok(d, "steer_sweep", json!({"field": "spec.scales", "text": "-4..4 step 2, 0.5"}));
    assert_eq!(scales, json!({"field": "spec.scales", "kind": "numbers", "value": [-4.0, -2.0, 0.0, 2.0, 4.0, 0.5], "text": "-4.0, -2.0, 0.0, 2.0, 4.0, 0.5"}), "{}", d.name());
    assert_eq!(ok(d, "steer_sweep", json!({"field": "spec.scales", "value": [0, 2.5]}))["text"], "0, 2.5", "{}", d.name());
    // a weighted sum
    let terms = ok(d, "latent_direction", json!({"field": "spec.terms", "text": "row:1 - mean + 2*token:5"}));
    assert_eq!((&terms["kind"], &terms["value"], &terms["text"]), (&json!("sum"), &json!([{"term": "row", "row": 1, "weight": 1.0}, {"term": "mean", "weight": -1.0}, {"term": "token", "token": 5, "weight": 2.0}]), &json!("row:1 - mean + 2*token:5")), "{}: {terms}", d.name());
    let back = ok(d, "latent_direction", json!({"field": "spec.terms", "value": [{"term": "row", "row": 1}, {"term": "mean", "weight": -1.0}]}));
    assert_eq!(back["text"], "row:1 - mean", "{}", d.name());
    // (a term the form cannot read is kept as it is, on the line too, as in a form)
    let kept = ok(d, "latent_direction", json!({"field": "spec.terms", "value": [{"term": "nothing"}]}));
    assert_eq!((&kept["value"], &kept["text"]), (&json!([{"term": "nothing"}]), &json!("{\"term\":\"nothing\"}")), "{}", d.name());
    // what cannot be read is a usage error, in the words a form shows
    for (op, l, says) in [
        ("steer_sweep", json!({"field": "spec.scales", "text": "one, two"}), "is not a number"),
        ("latent_direction", json!({"field": "spec.terms", "text": "row:1 - nothing"}), "is not one of"),
        ("steer_sweep", json!({"field": "spec.nowhere", "text": "1"}), "no field"),
        ("steer_sweep", json!({"field": "model", "text": "1"}), "kind model"),
        ("steer_sweep", json!({"field": "spec.scales"}), "give text"),
        ("steer_sweep", json!({"field": "spec.scales", "text": "1", "value": [1]}), "give text"),
        ("steer_sweep", json!({"field": "spec.scales", "value": ["x"]}), "spec.scales"),
    ] {
        match line(d, op, l.clone()) {
            Outcome::BadArgs(m) => assert!(m.contains(says), "{}: {l}: {m}", d.name()),
            other => panic!("{}: {l}: expected a usage error, got {other:?}", d.name()),
        }
    }
    assert!(matches!(d.call("describe", json!({"what": ["ops"], "op": "steer_sweep", "line": {"field": "spec.scales", "text": "1"}})), Outcome::BadArgs(m) if m.contains("goes with form")), "{}", d.name());

    // the tree: the door's argument, and what a path names
    let form = d.call("describe", json!({"what": ["form", "ops"], "op": "eval"})).ok("describe");
    let fields = form["form"]["fields"]["children"].as_array().unwrap();
    let of = |key: &str| fields.iter().find(|f| f["key"] == key).unwrap_or_else(|| panic!("eval has {key}"));
    assert_eq!((&of("wait_ms")["door"], of("out_dir").get("door"), of("models").get("door")), (&json!(true), None, None), "{}", d.name());
    assert_eq!(of("out_dir")["path_kind"], "dir", "{}", d.name());
    let eval = form["ops"].as_array().unwrap().iter().find(|o| o["name"] == "eval").unwrap();
    assert_eq!(eval["door_arguments"], json!(["wait_ms"]), "{}", d.name());
    let kinds = |op: &str, d: &mut dyn Door| -> Vec<(String, String)> {
        let f = d.call("describe", json!({"what": ["form"], "op": op})).ok("describe");
        f["form"]["fields"]["children"].as_array().unwrap().iter().filter(|c| c["kind"] == "path").map(|c| (c["key"].as_str().unwrap().to_string(), c["path_kind"].as_str().unwrap().to_string())).collect()
    };
    let own = |k: &str, v: &str| (k.to_string(), v.to_string());
    assert!(kinds("chat_flag", d).contains(&own("ledger", "dir")) && kinds("chat_flag", d).contains(&own("session_file", "file")), "{}", d.name());
    assert_eq!((kinds("result_view", d), kinds("score", d), kinds("latent_stats", d)), (vec![own("path", "any")], vec![own("file", "file")], vec![own("store", "dir")]), "{}", d.name());
    let models = d.call("describe", json!({"what": ["form", "ops"], "op": "models"})).ok("describe");
    assert!(models["form"]["fields"]["children"].as_array().unwrap().iter().all(|f| f.get("door").is_none()), "{}: a sync op has no door argument", d.name());
    assert_eq!(models["ops"].as_array().unwrap().iter().find(|o| o["name"] == "models").unwrap()["door_arguments"], json!([]));
}

// ---- fs_list -------------------------------------------------------------------------------------

fn names(v: &Value) -> Vec<(String, String)> {
    v["entries"].as_array().unwrap().iter().map(|e| (e["name"].as_str().unwrap().to_string(), e["kind"].as_str().unwrap().to_string())).collect()
}

/// One directory: directories first, by name; dotfiles on request; a prefix and its
/// completion; the nearest directory of a path that is none; the cap.
fn a_directory_is_listed(d: &mut dyn Door) {
    let tree = d.dir().join("tree");
    for dir in ["Gamma", "beta/inner", "alpha"] {
        std::fs::create_dir_all(tree.join(dir)).unwrap();
    }
    for (file, text) in [("alpine.txt", "12345"), ("Zeta.json", "{}"), (".hidden", "h"), ("beta/notes.jsonl", "")] {
        std::fs::write(tree.join(file), text).unwrap();
    }
    let t = tree.to_str().unwrap().to_string();
    let list = |d: &mut dyn Door, a: Value| d.call("fs_list", a).ok("fs_list");
    let v = list(d, json!({"dir": t}));
    let own = |name: &str, kind: &str| (name.to_string(), kind.to_string());
    assert_eq!(names(&v), [own("alpha", "dir"), own("beta", "dir"), own("Gamma", "dir"), own("alpine.txt", "file"), own("Zeta.json", "file")], "directories first, then files, each without regard to case");
    assert_eq!((v["dir"].as_str(), v["parent"].as_str(), &v["hidden"], v.get("completion"), v.get("error"), v.get("truncated")), (Some(t.as_str()), Some(d.dir().to_str().unwrap()), &json!(false), None, None, None));
    assert_eq!((&v["entries"][3]["bytes"], v["entries"][0].get("bytes"), v["entries"][3].get("link")), (&json!(5), None, None), "a file has its size, a directory none");
    assert_eq!(v["home"].as_str(), Some(rows::root().to_str().unwrap()), "{}: file browsers open at the models root unless a setting says otherwise", d.name());
    assert_eq!(v["schema"], "lain-eval/fs_list/v1");
    // dotfiles on request, or when one is named
    assert!(names(&list(d, json!({"dir": t, "hidden": true}))).contains(&own(".hidden", "file")));
    let by_name = list(d, json!({"dir": tree.join(".hidden").to_str().unwrap()}));
    assert_eq!((by_name["dir"].as_str(), by_name["select"].as_str(), &by_name["hidden"]), (Some(t.as_str()), Some(".hidden"), &json!(true)));
    // a prefix: the entries that start with it, and how far they agree
    let p = list(d, json!({"dir": t, "prefix": "al"}));
    assert_eq!((names(&p), p["completion"].as_str()), (vec![own("alpha", "dir"), own("alpine.txt", "file")], Some("alp")));
    assert_eq!(list(d, json!({"dir": t, "prefix": "alpha"}))["completion"], "alpha/", "one directory is completed with its slash");
    assert_eq!(list(d, json!({"dir": t, "prefix": "Z"}))["completion"], "Zeta.json");
    let none = list(d, json!({"dir": t, "prefix": "nothing"}));
    assert_eq!((names(&none), &none["completion"]), (vec![], &Value::Null));
    assert_eq!(names(&list(d, json!({"dir": t, "prefix": ".h"}))), [own(".hidden", "file")], "a prefix with a dot lists dotfiles");
    // an empty prefix matches every entry: what all of them share is its completion
    let all = list(d, json!({"dir": t, "prefix": ""}));
    assert_eq!((names(&all).len(), &all["completion"]), (5, &json!("")), "nothing is shared by every entry of the tree");
    let inner = list(d, json!({"dir": tree.join("beta").to_str().unwrap(), "prefix": ""}));
    assert_eq!((names(&inner), &inner["completion"]), (vec![own("inner", "dir"), own("notes.jsonl", "file")], &json!("")));
    std::fs::create_dir_all(tree.join("alpha/run-1")).unwrap();
    std::fs::write(tree.join("alpha/run-2.json"), "{}").unwrap();
    assert_eq!(list(d, json!({"dir": tree.join("alpha").to_str().unwrap(), "prefix": ""}))["completion"], "run-", "what a path box completes right after a slash");
    // whether the directory listed is the one that was asked for
    assert_eq!((&v["exact"], v["asked"].as_str()), (&json!(true), Some(t.as_str())), "{}", d.name());
    assert_eq!((&by_name["exact"], by_name["asked"].as_str()), (&json!(false), tree.join(".hidden").to_str()), "a file is listed from its directory");
    let missing = list(d, json!({"dir": tree.join("alpha/not/there").to_str().unwrap()}));
    assert_eq!((missing["dir"].as_str(), &missing["exact"], missing["asked"].as_str(), missing.get("select")), (tree.join("alpha").to_str(), &json!(false), tree.join("alpha/not/there").to_str(), None), "{}", d.name());
    let home = list(d, json!({}));
    assert_eq!((&home["exact"], home.get("asked")), (&json!(true), None), "nothing asked: where file browsers open");
    // a file is selected in its directory; what does not exist yet opens its nearest directory
    let f = list(d, json!({"dir": tree.join("beta/notes.jsonl").to_str().unwrap()}));
    assert_eq!((f["dir"].as_str(), f["select"].as_str(), names(&f)), (Some(tree.join("beta").to_str().unwrap()), Some("notes.jsonl"), vec![own("inner", "dir"), own("notes.jsonl", "file")]));
    let far = list(d, json!({"dir": tree.join("beta/not/yet/there.json").to_str().unwrap()}));
    assert_eq!((far["dir"].as_str(), far.get("select")), (Some(tree.join("beta").to_str().unwrap()), None));
    // a relative path that does not start in the working directory is one under the home
    let rel = list(d, json!({"dir": "models/tiny-dense/config.json"}));
    assert_eq!((rel["dir"].as_str(), rel["select"].as_str()), (Some(rows::root().join("models/tiny-dense").to_str().unwrap()), Some("config.json")));
    // left out: the home
    let home = list(d, json!({}));
    assert_eq!((home["dir"].as_str(), names(&home).contains(&own("models", "dir"))), (Some(rows::root().to_str().unwrap()), true));
    // more entries than a browser shows: the first two thousand, and how many there are
    let many = d.dir().join("many");
    std::fs::create_dir_all(&many).unwrap();
    for i in 0..ops::front_ops::FS_LIST_MAX + 3 {
        std::fs::write(many.join(format!("f{i:05}")), "").unwrap();
    }
    let m = list(d, json!({"dir": many.to_str().unwrap()}));
    assert_eq!((m["entries"].as_array().unwrap().len(), &m["truncated"], &m["total"], m["entries"][0]["name"].as_str(), m["entries"][1999]["name"].as_str()), (2000, &json!(true), &json!(2003), Some("f00000"), Some("f01999")), "sorted before the cap");
    assert_eq!(list(d, json!({"dir": many.to_str().unwrap(), "prefix": "f0200"}))["entries"].as_array().unwrap().len(), 3, "a prefix looks at every entry");
    // what it refuses
    for (bad, says) in [(json!({"dir": 5}), "expected a string"), (json!({"dir": t, "hidden": "yes"}), "expected a boolean"), (json!({"dir": t, "depth": 2}), "depth")] {
        assert!(matches!(d.call("fs_list", bad.clone()), Outcome::BadArgs(m) if m.contains(says)), "{}: {bad}", d.name());
    }
}

/// Links are listed as what they lead to and marked; a link that leads nowhere, or round in
/// a circle, is a file without a size. A directory that cannot be read says why, and still
/// has a way up. No file is opened: the listing of a directory of files nobody may read is
/// whole.
#[cfg(unix)]
fn links_and_unreadable_directories_are_listed_not_read(d: &mut dyn Door) {
    use std::os::unix::fs::{symlink, PermissionsExt};
    let tree = d.dir().join("links");
    std::fs::create_dir_all(tree.join("real-dir/inside")).unwrap();
    std::fs::write(tree.join("real-file"), "123").unwrap();
    symlink(tree.join("real-dir"), tree.join("to-dir")).unwrap();
    symlink(tree.join("real-file"), tree.join("to-file")).unwrap();
    symlink(tree.join("nowhere"), tree.join("to-nothing")).unwrap();
    symlink(tree.join("loop-b"), tree.join("loop-a")).unwrap();
    symlink(tree.join("loop-a"), tree.join("loop-b")).unwrap();
    let v = d.call("fs_list", json!({"dir": tree.to_str().unwrap()})).ok("links");
    let row = |name: &str| v["entries"].as_array().unwrap().iter().find(|e| e["name"] == name).unwrap_or_else(|| panic!("{name}: {v}")).clone();
    assert_eq!(row("to-dir"), json!({"name": "to-dir", "kind": "dir", "link": true}));
    assert_eq!(row("to-file"), json!({"name": "to-file", "kind": "file", "bytes": 3, "link": true}));
    assert_eq!(row("to-nothing"), json!({"name": "to-nothing", "kind": "file", "link": true}));
    assert_eq!((row("loop-a"), row("loop-b")), (json!({"name": "loop-a", "kind": "file", "link": true}), json!({"name": "loop-b", "kind": "file", "link": true})));
    assert_eq!((row("real-dir"), row("real-file")), (json!({"name": "real-dir", "kind": "dir"}), json!({"name": "real-file", "kind": "file", "bytes": 3})));
    assert_eq!(names(&v).iter().map(|(n, _)| n.as_str()).collect::<Vec<_>>(), ["real-dir", "to-dir", "loop-a", "loop-b", "real-file", "to-file", "to-nothing"]);
    // through a link to a directory: its entries, under the name it was asked by
    let through = d.call("fs_list", json!({"dir": tree.join("to-dir").to_str().unwrap()})).ok("through a link");
    assert_eq!((through["dir"].as_str(), names(&through)), (Some(tree.join("to-dir").to_str().unwrap()), vec![("inside".to_string(), "dir".to_string())]));
    // a path through a link that leads nowhere opens the nearest directory that exists
    let dead = d.call("fs_list", json!({"dir": tree.join("to-nothing/below").to_str().unwrap()})).ok("a dead link");
    assert_eq!((dead["dir"].as_str(), dead["select"].as_str()), (Some(tree.to_str().unwrap()), Some("to-nothing")));

    // a directory nobody may read, and a file nobody may read
    let locked = d.dir().join("locked");
    std::fs::create_dir_all(locked.join("within")).unwrap();
    let secret = d.dir().join("secrets");
    std::fs::create_dir_all(&secret).unwrap();
    std::fs::write(secret.join("unreadable.txt"), "not for reading").unwrap();
    let mode = |p: &Path, m: u32| std::fs::set_permissions(p, std::fs::Permissions::from_mode(m)).unwrap();
    mode(&secret.join("unreadable.txt"), 0o000);
    mode(&locked, 0o000);
    // (whoever may read everything cannot be locked out: there the directory simply lists)
    let lockable = std::fs::read_dir(&locked).is_err();
    let v = d.call("fs_list", json!({"dir": locked.to_str().unwrap()}));
    let within = d.call("fs_list", json!({"dir": locked.join("within/deeper").to_str().unwrap()}));
    let files = d.call("fs_list", json!({"dir": secret.to_str().unwrap()}));
    // (the permissions go back before anything can fail: the door removes its directory when it is dropped)
    mode(&locked, 0o755);
    mode(&secret.join("unreadable.txt"), 0o644);
    let (v, within, files) = (v.ok("an unreadable directory"), within.ok("below an unreadable directory"), files.ok("unreadable files"));
    assert_eq!((v["dir"].as_str(), v["parent"].as_str()), (Some(locked.to_str().unwrap()), Some(d.dir().to_str().unwrap())), "it is where it was asked to be, with a way up");
    if lockable {
        assert!(v["error"].as_str().map(|e| !e.is_empty()).unwrap_or(false) && names(&v).is_empty(), "{}: an unreadable directory says why: {v}", d.name());
        // what is below it cannot be seen to exist: the nearest directory that can is listed
        assert!(within["dir"].as_str().map(|p| p == locked.to_str().unwrap() || p == d.dir().to_str().unwrap()).unwrap_or(false), "{within}");
    } else {
        println!("SKIP(root): this user reads every directory, so no directory is unreadable");
    }
    // the file's name, kind and size are the directory's to tell: nothing of the file was read
    assert_eq!(files["entries"], json!([{"name": "unreadable.txt", "kind": "file", "bytes": 15}]));
    assert!(files.get("error").is_none());
}

#[cfg(not(unix))]
fn links_and_unreadable_directories_are_listed_not_read(_d: &mut dyn Door) {
    println!("SKIP(platform): links and permissions are tested on Unix");
}

/// Where file browsers open is the caller's own: the user's front end reads the setting
/// "Where file browsers open", a headless run never does.
#[test]
fn the_home_of_a_browser_follows_the_callers_settings() {
    let mut own = pinned_in_process("fs-home");
    let there = own.dir().join("start-here");
    std::fs::create_dir_all(there.join("sub")).unwrap();
    // the user's own front end: an app setting is its to read
    own.ctx.update_settings(|s| s.set(settings::key::BROWSE, json!(there.to_str().unwrap())).unwrap());
    let v = own.call("fs_list", json!({})).ok("own");
    assert_eq!((v["home"].as_str(), v["dir"].as_str(), names(&v)), (Some(there.to_str().unwrap()), Some(there.to_str().unwrap()), vec![("sub".to_string(), "dir".to_string())]));
    // a relative path that does not start in the working directory is one under that home
    assert_eq!(own.call("fs_list", json!({"dir": "sub/x.json"})).ok("relative")["dir"].as_str(), Some(there.join("sub").to_str().unwrap()));
    // "the last one used": the directory the front end kept as its state; none yet: the root
    own.ctx.update_settings(|s| s.set(settings::key::BROWSE, json!("last")).unwrap());
    assert_eq!(own.call("fs_list", json!({})).ok("last, none yet")["home"].as_str(), Some(rows::root().to_str().unwrap()));
    own.ctx.update_settings(|s| s.set_state("browse_dir", json!(there.join("sub").to_str().unwrap())));
    assert_eq!(own.call("fs_list", json!({})).ok("last")["home"].as_str(), Some(there.join("sub").to_str().unwrap()));
    // a directory that is gone: the root again
    own.ctx.update_settings(|s| s.set(settings::key::BROWSE, json!(there.join("gone").to_str().unwrap())).unwrap());
    assert_eq!(own.call("fs_list", json!({})).ok("gone")["home"].as_str(), Some(rows::root().to_str().unwrap()));
    // a headless run does not read a setting of the app: its browsers open at the models root
    let dir = doors::door_dir("in-process", "fs-home-headless");
    let ctx = doors::headless_ctx(&dir);
    let refused = ctx.update_settings(|s| s.set(settings::key::BROWSE, json!(there.to_str().unwrap())));
    let mut headless = InProcess::on(ctx, bus::Caller::mcp(), dir);
    let v = headless.call("fs_list", json!({})).ok("headless");
    assert_eq!(v["home"].as_str(), Some(rows::root().to_str().unwrap()), "a headless run took the app's setting (set: {refused:?})");
}

// ---- the figures of a model ----------------------------------------------------------------------

/// `models` says what a list shows of each model, and `model_info {weights: false}` reads
/// the config without loading anything.
fn a_model_has_its_tag_and_its_config_without_its_weights(d: &mut dyn Door) {
    let list = d.call("models", json!({})).ok("models");
    let models = list["models"].as_array().unwrap();
    assert!(models.len() >= 2);
    for m in models {
        assert!(m["quant_line"].is_string(), "{m}");
        let unsupported = m["support"]["status"] == "unsupported";
        assert_eq!(m["tag"].as_str(), Some(if unsupported { "unsup" } else { m["arch"].as_str().unwrap() }), "{m}");
    }
    let moe = models.iter().find(|m| m["id"] == "tiny-moe").expect("tiny-moe");
    assert_eq!((moe["tag"].as_str(), moe["arch"].as_str()), (Some("MoE"), Some("MoE")));
    // nothing is loaded for the config
    let loaded = |d: &mut dyn Door| d.call("models_loaded", json!({})).ok("models_loaded")["models"].as_array().map(|a| a.len()).unwrap_or(0);
    d.call("model_unload", json!({"all": true})).ok("model_unload");
    assert_eq!(loaded(d), 0);
    let light = d.call("model_info", json!({"model": "tiny-dense", "weights": false})).ok("model_info");
    assert_eq!(loaded(d), 0, "{}: weights: false loaded the model", d.name());
    assert!(light["config"].is_object() && light["geometry"].is_string() && light["dir"].is_string() && light["has_golden_check"].is_boolean());
    for k in ["quant_summary", "warnings", "loaded_params", "weights_sha256", "weights_bytes"] {
        assert!(light.get(k).map(|x| x.is_null()).unwrap_or(false), "{k}: {}", light[k]);
    }
    // the default answers as it always did, and the config is the same one
    let full = d.call("model_info", json!({"model": "tiny-dense"})).ok("model_info");
    assert_eq!(loaded(d), 1);
    assert!(full["weights_sha256"].is_string() && full["quant_summary"].is_string() && full["loaded_params"].is_u64() && full["warnings"].is_array(), "{full}");
    assert_eq!((&full["config"], &full["quant_line"], &full["tag"]), (&light["config"], &light["quant_line"], &light["tag"]));
    assert_eq!(d.call("model_info", json!({"model": "tiny-dense", "weights": true})).ok("model_info")["weights_sha256"], full["weights_sha256"]);
    assert!(matches!(d.call("model_info", json!({"model": "tiny-dense", "weights": "no"})), Outcome::BadArgs(_)));
}

pinned_door_tests! {
    describe_tables => describe_returns_every_table,
    forms => forms_round_trip_for_every_op,
    form_files => form_files_are_read_and_refused,
    // (not `result_..`: a line `test result_..` reads as a summary line to tools/run-tests.sh)
    views_of_results => every_result_has_a_view,
    view_sources => a_view_comes_from_a_result_a_file_or_a_job,
    directories => a_directory_is_listed,
    links => links_and_unreadable_directories_are_listed_not_read,
    model_figures => a_model_has_its_tag_and_its_config_without_its_weights,
    one_line_lists => a_list_is_read_and_written_as_one_line,
}

// ---- the terminal's own tables, read from its source -------------------------------------------------

/// Which bytes of Rust source are code: not inside a string, a character literal or a line
/// comment. (The delimiters are ASCII, so bytes of a longer character never look like one.)
fn code_mask(src: &str) -> Vec<bool> {
    let b = src.as_bytes();
    let n = b.len();
    let mut mask = vec![true; n];
    let mut i = 0;
    while i < n {
        match b[i] {
            b'"' => {
                let start = i;
                i += 1;
                while i < n && b[i] != b'"' {
                    if b[i] == b'\\' {
                        i += 1;
                    }
                    i += 1;
                }
                for m in mask.iter_mut().take((i + 1).min(n)).skip(start) {
                    *m = false;
                }
                i += 1;
            }
            b'\'' => {
                // a character literal ('x', '\n', '→'), or a lifetime (&'static)
                let len = if i + 3 < n && b[i + 1] == b'\\' && b[i + 3] == b'\'' {
                    4
                } else {
                    let ch = src[i + 1..].chars().next().map(|c| c.len_utf8()).unwrap_or(1);
                    if i + 1 + ch < n && b[i + 1 + ch] == b'\'' && b[i + 1] != b'\'' {
                        ch + 2
                    } else {
                        0
                    }
                };
                for m in mask.iter_mut().skip(i).take(len) {
                    *m = false;
                }
                i += len.max(1);
            }
            b'/' if i + 1 < n && b[i + 1] == b'/' => {
                while i < n && b[i] != b'\n' {
                    mask[i] = false;
                    i += 1;
                }
            }
            _ => i += 1,
        }
    }
    mask
}

/// A string literal of Rust source as the text it stands for.
fn unquote(lit: &str) -> String {
    let inner = lit.trim().strip_prefix('"').and_then(|s| s.strip_suffix('"')).unwrap_or_else(|| panic!("{lit:?} is no string literal"));
    let mut out = String::new();
    let mut chars = inner.chars();
    while let Some(c) = chars.next() {
        if c != '\\' {
            out.push(c);
            continue;
        }
        match chars.next() {
            Some('n') => out.push('\n'),
            Some('t') => out.push('\t'),
            Some(other) => out.push(other),
            None => {}
        }
    }
    out
}

/// Every string literal of a piece of source, in order.
fn literals(src: &str) -> Vec<String> {
    let mask = code_mask(src);
    let b = src.as_bytes();
    let (mut out, mut i) = (Vec::new(), 0);
    while i < b.len() {
        if b[i] == b'"' && !mask[i] && (i == 0 || mask[i - 1]) {
            let mut j = i + 1;
            while j < b.len() && !mask[j] {
                j += 1;
            }
            out.push(unquote(&src[i..j]));
            i = j;
        } else {
            i += 1;
        }
    }
    out
}

/// One call of a chain: its name and its arguments as source text.
struct Call {
    name: String,
    args: Vec<String>,
}

/// The chain of calls that starts at `at` (`row(..).at(..).rank(..)`), and where it ends.
fn chain(src: &str, mask: &[bool], mut at: usize) -> (Vec<Call>, usize) {
    let b = src.as_bytes();
    let ident = |c: u8| c.is_ascii_alphanumeric() || c == b'_';
    let mut calls = Vec::new();
    loop {
        let start = at;
        while at < b.len() && ident(b[at]) {
            at += 1;
        }
        let name = src[start..at].to_string();
        assert_eq!(b.get(at), Some(&b'('), "a call of {name:?} at byte {start}");
        at += 1;
        let (mut depth, mut from, mut args) = (0usize, at, Vec::new());
        loop {
            let c = b[at];
            if mask[at] {
                match c {
                    b'(' | b'[' | b'{' => depth += 1,
                    b')' | b']' | b'}' if depth > 0 => depth -= 1,
                    b')' => break,
                    b',' if depth == 0 => {
                        args.push(src[from..at].trim().to_string());
                        from = at + 1;
                    }
                    _ => {}
                }
            }
            at += 1;
        }
        if !src[from..at].trim().is_empty() {
            args.push(src[from..at].trim().to_string());
        }
        at += 1;
        calls.push(Call { name, args });
        // the next call of the chain: `.name(`, on this line or the next
        let mut next = at;
        while next < b.len() && b[next].is_ascii_whitespace() {
            next += 1;
        }
        if b.get(next) == Some(&b'.') && b.get(next + 1).map(|c| ident(*c)).unwrap_or(false) {
            at = next + 1;
        } else {
            return (calls, at);
        }
    }
}

/// The value of an expression of bit masks, as `keymap.rs` writes them: names, numbers,
/// `|`, `&`, `!`, `<<`, `-` and brackets.
fn mask_value(expr: &str, consts: &std::collections::HashMap<String, u64>) -> u64 {
    struct P<'a> {
        t: Vec<&'a str>,
        i: usize,
        consts: &'a std::collections::HashMap<String, u64>,
    }
    impl P<'_> {
        fn eat(&mut self, s: &str) -> bool {
            let hit = self.t.get(self.i) == Some(&s);
            self.i += hit as usize;
            hit
        }
        fn or(&mut self) -> u64 {
            let mut v = self.and();
            while self.eat("|") {
                v |= self.and();
            }
            v
        }
        fn and(&mut self) -> u64 {
            let mut v = self.shift();
            while self.eat("&") {
                v &= self.shift();
            }
            v
        }
        fn shift(&mut self) -> u64 {
            let mut v = self.sub();
            while self.eat("<<") {
                v <<= self.sub();
            }
            v
        }
        fn sub(&mut self) -> u64 {
            let mut v = self.unary();
            while self.eat("-") {
                v -= self.unary();
            }
            v
        }
        fn unary(&mut self) -> u64 {
            if self.eat("!") {
                return !self.unary() & 0xFFFF_FFFF;
            }
            if self.eat("(") {
                let v = self.or();
                assert!(self.eat(")"), "a bracket is not closed");
                return v;
            }
            let t = self.t[self.i];
            self.i += 1;
            t.parse::<u64>().ok().or_else(|| self.consts.get(t).copied()).unwrap_or_else(|| panic!("{t:?} is neither a number nor a mask of keymap.rs"))
        }
    }
    let spaced = ["<<", "|", "&", "!", "(", ")", "-"].iter().fold(expr.to_string(), |s, op| s.replace(op, &format!(" {op} ")));
    // (`<<` was spaced first: its halves are no operators of their own)
    let mut p = P { t: spaced.split_whitespace().collect(), i: 0, consts };
    let v = p.or();
    assert_eq!(p.i, p.t.len(), "{expr}");
    v
}

/// The key of a `ch('x')`, `ctl('x')`, `code(KeyCode::X)` as text, in the grammar of
/// `tachibana::ui`.
fn key_of(expr: &str) -> Option<String> {
    let e = expr.trim();
    if e == "None" {
        return None;
    }
    let inner = |name: &str| e.strip_prefix(name).and_then(|r| r.strip_prefix("('")).and_then(|r| r.strip_suffix("')"));
    if let Some(c) = inner("ch") {
        return Some(if c == " " { "Space".to_string() } else { c.to_string() });
    }
    if let Some(c) = inner("ctl") {
        return Some(format!("Ctrl-{}", c.to_uppercase()));
    }
    if e == "Some((KeyCode::BackTab, KeyModifiers::SHIFT))" {
        return Some("Shift-Tab".to_string());
    }
    let code = e.strip_prefix("code(KeyCode::").and_then(|r| r.strip_suffix(')')).unwrap_or_else(|| panic!("the key {e:?}"));
    if let Some(n) = code.strip_prefix("F(").and_then(|r| r.strip_suffix(')')) {
        return Some(format!("F{n}"));
    }
    Some(match code {
        "Delete" => "Del".to_string(),
        "Enter" | "Tab" | "Esc" | "Home" | "End" | "Left" | "Right" | "Up" | "Down" => code.to_string(),
        other => panic!("the key code {other:?}"),
    })
}

/// The names of the terminal's focus bits, in the order of `ui::PANES` (pane `i` is bit `i`).
const FOCUS_BITS: [&str; 18] = ["NORMAL", "PROMPT", "PATH", "SIDE", "EDIT", "PALETTE", "LFORM", "LRESULT", "LJOBS", "LEDIT", "OUTPUT", "STRIP", "TABLE", "DETAIL", "SETTINGS", "SETEDIT", "MENUBAR", "KEYREF"];
/// The names of its view bits, in the order of `ui::VIEWS`.
const VIEW_BITS: [&str; 6] = ["PG", "AR", "CH", "EV", "LB", "ST"];
/// The variants of its `Focus`, by pane.
const FOCUS_NAMES: [(&str, &str); 16] = [("Normal", "normal"), ("Prompt", "prompt"), ("Path", "path"), ("Side", "side"), ("SideEdit", "edit"), ("Palette", "palette"), ("LabForm", "form"), ("LabResult", "result"), ("LabJobs", "jobs"), ("LabEdit", "lab_edit"), ("Output", "output"), ("Strip", "strip"), ("Table", "table"), ("Detail", "detail"), ("Settings", "settings"), ("SettingsEdit", "settings_edit")];

/// The rows of `default_keymap`, read from the source of `keymap.rs` statement by
/// statement, each as the fields `describe` returns for an action (and what the terminal
/// does for it: `act`, `special`, whether it shows a value). `None` when the terminal no
/// longer has a table of its own.
fn tui_rows() -> Option<Vec<Value>> {
    let src = source("src/tui/keymap.rs")?;
    let start = src.find("pub fn default_keymap()")?;
    let body = &src[start..start + src[start..].find("\n}\n")?];
    let settings_rs = source("src/settings.rs").expect("src/settings.rs");
    // the constants the rows name
    let mut masks: std::collections::HashMap<String, u64> = std::collections::HashMap::new();
    let mut texts: std::collections::HashMap<String, Vec<String>> = std::collections::HashMap::new();
    for line in src.lines().chain(settings_rs.lines()) {
        let l = line.trim().trim_start_matches("pub ");
        let Some((name, rest)) = l.strip_prefix("const ").and_then(|r| r.split_once(": ")) else { continue };
        let Some((ty, value)) = rest.split_once(" = ") else { continue };
        let value = value.trim_end_matches(';');
        match ty {
            "u8" | "u32" => {
                let v = mask_value(value, &masks);
                masks.insert(name.to_string(), v);
            }
            "&str" if value.starts_with('"') && value.ends_with('"') => {
                texts.insert(name.to_string(), vec![unquote(value)]);
            }
            _ if ty.starts_with("[&str;") => {
                texts.insert(name.to_string(), literals(value));
            }
            _ => {}
        }
    }
    for (i, name) in FOCUS_BITS.iter().enumerate() {
        assert_eq!(masks.get(*name), Some(&(1 << i)), "pane {} ({}) is bit {i} of the terminal's focus masks", ui::PANES[i], name);
    }
    for (i, name) in VIEW_BITS.iter().enumerate() {
        assert_eq!(masks.get(*name), Some(&(1 << i)), "view {} is bit {i} of the terminal's view masks", ui::VIEWS[i].id);
    }
    let views_of = |expr: &str| -> Vec<&str> {
        let m = mask_value(expr, &masks);
        // (every view is the empty list)
        if m == masks["EVERY"] { Vec::new() } else { (0..6).filter(|i| m & (1 << i) != 0).map(|i| ui::VIEWS[i].id).collect() }
    };
    let panes_of = |expr: &str| -> Vec<&str> { (0..18).filter(|i| mask_value(expr, &masks) & (1 << i) != 0).map(|i| ui::PANES[i]).collect() };
    let text_of = |expr: &str| -> String {
        if expr.starts_with('"') {
            return unquote(expr);
        }
        match expr.split_once('[') {
            Some((name, i)) => texts[name][i.trim_end_matches(']').parse::<usize>().unwrap()].clone(),
            None => texts.get(expr).unwrap_or_else(|| panic!("{expr:?} is no constant of keymap.rs"))[0].clone(),
        }
    };
    let opt = |s: String| if s.is_empty() { Value::Null } else { json!(s) };
    // the six views of the loop
    let table = &body[body.find("let views:")?..];
    let table = &table[..table.find("];")?];
    let tuples: Vec<Vec<String>> = table.lines().filter(|l| l.trim().starts_with("(View::")).map(literals).collect();
    assert_eq!(tuples.len(), 6, "the six views of the loop");
    let loop_help = literals(&body[body.find("let help = ")?..][..body[body.find("let help = ")?..].find(';')?])[0].clone();

    let mask = code_mask(body);
    let b = body.as_bytes();
    let (mut rows, mut i) = (Vec::new(), 0);
    while let Some(found) = body[i..].find("row(") {
        let at = i + found;
        i = at + 4;
        if !mask[at] || (at > 0 && (b[at - 1].is_ascii_alphanumeric() || b[at - 1] == b'_')) {
            continue;
        }
        let (calls, end) = chain(body, &mask, at);
        i = end;
        let a = &calls[0].args;
        assert_eq!(a.len(), 7, "row( takes seven arguments: {a:?}");
        if a[0] == "ID_VIEWS[i]" {
            // one row per view: its digit, its name and its tip from the tuples above
            let said: Vec<(&str, Vec<&str>)> = calls.iter().map(|c| (c.name.as_str(), c.args.iter().map(|x| x.as_str()).collect())).collect();
            assert_eq!(said, [("row", vec!["ID_VIEWS[i]", "digit", "ch(digit.chars().next().unwrap_or('1'))", "EVERY", "0", "\"\"", "help"]), ("special", vec!["Special::Go(view)"]), ("at", vec!["Menu::View", "name", "tip"])], "the loop over the views changed: read it again here");
            for (n, t) in tuples.iter().enumerate() {
                rows.push(json!({"id": texts["ID_VIEWS"][n], "shown": t[0], "keys": [t[0]], "back": [], "views": [], "panes": [], "hint": null, "help": if n == 0 { json!(loop_help) } else { Value::Null }, "label": t[1], "menu": "View", "tip": t[2], "ctl": "none", "strip": null, "strip_first": false, "setting": null, "sep": false, "rank": masks["RANK"], "here": false, "value": false, "act": null, "special": format!("Go(View::{})", ui::VIEWS[n].name)}));
            }
            continue;
        }
        let mut r = json!({"id": text_of(&a[0]), "shown": unquote(&a[1]), "keys": key_of(&a[2]).into_iter().collect::<Vec<_>>(), "back": [], "views": views_of(&a[3]), "panes": panes_of(&a[4]), "hint": opt(unquote(&a[5])), "help": opt(unquote(&a[6])), "label": "", "menu": null, "tip": "", "ctl": "none", "strip": null, "strip_first": false, "setting": null, "sep": false, "rank": masks["RANK"], "here": false, "value": false, "act": null, "special": null});
        for c in &calls[1..] {
            let x = &c.args;
            match c.name.as_str() {
                "at" => {
                    r["menu"] = json!(x[0].trim_start_matches("Menu::"));
                    r["label"] = json!(unquote(&x[1]));
                    r["tip"] = json!(unquote(&x[2]));
                }
                "named" => {
                    r["label"] = json!(unquote(&x[0]));
                    r["tip"] = json!(unquote(&x[1]));
                }
                "back" => r["back"] = json!(key_of(&x[0]).into_iter().collect::<Vec<_>>()),
                "value" => r["value"] = json!(true),
                "strip" => {
                    r["ctl"] = json!(x[0].trim_start_matches("Ctl::").to_lowercase());
                    r["strip"] = json!(unquote(&x[1]));
                }
                "ctl" => r["ctl"] = json!(x[0].trim_start_matches("Ctl::").to_lowercase()),
                "setting" => r["setting"] = json!(texts[x[0].trim_start_matches("key::")][0]),
                "sep" => r["sep"] = json!(true),
                "act" => r["act"] = json!(x.join(", ").trim_start_matches("Act::")),
                "special" => r["special"] = json!(x[0].trim_start_matches("Special::")),
                "rank" => r["rank"] = json!(x[0].parse::<u64>().ok().unwrap_or_else(|| masks[x[0].as_str()])),
                "here" => r["here"] = json!(true),
                "strip_first" => r["strip_first"] = json!(true),
                other => panic!("a builder of keymap.rs this test does not read: .{other}("),
            }
        }
        rows.push(r);
    }
    Some(rows)
}

/// The rows of the terminal's table against the actions `describe` returned: the same rows
/// in the same order, field for field, and each effect the one the terminal's row has.
fn same_actions(theirs: &[Value], described: &[Value], from: &str) {
    assert_eq!(theirs.len(), described.len(), "{from}: the terminal's table has {} rows, describe returns {}", theirs.len(), described.len());
    let or_null = |v: &Value, k: &str| v.get(k).cloned().unwrap_or(Value::Null);
    for (i, (t, d)) in theirs.iter().zip(described).enumerate() {
        let at = format!("{from}: row {i} ({} {} {})", t["id"], t["shown"], t["hint"]);
        for k in ["id", "shown", "keys", "views", "panes", "label", "tip", "ctl", "sep", "rank", "here", "strip_first"] {
            assert_eq!(t[k], d[k], "{at}: {k}");
        }
        for k in ["hint", "help", "menu", "strip", "setting"] {
            assert_eq!(t[k], or_null(d, k), "{at}: {k}");
        }
        assert_eq!(t["back"], d.get("back").cloned().unwrap_or_else(|| json!([])), "{at}: back");
        assert_eq!(t["value"], json!(d.get("value").is_some()), "{at}: whether it shows a value");
        // what the terminal does for the row is what the effect says
        let (act, special, effect) = (t["act"].as_str().unwrap_or(""), t["special"].as_str().unwrap_or(""), &d["effect"]);
        if let Some(op) = act.strip_prefix("LabOp(\"").and_then(|r| r.strip_suffix("\")")) {
            assert_eq!((effect["kind"].as_str(), effect["op"].as_str()), (Some("lab"), Some(op)), "{at}");
        } else {
            assert_ne!(effect["kind"], "lab", "{at}: only a row that opens the lab on an op has that effect");
        }
        // (as the source writes it, `Go(View::Arena)`, or as the value prints, `Go(Arena)`)
        if let Some(view) = special.strip_prefix("Go(").and_then(|r| r.strip_suffix(')')).map(|v| v.trim_start_matches("View::")) {
            assert_eq!(effect, &json!({"kind": "local", "name": format!("view:{}", view.to_lowercase())}), "{at}");
        }
        if let Some(focus) = act.strip_prefix("Focus(").and_then(|r| r.strip_suffix(')')).map(|f| f.trim_start_matches("Focus::")) {
            let pane = FOCUS_NAMES.iter().find(|(f, _)| *f == focus).unwrap_or_else(|| panic!("{at}: Focus::{focus}")).1;
            assert_eq!(effect, &json!({"kind": "local", "name": format!("focus:{pane}")}), "{at}");
        }
        if special == "Run" {
            assert_eq!(effect, &json!({"kind": "local", "name": "run"}), "{at}");
        }
        // a row the terminal can do nothing with does nothing; one that only types its key types it
        let inert = t["keys"].as_array().unwrap().is_empty() && act.is_empty() && matches!(special, "" | "Keys" | "Themes" | "Groups");
        if inert && special.is_empty() {
            assert_eq!(effect, &json!({"kind": "local", "name": "none"}), "{at}");
        }
        if t["id"] == "" && !inert {
            assert_eq!(effect, &json!({"kind": "local", "name": "key"}), "{at}");
        }
    }
}

/// The action table `describe` returns is the terminal's `default_keymap`, row for row.
#[test]
fn the_action_table_is_the_terminals() {
    let Some(theirs) = tui_rows() else { return skip_moved("the action table") };
    let mut d = pinned_in_process("actions-equal");
    let described = describe(&mut d, &["actions", "views"], None);
    let actions = described["actions"].as_array().unwrap();
    same_actions(&theirs, actions, "src/tui/keymap.rs");
    // (the count is whatever the terminal has: nothing here pins it)
    assert!(theirs.len() > 150 && theirs.iter().filter(|r| r["id"] != "").count() > 80);
    // the views: named and explained as their rows (`ui`'s own test), the run button's words
    // as the terminal says them. (What follows reads other places of `src/tui`: a place
    // that is gone is skipped by name, a place that says something else fails.)
    let views = described["views"].as_array().unwrap();
    let (mouse, tui_mod, keymap) = (source("src/tui/mouse.rs").unwrap_or_default(), source("src/tui/mod.rs").unwrap_or_default(), source("src/tui/keymap.rs").unwrap_or_default());
    match between(&mouse, "pub fn run_label(&self)", "\n    }\n") {
        Some(body) => {
            assert_eq!(literals(body), ["Stop", "Run", "Run both", "Run all", "Send", "Run eval", "Run op"], "the words of the run button");
            assert_eq!(views.iter().map(|v| v["run_label"].as_str().unwrap()).collect::<Vec<_>>(), ["Run", "Run all", "Send", "Run eval", "Run op", "Run"]);
            assert_eq!((views[0]["stop_label"].as_str(), views[1]["run_label_two"].as_str()), (Some("Stop"), Some("Run both")));
        }
        None => skip_moved("the words of the run button"),
    }
    // the panes of a view, in the order Tab walks them
    match between(&tui_mod, "pub(super) fn panes(&self) -> Vec<Focus>", "\n    }\n") {
        Some(panes) => {
            for v in views {
                let name = v["name"].as_str().unwrap();
                let line = panes.lines().find(|l| l.trim().starts_with(&format!("View::{name} =>"))).unwrap_or_else(|| panic!("the panes of {name}"));
                let theirs: Vec<&str> = line.split("Focus::").skip(1).map(|f| f.trim_end_matches(|c: char| !c.is_alphanumeric())).map(|f| FOCUS_NAMES.iter().find(|(n, _)| *n == f).unwrap_or_else(|| panic!("Focus::{f}")).1).collect();
                let ours: Vec<&str> = v["panes"].as_array().unwrap().iter().map(|p| p["id"].as_str().unwrap()).filter(|p| *p != "strip").collect();
                assert_eq!(theirs, ours, "{name}: the panes Tab walks");
                // (the strip joins the ring where it has a control: every view but the settings)
                assert_eq!(v["panes"].as_array().unwrap().iter().any(|p| p["id"] == "strip"), name != "Settings", "{name}");
            }
        }
        None => skip_moved("the panes of a view"),
    }
    // the words at the right end of a strip, and what a strip says before its buttons
    for (constant, view) in [("STRIP_PANEL", 0), ("STRIP_PANEL", 1), ("STRIP_PANEL", 2), ("STRIP_LAB", 4)] {
        match keymap.lines().find(|l| l.starts_with(&format!("const {constant}: &str = "))) {
            Some(line) => assert_eq!(Some(literals(line)[0].as_str()), views[view]["strip_note"].as_str(), "{constant}"),
            None => skip_moved(constant),
        }
    }
    if keymap.contains("pub fn strip_items(&self, width: u16)") {
        for (view, tip) in [(3, "Tip::Text(full.join(\"\\n\"))"), (5, "Tip::Setting(key::PROFILE)")] {
            let lead = &views[view]["strip_lead"];
            let item = format!("StripItem {{ id: \"\", name: \"{}\".to_string(), value:", lead["name"].as_str().unwrap());
            assert!(keymap.lines().any(|l| l.contains(&item) && l.contains(tip)), "the strip of {} starts with {lead}", views[view]["name"]);
        }
        assert_eq!((&views[3]["strip_lead"]["setting"], &views[5]["strip_lead"]["setting"]), (&json!(settings::key::EVAL_FILES), &json!(settings::key::PROFILE)));
    } else {
        skip_moved("what a strip says before its buttons");
    }
    // the sampling settings a control of a view can change
    match between(&tui_mod, "const SAMPLING_KEYS:", "];") {
        Some(keys) => {
            let keys: Vec<&str> = keys.split("settings::key::").skip(1).map(|k| k.trim_end_matches(|c: char| !c.is_alphanumeric() && c != '_')).collect();
            let settings_rs = source("src/settings.rs").unwrap();
            let key = |name: &str| literals(settings_rs.lines().find(|l| l.trim().starts_with(&format!("pub const {name}: &str = "))).unwrap_or_else(|| panic!("key::{name}")))[0].clone();
            assert_eq!(keys.iter().map(|k| key(k)).collect::<Vec<_>>(), ui::SAMPLING_KEYS, "the sampling settings a control of a view can change");
        }
        None => skip_moved("the sampling settings of a view"),
    }
}

/// The part of a source from one anchor up to the next occurrence of another; `None` when
/// either is gone.
fn between<'a>(src: &'a str, from: &str, to: &str) -> Option<&'a str> {
    let s = &src[src.find(from)?..];
    Some(&s[..s.find(to)?])
}

/// Where the terminal's own test suite writes its tables, for `describe` to be compared
/// with what the terminal really builds (not only with what its source says): a file in
/// the system's temporary directory, named after this checkout.
fn tui_tables_dump() -> PathBuf {
    std::env::temp_dir().join(format!("tachibana-tui-tables-{:016x}.json", fnv1a(env!("CARGO_MANIFEST_DIR").as_bytes())))
}

fn fnv1a(bytes: &[u8]) -> u64 {
    bytes.iter().fold(0xcbf2_9ce4_8422_2325u64, |h, b| (h ^ *b as u64).wrapping_mul(0x0000_0100_0000_01b3))
}

/// `describe` against the dump the terminal's own test wrote (`{made_from, actions, themes,
/// eval_columns}`: the rows as `tui_rows` shapes them, built from the table the terminal
/// runs with). `made_from` is the FNV-1a of `keymap.rs`, `theme.rs` and `eval_view.rs` of
/// `src/tui`, one after the other: a dump made from other sources than the ones on disk is
/// stale and is not read. Without a dump the comparison with the source, above, is the one
/// there is.
#[test]
fn describe_equals_the_dump_the_terminal_wrote() {
    let path = tui_tables_dump();
    let Ok(text) = std::fs::read_to_string(&path) else {
        println!("SKIP(no dump): the terminal's tests have not written {} (the tables are compared with its source instead)", path.display());
        return;
    };
    let dump: Value = serde_json::from_str(&text).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    // (made from the three files its tables come from: as they are on disk now, or it is stale)
    let now: Option<String> = ["src/tui/keymap.rs", "src/tui/theme.rs", "src/tui/eval_view.rs"].iter().map(|f| source(f)).collect::<Option<Vec<String>>>().map(|texts| format!("{:016x}", fnv1a(texts.concat().as_bytes())));
    if dump["made_from"].as_str().map(String::from) != now {
        println!("SKIP(stale dump): {} was made from other sources of src/tui than the ones on disk: run the whole suite to write it again", path.display());
        return;
    }
    let mut d = pinned_in_process("dump-equal");
    let described = describe(&mut d, &["actions", "themes", "columns"], None);
    same_actions(dump["actions"].as_array().expect("actions"), described["actions"].as_array().unwrap(), "the terminal's dump");
    same_themes(dump["themes"].as_array().expect("themes"), &described["themes"], "the terminal's dump");
    same_eval_columns(dump["eval_columns"].as_array().expect("eval_columns"), &described["columns"]["eval"], "the terminal's dump");
}

/// Themes as the terminal has them (`{name, label, about, light, roles: [[rgb, idx256]]}`)
/// against `describe`'s.
fn same_themes(theirs: &[Value], described: &Value, from: &str) {
    let ours = described["themes"].as_array().unwrap();
    assert_eq!(theirs.len(), ours.len(), "{from}: the themes");
    for (t, o) in theirs.iter().zip(ours) {
        let name = t["name"].as_str().unwrap();
        assert_eq!((&t["name"], &t["label"], &t["about"], t["light"].as_bool()), (&o["name"], &o["label"], &o["description"], Some(o["kind"] == "light")), "{from}: {name}");
        let roles = t["roles"].as_array().unwrap();
        assert_eq!(roles.len(), themes::Role::COUNT, "{from}: {name}");
        for (r, ink) in themes::ROLE_NAMES.iter().zip(roles) {
            assert_eq!(json!({"hex": format!("#{:06x}", ink[0].as_u64().unwrap()), "idx256": ink[1]}), o["roles"][*r], "{from}: {name}.{r}");
        }
    }
}

/// Eval columns as the terminal has them (`{label, short, title, tip}`) against `describe`'s.
fn same_eval_columns(theirs: &[Value], described: &Value, from: &str) {
    let ours = described.as_array().unwrap();
    assert_eq!(theirs.len(), ours.len(), "{from}: the eval columns");
    for (t, o) in theirs.iter().zip(ours) {
        for k in ["label", "short", "title", "tip"] {
            assert_eq!(t[k], o[k], "{from}: column {} {k}", o["id"]);
        }
    }
}

/// The themes, the dialog choices and the columns are the terminal's too.
#[test]
fn the_themes_choices_and_columns_are_the_terminals() {
    let mut d = pinned_in_process("tables-equal");
    let described = describe(&mut d, &["themes", "dialogs", "columns"], None);

    // themes: the generated tables of src/tui/theme.rs
    match source("src/tui/theme.rs").filter(|s| s.contains("pub const CLASSIC: Theme = Theme {")) {
        Some(theme_rs) => {
            let mut theirs = Vec::new();
            for block in theme_rs.split(": Theme = Theme {").skip(1) {
                let block = &block[..block.find("\n};").expect("the end of a theme")];
                let field = |name: &str| literals(block.lines().find(|l| l.trim().starts_with(&format!("{name}: \""))).unwrap_or_else(|| panic!("a theme's {name}")))[0].clone();
                let light = block.lines().any(|l| l.trim() == "light: true,");
                let roles: Vec<Value> = block
                    .lines()
                    .filter_map(|l| l.trim().strip_prefix("(0x"))
                    .map(|l| {
                        let (hex, rest) = l.split_once(", ").expect("a role is (rgb, index)");
                        json!([u32::from_str_radix(hex, 16).unwrap(), rest.split(')').next().unwrap().parse::<u8>().unwrap()])
                    })
                    .collect();
                theirs.push(json!({"name": field("name"), "label": field("label"), "about": field("about"), "light": light, "roles": roles}));
            }
            same_themes(&theirs, &described["themes"], "src/tui/theme.rs");
            // and in the order its lists show them
            match between(&theme_rs, "pub const ALL: [ThemeId;", "];") {
                Some(all) => {
                    let order: Vec<String> = all.split("ThemeId::").skip(1).map(|v| v.trim_end_matches(|c: char| !c.is_alphanumeric()).to_lowercase()).collect();
                    assert_eq!(order, theirs.iter().map(|t| t["name"].as_str().unwrap().replace('-', "")).collect::<Vec<_>>(), "the order of ThemeId::ALL");
                }
                None => skip_moved("the order of the themes"),
            }
        }
        None => skip_moved("the themes"),
    }

    // the four answers of each memory-guard dialog
    let arena = source("src/tui/arena.rs").unwrap_or_default();
    match (between(&arena, "const CHOICES: [&str; 4] = [", "];"), between(&arena, "fn choices(p: &MemPending)", "\n}\n")) {
        (Some(first), Some(others)) => {
            let mut theirs = literals(first);
            theirs.extend(literals(others));
            assert_eq!(theirs.len(), 16, "four sets of four: {theirs:?}");
            let guard = &described["dialogs"]["memory_guard"];
            // (in the order the terminal writes them: the arena's, then lab, rerun, the chat's cap)
            let ours: Vec<String> = ["arena", "lab", "rerun", "chat_cap"].iter().flat_map(|set| guard[*set].as_array().unwrap().iter().map(|c| c["label"].as_str().unwrap().to_string()).collect::<Vec<_>>()).collect();
            assert_eq!(theirs, ours, "the answers of the memory-guard dialogs");
            // 1, 2, 3 choose; Esc (or c) cancels
            for (key, choice) in [("KeyCode::Char('1') => self.mem_choose(0)", 0), ("KeyCode::Char('2') => self.mem_choose(1)", 1), ("KeyCode::Char('3') => self.mem_choose(2)", 2), ("KeyCode::Esc | KeyCode::Char('c') => self.mem_choose(3)", 3)] {
                assert!(arena.contains(key), "the key of answer {choice}: {key}");
            }
            assert_eq!(strs(&guard["arena"].as_array().unwrap().iter().map(|c| c["key"].clone()).collect::<Vec<_>>().into()), ["1", "2", "3", "Esc"]);
        }
        _ => skip_moved("the dialog choices"),
    }
    // the columns of the two arena tables
    match between(&arena, "const COLS: [(&str, usize, u8); 7] = [", "];") {
        Some(cols) => {
            let mut heads = vec!["slot".to_string(), "variant".into(), "model".into()];
            heads.extend(literals(cols));
            assert!(arena.contains(r#"format!("{:<4}  {}  {}", "slot", fit("variant", VARIANT), fit("model", nw))"#), "the head of the all-slots table");
            assert_eq!(heads, described["columns"]["arena_summary"].as_array().unwrap().iter().map(|c| c["label"].as_str().unwrap().to_string()).collect::<Vec<_>>());
            for head in [r##"format!("{:>4}  ", "#")"##, r#"fit(&format!("{l} token"), pw), "log-p")"#, r#"format!("  {:>6}", "H")"#, r#"format!("{lb} - {la}")"#] {
                assert!(arena.contains(head), "the head of the pair table: {head}");
            }
            assert_eq!(strs(&described["columns"]["arena_pair"].as_array().unwrap().iter().map(|c| c["label"].clone()).collect::<Vec<_>>().into()), ["#", "token", "log-p", "H", "B - A"]);
        }
        None => skip_moved("the arena's columns"),
    }

    // the nine columns of the eval table: head, short head, full name, what the balloon says
    let (eval, mouse) = (source("src/tui/eval_view.rs").unwrap_or_default(), source("src/tui/mouse.rs").unwrap_or_default());
    let arms = |name: &str| -> Option<Vec<(String, Vec<String>)>> { Some(between(&eval, name, "\n}\n")?.lines().filter_map(|l| l.trim().strip_prefix("EvalCol::")).filter_map(|l| l.split_once(" => (")).map(|(col, rest)| (col.to_string(), literals(rest))).collect()) };
    match (between(&mouse, "pub const ALL: [EvalCol; 9] = [", "];"), arms("pub fn column_tip(col: EvalCol)"), arms("fn head_of(col: EvalCol)")) {
        (Some(all), Some(tips), Some(heads)) => {
            let order: Vec<&str> = all.split("EvalCol::").skip(1).map(|v| v.trim_end_matches(|c: char| !c.is_alphanumeric())).collect();
            let theirs: Vec<Value> = order
                .iter()
                .map(|col| {
                    let of = |arms: &[(String, Vec<String>)]| arms.iter().find(|(c, _)| c == col).unwrap_or_else(|| panic!("EvalCol::{col}")).1.clone();
                    let (tip, head) = (of(&tips), of(&heads));
                    json!({"label": head[0], "short": head[1], "title": tip[0], "tip": tip[1]})
                })
                .collect();
            same_eval_columns(&theirs, &described["columns"]["eval"], "src/tui/eval_view.rs");
        }
        _ => skip_moved("the eval columns"),
    }
    // and the decimals of each figure, as the table prints it
    match between(&eval, "fn figure(r: &VariantResult, col: EvalCol)", "\n}\n") {
        Some(figure) => {
            for c in described["columns"]["eval"].as_array().unwrap() {
                let (id, digits) = (c["id"].as_str().unwrap(), c["digits"].as_u64());
                let Some(d) = digits else { continue };
                let printed = figure.contains(&format!("format!(\"{{:.{d}}}\", r.{id})")) || figure.contains(&format!("num(r.{id}, {d})"));
                assert!(printed, "the eval table prints {id} with {d} decimals");
            }
        }
        None => skip_moved("the decimals of the eval table"),
    }
}

/// The lines of code of one file that another does not have (comments and blank lines
/// apart), after the replacements the move made.
fn lines_missing(moved_from: &str, now_in: &str, replaced: &[(&str, &str)]) -> Vec<String> {
    let have: std::collections::HashSet<&str> = now_in.lines().map(str::trim).collect();
    moved_from
        .lines()
        .map(str::trim)
        .filter(|l| !l.is_empty() && !l.starts_with("//"))
        .map(|l| replaced.iter().fold(l.to_string(), |s, (from, to)| s.replace(from, to)))
        .filter(|l| !have.contains(l.as_str()))
        .collect()
}

/// The form model, the shaping of results and the figures of a model were moved, not
/// written again: every line of code the terminal's copy has is in the library's.
#[test]
fn the_moved_code_is_the_terminals_line_for_line() {
    // the form model: the whole file
    match source("src/tui/lab_form.rs").filter(|s| s.contains("pub fn kind_of(key: &str, s: &Value) -> Kind {")) {
        Some(theirs) => {
            let ours = source("src/ops/form.rs").unwrap();
            let missing = lines_missing(&theirs, &ours, &[]);
            // (the one line that changed: the file a form is saved as is built by `form::file`)
            assert_eq!(missing, [r#"json!({"schema": FORM_SCHEMA, "op": self.op, "arguments": self.partial()})"#], "src/ops/form.rs lacks lines of src/tui/lab_form.rs");
        }
        None => skip_moved("the form model"),
    }
    // the shaping of results: the adapters and the summary (the drawing stays in the terminal)
    match source("src/tui/lab_render.rs").filter(|s| s.contains("// ---- small readers") && s.contains("// ---- drawing")) {
        Some(theirs) => {
            let ours = source("src/ops/view.rs").unwrap();
            let part = |from: &str, to: &str| {
                let s = &theirs[theirs.find(from).unwrap_or_else(|| panic!("{from}"))..];
                s[..s.find(to).unwrap_or_else(|| panic!("{to}"))].to_string()
            };
            let glyphs = [("glyph::NEWLINE", "NEWLINE"), ("glyph::REMOVE", "REMOVE")];
            assert_eq!(lines_missing(&part("// ---- small readers", "// ---- the view ----"), &ours, &glyphs), Vec::<String>::new(), "src/ops/view.rs lacks lines of the adapters of src/tui/lab_render.rs");
            assert_eq!(lines_missing(&part("// ---- the summary ----", "// ---- drawing ----"), &ours, &glyphs), Vec::<String>::new(), "src/ops/view.rs lacks lines of the summary of src/tui/lab_render.rs");
            // the schemas with a renderer of their own, and the kinds of section each gets
            let table = part("pub const ADAPTERS: &[(&str, &str, Adapter)] = &[", "];");
            let theirs: Vec<(String, String)> = table.lines().filter(|l| l.trim().starts_with("(\"")).map(|l| literals(l)).map(|l| (l[0].clone(), l[1].split(' ').map(|w| match w { "side" => "text_pair", "strip" => "tokens", other => other }).collect::<Vec<_>>().join(" "))).collect();
            assert_eq!(theirs, view::ADAPTERS.iter().map(|(schema, kinds, _)| (schema.to_string(), kinds.to_string())).collect::<Vec<_>>());
        }
        None => skip_moved("the shaping of results"),
    }
    // the line that says how a model is quantised
    match source("src/tui/models_panel.rs").filter(|s| s.contains("let mut feats = Vec::new();")) {
        Some(theirs) => {
            let part = &theirs[theirs.find("let mut feats = Vec::new();").unwrap()..];
            let part = &part[..part.find("kv(&mut lines, \"quant\"").expect("the quant line")];
            assert_eq!(lines_missing(part, &source("src/ops/model_ops.rs").unwrap(), &[]), Vec::<String>::new(), "src/ops/model_ops.rs lacks lines of the quant line of src/tui/models_panel.rs");
            assert!(theirs.contains(r#"Support::Unsupported(_) => (format!("{} unsup", glyph::REMOVE), Role::Error),"#) && theirs.contains(r#"Support::Warn(_) => (format!("! {}", e.tag()), Role::Warn),"#), "the badge of a model");
        }
        None => skip_moved("the figures of a model"),
    }
}

// ---- the docs ----------------------------------------------------------------------------------------

/// The block of a page between its `snapshot:NAME` comments.
fn doc_block(page: &str, name: &str) -> Option<String> {
    let text = source(page)?;
    let (open, close) = (format!("<!-- snapshot:{name} -->\n"), format!("<!-- /snapshot:{name} -->"));
    let from = text.find(&open)? + open.len();
    Some(text[from..from + text[from..].find(&close)?].to_string())
}

/// The cells of a row of a Markdown table.
fn cells(row: &str) -> Vec<String> {
    row.trim().trim_start_matches('|').trim_end_matches('|').split(" | ").map(|c| c.trim().replace("\\<", "<").replace("\\|", "|")).collect()
}

/// The tables of the docs that list groups, keys and menus hold what `describe` returns:
/// the group table can be written from it to the letter, every line of the key reference
/// is an action's, and every entry of the menu tables is an entry of the action table (and
/// every entry of the action table is in them).
#[test]
fn the_docs_tables_hold_nothing_describe_does_not() {
    let mut d = pinned_in_process("docs-tables");
    let described = describe(&mut d, &["actions", "ops", "groups", "themes"], None);
    let actions = described["actions"].as_array().unwrap();
    // the lab's groups: the table, written from `ops` and `groups`
    match doc_block("docs/tui-lab.md", "lab-groups") {
        Some(block) => {
            let mut want = String::from("| Group | Operations |\n|---|---|\n");
            for (g, name) in strs(&described["groups"]).iter().enumerate() {
                let ops: Vec<String> = described["ops"].as_array().unwrap().iter().filter(|o| o["group"] == g).map(|o| format!("`{}`{}", o["name"].as_str().unwrap(), if o["kind"] == "job" { " (job)" } else { "" })).collect();
                want.push_str(&format!("| {name} | {} |\n", ops.join(", ")));
            }
            assert_eq!(block, want, "docs/tui-lab.md: the table of the lab's groups is not what describe returns");
        }
        None => println!("SKIP(docs): docs/tui-lab.md has no lab-groups block"),
    }
    // the key reference: every line is the help of an action, under the keys it shows
    match doc_block("docs/tui.md", "key-reference") {
        Some(block) => {
            let rows: Vec<Vec<String>> = block.lines().filter(|l| l.starts_with("| ") && !l.starts_with("| Keys") && !l.starts_with("|---")).map(cells).collect();
            assert!(rows.len() > 40, "the key reference of docs/tui.md");
            for r in &rows {
                // (the docs set every key in its own backticks: `↑` `↓` for the table's ↑↓)
                let keys = r[0].replace(['`', ' '], "");
                let known = actions.iter().any(|a| a["help"].as_str() == Some(r[1].as_str()) && a["shown"].as_str().map(|s| s.replace(' ', "") == keys).unwrap_or(false));
                assert!(known, "docs/tui.md, key reference: no action has the line {:?} under {keys:?}", r[1]);
            }
            // and every line an action has is there
            for a in actions.iter().filter(|a| a["help"].is_string()) {
                assert!(rows.iter().any(|r| a["help"].as_str() == Some(r[1].as_str())), "docs/tui.md, key reference: the line of {} {} is missing", a["id"], a["shown"]);
            }
        }
        None => println!("SKIP(docs): docs/tui.md has no key-reference block"),
    }
    // the menus: one section per menu of the bar
    match doc_block("docs/tui.md", "menus") {
        Some(block) => {
            let mut menu = String::new();
            let mut listed: Vec<(String, String)> = Vec::new();
            for line in block.lines() {
                if let Some(h) = line.strip_prefix("### ") {
                    menu = if h == "The view's own menu" { "Own".to_string() } else { h.to_string() };
                    assert!(ui::MENUS.contains(&menu.as_str()), "docs/tui.md: a menu called {h}");
                    continue;
                }
                if !line.starts_with("| ") || line.starts_with("| Entry") || line.starts_with("|---") {
                    continue;
                }
                let c = cells(line);
                let (entry, keys, text) = (&c[0], c[1].replace(['`', ' '], ""), c.last().unwrap());
                // the row of the action table it is: its menu, its name in the entry, its tip in the text
                // (the one entry that stands for a list, the groups of the Tools menu, has no name of its own)
                let row = actions.iter().find(|a| a["menu"].as_str() == Some(menu.as_str()) && if a["label"] == "" { entry.starts_with("one entry per group") } else { entry.contains(a["label"].as_str().unwrap()) && text.contains(a["tip"].as_str().unwrap()) });
                let row = row.unwrap_or_else(|| panic!("docs/tui.md, menu {menu}: no action is the entry {entry:?} ({text:?})"));
                assert_eq!(keys, row["shown"].as_str().unwrap().replace(' ', ""), "docs/tui.md, menu {menu}, {entry}: its key");
                if row["id"] == "tools.groups" {
                    // one entry per group that has an op
                    for g in strs(&described["groups"]) {
                        assert!(entry.contains(&g), "docs/tui.md, Tools: the group {g}");
                    }
                }
                listed.push((menu.clone(), row["id"].as_str().unwrap().to_string()));
            }
            for a in actions.iter().filter(|a| a["menu"].is_string()) {
                assert!(listed.contains(&(a["menu"].as_str().unwrap().to_string(), a["id"].as_str().unwrap().to_string())), "docs/tui.md: the menu {} has no row for {} ({})", a["menu"], a["id"], a["label"]);
            }
        }
        None => println!("SKIP(docs): docs/tui.md has no menus block"),
    }
}
