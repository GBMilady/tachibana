//! Settings and the memory guard on the bus: who may save and where a save goes, two
//! writers of one settings file, what the app remembers, the guard's named scopes, the
//! events of the topics `settings` and `resources`, and the one rule about where an op may
//! write.
//!
//! Hermetic: every context opens `tests/fixtures/root_tiny` (or a copy of it under the
//! system temp dir, where a test tries to write into a models root); a settings file is
//! always one the test wrote under its own temp dir; a spawned binary gets a `HOME` of its
//! own and none of the variables a context reads. Nothing depends on how much memory this
//! machine has free: an in-process context is on a `resources::FixedProbe`, and a spawned
//! server that loads a model is started with the documented override of the memory guard
//! (`TACHIBANA_MEM_GUARD=off`), or with an absurd headroom where a refusal is the point.

mod common;

use common::doors::{self, settle, Door, InProcess, Mcp, Outcome, Through};
use common::rows;
use serde_json::{json, Value};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;
use tachibana::bus::{self, Caller, Event};
use tachibana::ops::{self, guard, Ctx, JobCtl};
use tachibana::resources::{self, FixedProbe, Governor, GovernorConfig};
use tachibana::settings::{self, key, Settings};

const GIB: u64 = 1 << 30;

// ---- contexts that do not depend on the machine ------------------------------------------------

/// A machine with room for everything, whatever the real one has free.
fn roomy() -> Governor {
    Governor::from_env_lookup(Arc::new(FixedProbe::machine(64 * GIB, 32 * GIB, 8)), &|_| None)
}

/// A machine with a thousand bytes free and no headroom to hide behind: every plan that
/// needs memory is short, on any machine.
fn starved() -> Governor {
    let probe = Arc::new(FixedProbe::machine(64 * GIB, 1000, 8));
    Governor::new(probe, GovernorConfig { headroom_bytes: Some(0), safety_factor: 1.0, worker_overhead_bytes: 0, probe_ttl_ms: 0, ..Default::default() }, None)
}

/// The same for a spawned binary: a headroom no machine has.
const STARVED: (&str, &str) = (resources::ENV_HEADROOM_MB, "1000000000");
/// The documented override of the memory guard, for a spawned binary that loads a model.
const UNGUARDED: (&str, &str) = (resources::ENV_GUARD, "off");

/// The context of the user's own front end on `root`: every scope of `settings` is read,
/// the root is named on the command line, no variable of the environment is.
fn front_on(root: &Path, governor: Governor, mut settings: Settings) -> Arc<Ctx> {
    let ctx = Ctx::open_with(root.to_path_buf(), governor).expect("the models root opens");
    settings.capture_env(&|_| None);
    settings.outrank(key::MODELS_ROOT, json!(root.to_str().unwrap()), settings::Source::CommandLine);
    ctx.set_settings(settings);
    ctx
}

fn front(governor: Governor, settings: Settings) -> Arc<Ctx> {
    front_on(&doors::root(), governor, settings)
}

/// A door of the user's own front end on a context of the test's.
fn door_on(ctx: &Arc<Ctx>, caller: Caller, tag: &str) -> InProcess {
    InProcess::on(ctx.clone(), caller, doors::door_dir("in-process", tag))
}

fn tui() -> Caller {
    Caller::tui(doors::IN_PROCESS_CLIENT)
}

static TEMPS: AtomicUsize = AtomicUsize::new(0);

/// A directory of one test under the system temp dir, removed when the test ends, also
/// when it fails.
struct Temp(PathBuf);

impl Drop for Temp {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

impl std::ops::Deref for Temp {
    type Target = Path;
    fn deref(&self) -> &Path {
        &self.0
    }
}

/// A new, empty directory of this test.
fn temp(tag: &str) -> Temp {
    let d = std::env::temp_dir().join(format!("tachibana-settings-bus-{tag}-{}-{}", std::process::id(), TEMPS.fetch_add(1, Ordering::SeqCst)));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    Temp(d)
}

fn ok(d: &mut dyn Door, op: &str, arguments: Value) -> Value {
    let what = format!("{op} {arguments} through {}", d.name());
    d.call(op, arguments).ok(&what)
}

/// The text of a call that failed without being a usage error or a refusal of the guard.
fn failed(d: &mut dyn Door, op: &str, arguments: Value) -> String {
    match d.call(op, arguments.clone()) {
        Outcome::Failed(m) => m,
        other => panic!("{op} {arguments} through {}: expected to fail, got {other:?}", d.name()),
    }
}

fn bad_args(d: &mut dyn Door, op: &str, arguments: Value) -> String {
    match d.call(op, arguments.clone()) {
        Outcome::BadArgs(m) => m,
        other => panic!("{op} {arguments} through {}: expected a usage error, got {other:?}", d.name()),
    }
}

fn row(get: &Value, k: &str) -> Value {
    get["settings"].as_array().unwrap().iter().find(|r| r["key"] == k).unwrap_or_else(|| panic!("no row {k}")).clone()
}

fn read_json(path: &Path) -> Value {
    serde_json::from_str(&std::fs::read_to_string(path).unwrap_or_else(|e| panic!("{}: {e}", path.display()))).unwrap()
}

fn sha256(path: &Path) -> String {
    tachibana::hash::sha256_hex(&std::fs::read(path).unwrap())
}

/// Every file under a directory with its SHA-256, by path below it.
fn tree(dir: &Path) -> BTreeMap<String, String> {
    fn walk(base: &Path, at: &Path, out: &mut BTreeMap<String, String>) {
        for e in std::fs::read_dir(at).into_iter().flatten().flatten() {
            let p = e.path();
            if p.is_dir() {
                out.insert(format!("{}/", p.strip_prefix(base).unwrap().display()), String::new());
                walk(base, &p, out);
            } else {
                out.insert(p.strip_prefix(base).unwrap().display().to_string(), tachibana::hash::sha256_hex(&std::fs::read(&p).unwrap_or_default()));
            }
        }
    }
    let mut out = BTreeMap::new();
    walk(dir, dir, &mut out);
    out
}

/// A settings file as somebody's front end left it: saved values of two scopes, a profile,
/// something the app remembers, and a member this version does not know.
const FILE: &str = r#"{
  "schema": "tachibana/settings/v1",
  "values": {"sampling.temperature": 0.3, "display.theme": "night"},
  "profiles": {"base": {"extends": "builtin", "values": {"sampling.seed": 7}}},
  "tui": {"last_view": "chat"},
  "written_by": "somebody else"
}"#;

fn write_file(dir: &Path, name: &str) -> PathBuf {
    let path = dir.join(name);
    std::fs::write(&path, FILE).unwrap();
    path
}

// ---- who may save --------------------------------------------------------------------------------

/// The one place the doors differ, by design: saving is for the user's own front end. A
/// run without a settings file has nothing to write to, so the front end's change holds
/// until it exits and the answer says `not_saved`; a headless caller is refused, in the
/// same words through every headless door. And no argument makes a caller interactive.
fn saving_is_by_standing(d: &mut dyn Door) {
    let get = ok(d, "settings_get", json!({}));
    assert_eq!((get["interactive"].as_bool(), &get["save_target"]), (Some(d.interactive()), &Value::Null), "{}", d.name());
    let save = json!({"values": {"sampling.temperature": 0.2, "display.theme": "night"}, "scope": "saved"});
    let profile = json!({"op": "create", "name": "ci", "extends": "shared"});
    if d.interactive() {
        let r = ok(d, "settings_set", save);
        assert_eq!((&r["scope"], &r["set"], &r["not_saved"], r.get("saved")), (&json!("saved"), &json!({"sampling.temperature": 0.2, "display.theme": "night"}), &json!("this run has no settings file"), None), "{r}");
        assert_eq!(format!("not saved: {}", r["not_saved"].as_str().unwrap()), settings::NOT_SAVED, "the words a front end shows");
        // in force all the same, until the app exits
        let get = ok(d, "settings_get", json!({}));
        assert_eq!((&row(&get, key::TEMPERATURE)["value"], &row(&get, key::TEMPERATURE)["source"], &row(&get, key::THEME)["value"]), (&json!(0.2), &json!("saved"), &json!("night")));
        let p = ok(d, "settings_profile", profile);
        assert_eq!((&p["not_saved"], &p["change"], &p["profiles"], &p["schema"]), (&json!("this run has no settings file"), &json!({"op": "create", "name": "ci"}), &json!([{"name": "ci", "extends": "shared", "values": {}}]), &json!("lain-eval/settings_profile/v1")), "{p}");
        assert!(p["settings"].as_array().map(|rows| rows.len() == settings::DEFS.len()).unwrap_or(false), "it answers as settings_get");
    } else {
        for (op, arguments) in [("settings_set", save), ("settings_set", json!({"state": {"last_view": "chat"}})), ("settings_profile", profile)] {
            let e = failed(d, op, arguments.clone());
            assert!(e.starts_with("refused: ") && e.contains("the user's own front end") && e.contains("--settings-write"), "{op} {arguments}: {e}");
        }
        let get = ok(d, "settings_get", json!({}));
        assert_eq!((&get["session"], &get["profiles"], &row(&get, key::TEMPERATURE)["source"], get.get("state")), (&json!({}), &json!([]), &json!("builtin"), None), "nothing of a refused call is in force");
    }
    // who is interactive is the caller's door, never something a caller says of itself
    for arguments in [json!({"values": {}, "scope": "saved", "interactive": true}), json!({"values": {}, "caller": "tui"})] {
        assert!(bad_args(d, "settings_set", arguments).contains("unknown field"));
    }
    assert!(bad_args(d, "settings_profile", json!({"op": "create", "name": "x", "interactive": true})).contains("unknown field"));
    // usage errors are usage errors for everybody, whether they may save or not
    assert!(bad_args(d, "settings_set", json!({"values": {}, "scope": "process"})).contains("scope must be \"session\" or \"saved\""));
    assert!(bad_args(d, "settings_set", json!({"from": "session"})).contains("goes with scope \"saved\""));
    assert!(bad_args(d, "settings_set", json!({"keys": ["sampling.seed"]})).contains("goes with from"));
    assert!(bad_args(d, "settings_set", json!({"values": {"no.such": 1}, "scope": "saved"})).contains("is not a setting"));
    assert!(bad_args(d, "settings_set", json!({"state": {"last_view": "cellar"}})).contains("state.last_view must be one of playground"));
    assert!(bad_args(d, "settings_set", json!({"state": {"forgotten": 1}})).contains("unknown field"));
    assert!(bad_args(d, "settings_profile", json!({"op": "rename", "name": "ci"})).contains("needs `to`"));
    assert!(bad_args(d, "settings_profile", json!({"op": "burn", "name": "ci"})).contains("op must be"));
    assert!(bad_args(d, "settings_profile", json!({"op": "delete", "name": "ci", "to": "x"})).contains("to goes with rename and copy"));
    assert!(bad_args(d, "settings_profile", json!({"op": "use", "name": "ci", "extends": "shared"})).contains("go with create"));
    // a call with nothing to do does nothing, for everybody
    let nothing = ok(d, "settings_set", json!({}));
    assert_eq!((&nothing["scope"], &nothing["set"], &nothing["cleared"], nothing.get("saved"), nothing.get("not_saved")), (&json!("session"), &json!({}), &json!([]), None, None));
}

/// A control of a view sets a setting of scope `this app` for the session (the theme and
/// the density of the View menu, the arena's ask-first budget), and what the app
/// remembers reaches the ops that read it: both through the bus, both for the user's own
/// front end only. A headless caller keeps exactly what it had.
fn the_apps_own_settings_and_state(d: &mut dyn Door) {
    let slots = json!({"slots": [{"model": "tiny-dense"}, {"model": "tiny-moe"}]});
    let sub = d.dir().join("browse").join("sub");
    std::fs::create_dir_all(&sub).unwrap();
    if !d.interactive() {
        // (the refusals of before the bus, word for word)
        for (values, why) in [(json!({"display.theme": "night"}), "read by the TUI only"), (json!({"memory.arena_limit_mb": 1}), "read by the TUI only"), (json!({"memory.safety": 1.5}), "configures the run when it starts"), (json!({"memory.policy": "off"}), "resources_policy")] {
            assert!(bad_args(d, "settings_set", json!({"values": values})).contains(why), "{values}");
        }
        assert!(ok(d, "run_plan", slots).get("ask_first").is_none(), "a headless run has no ask-first budget");
        let listed = ok(d, "fs_list", json!({}));
        assert_eq!(listed["dir"], doors::root().to_str().unwrap(), "nor a place file browsers remember");
        let get = ok(d, "settings_get", json!({}));
        assert!(row(&get, key::REPORTS).get("effective").is_none() && row(&get, key::THEME)["settable"] == false && get.get("state").is_none());
        return;
    }
    // the View menu's entries are session-scoped, as the action table says
    let table = ok(d, "describe", json!({"what": ["actions"]}));
    let action = |id: &str| table["actions"].as_array().unwrap().iter().find(|a| a["id"] == id).unwrap_or_else(|| panic!("no action {id}")).clone();
    for (id, k, value) in [("view.theme", key::THEME, json!("night")), ("view.density", key::DENSITY, json!("compact"))] {
        assert_eq!(action(id)["effect"], json!({"kind": "setting", "key": k, "scope": "session"}));
        let r = ok(d, "settings_set", json!({"values": {k: value}, "scope": "session"}));
        assert_eq!((&r["set"][k], r.get("saved"), r.get("not_saved")), (&value, None, None), "{r}");
        let get = ok(d, "settings_get", json!({}));
        assert_eq!((&row(&get, k)["value"], &row(&get, k)["source"], &row(&get, k)["settable"]), (&value, &json!("session"), &json!(true)));
    }
    // what a session never sets, for anybody
    assert!(bad_args(d, "settings_set", json!({"values": {"memory.policy": "off"}})).contains("resources_policy"));
    assert!(bad_args(d, "settings_set", json!({"values": {"memory.safety": 1.5}})).contains("save it (scope \"saved\")"));
    assert!(bad_args(d, "settings_set", json!({"values": {"tui.profile": "x"}})).contains("settings_profile"));
    // the arena's ask-first budget: `run_plan` reports it as soon as the setting sets one
    assert!(ok(d, "run_plan", slots.clone()).get("ask_first").is_none());
    ok(d, "settings_set", json!({"values": {"memory.arena_limit_mb": 1}}));
    let plan = ok(d, "run_plan", slots.clone());
    assert_eq!((plan["ask_first"]["limit_bytes"].as_u64(), plan["ask_first"]["exceeded"].as_bool()), (Some(1 << 20), Some(true)), "{}", plan["ask_first"]);
    ok(d, "settings_set", json!({"values": {"memory.arena_limit_mb": null}}));
    assert!(ok(d, "run_plan", slots).get("ask_first").is_none());
    // the last slots of the arena: held for this run at once, whatever the setting says
    let first_two = |d: &mut dyn Door, start: &str| ok(d, "run_plan", json!({"start": start}))["sides"].as_array().unwrap().iter().map(|s| s["model_id"].as_str().unwrap().to_string()).collect::<Vec<_>>();
    assert_eq!(first_two(d, "last-used"), ["tiny-dense", "tiny-moe"], "nothing remembered yet");
    let r = ok(d, "settings_set", json!({"state": {"arena_slots": ["tiny-moe", "tiny-dense"]}}));
    assert_eq!((&r["state"], r.get("saved"), r.get("not_saved")), (&json!({"arena_slots": ["tiny-moe", "tiny-dense"]}), None, None), "held, and nothing asks for it to be kept: {r}");
    assert_eq!(first_two(d, "last-used"), ["tiny-moe", "tiny-dense"]);
    assert_eq!(first_two(d, "first-two"), ["tiny-dense", "tiny-moe"]);
    // once the setting asks for it, it is something to save (here: nowhere to save it)
    ok(d, "settings_set", json!({"values": {"arena.start_slots": "last-used"}}));
    let r = ok(d, "settings_set", json!({"state": {"arena_slots": ["tiny-moe"]}}));
    assert_eq!(r["not_saved"], "this run has no settings file", "{r}");
    // where file browsers open: the last directory one was in
    assert_eq!(ok(d, "fs_list", json!({}))["dir"], doors::root().to_str().unwrap());
    ok(d, "settings_set", json!({"values": {"paths.browse": "last"}}));
    ok(d, "settings_set", json!({"state": {"browse_dir": sub.to_str().unwrap(), "last_view": "lab"}}));
    let listed = ok(d, "fs_list", json!({}));
    assert_eq!(std::fs::canonicalize(listed["dir"].as_str().unwrap()).unwrap(), std::fs::canonicalize(&sub).unwrap(), "{listed}");
    let get = ok(d, "settings_get", json!({}));
    assert_eq!(get["state"], json!({"arena_slots": ["tiny-moe"], "browse_dir": sub.to_str().unwrap(), "last_view": "lab"}));
    // the default places of the front end, resolved once, in the library
    assert_eq!((row(&get, key::REPORTS)["effective"].as_str(), row(&get, key::FLAGS)["effective"].as_str()), (doors::root().join("reports").to_str(), doors::root().join("flags").to_str()));
    assert!(!doors::root().join("reports").exists() && !doors::root().join("flags").exists(), "saying where is not making it");
}

/// A call that changed settings says so once on the topic `settings`; one that changed
/// nothing says nothing.
fn settings_changes_are_announced(d: &mut dyn Door) {
    let topic = [bus::TOPIC_SETTINGS];
    ok(d, "settings_set", json!({"values": {"sampling.max_tokens": 3, "sampling.top_p": 0.5}}));
    // the same again, a clear of nothing, a read, an empty call: nothing to say
    ok(d, "settings_set", json!({"values": {"sampling.max_tokens": 3}}));
    ok(d, "settings_set", json!({"values": {"sampling.seed": null}}));
    ok(d, "settings_get", json!({}));
    ok(d, "settings_set", json!({}));
    ok(d, "settings_set", json!({"values": {"sampling.max_tokens": null}}));
    let seen = d.events(&topic, &|e| e.data["keys"] == json!(["sampling.max_tokens"]));
    assert_eq!(seen.iter().map(|e| (e.topic.as_str(), e.kind, e.data.clone())).collect::<Vec<_>>(), [(bus::TOPIC_SETTINGS, "changed", json!({"keys": ["sampling.max_tokens", "sampling.top_p"], "scope": "session"})), (bus::TOPIC_SETTINGS, "changed", json!({"keys": ["sampling.max_tokens"], "scope": "session"}))], "{}", d.name());
    if d.interactive() {
        ok(d, "settings_set", json!({"values": {"display.theme": "silver"}, "scope": "saved"}));
        ok(d, "settings_set", json!({"values": {"display.theme": "silver"}, "scope": "saved"}));
        ok(d, "settings_set", json!({"scope": "saved", "from": "session", "keys": ["sampling.top_p", "sampling.seed"]}));
        ok(d, "settings_set", json!({"state": {"last_view": "arena"}}));
        ok(d, "settings_set", json!({"state": {"last_view": "arena"}}));
        ok(d, "settings_profile", json!({"op": "create", "name": "a"}));
        ok(d, "settings_profile", json!({"op": "rename", "name": "a", "to": "b"}));
        ok(d, "settings_profile", json!({"op": "use", "name": "b"}));
        ok(d, "settings_profile", json!({"op": "use", "name": "b"}));
        ok(d, "settings_set", json!({"values": {"tui.profile": null}, "scope": "saved"}));
        let seen = d.events(&topic, &|e| e.data["keys"] == json!(["tui.profile"]));
        assert_eq!(
            seen.iter().map(|e| e.data.clone()).collect::<Vec<_>>(),
            [
                json!({"keys": ["display.theme"], "scope": "saved"}),
                json!({"keys": ["sampling.top_p"], "scope": "saved"}),
                json!({"keys": ["state.last_view"], "scope": "session"}),
                json!({"keys": ["profiles.a"], "scope": "saved"}),
                json!({"keys": ["profiles.a", "profiles.b"], "scope": "saved"}),
                json!({"keys": ["profiles.b", "tui.profile"], "scope": "saved"}),
                json!({"keys": ["tui.profile"], "scope": "saved"}),
            ]
        );
    }
}

/// What a settings list shows beyond the value in force is in the answer, so that no
/// front end works it out: the value a change starts from and whether a reset would take
/// anything away, who reads a setting and in what order it is overridden, the groups with
/// what each is for, the setting's own row beside what the memory guard and the context
/// have in force, what a new profile would hold; and `settings_set {get}` answers with the
/// settings as they are after the change.
fn a_settings_list_needs_no_arithmetic(d: &mut dyn Door) {
    let get = ok(d, "settings_get", json!({}));
    let groups: Vec<Value> = settings::GROUPS.iter().map(|g| json!({"name": g.label(), "about": g.about()})).collect();
    assert_eq!((&get["groups"], &get["groups"][0]), (&json!(groups), &json!({"name": "Sampling", "about": "what a new session starts with"})), "{}", d.name());
    assert_eq!(get["profile_seed"], json!({"count": 0, "keys": []}), "{}: nothing is set that a profile would hold", d.name());
    for r in get["settings"].as_array().unwrap() {
        let def = settings::def(r["key"].as_str().unwrap()).unwrap();
        assert!(r.get("base").is_some() && r["set"].is_boolean(), "{}: {r}", d.name());
        assert_eq!((r["applies"].as_str(), &r["order"]), (Some(def.scope.applies()), &json!(def.order())), "{}: {}", d.name(), def.key);
        assert_eq!(r["order"].as_array().unwrap().last(), Some(&json!("the built-in")));
        let resolved = [key::MEM_POLICY, key::MEM_HEADROOM_MB, key::MEM_SAFETY, key::MODELS_ROOT].contains(&def.key);
        assert_eq!(r.get("setting").is_some(), resolved, "{}: {}", d.name(), def.key);
    }
    let t = row(&get, key::TEMPERATURE);
    assert_eq!((&t["base"], &t["set"]), (&json!(0.7), &json!(false)), "{}: {t}", d.name());
    // the memory policy: the row is what the guard has in force for this caller, the
    // setting's own row is beside it
    let policy = row(&get, key::MEM_POLICY);
    let def = settings::def(key::MEM_POLICY).unwrap();
    assert_eq!(policy["setting"], json!({"value": def.default_value(), "shown": def.show(&def.default_value()), "source": "builtin", "from": "built in"}), "{}: {policy}", d.name());
    assert_eq!((&policy["base"], &policy["set"]), (&def.default_value(), &json!(false)));
    assert!(policy["order"].as_array().unwrap().contains(&json!("the session")), "{}", policy["order"]);

    // a session value: the change starts from it, a reset would take it away, and a
    // profile made now would hold it; the answer has the settings as they are now
    let r = ok(d, "settings_set", json!({"values": {"sampling.temperature": 0.3}, "scope": "session", "get": true}));
    let after = ok(d, "settings_get", json!({}));
    let t = row(&r["get"], key::TEMPERATURE);
    assert_eq!((&t["base"], &t["set"], &t["value"], &t["source"]), (&json!(0.3), &json!(true), &json!(0.3), &json!("session")), "{}: {t}", d.name());
    for part in ["settings", "session", "profile_seed", "groups", "profiles", "problems", "mode", "interactive"] {
        assert_eq!(r["get"][part], after[part], "{}: `get` is what settings_get answers now ({part})", d.name());
    }
    assert_eq!(after["profile_seed"], json!({"count": 1, "keys": ["sampling.temperature"]}), "{}", d.name());
    assert_eq!((&r["session"], &r["set"]), (&json!({"sampling.temperature": 0.3}), &json!({"sampling.temperature": 0.3})), "the answer is otherwise what it was");
    let plain = ok(d, "settings_set", json!({"values": {"sampling.temperature": null}, "scope": "session"}));
    assert!(plain.get("get").is_none() && ok(d, "settings_set", json!({"get": false})).get("get").is_none(), "{}: only when asked for", d.name());
    bad_args(d, "settings_set", json!({"get": "yes"}));
}

door_tests! {
    save_permission => saving_is_by_standing,
    app_settings_and_state => the_apps_own_settings_and_state,
    settings_events => settings_changes_are_announced,
    settings_list => a_settings_list_needs_no_arithmetic,
}

/// The setting's own row beside what is in force, and the value a change starts from when
/// something outranks the file: with a models root saved in the file, another one in the
/// environment, and the root this run really opened.
#[test]
fn the_row_of_a_setting_beside_what_is_in_force() {
    let dir = temp("own-row");
    let file = dir.join("front.json");
    std::fs::write(&file, r#"{"schema": "tachibana/settings/v1", "values": {"paths.models_root": "/saved/root", "sampling.top_p": 0.5}, "profiles": {"lean": {"extends": "shared", "values": {"sampling.top_p": 0.8}}}, "tui": {"profile": "lean"}}"#).unwrap();
    let mut st = Settings::load(&file, None).unwrap();
    st.capture_env(&|name| (name == "LAIN_MODELS_ROOT").then(|| "/from/the/environment".to_string()));
    let ctx = Ctx::open_with(doors::root(), roomy()).unwrap();
    ctx.set_settings(st);
    let mut d = door_on(&ctx, tui(), "own-row");
    let get = ok(&mut d, "settings_get", json!({}));
    let root = row(&get, key::MODELS_ROOT);
    // in force: the root this run opened; the setting: what the environment says, with
    // the file's value beside it; a change starts from the file's
    assert_eq!((root["value"].as_str(), root["source"].as_str()), (doors::root().to_str(), Some("environment")), "{root}");
    assert_eq!(root["setting"], json!({"value": "/from/the/environment", "shown": "/from/the/environment", "source": "environment", "from": "environment", "saved": "/saved/root"}), "{root}");
    assert_eq!((&root["base"], &root["set"]), (&json!("/saved/root"), &json!(true)));
    // a profile outranks the file: the change still starts from the file's value
    let top_p = row(&get, key::TOP_P);
    assert_eq!((&top_p["value"], &top_p["source"], &top_p["saved"], &top_p["base"], &top_p["set"]), (&json!(0.8), &json!("profile"), &json!(0.5), &json!(0.5), &json!(true)), "{top_p}");
    assert!(top_p.get("setting").is_none());
    // the profile in use is where a change of it starts
    let profile = row(&get, key::PROFILE);
    assert_eq!((&profile["base"], &profile["set"]), (&json!("lean"), &json!(true)), "{profile}");
    // what a profile made now would hold: the values that are set (the root the file
    // saves, not the one the environment names), said without making the profile
    let seed = &get["profile_seed"];
    assert_eq!((seed["count"].as_u64(), seed["keys"].as_array().map(|k| k.len())), (Some(2), Some(2)), "{seed}");
    let made = ok(&mut d, "settings_profile", json!({"op": "create", "name": "now", "from": "effective"}));
    let now = made["profiles"].as_array().unwrap().iter().find(|p| p["name"] == "now").unwrap().clone();
    assert_eq!(now["values"], json!({"paths.models_root": "/saved/root", "sampling.top_p": 0.8}), "{now}");
    let mut keys: Vec<&str> = seed["keys"].as_array().unwrap().iter().filter_map(|k| k.as_str()).collect();
    keys.sort();
    assert_eq!(keys, now["values"].as_object().unwrap().keys().map(|k| k.as_str()).collect::<Vec<_>>(), "the seed is what the profile is made of");
}

/// With a settings file: the user's own front end writes it, through `settings_set` and
/// through `settings_profile`; an MCP server on the same kind of file is refused unless it
/// was started with `--settings-write`; a direct `ops::run_op` is nobody's front end.
#[test]
fn settings_save_needs_an_interactive_caller() {
    let dir = temp("save");
    let file = write_file(&dir, "front.json");
    let path = file.to_str().unwrap().to_string();
    let ctx = front(roomy(), Settings::load(&file, None).unwrap());
    let mut d = door_on(&ctx, tui(), "save");
    let d = &mut d;

    // what the front end is told about itself
    let get = ok(d, "settings_get", json!({}));
    assert_eq!((&get["interactive"], &get["save_target"], &get["state"], &get["mode"]), (&json!(true), &json!(path), &json!({"last_view": "chat"}), &json!("shared")));
    // saved: written at once, with everything else in the file as it was
    let flags = dir.join("my-flags");
    let values = json!({"sampling.top_p": 0.5, "display.density": "compact", "memory.policy": "warn", "paths.flags": flags.to_str().unwrap()});
    let r = ok(d, "settings_set", json!({"values": values, "scope": "saved"}));
    assert_eq!((&r["saved"], &r["set"], r.get("not_saved")), (&json!({"path": path, "sha256": sha256(&file), "written": true}), &values, None), "{r}");
    let on_disk = read_json(&file);
    assert_eq!(on_disk["values"], json!({"sampling.temperature": 0.3, "display.theme": "night", "sampling.top_p": 0.5, "display.density": "compact", "memory.policy": "warn", "paths.flags": flags.to_str().unwrap()}));
    assert_eq!((&on_disk["written_by"], &on_disk["profiles"]["base"]["values"], &on_disk["tui"]), (&json!("somebody else"), &json!({"sampling.seed": 7}), &json!({"last_view": "chat"})));
    // in force at once, the memory guard included: it is a saved setting like any other
    let res = ok(d, "resources", json!({}));
    assert_eq!((&res["effective_policy"], &res["effective_scope"]), (&json!("warn"), &json!("settings")));
    let get = ok(d, "settings_get", json!({}));
    assert_eq!((row(&get, key::FLAGS)["effective"].as_str(), row(&get, key::REPORTS)["effective"].as_str(), &get["sha256"]), (flags.to_str(), doors::root().join("reports").to_str(), &json!(sha256(&file))));
    // what the file already says is not written again
    let before = std::fs::read(&file).unwrap();
    let again = ok(d, "settings_set", json!({"values": values, "scope": "saved"}));
    assert_eq!((&again["saved"]["written"], std::fs::read(&file).unwrap() == before), (&json!(false), true));
    // null puts a key back to its default: it leaves the file
    let r = ok(d, "settings_set", json!({"values": {"sampling.top_p": null, "memory.policy": null}, "scope": "saved"}));
    assert_eq!((&r["cleared"], &r["saved"]["written"]), (&json!(["memory.policy", "sampling.top_p"]), &json!(true)));
    assert!(read_json(&file)["values"].get("sampling.top_p").is_none() && ok(d, "resources", json!({}))["effective_scope"] == "default");

    // "save these as my defaults": the action's own arguments, from the table
    let table = ok(d, "describe", json!({"what": ["actions"]}));
    let save_these = table["actions"].as_array().unwrap().iter().find(|a| a["id"] == "sampling.save").expect("the action")["effect"].clone();
    assert_eq!((&save_these["kind"], &save_these["op"]), (&json!("op"), &json!("settings_set")));
    ok(d, "settings_set", json!({"values": {"sampling.temperature": 1.1, "tui.pace": true, "display.hints": false}}));
    let r = ok(d, "settings_set", save_these["arguments"].clone());
    assert_eq!((&r["kept"], &r["session"], &r["saved"]["written"]), (&json!(["sampling.temperature", "tui.pace"]), &json!({"display.hints": false}), &json!(true)), "the sampling values of the session, and no other: {r}");
    let on_disk = read_json(&file);
    assert_eq!((&on_disk["values"]["sampling.temperature"], &on_disk["values"]["tui.pace"], on_disk["values"].get("display.hints")), (&json!(1.1), &json!(true), None));
    // left out, `keys` is every key the session holds
    let r = ok(d, "settings_set", json!({"scope": "saved", "from": "session"}));
    assert_eq!((&r["kept"], &r["session"], &read_json(&file)["values"]["display.hints"]), (&json!(["display.hints"]), &json!({}), &json!(false)));

    // profiles: made from what is set now, copied, renamed, used, deleted
    let p = ok(d, "settings_profile", json!({"op": "create", "name": "ci", "extends": "shared", "from": "effective"}));
    assert_eq!((&p["change"], &p["saved"]), (&json!({"op": "create", "name": "ci"}), &json!({"path": path, "sha256": sha256(&file), "written": true})));
    assert_eq!(read_json(&file)["profiles"]["ci"], json!({"extends": "shared", "values": {"sampling.temperature": 1.1}}), "the shared and profile settings that are set, not the app's own");
    assert_eq!(p["profile"], Value::Null, "making a profile does not put it in use");
    ok(d, "settings_profile", json!({"op": "copy", "name": "ci", "to": "ci-2"}));
    let p = ok(d, "settings_profile", json!({"op": "rename", "name": "ci-2", "to": "nightly"}));
    assert_eq!((&p["change"], p["profiles"].as_array().unwrap().iter().map(|x| x["name"].as_str().unwrap()).collect::<Vec<_>>()), (&json!({"op": "rename", "name": "ci-2", "to": "nightly"}), vec!["base", "ci", "nightly"]));
    let p = ok(d, "settings_profile", json!({"op": "use", "name": "nightly"}));
    assert_eq!((&p["profile"], &p["mode"], &row(&p, key::PROFILE)["source"], &read_json(&file)["tui"]["profile"]), (&json!("nightly"), &json!("profile"), &json!("saved"), &json!("nightly")), "the front end's choice is stored");
    let p = ok(d, "settings_profile", json!({"op": "delete", "name": "nightly"}));
    assert_eq!((&p["profile"], &read_json(&file)["tui"]["profile"], read_json(&file)["profiles"].get("nightly")), (&Value::Null, &Value::Null, None));
    // the profile row is a saved setting too: a profile, or none
    ok(d, "settings_set", json!({"values": {"tui.profile": "ci"}, "scope": "saved"}));
    assert_eq!((&ok(d, "settings_get", json!({}))["profile"], &read_json(&file)["tui"]["profile"]), (&json!("ci"), &json!("ci")));
    ok(d, "settings_set", json!({"values": {"tui.profile": null}, "scope": "saved"}));
    assert_eq!((&ok(d, "settings_get", json!({}))["profile"], &read_json(&file)["tui"]["profile"]), (&Value::Null, &Value::Null));
    for (arguments, why) in [
        (json!({"op": "create", "name": "ci"}), "there is a profile \"ci\" already"),
        (json!({"op": "create", "name": "shared"}), "cannot be a profile name"),
        (json!({"op": "use", "name": "nobody"}), "no profile \"nobody\""),
        (json!({"op": "rename", "name": "nobody", "to": "x"}), "no profile \"nobody\""),
        (json!({"op": "copy", "name": "ci", "to": "base"}), "there is a profile \"base\" already"),
        (json!({"op": "delete", "name": "nobody"}), "no profile \"nobody\""),
    ] {
        assert!(bad_args(d, "settings_profile", arguments.clone()).contains(why), "{arguments}");
    }
    assert!(bad_args(d, "settings_set", json!({"values": {"tui.profile": "nobody"}, "scope": "saved"})).contains("no profile \"nobody\""));

    // a direct ops::run_op on the very same context is nobody's front end
    let at_rest = std::fs::read(&file).unwrap();
    for (op, arguments) in [("settings_set", json!({"values": {"sampling.top_p": 0.4}, "scope": "saved"})), ("settings_set", json!({"state": {"last_view": "lab"}})), ("settings_profile", json!({"op": "delete", "name": "ci"}))] {
        let e = ops::run_op(&ctx, op, arguments, &JobCtl::new("bare")).expect_err("refused");
        assert!(!ops::is_bad_args(&e) && format!("{e:#}").starts_with("refused: "), "{op}: {e:#}");
    }
    assert!(format!("{:#}", ops::run_op(&ctx, "settings_set", json!({"values": {"display.theme": "silver"}}), &JobCtl::new("bare")).unwrap_err()).contains("read by the TUI only"));
    let bare = ops::run_op(&ctx, "settings_get", json!({}), &JobCtl::new("bare")).unwrap();
    assert_eq!((&bare["interactive"], &bare["save_target"], &row(&bare, key::THEME)["settable"]), (&json!(false), &Value::Null, &json!(false)));
    assert_eq!(std::fs::read(&file).unwrap(), at_rest);
    drop(ctx);

    // an MCP server on a file of the same kind, without the flag: its rules have not changed
    let theirs = write_file(&dir, "headless.json");
    let theirs_path = theirs.to_str().unwrap().to_string();
    {
        let mut m = Mcp::start("save-plain", &["--settings", &theirs_path], &[]);
        let get = ok(&mut m, "settings_get", json!({}));
        assert_eq!((&get["interactive"], &get["save_target"], &get["write_allowed"], get.get("state"), &get["mode"]), (&json!(false), &Value::Null, &json!(false), None, &json!("shared")));
        assert!(get["settings"].as_array().unwrap().iter().all(|r| r.get("effective").is_none()), "a headless run has no default place to write");
        for (op, arguments) in [("settings_set", json!({"values": {"sampling.top_p": 0.4}, "scope": "saved"})), ("settings_set", json!({"scope": "saved", "from": "session"})), ("settings_set", json!({"state": {"arena_slots": []}})), ("settings_profile", json!({"op": "delete", "name": "base"})), ("settings_profile", json!({"op": "use", "name": "base"}))] {
            assert!(failed(&mut m, op, arguments.clone()).starts_with("refused: "), "{op} {arguments}");
        }
        assert!(bad_args(&mut m, "settings_set", json!({"values": {"display.theme": "silver"}})).contains("read by the TUI only"));
        assert_eq!(ok(&mut m, "settings_set", json!({"values": {"sampling.top_p": 0.4}}))["session"], json!({"sampling.top_p": 0.4}), "its session is its own, as ever");
        assert_eq!(m.close(), 0);
    }
    assert_eq!(std::fs::read_to_string(&theirs).unwrap(), FILE, "a refused save wrote nothing");
    // started with --settings-write, it saves to the file it was started on
    {
        let mut m = Mcp::start("save-trusted", &["--settings", &theirs_path, "--settings-write"], &[]);
        let get = ok(&mut m, "settings_get", json!({}));
        assert_eq!((&get["interactive"], &get["save_target"], &get["write_allowed"]), (&json!(false), &json!(theirs_path), &json!(true)));
        let r = ok(&mut m, "settings_set", json!({"values": {"sampling.temperature": 0.9, "display.theme": "silver"}, "scope": "saved"}));
        assert_eq!(r["saved"], json!({"path": theirs_path, "sha256": sha256(&theirs), "written": true}));
        let on_disk = read_json(&theirs);
        assert_eq!((&on_disk["values"], &on_disk["written_by"], &on_disk["tui"]), (&json!({"sampling.temperature": 0.9, "display.theme": "silver"}), &json!("somebody else"), &json!({"last_view": "chat"})));
        ok(&mut m, "settings_profile", json!({"op": "create", "name": "agent", "extends": "shared"}));
        let used = ok(&mut m, "settings_profile", json!({"op": "use", "name": "agent"}));
        assert_eq!((&used["profile"], &used["mode"], &used["saved"]["written"]), (&json!("agent"), &json!("profile"), &json!(false)), "{}", used["saved"]);
        let on_disk = read_json(&theirs);
        assert_eq!((&on_disk["profiles"]["agent"], &on_disk["tui"]), (&json!({"extends": "shared", "values": {}}), &json!({"last_view": "chat"})), "a headless run does not store the profile it uses as the app's");
        // the flag is about saving: what a headless run reads is what it read before
        assert!(bad_args(&mut m, "settings_set", json!({"values": {"display.theme": "night"}})).contains("read by the TUI only"));
        assert_eq!(m.close(), 0);
    }
    // the flag without a file: no place is ever picked
    {
        let mut m = Mcp::start("save-nowhere", &["--settings-write"], &[]);
        let r = ok(&mut m, "settings_set", json!({"values": {"sampling.temperature": 0.9}, "scope": "saved"}));
        assert_eq!((&r["not_saved"], &ok(&mut m, "settings_get", json!({}))["save_target"]), (&json!("this run has no settings file"), &Value::Null));
        let home = m.dir().join("home");
        assert_eq!(m.close(), 0);
        assert!(tree(&home).keys().all(|k| k.ends_with('/')), "a run without a settings file made one: {:?}", tree(&home));
    }
}

// ---- two writers ---------------------------------------------------------------------------------

/// Two front ends on one settings file (a terminal and a browser as two processes), and a
/// trusted MCP server as a third: each save lays what that run changed over the file as it
/// is then, so nobody undoes anybody. A file that has become unreadable is not written
/// over.
#[test]
fn two_writers_do_not_undo_each_other() {
    let dir = temp("writers");
    let file = write_file(&dir, "settings.json");
    let path = file.to_str().unwrap().to_string();
    let (terminal, browser) = (front(roomy(), Settings::load(&file, None).unwrap()), front(roomy(), Settings::load(&file, None).unwrap()));
    let (mut a, mut b) = (door_on(&terminal, tui(), "writer-a"), door_on(&browser, Caller::web("window-1"), "writer-b"));
    let saved = |d: &mut InProcess, values: Value| {
        let r = ok(d, "settings_set", json!({"values": values, "scope": "saved"}));
        assert_eq!(r["saved"]["written"], true, "{r}");
    };
    saved(&mut a, json!({"sampling.temperature": 1.5, "display.start_view": "last"}));
    saved(&mut b, json!({"display.theme": "silver", "sampling.max_tokens": 64}));
    ok(&mut b, "settings_profile", json!({"op": "create", "name": "b-made"}));
    let r = ok(&mut a, "settings_set", json!({"state": {"last_view": "arena"}}));
    assert_eq!(r["saved"]["written"], true, "the setting asks for the last view to be kept: {r}");
    saved(&mut a, json!({"sampling.top_p": 0.6, "display.theme": null}));
    let on_disk = read_json(&file);
    assert_eq!(on_disk["values"], json!({"sampling.temperature": 1.5, "display.start_view": "last", "sampling.max_tokens": 64, "sampling.top_p": 0.6}), "each key is whoever wrote it last; a reset is a write too");
    assert_eq!((&on_disk["profiles"]["b-made"], &on_disk["profiles"]["base"]["values"], &on_disk["tui"], &on_disk["written_by"]), (&json!({"extends": "builtin", "values": {}}), &json!({"sampling.seed": 7}), &json!({"last_view": "arena"}), &json!("somebody else")));
    // a running app does not notice the other's save until it starts again
    let seen_by_b = ok(&mut b, "settings_get", json!({}));
    assert_eq!((&row(&seen_by_b, key::TEMPERATURE)["value"], &row(&seen_by_b, key::THEME)["value"]), (&json!(0.3), &json!("silver")));
    // and its next save still leaves the other's keys alone
    saved(&mut b, json!({"chat.reply_cap": 64}));
    assert_eq!((&read_json(&file)["values"]["sampling.temperature"], &read_json(&file)["values"]["chat.reply_cap"], read_json(&file)["values"].get("display.theme")), (&json!(1.5), &json!(64), None));
    // a third writer in another process
    {
        let mut m = Mcp::start("writer-c", &["--settings", &path, "--settings-write"], &[]);
        assert_eq!(ok(&mut m, "settings_set", json!({"values": {"threads.default": 2}, "scope": "saved"}))["saved"]["written"], true);
        assert_eq!(m.close(), 0);
    }
    saved(&mut a, json!({"sampling.seed": 11}));
    let values = read_json(&file)["values"].clone();
    assert_eq!(values, json!({"sampling.temperature": 1.5, "display.start_view": "last", "sampling.max_tokens": 64, "sampling.top_p": 0.6, "chat.reply_cap": 64, "threads.default": 2, "sampling.seed": 11}));
    assert_eq!(std::fs::read_dir(&*dir).unwrap().count(), 1, "no temporary file is left beside it");

    // the file became something else meanwhile: it is not written over, and the answer says why
    std::fs::write(&file, "{ somebody's notes").unwrap();
    let r = ok(&mut a, "settings_set", json!({"values": {"sampling.top_p": 0.7}, "scope": "saved"}));
    assert!(r.get("saved").is_none() && r["not_saved"].as_str().unwrap().contains("not valid JSON") && r["not_saved"].as_str().unwrap().contains("left as it is"), "{r}");
    assert_eq!(std::fs::read_to_string(&file).unwrap(), "{ somebody's notes");
    assert_eq!(row(&ok(&mut a, "settings_get", json!({})), key::TOP_P)["value"], 0.7, "in force for this run all the same");
    // once it is gone, the next save makes it again, with what this run still has to write
    std::fs::remove_file(&file).unwrap();
    saved(&mut a, json!({"sampling.max_tokens": 32}));
    assert_eq!(read_json(&file), json!({"schema": settings::SCHEMA, "values": {"sampling.top_p": 0.7, "sampling.max_tokens": 32}, "profiles": {}, "tui": {}}));
}

// ---- the memory guard's scopes -----------------------------------------------------------------

/// The answers of the memory-guard dialog, taken from the table every front end reads:
/// "this session" lifts the guard for the scope the dialog names, for that client, and for
/// nothing else; "this run" for one call; "until exit" for everybody; and a client that
/// goes takes its scopes with it.
#[test]
fn memory_guard_scopes() {
    let ctx = front(starved(), Settings::builtin());
    let scoped = |client: Caller, scope: Option<&str>, tag: &str| {
        door_on(
            &ctx,
            match scope {
                Some(s) => client.in_scope(s),
                None => client,
            },
            tag,
        )
    };
    let (mut own, mut arena, mut lab, mut other) = (scoped(tui(), None, "scopes"), scoped(tui(), Some("arena"), "scopes-arena"), scoped(tui(), Some("lab"), "scopes-lab"), scoped(Caller::web("window-2"), Some("arena"), "scopes-web"));
    // the dialogs, as data
    let dialogs = ok(&mut own, "describe", json!({"what": ["dialogs"]}))["dialogs"]["memory_guard"].clone();
    let choice = |dialog: &str, key: &str| dialogs[dialog].as_array().unwrap().iter().find(|c| c["key"] == key).unwrap_or_else(|| panic!("no choice {key} in {dialog}")).clone();
    let (this_session, until_exit) = (choice("arena", "2"), choice("arena", "3"));
    assert_eq!((&this_session["scope"], &this_session["effect"]), (&json!("arena"), &json!({"kind": "op", "op": "resources_policy", "arguments": {"scope": "session", "policy": "off"}})));
    assert_eq!((choice("lab", "2")["scope"].as_str(), until_exit.get("scope"), &until_exit["effect"]["arguments"]), (Some("lab"), None, &json!({"scope": "process", "policy": "off"})));
    assert_eq!(choice("arena", "1")["effect"], json!({"kind": "local", "name": "retry_without_guard"}));

    // a run that the guard refuses, whoever asks
    let run = json!({"model": "tiny-dense", "prompt": "The Wired is", "max_tokens": 2, "seed": 1});
    let refused = |d: &mut InProcess| matches!(d.call("generate", run.clone()), Outcome::Refused(_));
    for d in [&mut own, &mut arena, &mut lab, &mut other] {
        assert!(refused(d), "{:?}", d.caller);
    }
    // "this run": the common mem_guard on the call, and on that call only
    let mut once = run.clone();
    once["mem_guard"] = json!("off");
    ok(&mut arena, "generate", once);
    assert!(refused(&mut arena));
    // "this session": the call the choice names, made in the scope it names
    let mut answer = scoped(tui(), this_session["scope"].as_str(), "scopes-answer");
    let set = ok(&mut answer, this_session["effect"]["op"].as_str().unwrap(), this_session["effect"]["arguments"].clone());
    assert_eq!((&set["set"], &set["effective_policy"], &set["effective_scope"]), (&json!({"session": "arena"}), &json!("off"), &json!("session")));
    ok(&mut arena, "generate", run.clone());
    ok(&mut arena, "generate", run.clone());
    for d in [&mut own, &mut lab, &mut other] {
        assert!(refused(d), "{:?}: another scope, or another client", d.caller);
    }
    // a job queued from that scope runs under it; one from another scope does not start
    let bench = json!({"models": ["tiny-dense"], "new_tokens": 2, "repeats": 1, "warmup": 0, "seed": 1});
    assert_eq!(settle(&mut arena, "bench", bench.clone()).ok("bench in the arena")["state"], "done");
    assert!(matches!(lab.call("bench", bench), Outcome::Refused(_)));
    // what each scope is told about itself
    let policy = |d: &mut InProcess| {
        let r = ok(d, "resources", json!({}));
        (r["effective_policy"].as_str().unwrap().to_string(), r["effective_scope"].as_str().unwrap().to_string(), r["session"]["label"].as_str().unwrap().to_string())
    };
    assert_eq!(policy(&mut arena), ("off".into(), "session".into(), "arena".into()));
    assert_eq!((policy(&mut lab), policy(&mut other).0, policy(&mut own).2), (("enforce".into(), "default".into(), "lab".into()), "enforce".into(), doors::IN_PROCESS_CLIENT.to_string()));
    // "until exit" reaches every scope and every client; cleared, each is where it was
    ok(&mut other, until_exit["effect"]["op"].as_str().unwrap(), until_exit["effect"]["arguments"].clone());
    for d in [&mut own, &mut arena, &mut lab, &mut other] {
        ok(d, "generate", run.clone());
    }
    ok(&mut lab, "resources_policy", json!({"scope": "process", "policy": "clear"}));
    assert!(refused(&mut lab) && refused(&mut other) && refused(&mut own));
    ok(&mut arena, "generate", run.clone());
    // the client goes: its scopes go with it, and the answer with them
    ok(&mut other, "resources_policy", json!({"scope": "session", "policy": "off"}));
    ctx.drop_client(doors::IN_PROCESS_CLIENT);
    assert!(refused(&mut arena), "a client that comes back starts with the guard as everybody has it");
    assert_eq!(policy(&mut arena), ("enforce".into(), "default".into(), "arena".into()));
    ok(&mut other, "generate", run.clone());

    // over MCP a connection is one client with one scope, as before the bus
    let mut m = Mcp::start("scopes", &[], &[STARVED]);
    assert!(matches!(m.call("generate", run.clone()), Outcome::Refused(_)));
    assert_eq!(ok(&mut m, "resources", json!({}))["session"]["label"], bus::MCP_CLIENT);
    assert_eq!(ok(&mut m, "resources_policy", json!({"scope": "session", "policy": "off"}))["set"], json!({"session": bus::MCP_CLIENT}));
    ok(&mut m, "generate", run.clone());
    ok(&mut m, "resources_policy", json!({"scope": "session", "policy": "clear"}));
    assert!(matches!(m.call("generate", run), Outcome::Refused(_)));
    assert_eq!(m.close(), 0);
}

// ---- the books and the warnings on the event stream ----------------------------------------------

fn data_of(events: &[Event], kind: &str) -> Vec<Value> {
    events.iter().filter(|e| e.kind == kind).map(|e| e.data.clone()).collect()
}

/// The topic `resources` says when the books change (never for a call that leaves them
/// alone), with the bytes reserved as `resources` then reports them, and when a policy
/// changes: for everybody, or for one session scope.
fn the_books_are_announced(d: &mut dyn Door) {
    let topic = [bus::TOPIC_RESOURCES];
    let reserved = |d: &mut dyn Door| ok(d, "resources", json!({}))["status"]["reserved_bytes"].as_u64().unwrap();
    // calls that reserve nothing say nothing
    ok(d, "tokenize", json!({"text": "The Wired"}));
    ok(d, "settings_get", json!({}));
    assert_eq!(reserved(d), 0);
    // a model is loaded and a session held for the length of one generation
    ok(d, "generate", json!({"model": "tiny-dense", "prompt": "The Wired is", "max_tokens": 2, "seed": 1}));
    let at_rest = reserved(d);
    assert!(at_rest > 0, "the model stays loaded");
    // a marker that only this test makes: the events before it are those of the calls above
    ok(d, "resources_policy", json!({"scope": "process", "policy": "warn"}));
    let seen = d.events(&topic, &|e| e.kind == "changed" && e.data["effective_scope"] == "process");
    assert!(seen.iter().all(|e| e.topic == bus::TOPIC_RESOURCES && e.kind == "changed"), "{seen:?}");
    let changes = data_of(&seen, "changed");
    assert!(changes.len() >= 3, "a load, a session and its release at least: {changes:?}");
    for c in &changes {
        assert!(c["reserved_bytes"].is_u64() && c.get("available_bytes").is_some() && c["effective_policy"].is_string() && c["effective_scope"].is_string(), "{c}");
    }
    assert!(changes[0]["reserved_bytes"].as_u64().unwrap() > 0, "the first thing said is the first thing reserved, not the empty books: {}", changes[0]);
    assert!(changes.iter().any(|c| c["reserved_bytes"].as_u64().unwrap() > at_rest), "more was held while it ran: {changes:?}");
    let last = changes.last().unwrap();
    assert_eq!((last["reserved_bytes"].as_u64(), &last["effective_policy"], &last["effective_scope"]), (Some(at_rest), &json!("warn"), &json!("process")), "the last word is how the books are");
    for pair in changes.windows(2) {
        assert!(pair[0]["reserved_bytes"] != pair[1]["reserved_bytes"] || pair[0]["effective_policy"] != pair[1]["effective_policy"] || pair[0]["effective_scope"] != pair[1]["effective_scope"], "said twice: {}", pair[0]);
    }
    // a policy for one session scope leaves the books alone: it is said with the scope's name
    ok(d, "resources_policy", json!({"scope": "session", "policy": "off"}));
    ok(d, "resources_policy", json!({"scope": "session", "policy": "off"}));
    ok(d, "resources_policy", json!({"scope": "session", "policy": "clear"}));
    ok(d, "resources_policy", json!({"scope": "process", "policy": "clear"}));
    let seen = d.events(&topic, &|e| e.data["effective_scope"] != "process" && e.data.get("session").is_none());
    let client = d.client();
    assert_eq!(
        seen.iter().map(|e| (e.data.get("session").cloned(), e.data["effective_policy"].clone())).collect::<Vec<_>>(),
        [(Some(json!({"label": client, "policy": "off"})), json!("warn")), (Some(json!({"label": client, "policy": null})), json!("warn")), (None, seen.last().unwrap().data["effective_policy"].clone())],
        "{}",
        d.name()
    );
    // unloading gives the bytes back, and says so
    ok(d, "model_unload", json!({"all": true}));
    let seen = d.events(&topic, &|e| e.data["reserved_bytes"] == 0);
    assert_eq!(seen.last().unwrap().data["reserved_bytes"], 0);
    assert_eq!(reserved(d), 0);
}

fn pinned_in_process(tag: &str) -> InProcess {
    door_on(&front(roomy(), Settings::builtin()), tui(), tag)
}

mod books_events {
    use super::*;
    #[test]
    fn in_process() {
        the_books_are_announced(&mut pinned_in_process("books"));
    }
    #[test]
    fn mcp() {
        the_books_are_announced(&mut Mcp::start("books", &[], &[UNGUARDED]));
    }
    web_door_test!(books_events, the_books_are_announced);
}

/// A plan that goes ahead under `warn` although it does not fit is a `warning` on the topic
/// `resources`, with the assessment the result carries as `resource_warning`: the same
/// through every door.
#[test]
fn a_warning_is_an_event_through_every_door() {
    let mut starved_doors: Vec<Box<dyn Door>> = vec![Box::new(door_on(&front(starved(), Settings::builtin()), tui(), "warned")), Box::new(Mcp::start("warned", &[], &[STARVED]))];
    for d in starved_doors.iter_mut() {
        let d = d.as_mut();
        let run = json!({"model": "tiny-dense", "prompt": "The Wired is", "max_tokens": 2, "seed": 1});
        assert!(matches!(d.call("generate", run.clone()), Outcome::Refused(_)), "{}", d.name());
        let mut warned = run.clone();
        warned["mem_guard"] = json!("warn");
        let r = ok(d, "generate", warned);
        let on_result = r["resource_warning"].clone();
        assert!(on_result["message"].as_str().unwrap().contains("Going ahead because the policy is \"warn\""), "{}: {on_result}", d.name());
        let all: Vec<Value> = r.get("resource_warnings").and_then(|w| w.as_array()).cloned().unwrap_or_else(|| vec![on_result.clone()]);
        // (a marker: the warnings are before it on the stream)
        ok(d, "resources_policy", json!({"scope": "process", "policy": "warn"}));
        let seen = d.events(&[bus::TOPIC_RESOURCES], &|e| e.kind == "changed" && e.data["effective_scope"] == "process");
        let warnings = data_of(&seen, "warning");
        assert_eq!(warnings.len(), all.len(), "{}: one event per warning of the result: {warnings:?}", d.name());
        for (event, on_result) in warnings.iter().zip(&all) {
            assert_eq!((&event["message"], &event["assessment"]), (&on_result["message"], on_result), "{}", d.name());
        }
        // a refusal is the call's error, not a warning; and without `warn` nothing warns
        ok(d, "resources_policy", json!({"scope": "process", "policy": "off"}));
        ok(d, "generate", run);
        let seen = d.events(&[bus::TOPIC_RESOURCES], &|e| e.kind == "changed" && e.data["effective_policy"] == "off");
        assert!(data_of(&seen, "warning").is_empty(), "{}", d.name());
    }
}

// ---- where an op may write -----------------------------------------------------------------------

/// A copy of the fixture root under the temp dir: a test that tries to write into a models
/// root tries it there.
fn root_copy(dir: &Path) -> PathBuf {
    let (from, to) = (doors::root(), dir.join("root"));
    std::fs::create_dir_all(to.join("tokenizers")).unwrap();
    for file in ["manifest.json", "eval_prompts.json", "tokenizers/lain16k.tok"] {
        std::fs::copy(from.join(file), to.join(file)).unwrap();
    }
    for model in ["tiny-dense", "tiny-moe"] {
        rows::copy_model(model, &to.join("models").join(model));
    }
    to
}

/// Whether an argument's name says it is a place on disk.
fn names_a_place(name: &str) -> bool {
    matches!(name, "dir" | "dirs" | "path" | "ledger" | "file" | "files" | "store") || ["_dir", "_path", "_file"].iter().any(|s| name.ends_with(s)) || name.starts_with("out_") || name.starts_with("write_")
}

/// Every argument of a schema whose name says it is a place, by its path in the arguments.
fn places(schema: &Value, prefix: &str, depth: usize, out: &mut Vec<String>) {
    if depth > 4 {
        return;
    }
    for (name, prop) in schema["properties"].as_object().into_iter().flatten() {
        let at = format!("{prefix}{name}");
        if names_a_place(name) && !out.contains(&at) {
            out.push(at.clone());
        }
        places(prop, &format!("{at}."), depth + 1, out);
        for alt in ["oneOf", "anyOf", "allOf"].iter().flat_map(|k| prop[*k].as_array().into_iter().flatten()) {
            places(alt, &format!("{at}."), depth + 1, out);
        }
        if prop["items"].is_object() {
            places(&prop["items"], &format!("{at}[]."), depth + 1, out);
            for alt in ["oneOf", "anyOf"].iter().flat_map(|k| prop["items"][*k].as_array().into_iter().flatten()) {
                places(alt, &format!("{at}[]."), depth + 1, out);
            }
        }
    }
}

/// The arguments that name a place an op only reads. With `guard::OUTPUTS` this is every
/// argument of the registry whose name says it is a place: an op that gains one must say
/// which of the two it is.
const READS: &[(&str, &str)] = &[
    ("score", "file"),
    ("eval", "files"),
    ("chat_script", "script_path"),
    ("bulk_run", "spec.prompts.path"),
    ("distill_dump", "spec.dataset.dir"),
    ("distill_dump", "spec.dataset.path"),
    ("model_diff", "probe_dataset.dir"),
    ("model_diff", "probe_dataset.path"),
    ("watch", "spec.dirs"),
    ("scenario", "scenario_path"),
    ("gates", "spec.source.path"),
    ("chat_load", "path"),
    ("rl_rollout", "contexts_path"),
    ("corpus_stage", "spec.inputs[].path"),
    ("steer_apply", "vector_path"),
    ("steer_sweep", "vector_path"),
    ("latent_stats", "store"),
    ("latent_project", "store"),
    ("latent_neighbors", "store"),
    ("latent_direction", "store"),
    ("chat_flag", "session_file"),
    ("flags_list", "ledger"),
    ("flags_get", "ledger"),
    ("flags_export", "ledger"),
    ("adapter_load", "path"),
    ("adapter_unload", "path"),
    ("prompts", "files"),
    ("result_view", "path"),
    ("form_load", "path"),
    ("fs_list", "dir"),
    // the datasets an op scores, wherever its schema has them
    ("suite", "spec.datasets[].path"),
    ("suite", "spec.datasets[].dir"),
    ("precision_matrix", "datasets[].path"),
    ("precision_matrix", "datasets[].dir"),
    ("precision_whatif", "datasets[].path"),
    ("precision_whatif", "datasets[].dir"),
    ("precision_kv", "datasets[].path"),
    ("precision_kv", "datasets[].dir"),
    ("precision_report", "datasets[].path"),
    ("precision_report", "datasets[].dir"),
    ("watch", "spec.steps[].spec.datasets[].path"),
    ("watch", "spec.steps[].spec.datasets[].dir"),
    ("watch", "spec.steps[].spec.source.path"),
    ("neuron_find", "datasets[].path"),
    ("neuron_find", "datasets[].dir"),
    ("moe_router", "datasets[].path"),
    ("moe_router", "datasets[].dir"),
    ("latent_capture", "datasets[].path"),
    ("latent_capture", "datasets[].dir"),
    // (a directory the app remembers a file browser was in: nothing is written there)
    ("settings_set", "state.browse_dir"),
    // Wave 2A mechanistic interpretability & GPU guard read-only paths
    ("static_xray", "path"),
    ("steer_guard", "path"),
    ("flight_recorder", "dir"),
    ("hybrid_anatomy", "path"),
    ("gpu_guard_status", "path"),
    // Wave 2 Axon read-only paths
    ("bookmark_manage", "file"),
    ("bookmark_search", "store"),
    ("eval_receipt", "file"),
    // Cluster peer CA bundle path (read-only PEM)
    ("cluster_node_add", "ca_cert_path"),
    // Evidence bundle read-only inputs
    ("evidence_bundle", "files"),
    ("evidence_bundle", "dir"),
];

/// The rule, for each op by name: an output directory is never the models root itself, and
/// a file an op writes is never one directly in it. Every argument of the registry that
/// names where an op writes is tried, with the arguments the op is known to take, on a
/// copy of the fixture root; each is refused as a usage error that says to use a
/// directory of its own, and the root is afterwards what it was. A directory below the
/// root is the caller's to choose, and reading the root is not writing it.
#[test]
fn no_op_writes_into_the_models_root() {
    let dir = temp("root");
    let root = root_copy(&dir);
    let ctx = front_on(&root, roomy(), Settings::builtin());
    let mut d = door_on(&ctx, tui(), "root");
    let work = d.dir().to_path_buf();
    // the known-good arguments of every op, with the state they need made on this context
    let table = rows::good_arguments(&mut Through(&mut d), &work);
    let before = tree(&root);
    assert!(before.contains_key("manifest.json") && before.len() >= 9, "{before:?}");

    // the table of outputs is whole: every argument that names a place is an output or a read
    let mut named: Vec<(String, String)> = Vec::new();
    for op in ops::OPS {
        let mut found = Vec::new();
        places(&ops::op_schema(op), "", 0, &mut found);
        named.extend(found.into_iter().map(|p| (op.name.to_string(), p)));
    }
    let outputs: Vec<(String, String)> = guard::OUTPUTS.iter().map(|o| (o.op.to_string(), o.argument.to_string())).collect();
    let reads: Vec<(String, String)> = READS.iter().map(|(op, a)| (op.to_string(), a.to_string())).collect();
    let unsorted: Vec<String> = named.iter().filter(|p| outputs.contains(p) == reads.contains(p)).map(|(op, a)| format!("{op}.{a}")).collect();
    assert!(unsorted.is_empty(), "these arguments name a place: each is an output (guard::OUTPUTS) or is only read (READS), one of the two: {unsorted:?}");
    let stale: Vec<String> = outputs.iter().chain(&reads).filter(|p| !named.contains(p)).map(|(op, a)| format!("{op}.{a}")).collect();
    assert!(stale.is_empty(), "listed, and no schema has them: {stale:?}");
    for (i, o) in guard::OUTPUTS.iter().enumerate() {
        assert!(ops::find_op(o.op).is_some() && !guard::OUTPUTS[..i].iter().any(|p| p.op == o.op && p.argument == o.argument), "{}.{}", o.op, o.argument);
    }

    let put = |arguments: &Value, pointer: &str, value: &str| -> Value {
        let mut a = arguments.clone();
        let parts: Vec<&str> = pointer.split('.').collect();
        let mut at = &mut a;
        for part in &parts[..parts.len() - 1] {
            if !at[*part].is_object() {
                at[*part] = json!({});
            }
            at = &mut at[*part];
        }
        at[parts[parts.len() - 1]] = json!(value);
        a
    };
    let root_text = root.to_str().unwrap().to_string();
    let mut tried = Vec::new();
    for out in guard::OUTPUTS {
        let op = ops::find_op(out.op).unwrap();
        let good = &table.iter().find(|g| g.op == out.op).unwrap_or_else(|| panic!("no known-good arguments for {}", out.op)).args;
        // the root itself, spelled three ways; for a file, also the root's own manifest
        // and a new file beside it
        let mut targets = vec![root_text.clone(), format!("{root_text}/"), format!("{root_text}/models/..")];
        if out.writes == guard::Writes::File {
            targets.extend([format!("{root_text}/manifest.json"), format!("{root_text}/b4-new-file.json"), format!("{root_text}/models/../MANIFEST.JSON")]);
        }
        for target in &targets {
            let arguments = put(good, out.argument, target);
            let what = format!("{} with {} = {target}", out.op, out.argument);
            // as the CLI runs it, and as a library caller does
            let e = ops::run_op(&ctx, out.op, arguments.clone(), &JobCtl::new(ops::new_job_id(out.op))).err().unwrap_or_else(|| panic!("{what}: it ran"));
            let said = format!("{e:#}");
            assert!(ops::is_bad_args(&e), "{what}: a usage error, got {said}");
            assert!(said.starts_with(&format!("{}: {}: ", out.op, out.argument)) && said.contains("models root itself") && said.contains("Use a directory of its own"), "{what}: {said}");
            // and through the door: the call's error, or for a job the job's
            match (op.kind, settle(&mut d, out.op, arguments)) {
                (_, Outcome::BadArgs(m)) => assert_eq!(m, said, "{what}"),
                (_, other) => panic!("{what}: through the door {other:?}"),
            }
        }
        assert_eq!(tree(&root), before, "{}: the models root changed", out.op);
        tried.push(format!("{}.{}", out.op, out.argument));
    }
    println!("no_op_writes_into_the_models_root: {} output arguments of {} ops refused: {}", tried.len(), guard::OUTPUTS.iter().map(|o| o.op).collect::<std::collections::BTreeSet<_>>().len(), tried.join(", "));
    assert_eq!(tried.len(), 45);

    // an argument that is not text is the op's own to refuse, as it always was
    assert!(format!("{:#}", ops::run_op(&ctx, "form_save", json!({"op": "score", "arguments": {}, "path": 7}), &JobCtl::new("t")).unwrap_err()).contains("invalid type"));
    // the settings file of a run is no exception: a save that would land in the root is refused
    let inside = front_on(&root, roomy(), Settings::load(&root.join("settings.json"), None).unwrap());
    let mut mine = door_on(&inside, tui(), "root-settings");
    for (op, arguments) in [("settings_set", json!({"values": {"sampling.seed": 3}, "scope": "saved"})), ("settings_profile", json!({"op": "create", "name": "p"}))] {
        let m = bad_args(&mut mine, op, arguments);
        assert!(m.contains("the settings file of this run") && m.contains("Use a directory of its own"), "{m}");
    }
    assert_eq!(tree(&root), before);

    // reading the root is not writing it: a file browser starts there
    let listed = ok(&mut d, "fs_list", json!({"dir": root_text}));
    assert!(listed["entries"].as_array().unwrap().iter().any(|e| e["name"] == "manifest.json"), "{listed}");
    ok(&mut d, "flags_list", json!({"ledger": work.join("ledger").to_str().unwrap()}));
    assert_eq!(tree(&root), before);
    // a directory below the root is the caller's to choose: the default places of the
    // user's own front end among them
    let record = ok(&mut d, "generate", json!({"model": "tiny-dense", "prompt": "The Wired is", "max_tokens": 2, "seed": 5, "record": true}))["record"].clone();
    ok(&mut d, "flag_generation", json!({"generation": record, "label": "good", "ledger": root.join("flags").to_str().unwrap()}));
    let status = settle(&mut d, "eval", json!({"models": ["tiny-dense"], "out_dir": root.join("reports").to_str().unwrap()})).ok("eval");
    assert_eq!(status["state"], "done", "{status}");
    ok(&mut d, "form_save", json!({"op": "score", "arguments": {"model": "tiny-dense"}, "path": root.join("forms").join("score.json").to_str().unwrap()}));
    let after = tree(&root);
    assert!(after.contains_key("flags/flags.jsonl") && after.contains_key("forms/score.json") && after.keys().any(|k| k.starts_with("reports/") && k.ends_with("/report.md")), "{after:?}");
    for (name, hash) in &before {
        assert_eq!(after.get(name), Some(hash), "{name} of the models root changed");
    }
    assert_eq!(after.keys().filter(|k| !k.contains('/')).collect::<Vec<_>>(), before.keys().filter(|k| !k.contains('/')).collect::<Vec<_>>(), "no new file in the root itself");

    // the binary says the same, as a usage error
    let home = dir.join("home");
    std::fs::create_dir_all(&home).unwrap();
    let mut command = std::process::Command::new(doors::BIN);
    for name in doors::ENV_READ {
        command.env_remove(name);
    }
    let o = command.env("HOME", &home).env("XDG_CONFIG_HOME", home.join(".config")).args(["--root", &root_text, "call", "flags_export"]).arg(json!({"ledger": root.join("flags").to_str().unwrap(), "out_dir": root_text}).to_string()).output().unwrap();
    let said = String::from_utf8_lossy(&o.stderr).into_owned();
    assert!(o.status.code() == Some(2) && said.contains("flags_export: out_dir: ") && said.contains("Use a directory of its own"), "{:?}: {said}", o.status.code());
    for (name, hash) in &before {
        assert_eq!(tree(&root).get(name), Some(hash), "{name}");
    }
    drop((d, mine));
}

/// The table an action's effect is checked against: every op an effect calls, and every
/// argument it names, is in the registry as it is now (nothing is left "added by another
/// package").
#[test]
fn every_effect_of_the_action_table_names_arguments_the_registry_has() {
    let mut d = pinned_in_process("effects");
    let table = ok(&mut d, "describe", json!({"what": ["actions", "dialogs"]}));
    let mut effects: Vec<Value> = table["actions"].as_array().unwrap().iter().map(|a| a["effect"].clone()).collect();
    for dialog in table["dialogs"]["memory_guard"].as_object().unwrap().values() {
        effects.extend(dialog.as_array().unwrap().iter().map(|c| c["effect"].clone()));
    }
    let mut calls = 0;
    for e in effects.iter().filter(|e| e["kind"] == "op" || e["kind"] == "cycle") {
        let op = ops::find_op(e["op"].as_str().unwrap()).unwrap_or_else(|| panic!("{e}: no such operation"));
        let schema = ops::op_schema(op);
        for name in e["arguments"].as_object().unwrap().keys() {
            assert!(schema["properties"].get(name).is_some(), "{}: no argument {name} ({e})", op.name);
        }
        calls += 1;
    }
    assert!(calls > 10, "{calls}");
    // and the settings every `setting` effect names can be set for the session by the
    // front end, at the scope the table says
    for e in effects.iter().filter(|e| e["kind"] == "setting") {
        let k = e["key"].as_str().unwrap();
        let def = settings::def(k).unwrap_or_else(|| panic!("{k}"));
        assert!(e["scope"] == "session" && def.session_settable_by(true), "{e}");
        let step = def.step(&def.default_value(), 1);
        assert_eq!(ok(&mut d, "settings_set", json!({"values": {k: step}, "scope": e["scope"]}))["set"][k], step, "{k}");
    }
}

/// The settings ops answer nothing about time or the machine besides what the scrub knows,
/// so a front end can compare what it is told: twice the same call, the same answer.
#[test]
fn the_same_question_has_the_same_answer() {
    let mut d = pinned_in_process("twice");
    let (dir, client) = (d.dir().to_path_buf(), d.client());
    for (op, arguments) in [("settings_get", json!({})), ("settings_set", json!({"values": {"sampling.seed": 4}})), ("settings_profile", json!({"op": "use", "name": "nobody"}))] {
        let (a, b) = (d.call(op, arguments.clone()), d.call(op, arguments));
        assert_eq!(doors::scrub(&a.to_json(), &dir, &client), doors::scrub(&b.to_json(), &dir, &client), "{op}");
    }
}
