//! The settings ops: `settings_get` (what this run reads and what is in force),
//! `settings_set` (values for this session; for a caller that may save, the saved values
//! and what the app remembers), `settings_profile` (the profiles of this run's own settings
//! file) and `settings_write` (a settings file at an explicit path).
//!
//! # Who may do what
//!
//! Two things are decided by who calls, and by nothing a caller can put in its arguments:
//!
//! - **Interactive** is the caller of the call frame (`bus::interactive()`): the user's own
//!   front end, the TUI or the web UI. It sets the settings of scope `this app` for the
//!   session (a control of a view), and it may save.
//! - **May save** is an interactive caller, or any caller of a run that was started with
//!   `--settings-write` (`Ctx::settings_write_allowed`). Everybody else is refused
//!   `settings_set {scope: "saved"}`, `settings_set {state}` and `settings_profile`, as
//!   `settings_write` refuses the settings file the TUI reads
//!   (`Ctx::protect_settings_file`, set by the binary for every headless run).
//!
//! A headless caller without the flag keeps exactly what it had: values for its session,
//! of the settings a headless run reads, and a settings file at a path it names.
//!
//! # Where a save goes
//!
//! To the save target of this run's settings (`Settings::save_to`: the file the user's
//! own front end was started on), and for a headless run that may save to the file it was
//! started on (`--settings shared|FILE`). No location is ever picked: a run without a
//! file answers `not_saved`, with the change in force until it exits. A save lays what
//! this run changed over the file as it is at that moment (`Settings::save_into`), so
//! two front ends that save the same file do not undo each other. The memory policy
//! keeps its one path for a session: `settings_set {scope: "session"}` refuses it and
//! names `resources_policy`; saved, it is the setting `memory.policy` like any other.
//!
//! # On the event stream
//!
//! A call that changed something publishes `changed {keys, scope}` on the topic
//! `settings` (`bus::TOPIC_SETTINGS`): `scope` is `session` or `saved`; a key is a setting
//! key, `profiles.<name>` for a profile, `state.<name>` for something the app remembers.
//! A front end re-reads `settings_get` on it.

use super::{args, bad, guard, Ctx, JobCtl};
use crate::bus;
use crate::resources::{Overrides, Scope as PolicyScope};
use crate::settings::{self, key, Extends, Reader, Settings, Source, DEFS};
use anyhow::{anyhow, Result};
use serde::Deserialize;
use serde_json::{json, Map, Value};
use std::path::PathBuf;

const MIB: u64 = 1 << 20;

pub fn settings_get_schema() -> Value {
    json!({"type": "object", "properties": {}, "additionalProperties": false})
}

/// Whether this run reads a setting from the file or the profile it was started with
/// (never, for a run that reads no file).
fn read_here(st: &Settings, d: &settings::Def) -> bool {
    let app = st.reader() == settings::Reader::App;
    st.mode() != "builtin"
        && match d.scope {
            settings::Scope::App => app,
            settings::Scope::Shared => true,
            settings::Scope::Profile => app || st.mode() == "profile",
        }
}

/// `settings_get`: the mode, the profile, the file and its SHA-256, and every setting with
/// its value in force, where that comes from, its scope and whether this run reads it.
/// For the caller: whether it is the user's own front end (`interactive`), where a save
/// of its would go (`save_target`, `null` when it may not save or the run has no file),
/// and per row whether `settings_set {scope: "session"}` takes the key from it
/// (`settable`). A run that reads the app's own settings also says the directory in
/// force for the reports and the flag ledger (`effective`), and what the app remembers
/// (`state`).
///
/// What a settings list needs beyond the value in force, so that no front end works it
/// out again: per row `base` (the value a change starts from: the session's, else the
/// file's, else the default), `set` (whether a reset would take anything away), `applies`
/// (who reads it, as a sentence), `order` (its override order, the most specific first),
/// and for the four rows that report what the memory guard and the context have in force
/// (`memory.policy`, `memory.headroom_mb`, `memory.safety`, `paths.models_root`) the
/// setting's own row under `setting {value, shown, source, from, saved?}`; `groups
/// [{name, about}]`, the groups in order with what each is for; and `profile_seed {count,
/// keys}`, what a profile made now with `from: "effective"` would hold.
pub fn settings_get(ctx: &Ctx, a: Value, _ctl: &JobCtl) -> Result<Value> {
    if a.as_object().map(|o| !o.is_empty()).unwrap_or(!a.is_null()) {
        return Err(bad("settings_get takes no arguments (besides mem_guard)"));
    }
    Ok(ctx.finish("settings_get", report(ctx), &[]))
}

/// Whether the caller is the user's own front end on settings that read the app's own
/// keys (every context such a front end opens has them).
fn app_caller(st: &Settings) -> bool {
    bus::interactive() && st.reader() == Reader::App
}

/// The body of `settings_get`, which `settings_profile` answers with too.
fn report(ctx: &Ctx) -> Value {
    let st = ctx.settings();
    let app = app_caller(&st);
    // the memory guard is the governor's: what it has in force for this caller, without
    // this call's own mem_guard
    let ov = Overrides {
        invocation: None,
        job: None,
        session: guard::current().session.or_else(|| Some(ctx.session.clone())),
    };
    let (policy, policy_scope) = ctx.governor.effective_policy(&ov);
    let cfg = ctx.governor.config();
    let layer = ctx.governor.settings_layer();
    let env_fixed = ctx.governor.env_fixed();
    let profile_label = st.profile_name().map(|p| format!("profile {p}")).unwrap_or_else(|| "profile".into());
    let rows: Vec<Value> = st
        .rows()
        .into_iter()
        .map(|row| {
            let d = row.def;
            let (mut value, mut source, mut from) = (row.value.clone(), row.source.id().to_string(), row.source.label());
            // The setting's own row: its value by the settings alone, where that comes
            // from, and what the file holds for it. For most settings that is the row;
            // for the four below the row says what the governor and the context have in
            // force, and the setting's own goes beside it (`setting`).
            let own_row = json!({"value": row.value, "shown": d.show(&row.value), "source": row.source.id(), "from": row.source.label(), "saved": row.saved});
            // what the file holds (the value in force when that comes from the file)
            let stored = if row.source == Source::Saved { Some(row.value.clone()) } else { row.saved.clone() };
            // the value a change starts from: the session's when a control set one, else
            // the file's, else the built-in default (not the value in force: a step still
            // moves the saved value when the environment or a profile outranks it); and
            // whether anything is set that a reset would take away
            let (base, set) = if d.key == key::PROFILE {
                (json!(st.profile_name()), st.profile_name().is_some() || st.state("profile").map(|v| v.is_string()).unwrap_or(false))
            } else {
                let session = st.session_values().get(d.key);
                (session.cloned().or_else(|| stored.clone()).unwrap_or_else(|| d.default_value()), session.is_some() || stored.is_some())
            };
            let mut resolved = false;
            // where the settings layer of the governor is what holds, the row says which
            // of the profile and the file it was
            let file_source = |fallback: (&str, &str)| match st.from_file(d.key) {
                Some((_, s)) => (s.id().to_string(), s.label()),
                None => (fallback.0.to_string(), fallback.1.to_string()),
            };
            match d.key {
                key::MEM_POLICY => {
                    resolved = true;
                    value = json!(policy.label());
                    (source, from) = match policy_scope {
                        PolicyScope::Invocation | PolicyScope::Job | PolicyScope::Session => ("session".into(), "session".into()),
                        PolicyScope::Process => ("process".into(), "process".into()),
                        PolicyScope::Environment => ("environment".into(), "environment".into()),
                        PolicyScope::Profile => ("profile".into(), profile_label.clone()),
                        PolicyScope::Settings => ("saved".into(), "saved".into()),
                        PolicyScope::Default => ("builtin".into(), "built in".into()),
                    };
                }
                key::MEM_HEADROOM_MB => {
                    resolved = true;
                    value = cfg.headroom_bytes.map(|b| json!(b / MIB)).unwrap_or_else(|| json!("auto"));
                    (source, from) = if env_fixed.0 {
                        ("environment".into(), "environment".into())
                    } else if layer.headroom_mb.is_some() {
                        file_source(("saved", "saved"))
                    } else {
                        ("builtin".into(), "built in".into())
                    };
                }
                key::MEM_SAFETY => {
                    resolved = true;
                    value = json!(cfg.safety_factor);
                    (source, from) = if env_fixed.1 {
                        ("environment".into(), "environment".into())
                    } else if layer.safety.is_some() {
                        file_source(("saved", "saved"))
                    } else {
                        ("builtin".into(), "built in".into())
                    };
                }
                // the root this run really opened
                key::MODELS_ROOT => {
                    resolved = true;
                    value = json!(ctx.root.display().to_string());
                }
                _ => {}
            }
            let mut o = d.to_json();
            // (the value as every front end prints it: `N64-QAT` for `n64-qat`)
            o["shown"] = json!(d.show(&value));
            o["value"] = value;
            o["source"] = json!(source);
            o["from"] = json!(from);
            o["read"] = json!(read_here(&st, d));
            o["settable"] = json!(d.session_settable_by(app));
            if let Some(dir) = st.effective_dir(d.key, &ctx.root) {
                o["effective"] = json!(dir.display().to_string());
            }
            if let Some(saved) = row.saved {
                o["saved"] = saved;
            }
            o["base"] = base;
            o["set"] = json!(set);
            o["applies"] = json!(d.scope.applies());
            o["order"] = json!(d.order());
            if resolved {
                let mut own = own_row;
                if let (true, Some(m)) = (own["saved"].is_null(), own.as_object_mut()) {
                    m.remove("saved");
                }
                o["setting"] = own;
            }
            o
        })
        .collect();
    let profiles: Vec<Value> = st.profile_names().iter().filter_map(|n| st.profile(n).map(|p| json!({"name": n, "extends": p.extends.id(), "values": p.values}))).collect();
    let problems: Vec<Value> = st.problems().iter().map(|p| json!({"key": p.key, "invalid": p.invalid, "message": p.message})).collect();
    let groups: Vec<Value> = settings::GROUPS.iter().map(|g| json!({"name": g.label(), "about": g.about()})).collect();
    // what a profile made now from the values in force would hold (`settings_profile
    // {op: "create", from: "effective"}`), said without making it
    let seed: Vec<&str> = st.snapshot().into_iter().map(|(k, _)| k).collect();
    let mut out = json!({
        "mode": st.mode(),
        "profile": st.profile_name(),
        "file": st.file().map(|p| p.display().to_string()),
        "sha256": st.sha256(),
        "write_allowed": ctx.settings_write_allowed(),
        "interactive": bus::interactive(),
        "save_target": save_target(ctx, &st).map(|p| p.display().to_string()),
        "session": st.session_values(),
        "profiles": profiles,
        "profile_seed": {"count": seed.len(), "keys": seed},
        "problems": problems,
        "groups": groups,
        "settings": rows,
    });
    if st.reader() == Reader::App {
        out["state"] = Value::Object(st.states());
    }
    out
}

// ---- saving ----------------------------------------------------------------------------------

/// Whether the caller may save: the user's own front end, or a run started with
/// `--settings-write`.
fn may_save(ctx: &Ctx) -> bool {
    bus::interactive() || ctx.settings_write_allowed()
}

/// Where a save of this caller goes: the save target of the run's settings, and for a
/// headless run that may save the file it was started on. `None`: it may not save, or the
/// run has no settings file (a location is never picked).
fn save_target(ctx: &Ctx, st: &Settings) -> Option<PathBuf> {
    if !may_save(ctx) {
        return None;
    }
    match &st.save_to {
        Some(p) => Some(p.clone()),
        // settings that were refused at start have no target on purpose, and stay so
        None if !bus::interactive() && st.reader() == Reader::Headless => st.file().map(|p| p.to_path_buf()),
        None => None,
    }
}

/// The refusal of a caller that may not save.
fn refuse_save(op: &str, what: &str) -> anyhow::Error {
    anyhow!(
        "refused: {op} {what} is for the user's own front end (the TUI, the web UI) or for a run started with --settings-write. This run sets values for its session (settings_set with scope \"session\") and writes a settings file elsewhere (settings_write with an explicit path)"
    )
}

/// `saved: {path, sha256, written}` or `not_saved: <reason>`, added to a result. What the
/// settings changed is written to `target` when anything is waiting to be written;
/// `written` is false when the file already says it. A save that fails is `not_saved`
/// with the reason: the change is in force for this run and is tried again by the next
/// save.
fn save(st: &mut Settings, target: Option<&PathBuf>, out: &mut Value) {
    let reason = |text: String| json!(text.trim_start_matches("not saved: "));
    match target {
        None => out["not_saved"] = reason(settings::NOT_SAVED.to_string()),
        Some(path) if !st.is_dirty() => out["saved"] = json!({"path": path.display().to_string(), "sha256": st.sha256(), "written": false}),
        Some(path) => match st.save_into(path) {
            Ok(sha256) => out["saved"] = json!({"path": path.display().to_string(), "sha256": sha256, "written": true}),
            Err(e) => out["not_saved"] = reason(format!("{e:#}")),
        },
    }
}

/// Says on the event stream that settings changed (nothing when `keys` is empty).
fn announce(ctx: &Ctx, keys: Vec<String>, scope: &str) {
    if !keys.is_empty() {
        ctx.bus.publish(bus::TOPIC_SETTINGS, "changed", json!({"keys": keys, "scope": scope}));
    }
}


#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct SetArgs {
    #[serde(default)]
    values: Option<Map<String, Value>>,
    #[serde(default)]
    scope: Option<String>,
    #[serde(default)]
    from: Option<String>,
    #[serde(default)]
    keys: Option<Vec<String>>,
    #[serde(default)]
    state: Option<StateArgs>,
    #[serde(default)]
    get: Option<bool>,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct StateArgs {
    #[serde(default)]
    last_view: Option<String>,
    #[serde(default)]
    arena_slots: Option<Vec<String>>,
    #[serde(default)]
    browse_dir: Option<String>,
}

pub fn settings_set_schema() -> Value {
    json!({
        "type": "object",
        "properties": {
            "values": {"type": "object", "description": "Setting key -> value, as `settings_get` lists them (for example {\"sampling.temperature\": 0.2, \"threads.default\": 4}). With scope \"session\": null clears the session value of a key; a headless run sets only the settings it reads, and not the ones that configure the run when it starts (memory guard, models root); the user's own front end also sets the settings of scope `this app`. With scope \"saved\": any setting; null puts a key back to its built-in default."},
            "scope": {"type": "string", "enum": ["session", "saved"], "default": "session", "description": "\"session\": this run (an MCP connection, a CLI process, the app until it exits), in memory; nothing is written. \"saved\": the saved values of this run's own settings file, written at once. Saving is for the user's own front end, or a run started with --settings-write; a run without a settings file answers `not_saved` and the values hold until it exits."},
            "from": {"type": "string", "enum": ["session"], "description": "With scope \"saved\": copy the session values of `keys` (left out: of every key that has one) into the saved values, and drop them from the session (\"save these as my defaults\")."},
            "keys": {"type": "array", "items": {"type": "string"}, "description": "With `from`: the setting keys whose session values are saved. A key without a session value is skipped."},
            "state": {
                "type": "object",
                "description": "What the app remembers between runs. Each is held for this run at once, and written to the settings file only when the setting that asks for it says so: `last_view` when `display.start_view` is \"last\", `arena_slots` when `arena.start_slots` is \"last-used\", `browse_dir` when `paths.browse` is \"last\". Needs the permission to save.",
                "properties": {
                    "last_view": {"type": "string", "enum": ["playground", "arena", "chat", "eval", "lab", "settings"], "description": "The view in front."},
                    "arena_slots": {"type": "array", "items": {"type": "string"}, "description": "The models of the arena's slots, in order (`run_plan {start: \"last-used\"}` reads them)."},
                    "browse_dir": {"type": "string", "description": "The directory a file browser was last in (`fs_list` reads it)."}
                },
                "additionalProperties": false
            },
            "get": {"type": "boolean", "default": false, "description": "Also answer with the settings as they are after this call: `get` in the result is what `settings_get` would return now (default false). For a front end that shows the settings: one call instead of a change and a read."}
        },
        "additionalProperties": false
    })
}

/// The setting that says whether a thing the app remembers is written to the file, and
/// the value of it that says yes.
fn remembered_when(name: &str) -> (&'static str, &'static str) {
    match name {
        "last_view" => (key::START_VIEW, "last"),
        "arena_slots" => (key::ARENA_START_SLOTS, "last-used"),
        _ => (key::BROWSE, "last"),
    }
}

/// `settings_set`: values for this session (an argument a later call leaves out is filled
/// from them, and the result of that call says so), or, for a caller that may save, the
/// saved values of this run's settings file and what the app remembers.
pub fn settings_set(ctx: &Ctx, a: Value, _ctl: &JobCtl) -> Result<Value> {
    let a: SetArgs = args(a)?;
    let saved = match a.scope.as_deref() {
        None | Some("session") => false,
        Some("saved") => true,
        Some(scope) => return Err(bad(format!("scope must be \"session\" or \"saved\", got {scope:?} (to write a file elsewhere: settings_write with an explicit path)"))),
    };
    match a.from.as_deref() {
        None if a.keys.is_some() => return Err(bad("keys goes with from: \"session\" (the session values to save)")),
        None => {}
        Some("session") if saved => {}
        Some("session") => return Err(bad("from: \"session\" goes with scope \"saved\": it copies session values into the saved ones")),
        Some(other) => return Err(bad(format!("from must be \"session\", got {other:?}"))),
    }
    let (app, profiles) = ctx.read_settings(|st| (app_caller(st), st.profile_names()));
    // every value is checked before any is set
    let mut checked: Vec<(&'static str, Option<Value>)> = Vec::new();
    for (k, v) in a.values.iter().flatten() {
        let d = settings::def(k).ok_or_else(|| bad(format!("{k} is not a setting (settings_get lists them)")))?;
        if saved {
            if let (key::PROFILE, Some(name)) = (d.key, v.as_str()) {
                if !profiles.iter().any(|p| p == name) {
                    return Err(bad(format!("{k}: no profile {name:?} (settings_profile makes one)")));
                }
            }
        } else if d.key == key::MEM_POLICY {
            return Err(bad(format!("{k} is not set here: use resources_policy {{scope: \"session\" | \"process\", policy}}, the one path of the memory guard")));
        } else if app {
            if d.key == key::PROFILE {
                return Err(bad(format!("{k} has no session value: settings_profile {{op: \"use\", name}} selects a profile, and settings_set with scope \"saved\" and null selects none")));
            }
            if !d.session_settable_by(true) {
                return Err(bad(format!("{k} configures the run and has no session value: save it (scope \"saved\")")));
            }
        } else {
            if !d.headless() {
                return Err(bad(format!("{k} is read by the TUI only: a headless run has no use for it")));
            }
            if !d.session_settable() {
                return Err(bad(format!("{k} configures the run when it starts and has no session value: start with --settings FILE or --profile NAME{}", d.env.first().map(|e| format!(", or set {e}")).unwrap_or_default())));
            }
        }
        checked.push((d.key, if v.is_null() { None } else { Some(d.check(v).map_err(bad)?) }));
    }
    let mut keep: Option<Vec<&'static str>> = None;
    if a.from.is_some() {
        let mut keys = Vec::new();
        for k in a.keys.iter().flatten() {
            keys.push(settings::def(k).ok_or_else(|| bad(format!("keys: {k} is not a setting (settings_get lists them)")))?.key);
        }
        keep = Some(keys);
    }
    let mut state: Vec<(&'static str, Value)> = Vec::new();
    if let Some(s) = &a.state {
        if let Some(view) = &s.last_view {
            if !crate::ui::VIEWS.iter().any(|v| v.id == view) {
                return Err(bad(format!("state.last_view must be one of {}, got {view:?}", crate::ui::VIEWS.iter().map(|v| v.id).collect::<Vec<_>>().join(", "))));
            }
            state.push(("last_view", json!(view)));
        }
        if let Some(slots) = &s.arena_slots {
            state.push(("arena_slots", json!(slots)));
        }
        if let Some(dir) = &s.browse_dir {
            state.push(("browse_dir", json!(dir)));
        }
    }
    // saving, and what the app remembers, are for a caller that may save
    let saving = saved || !state.is_empty();
    if saving && !may_save(ctx) {
        return Err(refuse_save("settings_set", if saved { "with scope \"saved\"" } else { "with state" }));
    }
    let target = if saving { ctx.read_settings(|st| save_target(ctx, st)) } else { None };
    if let Some(path) = &target {
        guard::check_output(ctx, "settings_set", "the settings file of this run", path, guard::Writes::File)?;
    }
    let (mut set, mut cleared, mut changed) = (Map::new(), Vec::new(), Vec::new());
    let mut out = json!({});
    let session = ctx.update_settings(|st| {
        for (k, v) in checked {
            match (saved, v) {
                (false, Some(v)) => {
                    if st.session_values().get(k) != Some(&v) {
                        changed.push(k.to_string());
                    }
                    if st.set_session(k, v.clone()).is_ok() {
                        set.insert(k.to_string(), v);
                    }
                }
                (false, None) => {
                    if st.clear_session(k) {
                        cleared.push(k);
                        changed.push(k.to_string());
                    }
                }
                (true, v) => {
                    let before = (st.saved_value(k).cloned(), st.session_values().contains_key(k), st.lookup(k));
                    let stored = match &v {
                        Some(v) => st.set(k, v.clone()),
                        None => st.reset(k),
                    };
                    if stored.is_err() {
                        continue;
                    }
                    match v {
                        Some(v) => {
                            set.insert(k.to_string(), v);
                        }
                        None => cleared.push(k),
                    }
                    if before != (st.saved_value(k).cloned(), st.session_values().contains_key(k), st.lookup(k)) {
                        changed.push(k.to_string());
                    }
                }
            }
        }
        if let Some(keys) = keep {
            // (left out: every key the session holds)
            let keys: Vec<&'static str> = if a.keys.is_some() { keys } else { st.session_values().keys().filter_map(|k| settings::def(k).map(|d| d.key)).collect() };
            let kept: Vec<&'static str> = keys.into_iter().filter(|k| st.session_values().contains_key(*k)).collect();
            st.keep_session(&kept);
            changed.extend(kept.iter().map(|k| k.to_string()));
            out["kept"] = json!(kept);
        }
        let mut remember = false;
        if !state.is_empty() {
            let mut held = Map::new();
            for (name, value) in state {
                if st.state(name) != Some(&value) {
                    changed.push(format!("state.{name}"));
                }
                let (asks, yes) = remembered_when(name);
                if st.text(asks).as_deref() == Some(yes) {
                    st.set_state(name, value.clone());
                    remember = true;
                } else {
                    st.hold_state(name, value.clone());
                }
                held.insert(name.to_string(), value);
            }
            out["state"] = Value::Object(held);
        }
        // a call that only holds things for this run has nothing to save and says nothing of it
        if saved || remember {
            save(st, target.as_ref(), &mut out);
        }
        st.session_values().clone()
    });
    changed.dedup();
    announce(ctx, changed, if saved { "saved" } else { "session" });
    out["scope"] = json!(if saved { "saved" } else { "session" });
    out["set"] = Value::Object(set);
    out["cleared"] = json!(cleared);
    out["session"] = json!(session);
    if a.get.unwrap_or(false) {
        // (the whole answer of `settings_get`, under one key: `session` and `state` mean
        // other things at the top of this result)
        out["get"] = report(ctx);
    }
    Ok(ctx.finish("settings_set", out, &[]))
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct WriteArgs {
    path: String,
    #[serde(default)]
    values: Option<Map<String, Value>>,
    #[serde(default)]
    profile: Option<String>,
    #[serde(default)]
    extends: Option<String>,
    #[serde(default)]
    from: Option<String>,
}

pub fn settings_write_schema() -> Value {
    json!({
        "type": "object",
        "properties": {
            "path": {"type": "string", "description": "The settings file to write. Required: no location is ever picked. An existing settings file is updated (its other values and profiles stay); anything else at that path is refused and left alone."},
            "values": {"type": "object", "description": "Setting key -> value to write; null removes a key. Laid over `from` when both are given."},
            "profile": {"type": "string", "description": "Write the values into this profile of the file (created when missing) instead of into the file's own values."},
            "extends": {"type": "string", "enum": ["builtin", "shared"], "description": "With `profile`: what its unset values fall back to (default for a new profile: builtin)."},
            "from": {"type": "string", "enum": ["effective"], "description": "\"effective\": start from what is in force for this run now (session values, the profile, the saved values it reads)."}
        },
        "required": ["path"],
        "additionalProperties": false
    })
}

/// `settings_write`: a settings file at an explicit path.
pub fn settings_write(ctx: &Ctx, a: Value, _ctl: &JobCtl) -> Result<Value> {
    let a: WriteArgs = args(a)?;
    if a.path.trim().is_empty() {
        return Err(bad("path is required: settings_write never picks a location"));
    }
    match a.from.as_deref() {
        None | Some("effective") => {}
        Some(other) => return Err(bad(format!("from must be \"effective\", got {other:?}"))),
    }
    if a.values.is_none() && a.from.is_none() {
        return Err(bad("give values, from: \"effective\", or both: there is nothing to write"));
    }
    let extends = match a.extends.as_deref() {
        None => None,
        Some(_) if a.profile.is_none() => return Err(bad("extends goes with profile")),
        Some(e) => Some(Extends::parse(e).ok_or_else(|| bad(format!("extends must be \"builtin\" or \"shared\", got {e:?}")))?),
    };
    let target = crate::registry::expand_home(a.path.trim());
    if let Some(protected) = ctx.protected_settings_file() {
        if settings::same_file(&target, &protected) && !ctx.settings_write_allowed() {
            return Err(anyhow!(
                "refused: {} is the settings file the TUI reads, and this run was not started with --settings-write. Write a file elsewhere (a run loads it with --settings FILE), or have the owner start this run with --settings-write",
                target.display()
            ));
        }
    }
    // what to write: what is in force now, then the given values over it
    let mut entries: Vec<(&'static str, Option<Value>)> = Vec::new();
    if a.from.is_some() {
        let st = ctx.settings();
        for d in DEFS {
            if let Some((v, _)) = st.explicit(d.key) {
                entries.push((d.key, Some(v)));
            }
        }
    }
    for (k, v) in a.values.iter().flatten() {
        let d = settings::def(k).ok_or_else(|| bad(format!("{k} is not a setting (settings_get lists them)")))?;
        let v = if v.is_null() { None } else { Some(d.check(v).map_err(bad)?) };
        entries.retain(|(have, _)| *have != d.key);
        entries.push((d.key, v));
    }
    // the file as it is (a file that is not a settings file is an error and stays as it is)
    let existed = target.exists();
    let mut file = Settings::load(&target, None)?;
    let (mut written, mut removed) = (Map::new(), Vec::new());
    match &a.profile {
        Some(name) => {
            if file.profile(name).is_none() {
                file.profile_create(name, extends.unwrap_or(Extends::Builtin)).map_err(bad)?;
            } else if let Some(e) = extends {
                file.profile_set_extends(name, e).map_err(bad)?;
            }
            for (k, v) in entries {
                match v {
                    Some(v) => {
                        file.profile_set(name, k, v.clone()).map_err(bad)?;
                        written.insert(k.to_string(), v);
                    }
                    None => {
                        if file.profile_unset(name, k).map_err(bad)? {
                            removed.push(k);
                        }
                    }
                }
            }
        }
        None => {
            for (k, v) in entries {
                match v {
                    Some(v) => {
                        file.set(k, v.clone()).map_err(bad)?;
                        written.insert(k.to_string(), v);
                    }
                    None => {
                        if file.saved_value(k).is_some() {
                            removed.push(k);
                        }
                        file.reset(k).map_err(bad)?;
                    }
                }
            }
        }
    }
    let sha256 = file.save_as(&target)?;
    let mut out = json!({"path": target.display().to_string(), "sha256": sha256, "created": !existed, "written": written, "removed": removed});
    if let Some(name) = &a.profile {
        out["profile"] = json!(name);
        out["extends"] = json!(file.profile(name).map(|p| p.extends.id()));
    }
    // a source that is not the file: so a reader knows a session value went in
    let st = ctx.settings();
    let from_session: Vec<&str> = written.keys().map(|k| k.as_str()).filter(|k| a.from.is_some() && st.source(k) == Source::Session).collect();
    if !from_session.is_empty() {
        out["from_session"] = json!(from_session);
    }
    Ok(ctx.finish("settings_write", out, &[]))
}

// ---- settings_profile ----------------------------------------------------------------------

pub fn settings_profile_schema() -> Value {
    json!({
        "type": "object",
        "properties": {
            "op": {"type": "string", "enum": ["create", "rename", "delete", "use", "copy"], "description": "create: a new profile `name`. rename: `name` becomes `to`. delete: `name` is removed. use: this run reads `name` from now on. copy: `name` is copied to `to`."},
            "name": {"type": "string", "description": "The profile the op is about."},
            "to": {"type": "string", "description": "With rename and copy: the new name."},
            "extends": {"type": "string", "enum": ["builtin", "shared"], "description": "With create: what the profile's unset values fall back to (default builtin)."},
            "from": {"type": "string", "enum": ["effective"], "description": "With create: start the profile from the values in force now instead of empty."}
        },
        "required": ["op", "name"],
        "additionalProperties": false
    })
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct ProfileArgs {
    op: String,
    name: String,
    #[serde(default)]
    to: Option<String>,
    #[serde(default)]
    extends: Option<String>,
    #[serde(default)]
    from: Option<String>,
}

/// `settings_profile`: create, rename, delete, copy or switch to a profile of this run's own
/// settings file. Answers as `settings_get`, with what was done under `change` and `saved`
/// or `not_saved` as `settings_set {scope: "saved"}` gives them. The same permission: an
/// interactive caller (`bus::interactive()`), or a run started with `--settings-write`.
///
/// `create` makes an empty profile, or with `from: "effective"` one that holds the shared
/// and profile settings as they are set now (`Settings::snapshot`); it is not put in use.
/// `use` selects the profile for this run; for the user's own front end the choice is
/// also stored as the profile the app uses, as its Settings tab stores it (a headless run
/// never follows that choice, and does not store its own: nothing is written for it).
/// To use no profile: `settings_set {values: {"tui.profile": null}, scope: "saved"}`.
pub fn settings_profile(ctx: &Ctx, a: Value, _ctl: &JobCtl) -> Result<Value> {
    // the arguments first: a wrong one is a usage error for every caller
    let a: ProfileArgs = args(a)?;
    let op = a.op.as_str();
    if !matches!(op, "create" | "rename" | "delete" | "use" | "copy") {
        return Err(bad(format!("op must be \"create\", \"rename\", \"delete\", \"use\" or \"copy\", got {op:?}")));
    }
    let to = match (matches!(op, "rename" | "copy"), a.to.as_deref()) {
        (true, Some(to)) => Some(to),
        (true, None) => return Err(bad(format!("{op} needs `to`: the new name"))),
        (false, Some(_)) => return Err(bad("to goes with rename and copy")),
        (false, None) => None,
    };
    if op != "create" && (a.extends.is_some() || a.from.is_some()) {
        return Err(bad("extends and from go with create"));
    }
    let extends = match a.extends.as_deref() {
        None => Extends::Builtin,
        Some(e) => Extends::parse(e).ok_or_else(|| bad(format!("extends must be \"builtin\" or \"shared\", got {e:?}")))?,
    };
    match a.from.as_deref() {
        None | Some("effective") => {}
        Some(other) => return Err(bad(format!("from must be \"effective\", got {other:?}"))),
    }
    if !may_save(ctx) {
        return Err(refuse_save("settings_profile", "(it changes this run's own settings file)"));
    }
    let target = ctx.read_settings(|st| save_target(ctx, st));
    if let Some(path) = &target {
        guard::check_output(ctx, "settings_profile", "the settings file of this run", path, guard::Writes::File)?;
    }
    let name = a.name.as_str();
    let interactive = bus::interactive();
    let mut saved = json!({});
    let mut keys = vec![format!("profiles.{name}")];
    ctx.update_settings(|st| -> std::result::Result<(), String> {
        let (stored, used) = (st.state("profile").cloned(), st.profile_name().map(str::to_string));
        match op {
            "create" => {
                let values = if a.from.is_some() { st.snapshot() } else { Vec::new() };
                st.profile_create(name, extends)?;
                for (k, v) in values {
                    st.profile_set(name, k, v)?;
                }
            }
            "rename" => st.profile_rename(name, to.unwrap_or_default())?,
            "copy" => st.profile_copy(name, to.unwrap_or_default())?,
            "delete" => st.profile_delete(name)?,
            // the user's own front end stores the choice; a headless run selects for itself
            _ if interactive => st.set_tui_profile(Some(name))?,
            _ => st.use_profile(Some(name))?,
        }
        if let Some(to) = to {
            keys.push(format!("profiles.{to}"));
        }
        if st.state("profile") != stored.as_ref() || st.profile_name() != used.as_deref() {
            keys.push(key::PROFILE.to_string());
        } else if op == "use" {
            // the profile was in use already, and stored where it is stored: nothing changed
            keys.clear();
        }
        save(st, target.as_ref(), &mut saved);
        Ok(())
    })
    .map_err(bad)?;
    announce(ctx, keys, "saved");
    let mut out = report(ctx);
    out["change"] = json!({"op": op, "name": name});
    if let Some(to) = to {
        out["change"]["to"] = json!(to);
    }
    for (k, v) in saved.as_object().into_iter().flatten() {
        out[k.as_str()] = v.clone();
    }
    Ok(ctx.finish("settings_profile", out, &[]))
}
