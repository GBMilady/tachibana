//! The settings ops: `settings_get` (what this run reads and what is in force),
//! `settings_set` (values for this session, in memory) and `settings_write` (a settings file
//! at an explicit path).
//!
//! None of them picks a location. `settings_write` refuses the settings file the TUI reads
//! (`Ctx::protect_settings_file`, set by the binary for every headless run) unless the run
//! was started with `--settings-write`. The memory policy keeps its one path:
//! `settings_set` refuses it and names `resources_policy`.

use super::{args, bad, guard, Ctx, JobCtl};
use crate::resources::{Overrides, Scope as PolicyScope};
use crate::settings::{self, key, Extends, Settings, Source, DEFS};
use anyhow::{anyhow, Result};
use serde::Deserialize;
use serde_json::{json, Map, Value};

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
pub fn settings_get(ctx: &Ctx, a: Value, _ctl: &JobCtl) -> Result<Value> {
    if a.as_object().map(|o| !o.is_empty()).unwrap_or(!a.is_null()) {
        return Err(bad("settings_get takes no arguments (besides mem_guard)"));
    }
    let st = ctx.settings();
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
            // where the settings layer of the governor is what holds, the row says which
            // of the profile and the file it was
            let file_source = |fallback: (&str, &str)| match st.from_file(d.key) {
                Some((_, s)) => (s.id().to_string(), s.label()),
                None => (fallback.0.to_string(), fallback.1.to_string()),
            };
            match d.key {
                key::MEM_POLICY => {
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
                key::MODELS_ROOT => value = json!(ctx.root.display().to_string()),
                _ => {}
            }
            let mut o = d.to_json();
            o["value"] = value;
            o["source"] = json!(source);
            o["from"] = json!(from);
            o["read"] = json!(read_here(&st, d));
            o["settable"] = json!(d.session_settable());
            if let Some(saved) = row.saved {
                o["saved"] = saved;
            }
            o
        })
        .collect();
    let profiles: Vec<Value> = st.profile_names().iter().filter_map(|n| st.profile(n).map(|p| json!({"name": n, "extends": p.extends.id(), "values": p.values}))).collect();
    let problems: Vec<Value> = st.problems().iter().map(|p| json!({"key": p.key, "invalid": p.invalid, "message": p.message})).collect();
    Ok(ctx.finish(
        "settings_get",
        json!({
            "mode": st.mode(),
            "profile": st.profile_name(),
            "file": st.file().map(|p| p.display().to_string()),
            "sha256": st.sha256(),
            "write_allowed": ctx.settings_write_allowed(),
            "session": st.session_values(),
            "profiles": profiles,
            "problems": problems,
            "settings": rows,
        }),
        &[],
    ))
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct SetArgs {
    values: Map<String, Value>,
    #[serde(default)]
    scope: Option<String>,
}

pub fn settings_set_schema() -> Value {
    json!({
        "type": "object",
        "properties": {
            "values": {"type": "object", "description": "Setting key -> value, as `settings_get` lists them (for example {\"sampling.temperature\": 0.2, \"threads.default\": 4}); null clears the session value of a key. Only settings a headless run reads can be set, and not the ones that configure the run when it starts (memory guard, models root)."},
            "scope": {"type": "string", "enum": ["session"], "default": "session", "description": "\"session\": this MCP connection or CLI process, in memory. Nothing is written."}
        },
        "required": ["values"],
        "additionalProperties": false
    })
}

/// `settings_set`: values for this session only. An argument a later call leaves out is
/// filled from them, and the result of that call says so.
pub fn settings_set(ctx: &Ctx, a: Value, _ctl: &JobCtl) -> Result<Value> {
    let a: SetArgs = args(a)?;
    if let Some(scope) = a.scope.as_deref().filter(|s| *s != "session") {
        return Err(bad(format!("scope must be \"session\", got {scope:?} (to write a file: settings_write with an explicit path)")));
    }
    // every value is checked before any is set
    let mut checked: Vec<(&'static str, Option<Value>)> = Vec::new();
    for (k, v) in &a.values {
        let d = settings::def(k).ok_or_else(|| bad(format!("{k} is not a setting (settings_get lists them)")))?;
        if d.key == key::MEM_POLICY {
            return Err(bad(format!("{k} is not set here: use resources_policy {{scope: \"session\" | \"process\", policy}}, the one path of the memory guard")));
        }
        if !d.headless() {
            return Err(bad(format!("{k} is read by the TUI only: a headless run has no use for it")));
        }
        if !d.session_settable() {
            return Err(bad(format!("{k} configures the run when it starts and has no session value: start with --settings FILE or --profile NAME{}", d.env.first().map(|e| format!(", or set {e}")).unwrap_or_default())));
        }
        checked.push((d.key, if v.is_null() { None } else { Some(d.check(v).map_err(bad)?) }));
    }
    let (mut set, mut cleared) = (Map::new(), Vec::new());
    let session = ctx.update_settings(|st| {
        for (k, v) in checked {
            match v {
                Some(v) => {
                    if st.set_session(k, v.clone()).is_ok() {
                        set.insert(k.to_string(), v);
                    }
                }
                None => {
                    if st.clear_session(k) {
                        cleared.push(k);
                    }
                }
            }
        }
        st.session_values().clone()
    });
    Ok(ctx.finish("settings_set", json!({"scope": "session", "set": set, "cleared": cleared, "session": session}), &[]))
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
