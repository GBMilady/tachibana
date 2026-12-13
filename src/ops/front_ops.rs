//! The ops a front end is built from: `describe` (every table a front end would otherwise
//! write a second time), `result_view` (a result shaped into sections that only have to be
//! drawn), `form_save` and `form_load` (the lab's form files), `fs_list` (one directory,
//! for a file browser). `events` is in `app_ops`.
//!
//! Results, every one through `Ctx::finish` like any op's:
//!
//! ```text
//! describe    -> one key per item of `what`:
//!   actions   [ui::Action::to_json]            from ui::ACTIONS
//!   views     [ui::View::to_json]              from ui::VIEWS
//!   ops       [{name, kind: "sync" | "job", group, summary}]   with `op`: that op's `schema` (bus::call_schema) and `door_arguments` too
//!   groups    [string]                         ui::GROUPS
//!   form      {op, fields: Node, line?: {field, kind, value, text}}   needs `op`; ops::form (`line`: with the argument `line`)
//!   themes    themes::to_json()
//!   tokens    {specials: [{id, text}], moods: [string], heat: [-0.7, -2.3, -4.6], space: "·", newline: "¶", tab: "→", empty: "∅"}
//!   columns   {eval: [ui::Column], arena_pair: [..], arena_summary: [..]}
//!   dialogs   {memory_guard: {arena: [ui::Choice], lab: [..], rerun: [..], chat_cap: [..]}}
//!   about     {name, version, operations, root, root_source, strict_root}
//! result_view -> {result_schema, op?, title, summary: {text?, text_key?, fields: [{key, value, display, group, path}],
//!                 folded: [{key, kind, count, display, path}]}, sections: [Section], actions: [Action], result}
//!                (the shapes are in ops::view; `schema` is this op's own, as in every result)
//! form_save   -> {path, bytes}                 the file's schema is form::FORM_SCHEMA, unchanged
//! form_load   -> {path, op, arguments}         `op` is null for a file that is a bare argument object
//! fs_list     -> {dir, exact, asked?, parent?, home, hidden, entries: [{name, kind: "dir" | "file", bytes?, link?}],
//!                 completion?, select?, error?, truncated?, total?}
//! ```

use super::{args, bad, find_op, form, view, Ctx, JobCtl, OpKind, OPS, TOOL_NAME, TOOL_VERSION};
use crate::registry::expand_home;
use crate::settings::{self, key};
use crate::{bus, themes, ui};
use anyhow::Result;
use serde::Deserialize;
use serde_json::{json, Map, Value};
use std::path::{Path, PathBuf};

/// The items `describe` returns, in the order of the schema's enum.
pub const WHAT: [&str; 10] = ["actions", "views", "ops", "groups", "form", "themes", "tokens", "columns", "dialogs", "about"];

/// The most entries `fs_list` returns for one directory.
pub const FS_LIST_MAX: usize = 2000;

/// The largest file `form_load` reads as a form.
const FORM_FILE_MAX: u64 = 8 << 20;

// ---- describe --------------------------------------------------------------------------------

pub fn describe_schema() -> Value {
    json!({
        "type": "object",
        "properties": {
            "what": {"type": "array", "minItems": 1, "items": {"type": "string", "enum": WHAT}, "description": "The tables wanted; the result has one key per item. actions: every action with its keys, menu, tip and effect. views: the views and their panes. ops: the registry by group. groups: the group names. form: the field tree of one op (needs `op`). themes: the palettes by role. tokens: special tokens, mood tags and the log-probability colour steps. columns: the eval and arena table columns. dialogs: the choices of the memory-guard dialogs. about: version, root and counts."},
            "op": {"type": "string", "description": "With form: the operation whose form is wanted (required then). With ops: add that operation's argument schema."},
            "line": {
                "type": "object",
                "description": "With form: one list field of the form as one line, both ways. `form.line` is then {field, kind, value, text}: with `text`, the list the line stands for, read by the field's own rule (a list of numbers: `-4..4 step 2`; a weighted sum: `token:5 - token:9 + 2*token:12`); with `value`, the line a form shows for that list. A line that cannot be read is a usage error in the words a form shows.",
                "properties": {
                    "field": {"type": "string", "description": "The field, by its path from the arguments: its keys joined by dots (`spec.terms`, `scales`)."},
                    "text": {"type": "string", "description": "The line to read. Give this or `value`."},
                    "value": {"type": "array", "description": "The list to write as a line. Give this or `text`."}
                },
                "required": ["field"],
                "additionalProperties": false
            }
        },
        "required": ["what"],
        "additionalProperties": false
    })
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct DescribeArgs {
    what: Vec<String>,
    #[serde(default)]
    op: Option<String>,
    #[serde(default)]
    line: Option<LineArg>,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct LineArg {
    field: String,
    #[serde(default)]
    text: Option<String>,
    #[serde(default)]
    value: Option<Value>,
}

/// How a piece of a token is shown where a blank would not be seen: a space, a newline, a
/// tab, a piece that is empty.
pub const PIECE_MARKS: [(&str, &str); 4] = [("space", "·"), ("newline", "¶"), ("tab", "→"), ("empty", "∅")];

/// `describe`: the tables of `crate::ui`, `crate::themes`, the registry and `ops::form`, as
/// data. Passive; reads no model.
pub fn describe(ctx: &Ctx, a: Value, _ctl: &JobCtl) -> Result<Value> {
    let a: DescribeArgs = args(a)?;
    if a.what.is_empty() {
        return Err(bad(format!("what: name at least one of {}", WHAT.join(", "))));
    }
    if let Some(w) = a.what.iter().find(|w| !WHAT.contains(&w.as_str())) {
        return Err(bad(format!("what: {w:?} is not one of {}", WHAT.join(", "))));
    }
    let op = match a.op.as_deref() {
        Some(name) => Some(find_op(name).ok_or_else(|| bad(format!("unknown operation {name:?}")))?),
        None => None,
    };
    if a.line.is_some() && !a.what.iter().any(|w| w == "form") {
        return Err(bad("line goes with form: the field of an operation's form to read or write as one line"));
    }
    let mut out = Map::new();
    for w in &a.what {
        let value = match w.as_str() {
            "actions" => Value::Array(ui::ACTIONS.iter().map(ui::Action::to_json).collect()),
            "views" => Value::Array(ui::VIEWS.iter().map(ui::View::to_json).collect()),
            "ops" => Value::Array(
                OPS.iter()
                    .map(|o| {
                        let mut row = json!({"name": o.name, "kind": if o.kind == OpKind::Job { "job" } else { "sync" }, "group": ui::group_of(o.name), "summary": o.summary});
                        if op.map(|x| x.name) == Some(o.name) {
                            // (what a door shows for it: a job op has the door's `wait_ms`,
                            // which `door_arguments` names as the door's and not the op's)
                            row["schema"] = bus::call_schema(o);
                            row["door_arguments"] = json!(form::door_arguments(o));
                        }
                        row
                    })
                    .collect(),
            ),
            "groups" => json!(ui::GROUPS),
            "form" => {
                let op = op.ok_or_else(|| bad("op is required with form: the operation whose form is wanted"))?;
                let mut f = json!({"op": op.name, "fields": form::fields(op)?});
                if let Some(l) = &a.line {
                    f["line"] = form::line(op, &l.field, l.text.as_deref(), l.value.as_ref()).map_err(bad)?;
                }
                f
            }
            "themes" => themes::to_json(),
            "tokens" => {
                let specials: Vec<Value> = (0..crate::chat::N_SPECIALS.min(ctx.tok.vocab_size())).map(|id| json!({"id": id, "text": String::from_utf8_lossy(&ctx.tok.pieces[id].text)})).collect();
                // (the steps as they are written, not as an f32 widens: -0.7, not -0.699999988079071)
                let heat: Vec<f64> = themes::HEAT.iter().map(|x| x.to_string().parse().unwrap_or(*x as f64)).collect();
                let mut tokens = json!({"specials": specials, "moods": crate::agent::MOODS, "heat": heat});
                for (name, mark) in PIECE_MARKS {
                    tokens[name] = json!(mark);
                }
                tokens
            }
            "columns" => {
                let cols = |c: &[ui::Column]| c.iter().map(ui::Column::to_json).collect::<Vec<_>>();
                json!({"eval": cols(ui::EVAL_COLUMNS), "arena_pair": cols(ui::ARENA_PAIR_COLUMNS), "arena_summary": cols(ui::ARENA_SUMMARY_COLUMNS)})
            }
            "dialogs" => {
                let set = |c: &[ui::Choice]| c.iter().map(ui::Choice::to_json).collect::<Vec<_>>();
                json!({"memory_guard": {"arena": set(ui::DIALOG_ARENA), "lab": set(ui::DIALOG_LAB), "rerun": set(ui::DIALOG_RERUN), "chat_cap": set(ui::DIALOG_CHAT_CAP)}})
            }
            // ("about": the last of `WHAT`)
            _ => {
                // where the models root comes from: for the built-in place, where that is
                let root_source = ctx.read_settings(|s| match s.source(key::MODELS_ROOT) {
                    settings::Source::BuiltIn => match settings::def(key::MODELS_ROOT).map(|d| d.kind) {
                        Some(settings::Kind::Dir { place, .. }) => place.to_string(),
                        _ => settings::Source::BuiltIn.label(),
                    },
                    other => other.label(),
                });
                // (a test run's switch, not a setting: a test that would skip for a missing root fails)
                let strict = std::env::var("TACHIBANA_REQUIRE_ROOT").map(|s| s == "1").unwrap_or(false);
                json!({"name": TOOL_NAME, "version": TOOL_VERSION, "operations": OPS.len(), "root": ctx.root.display().to_string(), "root_source": root_source, "strict_root": strict})
            }
        };
        out.insert(w.clone(), value);
    }
    Ok(ctx.finish("describe", Value::Object(out), &[]))
}

// ---- result_view -----------------------------------------------------------------------------

pub fn result_view_schema() -> Value {
    json!({
        "type": "object",
        "properties": {
            "job_id": {"type": "string", "description": "The result of a job of this process (finished, or its partial rows while it runs). Give one of job_id, result and path."},
            "result": {"type": "object", "description": "A result object as an op returned it."},
            "path": {"type": "string", "description": "A result file, or a job directory holding result.json."},
            "op": {"type": "string", "description": "The operation the result came from, when the result does not say (it chooses the renderer and the follow-up actions)."},
            "arguments": {"type": "object", "description": "The arguments the result was made with, so that the follow-up actions (a neighbour, one more term, another site) are complete calls."},
            "overlay": {"type": "array", "items": {"type": "object"}, "description": "More results of the same projection (latent_project at other sites of the store): their points are drawn into the scatter of the first, each site in its own PC1 x PC2, coloured by layer."},
            "drill": {
                "type": "object",
                "description": "Open one cell of a heatmap marked `drill` as a section of its own (an attention head's query x key pattern): the answer has that section after its parent.",
                "properties": {
                    "section": {"type": "integer", "minimum": 0, "description": "The index of the heatmap in `sections`."},
                    "row": {"type": "integer", "minimum": 0, "description": "The row of the cell."},
                    "col": {"type": "integer", "minimum": 0, "description": "The column of the cell."}
                },
                "required": ["section", "row", "col"],
                "additionalProperties": false
            }
        },
        "additionalProperties": false
    })
}

#[derive(Debug, Deserialize, Default)]
#[serde(deny_unknown_fields)]
struct ResultViewArgs {
    #[serde(default)]
    job_id: Option<String>,
    #[serde(default)]
    result: Option<Value>,
    #[serde(default)]
    path: Option<String>,
    #[serde(default)]
    op: Option<String>,
    #[serde(default)]
    arguments: Option<Value>,
    #[serde(default)]
    overlay: Option<Vec<Value>>,
    #[serde(default)]
    drill: Option<DrillArg>,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct DrillArg {
    section: usize,
    row: usize,
    col: usize,
}

fn read_json(path: &Path) -> Result<Value> {
    let text = std::fs::read_to_string(path).map_err(|e| bad(format!("reading {}: {e}", path.display())))?;
    serde_json::from_str(&text).map_err(|e| bad(format!("{}: not JSON ({e})", path.display())))
}

/// `result_view`: the summary of a result and its sections (heatmap, bars, table, scatter,
/// text pair, tokens, lines), chosen by the result's `schema` string, with the calls a
/// front end offers from it. Passive.
pub fn result_view(ctx: &Ctx, a: Value, _ctl: &JobCtl) -> Result<Value> {
    let a: ResultViewArgs = args(a)?;
    let given = [a.job_id.is_some(), a.result.is_some(), a.path.is_some()].iter().filter(|x| **x).count();
    if given != 1 {
        return Err(bad("give one of job_id, result and path"));
    }
    if let Some(name) = a.op.as_deref() {
        find_op(name).ok_or_else(|| bad(format!("unknown operation {name:?}")))?;
    }
    if a.arguments.as_ref().map(|x| !x.is_object()).unwrap_or(false) {
        return Err(bad("arguments must be an object: the arguments the result was made with"));
    }
    let overlay = a.overlay.unwrap_or_default();
    if overlay.iter().any(|x| !x.is_object()) {
        return Err(bad("overlay must be result objects"));
    }
    let drill = a.drill.map(|d| (d.section, d.row, d.col));
    let shaped = |value: &Value, op: Option<&str>, title: Option<&str>| view::view(&view::Request { value, op, arguments: a.arguments.as_ref(), overlay: &overlay, drill, title }, &ctx.tok).map_err(bad);
    let out = if let Some(id) = a.job_id.as_deref() {
        let job = ctx.jobs.get(id).ok_or_else(|| bad(format!("no job {id:?} in this process")))?;
        let op = a.op.as_deref().unwrap_or(job.op);
        match job.state() {
            super::jobs::JobState::Done(v) => shaped(&v, Some(op), Some(id))?,
            super::jobs::JobState::Failed(e) => {
                let mut m = view::message(&format!("{id} · failed"), vec![e], &job.status(false, true));
                m["op"] = json!(op);
                m
            }
            super::jobs::JobState::Cancelled => {
                let mut m = view::message(&format!("{id} · cancelled"), vec!["The job was cancelled.".into()], &job.status(false, true));
                m["op"] = json!(op);
                m
            }
            // still on its way: its status, with the rows it has so far
            state => view::view(&view::Request { value: &job.status(false, true), op: None, arguments: None, overlay: &[], drill: None, title: Some(&format!("{id} · {}", state.name())) }, &ctx.tok).map(|mut v| {
                v["op"] = json!(op);
                v
            })
            .map_err(bad)?,
        }
    } else if let Some(path) = a.path.as_deref() {
        if path.trim().is_empty() {
            return Err(bad("path is empty: a result file, or a job directory holding result.json"));
        }
        let p = expand_home(path.trim());
        let file = if p.is_dir() { p.join("result.json") } else { p };
        let v = read_json(&file)?;
        shaped(&v, a.op.as_deref(), Some(&file.display().to_string()))?
    } else {
        let v = a.result.unwrap_or(Value::Null);
        if !v.is_object() {
            return Err(bad("result must be an object: a result as an op returned it"));
        }
        shaped(&v, a.op.as_deref(), None)?
    };
    // (`schema` is this op's own, as in every result: the schema that chose the renderer
    // is `result_schema`)
    let mut out = out;
    let schema = out.as_object_mut().and_then(|o| o.remove("schema")).unwrap_or(Value::Null);
    out["result_schema"] = schema;
    Ok(ctx.finish("result_view", out, &[]))
}

// ---- form files ------------------------------------------------------------------------------

pub fn form_save_schema() -> Value {
    json!({
        "type": "object",
        "properties": {
            "op": {"type": "string", "description": "The operation the form is for."},
            "arguments": {"type": "object", "description": "The arguments as filled in so far (they need not be complete)."},
            "path": {"type": "string", "description": "The file to write (schema lain-eval/lab-form/v1)."}
        },
        "required": ["op", "arguments", "path"],
        "additionalProperties": false
    })
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct FormSaveArgs {
    op: String,
    arguments: Value,
    path: String,
}

/// `form_save`: writes a lab form file at an explicit path.
pub fn form_save(ctx: &Ctx, a: Value, _ctl: &JobCtl) -> Result<Value> {
    let a: FormSaveArgs = args(a)?;
    let op = find_op(&a.op).ok_or_else(|| bad(format!("unknown operation {:?}", a.op)))?;
    if !a.arguments.is_object() {
        return Err(bad("arguments must be an object: the arguments of the form, complete or not"));
    }
    if a.path.trim().is_empty() {
        return Err(bad("path is empty: the file to write"));
    }
    let path = expand_home(a.path.trim());
    // a form is never written over the settings file this run reads, whoever asks
    if let Some(protected) = ctx.protected_settings_file() {
        if settings::same_file(&path, &protected) {
            return Err(bad(format!("refused: {} is the settings file of this run, and a form is no settings file. Save the form elsewhere", path.display())));
        }
    }
    let text = serde_json::to_string_pretty(&form::file(op.name, &a.arguments))? + "\n";
    super::write_atomic(&path, text.as_bytes())?;
    Ok(ctx.finish("form_save", json!({"path": path.display().to_string(), "bytes": text.len()}), &[]))
}

pub fn form_load_schema() -> Value {
    json!({"type": "object", "properties": {"path": {"type": "string", "description": "A form file written by form_save or by the TUI's lab; a bare argument object is read as arguments without an op."}}, "required": ["path"], "additionalProperties": false})
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct FormLoadArgs {
    path: String,
}

/// `form_load`: reads a lab form file. Passive.
pub fn form_load(ctx: &Ctx, a: Value, _ctl: &JobCtl) -> Result<Value> {
    let a: FormLoadArgs = args(a)?;
    if a.path.trim().is_empty() {
        return Err(bad("path is empty: a form file"));
    }
    let path = expand_home(a.path.trim());
    if let Ok(meta) = std::fs::metadata(&path) {
        if meta.is_file() && meta.len() > FORM_FILE_MAX {
            return Err(bad(format!("{}: {} bytes is no form file (at most {FORM_FILE_MAX})", path.display(), meta.len())));
        }
    }
    let v = read_json(&path)?;
    let (op, arguments) = form::parse_file(&v);
    if let Some(name) = &op {
        if find_op(name).is_none() {
            return Err(bad(format!("{}: the form is for {name:?}, which is not an operation of this build", path.display())));
        }
    }
    if !arguments.is_object() {
        return Err(bad(format!("{}: not a form file (its arguments are no object)", path.display())));
    }
    Ok(ctx.finish("form_load", json!({"path": path.display().to_string(), "op": op, "arguments": arguments}), &[]))
}

// ---- fs_list ---------------------------------------------------------------------------------

pub fn fs_list_schema() -> Value {
    json!({
        "type": "object",
        "properties": {
            "dir": {"type": "string", "description": "The directory to list. Left out: where file browsers open (the setting paths.browse, else the models root). A path that is no directory is listed from the nearest directory above it: `exact` is then false, `asked` is the path as it was read, and `select` the entry of `dir` that leads to it, when there is one."},
            "prefix": {"type": "string", "description": "Only entries whose name starts with this; the result then carries `completion`, the longest common continuation. An empty prefix matches every entry: `completion` is then what all of them share (empty when nothing)."},
            "hidden": {"type": "boolean", "default": false, "description": "Include entries whose name starts with a dot (default false)."}
        },
        "additionalProperties": false
    })
}

#[derive(Debug, Deserialize, Default)]
#[serde(deny_unknown_fields)]
struct FsListArgs {
    #[serde(default)]
    dir: Option<String>,
    #[serde(default)]
    prefix: Option<String>,
    #[serde(default)]
    hidden: Option<bool>,
}

/// Where file browsers open for this run: the setting `paths.browse` (a directory, or the
/// last one used, which the front end keeps as its state `browse_dir`), else the models
/// root. A run reads the setting by its own rules: a headless one never reads it.
fn browse_home(ctx: &Ctx) -> PathBuf {
    ctx.read_settings(|s| match s.text(key::BROWSE).as_deref() {
        Some("last") => s.state("browse_dir").and_then(|v| v.as_str()).map(PathBuf::from),
        _ => s.path(key::BROWSE),
    })
    .filter(|p| p.is_dir())
    .unwrap_or_else(|| ctx.root.clone())
}

/// The directory a text names, and the entry of it the text leads to: the text itself
/// when it is a directory, else the nearest directory above it that exists (a file is
/// selected in its directory). A relative path is taken from the working directory when
/// its first part exists there, else from `home`.
///
/// The third value is the path the text names, as it was read (`~` expanded, a relative
/// path placed), whether or not anything is there; `None` for an empty text.
fn nearest_dir(text: &str, home: &Path) -> (PathBuf, Option<String>, Option<PathBuf>) {
    let t = text.trim();
    if t.is_empty() {
        return (home.to_path_buf(), None, None);
    }
    let p = expand_home(t);
    let here = p.components().next().map(|c| Path::new(c.as_os_str()).exists()).unwrap_or(false);
    let p = if p.is_relative() && !here { home.join(&p) } else { p };
    let mut below: Option<&Path> = None;
    for a in p.ancestors() {
        if a.as_os_str().is_empty() {
            break;
        }
        if a.is_dir() {
            return (a.to_path_buf(), below.and_then(|c| c.file_name()).and_then(|n| n.to_str()).map(String::from), Some(p.clone()));
        }
        below = Some(a);
    }
    (home.to_path_buf(), None, Some(p))
}

/// A path as `fs_list` says it: one taken from the working directory in full.
fn in_full(p: PathBuf) -> PathBuf {
    if p.is_relative() {
        std::env::current_dir().map(|c| c.join(&p)).unwrap_or(p)
    } else {
        p
    }
}

/// `fs_list`: the entries of one directory, directories first, at most `FS_LIST_MAX`. Reads
/// names and kinds, never a file. Passive.
pub fn fs_list(ctx: &Ctx, a: Value, _ctl: &JobCtl) -> Result<Value> {
    let a: FsListArgs = args(a)?;
    let home = browse_home(ctx);
    let (dir, select, asked) = nearest_dir(a.dir.as_deref().unwrap_or(""), &home);
    // (a path taken from the working directory is said in full, so that it has a parent)
    let dir = in_full(dir);
    // an empty prefix is a prefix too: every entry matches it, and what they all share is
    // its completion (what a path box completes right after a `/`)
    let prefix = a.prefix.as_deref();
    // a name that starts with a dot is listed when it is asked for by name
    let dotted = |s: Option<&str>| s.map(|n| n.starts_with('.')).unwrap_or(false);
    let hidden = a.hidden.unwrap_or(false) || dotted(select.as_deref()) || dotted(prefix);
    let mut out = json!({"dir": dir.display().to_string(), "home": home.display().to_string(), "hidden": hidden});
    // whether `dir` is the directory that was asked for (none asked: where browsers open),
    // or the nearest one above a path that is no directory; `asked` is that path in full
    match asked.map(in_full) {
        Some(asked) => {
            out["exact"] = json!(asked.components().eq(dir.components()));
            out["asked"] = json!(asked.display().to_string());
        }
        None => out["exact"] = json!(true),
    }
    if let Some(parent) = dir.parent().filter(|p| !p.as_os_str().is_empty()) {
        out["parent"] = json!(parent.display().to_string());
    }
    // (name, is a directory, bytes of a file, is a link)
    let mut entries: Vec<(String, bool, Option<u64>, bool)> = Vec::new();
    match std::fs::read_dir(&dir) {
        Ok(rd) => {
            for e in rd.filter_map(|e| e.ok()) {
                // a name that is no text cannot be typed or sent: it is not listed
                let Ok(name) = e.file_name().into_string() else { continue };
                if name.starts_with('.') && !hidden {
                    continue;
                }
                if prefix.map(|p| !name.starts_with(p)).unwrap_or(false) {
                    continue;
                }
                let link = e.file_type().map(|t| t.is_symlink()).unwrap_or(false);
                // what a link leads to is what it is listed as; one that leads nowhere is a file
                let (is_dir, bytes) = match std::fs::metadata(e.path()) {
                    Ok(m) if m.is_dir() => (true, None),
                    Ok(m) => (false, Some(m.len())),
                    Err(_) => (false, None),
                };
                entries.push((name, is_dir, bytes, link));
            }
            entries.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.to_lowercase().cmp(&b.0.to_lowercase())).then_with(|| a.0.cmp(&b.0)));
        }
        Err(e) => out["error"] = json!(format!("{e}")),
    }
    if let Some(p) = prefix {
        // as far as the names agree: one match is completed (a directory with its `/`)
        let names: Vec<String> = entries.iter().map(|(n, d, _, _)| if *d { format!("{n}/") } else { n.clone() }).collect();
        out["completion"] = match names.first() {
            Some(first) => {
                let common: String = names.iter().fold(first.clone(), |acc, n| acc.chars().zip(n.chars()).take_while(|(a, b)| a == b).map(|(a, _)| a).collect());
                json!(if common.len() >= p.len() { common } else { p.to_string() })
            }
            None => Value::Null,
        };
    }
    if let Some(s) = select.filter(|s| entries.iter().any(|(n, ..)| n == s)) {
        out["select"] = json!(s);
    }
    if entries.len() > FS_LIST_MAX {
        out["truncated"] = json!(true);
        out["total"] = json!(entries.len());
        entries.truncate(FS_LIST_MAX);
    }
    out["entries"] = Value::Array(
        entries
            .into_iter()
            .map(|(name, is_dir, bytes, link)| {
                let mut e = json!({"name": name, "kind": if is_dir { "dir" } else { "file" }});
                if let Some(b) = bytes {
                    e["bytes"] = json!(b);
                }
                if link {
                    e["link"] = json!(true);
                }
                e
            })
            .collect(),
    );
    Ok(ctx.finish("fs_list", out, &[]))
}
