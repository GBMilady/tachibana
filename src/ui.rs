//! What every front end shows, as data: the action table (every menu entry, strip control,
//! key, hint and tip, with what it does), the views and their panes, the groups of the lab's
//! operations, the choices of the memory-guard dialogs, and the columns of the eval and
//! arena tables. Defined once, here, and served to every front end by the op `describe`:
//! the terminal, the web page and an MCP client read the same rows.
//!
//! No terminal type and no key type of any toolkit appears here. A key is text, parsed by
//! the front end that binds it:
//!
//! ```text
//! key  = [ "Ctrl-" | "Shift-" | "Alt-" ] name
//! name = one character (`q`, `Q`, `[`, `?`, `+`)
//!      | Enter | Esc | Tab | Space | Del | Home | End | Left | Right | Up | Down | PgUp | PgDn | F1 .. F12
//! ```
//!
//! A letter after `Ctrl-` or `Alt-` is written in capitals (`Ctrl-R`) and means the chord,
//! whatever the case; `Shift-Tab` is the back tab.
//!
//! One table of actions, and everything that names an action is generated from it: the keys
//! at the right end of the status row, the seven menus of the menu bar, the foot of an open
//! menu, the balloon of a control, the strip of a view, the key reference. A row may be any
//! of these at once:
//!
//! - `hint`: its short label on the status row, in the views of `views` and the panes of
//!   `panes`, the lower `rank` first, table order within one rank;
//! - `menu` and `label`: its entry in a menu of the bar, in table order. Rows that share an
//!   `id` are one entry: the row of the current view is the one shown, so `Max new tokens`
//!   reads `Reply cap` in chat. An entry whose rows do not apply to the current view stays
//!   in its place, unavailable, and says where it applies;
//! - `tip`: what the balloon and the menu's foot say. A row that stands for a setting
//!   (`setting`) starts with the setting's own definition (`settings::DEFS`); a row that
//!   opens the lab on an op (`Effect::Lab`) ends with the op's summary from the registry;
//! - `strip` and `ctl`: a control of the view's strip, in table order (`strip_first` buttons
//!   before the other buttons);
//! - `help`: a line of the key reference, in table order, the current view's lines first.
//!
//! Entries that are lists of something else are not rows: the groups of the Tools menu come
//! from `GROUPS` and the registry, the themes from `themes::THEMES`. One row each
//! (`tools.groups`, `view.theme`) says where they go and what their foot starts with.

use serde_json::{json, Value};

// ---- groups of operations ------------------------------------------------------------------

/// The groups the lab lists the operations under, in the order of the Tools menu. An index
/// into this is the `group` of an op in `describe {what: ["ops"]}`.
pub const GROUPS: [&str; 22] = [
    "Operations",
    "Eval suite",
    "Precision",
    "Bulk and distill",
    "Model diff and watch",
    "Chat lab",
    "RL",
    "Corpus",
    "Trace",
    "Steer",
    "Latent",
    "Adapters",
    "Other tools",
    "Memory governor",
    "Settings",
    "Runs",
    "Front end",
    "Workflows",
    "Security",
    "Cluster",
    "Harness",
    "Scripting & Scheduler",
];

/// The group an op is listed under: the tables of docs/mcp.md (operations, wrapped library
/// tools, memory governor, adapters, settings, runs, front end, workflows, security, cluster,
/// harness, scripting & scheduler), the wrapped tools split by the tool's doc. Only the
/// grouping reads names; an op nobody placed is listed under "Other tools".
pub fn group_of(name: &str) -> usize {
    const CORE: [&str; 18] = ["models", "model_info", "tokenize", "generate", "compare", "score", "verify", "eval", "bench", "chat_script", "chat_open", "chat_send", "chat_state", "chat_edit", "chat_close", "job_status", "job_cancel", "jobs"];
    const FRONT: [&str; 6] = ["events", "describe", "result_view", "form_save", "form_load", "fs_list"];
    let p = |s: &str| name.starts_with(s);
    if CORE.contains(&name) {
        0
    } else if p("workflow_") || matches!(name, "data_transform" | "prompt_template" | "batch_fanout") {
        17
    } else if p("auth_") || name == "audit_log" {
        18
    } else if p("cluster_") || p("provider") {
        19
    } else if p("harness_") || p("artifact") {
        20
    } else if p("script_") || p("notebook_") || p("schedule_") {
        21
    } else if p("run_") || name == "prompts" {
        // run_plan, run_start, run_retune, run_stop, run_state, run_flag, run_close, prompts
        15
    } else if FRONT.contains(&name) {
        16
    } else if p("resources") || matches!(name, "models_loaded" | "model_unload" | "gpu_guard_status" | "compute_canary") {
        13
    } else if p("settings_") {
        // settings_get, settings_set, settings_write, settings_profile
        14
    } else if p("adapter") || name == "xray_lora" {
        // adapter_load, adapters, adapter_unload, adapter_route, xray_lora (docs/lora.md)
        11
    } else if p("suite") || matches!(name, "prefix_splice_eval" | "eval_receipt" | "evidence_bundle") {
        1
    } else if p("precision") || name == "quant_policy" {
        2
    } else if p("bulk") || matches!(name, "prompt_matrix" | "distill_dump") {
        3
    } else if matches!(name, "model_diff" | "watch" | "weight_merge" | "xray_probe" | "xray_diff") {
        4
    } else if p("chat_") || matches!(name, "scenario" | "recall" | "gates" | "budget") {
        5
    } else if p("rl_") {
        6
    } else if p("corpus") {
        7
    } else if p("trace") || matches!(name, "probe_sites" | "tuned_lens" | "hybrid_anatomy" | "flight_recorder") {
        8
    } else if p("neuron") || p("steer") || p("moe") || matches!(name, "static_xray" | "interocept" | "causal_sweep") {
        9
    } else if p("latent") || matches!(name, "bookmark_manage" | "bookmark_search") {
        10
    } else {
        12
    }
}

// ---- effects -------------------------------------------------------------------------------

/// What an action does. Data, so that no front end writes it a second time.
#[derive(Debug, Clone, Copy)]
pub enum Effect {
    /// Call an op. A string of the arguments that starts with `$` is a placeholder the front
    /// end fills from its state (`PLACEHOLDERS`):
    ///
    /// - `"$setting:<key>"`: the value in force of that setting;
    /// - `"$run"`: the run of the view in front; `"$session"`: its chat session;
    /// - `"$model"`: the highlighted model's id; `"$side"`: the focused side of the run;
    /// - `"$text"`: the unsent text of the view's prompt or message box;
    /// - `"$value"`: the value of the row's `setting` after the step or flip that was
    ///   asked for, by the setting's own definition (the row is a control whose value
    ///   belongs to something else than the settings: a conversation's reply cap);
    /// - `"$ledger"`: the flag ledger in force (the setting `paths.flags`, else its
    ///   default place); it may be followed by a path below it (`"$ledger/export"`).
    Op { op: &'static str, arguments: fn() -> Value },
    /// A step or a flip of a setting, by the setting's own definition (range, step,
    /// choices): `settings_set` with `scope`.
    Setting { key: &'static str, scope: &'static str },
    /// Call an op with `arg` set to the next of `values` (the memory guard until exit:
    /// `resources_policy`, `policy` over `["clear", "off", "enforce"]`).
    Cycle { op: &'static str, arguments: fn() -> Value, arg: &'static str, values: &'static [&'static str] },
    /// Open the lab on an op with fields filled where the op has them (`"model"`: the
    /// highlighted model; `"ledger"`: the flag ledger in force).
    Lab { op: &'static str, fill: &'static [&'static str] },
    /// The front end's own: `LOCALS` names every one.
    Local { name: &'static str },
}

impl Effect {
    /// `{kind: "op", op, arguments}` | `{kind: "setting", key, scope}` | `{kind: "cycle", op,
    /// arguments, arg, values}` | `{kind: "lab", op, fill}` | `{kind: "local", name}`.
    pub fn to_json(&self) -> Value {
        match self {
            Effect::Op { op, arguments } => json!({"kind": "op", "op": op, "arguments": arguments()}),
            Effect::Setting { key, scope } => json!({"kind": "setting", "key": key, "scope": scope}),
            Effect::Cycle { op, arguments, arg, values } => json!({"kind": "cycle", "op": op, "arguments": arguments(), "arg": arg, "values": values}),
            Effect::Lab { op, fill } => json!({"kind": "lab", "op": op, "fill": fill}),
            Effect::Local { name } => json!({"kind": "local", "name": name}),
        }
    }
}

/// The placeholders an `Effect::Op` or `Effect::Cycle` may hold in its arguments. The first
/// is a prefix (`$setting:sampling.seed`); `$ledger` may be followed by a path below it.
pub const PLACEHOLDERS: [&str; 8] = ["$setting:", "$run", "$session", "$model", "$side", "$text", "$value", "$ledger"];

/// The local effects that are not the id of their action: what each front end must be able
/// to do by itself. Every other local effect is named after the one action that has it
/// (`"arena.zoom"`, `"help.keys"`), and is that action's own behaviour in the front end:
/// a draft that is edited (the arena's slots, the prompt), a dialog that is opened, a
/// table that is sorted or switched.
///
/// - `none`: nothing (a row that only explains, or an entry that is never available);
/// - `key`: types the row's key in the pane that has the keyboard;
/// - `run`: the run button of the view in front: starts what the view runs, and stops it
///   while it runs (playground and arena: `run_start` / `run_stop`; chat: `chat_send` and
///   the cancel of that call; eval: the job `eval` / `job_cancel`; lab: the selected op with
///   the form's arguments);
/// - `view:<id>`: opens that view; `focus:<pane>`: gives that pane the keyboard;
/// - `retry_without_guard`: makes the refused call again with `mem_guard: "off"`;
///   `cancel`: closes the dialog and does nothing.
pub const LOCALS: [&str; 7] = ["none", "key", "run", "view:", "focus:", "retry_without_guard", "cancel"];

/// `{}`: the arguments of an effect that needs none.
pub fn no_arguments() -> Value {
    json!({})
}

const fn local(name: &'static str) -> Effect {
    Effect::Local { name }
}

const fn op(op: &'static str, arguments: fn() -> Value) -> Effect {
    Effect::Op { op, arguments }
}

/// The sampling settings a control of a view can change: what "Back to my defaults" clears
/// for the session and "Save these as my defaults" writes.
pub const SAMPLING_KEYS: [&str; 10] = ["sampling.temperature", "sampling.top_p", "sampling.max_tokens", "sampling.seed", "sampling.seed_random", "chat.seed_random", "sampling.precision", "sampling.top_k", "tui.pace", "tui.heat"];

fn run_of() -> Value {
    json!({"run_id": "$run"})
}
fn chat_script() -> Value {
    json!({"session_id": "$session", "op": "script_reply", "args": {"text": "$text"}})
}
fn chat_regenerate() -> Value {
    json!({"session_id": "$session", "op": "regenerate"})
}
fn chat_undo() -> Value {
    json!({"session_id": "$session", "op": "undo"})
}
fn chat_reply_cap() -> Value {
    json!({"session_id": "$session", "op": "set_config", "args": {"reply_cap": "$value"}})
}
fn chat_new() -> Value {
    json!({"session_id": "$session", "op": "clear_turns"})
}
fn eval_files_clear() -> Value {
    json!({"values": {"eval.files": null}, "scope": "session"})
}
fn model_config() -> Value {
    json!({"model": "$model", "weights": false})
}
fn sampling_reset() -> Value {
    let values: serde_json::Map<String, Value> = SAMPLING_KEYS.iter().map(|k| (k.to_string(), Value::Null)).collect();
    json!({"values": values, "scope": "session"})
}
fn sampling_save() -> Value {
    json!({"scope": "saved", "from": "session", "keys": SAMPLING_KEYS})
}
fn chat_good() -> Value {
    json!({"session_id": "$session", "scope": "reply", "label": "good", "ledger": "$ledger"})
}
fn chat_bad() -> Value {
    json!({"session_id": "$session", "scope": "reply", "label": "bad", "ledger": "$ledger"})
}
fn flag_replaced() -> Value {
    json!({"session_id": "$session", "scope": "replaced", "label": "bad", "ledger": "$ledger"})
}
fn run_good() -> Value {
    json!({"run_id": "$run", "label": "good", "ledger": "$ledger"})
}
fn run_bad() -> Value {
    json!({"run_id": "$run", "label": "bad", "ledger": "$ledger"})
}
fn run_winner() -> Value {
    json!({"run_id": "$run", "winner": "$side", "ledger": "$ledger"})
}
fn flags_export() -> Value {
    json!({"ledger": "$ledger", "out_dir": "$ledger/export"})
}
fn until_exit() -> Value {
    json!({"scope": "process"})
}
fn guard_off_session() -> Value {
    json!({"scope": "session", "policy": "off"})
}
fn guard_off_process() -> Value {
    json!({"scope": "process", "policy": "off"})
}

// ---- actions -------------------------------------------------------------------------------

/// The keys of an action in a browser, where they differ from the terminal's (a browser
/// keeps some chords for itself). `mac` and `other` are the keys on macOS and on Windows or
/// Linux, in place of the action's `keys`; a platform left empty keeps `keys`. `none`: no
/// key in a browser on any platform.
///
/// `label` and `tip` are the row's words in a browser, where they are not the terminal's:
/// what quits the terminal app stops the server behind a page. Empty: the row's own.
#[derive(Debug, Clone, Copy, Default)]
pub struct WebKeys {
    pub mac: &'static [&'static str],
    pub other: &'static [&'static str],
    pub none: bool,
    pub label: &'static str,
    pub tip: &'static str,
}

const fn web(mac: &'static [&'static str], other: &'static [&'static str]) -> Option<WebKeys> {
    Some(WebKeys { mac, other, none: false, label: "", tip: "" })
}

/// Copying text must stay copying text.
const NO_WEB_KEY: Option<WebKeys> = Some(WebKeys { mac: &[], other: &[], none: true, label: "", tip: "" });

/// Quitting, in a browser: no key (Ctrl-C copies), and it is the server that stops.
const WEB_QUIT: Option<WebKeys> = match NO_WEB_KEY {
    Some(no_key) => Some(WebKeys { label: "Stop the server", tip: "Stops what is running and stops the server. The page then has nothing to talk to.", ..no_key }),
    None => None,
};

/// One row of the action table: a menu entry, a strip control, a key, a hint, a line of the
/// key reference, or several of them.
#[derive(Debug, Clone, Copy)]
pub struct Action {
    /// Stable id (`"sampling.temperature"`, `"arena.slot.remove"`): what a balloon and a
    /// strip control carry. Empty for a row that is only a hint or a line of the key
    /// reference. Rows of different views may share one: they are the same entry.
    pub id: &'static str,
    /// Its name: the menu entry, the title of its balloon. Empty: none.
    pub label: &'static str,
    /// The menu it is an entry of (one of `MENUS`); none for a row that is no entry.
    pub menu: Option<&'static str>,
    /// What it is, in a sentence or two: the balloon's text and the foot of the menu.
    pub tip: &'static str,
    /// The key a click on the hint, the menu entry or the strip control sends (one, in the
    /// grammar of the module doc); empty for a row that stands for several keys or does
    /// something no key does.
    pub keys: &'static [&'static str],
    /// A stepper's key for the other direction (`"T"` for `"t"`).
    pub back: &'static [&'static str],
    pub web: Option<WebKeys>,
    /// The views it applies to (ids of `VIEWS`); empty: every view.
    pub views: &'static [&'static str],
    /// The panes in which the status row shows its hint (ids of `PANES`); empty: none.
    pub panes: &'static [&'static str],
    /// What kind of control it is, on the strip and in a balloon: `"none"`, `"stepper"`
    /// (steps both ways: `keys` forward, `back` the other way), `"toggle"` (flips, or goes
    /// round a short cycle, whichever way it is pressed) or `"button"`.
    pub ctl: &'static str,
    /// Its name on the strip (`temp`, `add file`), when it is a strip control.
    pub strip: Option<&'static str>,
    /// The setting it changes for the session (a key of `settings::DEFS`). Its definition,
    /// range and default come from there.
    pub setting: Option<&'static str>,
    /// A separator is drawn above its menu entry.
    pub sep: bool,
    /// Place among the hints: lower first, table order within one rank. (The order of a
    /// menu, of the strip and of the key reference is table order.)
    pub rank: u16,
    /// Its label on the status row.
    pub hint: Option<&'static str>,
    /// Its line of the key reference.
    pub help: Option<&'static str>,
    pub effect: Effect,
    /// The key as shown (`t T`, `← →`, `? ?`, `Ctrl-L`): on the status row, in a menu, in a
    /// balloon and in the key reference. Empty: none.
    pub shown: &'static str,
    /// What its current value is read from, for the menu, the strip and the balloon's
    /// `now` (`VALUES`); none for a row that shows no value.
    pub value: Option<&'static str>,
    /// Its key is typed in the pane that has the keyboard, not in key mode (`Tab`).
    pub here: bool,
    /// Among the buttons of the strip it comes first, whatever its place in its menu.
    pub strip_first: bool,
}

impl Action {
    /// `{id, label, menu?, tip, keys, back?, web?: {mac?, other?, none?, label?, tip?}, views, panes, ctl,
    /// strip?, setting?, sep, rank, hint?, help?, effect, shown, value?, here, strip_first}`.
    pub fn to_json(&self) -> Value {
        let mut v = json!({"id": self.id, "label": self.label, "tip": self.tip, "keys": self.keys, "views": self.views, "panes": self.panes, "ctl": self.ctl, "sep": self.sep, "rank": self.rank, "effect": self.effect.to_json(), "shown": self.shown, "here": self.here, "strip_first": self.strip_first});
        let mut opt = |k: &str, x: Option<&'static str>| {
            if let Some(x) = x {
                v[k] = json!(x);
            }
        };
        opt("menu", self.menu);
        opt("strip", self.strip);
        opt("setting", self.setting);
        opt("hint", self.hint);
        opt("help", self.help);
        opt("value", self.value);
        if !self.back.is_empty() {
            v["back"] = json!(self.back);
        }
        if let Some(w) = &self.web {
            let mut keys = json!({});
            if !w.mac.is_empty() {
                keys["mac"] = json!(w.mac);
            }
            if !w.other.is_empty() {
                keys["other"] = json!(w.other);
            }
            if w.none {
                keys["none"] = json!(true);
            }
            if !w.label.is_empty() {
                keys["label"] = json!(w.label);
            }
            if !w.tip.is_empty() {
                keys["tip"] = json!(w.tip);
            }
            v["web"] = keys;
        }
        v
    }
}

/// The menus of the bar, in order. The fourth is the view's own: the bar shows it under
/// the name of the view in front (`View::name`).
pub const MENUS: [&str; 7] = ["Model", "Sampling", "View", "Own", "Flags", "Tools", "Help"];
/// The place of the view's own menu in `MENUS`.
pub const OWN_MENU: usize = 3;

/// Every pane that can have the keyboard, in the order of the terminal's focus bits (pane
/// `i` is bit `i`): the first pane of a view (the model list, the chat's transcript in key
/// mode, the lab's operations, the groups of the settings), the prompt or message box, the
/// eval's path box, the chat's State panel and a field of it being edited, the token
/// palette, the lab's arguments, result, jobs and text box, the output, the strip, a table
/// (arena: the token table; eval: the results), the eval's detail, the settings list and
/// its edit box, an open menu, the key reference.
pub const PANES: [&str; 18] = ["normal", "prompt", "path", "side", "edit", "palette", "form", "result", "jobs", "lab_edit", "output", "strip", "table", "detail", "settings", "settings_edit", "menubar", "keyref"];
/// The panes in which a character is typed, so `?` is a character there and `F9` explains.
pub const TEXT_PANES: [&str; 5] = ["prompt", "path", "edit", "lab_edit", "settings_edit"];

/// What a row's `value` can name:
///
/// - `setting`: the value in force of the row's `setting`, as its definition shows it;
/// - `seed`: the seed (`42 fixed`), or `random` while the view draws one for every run;
/// - `top_k`: the MoE top-k in force (`4 native`, `2`, `native`);
/// - `arena.zoom`, `chat.raw`, `chat.context`: `on` or `off`, the front end's own;
/// - `arena.table`: `pair` or `all slots`; `eval.sort`: the column and direction, or `run
///   order`;
/// - `memory_guard`: the until-exit policy of the memory guard (`resources`:
///   `status.policy.process`, `default` when none is set).
pub const VALUES: [&str; 9] = ["setting", "seed", "top_k", "arena.zoom", "arena.table", "chat.raw", "chat.context", "eval.sort", "memory_guard"];

/// What `rank` is when nobody ranked the hint.
pub const RANK: u16 = 100;
/// The rank of `Tab next pane`. It closes the keys of a pane on the status row: what ranks
/// after it is in the menus, the balloons and the key reference, not on that row.
pub const RANK_TAB: u16 = 35;

/// A row with nothing set: the rows below say only what they have.
const ROW: Action = Action { id: "", label: "", menu: None, tip: "", keys: &[], back: &[], web: None, views: &[], panes: &[], ctl: "none", strip: None, setting: None, sep: false, rank: RANK, hint: None, help: None, effect: local("none"), shown: "", value: None, here: false, strip_first: false };

// The views and the panes the rows below name more than once.
const INTERACTIVE: &[&str] = &["playground", "arena", "chat", "eval"];
const PG: &[&str] = &["playground"];
const PG_AR: &[&str] = &["playground", "arena"];
const AR: &[&str] = &["arena"];
const CH: &[&str] = &["chat"];
const EV: &[&str] = &["eval"];
const LB: &[&str] = &["lab"];
const ST: &[&str] = &["settings"];
const PG_AR_EV: &[&str] = &["playground", "arena", "eval"];
const SAMPLING: &[&str] = &["playground", "arena", "chat"];
const KEYS: &[&str] = &["normal", "output", "table", "detail"];
const IN_NORMAL_OUTPUT: &[&str] = &["normal", "output"];
const IN_PROMPT: &[&str] = &["prompt"];
const IN_PROMPT_SIDE: &[&str] = &["prompt", "side"];
const IN_NORMAL: &[&str] = &["normal"];
const IN_NORMAL_TABLE: &[&str] = &["normal", "table"];
const LAB_PANES: &[&str] = &["normal", "form", "result", "jobs"];
const IN_FORM: &[&str] = &["form"];
const IN_RESULT_JOBS: &[&str] = &["result", "jobs"];
const IN_RESULT: &[&str] = &["result"];
const IN_SETTINGS: &[&str] = &["settings"];
const TAB_PANES: &[&str] = &["normal", "form", "result", "jobs", "output", "strip", "table", "detail", "settings"];
const IN_NORMAL_PROMPT: &[&str] = &["normal", "prompt"];
const NOT_TYPING: &[&str] = &["normal", "side", "palette", "form", "result", "jobs", "output", "strip", "table", "detail", "settings"];
const IN_SIDE: &[&str] = &["side"];
const IN_EDIT: &[&str] = &["edit"];
const IN_PALETTE: &[&str] = &["palette"];
const IN_PATH: &[&str] = &["path"];
const IN_STRIP: &[&str] = &["strip"];
const IN_SETTINGS_EDIT: &[&str] = &["settings_edit"];
const IN_JOBS: &[&str] = &["jobs"];
const IN_LAB_EDIT: &[&str] = &["lab_edit"];
const IN_MENUBAR: &[&str] = &["menubar"];
const IN_KEYREF: &[&str] = &["keyref"];

/// Every action, in table order: the order of a menu's entries, of the strip, of the key
/// reference, and of the hints within one rank.
pub static ACTIONS: &[Action] = &[
    Action { shown: "Enter", views: INTERACTIVE, help: Some("Enter runs: generate / every arena slot / send / eval suite; the run button does the same, and Esc stops"), ..ROW },
    Action { id: "run", shown: "Enter", keys: &["Enter"], views: PG, panes: KEYS, hint: Some("run"), label: "Run", menu: Some("Own"), tip: "Generates from the prompt with the highlighted model and the sampling values of the strip. While it runs this is Stop, and Esc does the same.", rank: 0, effect: local("run"), ..ROW },
    Action { id: "prompt.edit", shown: "i", keys: &["i"], views: PG_AR, panes: KEYS, hint: Some("prompt"), label: "Edit prompt", menu: Some("Own"), tip: "Puts the cursor in the prompt. Enter runs it, Esc leaves it. A click in the prompt does the same.", help: Some("i or / edits the prompt (Enter runs, Esc leaves)"), rank: 10, effect: local("focus:prompt"), ..ROW },
    Action { id: "prompt.previous", shown: "[", keys: &["["], views: PG, panes: KEYS, hint: Some("prev prompt"), label: "Previous built-in prompt", menu: Some("Own"), tip: "Puts the built-in prompt before this one into the prompt (eval_prompts.json of the models root).", help: Some("[ ] cycle the built-in prompts from eval_prompts.json"), ctl: "button", strip: Some("previous prompt"), rank: 40, effect: local("prompt.previous"), ..ROW },
    Action { id: "prompt.next", shown: "]", keys: &["]"], views: PG, panes: KEYS, hint: Some("next prompt"), label: "Next built-in prompt", menu: Some("Own"), tip: "Puts the next built-in prompt into the prompt (eval_prompts.json of the models root).", ctl: "button", strip: Some("next prompt"), rank: 41, effect: local("prompt.next"), ..ROW },
    Action { id: "run", shown: "Enter", keys: &["Enter"], views: AR, panes: KEYS, hint: Some("run all"), label: "Run all", menu: Some("Own"), tip: "Runs every slot on the same prompt and seed, in lockstep. While it runs this is Stop, and Esc does the same.", rank: 0, effect: local("run"), ..ROW },
    Action { shown: "← →", views: AR, panes: IN_NORMAL_OUTPUT, hint: Some("slot"), help: Some("arena: ← → (or , .) focus the previous / next slot · < > move it"), rank: 1, ..ROW },
    Action { shown: "+ -", views: AR, panes: KEYS, hint: Some("add, remove"), rank: 2, ..ROW },
    Action { id: "arena.models", views: AR, label: "Model list", menu: Some("Own"), tip: "Gives the model list the keyboard: ↑ ↓ highlight a model, a / b / + put it in a slot. Below 100 columns the list opens over the panes.", rank: 49, effect: local("focus:normal"), ..ROW },
    Action { id: "arena.slot.a", shown: "a", keys: &["a"], views: AR, panes: KEYS, hint: Some("to slot A"), label: "Highlighted model to slot A", menu: Some("Own"), tip: "Puts the highlighted model in slot A.", help: Some("arena: a / b put the highlighted model in slot A / B"), rank: 50, effect: local("arena.slot.a"), ..ROW },
    Action { id: "arena.slot.b", shown: "b", keys: &["b"], views: AR, panes: KEYS, hint: Some("to slot B"), label: "Highlighted model to slot B", menu: Some("Own"), tip: "Puts the highlighted model in slot B.", rank: 51, effect: local("arena.slot.b"), ..ROW },
    Action { id: "arena.slot.add", shown: "+", keys: &["+"], views: AR, label: "Add the highlighted model as a new slot", menu: Some("Own"), tip: "Adds the highlighted model as a new slot after the last one. Any number of slots can run side by side.", help: Some("arena: + adds the highlighted model as a new slot · - removes the focused slot"), effect: local("arena.slot.add"), ..ROW },
    Action { id: "arena.slot.remove", shown: "-", keys: &["-"], views: AR, label: "Remove the focused slot", menu: Some("Own"), tip: "Removes the focused slot. The arena keeps at least one.", effect: local("arena.slot.remove"), ..ROW },
    Action { id: "arena.slot.left", shown: "<", keys: &["<"], views: AR, panes: KEYS, hint: Some("move left"), label: "Move the focused slot left", menu: Some("Own"), tip: "Moves the focused slot one place to the left.", rank: 60, effect: local("arena.slot.left"), ..ROW },
    Action { id: "arena.slot.right", shown: ">", keys: &[">"], views: AR, panes: KEYS, hint: Some("move right"), label: "Move the focused slot right", menu: Some("Own"), tip: "Moves the focused slot one place to the right.", rank: 61, effect: local("arena.slot.right"), ..ROW },
    Action { id: "arena.slot.precision", shown: "Q", keys: &["Q"], views: AR, panes: KEYS, hint: Some("slot precision"), label: "Focused slot: precision", menu: Some("Own"), tip: "The focused slot's own precision: auto follows Sampling, Precision; then FP32, then N64-QAT.", help: Some("arena: Q / K set the focused slot's precision and MoE top-k (auto follows q / k)"), rank: 62, effect: local("arena.slot.precision"), ..ROW },
    Action { id: "arena.slot.top_k", shown: "K", keys: &["K"], views: AR, panes: KEYS, hint: Some("slot top-k"), label: "Focused slot: MoE top-k", menu: Some("Own"), tip: "The focused slot's own MoE top-k: auto follows Sampling, MoE top-k.", rank: 63, effect: local("arena.slot.top_k"), ..ROW },
    Action { id: "arena.slot.reference", shown: "R", keys: &["R"], views: AR, panes: KEYS, hint: Some("reference"), label: "Focused slot is the compare reference", menu: Some("Own"), tip: "Makes the focused slot the reference of the pair the token table compares.", help: Some("arena: R makes the focused slot the reference of the pair · Z zooms its pane · y pair / all-slots table"), rank: 64, effect: local("arena.slot.reference"), ..ROW },
    Action { id: "output.clear", shown: "Ctrl-L", keys: &["Ctrl-L"], web: web(&[], &["Alt-L"]), views: PG_AR, label: "Clear output", menu: Some("Own"), tip: "Stops the run and empties the output.", help: Some("Ctrl-L clears the output"), ctl: "button", strip: Some("clear output"), strip_first: true, effect: op("run_close", run_of), ..ROW },
    Action { shown: ",", keys: &[","], views: AR, effect: local("key"), ..ROW },
    Action { shown: ".", keys: &["."], views: AR, effect: local("key"), ..ROW },
    Action { id: "run", shown: "Enter", keys: &["Enter"], views: CH, panes: IN_PROMPT, hint: Some("send"), label: "Send", menu: Some("Own"), tip: "Sends the message. While the reply streams this is Stop, and Esc does the same.", rank: 0, effect: local("run"), ..ROW },
    Action { id: "chat.script", shown: "Ctrl-Y", keys: &["Ctrl-Y"], views: CH, panes: IN_PROMPT, hint: Some("send as assistant"), label: "Send as assistant (scripted reply)", menu: Some("Own"), tip: "Sends the text as the assistant's reply instead of generating one. It is processed exactly as model output: its tags are executed.", help: Some("chat: Ctrl-Y sends the text as the assistant's reply (scripted; runs the tag protocol)"), rank: 4, effect: op("chat_edit", chat_script), ..ROW },
    Action { id: "chat.regenerate", shown: "Ctrl-R", keys: &["Ctrl-R"], web: web(&[], &["Alt-R"]), views: CH, panes: IN_PROMPT, hint: Some("regenerate"), label: "Regenerate the last reply", menu: Some("Own"), tip: "Generates the last reply again. Memory is first put back to what it was before that turn.", help: Some("chat: Ctrl-R regenerates the last reply (memory restored first)"), ctl: "button", strip: Some("regenerate"), rank: 1, effect: op("chat_edit", chat_regenerate), ..ROW },
    Action { id: "chat.undo", shown: "Ctrl-Z", keys: &["Ctrl-Z"], views: CH, panes: IN_PROMPT, hint: Some("undo"), label: "Undo the last turn", menu: Some("Own"), tip: "Takes the last turn back and puts its message into the message box.", help: Some("chat: Ctrl-Z undoes the last turn and puts its message back"), ctl: "button", strip: Some("undo"), rank: 2, effect: op("chat_edit", chat_undo), ..ROW },
    Action { id: "chat.palette", shown: "Ctrl-T", keys: &["Ctrl-T"], web: web(&[], &["Alt-T"]), views: CH, panes: IN_PROMPT, hint: Some("tokens"), label: "Token palette", menu: Some("Own"), tip: "A list of the 32 special tokens and the 26 moods. Enter puts the selected one into the message.", help: Some("chat: Ctrl-T palette of the 32 specials and 26 moods"), rank: 3, effect: local("chat.palette"), ..ROW },
    Action { id: "chat.state", shown: "Tab", views: CH, label: "State panel", menu: Some("Own"), tip: "The session's settings, the bond and the agent's memory. ↑ ↓ select, ← → adjust, Enter edits, toggles or folds. Tab walks to it from the message by way of the transcript; this entry goes straight there. Below 100 columns it opens over the transcript.", rank: 5, effect: local("focus:side"), ..ROW },
    Action { shown: "Tab", keys: &["Tab"], views: CH, panes: IN_PROMPT_SIDE, hint: Some("next pane"), help: Some("chat: Tab goes from the message to the transcript, then to the State panel (↑↓ select, ← → adjust, Enter edit / toggle / fold)"), rank: 35, effect: local("key"), ..ROW },
    Action { id: "chat.new", shown: "Ctrl-L", keys: &["Ctrl-L"], web: web(&[], &["Alt-L"]), views: CH, panes: IN_NORMAL, hint: Some("new chat"), label: "New conversation", menu: Some("Own"), tip: "Starts a new conversation. The agent's memory is kept.", help: Some("chat: Ctrl-L starts a new conversation (memory kept)"), ctl: "button", strip: Some("new conversation"), rank: 70, effect: op("chat_edit", chat_new), ..ROW },
    Action { shown: "i", keys: &["i"], views: CH, panes: IN_NORMAL, hint: Some("message"), rank: 0, effect: local("key"), ..ROW },
    Action { shown: "Esc", keys: &["Esc"], views: CH, panes: IN_PROMPT, hint: Some("keys / stop"), rank: 90, effect: local("key"), ..ROW },
    Action { id: "run", shown: "Enter", keys: &["Enter"], views: EV, panes: KEYS, hint: Some("run"), label: "Run eval", menu: Some("Own"), tip: "Scores every runnable model in FP32 and N64-QAT, a MoE at each top-k, over the built-in prompts and your files, and writes a report. It keeps running while another view is in front.", rank: 0, effect: local("run"), ..ROW },
    Action { shown: "↑↓", views: EV, panes: IN_NORMAL_TABLE, hint: Some("row"), rank: 1, ..ROW },
    Action { id: "eval.file.add", shown: "f", keys: &["f"], views: EV, panes: KEYS, hint: Some("add file"), label: "Add an eval file", menu: Some("Own"), tip: "Adds a .txt or .jsonl prompt file to score beside the built-in prompts.", help: Some("eval: f adds a .txt / .jsonl file · x clears the files"), ctl: "button", strip: Some("add file"), rank: 3, effect: local("eval.file.add"), ..ROW },
    Action { id: "eval.file.clear", shown: "x", keys: &["x"], views: EV, panes: KEYS, hint: Some("clear files"), label: "Clear eval files", menu: Some("Own"), tip: "Takes every file you added off the list. The built-in prompts stay.", ctl: "button", strip: Some("clear files"), rank: 40, effect: op("settings_set", eval_files_clear), ..ROW },
    Action { id: "eval.sort.next", shown: "o", keys: &["o"], views: EV, panes: KEYS, hint: Some("sort"), label: "Sort by the next column", menu: Some("Own"), tip: "Sorts the table by the next column; after the last one it is in run order again. A click on a column header sorts by that column.", help: Some("eval: o sorts by the next column, O reverses (or click a column header)"), value: Some("eval.sort"), rank: 2, effect: local("eval.sort.next"), ..ROW },
    Action { id: "eval.sort.reverse", shown: "O", keys: &["O"], views: EV, panes: KEYS, hint: Some("reverse"), label: "Reverse", menu: Some("Own"), tip: "Reverses the direction of the sort.", rank: 41, effect: local("eval.sort.reverse"), ..ROW },
    Action { id: "run", shown: "Ctrl-R", keys: &["Ctrl-R"], web: web(&[], &["Alt-R"]), views: LB, panes: LAB_PANES, hint: Some("run"), label: "Run the selected op", menu: Some("Own"), tip: "Runs the selected operation with the arguments of the form. A job op goes to the Jobs panel and runs there.", help: Some("lab: Ctrl-R runs the selected op with the form's arguments (job ops go to the Jobs panel)"), ctl: "button", strip: Some("run"), rank: 3, effect: local("run"), ..ROW },
    Action { id: "lab.ops", views: LB, label: "Operations", menu: Some("Own"), tip: "Gives the list of operations the keyboard: ↑ ↓ pick one, typing filters by name. Below 100 columns the list opens over the form.", rank: 29, effect: local("focus:normal"), ..ROW },
    Action { id: "lab.form.save", shown: "Ctrl-S", keys: &["Ctrl-S"], views: LB, panes: IN_FORM, hint: Some("save form"), label: "Save the form…", menu: Some("Own"), tip: "Saves the form's arguments as a JSON file.", help: Some("lab: Ctrl-S saves the form as a JSON file · Ctrl-O loads one · Ctrl-P opens a result file or a job directory"), ctl: "button", strip: Some("save form"), rank: 45, effect: local("lab.form.save"), ..ROW },
    Action { id: "lab.form.load", shown: "Ctrl-O", keys: &["Ctrl-O"], views: LB, panes: IN_FORM, hint: Some("load form"), label: "Load a form…", menu: Some("Own"), tip: "Loads the arguments of a JSON file into the form.", ctl: "button", strip: Some("load form"), rank: 46, effect: local("lab.form.load"), ..ROW },
    Action { id: "lab.form.raw", shown: "Ctrl-E", keys: &["Ctrl-E"], views: LB, panes: IN_FORM, hint: Some("raw JSON"), label: "Selected field: form or raw JSON", menu: Some("Own"), tip: "Switches the selected field between the generated form and raw JSON.", help: Some("lab form: Ctrl-E switches the selected field between the generated form and raw JSON (the whole form: the Lab menu)"), ctl: "button", strip: Some("raw JSON"), rank: 44, effect: local("lab.form.raw"), ..ROW },
    Action { id: "lab.form.raw_all", views: LB, label: "Whole form: form or raw JSON", menu: Some("Own"), tip: "Switches the whole form between its fields and one raw JSON object for all the arguments.", effect: local("lab.form.raw_all"), ..ROW },
    Action { id: "lab.result.open", shown: "Ctrl-P", keys: &["Ctrl-P"], views: LB, panes: IN_RESULT_JOBS, hint: Some("open file"), label: "Open a result file…", menu: Some("Own"), tip: "Opens a result file or a job's directory in the result panel.", ctl: "button", strip: Some("open result"), rank: 30, effect: local("lab.result.open"), ..ROW },
    Action { id: "lab.form.browse", shown: "b", keys: &["b"], views: LB, panes: IN_FORM, hint: Some("browse"), label: "Browse for a path", menu: Some("Own"), tip: "Opens the directory browser on the selected path field of the form.", help: Some("lab form: b opens the directory browser on a path field (↓ does while a path is typed) · a list of numbers and a - b + c are typed as one line · Space folds a list"), rank: 40, effect: local("lab.form.browse"), ..ROW },
    Action { id: "lab.sweep.precision", shown: "q", keys: &["q"], views: LB, panes: IN_RESULT, hint: Some("FP32 / N64"), label: "Sweep: FP32 or N64", menu: Some("Own"), tip: "Switches a sweep's result between FP32 and N64, on the same scale.", help: Some("lab result: q switches a sweep between FP32 and N64 on the same scale · a adds a site to a projection's scatter (coloured by layer) · + / - add a neighbour row to a direction as a term"), rank: 40, effect: local("lab.sweep.precision"), ..ROW },
    Action { id: "lab.projection.site", shown: "a", keys: &["a"], views: LB, panes: IN_RESULT, hint: Some("add site"), label: "Projection: add a site", menu: Some("Own"), tip: "Adds a site of the store (a layer) to a projection's scatter, coloured by layer.", rank: 41, effect: local("lab.projection.site"), ..ROW },
    Action { id: "settings.reset", shown: "Del", keys: &["Del"], views: ST, panes: IN_SETTINGS, hint: Some("default"), label: "Back to the default (this setting)", menu: Some("Own"), tip: "Puts the selected setting back to its built-in default.", help: Some("settings: ↑ ↓ move · ← → change a choice or step a number · Enter edits a number, a text or a path · Del puts the setting back to its default"), rank: 40, effect: local("settings.reset"), ..ROW },
    Action { id: "settings.browse", shown: "b", keys: &["b"], views: ST, panes: IN_SETTINGS, hint: Some("browse"), label: "Browse for a path", menu: Some("Own"), tip: "Opens the directory browser on the selected path setting: a directory, or for the list of eval files a file to add.", help: Some("settings: b opens the directory browser on a path setting (↓ does while a path is typed)"), rank: 41, effect: local("settings.browse"), ..ROW },
    Action { shown: "Enter", keys: &["Enter"], views: ST, panes: IN_NORMAL, hint: Some("open"), help: Some("settings, groups: Enter goes to the group's settings or puts the profile under the cursor in use · Del asks to delete that profile"), rank: 2, effect: local("key"), ..ROW },
    Action { views: ST, help: Some("settings: Space flips a switch or takes the next choice · PgUp PgDn Home End move by a page and to the ends"), ..ROW },
    Action { views: ST, help: Some("settings, directory browser: Enter opens a directory or picks the row · Space picks the row as it is · ← up · . dotfiles · ~ where file browsers open · Esc closes"), ..ROW },
    Action { id: "settings.group.reset", views: ST, label: "Reset this group", menu: Some("Own"), tip: "Puts every setting of the selected group back to its built-in default.", ctl: "button", strip: Some("reset this group"), effect: local("settings.group.reset"), ..ROW },
    Action { id: "settings.profile.new", views: ST, label: "New profile…", menu: Some("Own"), tip: "Makes a profile: a named set of overrides laid over your saved settings.", ctl: "button", strip: Some("new profile"), strip_first: true, sep: true, effect: local("settings.profile.new"), ..ROW },
    Action { id: "settings.profile.rename", views: ST, label: "Rename…", menu: Some("Own"), tip: "Gives the selected profile another name.", effect: local("settings.profile.rename"), ..ROW },
    Action { id: "settings.profile.delete", views: ST, label: "Delete…", menu: Some("Own"), tip: "Deletes the selected profile. Your saved settings stay as they are.", effect: local("settings.profile.delete"), ..ROW },
    Action { id: "settings.file.show", views: ST, label: "Show the settings file", menu: Some("Own"), tip: "Prints the path of the settings file on the status line.", sep: true, effect: local("settings.file.show"), ..ROW },
    Action { id: "run", views: ST, label: "Run", tip: "Nothing runs from the settings tab: a change there is applied and saved at once.", ..ROW },
    Action { id: "model.run", views: INTERACTIVE, label: "Run here", menu: Some("Model"), tip: "Runs the highlighted model: the playground generates, the arena runs it in the focused slot. From another view it opens the playground first.", effect: local("model.run"), ..ROW },
    Action { id: "model.arena", views: INTERACTIVE, label: "Add to arena", menu: Some("Model"), tip: "Opens the arena and adds the highlighted model as a new slot.", effect: local("model.arena"), ..ROW },
    Action { id: "model.chat", views: INTERACTIVE, label: "Open in chat", menu: Some("Model"), tip: "Opens the chat on the highlighted model.", effect: local("model.chat"), ..ROW },
    Action { id: "model.config", views: INTERACTIVE, label: "Show config", menu: Some("Model"), tip: "Shows the highlighted model's config.json, with its shape and its directory.", effect: op("model_info", model_config), ..ROW },
    Action { id: "model.previous", shown: "[", keys: &["["], views: CH, panes: IN_NORMAL, hint: Some("prev model"), label: "Previous model", menu: Some("Model"), tip: "The model before this one in the list answers from now on. Memory and transcript stay.", help: Some("chat: [ ] previous / next model (memory and transcript stay)"), sep: true, rank: 1, effect: local("model.previous"), ..ROW },
    Action { id: "model.next", shown: "]", keys: &["]"], views: CH, panes: IN_NORMAL, hint: Some("next model"), label: "Next model", menu: Some("Model"), tip: "The next model in the list answers from now on. Memory and transcript stay.", rank: 2, effect: local("model.next"), ..ROW },
    Action { id: "model.rescan", shown: "r", keys: &["r"], views: PG_AR_EV, panes: KEYS, hint: Some("rescan"), label: "Rescan models", menu: Some("Model"), tip: "Reads the models root again: models/ and manifest.json. The highlighted model stays highlighted.", help: Some("r rescans <root>/models and manifest.json"), ctl: "button", strip: Some("rescan models"), rank: 80, effect: op("models", no_arguments), ..ROW },
    Action { id: "model.info", label: "Model info…", menu: Some("Model"), tip: "Opens the Lab on this operation, with the highlighted model filled in.", sep: true, effect: Effect::Lab { op: "model_info", fill: &["model"] }, ..ROW },
    Action { id: "model.verify", label: "Check against the reference…", menu: Some("Model"), tip: "Opens the Lab on this operation, with the highlighted model filled in.", effect: Effect::Lab { op: "verify", fill: &["model"] }, ..ROW },
    Action { id: "model.loaded", label: "Loaded models…", menu: Some("Model"), tip: "Opens the Lab on this operation.", effect: Effect::Lab { op: "models_loaded", fill: &[] }, ..ROW },
    Action { id: "model.unload", label: "Unload unused models…", menu: Some("Model"), tip: "Opens the Lab on this operation.", effect: Effect::Lab { op: "model_unload", fill: &[] }, ..ROW },
    Action { id: "model.actions", shown: "Space", keys: &["Space"], views: PG_AR_EV, panes: IN_NORMAL_TABLE, hint: Some("model actions"), label: "Model actions", tip: "What can be done with the highlighted model: run here, add to arena, open in chat, show config. A right click on a model opens the same list, and the Model menu has it too.", help: Some("Space (or right click a model): run here / add to arena / open in chat / show config"), rank: 30, effect: local("model.actions"), ..ROW },
    Action { shown: "↑↓", views: PG_AR, panes: IN_NORMAL, hint: Some("model"), help: Some("↑ ↓ select a model (eval view: a result row)"), rank: 20, ..ROW },
    Action { id: "sampling.temperature", shown: "t T", keys: &["t"], back: &["T"], views: SAMPLING, label: "Temperature", menu: Some("Sampling"), tip: "t raises it by 0.1, T lowers it.", help: Some("t T temperature +0.1 / -0.1 (0 = greedy) · p P top-p +0.05 / -0.05"), ctl: "stepper", strip: Some("temp"), setting: Some("sampling.temperature"), value: Some("setting"), effect: Effect::Setting { key: "sampling.temperature", scope: "session" }, ..ROW },
    Action { id: "sampling.top_p", shown: "p P", keys: &["p"], back: &["P"], views: SAMPLING, label: "Top-p", menu: Some("Sampling"), tip: "p raises it by 0.05, P lowers it.", ctl: "stepper", strip: Some("top-p"), setting: Some("sampling.top_p"), value: Some("setting"), effect: Effect::Setting { key: "sampling.top_p", scope: "session" }, ..ROW },
    Action { id: "sampling.max", shown: "m M", keys: &["m"], back: &["M"], views: PG_AR, label: "Max new tokens", menu: Some("Sampling"), tip: "m doubles it, M halves it.", help: Some("m M max new tokens: twice / half as many (chat: the reply cap, 8 more / fewer)"), ctl: "stepper", strip: Some("max"), setting: Some("sampling.max_tokens"), value: Some("setting"), effect: Effect::Setting { key: "sampling.max_tokens", scope: "session" }, ..ROW },
    Action { id: "sampling.max", shown: "m M", keys: &["m"], back: &["M"], views: CH, label: "Reply cap", menu: Some("Sampling"), tip: "m raises it, M lowers it. The State panel has it too.", ctl: "stepper", strip: Some("reply"), setting: Some("chat.reply_cap"), value: Some("setting"), effect: op("chat_edit", chat_reply_cap), ..ROW },
    Action { id: "sampling.seed", shown: "s S", keys: &["s"], back: &["S"], views: SAMPLING, label: "Seed", menu: Some("Sampling"), tip: "s is the next seed, S the one before. Stepping it pins it: Random seed every run goes off.", help: Some("s S seed +1 / -1 (pins it) · z random seed every run (chat default)"), ctl: "stepper", strip: Some("seed"), setting: Some("sampling.seed"), value: Some("seed"), sep: true, effect: Effect::Setting { key: "sampling.seed", scope: "session" }, ..ROW },
    Action { id: "sampling.seed_random", shown: "z", keys: &["z"], views: PG_AR, label: "Random seed every run", menu: Some("Sampling"), tip: "The seed that was drawn is shown with each run, so a run can be repeated by pinning it.", ctl: "toggle", setting: Some("sampling.seed_random"), value: Some("setting"), effect: Effect::Setting { key: "sampling.seed_random", scope: "session" }, ..ROW },
    Action { id: "sampling.seed_random", shown: "z", keys: &["z"], views: CH, label: "Random seed every run", menu: Some("Sampling"), tip: "The seed that was drawn is shown with each turn.", ctl: "toggle", setting: Some("chat.seed_random"), value: Some("setting"), effect: Effect::Setting { key: "chat.seed_random", scope: "session" }, ..ROW },
    Action { id: "sampling.precision", shown: "q", keys: &["q"], views: SAMPLING, label: "Precision", menu: Some("Sampling"), tip: "Mid-stream, the playground re-primes and continues.", help: Some("q FP32 / N64-QAT (live in the playground: re-primes and continues)"), ctl: "toggle", strip: Some("precision"), setting: Some("sampling.precision"), value: Some("setting"), sep: true, effect: Effect::Setting { key: "sampling.precision", scope: "session" }, ..ROW },
    Action { id: "sampling.top_k", shown: "k", keys: &["k"], views: SAMPLING, label: "MoE top-k", menu: Some("Sampling"), tip: "Changing it while a run streams re-primes and continues.", help: Some("k MoE top-k: native → 2 → 4 (live in the playground)"), ctl: "stepper", strip: Some("top-k"), setting: Some("sampling.top_k"), value: Some("top_k"), effect: Effect::Setting { key: "sampling.top_k", scope: "session" }, ..ROW },
    Action { id: "sampling.pace", shown: "n", keys: &["n"], views: SAMPLING, label: "Pace output at N64 speed", menu: Some("Sampling"), tip: "The run itself is as fast as ever; only the display waits.", help: Some("n paces the output at the model's N64 speed (n64_tps)"), ctl: "toggle", strip: Some("pace"), setting: Some("tui.pace"), value: Some("setting"), sep: true, effect: Effect::Setting { key: "tui.pace", scope: "session" }, ..ROW },
    Action { id: "sampling.heat", shown: "h", keys: &["h"], views: PG_AR, label: "Colour tokens by log-prob", menu: Some("Sampling"), tip: "Plain above p 0.5, then three steps down to below 0.01.", help: Some("h colours tokens by log-prob"), ctl: "toggle", strip: Some("heat"), setting: Some("tui.heat"), value: Some("setting"), effect: Effect::Setting { key: "tui.heat", scope: "session" }, ..ROW },
    Action { id: "sampling.reset", views: SAMPLING, label: "Back to my defaults", menu: Some("Sampling"), tip: "Puts the sampling values of this session back to what your saved settings say.", sep: true, effect: op("settings_set", sampling_reset), ..ROW },
    Action { id: "sampling.save", views: SAMPLING, label: "Save these as my defaults", menu: Some("Sampling"), tip: "Writes this session's sampling values to the Sampling group of your settings file. A run without a settings file writes nothing.", effect: op("settings_set", sampling_save), ..ROW },
    Action { id: "view.playground", shown: "1", keys: &["1"], label: "Playground", menu: Some("View"), tip: "One model and one prompt: a completion streams into the output with the sampling values of the strip.", help: Some("1 2 3 4 5 6 open a view: playground, arena, chat, eval suite, lab, settings (c and e also open chat and eval)"), effect: local("view:playground"), ..ROW },
    Action { id: "view.arena", shown: "2", keys: &["2"], label: "Arena", menu: Some("View"), tip: "Two or more models on the same prompt and seed, side by side, and a token table that compares them.", effect: local("view:arena"), ..ROW },
    Action { id: "view.chat", shown: "3", keys: &["3"], label: "Chat", menu: Some("View"), tip: "Multi-turn chat with the agent's memory, the token protocol and the State panel.", effect: local("view:chat"), ..ROW },
    Action { id: "view.eval", shown: "4", keys: &["4"], label: "Eval", menu: Some("View"), tip: "The eval suite: exact cross-entropy and perplexity of every model in FP32 and N64-QAT, over the built-in prompts and your files.", effect: local("view:eval"), ..ROW },
    Action { id: "view.lab", shown: "5", keys: &["5"], label: "Lab", menu: Some("View"), tip: "Every operation of the registry behind one generated form, with its result and the jobs it started.", effect: local("view:lab"), ..ROW },
    Action { id: "view.settings", shown: "6", keys: &["6"], label: "Settings", menu: Some("View"), tip: "Every setting, by group, with where its value comes from. A change there is applied and saved at once.", effect: local("view:settings"), ..ROW },
    Action { id: "view.pane.next", shown: "Tab", keys: &["Tab"], panes: TAB_PANES, hint: Some("next pane"), label: "Next pane", menu: Some("View"), tip: "Moves the keyboard to the next pane of this view. The pane that has it shows the caret before its title.", help: Some("Tab / Shift-Tab move to the next / previous pane of the view"), sep: true, rank: 35, here: true, effect: local("view.pane.next"), ..ROW },
    Action { id: "view.pane.previous", shown: "Shift-Tab", keys: &["Shift-Tab"], label: "Previous pane", menu: Some("View"), tip: "Moves the keyboard to the pane before this one.", here: true, effect: local("view.pane.previous"), ..ROW },
    Action { id: "arena.zoom", shown: "Z", keys: &["Z"], views: AR, panes: KEYS, hint: Some("zoom"), label: "Zoom the focused pane", menu: Some("View"), tip: "The focused pane fills the grid; again brings the others back. A double click on a pane does the same.", ctl: "toggle", value: Some("arena.zoom"), sep: true, rank: 4, effect: local("arena.zoom"), ..ROW },
    Action { id: "arena.table", shown: "y", keys: &["y"], views: AR, panes: KEYS, hint: Some("pair / all slots"), label: "Token table: pair or all slots", menu: Some("View"), tip: "The token table compares one pair of slots token by token, or sums up every slot.", ctl: "toggle", value: Some("arena.table"), rank: 65, effect: local("arena.table"), ..ROW },
    Action { id: "chat.raw", shown: "v", keys: &["v"], views: CH, panes: IN_NORMAL, hint: Some("raw"), label: "Raw replies", menu: Some("View"), tip: "Shows replies as the model wrote them, with their tags and control tokens.", help: Some("chat: v raw replies with tags and control tokens"), ctl: "toggle", value: Some("chat.raw"), rank: 3, effect: local("chat.raw"), ..ROW },
    Action { id: "chat.context", shown: "x", keys: &["x"], views: CH, panes: IN_NORMAL, hint: Some("context"), label: "Context view", menu: Some("View"), tip: "Shows the exact tokens of the last prompt, as they were fed to the model.", help: Some("chat: x the exact tokens of the last prompt"), ctl: "toggle", value: Some("chat.context"), rank: 4, effect: local("chat.context"), ..ROW },
    Action { id: "view.theme", label: "Theme", menu: Some("View"), tip: "Enter opens the list. Moving through it shows each theme at once; Esc puts the old one back.", setting: Some("display.theme"), value: Some("setting"), sep: true, effect: Effect::Setting { key: "display.theme", scope: "session" }, ..ROW },
    Action { id: "view.density", label: "Density", menu: Some("View"), tip: "Enter steps through auto, compact and roomy.", ctl: "stepper", setting: Some("display.density"), value: Some("setting"), effect: Effect::Setting { key: "display.density", scope: "session" }, ..ROW },
    Action { id: "view.mouse", shown: "F2", keys: &["F2"], label: "Mouse", menu: Some("View"), tip: "F2 turns it back on.", help: Some("F2 mouse on / off (off: the terminal's own text selection works)"), ctl: "toggle", setting: Some("mouse.capture"), value: Some("setting"), effect: local("view.mouse"), ..ROW },
    Action { id: "flags.good", shown: "F5", keys: &["F5"], web: web(&["F5", "g"], &["g"]), views: CH, panes: IN_NORMAL_PROMPT, hint: Some("flag good"), label: "Flag good", menu: Some("Flags"), tip: "Marks the last reply good and appends it to the flag ledger. g in key mode and the mark under any reply do the same.", help: Some("chat: F5 / F6 flag the last reply good / bad (g / b in key mode, or the marks under any reply)"), rank: 6, effect: op("chat_flag", chat_good), ..ROW },
    Action { id: "flags.good", shown: "F5", keys: &["F5"], web: web(&["F5", "g"], &["g"]), views: PG, panes: KEYS, hint: Some("flag good"), label: "Flag good", menu: Some("Flags"), tip: "Marks the generation in the output good and appends it to the flag ledger.", help: Some("playground: F5 / F6 (g / b, or the marks beside the output's title) flag the generation good / bad"), rank: 50, effect: op("run_flag", run_good), ..ROW },
    Action { id: "flags.good", shown: "F5", keys: &["F5"], web: web(&["F5", "w"], &["w"]), views: AR, panes: KEYS, hint: Some("pick winner"), label: "Flag good", menu: Some("Flags"), tip: "In the arena the focused slot wins: one preference is recorded against every other slot.", help: Some("arena: F5 (w, or the winner mark of a pane) the focused slot wins: one preference per other slot"), rank: 5, effect: op("run_flag", run_winner), ..ROW },
    Action { id: "flags.bad", shown: "F6", keys: &["F6"], web: web(&["F6", "b"], &["b"]), views: CH, panes: IN_NORMAL_PROMPT, hint: Some("flag bad"), label: "Flag bad", menu: Some("Flags"), tip: "Marks the last reply bad and appends it to the flag ledger. b in key mode and the mark under any reply do the same.", rank: 7, effect: op("chat_flag", chat_bad), ..ROW },
    Action { id: "flags.bad", shown: "F6", keys: &["F6"], web: web(&["F6", "b"], &["b"]), views: PG, panes: KEYS, hint: Some("flag bad"), label: "Flag bad", menu: Some("Flags"), tip: "Marks the generation in the output bad and appends it to the flag ledger.", rank: 51, effect: op("run_flag", run_bad), ..ROW },
    Action { id: "flags.note", shown: "F7", keys: &["F7"], web: web(&["F7", "f"], &["F7", "f"]), views: CH, panes: IN_NORMAL_PROMPT, hint: Some("flag…"), label: "Flag with a note…", menu: Some("Flags"), tip: "Opens the flag dialog: the reply, a window of turns or the conversation; label, tags, note, rating, a corrected reply, the ledger.", help: Some("chat: F7 (f in key mode) flag dialog: reply / window / conversation, label, tags, note, rating, corrected reply, ledger"), rank: 8, effect: local("flags.note"), ..ROW },
    Action { id: "flags.pair", shown: "F3", keys: &["F3"], views: CH, label: "Record the replaced reply as a pair", menu: Some("Flags"), tip: "After Ctrl-Y replaced a reply: records the pair, the original as rejected and yours as chosen.", help: Some("chat: after Ctrl-Y replaced a reply, F3 records the pair (original = rejected, yours = chosen)"), effect: op("chat_flag", flag_replaced), ..ROW },
    Action { id: "flags.export", shown: "F8", keys: &["F8"], label: "Export training files", menu: Some("Flags"), tip: "Writes the training files of the flag ledger to <ledger>/export: preference pairs, rejected replies, weighted and plain SFT, sessions.", help: Some("F8 exports the flag ledger to <ledger>/export: SimPO pairs, rejected, weighted / plain SFT, sessions"), sep: true, effect: op("flags_export", flags_export), ..ROW },
    Action { id: "flags.ledger", label: "Browse the ledger…", menu: Some("Flags"), tip: "Opens the Lab on this operation.", effect: Effect::Lab { op: "flags_list", fill: &["ledger"] }, ..ROW },
    Action { id: "tools.memory_guard", shown: "Ctrl-G", keys: &["Ctrl-G"], label: "Memory guard until exit", menu: Some("Tools"), tip: "What a load, session or job that does not fit meets until exit: default follows Settings; off checks nothing; enforce refuses. A click on the memory readout steps it too.", help: Some("Ctrl-G (or a click on the memory readout): the memory guard until exit, default → off → enforce"), ctl: "toggle", value: Some("memory_guard"), effect: Effect::Cycle { op: "resources_policy", arguments: until_exit, arg: "policy", values: &["clear", "off", "enforce"] }, ..ROW },
    Action { id: "tools.resources", label: "Resources…", menu: Some("Tools"), tip: "Opens the Lab on this operation.", effect: Effect::Lab { op: "resources", fill: &[] }, ..ROW },
    Action { id: "tools.browser", label: "Open in a browser", menu: Some("Tools"), tip: "Starts the web page of this app, on this machine only, and opens it in a browser: a second window on the same models, runs, jobs and settings. The address is on the status line and opens once; choose this again for another. Leaving the app stops the page.", help: Some("Tools, Open in a browser: this app as a page in a browser on this machine (the address is on the status line and opens once; leaving the app stops the page)"), effect: local("tools.browser"), ..ROW },
    Action { id: "tools.groups", menu: Some("Tools"), tip: "Opens the Lab on the operations of this group", sep: true, effect: local("tools.groups"), ..ROW },
    Action { id: "help.explain", shown: "?", keys: &["?"], panes: NOT_TYPING, hint: Some("explain"), label: "Explain this", menu: Some("Help"), tip: "Says what the focused thing is, its value, its range and its keys. F9 does the same while typing, where ? is a character. Pressed again: all keys.", help: Some("? explains what has the focus (F9 from anywhere, also while typing); ? again opens this key reference"), rank: 251, effect: local("help.explain"), ..ROW },
    Action { id: "help.keys", shown: "? ?", label: "All keys", menu: Some("Help"), tip: "Every key, those of the current view first. ↑ ↓ PgUp PgDn Home End scroll it; Esc or ? closes it.", effect: local("help.keys"), ..ROW },
    Action { id: "help.about", label: "About tachibana", menu: Some("Help"), tip: "The version, the models root and where it came from, the settings file, and how many operations the registry has.", sep: true, effect: local("help.about"), ..ROW },
    Action { id: "help.quit", shown: "Ctrl-C", keys: &["Ctrl-C"], web: WEB_QUIT, label: "Quit", menu: Some("Help"), tip: "Stops what is running and leaves.", help: Some("Ctrl-C quits"), sep: true, effect: local("help.quit"), ..ROW },
    Action { shown: "Home", keys: &["Home"], views: CH, panes: IN_NORMAL, hint: Some("top"), effect: local("key"), ..ROW },
    Action { shown: "End", keys: &["End"], views: CH, panes: IN_NORMAL, hint: Some("latest"), effect: local("key"), ..ROW },
    Action { shown: "Esc", keys: &["Esc"], views: CH, panes: IN_NORMAL, hint: Some("stop / back"), effect: local("key"), ..ROW },
    Action { shown: "↑↓", views: INTERACTIVE, panes: IN_SIDE, hint: Some("select"), rank: 0, ..ROW },
    Action { shown: "←", keys: &["Left"], views: INTERACTIVE, panes: IN_SIDE, hint: Some("less"), rank: 1, effect: local("key"), ..ROW },
    Action { shown: "→", keys: &["Right"], views: INTERACTIVE, panes: IN_SIDE, hint: Some("more"), rank: 2, effect: local("key"), ..ROW },
    Action { shown: "Enter", keys: &["Enter"], views: INTERACTIVE, panes: IN_SIDE, hint: Some("edit / toggle"), rank: 3, effect: local("key"), ..ROW },
    Action { shown: "a", keys: &["a"], views: INTERACTIVE, panes: IN_SIDE, hint: Some("add memory"), help: Some("State panel: a adds a memory (kind:key=value) · d deletes · p pins"), rank: 4, effect: local("key"), ..ROW },
    Action { shown: "d", keys: &["d"], views: INTERACTIVE, panes: IN_SIDE, hint: Some("delete"), effect: local("key"), ..ROW },
    Action { shown: "p", keys: &["p"], views: INTERACTIVE, panes: IN_SIDE, hint: Some("pin"), effect: local("key"), ..ROW },
    Action { shown: "s", keys: &["s"], views: INTERACTIVE, panes: IN_SIDE, hint: Some("session to top"), help: Some("State panel: s moves the session section to the top and back"), effect: local("key"), ..ROW },
    Action { shown: "Enter", keys: &["Enter"], views: INTERACTIVE, panes: IN_EDIT, hint: Some("save"), effect: local("key"), ..ROW },
    Action { shown: "Esc", keys: &["Esc"], views: INTERACTIVE, panes: IN_EDIT, hint: Some("cancel"), effect: local("key"), ..ROW },
    Action { shown: "↑↓", views: INTERACTIVE, panes: IN_PALETTE, hint: Some("select"), ..ROW },
    Action { shown: "Enter", keys: &["Enter"], views: INTERACTIVE, panes: IN_PALETTE, hint: Some("insert"), effect: local("key"), ..ROW },
    Action { shown: "Esc", keys: &["Esc"], views: INTERACTIVE, panes: IN_PALETTE, hint: Some("close"), effect: local("key"), ..ROW },
    Action { shown: "Enter", keys: &["Enter"], views: PG_AR, panes: IN_PROMPT, hint: Some("run"), rank: 0, effect: local("key"), ..ROW },
    Action { shown: "Esc", keys: &["Esc"], views: PG_AR, panes: IN_PROMPT, hint: Some("done"), rank: 1, effect: local("key"), ..ROW },
    Action { shown: "Ctrl-U", keys: &["Ctrl-U"], views: PG_AR, panes: IN_PROMPT, hint: Some("clear"), help: Some("text boxes: Ctrl-U clear · Ctrl-W delete word · Ctrl-A / Ctrl-E ends"), effect: local("key"), ..ROW },
    Action { shown: "Ctrl-W", keys: &["Ctrl-W"], views: PG_AR, panes: IN_PROMPT, hint: Some("delete word"), effect: local("key"), ..ROW },
    Action { shown: "Enter", keys: &["Enter"], views: EV, panes: IN_PATH, hint: Some("add file"), effect: local("key"), ..ROW },
    Action { shown: "Esc", keys: &["Esc"], views: EV, panes: IN_PATH, hint: Some("cancel"), effect: local("key"), ..ROW },
    Action { shown: "Esc", keys: &["Esc"], views: PG_AR, panes: KEYS, hint: Some("stop"), help: Some("Esc stops the running job; otherwise back to the playground"), rank: 90, effect: local("key"), ..ROW },
    Action { shown: "Esc", keys: &["Esc"], views: EV, panes: KEYS, hint: Some("stop / back"), rank: 90, effect: local("key"), ..ROW },
    Action { id: "playground.output", shown: "PgUp PgDn", views: PG, label: "Output", tip: "What the model wrote after the prompt. PgUp/PgDn scroll, Home/End jump. After a run, + good / - bad on the title row flag it.", ..ROW },
    Action { shown: "Home", keys: &["Home"], views: PG_AR, panes: KEYS, hint: Some("top"), help: Some("PgUp PgDn scroll the output · Home / End jump to the top / the latest"), rank: 91, effect: local("key"), ..ROW },
    Action { shown: "End", keys: &["End"], views: PG_AR, panes: KEYS, hint: Some("latest"), rank: 92, effect: local("key"), ..ROW },
    Action { shown: "c", keys: &["c"], views: PG_AR, effect: local("key"), ..ROW },
    Action { shown: "e", keys: &["e"], views: PG_AR, effect: local("key"), ..ROW },
    Action { shown: "← →", panes: IN_STRIP, hint: Some("control"), help: Some("strip: ← → pick a control · ↑ ↓ or + - change it · Enter flips a toggle or presses a button"), rank: 0, ..ROW },
    Action { shown: "↑↓", panes: IN_STRIP, hint: Some("change"), rank: 1, ..ROW },
    Action { shown: "Enter", keys: &["Enter"], panes: IN_STRIP, hint: Some("press"), rank: 2, effect: local("key"), ..ROW },
    Action { shown: "↑↓", views: ST, panes: IN_NORMAL, hint: Some("group"), help: Some("settings: in the groups, typing filters the settings by name"), rank: 0, ..ROW },
    Action { shown: "a-z", views: ST, panes: IN_NORMAL, hint: Some("filter"), rank: 1, ..ROW },
    Action { shown: "↑↓", views: ST, panes: IN_SETTINGS, hint: Some("setting"), rank: 0, ..ROW },
    Action { shown: "← →", views: ST, panes: IN_SETTINGS, hint: Some("change"), rank: 1, ..ROW },
    Action { shown: "Enter", keys: &["Enter"], views: ST, panes: IN_SETTINGS, hint: Some("edit"), rank: 2, effect: local("key"), ..ROW },
    Action { shown: "Enter", keys: &["Enter"], views: ST, panes: IN_SETTINGS_EDIT, hint: Some("save"), effect: local("key"), ..ROW },
    Action { shown: "Esc", keys: &["Esc"], views: ST, panes: IN_SETTINGS_EDIT, hint: Some("cancel"), effect: local("key"), ..ROW },
    Action { shown: "a-z", views: LB, panes: IN_NORMAL, hint: Some("filter"), help: Some("lab: 5 opens it · in the op browser typing filters the ops (Backspace, Esc clears), ↑ ↓ select, Enter goes to the form"), rank: 0, ..ROW },
    Action { shown: "↑↓", views: LB, panes: IN_NORMAL, hint: Some("op"), rank: 1, ..ROW },
    Action { shown: "Enter", keys: &["Enter"], views: LB, panes: IN_NORMAL, hint: Some("form"), rank: 2, effect: local("key"), ..ROW },
    Action { shown: "↑↓", views: LB, panes: IN_FORM, hint: Some("field"), help: Some("lab form: Enter edits / toggles / cycles / picks models / folds a group · + adds a list item · Del unsets (or removes the item)"), rank: 0, ..ROW },
    Action { shown: "Enter", keys: &["Enter"], views: LB, panes: IN_FORM, hint: Some("edit"), rank: 1, effect: local("key"), ..ROW },
    Action { shown: "←", keys: &["Left"], views: LB, panes: IN_FORM, hint: Some("previous"), rank: 43, effect: local("key"), ..ROW },
    Action { shown: "+", keys: &["+"], views: LB, panes: IN_FORM, hint: Some("add item"), rank: 41, effect: local("key"), ..ROW },
    Action { shown: "Del", keys: &["Del"], views: LB, panes: IN_FORM, hint: Some("unset"), rank: 42, effect: local("key"), ..ROW },
    Action { shown: "↑↓←→", views: LB, panes: IN_RESULT, hint: Some("cursor"), help: Some("lab result: arrows move the cursor · [ ] switch sections · o sorts by the next column (bars: by size; scatter: colouring), O reverses · Enter opens a head / a tree node / re-queries from a row · Backspace returns · x closes the result"), rank: 0, ..ROW },
    Action { shown: "[", keys: &["["], views: LB, panes: IN_RESULT, hint: Some("prev section"), rank: 1, effect: local("key"), ..ROW },
    Action { shown: "]", keys: &["]"], views: LB, panes: IN_RESULT, hint: Some("next section"), rank: 2, effect: local("key"), ..ROW },
    Action { shown: "o", keys: &["o"], views: LB, panes: IN_RESULT, hint: Some("sort"), rank: 4, effect: local("key"), ..ROW },
    Action { shown: "O", keys: &["O"], views: LB, panes: IN_RESULT, hint: Some("reverse"), rank: 5, effect: local("key"), ..ROW },
    Action { shown: "Enter", keys: &["Enter"], views: LB, panes: IN_RESULT, hint: Some("open"), rank: 6, effect: local("key"), ..ROW },
    Action { shown: "x", keys: &["x"], views: LB, panes: IN_RESULT, hint: Some("close result"), rank: 7, effect: local("key"), ..ROW },
    Action { shown: "↑↓", views: LB, panes: IN_JOBS, hint: Some("job"), help: Some("lab jobs: Enter opens a finished job's result (from its out_dir when it wrote one) · c cancels a queued or running job"), rank: 0, ..ROW },
    Action { shown: "Enter", keys: &["Enter"], views: LB, panes: IN_JOBS, hint: Some("open result"), rank: 1, effect: local("key"), ..ROW },
    Action { shown: "c", keys: &["c"], views: LB, panes: IN_JOBS, hint: Some("cancel"), rank: 2, effect: local("key"), ..ROW },
    Action { shown: "Enter", keys: &["Enter"], views: LB, panes: IN_LAB_EDIT, hint: Some("save"), rank: 0, effect: local("key"), ..ROW },
    Action { shown: "Tab", keys: &["Tab"], views: LB, panes: IN_LAB_EDIT, hint: Some("complete path"), help: Some("lab text box: Tab completes a path (a path field, a form file, a result file) from the file system"), rank: 1, effect: local("key"), ..ROW },
    Action { shown: "Esc", keys: &["Esc"], views: LB, panes: IN_LAB_EDIT, hint: Some("cancel"), rank: 2, effect: local("key"), ..ROW },
    Action { shown: "↓", keys: &["Down"], views: LB, panes: IN_LAB_EDIT, hint: Some("browse"), rank: 3, effect: local("key"), ..ROW },
    Action { shown: "← →", panes: IN_MENUBAR, hint: Some("menu"), help: Some("menus: ← → the menu before / after · ↑ ↓ the entry · Enter chooses · + - step a value and keep the menu open · a letter jumps to the next entry that starts with it · Esc closes"), rank: 0, ..ROW },
    Action { shown: "↑↓", panes: IN_MENUBAR, hint: Some("entry"), rank: 1, ..ROW },
    Action { shown: "Enter", keys: &["Enter"], panes: IN_MENUBAR, hint: Some("choose"), rank: 2, effect: local("key"), ..ROW },
    Action { shown: "+ -", panes: IN_MENUBAR, hint: Some("step"), rank: 3, ..ROW },
    Action { shown: "Esc", keys: &["Esc"], panes: IN_MENUBAR, hint: Some("close"), rank: 4, effect: local("key"), ..ROW },
    Action { shown: "↑↓", panes: IN_KEYREF, hint: Some("scroll"), rank: 0, ..ROW },
    Action { shown: "PgUp PgDn", panes: IN_KEYREF, hint: Some("page"), rank: 1, ..ROW },
    Action { shown: "Home", keys: &["Home"], panes: IN_KEYREF, hint: Some("top"), rank: 2, effect: local("key"), ..ROW },
    Action { shown: "End", keys: &["End"], panes: IN_KEYREF, hint: Some("end"), rank: 3, effect: local("key"), ..ROW },
    Action { shown: "Esc", keys: &["Esc"], panes: IN_KEYREF, hint: Some("close"), rank: 4, effect: local("key"), ..ROW },
    Action { shown: "?", keys: &["?"], panes: IN_KEYREF, hint: Some("close"), rank: 251, effect: local("key"), ..ROW },
    Action { help: Some("memory: a load or job the guard refuses opens a dialog: 1 this run · 2 this session (this view) · 3 until exit · Esc cancel"), ..ROW },
    Action { shown: "mouse", help: Some("mouse: click a menu, a tab, a model, the run button, a control of the strip, a key of the status row, a text box, a pane"), ..ROW },
    Action { help: Some("controls: left click = more / toggle, right click = less; the wheel steps a number"), ..ROW },
    Action { help: Some("the wheel scrolls what is under the pointer; a scrollbar drags"), ..ROW },
    Action { help: Some("rest the pointer on anything and a balloon says what it is, its value, its range and its keys"), ..ROW },
    Action { views: INTERACTIVE, help: Some("State panel: a click selects, a click again edits / toggles / folds, a right click = less"), ..ROW },
    Action { views: INTERACTIVE, help: Some("a double click on a model runs it, on a pane zooms it · a click outside a popup closes it"), ..ROW },
    Action { shown: "F1", keys: &["F1"], panes: &PANES, hint: Some("menus"), help: Some("F1 (or F10) opens the menu bar on the view's own menu; below 78 columns the menus are behind one Menu button"), rank: 250, effect: local("key"), ..ROW },
    Action { shown: "F9", keys: &["F9"], panes: &TEXT_PANES, hint: Some("explain"), rank: 251, effect: local("key"), ..ROW },
];

/// The rows of an id, in table order.
pub fn actions_of(id: &str) -> impl Iterator<Item = &'static Action> + '_ {
    ACTIONS.iter().filter(move |a| !id.is_empty() && a.id == id)
}

// ---- views ---------------------------------------------------------------------------------

/// A pane of a view: its id (one of `PANES`) and what it is called there.
#[derive(Debug, Clone, Copy)]
pub struct Pane {
    pub id: &'static str,
    pub name: &'static str,
}

#[derive(Debug, Clone, Copy)]
pub struct View {
    /// `"playground"`, `"arena"`, `"chat"`, `"eval"`, `"lab"`, `"settings"`.
    pub id: &'static str,
    /// Its name: its tab, its entry in the View menu, the name of its own menu.
    pub name: &'static str,
    /// The key of its tab (`"1"`).
    pub key: &'static str,
    /// What the run button says in this view. While something runs it says `STOP_LABEL`.
    pub run_label: &'static str,
    pub tip: &'static str,
    /// Its panes, in the order `Tab` walks them. The strip is the last where the view's
    /// strip has a control.
    pub panes: &'static [Pane],
    /// What the run button says when the view runs exactly two things (the arena with two
    /// slots: `Run both`).
    pub run_label_two: Option<&'static str>,
    /// The words at the right end of its strip, where they are always the same. (The three
    /// views that sample show theirs where the sampling values are rows of the body and the
    /// strip holds the view's buttons.)
    pub strip_note: Option<&'static str>,
    /// What its strip says before its buttons: (the word, the setting whose value follows
    /// it). The eval suite's files, the profile in use.
    pub strip_lead: Option<(&'static str, &'static str)>,
}

/// What the run button says while something runs.
pub const STOP_LABEL: &str = "Stop";

impl View {
    /// `{id, name, key, run_label, tip, panes: [{id, name, text}], menus: [7 names],
    /// stop_label, run_label_two?, strip_note?, strip_lead?: {name, setting}}`. `text`: the pane is a text box (it takes
    /// every character). `menus`: the bar in this view, the fourth under the view's name.
    pub fn to_json(&self) -> Value {
        let panes: Vec<Value> = self.panes.iter().map(|p| json!({"id": p.id, "name": p.name, "text": TEXT_PANES.contains(&p.id)})).collect();
        let menus: Vec<&str> = MENUS.iter().enumerate().map(|(i, m)| if i == OWN_MENU { self.name } else { *m }).collect();
        let mut v = json!({"id": self.id, "name": self.name, "key": self.key, "run_label": self.run_label, "tip": self.tip, "panes": panes, "menus": menus, "stop_label": STOP_LABEL});
        if let Some(x) = self.run_label_two {
            v["run_label_two"] = json!(x);
        }
        if let Some(x) = self.strip_note {
            v["strip_note"] = json!(x);
        }
        if let Some((name, setting)) = self.strip_lead {
            v["strip_lead"] = json!({"name": name, "setting": setting});
        }
        v
    }
}

/// Where the sampling values are when the strip holds the view's buttons instead.
const STRIP_PANEL: &str = "run settings are in the panel on the right";
/// What running an op leaves on disk.
const STRIP_LAB: &str = "nothing is written unless a path is given";

const STRIP: Pane = Pane { id: "strip", name: "strip" };

/// The six views, in tab order.
pub static VIEWS: &[View] = &[
    View {
        id: "playground",
        name: "Playground",
        key: "1",
        run_label: "Run",
        tip: "One model and one prompt: a completion streams into the output with the sampling values of the strip.",
        panes: &[Pane { id: "normal", name: "models" }, Pane { id: "output", name: "output" }, Pane { id: "prompt", name: "prompt" }, STRIP],
        run_label_two: None,
        strip_note: Some(STRIP_PANEL),
        strip_lead: None,
    },
    View {
        id: "arena",
        name: "Arena",
        key: "2",
        run_label: "Run all",
        tip: "Two or more models on the same prompt and seed, side by side, and a token table that compares them.",
        panes: &[Pane { id: "normal", name: "models" }, Pane { id: "output", name: "the panes" }, Pane { id: "table", name: "token table" }, Pane { id: "prompt", name: "prompt" }, STRIP],
        run_label_two: Some("Run both"),
        strip_note: Some(STRIP_PANEL),
        strip_lead: None,
    },
    View {
        id: "chat",
        name: "Chat",
        key: "3",
        run_label: "Send",
        tip: "Multi-turn chat with the agent's memory, the token protocol and the State panel.",
        panes: &[Pane { id: "prompt", name: "message" }, Pane { id: "normal", name: "transcript" }, Pane { id: "side", name: "State panel" }, STRIP],
        run_label_two: None,
        strip_note: Some(STRIP_PANEL),
        strip_lead: None,
    },
    View {
        id: "eval",
        name: "Eval",
        key: "4",
        run_label: "Run eval",
        tip: "The eval suite: exact cross-entropy and perplexity of every model in FP32 and N64-QAT, over the built-in prompts and your files.",
        panes: &[Pane { id: "table", name: "table" }, Pane { id: "detail", name: "detail" }, STRIP],
        run_label_two: None,
        strip_note: None,
        strip_lead: Some(("files", "eval.files")),
    },
    View {
        id: "lab",
        name: "Lab",
        key: "5",
        run_label: "Run op",
        tip: "Every operation of the registry behind one generated form, with its result and the jobs it started.",
        panes: &[Pane { id: "normal", name: "operations" }, Pane { id: "form", name: "arguments" }, Pane { id: "result", name: "result" }, Pane { id: "jobs", name: "jobs" }, STRIP],
        run_label_two: None,
        strip_note: Some(STRIP_LAB),
        strip_lead: None,
    },
    View {
        id: "settings",
        name: "Settings",
        key: "6",
        run_label: "Run",
        tip: "Every setting, by group, with where its value comes from. A change there is applied and saved at once.",
        panes: &[Pane { id: "normal", name: "groups" }, Pane { id: "settings", name: "settings list" }],
        run_label_two: None,
        strip_note: None,
        strip_lead: Some(("profile", "tui.profile")),
    },
];

/// The view of an id.
pub fn view(id: &str) -> Option<&'static View> {
    VIEWS.iter().find(|v| v.id == id)
}

// ---- dialogs -------------------------------------------------------------------------------

/// One choice of a dialog.
#[derive(Debug, Clone, Copy)]
pub struct Choice {
    pub key: &'static str,
    pub label: &'static str,
    pub effect: Effect,
    /// The memory-guard scope the effect's call is made in (`bus::Caller::in_scope`), when
    /// it is not the client's own.
    pub scope: Option<&'static str>,
}

impl Choice {
    /// `{key, label, effect, scope?}`.
    pub fn to_json(&self) -> Value {
        let mut v = json!({"key": self.key, "label": self.label, "effect": self.effect.to_json()});
        if let Some(s) = self.scope {
            v["scope"] = json!(s);
        }
        v
    }
}

/// The four answers to the memory guard, the same in the same order in every dialog; only
/// what "this session" covers differs. After any answer but the last the refused call is
/// made again.
const fn guard_choices(run: &'static str, session: &'static str, exit: &'static str, scope: Option<&'static str>) -> [Choice; 4] {
    [
        Choice { key: "1", label: run, effect: local("retry_without_guard"), scope: None },
        Choice { key: "2", label: session, effect: op("resources_policy", guard_off_session), scope },
        Choice { key: "3", label: exit, effect: op("resources_policy", guard_off_process), scope: None },
        Choice { key: "Esc", label: "Cancel", effect: local("cancel"), scope: None },
    ]
}

/// The memory-guard dialog of the arena (a refused or ask-first run): this run, this
/// session (the caller's scope `"arena"`, until the arena is left), until exit, cancel.
pub static DIALOG_ARENA: &[Choice] = &guard_choices("Run anyway (this run)", "Run anyway (this session: until you leave the arena)", "Run anyway (until exit)", Some("arena"));
/// The same for a refused lab op (scope `"lab"`).
pub static DIALOG_LAB: &[Choice] = &guard_choices("Run anyway (this run)", "Run anyway (this session: the lab tab)", "Run anyway (until exit)", Some("lab"));
/// The same for a refused run of the playground, the chat or the eval suite, started again
/// (the client's own scope).
pub static DIALOG_RERUN: &[Choice] = &guard_choices("Run anyway (this run)", "Run anyway (this session: playground, chat and eval)", "Run anyway (until exit)", None);
/// The choices when a chat's context cap cannot be raised.
pub static DIALOG_CHAT_CAP: &[Choice] = &guard_choices("Raise anyway (this change)", "Raise anyway (this session: playground, chat and eval)", "Raise anyway (until exit)", None);

// ---- columns -------------------------------------------------------------------------------

/// One column of a table every front end shows the same way.
#[derive(Debug, Clone, Copy)]
pub struct Column {
    /// The field of a row the column shows (`"ce"` of an eval result, `"mean_logprob"` of
    /// a slot's summary).
    pub id: &'static str,
    /// Its header.
    pub label: &'static str,
    pub unit: &'static str,
    /// The theme role of its values (`"n64"`, `"fp32"`), when it has one.
    pub tone: Option<&'static str>,
    /// What its balloon says; empty: it has none.
    pub tip: &'static str,
    /// Its name in full: the title of its balloon.
    pub title: &'static str,
    /// Its header where the table is pressed for room.
    pub short: &'static str,
    /// Decimals of a number in it; none for text and whole numbers.
    pub digits: Option<u8>,
}

impl Column {
    /// `{id, label, unit, tone?, tip, title, short, digits?}`.
    pub fn to_json(&self) -> Value {
        let mut v = json!({"id": self.id, "label": self.label, "unit": self.unit, "tip": self.tip, "title": self.title, "short": self.short});
        if let Some(t) = self.tone {
            v["tone"] = json!(t);
        }
        if let Some(d) = self.digits {
            v["digits"] = json!(d);
        }
        v
    }
}

const fn col(id: &'static str, label: &'static str, short: &'static str, unit: &'static str, tone: Option<&'static str>, digits: Option<u8>, title: &'static str, tip: &'static str) -> Column {
    Column { id, label, unit, tone, tip, title, short, digits }
}

/// The nine columns of the eval table, in table order. An id is the field of a row of the
/// eval report (`eval::VariantResult`). The variant is drawn in `fp32` or `n64` by the
/// row's `quant`; the lowest cross-entropy of the rows that are not FP32 has the mark
/// (`eval`'s `best.n64_ce`).
pub static EVAL_COLUMNS: &[Column] = &[
    col("model_id", "model", "model", "", None, None, "Model", "The id of the model that was scored. The suite scores every runnable model of the models root."),
    col("variant", "variant", "variant", "", None, None, "Variant", "How the model ran: FP32 is the float reference, N64-QAT the console's quantised arithmetic. A MoE is also scored at other top-k."),
    col("ce", "CE", "CE", "nats", None, Some(4), "Cross-entropy", "Mean cross-entropy over the tokens of the suite's prompts, in nats per token. Lower is better; the lowest N64-QAT row has the mark."),
    col("val_ce", "val CE", "val CE", "nats", None, Some(4), "Validation CE", "The training run's own validation cross-entropy, from the manifest: a different and far larger set, shown for scale. This suite does not measure it."),
    col("ppl", "PPL", "PPL", "", None, Some(1), "Perplexity", "The exponential of the cross-entropy: as many equally likely next tokens as the model is unsure between."),
    col("relu2_active_pct", "ReLU² %", "ReLU²%", "%", None, Some(2), "ReLU² active", "Percent of hidden units above zero, averaged over the scored tokens and the layers. On a MoE, over the experts the router picked."),
    col("n64_tps", "N64 tok/s", "N64 t/s", "tok/s", Some("n64"), Some(1), "N64 tokens per second", "The model's speed on the console, from the manifest of the models root. The suite does not measure it."),
    col("rdram_mb", "RDRAM MB", "RDRAM", "MB", Some("n64"), Some(2), "RDRAM", "The memory the model needs on the console, in megabytes, from the manifest of the models root."),
    col("mac_tps", "Mac tok/s", "Mac t/s", "tok/s", None, Some(0), "Mac tokens per second", "How fast this run scored on this machine, in tokens per second."),
];

/// The columns of the arena's pair table: the position, then for each of the two sides its
/// token, log-probability and entropy, then the difference of the two log-probabilities
/// (headed by the letters of the pair: `B - A`).
pub static ARENA_PAIR_COLUMNS: &[Column] = &[
    col("index", "#", "#", "", None, None, "", ""),
    col("token", "token", "token", "", None, None, "", ""),
    col("logprob", "log-p", "log-p", "nats", None, Some(3), "", ""),
    col("entropy", "H", "H", "nats", None, Some(3), "", ""),
    col("delta", "B - A", "B - A", "nats", None, Some(2), "", ""),
];

/// The columns of the arena's all-slots summary: one row of figures per slot. The
/// agreement of each slot with every other follows them, a column per slot.
pub static ARENA_SUMMARY_COLUMNS: &[Column] = &[
    col("side", "slot", "slot", "", None, None, "", ""),
    col("variant", "variant", "variant", "", None, None, "", ""),
    col("model_id", "model", "model", "", None, None, "", ""),
    col("n", "n", "n", "", None, None, "", ""),
    col("mean_logprob", "log-p", "log-p", "nats", None, Some(3), "", ""),
    col("ppl", "ppl", "ppl", "", None, Some(1), "", ""),
    col("mean_entropy", "H", "H", "nats", None, Some(3), "", ""),
    col("mac_tps", "tok/s Mac", "tok/s Mac", "tok/s", None, Some(0), "", ""),
    col("n64_tps", "tok/s N64", "tok/s N64", "tok/s", Some("n64"), Some(1), "", ""),
    col("differs_at", "differs at", "differs at", "", None, None, "", ""),
];

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{ops, settings};

    #[test]
    fn every_op_is_in_one_group_and_the_new_ones_have_their_own() {
        assert_eq!(GROUPS.len(), 22);
        for op in ops::OPS {
            assert!(group_of(op.name) < GROUPS.len(), "{}", op.name);
        }
        let of = |g: &str| ops::OPS.iter().filter(|o| GROUPS[group_of(o.name)] == g).map(|o| o.name).collect::<Vec<_>>();
        assert_eq!(of("Runs"), ["prompts", "run_plan", "run_start", "run_retune", "run_stop", "run_state", "run_flag", "run_close"]);
        assert_eq!(of("Front end"), ["events", "describe", "result_view", "form_save", "form_load", "fs_list"]);
        assert_eq!(of("Settings"), ["settings_get", "settings_set", "settings_write", "settings_profile"]);
        assert_eq!(of("Operations").len(), 18);
        // (the flag ops other than chat_flag were never placed: they stay where the fallback puts them)
        assert_eq!(of("Other tools"), ["flag_generation", "flag_arena", "flags_list", "flags_get", "flags_export"]);
        assert_eq!(GROUPS[group_of("an_op_added_later")], "Other tools");
        for g in GROUPS {
            assert!(!of(g).is_empty(), "{g}");
        }
    }

    #[test]
    fn the_shapes_are_those_describe_returns() {
        let a = Action { id: "run.start", label: "Run", menu: Some("Run"), tip: "Runs the prompt.", keys: &["Ctrl-R", "F5"], web: web(&["Cmd-Enter"], &[]), views: &["playground"], ctl: "button", sep: true, rank: 10, hint: Some("run"), effect: Effect::Op { op: "run_start", arguments: no_arguments }, ..ROW };
        assert_eq!(
            a.to_json(),
            json!({"id": "run.start", "label": "Run", "menu": "Run", "tip": "Runs the prompt.", "keys": ["Ctrl-R", "F5"], "web": {"mac": ["Cmd-Enter"]}, "views": ["playground"], "panes": [], "ctl": "button", "sep": true, "rank": 10, "hint": "run", "effect": {"kind": "op", "op": "run_start", "arguments": {}}, "shown": "", "here": false, "strip_first": false})
        );
        let b = Action { id: "sampling.temperature", shown: "t T", keys: &["t"], back: &["T"], value: Some("setting"), strip: Some("temp"), setting: Some("sampling.temperature"), help: Some("h"), here: true, strip_first: true, web: NO_WEB_KEY, ..ROW }.to_json();
        assert_eq!((&b["shown"], &b["back"], &b["value"], &b["strip"], &b["setting"], &b["help"], &b["here"], &b["strip_first"], &b["web"]), (&json!("t T"), &json!(["T"]), &json!("setting"), &json!("temp"), &json!("sampling.temperature"), &json!("h"), &json!(true), &json!(true), &json!({"none": true})));
        assert!(ROW.to_json().get("menu").is_none() && ROW.to_json().get("web").is_none() && ROW.to_json().get("value").is_none() && ROW.to_json().get("back").is_none());
        assert_eq!(Effect::Setting { key: "sampling.temperature", scope: "session" }.to_json(), json!({"kind": "setting", "key": "sampling.temperature", "scope": "session"}));
        assert_eq!(Effect::Cycle { op: "resources_policy", arguments: no_arguments, arg: "policy", values: &["clear", "off", "enforce"] }.to_json()["values"], json!(["clear", "off", "enforce"]));
        assert_eq!(Effect::Lab { op: "model_info", fill: &["model"] }.to_json(), json!({"kind": "lab", "op": "model_info", "fill": ["model"]}));
        assert_eq!(Choice { key: "o", label: "This run", effect: Effect::Local { name: "retry_without_guard" }, scope: None }.to_json(), json!({"key": "o", "label": "This run", "effect": {"kind": "local", "name": "retry_without_guard"}}));
        assert_eq!(Choice { key: "2", label: "s", effect: local("cancel"), scope: Some("arena") }.to_json()["scope"], "arena");
        assert_eq!(Column { id: "n64_ce", label: "CE N64", unit: "nats", tone: Some("n64"), tip: "t", title: "T", short: "CE", digits: Some(4) }.to_json(), json!({"id": "n64_ce", "label": "CE N64", "unit": "nats", "tone": "n64", "tip": "t", "title": "T", "short": "CE", "digits": 4}));
        let v = View { id: "lab", name: "Lab", key: "5", run_label: "Run op", tip: "t", panes: &[Pane { id: "ops", name: "Operations" }, Pane { id: "lab_edit", name: "text box" }], run_label_two: None, strip_note: Some("n"), strip_lead: Some(("files", "eval.files")) }.to_json();
        assert_eq!(v["panes"], json!([{"id": "ops", "name": "Operations", "text": false}, {"id": "lab_edit", "name": "text box", "text": true}]));
        assert_eq!((&v["menus"], &v["stop_label"], &v["strip_note"], v.get("run_label_two")), (&json!(["Model", "Sampling", "View", "Lab", "Flags", "Tools", "Help"]), &json!("Stop"), &json!("n"), None));
        assert_eq!(v["strip_lead"], json!({"name": "files", "setting": "eval.files"}));
    }

    /// A key as text: the grammar of the module doc.
    fn is_key(k: &str) -> bool {
        const NAMED: [&str; 12] = ["Enter", "Esc", "Tab", "Space", "Del", "Home", "End", "Left", "Right", "Up", "Down", "PgUp"];
        let (chord, name) = match ["Ctrl-", "Shift-", "Alt-"].iter().find_map(|m| k.strip_prefix(m).map(|rest| (*m, rest))) {
            // (a lone `-` is the key itself)
            Some((m, rest)) if !rest.is_empty() => (Some(m), rest),
            _ => (None, k),
        };
        let function = name.strip_prefix('F').and_then(|n| n.parse::<u8>().ok()).map(|n| (1..=12).contains(&n)).unwrap_or(false);
        let one = name.chars().count() == 1 && !name.chars().all(char::is_whitespace);
        let letter_in_capitals = name.chars().all(|c| !c.is_ascii_lowercase());
        match chord {
            Some("Shift-") => name == "Tab",
            Some(_) => one && letter_in_capitals,
            None => one || function || NAMED.contains(&name) || name == "PgDn",
        }
    }

    #[test]
    fn every_row_of_the_action_table_is_well_formed() {
        assert!(is_key("Ctrl-R") && is_key("q") && is_key("-") && is_key("F12") && is_key("Shift-Tab") && is_key("Space") && is_key("Alt-L") && is_key("?"));
        assert!(!is_key("Ctrl-r") && !is_key("") && !is_key("t T") && !is_key("F13") && !is_key("Shift-A") && !is_key(" ") && !is_key("Return"));
        let view_ids: Vec<&str> = VIEWS.iter().map(|v| v.id).collect();
        let allowed_later: &[(&str, &str)] = ADDED_BY_OTHER_PACKAGES;
        for (i, a) in ACTIONS.iter().enumerate() {
            let at = format!("row {i} ({} {:?} {:?})", a.id, a.shown, a.hint.or(a.help).unwrap_or(""));
            // keys
            assert!(a.keys.len() <= 1 && a.back.len() <= 1, "{at}: one key to send, one way back");
            for k in a.keys.iter().chain(a.back) {
                assert!(is_key(k), "{at}: {k:?} is no key");
            }
            assert!(a.keys.is_empty() || !a.shown.is_empty(), "{at}: a key that is not shown");
            assert!(a.back.is_empty() || (a.ctl == "stepper" && !a.keys.is_empty()), "{at}: only a stepper has a way back");
            if let Some(w) = &a.web {
                assert!(w.mac.iter().chain(w.other).all(|k| is_key(k)), "{at}: web keys");
                assert!(w.none != (!w.mac.is_empty() || !w.other.is_empty()), "{at}: web keys, or none");
                assert!(!a.keys.is_empty(), "{at}: web keys without a key");
            }
            // where it applies
            assert!(a.views.iter().all(|v| view_ids.contains(v)) && a.views.len() < VIEWS.len(), "{at}: views (every view is the empty list)");
            assert!(a.panes.iter().all(|p| PANES.contains(p)), "{at}: panes");
            assert!(a.hint.is_none() || !a.panes.is_empty(), "{at}: a hint no pane shows");
            assert!(a.hint != Some("") && a.help != Some("") && a.strip != Some(""), "{at}: an empty word is None");
            // what it is
            assert!(a.menu.map(|m| MENUS.contains(&m)).unwrap_or(true), "{at}: menu");
            assert!(a.menu.is_none() || !a.id.is_empty(), "{at}: a menu entry has an id");
            assert!(a.id.is_empty() || !a.tip.is_empty(), "{at}: an action says what it is");
            assert!(["none", "stepper", "toggle", "button"].contains(&a.ctl), "{at}: ctl");
            assert!(a.strip.is_none() || a.ctl != "none", "{at}: a strip control has a kind");
            assert!(!a.strip_first || (a.ctl == "button" && a.strip.is_some()), "{at}: strip_first is of a strip button");
            assert!(a.value.map(|v| VALUES.contains(&v)).unwrap_or(true), "{at}: value");
            assert!(a.value != Some("setting") || a.setting.is_some(), "{at}: the value of which setting");
            if let Some(k) = a.setting {
                assert!(settings::def(k).is_some(), "{at}: {k} is no setting");
            }
            // what it does
            match a.effect {
                Effect::Op { op, arguments } | Effect::Cycle { op, arguments, .. } => {
                    let def = ops::find_op(op).unwrap_or_else(|| panic!("{at}: {op} is no operation"));
                    let schema = ops::op_schema(def);
                    let args = arguments();
                    for k in args.as_object().unwrap_or_else(|| panic!("{at}: arguments are an object")).keys() {
                        assert!(schema["properties"].get(k).is_some() || allowed_later.contains(&(op, k.as_str())), "{at}: {op} has no argument {k}");
                    }
                    fn placeholders(v: &Value, out: &mut Vec<String>) {
                        match v {
                            Value::String(s) if s.starts_with('$') => out.push(s.clone()),
                            Value::Array(a) => a.iter().for_each(|x| placeholders(x, out)),
                            Value::Object(o) => o.values().for_each(|x| placeholders(x, out)),
                            _ => {}
                        }
                    }
                    let mut held = Vec::new();
                    placeholders(&args, &mut held);
                    for h in held {
                        let known = PLACEHOLDERS.iter().any(|p| if p.ends_with(':') { h.strip_prefix(p).map(|k| settings::def(k).is_some()).unwrap_or(false) } else { h == *p || (*p == "$ledger" && h.starts_with("$ledger/")) });
                        assert!(known, "{at}: {h} is no placeholder");
                        assert!(h != "$value" || (a.setting.is_some() && a.ctl != "none"), "{at}: $value is the stepped value of a control's setting");
                    }
                    if let Effect::Cycle { arg, values, .. } = a.effect {
                        let choices = schema["properties"][arg]["enum"].as_array().unwrap_or_else(|| panic!("{at}: {op}.{arg} is a choice"));
                        assert!(!values.is_empty() && values.iter().all(|v| choices.contains(&json!(v))), "{at}: {values:?}");
                    }
                }
                Effect::Setting { key, scope } => {
                    assert!(settings::def(key).is_some() && matches!(scope, "session" | "saved"), "{at}: {key} {scope}");
                    assert_eq!(a.setting, Some(key), "{at}: the setting it shows is the one it changes");
                }
                Effect::Lab { op, fill } => {
                    let def = ops::find_op(op).unwrap_or_else(|| panic!("{at}: {op} is no operation"));
                    assert!(fill.iter().all(|f| matches!(*f, "model" | "ledger")), "{at}: {fill:?}");
                    // (a field the op does not have is not filled: `verify` takes `models`)
                    assert!(fill.contains(&"ledger").then(|| ops::op_schema(def)["properties"].get("ledger").is_some()).unwrap_or(true), "{at}");
                }
                Effect::Local { name } => {
                    let general = LOCALS.iter().any(|l| if l.ends_with(':') { name.strip_prefix(l).map(|x| !x.is_empty()).unwrap_or(false) } else { name == *l });
                    assert!(general || name == a.id, "{at}: the local effect {name:?} is neither general nor the action's own");
                    if let Some(v) = name.strip_prefix("view:") {
                        assert!(view_ids.contains(&v), "{at}");
                    }
                    if let Some(p) = name.strip_prefix("focus:") {
                        assert!(PANES.contains(&p), "{at}");
                    }
                    assert!(name != "key" || !a.keys.is_empty(), "{at}: no key to type");
                }
            }
        }
        // rows that share an id are one entry: one row per view in a menu
        for a in ACTIONS.iter().filter(|a| a.menu.is_some()) {
            for v in &view_ids {
                let rows = actions_of(a.id).filter(|b| b.menu == a.menu && (b.views.is_empty() || b.views.contains(v))).count();
                assert!(rows <= 1, "{} has {rows} rows for {v} in {:?}", a.id, a.menu);
            }
        }
        // every local effect of the list is used, and so is every value and every menu
        for l in LOCALS.iter().filter(|l| !matches!(**l, "retry_without_guard" | "cancel")) {
            assert!(ACTIONS.iter().any(|a| matches!(a.effect, Effect::Local { name } if name == *l || (l.ends_with(':') && name.starts_with(l)))), "{l}");
        }
        for v in VALUES {
            assert!(ACTIONS.iter().any(|a| a.value == Some(v)), "{v}");
        }
        for m in MENUS {
            assert!(ACTIONS.iter().any(|a| a.menu == Some(m)), "{m}");
        }
        assert_eq!(MENUS[OWN_MENU], "Own");
        for k in SAMPLING_KEYS {
            assert!(settings::def(k).is_some(), "{k}");
        }
    }

    /// Arguments an effect names that the op gets from a package built beside this one
    /// (`chat_edit`'s `script_reply`, saving through `settings_set`, `model_info` without
    /// its weights are checked where they are written): none is left once they are merged
    /// and this list is emptied.
    const ADDED_BY_OTHER_PACKAGES: &[(&str, &str)] = &[];

    #[test]
    fn views_dialogs_and_columns_are_whole() {
        assert_eq!(VIEWS.iter().map(|v| v.id).collect::<Vec<_>>(), ["playground", "arena", "chat", "eval", "lab", "settings"]);
        for (i, v) in VIEWS.iter().enumerate() {
            assert_eq!(v.key, (i + 1).to_string());
            // its tab is the row that opens it: one name, one tip
            let row = actions_of(&format!("view.{}", v.id)).next().unwrap_or_else(|| panic!("{}", v.id));
            assert_eq!((row.label, row.tip, row.keys, row.menu), (v.name, v.tip, &[v.key][..], Some("View")));
            assert!(matches!(row.effect, Effect::Local { name } if name == format!("view:{}", v.id)));
            assert!(v.panes.iter().all(|p| PANES.contains(&p.id) && !p.name.is_empty()) && v.panes.len() >= 2, "{}", v.id);
            let ids: Vec<&str> = v.panes.iter().map(|p| p.id).collect();
            assert!(ids.iter().enumerate().all(|(i, p)| !ids[..i].contains(p)), "{}: a pane twice", v.id);
            // the run button is the view's `run` row
            assert!(actions_of("run").any(|a| a.views == [v.id]), "{}", v.id);
            assert_eq!(view(v.id).map(|x| x.name), Some(v.name));
            assert!(v.strip_lead.map(|(_, k)| settings::def(k).is_some()).unwrap_or(true), "{}", v.id);
        }
        assert!(view("nowhere").is_none());
        assert!(TEXT_PANES.iter().all(|p| PANES.contains(p)));
        for (set, scope) in [(DIALOG_ARENA, Some("arena")), (DIALOG_LAB, Some("lab")), (DIALOG_RERUN, None), (DIALOG_CHAT_CAP, None)] {
            assert_eq!(set.iter().map(|c| c.key).collect::<Vec<_>>(), ["1", "2", "3", "Esc"]);
            assert_eq!(set.iter().map(|c| c.scope).collect::<Vec<_>>(), [None, scope, None, None]);
            assert_eq!(set[0].effect.to_json(), json!({"kind": "local", "name": "retry_without_guard"}));
            assert_eq!(set[1].effect.to_json(), json!({"kind": "op", "op": "resources_policy", "arguments": {"scope": "session", "policy": "off"}}));
            assert_eq!(set[2].effect.to_json(), json!({"kind": "op", "op": "resources_policy", "arguments": {"scope": "process", "policy": "off"}}));
            assert_eq!((set[3].label, set[3].effect.to_json()), ("Cancel", json!({"kind": "local", "name": "cancel"})));
        }
        assert_eq!(EVAL_COLUMNS.len(), 9);
        for cols in [EVAL_COLUMNS, ARENA_PAIR_COLUMNS, ARENA_SUMMARY_COLUMNS] {
            let ids: Vec<&str> = cols.iter().map(|c| c.id).collect();
            assert!(ids.iter().enumerate().all(|(i, c)| !c.is_empty() && !ids[..i].contains(c)), "{ids:?}");
            assert!(cols.iter().all(|c| !c.label.is_empty() && !c.short.is_empty() && c.tone.map(|t| crate::themes::Role::from_name(t).is_some()).unwrap_or(true)));
        }
        assert!(EVAL_COLUMNS.iter().all(|c| !c.tip.is_empty() && !c.title.is_empty()));
    }
}
