//! Persistent settings: one table of every setting ([`DEFS`]), one file, profiles, and the
//! one place a setting reaches an operation ([`Settings::fill`]).
//!
//! # Who reads what
//!
//! A [`Settings`] value never touches the file system or the environment by itself:
//! [`Settings::builtin`] is the built-in defaults and nothing else, which is what every
//! `Ctx` and every in-process test has ([`Settings::builtin_headless`] for a headless run
//! without a settings flag). A file
//! is read only by an explicit `load*` call with an explicit path, the environment only by
//! [`Settings::capture_env`] with the lookup handed in, and a save goes only to
//! [`Settings::save_to`] (none: nothing is written) or to a path given to
//! [`Settings::save_as`]. No environment variable selects a file or a profile.
//!
//! Every setting has a scope ([`Scope`]): `this app` is read by the user's own front end
//! only (the TUI, the web UI); `shared` by it and by a headless run started with
//! `--settings shared|FILE` or a profile; `profile` by it, and by a headless run only from
//! a profile that sets it. Which of the two is reading is the [`Reader`] the value was
//! loaded for.
//!
//! # Two writers
//!
//! A save does not replace the file with what this run holds: it reads the file again,
//! lays over it only what this run changed since it last read or wrote it (the saved
//! values it set or reset, the profiles it made, changed or deleted, the members of `tui`
//! it set) and writes that. So a terminal and a browser that save the same file do not
//! undo each other. A running app does not notice the other's save until it starts again.
//! A file that has become unreadable in the meantime is not written over.
//!
//! # Precedence
//!
//! One chain, the most specific first; a setting uses the links that exist for it:
//! the call (an op argument; `--root`, `--profile` on the command line), the session
//! ([`Settings::set_session`], `settings_set`), the environment (the variables in
//! [`Def::env`]), the profile selected for the run, the saved values, the built-in default.
//! [`Settings::lookup`] answers with the value in force and its [`Source`]. The memory
//! policy has more links (job, process): those are the governor's
//! (`resources::Governor::effective_policy`), which this module only feeds
//! ([`Settings::governor_layer`]).
//!
//! # The file
//!
//! `settings.json` in the user's configuration directory ([`user_path`]): JSON, schema
//! [`SCHEMA`], members `values`, `profiles`, `tui`. A file that is not JSON, or whose
//! schema is missing or another version, is refused whole and left alone. A value of the
//! wrong type or out of range is ignored for that key, reported ([`Settings::problems`])
//! and kept on rewrite; so is a key this version does not know. Written through a temporary
//! file beside the target and a rename.
//!
//! # Public API for the TUI
//!
//! Start (the binary's TUI entry; `App::new` / `App::with_ctx` keep starting from
//! `Settings::builtin()`):
//!
//! ```text
//! let mut s = Settings::load_or_refuse(&path, profile);   // never fails; a refused file leaves
//! s.capture_env(&|name| std::env::var(name).ok());        //   built-ins and NO save target
//! s.problems();                                           // for the status line
//! ```
//!
//! The Settings tab:
//!
//! ```text
//! for g in GROUPS { for d in DEFS.iter().filter(|d| d.group == *g) { .. } }
//! let row = s.row(key).unwrap();          // value in force, Source ("comes from"), the saved
//!                                         //   value when something outranks it, the Def
//! row.def.show(&row.value); row.source.label(); row.def.scope.label(); row.def.tip;
//! s.set(key, row.def.step(&row.value, 1))?;   // <- -> ; row.def.parse(text) for Enter
//! s.reset(key)?;                              // Del
//! match s.save()? { Saved::Written(_) => .., Saved::NoTarget => /* NOT_SAVED */ }
//! ```
//!
//! A control in a view changes the session only: `s.set_session(key, value)`;
//! "Save these as my defaults" is `s.keep_session(&keys)` then `s.save()`.
//!
//! Profiles: `profile_names`, `profile`, `profile_create`, `profile_rename`, `profile_copy`,
//! `profile_delete`, `profile_set`, `profile_unset`, `profile_set_extends`; `use_profile`
//! selects one for this run and `set_tui_profile` also stores the choice.
//!
//! Typed reads: `get`, `bool`, `f64`, `i64`, `text`, `path`, and the views `sampling()`,
//! `chat_config()` (an object `ops::chat_ops::apply_config` takes), `threads_default()`.
//! Keys are the constants of [`key`]. What the app remembers between runs (the last view,
//! the last arena slots, the last directory browsed) is `state` / `set_state`.
//!
//! The ops layer: `Ctx::set_settings(settings.clone())` makes a `Ctx` fill the arguments
//! its ops are not given, follow `threads.default`, and hand the governor the memory-guard
//! settings; `Ctx::update_settings` changes them in place. A `Ctx` nobody told stays on
//! the built-ins. The memory policy row is the governor's to answer
//! (`Governor::effective_policy`): a profile is `resources::Scope::Profile`, the saved
//! value `resources::Scope::Settings`, both below the environment.
//!
//! A refused file ([`Settings::load_or_refuse`]) leaves no save target on purpose: a save
//! would replace the file that could not be read. Offer the user the message, not a save.
//!
//! # Behind the settings ops
//!
//! A front end that goes through the bus calls none of the above itself: `settings_get`,
//! `settings_set` and `settings_profile` (`ops::settings_ops`) do, on the context's own
//! settings. What they add to this module's surface: [`Settings::save_into`] (the save,
//! which lays this run's changes over the file as it is) and [`Settings::is_dirty`];
//! [`Settings::hold_state`] and [`Settings::states`] beside `state` / `set_state`
//! ([`STATE_NAMES`]); [`Settings::snapshot`] (what a new profile is made of);
//! [`Settings::effective_dir`] (the reports and flag-ledger directories in force); and
//! [`Def::session_settable_by`] (which keys a session value can be set for, by whom).

use crate::ops::OpDef;
use crate::resources::{self, Policy};
use anyhow::{Context, Result};
use serde_json::{json, Map, Value};
use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

/// The `schema` member of a settings file this version reads and writes.
pub const SCHEMA: &str = "tachibana/settings/v1";
/// The word after `--settings` that means the user's own file.
pub const SHARED: &str = "shared";
/// What a save without a target says.
pub const NOT_SAVED: &str = "not saved: this run has no settings file";

const DIR_NAME: &str = "tachibana";
const FILE_NAME: &str = "settings.json";

/// The keys of [`DEFS`].
pub mod key {
    pub const TEMPERATURE: &str = "sampling.temperature";
    pub const TOP_P: &str = "sampling.top_p";
    pub const MAX_TOKENS: &str = "sampling.max_tokens";
    pub const SEED: &str = "sampling.seed";
    pub const SEED_RANDOM: &str = "sampling.seed_random";
    pub const PRECISION: &str = "sampling.precision";
    pub const TOP_K: &str = "sampling.top_k";
    pub const PACE: &str = "tui.pace";
    pub const HEAT: &str = "tui.heat";
    pub const CHAT_CTX_CAP: &str = "chat.ctx_cap";
    pub const CHAT_REPLY_CAP: &str = "chat.reply_cap";
    pub const CHAT_KV_MODE: &str = "chat.kv_mode";
    pub const CHAT_HISTORY: &str = "chat.history";
    pub const CHAT_STOP: &str = "chat.stop";
    pub const CHAT_CARD: &str = "chat.card";
    pub const CHAT_EPISODES: &str = "chat.episodes";
    pub const CHAT_HEURISTICS: &str = "chat.heuristics";
    pub const CHAT_EXEC_TAGS: &str = "chat.exec_tags";
    pub const CHAT_SIM_TOOLS: &str = "chat.sim_tools";
    pub const CHAT_AUTO_EPISODE: &str = "chat.auto_episode";
    pub const CHAT_SEED_RANDOM: &str = "chat.seed_random";
    pub const CHAT_SYSTEM: &str = "chat.system";
    pub const ARENA_START_SLOTS: &str = "arena.start_slots";
    pub const ARENA_TABLE: &str = "arena.table";
    pub const ARENA_TABLE_ROWS: &str = "arena.table_rows";
    pub const ARENA_LIMIT_MB: &str = "memory.arena_limit_mb";
    pub const EVAL_BUILTIN: &str = "eval.builtin";
    pub const EVAL_FILES: &str = "eval.files";
    pub const EVAL_SORT: &str = "eval.sort";
    pub const MODELS_ROOT: &str = "paths.models_root";
    pub const REPORTS: &str = "paths.reports";
    pub const FLAGS: &str = "paths.flags";
    pub const BROWSE: &str = "paths.browse";
    pub const MEM_POLICY: &str = "memory.policy";
    pub const MEM_HEADROOM_MB: &str = "memory.headroom_mb";
    pub const MEM_SAFETY: &str = "memory.safety";
    pub const THREADS: &str = "threads.default";
    pub const THEME: &str = "display.theme";
    pub const DEPTH: &str = "display.depth";
    pub const DENSITY: &str = "display.density";
    pub const GLYPHS: &str = "display.glyphs";
    pub const MEASURE: &str = "display.measure";
    pub const START_VIEW: &str = "display.start_view";
    pub const HINTS: &str = "display.hints";
    pub const MOUSE: &str = "mouse.capture";
    pub const BALLOONS: &str = "mouse.balloons";
    pub const DWELL_MS: &str = "mouse.dwell_ms";
    pub const DOUBLE_MS: &str = "mouse.double_ms";
    pub const PROFILE: &str = "tui.profile";
}

// ---- the table ---------------------------------------------------------------------------

/// Who a setting applies to.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Scope {
    /// Read by the TUI only.
    App,
    /// Read by the TUI, and by a headless run started with `--settings` or a profile.
    Shared,
    /// Read by the TUI; a headless run reads it only from a profile that sets it.
    Profile,
}

impl Scope {
    /// As the Settings tab's "applies to" column reads.
    pub fn label(self) -> &'static str {
        match self {
            Scope::App => "this app",
            Scope::Shared => "shared",
            Scope::Profile => "profile",
        }
    }
    /// As `settings_get` reports it.
    pub fn id(self) -> &'static str {
        match self {
            Scope::App => "app",
            Scope::Shared => "shared",
            Scope::Profile => "profile",
        }
    }
    /// Who reads a setting of this scope, as a sentence (`applies` of a row of
    /// `settings_get`): what the detail of a settings list says under "applies to".
    pub fn applies(self) -> &'static str {
        match self {
            Scope::App => "this app only",
            Scope::Shared => "this app; a headless run started with --settings shared, or with a profile",
            Scope::Profile => "this app; a headless run only from a profile that sets it",
        }
    }
}

/// The groups of the Settings tab, in order ([`GROUPS`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Group {
    Sampling,
    Chat,
    Arena,
    Eval,
    Paths,
    Memory,
    Threads,
    Display,
    Mouse,
    Profiles,
}

pub const GROUPS: &[Group] = &[Group::Sampling, Group::Chat, Group::Arena, Group::Eval, Group::Paths, Group::Memory, Group::Threads, Group::Display, Group::Mouse, Group::Profiles];

impl Group {
    pub fn label(self) -> &'static str {
        match self {
            Group::Sampling => "Sampling",
            Group::Chat => "Chat",
            Group::Arena => "Arena",
            Group::Eval => "Eval",
            Group::Paths => "Paths",
            Group::Memory => "Memory guard",
            Group::Threads => "Threads",
            Group::Display => "Display",
            Group::Mouse => "Mouse and keys",
            Group::Profiles => "MCP and profiles",
        }
    }

    /// What the group is for, as a settings list says it after the group's name
    /// (`groups[].about` of `settings_get`).
    pub fn about(self) -> &'static str {
        match self {
            Group::Sampling => "what a new session starts with",
            Group::Chat => "what a new conversation starts with",
            Group::Arena => "the side-by-side view",
            Group::Eval => "the eval suite",
            Group::Paths => "where models, reports and flags are",
            Group::Memory => "what a load that does not fit meets",
            Group::Threads => "worker threads of jobs",
            Group::Display => "theme, colour and layout",
            Group::Mouse => "the pointer and balloon help",
            Group::Profiles => "named sets of overrides",
        }
    }
}

/// One value of a closed set: what is stored, and what is shown.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Choice {
    pub value: &'static str,
    pub label: &'static str,
}

const fn c(value: &'static str, label: &'static str) -> Choice {
    Choice { value, label }
}

/// How `<-` / `->` change a whole number.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum IntStep {
    By(i64),
    /// Doubles and halves.
    Double,
}

/// The type and range of a setting. Values are JSON: a boolean, a number, a string, `null`
/// (a path left at its default place, no profile) or an array of strings.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Kind {
    /// on, off.
    Bool,
    Number {
        min: f64,
        max: f64,
        step: f64,
    },
    /// A whole number.
    Int {
        min: i64,
        max: i64,
        step: IntStep,
    },
    /// One of a closed set, stored as its `value`.
    Choice(&'static [Choice]),
    /// One of `words` (stored as the word), or a whole number in `min..=max`; when `only`
    /// is not empty, one of those numbers.
    WordOrInt {
        words: &'static [Choice],
        min: i64,
        max: i64,
        only: &'static [i64],
        step: i64,
    },
    Text,
    /// A directory: `null` is the default place (`place` says which), a word of `words`,
    /// or a path.
    Dir {
        words: &'static [Choice],
        place: &'static str,
    },
    /// A list of paths.
    Paths,
    /// `run` (run order), or a column and a direction: `ce asc`, `ppl desc`.
    Sort,
    /// `null` (none), or the name of a profile.
    ProfileName,
}

/// A built-in default.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Dflt {
    Bool(bool),
    Num(f64),
    Int(i64),
    Str(&'static str),
    Null,
    /// An empty list.
    Empty,
}

/// How a setting reaches an operation's arguments ([`Settings::fill`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Fill {
    /// It does not.
    None,
    /// The first of these argument names the op's schema declares at the top level.
    Arg(&'static [&'static str]),
    /// This member of the top-level `variant` object.
    Variant(&'static str),
    /// This field of the `config` object of the chat ops ([`CONFIG_OPS`]).
    Config(&'static str),
    /// The top-level `seed`, and only when the "random seed" switch is set to off
    /// (`chat.seed_random` for the ops that start a conversation, `sampling.seed_random`
    /// for the others).
    Seed,
}

/// The ops whose `config` object the Chat group fills.
pub const CONFIG_OPS: &[&str] = &["chat_open", "chat_script"];

/// The ops that start a conversation: their `seed` follows `chat.seed_random` (random
/// every turn unless it is set to off), every other op's `sampling.seed_random`.
pub const CHAT_OPS: &[&str] = &["chat_open", "chat_script", "chat_load"];

/// An op that takes one of these addresses a session that exists (a chat, an RL
/// environment, a run). Nothing is filled into it: the session's own configuration, a more
/// specific link of the chain than any setting, is what holds there. (A run: `run_retune
/// {pace}` on a run must not be handed the variant of the settings, which would be a
/// second change nobody asked for.)
pub const SESSION_ARGS: &[&str] = &["session_id", "env_id", "run_id"];

/// Settings that are not arguments: they configure the governor, the default thread count
/// and the models root when the run starts, and a result lists the ones in force by key.
pub const START_KEYS: &[&str] = &[key::THREADS, key::MEM_POLICY, key::MEM_HEADROOM_MB, key::MEM_SAFETY, key::MODELS_ROOT];

/// One setting.
#[derive(Debug, Clone, Copy)]
pub struct Def {
    pub key: &'static str,
    /// As the Settings tab names it.
    pub name: &'static str,
    pub group: Group,
    pub kind: Kind,
    pub default: Dflt,
    pub scope: Scope,
    /// Environment variables that also set it (they outrank the file).
    pub env: &'static [&'static str],
    /// The command-line flag that also sets it.
    pub flag: Option<&'static str>,
    pub fill: Fill,
    /// One sentence for the balloon and the documentation table.
    pub tip: &'static str,
}

const fn d(key: &'static str, name: &'static str, group: Group, kind: Kind, default: Dflt, scope: Scope, tip: &'static str) -> Def {
    Def {
        key,
        name,
        group,
        kind,
        default,
        scope,
        env: &[],
        flag: None,
        fill: Fill::None,
        tip,
    }
}

const fn int(min: i64, max: i64, step: i64) -> Kind {
    Kind::Int { min, max, step: IntStep::By(step) }
}

const fn word_or(words: &'static [Choice], min: i64, max: i64, step: i64) -> Kind {
    Kind::WordOrInt { words, min, max, only: &[], step }
}

use Dflt::{Bool as B, Int as I, Num as N, Str as S};
use Group as G;
use Scope::{App, Profile as Prof, Shared};

/// Every setting, in the order of the Settings tab. The tab, validation, `settings_get`,
/// the balloon of a setting and the documentation table all come from this table.
pub static DEFS: &[Def] = &[
    // ---- Sampling ----
    Def {
        fill: Fill::Arg(&["temperature"]),
        ..d(key::TEMPERATURE, "Temperature", G::Sampling, Kind::Number { min: 0.0, max: 2.0, step: 0.1 }, N(0.7), Shared, "Sampling temperature; 0 is greedy.")
    },
    Def {
        fill: Fill::Arg(&["top_p"]),
        ..d(key::TOP_P, "Top-p", G::Sampling, Kind::Number { min: 0.05, max: 1.0, step: 0.05 }, N(0.9), Shared, "Nucleus mass: sample from the smallest set of tokens whose probability adds up to this.")
    },
    Def {
        fill: Fill::Arg(&["max_tokens"]),
        ..d(key::MAX_TOKENS, "Max new tokens", G::Sampling, Kind::Int { min: 1, max: 4096, step: IntStep::Double }, I(128), Shared, "New tokens at most for one generation.")
    },
    Def {
        fill: Fill::Seed,
        ..d(key::SEED, "Seed", G::Sampling, Kind::Int { min: 0, max: 999_999_999, step: IntStep::By(1) }, I(42), Prof, "The sampling seed of a run that does not draw one at random.")
    },
    d(key::SEED_RANDOM, "Random seed every run", G::Sampling, Kind::Bool, B(false), Prof, "Draw a new seed for every run. A headless run draws one unless a profile sets this to off."),
    Def {
        fill: Fill::Variant("quant"),
        ..d(key::PRECISION, "Precision", G::Sampling, Kind::Choice(&[c("fp32", "FP32"), c("n64-qat", "N64-QAT")]), S("n64-qat"), Shared, "FP32 runs the float weights; N64-QAT the fake-quantized weights, as the cartridge does.")
    },
    Def {
        fill: Fill::Variant("top_k"),
        ..d(key::TOP_K, "MoE top-k", G::Sampling, Kind::WordOrInt { words: &[c("native", "native")], min: 2, max: 4, only: &[2, 4], step: 2 }, S("native"), Shared, "Experts active per token of a MoE model; native is the model's own.")
    },
    d(key::PACE, "Pace output at N64 speed", G::Sampling, Kind::Bool, B(false), App, "Reveal generated tokens at the speed the model runs on the console."),
    d(key::HEAT, "Colour tokens by log-prob", G::Sampling, Kind::Bool, B(false), App, "Tint each generated token by how likely the model found it."),
    // ---- Chat (what a new conversation starts with) ----
    Def {
        fill: Fill::Config("ctx_cap"),
        ..d(key::CHAT_CTX_CAP, "Context cap", G::Chat, word_or(&[c("model", "the model's own")], 64, 65536, 64), S("model"), Shared, "Context cap of a new conversation, in tokens; the model's own is its sequence length.")
    },
    Def {
        fill: Fill::Config("reply_cap"),
        ..d(key::CHAT_REPLY_CAP, "Reply cap", G::Chat, int(1, 4096, 8), I(128), Shared, "New tokens at most per reply.")
    },
    Def {
        fill: Fill::Config("kv_mode"),
        ..d(
            key::CHAT_KV_MODE,
            "KV mode",
            G::Chat,
            Kind::Choice(&[c("reset", "reset"), c("prefix", "prefix"), c("stream", "stream")]),
            S("stream"),
            Shared,
            "How the KV cache is kept between turns: refilled, reused up to the common prefix, or fed on and folded when full.",
        )
    },
    Def {
        fill: Fill::Config("history"),
        ..d(key::CHAT_HISTORY, "History", G::Chat, word_or(&[c("fit", "fit"), c("all", "all")], 0, 4096, 1), S("fit"), Shared, "Past turns placed in the prompt: as many as fit, all of them, or a number.")
    },
    Def {
        fill: Fill::Config("stop"),
        ..d(key::CHAT_STOP, "Stop on", G::Chat, Kind::Choice(&[c("eos", "eos"), c("eos+end", "eos+end"), c("eos+end+roles", "eos+end+roles")]), S("eos+end"), Shared, "The tokens that end a reply.")
    },
    Def {
        fill: Fill::Config("card"),
        ..d(key::CHAT_CARD, "Memory card", G::Chat, Kind::Choice(&[c("verbose", "verbose"), c("compact", "compact"), c("off", "off")]), S("verbose"), Shared, "The memory card placed in the system turn.")
    },
    Def {
        fill: Fill::Config("episodes"),
        ..d(key::CHAT_EPISODES, "Recall episodes", G::Chat, Kind::Bool, B(true), Shared, "Include episode recall in the memory card.")
    },
    Def {
        fill: Fill::Config("heuristics"),
        ..d(key::CHAT_HEURISTICS, "Learn from what the user says (path A)", G::Chat, Kind::Bool, B(true), Shared, "Extract the user's name, likes and notes from user turns.")
    },
    Def {
        fill: Fill::Config("exec_tags"),
        ..d(key::CHAT_EXEC_TAGS, "Run tags the model writes (path B)", G::Chat, Kind::Bool, B(true), Shared, "Execute and strip the memory, bond, mood and episode tags in replies.")
    },
    Def {
        fill: Fill::Config("sim_tools"),
        ..d(key::CHAT_SIM_TOOLS, "Simulate tools", G::Chat, Kind::Bool, B(true), Shared, "Record tool tags as tool state.")
    },
    Def {
        fill: Fill::Config("auto_episode"),
        ..d(key::CHAT_AUTO_EPISODE, "Close episodes automatically", G::Chat, Kind::Bool, B(true), Shared, "Add the extractive episode at the end of a turn that wrote none.")
    },
    d(key::CHAT_SEED_RANDOM, "Random seed every turn", G::Chat, Kind::Bool, B(true), Prof, "Draw a new seed for every chat turn. Off: a conversation uses the sampling seed for every turn."),
    Def {
        fill: Fill::Config("system"),
        ..d(key::CHAT_SYSTEM, "System prompt", G::Chat, Kind::Text, S(""), Prof, "Free text placed before the memory card in the system turn.")
    },
    // ---- Arena ----
    d(key::ARENA_START_SLOTS, "Slots when the arena opens", G::Arena, Kind::Choice(&[c("first-two", "first two runnable models"), c("last-used", "the last ones used")]), S("first-two"), App, "Which models the arena starts with."),
    d(
        key::ARENA_TABLE,
        "Token table",
        G::Arena,
        Kind::Choice(&[c("auto", "auto"), c("pair", "pair"), c("all", "all slots")]),
        S("auto"),
        App,
        "What the token table compares: a pair for two slots and all slots for more, always a pair, or always all slots.",
    ),
    d(key::ARENA_TABLE_ROWS, "Token table height", G::Arena, word_or(&[c("auto", "auto")], 4, 40, 1), S("auto"), App, "Rows of the token table; auto is a third of the body."),
    Def {
        env: &["TACHIBANA_MEM_LIMIT_MB"],
        ..d(key::ARENA_LIMIT_MB, "Ask before loading more than", G::Arena, word_or(&[c("off", "off")], 1, 1_048_576, 256), S("off"), App, "Ask first when an arena run would load more than this many MiB; off leaves it to the memory guard.")
    },
    // ---- Eval ----
    d(key::EVAL_BUILTIN, "Include the built-in prompts", G::Eval, Kind::Bool, B(true), App, "Score the built-in eval prompts of the models root."),
    d(key::EVAL_FILES, "Extra eval files", G::Eval, Kind::Paths, Dflt::Empty, App, "Prompt files scored beside the built-in prompts."),
    d(key::EVAL_SORT, "Sort results by", G::Eval, Kind::Sort, S("run"), App, "Run order, or a column and a direction."),
    // ---- Paths ----
    Def {
        env: &["LAIN_MODELS_ROOT"],
        flag: Some("--root"),
        ..d(key::MODELS_ROOT, "Models root", G::Paths, Kind::Dir { words: &[], place: "found beside the binary (library/)" }, Dflt::Null, Shared, "The directory that holds manifest.json, models/ and tokenizers/.")
    },
    d(key::REPORTS, "Reports directory", G::Paths, Kind::Dir { words: &[], place: "<root>/reports" }, Dflt::Null, App, "Where the eval view writes its reports."),
    d(key::FLAGS, "Flag ledger directory", G::Paths, Kind::Dir { words: &[], place: "<root>/flags" }, Dflt::Null, App, "Where flags made in the TUI are appended."),
    d(key::BROWSE, "Where file browsers open", G::Paths, Kind::Dir { words: &[c("last", "the last one used")], place: "the models root" }, Dflt::Null, App, "The directory a file browser starts in."),
    // ---- Memory guard ----
    Def {
        env: &[resources::ENV_GUARD],
        flag: Some("--mem-guard"),
        ..d(
            key::MEM_POLICY,
            "Policy",
            G::Memory,
            Kind::Choice(&[c("enforce", "enforce"), c("warn", "warn"), c("off", "off")]),
            S("enforce"),
            Shared,
            "What happens to a load, session or job that does not fit in free memory: refused, let through with a warning, or not checked.",
        )
    },
    Def {
        env: &[resources::ENV_HEADROOM_MB],
        ..d(key::MEM_HEADROOM_MB, "Headroom kept free", G::Memory, word_or(&[c("auto", "auto")], 0, 1_048_576, 256), S("auto"), Shared, "Memory the guard keeps free, in MiB; auto is the larger of 2 GiB and 10 % of RAM.")
    },
    Def {
        env: &[resources::ENV_SAFETY],
        ..d(key::MEM_SAFETY, "Safety factor", G::Memory, Kind::Number { min: 1.0, max: 2.0, step: 0.05 }, N(1.1), Shared, "Multiplier on every memory estimate before it is compared with what is free.")
    },
    // ---- Threads ----
    Def {
        fill: Fill::Arg(&["threads", "workers"]),
        ..d(
            key::THREADS,
            "Threads for a job that does not say",
            G::Threads,
            word_or(&[c("auto", "auto"), c("all", "all cores")], 1, 1024, 1),
            S("auto"),
            Shared,
            "Worker threads of a job that gives no count; auto is the cores divided among the jobs running.",
        )
    },
    // ---- Display ----
    d(
        key::THEME,
        "Theme",
        G::Display,
        Kind::Choice(&[
            c("copland", "Copland"),
            c("night", "Night"),
            c("silver", "Silver"),
            c("classic", "Classic"),
            c("dracula", "Dracula"),
            c("catppuccin-mocha", "Catppuccin Mocha"),
            c("catppuccin-latte", "Catppuccin Latte"),
            c("solarized-dark", "Solarized Dark"),
            c("solarized-light", "Solarized Light"),
            c("nord", "Nord"),
            c("gruvbox-dark", "Gruvbox Dark"),
            c("gruvbox-light", "Gruvbox Light"),
            c("tokyo-night", "Tokyo Night"),
            c("rose-pine", "Rose Pine"),
            c("minimal", "Minimal"),
            c("cyberpunk", "Cyberpunk"),
            c("ocean", "Ocean"),
            c("retro", "Retro"),
        ]),
        S("tokyo-night"),
        App,
        "The colour theme.",
    ),
    Def {
        env: &["NO_COLOR", "COLORTERM"],
        ..d(key::DEPTH, "Colour depth", G::Display, Kind::Choice(&[c("auto", "auto"), c("24-bit", "24-bit"), c("256", "256"), c("none", "none")]), S("auto"), App, "How many colours are drawn; auto asks the terminal.")
    },
    d(key::DENSITY, "Density", G::Display, Kind::Choice(&[c("auto", "auto"), c("compact", "compact"), c("roomy", "roomy")]), S("auto"), App, "How much space rows and panels take; auto follows the terminal's size."),
    d(key::GLYPHS, "Glyphs", G::Display, Kind::Choice(&[c("full", "full"), c("ascii", "ASCII")]), S("full"), App, "Box-drawing and symbol characters, or plain ASCII for a font without them."),
    d(key::MEASURE, "Longest output line", G::Display, word_or(&[c("pane", "the pane's width")], 60, 200, 10), I(100), App, "Columns at which generated text wraps."),
    d(key::START_VIEW, "Open on", G::Display, Kind::Choice(&[c("playground", "Playground"), c("last", "the last view used")]), S("playground"), App, "The view shown when the app starts."),
    d(key::HINTS, "Keys in the status line", G::Display, Kind::Bool, B(true), App, "Show the keys of the focused pane at the right end of the status line."),
    // ---- Mouse and keys ----
    Def {
        env: &["TACHIBANA_MOUSE"],
        ..d(key::MOUSE, "Mouse", G::Mouse, Kind::Bool, B(true), App, "Capture the mouse; off leaves the terminal's own text selection working.")
    },
    d(key::BALLOONS, "Balloon help", G::Mouse, Kind::Choice(&[c("hover", "on hover and on ?"), c("key", "on ? only"), c("off", "off")]), S("hover"), App, "When balloon help is shown."),
    d(key::DWELL_MS, "Balloon delay", G::Mouse, int(150, 2000, 50), I(400), App, "Milliseconds the pointer rests before a balloon opens."),
    d(key::DOUBLE_MS, "Double-click time", G::Mouse, int(200, 800, 50), I(400), App, "Milliseconds within which two clicks are a double click."),
    // ---- MCP and profiles ----
    Def {
        flag: Some("--profile"),
        ..d(key::PROFILE, "Profile this app uses", G::Profiles, Kind::ProfileName, Dflt::Null, App, "A named set of overrides laid over the saved settings; none uses the saved settings as they are.")
    },
];

/// The definition of a key.
pub fn def(key: &str) -> Option<&'static Def> {
    DEFS.iter().find(|d| d.key == key)
}

fn show_number(x: f64) -> String {
    if x.fract() == 0.0 && x.abs() < 1e15 {
        format!("{x:.0}")
    } else {
        let s = format!("{x:.2}");
        s.trim_end_matches('0').trim_end_matches('.').to_string()
    }
}

fn whole(v: &Value) -> Option<i64> {
    match v {
        Value::Number(n) => n.as_i64().or_else(|| n.as_f64().filter(|f| f.fract() == 0.0 && f.abs() < 9e15).map(|f| f as i64)),
        _ => None,
    }
}

impl Def {
    pub fn default_value(&self) -> Value {
        match self.default {
            Dflt::Bool(b) => json!(b),
            Dflt::Num(x) => json!(x),
            Dflt::Int(n) => json!(n),
            Dflt::Str(s) => json!(s),
            Dflt::Null => Value::Null,
            Dflt::Empty => json!([]),
        }
    }

    /// Whether a headless run can read this setting at all.
    pub fn headless(&self) -> bool {
        self.scope != Scope::App
    }

    /// Whether the session link exists for a headless run (`settings_set`): the shared and
    /// profile settings, without the ones that configure the run when it starts. The
    /// memory policy has its own session link, `resources_policy`.
    pub fn session_settable(&self) -> bool {
        self.headless() && !matches!(self.key, key::MEM_POLICY | key::MEM_HEADROOM_MB | key::MEM_SAFETY | key::MODELS_ROOT)
    }

    /// Whether `settings_set {scope: "session"}` takes this key from a caller: a headless
    /// one takes what [`Def::session_settable`] says; the user's own front end also sets
    /// the settings of scope `this app` (a control of a view). Neither sets the memory
    /// policy (`resources_policy`), the settings that configure the run when it starts,
    /// or the profile in use (`settings_profile`) for the session.
    pub fn session_settable_by(&self, interactive: bool) -> bool {
        if interactive {
            !matches!(self.key, key::MEM_POLICY | key::MEM_HEADROOM_MB | key::MEM_SAFETY | key::MODELS_ROOT | key::PROFILE)
        } else {
            self.session_settable()
        }
    }

    /// Checks a value against the type and range, and returns it in its stored form (a
    /// choice in its canonical spelling). The error names what is allowed.
    pub fn check(&self, v: &Value) -> std::result::Result<Value, String> {
        let wrong = || format!("{} must be {}, got {v}", self.key, self.range_text());
        match self.kind {
            Kind::Bool => v.as_bool().map(|b| json!(b)).ok_or_else(wrong),
            Kind::Number { min, max, .. } => match v.as_f64().filter(|x| x.is_finite() && *x >= min - 1e-9 && *x <= max + 1e-9) {
                Some(x) if !v.is_string() => Ok(json!(x.clamp(min, max))),
                _ => Err(wrong()),
            },
            Kind::Int { min, max, .. } => whole(v).filter(|n| (min..=max).contains(n)).map(|n| json!(n)).ok_or_else(wrong),
            Kind::Choice(choices) => v.as_str().and_then(|s| choices.iter().find(|c| c.value.eq_ignore_ascii_case(s))).map(|c| json!(c.value)).ok_or_else(wrong),
            Kind::WordOrInt { words, min, max, only, .. } => {
                if let Some(w) = v.as_str().and_then(|s| words.iter().find(|c| c.value.eq_ignore_ascii_case(s))) {
                    return Ok(json!(w.value));
                }
                whole(v).filter(|n| (min..=max).contains(n) && (only.is_empty() || only.contains(n))).map(|n| json!(n)).ok_or_else(wrong)
            }
            Kind::Text => v.as_str().filter(|s| s.len() <= 16384).map(|s| json!(s)).ok_or_else(wrong),
            Kind::Dir { .. } => match v {
                Value::Null => Ok(Value::Null),
                Value::String(s) if !s.trim().is_empty() => Ok(json!(s)),
                _ => Err(wrong()),
            },
            Kind::Paths => match v.as_array() {
                Some(a) if a.iter().all(|x| x.as_str().map(|s| !s.trim().is_empty()).unwrap_or(false)) => Ok(v.clone()),
                _ => Err(wrong()),
            },
            Kind::Sort => {
                let ok = |s: &str| s == "run" || matches!(s.rsplit_once(' '), Some((col, dir)) if (dir == "asc" || dir == "desc") && !col.is_empty() && col.chars().all(|ch| ch.is_ascii_alphanumeric() || ch == '_' || ch == ' '));
                v.as_str().map(|s| s.trim().to_ascii_lowercase()).filter(|s| ok(s)).map(|s| json!(s)).ok_or_else(wrong)
            }
            Kind::ProfileName => match v {
                Value::Null => Ok(Value::Null),
                Value::String(s) if valid_profile_name(s) => Ok(json!(s)),
                _ => Err(wrong()),
            },
        }
    }

    /// A value typed by a person (the Settings tab's in-place edit).
    pub fn parse(&self, text: &str) -> std::result::Result<Value, String> {
        let t = text.trim();
        let v = match self.kind {
            Kind::Bool => match t.to_ascii_lowercase().as_str() {
                "on" | "true" | "yes" | "1" => json!(true),
                "off" | "false" | "no" | "0" => json!(false),
                _ => json!(t),
            },
            Kind::Number { .. } => t.parse::<f64>().map(|x| json!(x)).unwrap_or_else(|_| json!(t)),
            Kind::Int { .. } => t.parse::<i64>().map(|n| json!(n)).unwrap_or_else(|_| json!(t)),
            Kind::Choice(choices) => choices.iter().find(|c| c.label.eq_ignore_ascii_case(t)).map(|c| json!(c.value)).unwrap_or_else(|| json!(t)),
            Kind::WordOrInt { words, .. } => match words.iter().find(|c| c.label.eq_ignore_ascii_case(t) || c.value.eq_ignore_ascii_case(t)) {
                Some(w) => json!(w.value),
                None => t.parse::<i64>().map(|n| json!(n)).unwrap_or_else(|_| json!(t)),
            },
            Kind::Text => json!(text),
            Kind::Dir { words, .. } => match words.iter().find(|c| c.label.eq_ignore_ascii_case(t) || c.value.eq_ignore_ascii_case(t)) {
                Some(w) => json!(w.value),
                None if t.is_empty() => Value::Null,
                None => json!(t),
            },
            Kind::Paths => {
                if t.starts_with('[') {
                    serde_json::from_str(t).map_err(|e| format!("{}: not a JSON list: {e}", self.key))?
                } else {
                    Value::Array(t.lines().flat_map(|l| l.split(',')).map(str::trim).filter(|s| !s.is_empty()).map(|s| json!(s)).collect())
                }
            }
            Kind::Sort => json!(if t.eq_ignore_ascii_case("run order") { "run" } else { t }),
            Kind::ProfileName => {
                if t.is_empty() || t.eq_ignore_ascii_case("none") {
                    Value::Null
                } else {
                    json!(t)
                }
            }
        };
        self.check(&v)
    }

    /// A value as a person reads it: `on`, `0.7`, `N64-QAT`, `the model's own`.
    pub fn show(&self, v: &Value) -> String {
        match (self.kind, v) {
            (Kind::Bool, Value::Bool(b)) => if *b { "on" } else { "off" }.to_string(),
            (Kind::Choice(choices), Value::String(s)) => choices.iter().find(|c| c.value == s).map(|c| c.label.to_string()).unwrap_or_else(|| s.clone()),
            (Kind::WordOrInt { words, .. }, Value::String(s)) => words.iter().find(|c| c.value == s).map(|c| c.label.to_string()).unwrap_or_else(|| s.clone()),
            (Kind::Dir { words, place }, _) => match v {
                Value::Null => place.to_string(),
                Value::String(s) => words.iter().find(|c| c.value == s).map(|c| c.label.to_string()).unwrap_or_else(|| s.clone()),
                other => other.to_string(),
            },
            (Kind::Paths, Value::Array(a)) => {
                if a.is_empty() {
                    "none".to_string()
                } else {
                    a.iter().filter_map(|x| x.as_str()).collect::<Vec<_>>().join(", ")
                }
            }
            (Kind::Sort, Value::String(s)) => {
                if s == "run" {
                    "run order".to_string()
                } else {
                    s.clone()
                }
            }
            (Kind::ProfileName, Value::Null) => "none".to_string(),
            (Kind::Text, Value::String(s)) => {
                if s.is_empty() {
                    "empty".to_string()
                } else {
                    s.clone()
                }
            }
            (_, Value::Number(n)) => n.as_f64().map(show_number).unwrap_or_else(|| n.to_string()),
            (_, Value::String(s)) => s.clone(),
            (_, other) => other.to_string(),
        }
    }

    /// The closed set of a choice, as (stored value, label); empty for the other kinds
    /// (a `WordOrInt` gives its words).
    pub fn choices(&self) -> Vec<(Value, &'static str)> {
        match self.kind {
            Kind::Bool => vec![(json!(true), "on"), (json!(false), "off")],
            Kind::Choice(cs) => cs.iter().map(|c| (json!(c.value), c.label)).collect(),
            Kind::WordOrInt { words, .. } | Kind::Dir { words, .. } => words.iter().map(|c| (json!(c.value), c.label)).collect(),
            _ => Vec::new(),
        }
    }

    /// The type and range in words: `a number, 0 to 2`, `one of fp32, n64-qat`.
    pub fn range_text(&self) -> String {
        let list = |cs: &[Choice]| cs.iter().map(|c| c.value).collect::<Vec<_>>().join(", ");
        match self.kind {
            Kind::Bool => "true or false".into(),
            Kind::Number { min, max, .. } => format!("a number, {} to {}", show_number(min), show_number(max)),
            Kind::Int { min, max, .. } => format!("a whole number, {min} to {max}"),
            Kind::Choice(cs) => format!("one of {}", list(cs)),
            Kind::WordOrInt { words, min, max, only, .. } => {
                if only.is_empty() {
                    format!("{}, or a whole number {min} to {max}", list(words))
                } else {
                    format!("{}, or one of {}", list(words), only.iter().map(|n| n.to_string()).collect::<Vec<_>>().join(", "))
                }
            }
            Kind::Text => "text".into(),
            Kind::Dir { words, .. } => {
                if words.is_empty() {
                    "a directory, or null for the default place".into()
                } else {
                    format!("a directory, {}, or null for the default place", list(words))
                }
            }
            Kind::Paths => "a list of paths".into(),
            Kind::Sort => "\"run\", or a column and a direction such as \"ce asc\"".into(),
            Kind::ProfileName => "null, or the name of a profile".into(),
        }
    }

    /// The next (`dir > 0`) or previous value: a choice cycles, a number steps and stops at
    /// its ends, "max new tokens" doubles and halves. Text, paths and names are unchanged.
    pub fn step(&self, v: &Value, dir: i32) -> Value {
        let up = dir > 0;
        match self.kind {
            Kind::Bool => json!(!v.as_bool().unwrap_or(false)),
            Kind::Number { min, max, step } => {
                let x = v.as_f64().unwrap_or(min);
                let n = (x / step).round() + if up { 1.0 } else { -1.0 };
                // rounded to the step's grid, without the float dust of repeated adding
                json!(((n * step).clamp(min, max) * 1e6).round() / 1e6)
            }
            Kind::Int { min, max, step } => {
                let n = whole(v).unwrap_or(min);
                let next = match step {
                    IntStep::By(s) => {
                        if up {
                            n.saturating_add(s)
                        } else {
                            n.saturating_sub(s)
                        }
                    }
                    IntStep::Double => {
                        if up {
                            n.saturating_mul(2)
                        } else {
                            n / 2
                        }
                    }
                };
                json!(next.clamp(min, max))
            }
            Kind::Choice(cs) => {
                let i = v.as_str().and_then(|s| cs.iter().position(|c| c.value == s)).unwrap_or(0) as i64;
                json!(cs[(i + if up { 1 } else { -1 }).rem_euclid(cs.len() as i64) as usize].value)
            }
            Kind::WordOrInt { words, min, max, only, step } => {
                // the words first, then the numbers, as one line that stops at both ends
                let numbers = |n: i64, up: bool| -> Option<i64> {
                    if only.is_empty() {
                        let next = if up { n.saturating_add(step) } else { n.saturating_sub(step) };
                        (min..=max).contains(&next).then_some(next)
                    } else {
                        let i = only.iter().position(|x| *x == n)?;
                        if up {
                            only.get(i + 1).copied()
                        } else {
                            i.checked_sub(1).map(|j| only[j])
                        }
                    }
                };
                let first = if only.is_empty() { min } else { only[0] };
                match (v.as_str().and_then(|s| words.iter().position(|c| c.value == s)), whole(v)) {
                    (Some(i), _) if up => words.get(i + 1).map(|w| json!(w.value)).unwrap_or_else(|| json!(first)),
                    (Some(i), _) => json!(words[i.saturating_sub(1)].value),
                    (None, Some(n)) => match numbers(n, up) {
                        Some(next) => json!(next),
                        None if !up && !words.is_empty() && n == first => json!(words[words.len() - 1].value),
                        None => v.clone(),
                    },
                    _ => self.default_value(),
                }
            }
            _ => v.clone(),
        }
    }

    /// The override order of the setting, the most specific first: the links that exist
    /// for it (`order` of a row of `settings_get`). A setting has a session link when a
    /// control of a view moves it (a row of the action table names it), or when it is the
    /// memory policy.
    pub fn order(&self) -> Vec<String> {
        let mut v: Vec<String> = Vec::new();
        if let Some(flag) = self.flag {
            v.push(format!("{flag} on the command line"));
        }
        if self.fill != Fill::None {
            v.push("the call's argument".into());
        }
        if self.key == key::MEM_POLICY || crate::ui::ACTIONS.iter().any(|a| a.setting == Some(self.key)) {
            v.push("the session".into());
        }
        if !self.env.is_empty() {
            v.push(format!("the environment ({})", self.env.join(", ")));
        }
        if self.key != key::PROFILE {
            v.push("a profile".into());
        }
        v.push("this saved value".into());
        v.push("the built-in".into());
        v
    }

    /// The definition as `settings_get` and the documentation table give it.
    pub fn to_json(&self) -> Value {
        let (ty, extra) = match self.kind {
            Kind::Bool => ("boolean", json!({})),
            Kind::Number { min, max, step } => ("number", json!({"minimum": min, "maximum": max, "step": step})),
            // (`step` is how a stepper moves the value: a number, or "double" for a value
            // that doubles and halves; `labels` are the choices as a list shows them)
            Kind::Int { min, max, step } => (
                "integer",
                json!({"minimum": min, "maximum": max, "step": match step {
                    IntStep::By(n) => json!(n),
                    IntStep::Double => json!("double"),
                }}),
            ),
            Kind::Choice(cs) => ("choice", json!({"choices": cs.iter().map(|c| c.value).collect::<Vec<_>>(), "labels": cs.iter().map(|c| c.label).collect::<Vec<_>>()})),
            Kind::WordOrInt { words, min, max, only, step } => ("word_or_integer", json!({"words": words.iter().map(|c| c.value).collect::<Vec<_>>(), "minimum": min, "maximum": max, "only": only, "step": step})),
            Kind::Text => ("text", json!({})),
            Kind::Dir { words, place } => ("directory", json!({"words": words.iter().map(|c| c.value).collect::<Vec<_>>(), "default_place": place})),
            Kind::Paths => ("paths", json!({})),
            Kind::Sort => ("sort", json!({})),
            Kind::ProfileName => ("profile_name", json!({})),
        };
        let mut o = json!({"key": self.key, "name": self.name, "group": self.group.label(), "type": ty, "range": self.range_text(), "default": self.default_value(), "scope": self.scope.id(), "tip": self.tip});
        for (k, v) in extra.as_object().into_iter().flatten() {
            o[k.as_str()] = v.clone();
        }
        if !self.env.is_empty() {
            o["env"] = json!(self.env);
        }
        if let Some(f) = self.flag {
            o["flag"] = json!(f);
        }
        match self.fill {
            Fill::None => {}
            Fill::Arg(names) => o["fills"] = json!(names),
            Fill::Variant(part) => o["fills"] = json!([format!("variant.{part}")]),
            Fill::Config(field) => o["fills"] = json!([format!("config.{field}")]),
            Fill::Seed => o["fills"] = json!(["seed"]),
        }
        o
    }
}

/// A profile name: not empty, at most 64 characters, no control characters, not `shared`
/// or `builtin` (those name what a profile extends).
pub fn valid_profile_name(name: &str) -> bool {
    !name.trim().is_empty() && name.chars().count() <= 64 && name == name.trim() && !name.chars().any(|ch| ch.is_control()) && name != SHARED && name != "builtin"
}

// ---- values --------------------------------------------------------------------------------

/// Where the value in force comes from ("comes from" in the Settings tab).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Source {
    BuiltIn,
    Saved,
    Profile(String),
    Environment,
    CommandLine,
    Session,
}

impl Source {
    /// `built in`, `saved`, `profile <name>`, `environment`, `command line`, `session`.
    pub fn label(&self) -> String {
        match self {
            Source::BuiltIn => "built in".into(),
            Source::Saved => "saved".into(),
            Source::Profile(name) => format!("profile {name}"),
            Source::Environment => "environment".into(),
            Source::CommandLine => "command line".into(),
            Source::Session => "session".into(),
        }
    }
    /// As `settings_get` reports it.
    pub fn id(&self) -> &'static str {
        match self {
            Source::BuiltIn => "builtin",
            Source::Saved => "saved",
            Source::Profile(_) => "profile",
            Source::Environment => "environment",
            Source::CommandLine => "command_line",
            Source::Session => "session",
        }
    }
}

/// Which kind of front end a `Settings` value was loaded for.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Reader {
    /// The user's own front end (the TUI, the web UI): reads every scope from the file.
    App,
    /// The CLI or the MCP server: reads `shared` values from the file, `shared` and
    /// `profile` values from a profile, and never an `app` value.
    Headless,
}

/// What a profile's unset values fall back to.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Extends {
    Builtin,
    Shared,
}

impl Extends {
    pub fn id(self) -> &'static str {
        match self {
            Extends::Builtin => "builtin",
            Extends::Shared => "shared",
        }
    }
    pub fn parse(s: &str) -> Option<Self> {
        match s {
            "builtin" => Some(Extends::Builtin),
            "shared" => Some(Extends::Shared),
            _ => None,
        }
    }
}

/// A named set of overrides. Every value it sets is kept as written, also one that equals
/// the built-in default: a profile that says `sampling.seed: 42` means it.
#[derive(Debug, Clone, PartialEq)]
pub struct Profile {
    pub extends: Extends,
    pub values: BTreeMap<String, Value>,
    /// Keys this version does not know and values it could not read, kept on rewrite.
    kept: Map<String, Value>,
}

/// Something in a settings file that was not taken as written.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Problem {
    /// `sampling.temperature`, or `profiles.<name>.<key>` inside a profile.
    pub key: String,
    /// True for a value of the wrong type or out of range (ignored for that key); false
    /// for a key this version does not know (kept, reported once).
    pub invalid: bool,
    pub message: String,
}

/// One row of the Settings tab, and of `settings_get`.
#[derive(Debug, Clone)]
pub struct Row {
    pub def: &'static Def,
    /// The value in force for this reader.
    pub value: Value,
    pub source: Source,
    /// The file's own value, when something outranks it.
    pub saved: Option<Value>,
    /// Whether this reader reads the setting at all (a headless run never reads an `app`
    /// setting).
    pub read: bool,
}

/// What a save did.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Saved {
    Written(PathBuf),
    /// There is no save target: nothing was written ([`NOT_SAVED`]).
    NoTarget,
}

/// `threads.default`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Threads {
    /// The cores divided among the jobs running.
    Auto,
    All,
    N(usize),
}

/// The sampling settings in force, typed.
#[derive(Debug, Clone, PartialEq)]
pub struct Sampling {
    pub temperature: f32,
    pub top_p: f32,
    pub max_tokens: usize,
    pub seed: u64,
    pub seed_random: bool,
    /// N64-QAT (true) or FP32.
    pub n64: bool,
    /// `None`: the model's own.
    pub top_k: Option<usize>,
}

/// What [`Settings::fill`] supplied.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Applied {
    /// Filled arguments by argument name, shaped as the arguments are (`variant` and
    /// `config` are objects), and settings in force that are not arguments by key.
    pub values: Map<String, Value>,
    /// The names in `values` that came from the session (`settings_set`).
    pub session: Vec<String>,
}

impl Applied {
    pub fn is_empty(&self) -> bool {
        self.values.is_empty()
    }

    /// Records one applied value by name; a `Session` source is listed under `session`.
    pub fn note(&mut self, name: &str, value: Value, source: &Source) {
        self.values.insert(name.to_string(), value);
        if *source == Source::Session && !self.session.iter().any(|n| n == name) {
            self.session.push(name.to_string());
        }
    }

    fn note_in(&mut self, object: &str, field: &str, value: Value, source: &Source) {
        let o = self.values.entry(object.to_string()).or_insert_with(|| json!({}));
        o[field] = value;
        let name = format!("{object}.{field}");
        if *source == Source::Session && !self.session.contains(&name) {
            self.session.push(name);
        }
    }

    /// Adds what an earlier fill of the same call supplied.
    pub fn merge(&mut self, earlier: Applied) {
        for (k, v) in earlier.values {
            match (self.values.get_mut(&k), v) {
                (Some(Value::Object(mine)), Value::Object(theirs)) => {
                    for (f, x) in theirs {
                        mine.entry(f).or_insert(x);
                    }
                }
                (None, v) => {
                    self.values.insert(k, v);
                }
                _ => {}
            }
        }
        for n in earlier.session {
            if !self.session.contains(&n) {
                self.session.push(n);
            }
        }
    }
}

/// The settings of one run.
#[derive(Debug, Clone)]
pub struct Settings {
    reader: Reader,
    /// The valid entries of the file's `values`.
    saved: BTreeMap<String, Value>,
    /// Unknown keys and unreadable values of `values`, kept on rewrite.
    kept: Map<String, Value>,
    profiles: BTreeMap<String, Profile>,
    /// Profiles that could not be read, kept on rewrite.
    kept_profiles: Map<String, Value>,
    /// The file's `tui` member: the profile the app uses, and what the app remembers.
    tui: Map<String, Value>,
    /// Other top-level members, kept on rewrite.
    extra: Map<String, Value>,
    /// The profile selected for this run, and where the choice came from.
    profile: Option<String>,
    profile_source: Source,
    session: BTreeMap<String, Value>,
    /// Values in force from outside the file: the command line and the environment.
    outranks: BTreeMap<String, (Value, Source)>,
    /// The file that was read (or would have been: it may not exist yet).
    file: Option<PathBuf>,
    /// SHA-256 of the bytes that were read.
    sha256: Option<String>,
    /// Where a save goes. `None`: a save writes nothing.
    pub save_to: Option<PathBuf>,
    problems: Vec<Problem>,
    /// What this run changed since it last read or wrote the file, which is all a save
    /// lays over the file as it then is: keys of `values`, profiles by name, members of
    /// `tui`.
    dirty_values: BTreeSet<String>,
    dirty_profiles: BTreeSet<String>,
    dirty_tui: BTreeSet<String>,
    /// Members of `tui` held for this run only ([`Settings::hold_state`]).
    held_tui: BTreeSet<String>,
}

/// What the app remembers between runs: the members of the file's `tui` object besides
/// the profile ([`Settings::state`]).
pub const STATE_NAMES: &[&str] = &["last_view", "arena_slots", "browse_dir"];

impl Default for Settings {
    fn default() -> Self {
        Self::builtin()
    }
}

fn structural(path: &Path, what: impl std::fmt::Display) -> anyhow::Error {
    crate::ops::bad(format!("settings file {}: {what}. It was not read and is left as it is; fix it or move it away (--no-settings starts without it)", path.display()))
}

impl Settings {
    /// The built-in defaults: no file, no profile, no save target. Reads nothing. Every
    /// scope can be set and read back (the TUI's view of them), so this is what `App::new`,
    /// every `Ctx` and every in-process test starts from.
    pub fn builtin() -> Self {
        Self {
            reader: Reader::App,
            saved: BTreeMap::new(),
            kept: Map::new(),
            profiles: BTreeMap::new(),
            kept_profiles: Map::new(),
            tui: Map::new(),
            extra: Map::new(),
            profile: None,
            profile_source: Source::BuiltIn,
            session: BTreeMap::new(),
            outranks: BTreeMap::new(),
            file: None,
            sha256: None,
            save_to: None,
            problems: Vec::new(),
            dirty_values: BTreeSet::new(),
            dirty_profiles: BTreeSet::new(),
            dirty_tui: BTreeSet::new(),
            held_tui: BTreeSet::new(),
        }
    }

    /// The built-in defaults as a headless run has them (the CLI, the MCP server): the
    /// settings of scope `this app` are not read at all, also not from the session or the
    /// environment.
    pub fn builtin_headless() -> Self {
        Self { reader: Reader::Headless, ..Self::builtin() }
    }

    /// Parses the text of a settings file. An error is structural (not JSON, no or another
    /// `schema`, a member of the wrong shape): the file is then refused whole. Single
    /// values that cannot be read are in [`Settings::problems`].
    pub fn parse(text: &str, reader: Reader) -> std::result::Result<Self, String> {
        let root: Value = serde_json::from_str(text).map_err(|e| format!("not valid JSON ({e})"))?;
        let Value::Object(mut root) = root else { return Err("not a JSON object".into()) };
        match root.remove("schema") {
            Some(Value::String(s)) if s == SCHEMA => {}
            Some(Value::String(s)) if s.starts_with("tachibana/settings/") => return Err(format!("schema {s:?} is another version (this one reads {SCHEMA:?})")),
            Some(other) => return Err(format!("schema {other} is not {SCHEMA:?}")),
            None => return Err(format!("no \"schema\" member (expected {SCHEMA:?})")),
        }
        let mut s = Self { reader, ..Self::builtin() };
        let object = |name: &str, v: Option<Value>| -> std::result::Result<Map<String, Value>, String> {
            match v {
                None | Some(Value::Null) => Ok(Map::new()),
                Some(Value::Object(o)) => Ok(o),
                Some(_) => Err(format!("\"{name}\" is not an object")),
            }
        };
        for (k, v) in object("values", root.remove("values"))? {
            match def(&k) {
                Some(_) if k == key::PROFILE => {
                    s.problems.push(Problem {
                        key: k.clone(),
                        invalid: true,
                        message: format!("{k} belongs in the file's \"tui\" member, not in \"values\""),
                    });
                    s.kept.insert(k, v);
                }
                None => {
                    s.problems.push(Problem {
                        key: k.clone(),
                        invalid: false,
                        message: format!("{k} is not a setting this version knows; it is kept and not used"),
                    });
                    s.kept.insert(k, v);
                }
                Some(d) => match d.check(&v) {
                    Ok(ok) => {
                        s.saved.insert(k, ok);
                    }
                    Err(e) => {
                        s.problems.push(Problem { key: k.clone(), invalid: true, message: e });
                        s.kept.insert(k, v);
                    }
                },
            }
        }
        for (name, v) in object("profiles", root.remove("profiles"))? {
            let at = format!("profiles.{name}");
            let parsed = (|| -> std::result::Result<Profile, String> {
                if !valid_profile_name(&name) {
                    return Err(format!("{at}: {name:?} cannot be a profile name"));
                }
                let Value::Object(mut o) = v.clone() else { return Err(format!("{at} is not an object")) };
                let extends = match o.remove("extends") {
                    None | Some(Value::Null) => Extends::Builtin,
                    Some(Value::String(e)) => Extends::parse(&e).ok_or_else(|| format!("{at}.extends must be \"builtin\" or \"shared\", got {e:?}"))?,
                    Some(other) => return Err(format!("{at}.extends must be \"builtin\" or \"shared\", got {other}")),
                };
                let mut p = Profile { extends, values: BTreeMap::new(), kept: Map::new() };
                let values = match o.remove("values") {
                    None | Some(Value::Null) => Map::new(),
                    Some(Value::Object(m)) => m,
                    Some(_) => return Err(format!("{at}.values is not an object")),
                };
                if let Some(other) = o.keys().next() {
                    return Err(format!("{at}.{other} is not a member of a profile (extends, values)"));
                }
                for (k, x) in values {
                    match def(&k).map(|d| if k == key::PROFILE { Err(format!("{k} is not something a profile sets")) } else { d.check(&x) }) {
                        Some(Ok(ok)) => {
                            p.values.insert(k, ok);
                        }
                        Some(Err(e)) => {
                            s.problems.push(Problem { key: format!("{at}.{k}"), invalid: true, message: format!("{at}: {e}") });
                            p.kept.insert(k, x);
                        }
                        None => {
                            s.problems.push(Problem {
                                key: format!("{at}.{k}"),
                                invalid: false,
                                message: format!("{at}: {k} is not a setting this version knows; it is kept and not used"),
                            });
                            p.kept.insert(k, x);
                        }
                    }
                }
                Ok(p)
            })();
            match parsed {
                Ok(p) => {
                    s.profiles.insert(name, p);
                }
                Err(e) => {
                    s.problems.push(Problem { key: at, invalid: true, message: e });
                    s.kept_profiles.insert(name, v);
                }
            }
        }
        s.tui = object("tui", root.remove("tui"))?;
        match s.tui.get("profile") {
            None | Some(Value::Null) | Some(Value::String(_)) => {}
            Some(other) => {
                s.problems.push(Problem {
                    key: "tui.profile".into(),
                    invalid: true,
                    message: format!("tui.profile must be null or the name of a profile, got {other}"),
                });
            }
        }
        s.extra = root;
        Ok(s)
    }

    fn read(path: &Path, reader: Reader) -> Result<Option<Self>> {
        let bytes = match std::fs::read(path) {
            Ok(b) => b,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
            Err(e) => return Err(structural(path, format!("cannot be read ({e})"))),
        };
        let text = std::str::from_utf8(&bytes).map_err(|_| structural(path, "is not UTF-8 text"))?;
        let mut s = Self::parse(text, reader).map_err(|e| structural(path, e))?;
        s.sha256 = Some(crate::hash::sha256_hex(&bytes));
        Ok(Some(s))
    }

    fn select(&mut self, path: &Path, profile: Option<&str>) -> Result<()> {
        match profile {
            Some(name) => {
                if !self.profiles.contains_key(name) {
                    let have = if self.profiles.is_empty() { "it has none".to_string() } else { format!("it has {}", self.profiles.keys().cloned().collect::<Vec<_>>().join(", ")) };
                    return Err(crate::ops::bad(format!("no profile {name:?} in {} ({have})", path.display())));
                }
                self.profile = Some(name.to_string());
                self.profile_source = Source::CommandLine;
            }
            None if self.reader == Reader::App => {
                // the profile the app stored for itself; a headless run never follows it
                if let Some(name) = self.tui.get("profile").and_then(|v| v.as_str()).map(str::to_string) {
                    if self.profiles.contains_key(&name) {
                        self.profile = Some(name);
                        self.profile_source = Source::Saved;
                    } else {
                        self.problems.push(Problem {
                            key: "tui.profile".into(),
                            invalid: true,
                            message: format!("tui.profile names {name:?}, which is not a profile of this file; no profile is used"),
                        });
                    }
                }
            }
            None => {}
        }
        Ok(())
    }

    /// Loads a settings file for the TUI: every scope is read, the profile is `profile`
    /// or else the one the file's `tui.profile` names, and saves go back to `path`. A file
    /// that does not exist yet is the built-in defaults with `path` as the save target. An
    /// error means the file was refused whole (see [`Settings::parse`]) or the profile is
    /// not in it; the file is never changed by loading.
    pub fn load(path: &Path, profile: Option<&str>) -> Result<Self> {
        let mut s = Self::read(path, Reader::App)?.unwrap_or_else(Self::builtin);
        s.file = Some(path.to_path_buf());
        s.select(path, profile)?;
        s.save_to = Some(path.to_path_buf());
        Ok(s)
    }

    /// As [`Settings::load`], for a front end that must come up anyway: a refused file
    /// gives the built-in defaults with **no save target** (so the first change cannot
    /// replace the file that could not be read) and the refusal as a problem to show.
    pub fn load_or_refuse(path: &Path, profile: Option<&str>) -> Self {
        match Self::load(path, profile) {
            Ok(s) => s,
            Err(e) => {
                let mut s = Self::builtin();
                s.problems.push(Problem { key: String::new(), invalid: true, message: format!("{e:#}") });
                s
            }
        }
    }

    /// Loads a settings file for a headless run (the CLI, the MCP server): `shared` values
    /// are read from the file, and a profile's own values when `profile` names one. There
    /// is no save target. `must_exist` is false only for the user's own file, which the
    /// owner may never have saved: a missing file is then no saved values. Any value the
    /// file holds that cannot be read is an error naming the key (a usage error: exit 2).
    pub fn load_headless(path: &Path, profile: Option<&str>, must_exist: bool) -> Result<Self> {
        let mut s = match Self::read(path, Reader::Headless)? {
            Some(s) => s,
            None if must_exist => return Err(crate::ops::bad(format!("settings file {} does not exist", path.display()))),
            None => Self::builtin_headless(),
        };
        s.file = Some(path.to_path_buf());
        let invalid: Vec<&Problem> = s.problems.iter().filter(|p| p.invalid).collect();
        if !invalid.is_empty() {
            let list = invalid.iter().map(|p| p.message.as_str()).collect::<Vec<_>>().join("; ");
            return Err(crate::ops::bad(format!("settings file {}: {list}", path.display())));
        }
        s.select(path, profile)?;
        Ok(s)
    }

    // ---- what was loaded ----

    pub fn reader(&self) -> Reader {
        self.reader
    }

    /// `builtin` (no file was read), `profile` (a profile is selected) or `shared`.
    pub fn mode(&self) -> &'static str {
        if self.profile.is_some() {
            "profile"
        } else if self.file.is_some() {
            "shared"
        } else {
            "builtin"
        }
    }

    /// The file that was read (it may not exist yet).
    pub fn file(&self) -> Option<&Path> {
        self.file.as_deref()
    }

    /// SHA-256 of the file as it was read (`None`: no file, or it did not exist).
    pub fn sha256(&self) -> Option<&str> {
        self.sha256.as_deref()
    }

    /// The profile selected for this run.
    pub fn profile_name(&self) -> Option<&str> {
        self.profile.as_deref()
    }

    /// What in the file was not taken as written: one entry per key, to be shown once.
    pub fn problems(&self) -> &[Problem] {
        &self.problems
    }

    /// Nothing but built-in defaults: no saved value, no profile, no session value.
    /// Filling an op's arguments from such settings is a no-op.
    pub fn is_plain(&self) -> bool {
        self.session.is_empty() && self.profile.is_none() && self.saved.is_empty()
    }

    // ---- the chain ----

    fn from_profile(&self, d: &Def) -> Option<(Value, Source)> {
        let name = self.profile.as_ref()?;
        if self.reader == Reader::Headless && !d.headless() {
            return None;
        }
        self.profiles.get(name)?.values.get(d.key).map(|v| (v.clone(), Source::Profile(name.clone())))
    }

    fn from_saved(&self, d: &Def) -> Option<(Value, Source)> {
        let extends_shared = self.profile.as_ref().and_then(|n| self.profiles.get(n)).map(|p| p.extends == Extends::Shared).unwrap_or(true);
        let visible = match (self.reader, d.scope) {
            // the app's own settings are not part of what a profile replaces
            (Reader::App, Scope::App) => true,
            (Reader::App, _) => extends_shared,
            // the TUI's own saved `profile` values are not passed on
            (Reader::Headless, Scope::Shared) => extends_shared,
            (Reader::Headless, _) => false,
        };
        if !visible {
            return None;
        }
        self.saved.get(d.key).map(|v| (v.clone(), Source::Saved))
    }

    /// The value a profile or the file sets for a key, for this reader: the two links
    /// below the environment. `None` when neither sets it.
    pub fn from_file(&self, key: &str) -> Option<(Value, Source)> {
        let d = def(key)?;
        self.from_profile(d).or_else(|| self.from_saved(d))
    }

    /// The value the session, a profile or the file sets for a key, for this reader:
    /// what [`Settings::fill`] goes by. A setting nobody set fills nothing, so an op keeps
    /// its own default. `None` when nothing sets it.
    pub fn explicit(&self, key: &str) -> Option<(Value, Source)> {
        let d = def(key)?;
        if self.reader == Reader::Headless && !d.headless() {
            return None;
        }
        self.session.get(key).map(|v| (v.clone(), Source::Session)).or_else(|| self.from_file(key))
    }

    /// The value in force and where it comes from: command line, session, environment,
    /// profile, saved, built in. A key that is not a setting is `null`, built in.
    pub fn lookup(&self, key: &str) -> (Value, Source) {
        let Some(d) = def(key) else { return (Value::Null, Source::BuiltIn) };
        if self.reader == Reader::Headless && !d.headless() {
            return (d.default_value(), Source::BuiltIn);
        }
        if key == key::PROFILE {
            return (self.profile.as_ref().map(|p| json!(p)).unwrap_or(Value::Null), if self.profile.is_some() { self.profile_source.clone() } else { Source::BuiltIn });
        }
        if let Some((v, Source::CommandLine)) = self.outranks.get(key) {
            return (v.clone(), Source::CommandLine);
        }
        if let Some(v) = self.session.get(key) {
            return (v.clone(), Source::Session);
        }
        if let Some((v, s)) = self.outranks.get(key) {
            return (v.clone(), s.clone());
        }
        self.from_file(key).unwrap_or_else(|| (d.default_value(), Source::BuiltIn))
    }

    /// The value in force.
    pub fn get(&self, key: &str) -> Value {
        self.lookup(key).0
    }

    pub fn source(&self, key: &str) -> Source {
        self.lookup(key).1
    }

    pub fn bool(&self, key: &str) -> bool {
        self.get(key).as_bool().unwrap_or(false)
    }

    pub fn f64(&self, key: &str) -> f64 {
        self.get(key).as_f64().unwrap_or(0.0)
    }

    /// A whole number; `None` when the value is one of the setting's words (`auto`, `off`).
    pub fn i64(&self, key: &str) -> Option<i64> {
        whole(&self.get(key))
    }

    /// The value as text when it is a string (a choice, a word, a path, free text).
    pub fn text(&self, key: &str) -> Option<String> {
        self.get(key).as_str().map(str::to_string)
    }

    /// A directory setting as a path (`~/` expanded); `None` for the default place or a word.
    pub fn path(&self, key: &str) -> Option<PathBuf> {
        let d = def(key)?;
        let v = self.get(key);
        let s = v.as_str()?;
        match d.kind {
            Kind::Dir { words, .. } if words.iter().any(|w| w.value == s) => None,
            _ => Some(crate::registry::expand_home(s)),
        }
    }

    /// One row: the value in force, where it comes from, and the file's own value when
    /// something outranks it.
    pub fn row(&self, key: &str) -> Option<Row> {
        let d = def(key)?;
        let (value, source) = self.lookup(key);
        let read = self.reader == Reader::App || d.headless();
        let own = if key == key::PROFILE { self.tui.get("profile").filter(|v| v.is_string()).cloned() } else { self.saved.get(key).cloned() };
        let saved = if source == Source::Saved || !read { None } else { own };
        Some(Row { def: d, value, source, saved, read })
    }

    /// Every row, in the order of [`DEFS`].
    pub fn rows(&self) -> Vec<Row> {
        DEFS.iter().filter_map(|d| self.row(d.key)).collect()
    }

    // ---- typed views ----

    pub fn sampling(&self) -> Sampling {
        Sampling {
            temperature: self.f64(key::TEMPERATURE) as f32,
            top_p: self.f64(key::TOP_P) as f32,
            max_tokens: self.i64(key::MAX_TOKENS).unwrap_or(128).max(1) as usize,
            seed: self.i64(key::SEED).unwrap_or(42).max(0) as u64,
            seed_random: self.bool(key::SEED_RANDOM),
            n64: self.text(key::PRECISION).map(|p| p != "fp32").unwrap_or(true),
            top_k: self.i64(key::TOP_K).map(|k| k.max(1) as usize),
        }
    }

    /// What a new conversation starts with, as the `config` object the chat ops take
    /// (`ops::chat_ops::apply_config`). A context cap left at the model's own is left out.
    pub fn chat_config(&self) -> Value {
        let mut o = Map::new();
        for d in DEFS {
            if let Fill::Config(field) = d.fill {
                if let Some(v) = config_value(&self.get(d.key)) {
                    o.insert(field.to_string(), v);
                }
            }
        }
        Value::Object(o)
    }

    pub fn threads_default(&self) -> Threads {
        match self.get(key::THREADS) {
            Value::String(s) if s == "all" => Threads::All,
            v => whole(&v).map(|n| Threads::N(n.max(1) as usize)).unwrap_or(Threads::Auto),
        }
    }

    /// The models root a profile or the file names, for [`crate::registry::resolve_root_from`].
    pub fn models_root(&self) -> Option<String> {
        self.from_file(key::MODELS_ROOT).and_then(|(v, _)| v.as_str().map(str::to_string))
    }

    /// What the settings hand the memory governor: the policy, the headroom and the safety
    /// factor a profile or the file sets. They sit below the environment and above the
    /// built-in default (`resources::Governor::apply_settings`).
    pub fn governor_layer(&self) -> resources::SettingsLayer {
        let scope = |s: &Source| if matches!(s, Source::Profile(_)) { resources::Scope::Profile } else { resources::Scope::Settings };
        resources::SettingsLayer {
            policy: self.from_file(key::MEM_POLICY).and_then(|(v, s)| Some((Policy::parse(v.as_str()?)?, scope(&s)))),
            headroom_mb: self.from_file(key::MEM_HEADROOM_MB).and_then(|(v, _)| whole(&v)).map(|n| n.max(0) as u64),
            safety: self.from_file(key::MEM_SAFETY).and_then(|(v, _)| v.as_f64()),
        }
    }

    // ---- outside the file ----

    /// Records a value that is in force from outside the file: `--root`, an environment
    /// variable. It is shown as what is in force; it is never saved and never fills an
    /// argument.
    pub fn outrank(&mut self, key: &str, value: Value, source: Source) {
        if def(key).is_some() {
            self.outranks.insert(key.to_string(), (value, source));
        }
    }

    /// Records the environment variables of [`Def::env`] that are set and readable, so a
    /// row says `environment`. `env` is the lookup (`|name| std::env::var(name).ok()` in
    /// the binary; a test passes its own). A value that does not parse is not in force
    /// and is not recorded, as the governor ignores it too.
    pub fn capture_env(&mut self, env: &dyn Fn(&str) -> Option<String>) {
        let get = |name: &str| env(name).map(|v| v.trim().to_string()).filter(|v| !v.is_empty());
        let mut put = |key: &str, v: Option<Value>| {
            if let Some(v) = v {
                // the command line outranks the environment
                if !matches!(self.outranks.get(key), Some((_, Source::CommandLine))) {
                    self.outranks.insert(key.to_string(), (v, Source::Environment));
                }
            }
        };
        put(key::MEM_POLICY, get(resources::ENV_GUARD).and_then(|v| Policy::parse(&v)).map(|p| json!(p.label())));
        put(key::MEM_HEADROOM_MB, get(resources::ENV_HEADROOM_MB).and_then(|v| v.parse::<u64>().ok()).map(|n| json!(n)));
        put(key::MEM_SAFETY, get(resources::ENV_SAFETY).and_then(|v| v.parse::<f64>().ok()).filter(|f| f.is_finite() && *f > 0.0).map(|f| json!(f)));
        put(key::ARENA_LIMIT_MB, get("TACHIBANA_MEM_LIMIT_MB").and_then(|v| v.parse::<u64>().ok()).map(|n| json!(n)));
        put(key::MODELS_ROOT, get("LAIN_MODELS_ROOT").map(|v| json!(v)));
        put(key::MOUSE, get("TACHIBANA_MOUSE").map(|v| json!(v != "0")));
        put(key::DEPTH, get("NO_COLOR").map(|_| json!("none")));
    }

    // ---- changing values ----

    /// Sets the saved value of a key (the Settings tab). Only a value that differs from
    /// the built-in default is stored. A session value of the same key is dropped, so the
    /// change is in force at once. Nothing is written: call [`Settings::save`].
    pub fn set(&mut self, key: &str, value: Value) -> std::result::Result<(), String> {
        let d = def(key).ok_or_else(|| format!("{key} is not a setting"))?;
        let v = d.check(&value)?;
        if key == key::PROFILE {
            return self.set_tui_profile(v.as_str());
        }
        self.session.remove(key);
        let changed = self.kept.remove(key).is_some()
            | if v == d.default_value() {
                self.saved.remove(key).is_some()
            } else {
                self.saved.insert(key.to_string(), v.clone()) != Some(v)
            };
        if changed {
            self.dirty_values.insert(key.to_string());
        }
        Ok(())
    }

    /// Puts a key back to its built-in default (`Del` in the Settings tab).
    pub fn reset(&mut self, key: &str) -> std::result::Result<(), String> {
        let d = def(key).ok_or_else(|| format!("{key} is not a setting"))?;
        self.set(key, d.default_value())
    }

    /// Sets a value for this session only (a control in a view, `settings_set`). Never saved.
    pub fn set_session(&mut self, key: &str, value: Value) -> std::result::Result<(), String> {
        let d = def(key).ok_or_else(|| format!("{key} is not a setting"))?;
        let v = d.check(&value)?;
        self.session.insert(key.to_string(), v);
        Ok(())
    }

    /// Drops the session value of a key; returns whether there was one.
    pub fn clear_session(&mut self, key: &str) -> bool {
        self.session.remove(key).is_some()
    }

    pub fn session_values(&self) -> &BTreeMap<String, Value> {
        &self.session
    }

    /// "Save these as my defaults": copies the session values of `keys` into the saved
    /// values and drops them from the session. Returns how many were copied. Nothing is
    /// written: call [`Settings::save`].
    pub fn keep_session(&mut self, keys: &[&str]) -> usize {
        let mut n = 0;
        for k in keys {
            if let Some(v) = self.session.get(*k).cloned() {
                if self.set(k, v).is_ok() {
                    n += 1;
                }
            }
        }
        n
    }

    /// The saved value of a key as the file holds it (`None`: not stored, so the default).
    pub fn saved_value(&self, key: &str) -> Option<&Value> {
        self.saved.get(key)
    }

    // ---- profiles ----

    pub fn profile_names(&self) -> Vec<String> {
        self.profiles.keys().cloned().collect()
    }

    pub fn profile(&self, name: &str) -> Option<&Profile> {
        self.profiles.get(name)
    }

    pub fn profile_create(&mut self, name: &str, extends: Extends) -> std::result::Result<(), String> {
        if !valid_profile_name(name) {
            return Err(format!("{name:?} cannot be a profile name"));
        }
        if self.profiles.contains_key(name) || self.kept_profiles.contains_key(name) {
            return Err(format!("there is a profile {name:?} already"));
        }
        self.profiles.insert(name.to_string(), Profile { extends, values: BTreeMap::new(), kept: Map::new() });
        self.dirty_profiles.insert(name.to_string());
        Ok(())
    }

    pub fn profile_copy(&mut self, from: &str, to: &str) -> std::result::Result<(), String> {
        let src = self.profiles.get(from).cloned().ok_or_else(|| format!("no profile {from:?}"))?;
        // (`profile_create` checks the name and marks the new profile as changed)
        self.profile_create(to, src.extends)?;
        self.profiles.insert(to.to_string(), src);
        Ok(())
    }

    pub fn profile_rename(&mut self, from: &str, to: &str) -> std::result::Result<(), String> {
        self.profile_copy(from, to)?;
        self.profiles.remove(from);
        self.dirty_profiles.insert(from.to_string());
        if self.profile.as_deref() == Some(from) {
            self.profile = Some(to.to_string());
        }
        if self.tui.get("profile").and_then(|v| v.as_str()) == Some(from) {
            self.tui.insert("profile".into(), json!(to));
            self.dirty_tui.insert("profile".into());
        }
        Ok(())
    }

    /// Deletes a profile; one that is in use is no longer used.
    pub fn profile_delete(&mut self, name: &str) -> std::result::Result<(), String> {
        self.profiles.remove(name).ok_or_else(|| format!("no profile {name:?}"))?;
        self.dirty_profiles.insert(name.to_string());
        if self.profile.as_deref() == Some(name) {
            self.profile = None;
            self.profile_source = Source::BuiltIn;
        }
        if self.tui.get("profile").and_then(|v| v.as_str()) == Some(name) {
            self.tui.insert("profile".into(), Value::Null);
            self.dirty_tui.insert("profile".into());
        }
        Ok(())
    }

    /// Sets a value in a profile. It is kept as given, also when it equals the default.
    pub fn profile_set(&mut self, name: &str, key: &str, value: Value) -> std::result::Result<(), String> {
        let d = def(key).ok_or_else(|| format!("{key} is not a setting"))?;
        if key == key::PROFILE {
            return Err(format!("{key} is not something a profile sets"));
        }
        let v = d.check(&value)?;
        let p = self.profiles.get_mut(name).ok_or_else(|| format!("no profile {name:?}"))?;
        p.kept.remove(key);
        p.values.insert(key.to_string(), v);
        self.dirty_profiles.insert(name.to_string());
        Ok(())
    }

    /// Removes a value from a profile; returns whether it was set.
    pub fn profile_unset(&mut self, name: &str, key: &str) -> std::result::Result<bool, String> {
        let p = self.profiles.get_mut(name).ok_or_else(|| format!("no profile {name:?}"))?;
        let was = p.values.remove(key).is_some();
        if was {
            self.dirty_profiles.insert(name.to_string());
        }
        Ok(was)
    }

    pub fn profile_set_extends(&mut self, name: &str, extends: Extends) -> std::result::Result<(), String> {
        self.profiles.get_mut(name).ok_or_else(|| format!("no profile {name:?}"))?.extends = extends;
        self.dirty_profiles.insert(name.to_string());
        Ok(())
    }

    /// Selects a profile for this run (`None`: none). The choice is not stored; the row
    /// then says `session`.
    pub fn use_profile(&mut self, name: Option<&str>) -> std::result::Result<(), String> {
        if let Some(n) = name {
            if !self.profiles.contains_key(n) {
                return Err(format!("no profile {n:?}"));
            }
        }
        self.profile = name.map(str::to_string);
        self.profile_source = Source::Session;
        Ok(())
    }

    /// Selects a profile and stores the choice as the profile this app uses.
    pub fn set_tui_profile(&mut self, name: Option<&str>) -> std::result::Result<(), String> {
        self.use_profile(name)?;
        self.profile_source = Source::Saved;
        let stored = name.map(|n| json!(n)).unwrap_or(Value::Null);
        if self.tui.insert("profile".into(), stored.clone()) != Some(stored) {
            self.dirty_tui.insert("profile".into());
        }
        Ok(())
    }

    /// Something the app remembers between runs (`last_view`, the last arena slots, the
    /// last directory browsed): a member of the file's `tui` object.
    pub fn state(&self, name: &str) -> Option<&Value> {
        self.tui.get(name)
    }

    /// Remembers something between runs: it is written by the next save.
    pub fn set_state(&mut self, name: &str, value: Value) {
        if name == "profile" {
            return;
        }
        let held = self.held_tui.remove(name);
        if (self.tui.insert(name.to_string(), value.clone()) != Some(value)) | held {
            self.dirty_tui.insert(name.to_string());
        }
    }

    /// Holds something for this run only: read back by [`Settings::state`], and not
    /// written by a save unless [`Settings::set_state`] sets it later. (What the file
    /// holds under that name stays as it is.)
    pub fn hold_state(&mut self, name: &str, value: Value) {
        if name == "profile" {
            return;
        }
        if self.dirty_tui.contains(name) {
            // a change that is waiting to be saved is not taken back
            return self.set_state(name, value);
        }
        if self.tui.get(name) != Some(&value) {
            self.tui.insert(name.to_string(), value);
            self.held_tui.insert(name.to_string());
        }
    }

    /// Everything the app remembers (the file's `tui` object without the profile).
    pub fn states(&self) -> Map<String, Value> {
        self.tui.iter().filter(|(k, _)| k.as_str() != "profile").map(|(k, v)| (k.clone(), v.clone())).collect()
    }

    /// Whether this run changed anything a save would write.
    pub fn is_dirty(&self) -> bool {
        !(self.dirty_values.is_empty() && self.dirty_profiles.is_empty() && self.dirty_tui.is_empty())
    }

    /// What a new profile is made of ("from the values in force"): the shared and profile
    /// settings as they are set now by the session, the profile in use or the file. Not
    /// what the environment or the command line holds (a profile would carry one
    /// machine's `--root` to the next), not a value nobody set, and not the app's own
    /// settings (theme, mouse, the app's directories), which no profile replaces.
    pub fn snapshot(&self) -> Vec<(&'static str, Value)> {
        DEFS.iter()
            .filter(|d| d.scope != Scope::App && d.key != key::PROFILE)
            .filter_map(|d| self.explicit(d.key).map(|(v, src)| (d, v, src)))
            .filter(|(d, v, src)| matches!(src, Source::Profile(_)) || *v != d.default_value())
            .map(|(d, v, _)| (d.key, v))
            .collect()
    }

    /// The directory in force for one of the app's own directory settings whose default
    /// place is under the models root: the reports directory (`<root>/reports`) and the
    /// flag ledger directory (`<root>/flags`). A front end sends it as the explicit
    /// `out_dir` or `ledger` of a call, so that the call is the one any caller would make.
    /// `None` for another key, and for a reader that does not read these settings (a
    /// headless run never has a default place to write).
    pub fn effective_dir(&self, key: &str, root: &Path) -> Option<PathBuf> {
        if self.reader != Reader::App {
            return None;
        }
        let place = match key {
            key::REPORTS => "reports",
            key::FLAGS => "flags",
            _ => return None,
        };
        Some(self.path(key).unwrap_or_else(|| root.join(place)))
    }

    // ---- writing ----

    /// The file as it would be written: `schema`, `values` (only what differs from the
    /// built-in defaults, plus what was kept unread), `profiles`, `tui`, and any other
    /// member the file had.
    pub fn to_file_json(&self) -> Value {
        let mut values = self.kept.clone();
        for (k, v) in &self.saved {
            values.insert(k.clone(), v.clone());
        }
        let mut profiles = self.kept_profiles.clone();
        for (name, p) in &self.profiles {
            let mut pv = p.kept.clone();
            for (k, v) in &p.values {
                pv.insert(k.clone(), v.clone());
            }
            profiles.insert(name.clone(), json!({"extends": p.extends.id(), "values": pv}));
        }
        let mut root = self.extra.clone();
        root.insert("schema".into(), json!(SCHEMA));
        root.insert("values".into(), Value::Object(values));
        root.insert("profiles".into(), Value::Object(profiles));
        root.insert("tui".into(), Value::Object(self.tui.clone()));
        Value::Object(root)
    }

    fn file_bytes(&self) -> Vec<u8> {
        let mut text = serde_json::to_string_pretty(&self.to_file_json()).unwrap_or_else(|_| "{}".into());
        text.push('\n');
        text.into_bytes()
    }

    /// Saves to the save target: what this run changed since it last read or wrote the
    /// file is laid over the file as it is now ([`Settings::save_into`]), through a
    /// temporary file beside it and a rename. Without a target nothing is written and the
    /// answer is `Saved::NoTarget`.
    pub fn save(&mut self) -> Result<Saved> {
        let Some(path) = self.save_to.clone() else { return Ok(Saved::NoTarget) };
        self.save_into(&path)?;
        Ok(Saved::Written(path))
    }

    /// Saves into the settings file at `path` and returns the SHA-256 of what was written.
    /// The file is read again first, and only what this run changed is laid over it: the
    /// keys of `values` it set or reset, the profiles it made, changed or deleted (each
    /// as a whole), the members of `tui` it set. Everything else in the file stays as
    /// whoever wrote it last left it, so two writers do not undo each other. A file that
    /// does not exist is made; one that can no longer be read as a settings file is an
    /// error and is left as it is. The save target is not changed.
    pub fn save_into(&mut self, path: &Path) -> Result<String> {
        let mut disk = match Self::read(path, self.reader) {
            Ok(Some(disk)) => disk,
            Ok(None) => Self { reader: self.reader, ..Self::builtin() },
            Err(e) => return Err(anyhow::anyhow!("not saved: {e:#}")),
        };
        for k in &self.dirty_values {
            disk.kept.remove(k);
            match self.saved.get(k) {
                Some(v) => disk.saved.insert(k.clone(), v.clone()),
                None => disk.saved.remove(k),
            };
        }
        for name in &self.dirty_profiles {
            match self.profiles.get(name) {
                Some(p) => {
                    disk.kept_profiles.remove(name);
                    disk.profiles.insert(name.clone(), p.clone());
                }
                None => {
                    disk.profiles.remove(name);
                }
            }
        }
        for member in &self.dirty_tui {
            match self.tui.get(member) {
                Some(v) => disk.tui.insert(member.clone(), v.clone()),
                None => disk.tui.remove(member),
            };
        }
        let bytes = disk.file_bytes();
        write_atomic(path, &bytes)?;
        self.dirty_values.clear();
        self.dirty_profiles.clear();
        self.dirty_tui.clear();
        let sha = crate::hash::sha256_hex(&bytes);
        self.sha256 = Some(sha.clone());
        self.file = Some(path.to_path_buf());
        Ok(sha)
    }

    /// Writes the file to an explicit path (atomically) and returns its SHA-256. The save
    /// target is not changed.
    pub fn save_as(&self, path: &Path) -> Result<String> {
        let bytes = self.file_bytes();
        write_atomic(path, &bytes)?;
        Ok(crate::hash::sha256_hex(&bytes))
    }

    // ---- operations ----

    /// Supplies values for the arguments of `op` that the caller left out, and returns
    /// what it supplied. Only a value the session, the selected profile or the file sets
    /// is supplied; an argument the caller sent is never touched, nor is anything inside
    /// `spec`, `sides` or `models`, nor an argument the op's schema does not declare at the
    /// top level, nor an op that addresses an existing session ([`SESSION_ARGS`]). With
    /// built-in settings this does nothing.
    pub fn fill(&self, op: &OpDef, args: &mut Value) -> Applied {
        self.fill_on(op, args, &|| std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1))
    }

    /// As [`Settings::fill`], with the number of cores `threads.default: all` stands for
    /// (asked only when it is needed).
    pub fn fill_on(&self, op: &OpDef, args: &mut Value, cores: &dyn Fn() -> usize) -> Applied {
        let mut applied = Applied::default();
        if self.is_plain() {
            return applied;
        }
        let Some(obj) = args.as_object_mut() else { return applied };
        let schema = (op.schema)();
        let empty = Map::new();
        let props = schema.get("properties").and_then(|p| p.as_object()).unwrap_or(&empty);
        if SESSION_ARGS.iter().any(|n| props.contains_key(*n)) {
            return applied;
        }
        let absent = |obj: &Map<String, Value>, name: &str| obj.get(name).map(|v| v.is_null()).unwrap_or(true);
        let declares = |object: &str, field: &str| props.get(object).and_then(|o| o.get("properties")).map(|p| p.get(field).is_some()).unwrap_or(false);
        let mut variant = Map::new();
        let mut variant_session = Vec::new();
        for d in DEFS {
            match d.fill {
                Fill::None => {}
                Fill::Arg(names) => {
                    let Some(name) = names.iter().find(|n| props.contains_key(**n)) else { continue };
                    let Some((v, src)) = self.explicit(d.key) else { continue };
                    if !absent(obj, name) {
                        continue;
                    }
                    let v = if d.key == key::THREADS {
                        match v.as_str() {
                            Some("all") => json!(cores().max(1)),
                            // auto is the op's own default
                            Some(_) => continue,
                            None => v,
                        }
                    } else {
                        v
                    };
                    obj.insert(name.to_string(), v.clone());
                    applied.note(name, v, &src);
                }
                Fill::Variant(part) => {
                    if !declares("variant", part) {
                        continue;
                    }
                    let Some((v, src)) = self.explicit(d.key) else { continue };
                    let v = match (part, v.as_str()) {
                        ("quant", Some(p)) => json!(if p == "fp32" { "fp32" } else { "n64" }),
                        // native is the model's own: nothing to say
                        (_, Some(_)) => continue,
                        _ => v,
                    };
                    variant.insert(part.to_string(), v);
                    if src == Source::Session {
                        variant_session.push(part);
                    }
                }
                Fill::Config(field) => {
                    if !CONFIG_OPS.contains(&op.name) || !declares("config", field) {
                        continue;
                    }
                    let Some((v, src)) = self.explicit(d.key) else { continue };
                    let Some(v) = config_value(&v) else { continue };
                    if absent(obj, "config") {
                        obj.insert("config".into(), json!({}));
                    }
                    let Some(config) = obj.get_mut("config").and_then(|c| c.as_object_mut()) else { continue };
                    if config.get(field).map(|x| x.is_null()).unwrap_or(true) {
                        config.insert(field.to_string(), v.clone());
                        applied.note_in("config", field, v, &src);
                    }
                }
                Fill::Seed => {
                    if !props.contains_key("seed") || !absent(obj, "seed") {
                        continue;
                    }
                    // only a switch that somebody set to off fixes the seed; left alone, a
                    // seed left out is drawn at random and returned, as without settings
                    let switch = if CHAT_OPS.contains(&op.name) { key::CHAT_SEED_RANDOM } else { key::SEED_RANDOM };
                    let Some((Value::Bool(false), switch_src)) = self.explicit(switch) else { continue };
                    let (seed, seed_src) = self.explicit(d.key).unwrap_or_else(|| (d.default_value(), Source::BuiltIn));
                    obj.insert("seed".into(), seed.clone());
                    let src = if switch_src == Source::Session || seed_src == Source::Session { Source::Session } else { switch_src };
                    applied.note("seed", seed, &src);
                }
            }
        }
        // the variant as a whole, and only when the caller named no variant and no sides
        if !variant.is_empty() && ["variant", "models", "sides"].iter().all(|n| absent(obj, n)) {
            obj.insert("variant".into(), Value::Object(variant.clone()));
            for (part, v) in variant {
                let src = if variant_session.contains(&part.as_str()) { Source::Session } else { Source::Saved };
                applied.note_in("variant", &part, v, &src);
            }
        }
        applied
    }

    /// The `settings` block of a result that settings touched: the mode, the profile, the
    /// file and its SHA-256, and what was applied. `None` when nothing was.
    pub fn block(&self, applied: &Applied) -> Option<Value> {
        if applied.is_empty() {
            return None;
        }
        let mut o = json!({
            "mode": self.mode(),
            "profile": self.profile,
            "file": self.file.as_ref().map(|p| p.display().to_string()),
            "sha256": self.sha256,
            "applied": applied.values,
        });
        if !applied.session.is_empty() {
            o["session"] = json!(applied.session);
        }
        Some(o)
    }
}

/// A Chat-group value as the chat ops' `config` takes it; `None` for "the model's own".
fn config_value(v: &Value) -> Option<Value> {
    match v.as_str() {
        Some("model") => None,
        _ => Some(v.clone()),
    }
}

// ---- the file's place ------------------------------------------------------------------------

/// The user's settings file: `$XDG_CONFIG_HOME/tachibana/settings.json`, else
/// `$HOME/.config/tachibana/settings.json` (also on macOS), else
/// `%APPDATA%\tachibana\settings.json`. A path only: nothing is read. `None` when none of
/// the three variables is set.
pub fn user_path() -> Option<PathBuf> {
    user_path_from(&|name| std::env::var(name).ok())
}

/// As [`user_path`], from a lookup (tests pass their own).
pub fn user_path_from(env: &dyn Fn(&str) -> Option<String>) -> Option<PathBuf> {
    let get = |name: &str| env(name).filter(|v| !v.trim().is_empty());
    // a relative XDG_CONFIG_HOME is invalid by its own specification and is ignored
    if let Some(dir) = get("XDG_CONFIG_HOME").map(PathBuf::from).filter(|p| p.is_absolute()) {
        return Some(dir.join(DIR_NAME).join(FILE_NAME));
    }
    if let Some(home) = get("HOME") {
        return Some(Path::new(&home).join(".config").join(DIR_NAME).join(FILE_NAME));
    }
    get("APPDATA").map(|dir| Path::new(&dir).join(DIR_NAME).join(FILE_NAME))
}

/// Whether two paths name the same file, existing or not. Each path is walked from the
/// root: what exists is resolved (links followed), what does not exist yet is taken as
/// written, and `.` and `..` are applied on the way. The comparison ignores letter case,
/// so on a file system that folds case a different spelling is still the same file (and
/// on one that does not, two files that differ only in case count as one: the safe side
/// for a file that must not be written).
pub fn same_file(a: &Path, b: &Path) -> bool {
    fn resolved(p: &Path) -> String {
        use std::path::Component;
        let abs = if p.is_absolute() { p.to_path_buf() } else { std::env::current_dir().map(|d| d.join(p)).unwrap_or_else(|_| p.to_path_buf()) };
        let mut cur = PathBuf::new();
        let mut exists = true;
        for part in abs.components() {
            match part {
                Component::CurDir => {}
                Component::ParentDir => {
                    cur.pop();
                }
                Component::Normal(name) => {
                    cur.push(name);
                    if exists {
                        match std::fs::canonicalize(&cur) {
                            Ok(real) => cur = real,
                            Err(_) => exists = false,
                        }
                    }
                }
                other => cur.push(other.as_os_str()),
            }
        }
        cur.to_string_lossy().to_lowercase()
    }
    resolved(a) == resolved(b)
}

static TMP_COUNTER: AtomicU64 = AtomicU64::new(0);

/// Writes a file through a temporary file in the same directory and a rename, so a reader
/// sees the old file or the new one, never half of one.
fn write_atomic(path: &Path, bytes: &[u8]) -> Result<()> {
    use std::io::Write;
    let dir = path.parent().filter(|d| !d.as_os_str().is_empty()).map(Path::to_path_buf).unwrap_or_else(|| PathBuf::from("."));
    std::fs::create_dir_all(&dir).with_context(|| format!("creating {}", dir.display()))?;
    let name = path.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_else(|| FILE_NAME.into());
    let tmp = dir.join(format!(".{name}.{}.{}.tmp", std::process::id(), TMP_COUNTER.fetch_add(1, Ordering::Relaxed)));
    let written = (|| -> std::io::Result<()> {
        let mut f = std::fs::File::create(&tmp)?;
        f.write_all(bytes)?;
        f.sync_all()?;
        drop(f);
        std::fs::rename(&tmp, path)
    })();
    if let Err(e) = written {
        let _ = std::fs::remove_file(&tmp);
        return Err(anyhow::Error::new(e).context(format!("writing {}", path.display())));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn temp(tag: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!("tachibana-settings-unit-{tag}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        d
    }

    #[test]
    fn the_table_is_consistent() {
        assert_eq!(DEFS.len(), 49, "49 keys; with the profiles themselves that is the 50 settings of the tab");
        for (i, d) in DEFS.iter().enumerate() {
            assert!(DEFS[..i].iter().all(|o| o.key != d.key), "{} is defined twice", d.key);
            assert_eq!(d.check(&d.default_value()).as_ref(), Ok(&d.default_value()), "{}: the default is a valid value", d.key);
            assert!(!d.name.is_empty() && d.tip.ends_with('.'), "{}", d.key);
            assert!(GROUPS.contains(&d.group));
            // stepping stays inside the range, both ways, from the default
            let mut v = d.default_value();
            for dir in [1, 1, 1, -1, -1, -1, -1, -1, 1] {
                v = d.step(&v, dir);
                assert_eq!(d.check(&v).as_ref(), Ok(&v), "{}: step gave {v}", d.key);
            }
            // what is shown can be typed back
            if !matches!(d.kind, Kind::Dir { .. } | Kind::Paths | Kind::Text) {
                assert_eq!(d.parse(&d.show(&d.default_value())).as_ref(), Ok(&d.default_value()), "{}: {:?}", d.key, d.show(&d.default_value()));
            }
            assert_eq!(d.to_json()["key"], d.key);
        }
        // every key constant is in the table, and the groups keep the tab's order
        for k in START_KEYS {
            assert!(def(k).map(|d| d.scope == Scope::Shared).unwrap_or(false), "{k}");
        }
        let order: Vec<Group> = DEFS.iter().map(|d| d.group).fold(Vec::new(), |mut a, g| {
            if a.last() != Some(&g) {
                a.push(g);
            }
            a
        });
        assert_eq!(order, GROUPS);
        assert_eq!(DEFS.iter().filter(|d| d.scope != Scope::App).count(), 25);
    }

    #[test]
    fn values_are_checked_and_stepped() {
        let t = def(key::TEMPERATURE).unwrap();
        assert_eq!(t.check(&json!(0.5)), Ok(json!(0.5)));
        assert!(t.check(&json!(2.5)).unwrap_err().contains("0 to 2"));
        assert!(t.check(&json!("0.5")).is_err());
        assert_eq!(t.step(&json!(0.7), 1), json!(0.8));
        assert_eq!(t.step(&json!(2.0), 1), json!(2.0));
        assert_eq!(t.step(&json!(0.0), -1), json!(0.0));
        let m = def(key::MAX_TOKENS).unwrap();
        assert_eq!((m.step(&json!(128), 1), m.step(&json!(128), -1), m.step(&json!(4096), 1), m.step(&json!(1), -1)), (json!(256), json!(64), json!(4096), json!(1)));
        assert!(m.check(&json!(1.5)).is_err() && m.check(&json!(0)).is_err());
        let p = def(key::PRECISION).unwrap();
        assert_eq!(p.check(&json!("FP32")), Ok(json!("fp32")));
        assert_eq!(p.show(&json!("n64-qat")), "N64-QAT");
        assert_eq!(p.parse("N64-QAT"), Ok(json!("n64-qat")));
        assert_eq!(p.step(&json!("n64-qat"), 1), json!("fp32"));
        let k = def(key::TOP_K).unwrap();
        assert_eq!((k.step(&json!("native"), 1), k.step(&json!(2), 1), k.step(&json!(4), 1), k.step(&json!(2), -1)), (json!(2), json!(4), json!(4), json!("native")));
        assert!(k.check(&json!(3)).is_err());
        let th = def(key::THREADS).unwrap();
        assert_eq!((th.step(&json!("auto"), 1), th.step(&json!("all"), 1), th.step(&json!(1), -1), th.step(&json!("auto"), -1)), (json!("all"), json!(1), json!("all"), json!("auto")));
        assert_eq!(th.show(&json!("all")), "all cores");
        let c = def(key::CHAT_CTX_CAP).unwrap();
        assert_eq!(c.show(&json!("model")), "the model's own");
        assert!(c.check(&json!(63)).is_err() && c.check(&json!(2048)).is_ok());
        let root = def(key::MODELS_ROOT).unwrap();
        assert_eq!((root.parse(""), root.parse(" some/dir ")), (Ok(Value::Null), Ok(json!("some/dir"))));
        let sort = def(key::EVAL_SORT).unwrap();
        assert_eq!((sort.parse("run order"), sort.parse("CE desc")), (Ok(json!("run")), Ok(json!("ce desc"))));
        assert!(sort.check(&json!("ce sideways")).is_err());
        assert_eq!(def(key::EVAL_FILES).unwrap().parse("a.json, b.json"), Ok(json!(["a.json", "b.json"])));
        assert_eq!(def(key::HINTS).unwrap().show(&json!(true)), "on");
    }

    /// The "Theme" setting names every theme of the TUI, in the order its lists show them:
    /// the project's own, the community palettes, then four more of the project's. The
    /// TUI's theme module holds the same names (this crate cannot see it); a test there,
    /// `the_theme_setting_names_every_theme_in_order`, fails when the two differ.
    #[test]
    fn the_theme_setting_names_every_theme() {
        let names = [
            "copland",
            "night",
            "silver",
            "classic",
            "dracula",
            "catppuccin-mocha",
            "catppuccin-latte",
            "solarized-dark",
            "solarized-light",
            "nord",
            "gruvbox-dark",
            "gruvbox-light",
            "tokyo-night",
            "rose-pine",
            "minimal",
            "cyberpunk",
            "ocean",
            "retro",
        ];
        let t = def(key::THEME).unwrap();
        let choices = t.choices();
        assert_eq!(choices.iter().map(|(v, _)| v.as_str().unwrap()).collect::<Vec<_>>(), names);
        assert_eq!(t.default_value(), json!("tokyo-night"));
        for (i, (value, label)) in choices.iter().enumerate() {
            let name = value.as_str().unwrap();
            assert!(choices[..i].iter().all(|(v, l)| v != value && !l.eq_ignore_ascii_case(label)), "{name} is listed twice");
            assert!(name.bytes().all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'-'), "{name}: a stored name is lower-case words joined by hyphens");
            assert!(label.is_ascii() && !label.is_empty(), "{name}: {label:?}");
            // stored as its name whatever the case; shown, and typed back, as its label
            assert_eq!(t.check(&json!(name.to_uppercase())), Ok(value.clone()));
            assert_eq!(t.show(value), *label);
            assert_eq!(t.parse(label), Ok(value.clone()));
            // the arrows walk the list in order and wrap at both ends
            assert_eq!(t.step(value, 1), json!(names[(i + 1) % names.len()]));
            assert_eq!(t.step(value, -1), json!(names[(i + names.len() - 1) % names.len()]));
        }
        assert_eq!((t.show(&json!("catppuccin-mocha")), t.parse("rose pine")), ("Catppuccin Mocha".to_string(), Ok(json!("rose-pine"))));
        assert!(t.check(&json!("monokai")).unwrap_err().contains("one of copland, night, silver, classic, dracula"));
        assert_eq!(t.to_json()["choices"].as_array().map(|a| a.len()), Some(names.len()));
    }

    #[test]
    fn builtin_reads_nothing_and_fills_nothing() {
        let s = Settings::builtin();
        assert!(s.is_plain() && s.file().is_none() && s.save_to.is_none() && s.mode() == "builtin");
        for d in DEFS {
            assert_eq!(s.lookup(d.key), (d.default_value(), Source::BuiltIn), "{}", d.key);
        }
        let op = crate::ops::find_op("generate").unwrap();
        let mut args = json!({"model": "m", "prompt": "p"});
        assert!(s.fill(op, &mut args).is_empty());
        assert_eq!(args, json!({"model": "m", "prompt": "p"}));
        assert_eq!(s.block(&Applied::default()), None);
        assert_eq!(s.governor_layer(), resources::SettingsLayer::default());
    }

    const FILE: &str = r#"{
        "schema": "tachibana/settings/v1",
        "values": {"sampling.temperature": 0.3, "sampling.seed": 7, "display.theme": "night", "memory.policy": "warn",
                   "future.setting": [1, 2], "sampling.top_p": "wide"},
        "profiles": {
            "agent-eval": {"extends": "builtin", "values": {"sampling.temperature": 0.0, "sampling.seed": 42, "sampling.seed_random": false, "threads.default": 4, "display.theme": "silver"}},
            "strict": {"extends": "shared", "values": {"sampling.precision": "n64-qat", "memory.policy": "enforce"}},
            "broken": {"extends": "everything"}
        },
        "tui": {"profile": null, "last_view": "chat"},
        "written_by": "a later version"
    }"#;

    #[test]
    fn a_file_keeps_what_it_cannot_read_and_says_so() {
        let s = Settings::parse(FILE, Reader::App).unwrap();
        assert_eq!(s.get(key::TEMPERATURE), json!(0.3));
        // the bad value is ignored for its key, the unknown key is kept, both are reported
        assert_eq!(s.lookup(key::TOP_P), (json!(0.9), Source::BuiltIn));
        let keys: Vec<(&str, bool)> = s.problems().iter().map(|p| (p.key.as_str(), p.invalid)).collect();
        assert_eq!(keys, [("future.setting", false), ("sampling.top_p", true), ("profiles.broken", true)]);
        assert!(s.problems()[1].message.contains("sampling.top_p must be a number"), "{}", s.problems()[1].message);
        assert_eq!(s.profile_names(), ["agent-eval", "strict"]);
        // a rewrite loses nothing: unknown key, bad value, unreadable profile, extra member, tui state
        let out = s.to_file_json();
        assert_eq!(out["values"]["future.setting"], json!([1, 2]));
        assert_eq!(out["values"]["sampling.top_p"], "wide");
        assert_eq!(out["profiles"]["broken"], json!({"extends": "everything"}));
        assert_eq!(out["written_by"], "a later version");
        assert_eq!(out["tui"]["last_view"], "chat");
        assert_eq!(out["schema"], SCHEMA);
        // a profile keeps a value that equals the default: seed 42 is what it means
        assert_eq!(out["profiles"]["agent-eval"]["values"]["sampling.seed"], 42);
        // and it round-trips
        let again = Settings::parse(&serde_json::to_string(&out).unwrap(), Reader::App).unwrap();
        assert_eq!(again.to_file_json(), out);
    }

    #[test]
    fn a_corrupt_or_foreign_file_is_refused_whole_and_left_alone() {
        let dir = temp("refuse");
        for (name, text, why) in [
            ("garbage.json", "{ not json", "not valid JSON"),
            ("list.json", "[1, 2]", "not a JSON object"),
            ("v2.json", r#"{"schema": "tachibana/settings/v2", "values": {}}"#, "another version"),
            ("none.json", r#"{"values": {"sampling.temperature": 0.1}}"#, "no \"schema\""),
            ("other.json", r#"{"schema": "something/else"}"#, "is not"),
            ("shape.json", r#"{"schema": "tachibana/settings/v1", "values": [1]}"#, "\"values\" is not an object"),
        ] {
            let path = dir.join(name);
            std::fs::write(&path, text).unwrap();
            for err in [Settings::load(&path, None).unwrap_err(), Settings::load_headless(&path, None, true).unwrap_err()] {
                let msg = format!("{err:#}");
                assert!(msg.contains(why) && msg.contains("left as it is"), "{name}: {msg}");
                assert!(crate::ops::is_bad_args(&err), "{name}: a usage error");
            }
            // the front end that must come up gets built-ins, the reason, and no save target
            let mut s = Settings::load_or_refuse(&path, None);
            assert!(s.is_plain() && s.save_to.is_none() && s.problems().len() == 1 && s.problems()[0].message.contains(why), "{name}");
            s.set(key::TEMPERATURE, json!(1.5)).unwrap();
            assert_eq!(s.save().unwrap(), Saved::NoTarget);
            assert_eq!(std::fs::read_to_string(&path).unwrap(), text, "{name} was changed");
        }
        assert_eq!(std::fs::read_dir(&dir).unwrap().count(), 6, "nothing was written beside them");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn saving_is_atomic_goes_only_to_the_target_and_stores_only_what_differs() {
        let dir = temp("save");
        let path = dir.join("nested").join("settings.json");
        // no file yet: built-ins, with the path as the target
        let mut s = Settings::load(&path, None).unwrap();
        assert!(s.is_plain() && s.sha256().is_none() && s.save_to.as_deref() == Some(path.as_path()));
        s.set(key::TEMPERATURE, json!(1.2)).unwrap();
        s.set(key::THEME, json!("night")).unwrap();
        s.set(key::TOP_P, json!(0.9)).unwrap();
        assert!(s.set(key::TEMPERATURE, json!(9)).is_err() && s.set("no.such", json!(1)).is_err());
        s.set_state("last_view", json!("arena"));
        assert_eq!(s.save().unwrap(), Saved::Written(path.clone()));
        let text = std::fs::read_to_string(&path).unwrap();
        let v: Value = serde_json::from_str(&text).unwrap();
        assert_eq!(v["values"], json!({"sampling.temperature": 1.2, "display.theme": "night"}), "the default top-p is not stored");
        assert_eq!(v["tui"]["last_view"], "arena");
        assert_eq!(s.sha256(), Some(crate::hash::sha256_hex(text.as_bytes()).as_str()));
        // no temporary file is left beside it
        let names: Vec<String> = std::fs::read_dir(path.parent().unwrap()).unwrap().map(|e| e.unwrap().file_name().to_string_lossy().into_owned()).collect();
        assert_eq!(names, ["settings.json"]);
        // back to the default: the key leaves the file
        s.reset(key::TEMPERATURE).unwrap();
        s.save().unwrap();
        let v: Value = serde_json::from_str(&std::fs::read_to_string(&path).unwrap()).unwrap();
        assert_eq!(v["values"], json!({"display.theme": "night"}));
        // without a target a save does nothing, and says so
        let mut b = Settings::builtin();
        b.set(key::TEMPERATURE, json!(0.1)).unwrap();
        assert_eq!(b.save().unwrap(), Saved::NoTarget);
        assert!(NOT_SAVED.starts_with("not saved"));
        // an explicit path is another matter
        let other = dir.join("copy.json");
        let sha = b.save_as(&other).unwrap();
        assert_eq!(sha, crate::hash::sha256_hex(&std::fs::read(&other).unwrap()));
        assert!(b.save_to.is_none());
        // a save that cannot land leaves no temporary file and the target untouched
        let blocked = dir.join("copy.json").join("under-a-file.json");
        assert!(b.save_as(&blocked).is_err());
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Two writers of one file: each save reads the file again and lays over it only what
    /// that writer changed, so neither undoes the other; what cannot be read any more is
    /// not written over.
    #[test]
    fn a_save_lays_only_what_changed_over_the_file_as_it_is() {
        let dir = temp("merge");
        let path = dir.join("settings.json");
        std::fs::write(&path, FILE).unwrap();
        let (mut a, mut b) = (Settings::load(&path, None).unwrap(), Settings::load(&path, None).unwrap());
        assert!(!a.is_dirty());
        a.set(key::TEMPERATURE, json!(1.2)).unwrap();
        // (a value the file could not be read for is replaced by the one that is set)
        a.set(key::TOP_P, json!(0.5)).unwrap();
        a.profile_create("mine", Extends::Shared).unwrap();
        a.set_state("last_view", json!("arena"));
        assert!(a.is_dirty());
        assert_eq!(a.save().unwrap(), Saved::Written(path.clone()));
        assert!(!a.is_dirty());
        // b read the file before a wrote it
        b.set(key::THEME, json!("silver")).unwrap();
        b.reset(key::SEED).unwrap();
        b.profile_delete("strict").unwrap();
        b.profile_set("agent-eval", key::SEED, json!(1)).unwrap();
        b.set_tui_profile(Some("agent-eval")).unwrap();
        b.hold_state("browse_dir", json!("held for this run"));
        b.save().unwrap();
        let text = std::fs::read_to_string(&path).unwrap();
        let v: Value = serde_json::from_str(&text).unwrap();
        assert_eq!(v["values"], json!({"sampling.temperature": 1.2, "sampling.top_p": 0.5, "display.theme": "silver", "memory.policy": "warn", "future.setting": [1, 2]}));
        assert_eq!(v["profiles"].as_object().unwrap().keys().collect::<Vec<_>>(), ["agent-eval", "broken", "mine"]);
        assert_eq!((&v["profiles"]["agent-eval"]["values"]["sampling.seed"], &v["profiles"]["mine"], &v["profiles"]["broken"]), (&json!(1), &json!({"extends": "shared", "values": {}}), &json!({"extends": "everything"})));
        assert_eq!((&v["tui"], &v["written_by"]), (&json!({"profile": "agent-eval", "last_view": "arena"}), &json!("a later version")));
        assert_eq!(b.sha256(), Some(crate::hash::sha256_hex(text.as_bytes()).as_str()));
        // b itself does not notice what a saved until it reads the file again
        assert_eq!((b.saved_value(key::TEMPERATURE), b.state("last_view")), (Some(&json!(0.3)), Some(&json!("chat"))));
        // setting a thing to what it is changes nothing; holding a thing is not saving it
        let mut c = Settings::load(&path, None).unwrap();
        c.set(key::THEME, json!("silver")).unwrap();
        c.set_state("last_view", json!("arena"));
        c.set_tui_profile(Some("agent-eval")).unwrap();
        c.hold_state("browse_dir", json!("somewhere"));
        assert!(!c.is_dirty());
        assert_eq!((c.state("browse_dir"), c.states().get("profile")), (Some(&json!("somewhere")), None));
        // ... until it is to be remembered after all, also at the value it is held at
        c.set_state("browse_dir", json!("somewhere"));
        assert!(c.is_dirty());
        // the file has become something else: an error, and it is left alone
        std::fs::write(&path, "{ nope").unwrap();
        let e = format!("{:#}", c.save().unwrap_err());
        assert!(e.starts_with("not saved: ") && e.contains("not valid JSON") && e.contains("left as it is"), "{e}");
        assert_eq!(std::fs::read_to_string(&path).unwrap(), "{ nope");
        assert!(c.is_dirty(), "what was not written is still to be written");
        // the file is gone: it is made again, with what this writer has to say and no more
        std::fs::remove_file(&path).unwrap();
        c.save().unwrap();
        let v: Value = serde_json::from_str(&std::fs::read_to_string(&path).unwrap()).unwrap();
        assert_eq!(v, json!({"schema": SCHEMA, "values": {}, "profiles": {}, "tui": {"browse_dir": "somewhere"}}));
        // an explicit path is still the whole of what this value holds
        let copy = dir.join("copy.json");
        c.save_as(&copy).unwrap();
        let v: Value = serde_json::from_str(&std::fs::read_to_string(&copy).unwrap()).unwrap();
        assert_eq!((&v["values"]["display.theme"], &v["tui"]["last_view"], v["profiles"].as_object().map(|p| p.len())), (&json!("silver"), &json!("arena"), Some(3)));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_profile_is_made_of_what_is_set_and_the_front_end_has_its_own_places() {
        let mut s = Settings::parse(FILE, Reader::App).unwrap();
        // saved shared and profile values that differ from the defaults; not the app's theme
        assert_eq!(s.snapshot(), [(key::TEMPERATURE, json!(0.3)), (key::SEED, json!(7)), (key::MEM_POLICY, json!("warn"))]);
        // the session counts, the environment and the command line do not
        s.set_session(key::MAX_TOKENS, json!(64)).unwrap();
        s.set_session(key::HEAT, json!(true)).unwrap();
        s.outrank(key::MODELS_ROOT, json!("a/root"), Source::CommandLine);
        s.capture_env(&|name| (name == "TACHIBANA_MEM_GUARD").then(|| "off".to_string()));
        assert_eq!(s.snapshot(), [(key::TEMPERATURE, json!(0.3)), (key::MAX_TOKENS, json!(64)), (key::SEED, json!(7)), (key::MEM_POLICY, json!("warn"))]);
        // under a profile: what it sets (also at a default), over what it extends
        s.use_profile(Some("agent-eval")).unwrap();
        assert_eq!(s.snapshot(), [(key::TEMPERATURE, json!(0.0)), (key::MAX_TOKENS, json!(64)), (key::SEED, json!(42)), (key::SEED_RANDOM, json!(false)), (key::THREADS, json!(4))]);
        // the default places of the user's own front end are under the models root
        let root = Path::new("the").join("root");
        assert_eq!((s.effective_dir(key::REPORTS, &root), s.effective_dir(key::FLAGS, &root)), (Some(root.join("reports")), Some(root.join("flags"))));
        s.set(key::FLAGS, json!("my/flags")).unwrap();
        assert_eq!((s.effective_dir(key::FLAGS, &root), s.effective_dir(key::BROWSE, &root), s.effective_dir(key::THEME, &root)), (Some(PathBuf::from("my/flags")), None, None));
        // a headless run has none: every place it writes is given to it
        let h = Settings::parse(FILE, Reader::Headless).unwrap();
        assert_eq!((h.effective_dir(key::REPORTS, &root), h.effective_dir(key::FLAGS, &root)), (None, None));
        // who sets what for a session
        let by = |k: &str| (def(k).unwrap().session_settable_by(false), def(k).unwrap().session_settable_by(true));
        assert_eq!((by(key::TEMPERATURE), by(key::THEME), by(key::ARENA_LIMIT_MB)), ((true, true), (false, true), (false, true)));
        for k in [key::MEM_POLICY, key::MEM_HEADROOM_MB, key::MEM_SAFETY, key::MODELS_ROOT, key::PROFILE] {
            assert_eq!(by(k), (false, false), "{k}");
        }
    }

    #[test]
    fn readers_scopes_and_profiles() {
        // the TUI reads everything
        let app = Settings::parse(FILE, Reader::App).unwrap();
        assert_eq!(app.lookup(key::THEME), (json!("night"), Source::Saved));
        assert_eq!(app.lookup(key::SEED), (json!(7), Source::Saved));
        // a headless run reads the shared values, not the app's and not the TUI's own seed
        let head = Settings::parse(FILE, Reader::Headless).unwrap();
        assert_eq!(head.lookup(key::TEMPERATURE), (json!(0.3), Source::Saved));
        assert_eq!(head.lookup(key::THEME), (json!("tokyo-night"), Source::BuiltIn));
        assert_eq!(head.lookup(key::SEED), (json!(42), Source::BuiltIn));
        let row = head.row(key::THEME).unwrap();
        assert!(!row.read && row.saved.is_none());
        // a profile that extends the built-ins hides the saved shared values
        let mut p = head.clone();
        p.use_profile(Some("agent-eval")).unwrap();
        assert_eq!(p.mode(), "profile");
        assert_eq!(p.lookup(key::TEMPERATURE), (json!(0.0), Source::Profile("agent-eval".into())));
        assert_eq!(p.lookup(key::MEM_POLICY), (json!("enforce"), Source::BuiltIn), "saved warn is not read through a profile that extends builtin");
        assert_eq!(p.lookup(key::THEME).1, Source::BuiltIn, "an app value in a profile is the TUI's");
        assert_eq!(p.row(key::TEMPERATURE).unwrap().saved, Some(json!(0.3)));
        // one that extends shared falls back to them
        let mut q = head.clone();
        q.use_profile(Some("strict")).unwrap();
        assert_eq!(q.lookup(key::MEM_POLICY), (json!("enforce"), Source::Profile("strict".into())));
        assert_eq!(q.lookup(key::TEMPERATURE), (json!(0.3), Source::Saved));
        assert_eq!(q.lookup(key::SEED).1, Source::BuiltIn, "the saved seed is still the TUI's own");
        // in the TUI a profile's app value counts, and its own app settings stay under any profile
        let mut t = app.clone();
        t.use_profile(Some("agent-eval")).unwrap();
        assert_eq!(t.lookup(key::THEME), (json!("silver"), Source::Profile("agent-eval".into())));
        assert_eq!(t.lookup(key::SEED), (json!(42), Source::Profile("agent-eval".into())));
        assert_eq!(t.lookup(key::PROFILE), (json!("agent-eval"), Source::Session));
        t.use_profile(Some("strict")).unwrap();
        assert_eq!(t.lookup(key::THEME), (json!("night"), Source::Saved));
        assert!(t.use_profile(Some("nobody")).is_err() && t.use_profile(Some("broken")).is_err());
    }

    #[test]
    fn profiles_are_created_renamed_copied_and_deleted() {
        let mut s = Settings::builtin();
        s.profile_create("a", Extends::Shared).unwrap();
        assert!(s.profile_create("a", Extends::Builtin).is_err() && s.profile_create("shared", Extends::Builtin).is_err() && s.profile_create(" ", Extends::Builtin).is_err());
        s.profile_set("a", key::SEED, json!(42)).unwrap();
        assert!(s.profile_set("a", key::SEED, json!(-1)).is_err() && s.profile_set("a", key::PROFILE, json!("a")).is_err() && s.profile_set("zz", key::SEED, json!(1)).is_err());
        s.profile_copy("a", "b").unwrap();
        s.profile_set_extends("b", Extends::Builtin).unwrap();
        s.set_tui_profile(Some("a")).unwrap();
        assert_eq!(s.lookup(key::PROFILE), (json!("a"), Source::Saved));
        s.profile_rename("a", "c").unwrap();
        assert_eq!((s.profile_names(), s.profile_name()), (vec!["b".to_string(), "c".to_string()], Some("c")));
        assert_eq!(s.to_file_json()["tui"]["profile"], "c");
        assert_eq!(s.to_file_json()["profiles"]["c"], json!({"extends": "shared", "values": {"sampling.seed": 42}}));
        assert_eq!(s.profile_unset("c", key::SEED), Ok(true));
        s.profile_delete("c").unwrap();
        assert_eq!((s.profile_name(), s.to_file_json()["tui"]["profile"].clone()), (None, Value::Null));
        // set() of the profile row selects and stores it
        s.set(key::PROFILE, json!("b")).unwrap();
        assert_eq!(s.profile_name(), Some("b"));
        s.reset(key::PROFILE).unwrap();
        assert_eq!(s.profile_name(), None);
    }

    #[test]
    fn session_values_outrank_the_file_and_are_never_saved() {
        let mut s = Settings::parse(FILE, Reader::App).unwrap();
        s.set_session(key::TEMPERATURE, json!(1.0)).unwrap();
        assert!(s.set_session(key::TEMPERATURE, json!("hot")).is_err());
        assert_eq!(s.lookup(key::TEMPERATURE), (json!(1.0), Source::Session));
        assert_eq!(s.row(key::TEMPERATURE).unwrap().saved, Some(json!(0.3)));
        assert_eq!(s.to_file_json()["values"]["sampling.temperature"], 0.3);
        // "save these as my defaults"
        s.set_session(key::MAX_TOKENS, json!(64)).unwrap();
        assert_eq!(s.keep_session(&[key::TEMPERATURE, key::MAX_TOKENS, key::TOP_K]), 2);
        assert!(s.session_values().is_empty());
        assert_eq!(s.lookup(key::TEMPERATURE), (json!(1.0), Source::Saved));
        assert_eq!(s.to_file_json()["values"]["sampling.max_tokens"], 64);
        // a change in the Settings tab is in force at once: it drops the session value
        s.set_session(key::TEMPERATURE, json!(0.2)).unwrap();
        s.set(key::TEMPERATURE, json!(0.4)).unwrap();
        assert_eq!(s.lookup(key::TEMPERATURE), (json!(0.4), Source::Saved));
    }

    #[test]
    fn the_environment_is_an_injected_lookup_and_outranks_the_file() {
        let mut s = Settings::parse(FILE, Reader::App).unwrap();
        s.set(key::MOUSE, json!(false)).unwrap();
        s.set(key::DEPTH, json!("256")).unwrap();
        s.set(key::ARENA_LIMIT_MB, json!(4096)).unwrap();
        let env = |name: &str| -> Option<String> {
            match name {
                "TACHIBANA_MEM_GUARD" => Some("off".into()),
                "TACHIBANA_MEM_HEADROOM_MB" => Some("512".into()),
                "TACHIBANA_MEM_SAFETY" => Some("not a number".into()),
                "TACHIBANA_MEM_LIMIT_MB" => Some("900".into()),
                "TACHIBANA_MOUSE" => Some("1".into()),
                "NO_COLOR" => Some("1".into()),
                "LAIN_MODELS_ROOT" => Some("/models/from/env".into()),
                _ => None,
            }
        };
        s.capture_env(&env);
        assert_eq!(s.lookup(key::MEM_POLICY), (json!("off"), Source::Environment));
        assert_eq!(s.row(key::MEM_POLICY).unwrap().saved, Some(json!("warn")));
        assert_eq!(s.lookup(key::MEM_HEADROOM_MB), (json!(512), Source::Environment));
        assert_eq!(s.lookup(key::MEM_SAFETY).1, Source::BuiltIn, "a value that does not parse is not in force");
        assert_eq!(s.lookup(key::ARENA_LIMIT_MB), (json!(900), Source::Environment));
        assert_eq!(s.lookup(key::MOUSE), (json!(true), Source::Environment));
        assert_eq!(s.lookup(key::DEPTH), (json!("none"), Source::Environment));
        assert_eq!(s.lookup(key::MODELS_ROOT), (json!("/models/from/env"), Source::Environment));
        // the session outranks the environment, the command line outranks both
        s.set_session(key::MOUSE, json!(false)).unwrap();
        assert_eq!(s.lookup(key::MOUSE), (json!(false), Source::Session));
        s.outrank(key::MODELS_ROOT, json!("/models/from/flag"), Source::CommandLine);
        s.capture_env(&env);
        assert_eq!(s.lookup(key::MODELS_ROOT), (json!("/models/from/flag"), Source::CommandLine));
        // none of it is written, and none of it is what the governor is handed
        assert_eq!(s.to_file_json()["values"]["memory.policy"], "warn");
        assert_eq!(s.governor_layer().policy, Some((Policy::Warn, resources::Scope::Settings)));
        // a headless reader does not read the app's variables at all
        let mut h = Settings::builtin_headless();
        h.capture_env(&env);
        assert_eq!(h.lookup(key::MOUSE), (json!(true), Source::BuiltIn));
        assert!(h.is_plain());
    }

    #[test]
    fn the_user_path_follows_xdg_then_home_then_appdata() {
        let env = |pairs: &'static [(&'static str, &'static str)]| move |name: &str| pairs.iter().find(|(k, _)| *k == name).map(|(_, v)| v.to_string());
        assert_eq!(user_path_from(&env(&[("XDG_CONFIG_HOME", "/x/cfg"), ("HOME", "/h")])), Some(PathBuf::from("/x/cfg/tachibana/settings.json")));
        assert_eq!(user_path_from(&env(&[("XDG_CONFIG_HOME", "relative"), ("HOME", "/h")])), Some(PathBuf::from("/h/.config/tachibana/settings.json")));
        assert_eq!(user_path_from(&env(&[("XDG_CONFIG_HOME", ""), ("HOME", "/h")])), Some(PathBuf::from("/h/.config/tachibana/settings.json")));
        assert_eq!(user_path_from(&env(&[("APPDATA", "/a")])), Some(PathBuf::from("/a/tachibana/settings.json")));
        assert_eq!(user_path_from(&env(&[])), None);
    }

    #[test]
    fn same_file_sees_through_spelling() {
        let dir = temp("same");
        std::fs::create_dir_all(dir.join("cfg")).unwrap();
        let a = dir.join("cfg").join("settings.json");
        assert!(same_file(&a, &dir.join("cfg").join("..").join("cfg").join("SETTINGS.json")));
        assert!(!same_file(&a, &dir.join("cfg").join("other.json")));
        assert!(!same_file(&a, &dir.join("settings.json")));
        // a directory that does not exist yet, spelled another way, under a link, in another case
        std::fs::create_dir_all(dir.join("home")).unwrap();
        let fresh = dir.join("home").join(".config").join("tachibana").join("settings.json");
        assert!(same_file(&fresh, &dir.join("home").join(".config").join("tachibana").join("..").join("tachibana").join("settings.json")));
        assert!(same_file(&fresh, &dir.join("home").join(".config").join("x").join("..").join(".").join("Tachibana").join("Settings.JSON")));
        assert!(!same_file(&fresh, &dir.join("home").join(".config").join("other").join("settings.json")));
        #[cfg(unix)]
        {
            std::os::unix::fs::symlink(dir.join("home"), dir.join("link")).unwrap();
            assert!(same_file(&fresh, &dir.join("link").join(".config").join("tachibana").join("settings.json")), "through a link to a directory above it");
            assert!(same_file(&a, &dir.join("link").join("..").join("cfg").join("settings.json")), "a link is resolved before `..` is applied");
        }
        let _ = std::fs::remove_dir_all(&dir);
    }
}
