//! The operations layer: one implementation of every operation, as a function from JSON
//! arguments to a JSON result object, with no printing. Every front end is a thin shell
//! over the `OPS` registry: the CLI (`main.rs`) runs an op inline with `run_op`; the MCP
//! server (`mcp`), the web server (`web`) and the TUI go through the one door of the bus,
//! `Ctx::call` (`crate::bus`), which runs the same `run_op` and publishes what happens on
//! the context's event stream.
//!
//! Every result is an object carrying `schema`, `tool` and `generated_utc`; results that
//! involve a model also carry `provenance` (SHA-256 and size of each `model.safetensors`
//! and of the tokenizer), so a number can be traced to the exact weights that produced it.

pub mod app_ops;
pub mod auth_ops;
pub mod axon_ops;
pub mod chat_lab_ops;
pub mod chat_ops;
pub mod cluster_ops;
pub mod flag_ops;
pub mod form;
pub mod front_ops;
pub mod guard;
pub mod harness_ops;
pub mod interp_ops;
pub mod jobs;
pub mod lab;
pub mod lab_ops;
pub mod lora_ops;
pub mod mechinterp_ops;
pub mod model_ops;
pub mod provider_ops;
pub mod run_ops;
pub mod schema;
pub mod script_ops;
pub mod session_ops;
pub mod settings_ops;
pub mod view;
pub mod workflow_ops;
pub mod xray_ops;

use crate::bus::{self, Bus};
use crate::eval;
use crate::model::{Model, QuantMode};
use crate::registry::{self, Entry, Support};
use crate::resources::{self, Governor, Overrides, Plan, Reservation, SessionScope};
use crate::settings::{self, Applied, Settings, Source};
use crate::tok::Tokenizer;
use crate::variant;
use anyhow::{anyhow, Context, Result};
use serde::de::DeserializeOwned;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock, RwLock, Weak};
use std::time::SystemTime;

pub const TOOL_NAME: &str = "tachibana";
pub const TOOL_VERSION: &str = env!("CARGO_PKG_VERSION");

// ---- errors ------------------------------------------------------------------------------

/// The arguments were wrong (a usage error: CLI exit code 2).
#[derive(Debug)]
pub struct BadArgs(pub String);

impl std::fmt::Display for BadArgs {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}
impl std::error::Error for BadArgs {}

/// The operation was cancelled through its `JobCtl`.
#[derive(Debug)]
pub struct Cancelled;

impl std::fmt::Display for Cancelled {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("cancelled")
    }
}
impl std::error::Error for Cancelled {}

pub fn bad(msg: impl Into<String>) -> anyhow::Error {
    anyhow::Error::new(BadArgs(msg.into()))
}

pub fn is_bad_args(e: &anyhow::Error) -> bool {
    e.downcast_ref::<BadArgs>().is_some()
}

pub fn is_cancelled(e: &anyhow::Error) -> bool {
    e.downcast_ref::<Cancelled>().is_some()
}

/// The authenticated principal is not authorized (RBAC role, scoped key, budget, or path sandbox).
#[derive(Debug)]
pub struct Forbidden(pub String);

impl std::fmt::Display for Forbidden {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}
impl std::error::Error for Forbidden {}

pub fn forbidden(msg: impl Into<String>) -> anyhow::Error {
    anyhow::Error::new(Forbidden(msg.into()))
}

pub fn is_forbidden(e: &anyhow::Error) -> bool {
    e.downcast_ref::<Forbidden>().is_some()
}

/// The operation is registered, with its final schema, and its body is not written yet.
/// It answers with this error through every door, before it reads its arguments, so no
/// pending op can be mistaken for a working one.
#[derive(Debug)]
pub struct Pending {
    pub op: &'static str,
    /// The package that writes the body (`"B1"`).
    pub package: &'static str,
}

/// The fixed part of a pending op's error text, the same through every door.
pub const PENDING_MARK: &str = "not implemented yet (package ";

impl std::fmt::Display for Pending {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}: {PENDING_MARK}{})", self.op, self.package)
    }
}
impl std::error::Error for Pending {}

/// The whole body of an op that is still a stub: `Err(Pending)`. The package that owns the
/// op replaces the call with the op's body, in its own file; `OPS` is not touched again.
pub fn pending(op: &'static str, package: &'static str) -> Result<Value> {
    Err(anyhow::Error::new(Pending { op, package }))
}

pub fn is_pending(e: &anyhow::Error) -> bool {
    e.downcast_ref::<Pending>().is_some()
}

/// Deserializes an op's argument struct; a mismatch is a `BadArgs`.
pub fn args<T: DeserializeOwned>(v: Value) -> Result<T> {
    let v = if v.is_null() { json!({}) } else { v };
    serde_json::from_value(v).map_err(|e| bad(format!("invalid arguments: {e}")))
}

// ---- job control -------------------------------------------------------------------------

#[derive(Debug, Clone, Default)]
pub struct Prog {
    pub done: usize,
    pub total: usize,
    pub label: String,
    /// Finished pieces of the result (eval variants, bench rows, chat turns).
    pub partial: Vec<Value>,
    /// What the op said of the pieces so far with the latest one (`JobCtl::partial_with`):
    /// members that stand beside `partial` in a job's status while it runs (the eval's
    /// `best`).
    pub beside: serde_json::Map<String, Value>,
}

/// What an op tells its caller while it runs.
pub enum Note<'a> {
    Progress { done: usize, total: usize, label: &'a str },
    /// A finished piece of the result, or a streamed item (a generated token).
    Item(&'a Value),
}

type Sink = Box<dyn Fn(&Note) + Send + Sync>;

/// A control publishes a `progress` event when its label changes or `done` enters another
/// of this many equal parts of the total (with no total: when `done` doubles). The CLI's
/// sink is told of every call all the same.
pub const PROGRESS_STEPS: usize = 200;

/// Where a control publishes on the bus: `call:<call_id>` for a call through `Ctx::call`,
/// `job:<job_id>` for a job of the job manager.
struct Tap {
    bus: Arc<Bus>,
    topic: String,
    /// A job's topic: finished pieces are `partial {index, item, elapsed_s}` (and what the
    /// op says beside them, `JobCtl::partial_with`). A call's: `item`.
    job: bool,
}

/// Cancellation and progress for one run of an op.
pub struct JobCtl {
    pub job_id: String,
    pub cancel: AtomicBool,
    prog: Mutex<Prog>,
    sink: Option<Sink>,
    /// The topic of the bus this run publishes its progress and items on, if any.
    tap: Option<Tap>,
    /// The last progress published on the bus: its label and its step of `PROGRESS_STEPS`.
    published: Mutex<Option<(String, usize)>>,
    /// Memory-guard overrides that come with the caller: its session scope (an MCP
    /// connection) and, for a job, the policy stored on the job.
    overrides: OnceLock<Overrides>,
    /// The job manager already holds this run's reservations.
    prepaid: AtomicBool,
    /// When the job began to run (`JobManager` sets it as the job turns `running`): the
    /// `progress` and `partial` events of a job say how long it has run.
    began: OnceLock<std::time::Instant>,
}

impl JobCtl {
    pub fn new(job_id: impl Into<String>) -> Self {
        Self { job_id: job_id.into(), cancel: AtomicBool::new(false), prog: Mutex::new(Prog::default()), sink: None, tap: None, published: Mutex::new(None), overrides: OnceLock::new(), prepaid: AtomicBool::new(false), began: OnceLock::new() }
    }

    /// The job this control belongs to has begun to run.
    pub(crate) fn mark_began(&self, at: std::time::Instant) {
        let _ = self.began.set(at);
    }

    /// Adds `elapsed_s` to an event of a job that runs: the seconds since it began.
    fn with_elapsed(&self, mut data: Value) -> Value {
        if let (Some(began), true) = (self.began.get(), self.tap.as_ref().map(|t| t.job).unwrap_or(false)) {
            data["elapsed_s"] = json!(began.elapsed().as_secs_f64());
        }
        data
    }

    /// A control that also publishes on `topic` of `bus`: `progress {done, total, label}`
    /// (coalesced: one event per label and per step of `PROGRESS_STEPS`, so an op that
    /// reports every token of a long text does not flood the stream), `item` for every
    /// `emit`, and for every `partial` an `item` (a `call:` topic) or `partial {index,
    /// item}` (a `job:` topic). `Ctx::call` and the job manager give every control one; a
    /// control made by hand publishes nothing.
    pub fn on_bus(mut self, bus: &Arc<Bus>, topic: impl Into<String>) -> Self {
        let topic = topic.into();
        self.tap = Some(Tap { bus: bus.clone(), job: topic.starts_with("job:"), topic });
        self
    }

    /// The topic this control publishes on (`call:<call_id>` or `job:<job_id>`).
    pub fn topic(&self) -> Option<&str> {
        self.tap.as_ref().map(|t| t.topic.as_str())
    }

    /// Publishes an event on this control's topic; nothing when it has none.
    pub fn publish(&self, kind: &'static str, data: Value) {
        if let Some(t) = &self.tap {
            t.bus.publish(&t.topic, kind, data);
        }
    }

    /// Sets the caller's memory-guard overrides (once; later calls are ignored).
    pub fn set_overrides(&self, ov: Overrides) {
        let _ = self.overrides.set(ov);
    }

    /// A control that carries a session scope (one MCP connection, one TUI view).
    pub fn in_session(self, scope: &SessionScope) -> Self {
        self.set_overrides(Overrides::session(scope));
        self
    }

    pub fn overrides(&self) -> Overrides {
        self.overrides.get().cloned().unwrap_or_default()
    }

    pub(crate) fn set_prepaid(&self) {
        self.prepaid.store(true, Ordering::SeqCst);
    }

    pub fn is_prepaid(&self) -> bool {
        self.prepaid.load(Ordering::SeqCst)
    }

    /// A control whose progress and items are also passed to `sink` as they happen.
    pub fn with_sink(job_id: impl Into<String>, sink: impl Fn(&Note) + Send + Sync + 'static) -> Self {
        Self { sink: Some(Box::new(sink)), ..Self::new(job_id) }
    }

    pub fn cancelled(&self) -> bool {
        self.cancel.load(Ordering::Relaxed)
    }

    /// `Err(Cancelled)` once the cancel flag is set.
    pub fn check(&self) -> Result<()> {
        if self.cancelled() {
            Err(anyhow::Error::new(Cancelled))
        } else {
            Ok(())
        }
    }

    pub fn set_total(&self, total: usize) {
        self.prog.lock().unwrap_or_else(|p| p.into_inner()).total = total;
    }

    pub fn progress(&self, done: usize, label: &str) {
        let total = {
            let mut p = self.prog.lock().unwrap_or_else(|p| p.into_inner());
            p.done = done;
            if p.label != label {
                p.label = label.to_string();
            }
            p.total
        };
        if let Some(s) = &self.sink {
            s(&Note::Progress { done, total, label });
        }
        if self.tap.is_some() {
            // by count, never by time: the same run publishes the same events everywhere
            let step = if total > 0 { done.saturating_mul(PROGRESS_STEPS) / total } else { (usize::BITS - done.leading_zeros()) as usize };
            let mut last = self.published.lock().unwrap_or_else(|p| p.into_inner());
            if last.as_ref().map(|(l, s)| l != label || *s != step).unwrap_or(true) {
                *last = Some((label.to_string(), step));
                drop(last);
                self.publish("progress", self.with_elapsed(json!({"done": done, "total": total, "label": label})));
            }
        }
    }

    /// Records a finished piece of the result (visible to `job_status` while running).
    pub fn partial<T: Serialize>(&self, item: &T) {
        self.partial_with(item, |_| Value::Null);
    }

    /// As `partial`, with what the op says of the pieces so far, this one included:
    /// `beside` is called with them, in the order they were recorded, and the object it
    /// returns goes into the job's `partial` event beside `index` and `item`, and into the
    /// job's status beside `partial` while it runs. The pieces are held while it is
    /// called, so what it says and the index it is said with always belong together,
    /// whatever thread records the next piece. (The eval's `best`: the row a list marks,
    /// as the rows arrive.)
    pub fn partial_with<T: Serialize>(&self, item: &T, beside: impl FnOnce(&[Value]) -> Value) {
        if let Ok(v) = serde_json::to_value(item) {
            if let Some(s) = &self.sink {
                s(&Note::Item(&v));
            }
            let item = self.tap.as_ref().map(|_| v.clone());
            let (index, extra) = {
                let mut p = self.prog.lock().unwrap_or_else(|p| p.into_inner());
                p.partial.push(v);
                let extra = match beside(&p.partial) {
                    Value::Object(extra) => extra,
                    _ => serde_json::Map::new(),
                };
                if !extra.is_empty() {
                    p.beside = extra.clone();
                }
                (p.partial.len() - 1, extra)
            };
            match (&self.tap, item) {
                (Some(t), Some(item)) if t.job => {
                    let mut data = json!({"index": index, "item": item});
                    for (k, x) in extra {
                        data[k.as_str()] = x;
                    }
                    self.publish("partial", self.with_elapsed(data));
                }
                (Some(_), Some(item)) => self.publish("item", item),
                _ => {}
            }
        }
    }

    /// Passes a streamed item to the sink without keeping it.
    pub fn emit<T: Serialize>(&self, item: &T) {
        if self.sink.is_none() && self.tap.is_none() {
            return;
        }
        if let Ok(v) = serde_json::to_value(item) {
            if let Some(s) = &self.sink {
                s(&Note::Item(&v));
            }
            self.publish("item", v);
        }
    }

    pub fn snapshot(&self) -> Prog {
        self.prog.lock().unwrap_or_else(|p| p.into_inner()).clone()
    }
}

// ---- registry of operations ----------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OpKind {
    /// Returns its result directly.
    Sync,
    /// Long work: over MCP it is queued on the job manager and polled with `job_status`.
    Job,
}

pub struct OpDef {
    pub name: &'static str,
    pub summary: &'static str,
    pub kind: OpKind,
    /// JSON Schema (2020-12) of the argument object.
    pub schema: fn() -> Value,
    pub run: fn(&Ctx, Value, &JobCtl) -> Result<Value>,
}

/// Every operation, in the order tools are listed.
pub static OPS: &[OpDef] = &[
    OpDef { name: "models", summary: "List the models under the models root (rescans it): id, architecture, parameters, N64 speed and RAM metadata, and whether each can be run.", kind: OpKind::Sync, schema: model_ops::models_schema, run: model_ops::models },
    OpDef { name: "model_info", summary: "One model in full: its config, what N64-QAT quantizes, warnings, and the SHA-256 of its weights. `model` is an ID or a directory containing config.json.", kind: OpKind::Sync, schema: model_ops::model_info_schema, run: model_ops::model_info },
    OpDef { name: "tokenize", summary: "LNKT tokenizer: text to token IDs and pieces, or IDs back to text.", kind: OpKind::Sync, schema: model_ops::tokenize_schema, run: model_ops::tokenize },
    OpDef { name: "generate", summary: "One completion from a prompt, with per-token logprob / entropy on request; or, with `models`, one per (model, variant) side, any number, from the same prompt and seed. A seed left out is drawn at random and returned.", kind: OpKind::Sync, schema: run_ops::generate_schema, run: run_ops::generate },
    OpDef { name: "compare", summary: "Two or more model variants on the same prompt and seed, generated in lockstep: every text, per-token statistics, pairwise agreement and first divergence.", kind: OpKind::Sync, schema: run_ops::compare_schema, run: run_ops::compare },
    OpDef { name: "score", summary: "Exact teacher-forced cross-entropy / perplexity of a text for one model variant, or for any number with `models`, with ReLU² active % and MoE expert load.", kind: OpKind::Sync, schema: run_ops::score_schema, run: run_ops::score },
    OpDef { name: "verify", summary: "Compare models with their golden_check.json (PyTorch reference logits) at the acceptance tolerances: fp32, qat_sim, and fp32_k2 / fp32_k4 for MoE.", kind: OpKind::Sync, schema: run_ops::verify_schema, run: run_ops::verify },
    OpDef { name: "eval", summary: "The eval suite: models x variants over eval_prompts.json and/or prompt files (CE, PPL, sparsity, expert load). Writes result.json and report.md under <out_dir>/<job_id>/.", kind: OpKind::Job, schema: run_ops::eval_schema, run: run_ops::eval },
    OpDef { name: "bench", summary: "Generation and prefill speed per model variant: warm-up, repeats, median and spread, several prompt lengths. `contended` is set when another operation ran meanwhile.", kind: OpKind::Job, schema: run_ops::bench_schema, run: run_ops::bench },
    OpDef { name: "chat_script", summary: "Run a multi-turn chat script from a list of steps (user message, optional scripted reply) and return every turn, the final agent state and totals.", kind: OpKind::Job, schema: chat_ops::chat_script_schema, run: chat_ops::chat_script },
    OpDef { name: "chat_open", summary: "Open an interactive chat session (agent memory + KV cache) and return its session_id. Any number of sessions: each holds a memory-governor reservation for its KV cache until chat_close or exit. `mem_guard` here becomes the session's own policy.", kind: OpKind::Sync, schema: chat_ops::chat_open_schema, run: chat_ops::chat_open },
    OpDef { name: "chat_send", summary: "One user turn in a chat session: generated by the model, or with a scripted reply that is processed exactly as model output (tags executed).", kind: OpKind::Sync, schema: chat_ops::chat_send_schema, run: chat_ops::chat_send },
    OpDef { name: "chat_state", summary: "A chat session's state: identity, bond, mood, memories, episodes, tools, token counters, config.", kind: OpKind::Sync, schema: chat_ops::chat_state_schema, run: chat_ops::chat_state },
    OpDef { name: "chat_edit", summary: "Edit a chat session: undo, regenerate, clear, new boot, identity, bond, mood, memories, config.", kind: OpKind::Sync, schema: chat_ops::chat_edit_schema, run: chat_ops::chat_edit },
    OpDef { name: "chat_close", summary: "Close a chat session and free its KV cache.", kind: OpKind::Sync, schema: chat_ops::chat_close_schema, run: chat_ops::chat_close },
    OpDef { name: "job_status", summary: "State, progress, partial rows and (when done) the result of a job. `wait_ms` long-polls until the job finishes or the wait runs out.", kind: OpKind::Sync, schema: jobs::job_status_schema, run: jobs::job_status },
    OpDef { name: "job_cancel", summary: "Cancel a queued or running job.", kind: OpKind::Sync, schema: jobs::job_cancel_schema, run: jobs::job_cancel },
    OpDef { name: "jobs", summary: "Every job of this process, without results.", kind: OpKind::Sync, schema: jobs::jobs_schema, run: jobs::jobs },
    // ---- batch tools (lab_ops) ----
    OpDef { name: "suite", summary: "Eval suite v2: models x variants x datasets with bootstrap intervals, FP32 vs N64 deltas and the G-QAT gate. The library SuiteReport is returned under `report`.", kind: OpKind::Job, schema: lab_ops::suite_schema, run: lab_ops::suite_op },
    OpDef { name: "suite_compare", summary: "Compare two eval-suite runs (paths or report objects): per-row deltas with paired bootstrap intervals, regressions and improvements.", kind: OpKind::Sync, schema: lab_ops::suite_compare_schema, run: lab_ops::suite_compare },
    OpDef { name: "precision_matrix", summary: "Precision ablation matrix: which quantized component costs what (all on, all off, leave-one-in, leave-one-out) per model, with the G-QAT gate.", kind: OpKind::Job, schema: lab_ops::precision_matrix_schema, run: lab_ops::precision_matrix },
    OpDef { name: "precision_whatif", summary: "What-if requantization: each weight role under other quantizers, scored against the trained plan.", kind: OpKind::Job, schema: lab_ops::precision_whatif_schema, run: lab_ops::precision_whatif },
    OpDef { name: "precision_kv", summary: "KV-cache precision: INT8 KV against FP32 KV by position bucket, with the memory each costs on the N64.", kind: OpKind::Job, schema: lab_ops::precision_kv_schema, run: lab_ops::precision_kv },
    OpDef { name: "precision_report", summary: "The whole precision suite (matrix, what-if, KV) in one report per model.", kind: OpKind::Job, schema: lab_ops::precision_report_schema, run: lab_ops::precision_report },
    OpDef { name: "prompt_matrix", summary: "Prompt matrix: every prompt x model x variant x seed x sampling cell generated, with pairwise agreement between sides.", kind: OpKind::Job, schema: lab_ops::prompt_matrix_schema, run: lab_ops::prompt_matrix },
    OpDef { name: "bulk_run", summary: "Bulk generation into resumable shards under out_dir: deterministic per-cell seeds, byte-identical at any worker count, a manifest with provenance.", kind: OpKind::Job, schema: lab_ops::bulk_run_schema, run: lab_ops::bulk_run },
    OpDef { name: "distill_dump", summary: "Soft targets for distillation: top-k teacher log-probabilities per position at the distillation temperature, one file per teacher under out_dir.", kind: OpKind::Job, schema: lab_ops::distill_dump_schema, run: lab_ops::distill_dump },
    OpDef { name: "model_diff", summary: "Diff model exports against a base: config and tensor structure, per-tensor weight and quantization-grid statistics, and behavioural divergence on probe documents.", kind: OpKind::Job, schema: lab_ops::model_diff_schema, run: lab_ops::model_diff },
    OpDef { name: "watch", summary: "Checkpoint watcher: run the gate steps on every new export in the watched directories and append one record per export to a JSONL ledger; or summarize a ledger's trends.", kind: OpKind::Job, schema: lab_ops::watch_schema, run: lab_ops::watch_op },
    // ---- chat lab, RL, corpus (chat_lab_ops, chat_ops) ----
    OpDef { name: "scenario", summary: "Run a chat scenario: scripted and generated steps with assertions on tags, memory, mood and text; returns every step, the first failure and the final agent memory.", kind: OpKind::Job, schema: chat_lab_ops::scenario_schema, run: chat_lab_ops::scenario_op },
    OpDef { name: "recall", summary: "Grounded-recall test: does the model answer from a fact in its memory card, and does it invent the answer with an empty card.", kind: OpKind::Job, schema: chat_lab_ops::recall_schema, run: chat_lab_ops::recall_op },
    OpDef { name: "gates", summary: "Chat gates (G-TAG and friends) over rollouts from an eval file, rendered records or given replies: tag syntax, mood-first, slop, loops, leaked specials.", kind: OpKind::Job, schema: chat_lab_ops::gates_schema, run: chat_lab_ops::gates_op },
    OpDef { name: "budget", summary: "Context-budget sweep: KV mode x card mode over a scripted conversation, with tokens fed, reused and the N64 time each costs.", kind: OpKind::Job, schema: chat_lab_ops::budget_schema, run: chat_lab_ops::budget_op },
    OpDef { name: "chat_save", summary: "Save a chat session (config, agent memory, transcript, counters) to a file that chat_load reopens.", kind: OpKind::Sync, schema: chat_ops::chat_save_schema, run: chat_ops::chat_save },
    OpDef { name: "chat_load", summary: "Open a new chat session from a file written by chat_save, on any model, and return its session_id.", kind: OpKind::Sync, schema: chat_ops::chat_load_schema, run: chat_ops::chat_load },
    OpDef { name: "rl_rollout", summary: "RL rollouts: sample candidates per context from any number of policies, score them with the reward and the judges, and write SimPO pairs, rejected replies and shards.", kind: OpKind::Job, schema: chat_lab_ops::rl_rollout_schema, run: chat_lab_ops::rl_rollout },
    OpDef { name: "rl_env_open", summary: "Open a reset / step RL environment (optional policy model and judges) and return its env_id. Any number of environments.", kind: OpKind::Sync, schema: chat_lab_ops::rl_env_open_schema, run: chat_lab_ops::rl_env_open },
    OpDef { name: "rl_env_reset", summary: "Start an episode of an RL environment on a context; returns the observation (prompt, card, user message).", kind: OpKind::Sync, schema: chat_lab_ops::rl_env_reset_schema, run: chat_lab_ops::rl_env_reset },
    OpDef { name: "rl_env_step", summary: "One step of an RL environment: a reply written by the caller or sampled by the policy, scored; returns the reward by component and the judges' scores.", kind: OpKind::Sync, schema: chat_lab_ops::rl_env_step_schema, run: chat_lab_ops::rl_env_step },
    OpDef { name: "rl_env_close", summary: "Close an RL environment and release its sessions.", kind: OpKind::Sync, schema: chat_lab_ops::rl_env_close_schema, run: chat_lab_ops::rl_env_close },
    OpDef { name: "corpus_stage", summary: "Stage a training corpus: validate and repair records, route them to LoRA banks, dedupe, split by conversation, cap, optionally score with models; writes under out_dir or reports a dry run.", kind: OpKind::Job, schema: chat_lab_ops::corpus_stage_schema, run: chat_lab_ops::corpus_stage },
    // ---- interpretability (interp_ops) ----
    OpDef { name: "probe_sites", summary: "The engine probe sites a model has (lens, DLA, patch and hidden-unit sites) and its quantization-plan components: what the tracing, steering and latent ops accept.", kind: OpKind::Sync, schema: interp_ops::probe_sites_schema, run: interp_ops::probe_sites },
    OpDef { name: "trace_lens", summary: "Logit lens: the model's top tokens read off the residual stream at every layer and position of a prompt.", kind: OpKind::Sync, schema: interp_ops::trace_lens_schema, run: interp_ops::trace_lens },
    OpDef { name: "trace_dla", summary: "Direct logit attribution: how much each layer's attention, FFN, expert and anchor output adds to a target token's logit.", kind: OpKind::Sync, schema: interp_ops::trace_dla_schema, run: interp_ops::trace_dla },
    OpDef { name: "trace_attn", summary: "Attention patterns per layer and head for a prompt, with per-head summaries.", kind: OpKind::Sync, schema: interp_ops::trace_attn_schema, run: interp_ops::trace_attn },
    OpDef { name: "trace_patch", summary: "Activation patching: copy each site and position from a clean run into a corrupt run and measure how much of the clean behaviour returns.", kind: OpKind::Job, schema: interp_ops::trace_patch_schema, run: interp_ops::trace_patch },
    OpDef { name: "trace_flow", summary: "3D interpretability flow trace: residual trajectories (3D PCA), logit lens, neuron activity landscapes, attention arcs, MoE router flows, and live neuron/vector interventions with optional baseline diff.", kind: OpKind::Sync, schema: interp_ops::trace_flow_schema, run: interp_ops::trace_flow },
    OpDef { name: "neuron_find", summary: "Find FFN / expert hidden units by activation on documents, ranked by selectivity against a contrast group, with their top examples.", kind: OpKind::Job, schema: interp_ops::neuron_find_schema, run: interp_ops::neuron_find },
    OpDef { name: "neuron_edit", summary: "Edit hidden units (ablate, scale, clamp, force an expert) and measure the effect: CE with a paired bootstrap, last-position distribution shift, generation side by side.", kind: OpKind::Job, schema: interp_ops::neuron_edit_schema, run: interp_ops::neuron_edit },
    OpDef { name: "steer_fit", summary: "Fit a steering vector: the difference of mean activations between two groups of documents at a residual site.", kind: OpKind::Sync, schema: interp_ops::steer_fit_schema, run: interp_ops::steer_fit },
    OpDef { name: "steer_apply", summary: "Generate with a steering vector added at its site, beside the unsteered run from the same seed.", kind: OpKind::Sync, schema: interp_ops::steer_apply_schema, run: interp_ops::steer_apply },
    OpDef { name: "steer_sweep", summary: "Sweep a steering vector's scale: distribution shift, target log-probability shift and CE on both groups at each scale.", kind: OpKind::Job, schema: interp_ops::steer_sweep_schema, run: interp_ops::steer_sweep },
    OpDef { name: "moe_router", summary: "MoE router report: expert load, entropy, co-selection and agreement between two top-k gears over documents.", kind: OpKind::Job, schema: interp_ops::moe_router_schema, run: interp_ops::moe_router },
    OpDef { name: "latent_capture", summary: "Capture activations at probe sites over a corpus into a latent store under out_dir (deterministic at any thread count), with optional covariance.", kind: OpKind::Job, schema: interp_ops::latent_capture_schema, run: interp_ops::latent_capture },
    OpDef { name: "latent_stats", summary: "Per-site statistics of a latent store: norms, variance spectrum, near-constant dimensions, mean pairwise cosine.", kind: OpKind::Sync, schema: interp_ops::latent_stats_schema, run: interp_ops::latent_stats },
    OpDef { name: "latent_project", summary: "PCA of a latent store site: principal components, explained variance and a seeded sample of projected points.", kind: OpKind::Sync, schema: interp_ops::latent_project_schema, run: interp_ops::latent_project },
    OpDef { name: "latent_neighbors", summary: "Nearest neighbours in the embedding table or a latent store site, for a token, a stored row, a prompt's activation or a vector.", kind: OpKind::Sync, schema: interp_ops::latent_neighbors_schema, run: interp_ops::latent_neighbors },
    OpDef { name: "latent_direction", summary: "A direction from signed terms (tokens, rows, groups): its neighbours, logit-lens reading and projection histogram; optionally written as a steer-vector file.", kind: OpKind::Sync, schema: interp_ops::latent_direction_schema, run: interp_ops::latent_direction },
    // ---- flag and capture (flag_ops) ----
    OpDef { name: "chat_flag", summary: "Flag a reply, the context window or a whole conversation of a chat (a live session, or a file from chat_save) as good or bad, with tags, a note, a rating and an optional corrected reply; the record, with prompts, tokens, settings, hashes and memory, is appended to the ledger.", kind: OpKind::Sync, schema: flag_ops::chat_flag_schema, run: flag_ops::chat_flag },
    OpDef { name: "flag_generation", summary: "Flag a one-off generation (the `record` of `generate {record: true}`) as good or bad and append it to the ledger.", kind: OpKind::Sync, schema: flag_ops::flag_generation_schema, run: flag_ops::flag_generation },
    OpDef { name: "flag_arena", summary: "Record which of several generations of one prompt was picked: the winner against each other slot, appended to the ledger as preferences.", kind: OpKind::Sync, schema: flag_ops::flag_arena_schema, run: flag_ops::flag_arena },
    OpDef { name: "flags_list", summary: "The flags of a ledger, optionally filtered by kind, label, scope, model or tag.", kind: OpKind::Sync, schema: flag_ops::flags_list_schema, run: flag_ops::flags_list },
    OpDef { name: "flags_get", summary: "One flag record of a ledger in full, by id or unique prefix.", kind: OpKind::Sync, schema: flag_ops::flags_get_schema, run: flag_ops::flags_get },
    OpDef { name: "flags_export", summary: "Export a flag ledger to the files training reads: SimPO pairs, rejected replies for teacher rewrite, weighted and plain SFT records, session files.", kind: OpKind::Sync, schema: flag_ops::flags_export_schema, run: flag_ops::flags_export },
    OpDef { name: "resources", summary: "Memory governor status: the machine probe, every reservation, the policy in force and where it comes from, loaded models, running and waiting jobs.", kind: OpKind::Sync, schema: guard::resources_schema, run: guard::resources_op },
    OpDef { name: "resources_policy", summary: "Set or clear the memory-guard policy (enforce | warn | off) for this session (MCP connection, CLI process, or one chat session) or for the whole process until it exits.", kind: OpKind::Sync, schema: guard::resources_policy_schema, run: guard::resources_policy },
    OpDef { name: "resources_preflight", summary: "What the memory governor would say to an op call with these arguments: the plan, the verdict and the numbers. Nothing is loaded or reserved.", kind: OpKind::Sync, schema: guard::resources_preflight_schema, run: guard::resources_preflight },
    OpDef { name: "models_loaded", summary: "The model cache: every loaded model, its resident bytes and how many users hold it.", kind: OpKind::Sync, schema: guard::models_loaded_schema, run: guard::models_loaded },
    OpDef { name: "model_unload", summary: "Drop a loaded model (or every unused one) from the cache. A model in use by a chat session or a running job stays.", kind: OpKind::Sync, schema: guard::model_unload_schema, run: guard::model_unload },
    // ---- Cart-LoRA adapters (lora_ops) ----
    OpDef { name: "adapter_load", summary: "Load a Cart-LoRA adapter (an LNLR image or a LoRA state dict) and keep it loaded, reserved with the memory governor under its path. Returns its header, what it costs against the cartridge's 262,144-byte scratch buffer in each payload format, and whether the reference checked its payload format.", kind: OpKind::Sync, schema: lora_ops::adapter_load_schema, run: lora_ops::adapter_load },
    OpDef { name: "adapters", summary: "The loaded Cart-LoRA adapters, in load order: header, resident bytes, users, governor reservation, scratch-buffer fit, and (with `model`) whether each fits that model.", kind: OpKind::Sync, schema: lora_ops::adapters_schema, run: lora_ops::adapters },
    OpDef { name: "adapter_unload", summary: "Drop a loaded Cart-LoRA adapter (or every unused one) and release its reservation. An adapter a chat session or a running op still uses stays.", kind: OpKind::Sync, schema: lora_ops::adapter_unload_schema, run: lora_ops::adapter_unload },
    OpDef { name: "adapter_route", summary: "Which adapter the cartridge's AUTO routing would pick for a user turn (keywords, bond gate, wired gate), over the loaded adapters or a lora_registry.json, with every bank's score. Nothing is attached.", kind: OpKind::Sync, schema: lora_ops::adapter_route_schema, run: lora_ops::adapter_route },
    // ---- settings (settings_ops) ----
    OpDef { name: "settings_get", summary: "The settings this run reads: the mode (builtin, shared or profile), the profile, the settings file and its SHA-256, and for every setting its value in force, where that comes from, its scope and whether this run reads it.", kind: OpKind::Sync, schema: settings_ops::settings_get_schema, run: settings_ops::settings_get },
    OpDef { name: "settings_set", summary: "Set or clear settings for this session (this MCP connection or CLI process, in memory), or, for the user's own front end and a run started with --settings-write, save them to this run's settings file and remember what the app keeps between runs. An argument a later call leaves out is filled from them and that call's result says so.", kind: OpKind::Sync, schema: settings_ops::settings_set_schema, run: settings_ops::settings_set },
    OpDef { name: "settings_write", summary: "Write a settings file at an explicit path: the given values, or what is in force now, as the file's values or as a named profile. No location is ever picked, and the settings file the TUI reads is refused unless the run was started with --settings-write.", kind: OpKind::Sync, schema: settings_ops::settings_write_schema, run: settings_ops::settings_write },
    OpDef { name: "settings_profile", summary: "Create, rename, delete, copy or switch to a profile of this run's own settings file. Answers as settings_get. Needs the permission to save: the user's own front end, or a run started with --settings-write.", kind: OpKind::Sync, schema: settings_ops::settings_profile_schema, run: settings_ops::settings_profile },
    // ---- runs (session_ops): a generation that outlives its call, streamed on the bus ----
    OpDef { name: "prompts", summary: "The built-in prompts and those of the given prompt files, with their token counts. A file that cannot be read as prompts is a usage error naming it.", kind: OpKind::Sync, schema: session_ops::prompts_schema, run: session_ops::prompts },
    OpDef { name: "run_plan", summary: "Resolve the slots of an arena run into sides (precision and top-k left on auto, two slots of one model, the default slots) and say what the memory guard and the ask-first budget would answer. Loads nothing, reserves nothing.", kind: OpKind::Sync, schema: session_ops::run_plan_schema, run: session_ops::run_plan },
    OpDef { name: "run_start", summary: "Start a run: one prompt on one or more sides, generated in lockstep from one seed and streamed token by token on the event topic of the run. Returns its run_id as soon as the models are loaded; a refusal of the memory guard is this call's error.", kind: OpKind::Sync, schema: session_ops::run_start_schema, run: session_ops::run_start },
    OpDef { name: "run_retune", summary: "Change a run in mid-stream: another variant for a one-sided run (what was not shown yet is dropped and generation goes on from what was shown), or pacing on or off.", kind: OpKind::Sync, schema: session_ops::run_retune_schema, run: session_ops::run_retune },
    OpDef { name: "run_stop", summary: "Stop a run and keep what was shown: it can still be read and flagged.", kind: OpKind::Sync, schema: session_ops::run_stop_schema, run: session_ops::run_stop },
    OpDef { name: "run_state", summary: "A run in full: its state, every side's text and tokens with their statistics, on request the comparison figures of two sides and of all of them, and its flags. Without run_id: the runs of the calling client.", kind: OpKind::Sync, schema: session_ops::run_state_schema, run: session_ops::run_state },
    OpDef { name: "run_flag", summary: "Flag a side of a run good or bad, or record which side was picked against each other one; the records are built from the run itself and appended to the ledger.", kind: OpKind::Sync, schema: session_ops::run_flag_schema, run: session_ops::run_flag },
    OpDef { name: "run_close", summary: "Close a run: stop it if it still runs, and forget it.", kind: OpKind::Sync, schema: session_ops::run_close_schema, run: session_ops::run_close },
    // ---- front end (app_ops, front_ops): the event stream and the tables a front end is built from ----
    OpDef { name: "events", summary: "Read the event stream of this process: what calls, runs, chats and jobs publish while they work (tokens, progress, partial rows, state changes), in order, from a cursor. One call is one poll; `wait_ms` makes it a long poll.", kind: OpKind::Sync, schema: app_ops::events_schema, run: app_ops::events },
    OpDef { name: "describe", summary: "The tables a front end is built from, as data: actions with their keys, menus and effects, views, the registry by group, the form of an op, themes, special tokens, table columns, dialog choices, and version and counts.", kind: OpKind::Sync, schema: front_ops::describe_schema, run: front_ops::describe },
    OpDef { name: "result_view", summary: "A result shaped for display: its summary, and the sections a renderer draws (heatmap, bars, table, scatter, side-by-side text, token strip), chosen by the result's schema, with the follow-up calls it offers. From a job, a result object or a result file.", kind: OpKind::Sync, schema: front_ops::result_view_schema, run: front_ops::result_view },
    OpDef { name: "form_save", summary: "Save the arguments of an op, complete or not, as a form file at an explicit path.", kind: OpKind::Sync, schema: front_ops::form_save_schema, run: front_ops::form_save },
    OpDef { name: "form_load", summary: "Read a form file written by form_save: the op and its arguments.", kind: OpKind::Sync, schema: front_ops::form_load_schema, run: front_ops::form_load },
    OpDef { name: "fs_list", summary: "List one directory for a file browser: directories first, at most 2,000 entries, with the completion of a name prefix. Reads no file.", kind: OpKind::Sync, schema: front_ops::fs_list_schema, run: front_ops::fs_list },
    // ---- security, RBAC/ACL, API keys and audit (auth_ops) ----
    OpDef { name: "auth_whoami", summary: "Report the authenticated principal, role, allowed/denied scopes, budget usage, path sandbox status, and local node identity.", kind: OpKind::Sync, schema: auth_ops::auth_whoami_schema, run: auth_ops::auth_whoami },
    OpDef { name: "auth_users", summary: "List all configured user accounts with their roles and login timestamps (password hashes are never returned).", kind: OpKind::Sync, schema: auth_ops::auth_users_schema, run: auth_ops::auth_users },
    OpDef { name: "auth_user_upsert", summary: "Create or update a user account with an Argon2id password hash, RBAC role, and active status.", kind: OpKind::Sync, schema: auth_ops::auth_user_upsert_schema, run: auth_ops::auth_user_upsert },
    OpDef { name: "auth_user_delete", summary: "Delete a user account and revoke all of its active sessions immediately.", kind: OpKind::Sync, schema: auth_ops::auth_user_delete_schema, run: auth_ops::auth_user_delete },
    OpDef { name: "auth_keys", summary: "List all API keys with their prefixes, roles, scopes, budgets, and revocation status (raw secrets are never returned).", kind: OpKind::Sync, schema: auth_ops::auth_keys_schema, run: auth_ops::auth_keys },
    OpDef { name: "auth_key_create", summary: "Mint a scoped Bearer API key (`tch_...`) with role, optional op allow/deny lists, call/time budget, and expiry. Returns the secret once.", kind: OpKind::Sync, schema: auth_ops::auth_key_create_schema, run: auth_ops::auth_key_create },
    OpDef { name: "auth_key_revoke", summary: "Immediately revoke an API key by id or prefix and terminate sessions derived from it.", kind: OpKind::Sync, schema: auth_ops::auth_key_revoke_schema, run: auth_ops::auth_key_revoke },
    OpDef { name: "audit_log", summary: "Query recent structured security and operation audit entries with optional principal, op, and denied-only filters.", kind: OpKind::Sync, schema: auth_ops::audit_log_schema, run: auth_ops::audit_log },
    // ---- cluster federation (cluster_ops) ----
    OpDef { name: "cluster_nodes", summary: "List the local node and all registered peer nodes with live health, latency, runnable/loaded models, and aggregated RAM and CPU cores.", kind: OpKind::Sync, schema: cluster_ops::cluster_nodes_schema, run: cluster_ops::cluster_nodes },
    OpDef { name: "cluster_node_add", summary: "Register or update a remote `tachibana serve` peer node in the cluster and optionally probe its health.", kind: OpKind::Sync, schema: cluster_ops::cluster_node_add_schema, run: cluster_ops::cluster_node_add },
    OpDef { name: "cluster_node_remove", summary: "Remove a peer node from the cluster by id or name.", kind: OpKind::Sync, schema: cluster_ops::cluster_node_remove_schema, run: cluster_ops::cluster_node_remove },
    OpDef { name: "cluster_dispatch", summary: "Execute any operation on a named cluster node or 'auto' (best online node holding the target model with most free memory).", kind: OpKind::Sync, schema: cluster_ops::cluster_dispatch_schema, run: cluster_ops::cluster_dispatch },
    OpDef { name: "cluster_broadcast", summary: "Fan out an operation in parallel across multiple or all online cluster nodes and collect per-node results and latencies.", kind: OpKind::Sync, schema: cluster_ops::cluster_broadcast_schema, run: cluster_ops::cluster_broadcast },
    // ---- external inference providers (provider_ops) ----
    OpDef { name: "providers", summary: "List all registered inference providers (native and external llama-server / vLLM / Ollama / OpenAI HTTP) with live health, modalities, and discovered models.", kind: OpKind::Sync, schema: provider_ops::providers_schema, run: provider_ops::providers },
    OpDef { name: "provider_add", summary: "Register an external OpenAI-compatible or `llama-server` inference provider (e.g. Qwen4 + DFlash2 or Inkling 2 Mini) and optionally probe `/health`, `/props`, and `/v1/models`.", kind: OpKind::Sync, schema: provider_ops::provider_add_schema, run: provider_ops::provider_add },
    OpDef { name: "provider_remove", summary: "Remove an external inference provider from the active registry by id.", kind: OpKind::Sync, schema: provider_ops::provider_remove_schema, run: provider_ops::provider_remove },
    // ---- autonomous agent harness & artifact registry (harness_ops) ----
    OpDef { name: "harness_run", summary: "Launch a multi-step research playbook (a built-in recipe, or a custom step DAG with `$steps` templating, budgets and approval gates).", kind: OpKind::Sync, schema: harness_ops::harness_run_schema, run: harness_ops::harness_run },
    OpDef { name: "harness_status", summary: "Read the live state, step outcomes, pending approval gate, budget counters, and artifact URIs of a harness run.", kind: OpKind::Sync, schema: harness_ops::harness_status_schema, run: harness_ops::harness_status },
    OpDef { name: "harness_list", summary: "List all harness runs and available built-in playbook templates.", kind: OpKind::Sync, schema: harness_ops::harness_list_schema, run: harness_ops::harness_list },
    OpDef { name: "harness_control", summary: "Approve or reject a pending human-in-the-loop gate, or pause, resume, or cancel an active harness run.", kind: OpKind::Sync, schema: harness_ops::harness_control_schema, run: harness_ops::harness_control },
    OpDef { name: "artifacts_list", summary: "List structured research artifacts indexed under `tachibana://artifact/<id>` URIs.", kind: OpKind::Sync, schema: harness_ops::artifacts_list_schema, run: harness_ops::artifacts_list },
    OpDef { name: "artifact_read", summary: "Read a structured artifact's metadata and full JSON payload by ID or `tachibana://artifact/<id>` URI.", kind: OpKind::Sync, schema: harness_ops::artifact_read_schema, run: harness_ops::artifact_read },
    // ---- Lab DAG workflow compositor & expanded dataflow ops (workflow_ops) ----
    OpDef { name: "workflow_validate", summary: "Validate a Lab DAG WorkflowGraph for acyclicity, valid op names, edge endpoints, and parallel execution wave schedule.", kind: OpKind::Sync, schema: workflow_ops::workflow_validate_schema, run: workflow_ops::workflow_validate },
    OpDef { name: "workflow_run", summary: "Run a saved or inline workflow graph with parallel waves, wire data, cluster routing and input overrides.", kind: OpKind::Sync, schema: workflow_ops::workflow_run_schema, run: workflow_ops::workflow_run },
    OpDef { name: "workflow_status", summary: "Read the per-node execution states, timings, wire outputs, and artifact URIs of a workflow run.", kind: OpKind::Sync, schema: workflow_ops::workflow_status_schema, run: workflow_ops::workflow_status },
    OpDef { name: "workflow_cancel", summary: "Cancel a running workflow DAG mid-flight (owner or admin).", kind: OpKind::Sync, schema: workflow_ops::workflow_cancel_schema, run: workflow_ops::workflow_cancel },
    OpDef { name: "workflow_save", summary: "Validate and save a workflow to the library.", kind: OpKind::Sync, schema: workflow_ops::workflow_save_schema, run: workflow_ops::workflow_save },
    OpDef { name: "workflow_load", summary: "Load a saved workflow or built-in starter WorkflowGraph by ID.", kind: OpKind::Sync, schema: workflow_ops::workflow_load_schema, run: workflow_ops::workflow_load },
    OpDef { name: "workflow_list", summary: "List all saved workflows and built-in starter graphs in the workflow library.", kind: OpKind::Sync, schema: workflow_ops::workflow_list_schema, run: workflow_ops::workflow_list },
    OpDef { name: "workflow_delete", summary: "Delete a saved workflow from the library by ID.", kind: OpKind::Sync, schema: workflow_ops::workflow_delete_schema, run: workflow_ops::workflow_delete },
    OpDef { name: "data_transform", summary: "Pure JSON dataflow transform (extract, merge, template, math, filter, sort_top, diff_json, switch) for passing data between operations.", kind: OpKind::Sync, schema: workflow_ops::data_transform_schema, run: workflow_ops::data_transform },
    OpDef { name: "prompt_template", summary: "Render a `{{key}}` prompt template with variables and optional sweep expansion into a prompt batch.", kind: OpKind::Sync, schema: workflow_ops::prompt_template_schema, run: workflow_ops::prompt_template },
    OpDef { name: "batch_fanout", summary: "Map any operation in parallel across an array of values (prompts, models, seeds, layers) locally or across cluster nodes.", kind: OpKind::Sync, schema: workflow_ops::batch_fanout_schema, run: workflow_ops::batch_fanout },
    // ---- TachibanaScript, Jupyter-style notebooks, and cron/timer scheduler (script_ops) ----
    OpDef { name: "script_run", summary: "Evaluate TachibanaScript code (or a stateful Jupyter-style notebook cell via `kernel_id`) with `@op(...)`, cluster routing, loops, pipes, and artifact creation.", kind: OpKind::Sync, schema: script_ops::script_run_schema, run: script_ops::script_run },
    OpDef { name: "script_compile", summary: "Bi-directional compiler between TachibanaScript source code and Lab Visual DAG WorkflowGraph JSON.", kind: OpKind::Sync, schema: script_ops::script_compile_schema, run: script_ops::script_compile },
    OpDef { name: "notebook_list", summary: "List saved notebooks, built-in starter notebooks, and active stateful kernel sessions.", kind: OpKind::Sync, schema: script_ops::notebook_list_schema, run: script_ops::notebook_list },
    OpDef { name: "notebook_save", summary: "Persist a multi-cell Jupyter-style Tachibana notebook (`.tnb.json`) to the notebook library.", kind: OpKind::Sync, schema: script_ops::notebook_save_schema, run: script_ops::notebook_save },
    OpDef { name: "notebook_load", summary: "Load a saved or built-in Tachibana notebook by ID.", kind: OpKind::Sync, schema: script_ops::notebook_load_schema, run: script_ops::notebook_load },
    OpDef { name: "schedule_create", summary: "Schedule any Lab workflow, TachibanaScript/notebook, harness playbook, or op on a recurring interval, 5-field cron expression, or one-shot timer.", kind: OpKind::Sync, schema: script_ops::schedule_create_schema, run: script_ops::schedule_create },
    OpDef { name: "schedule_list", summary: "List all configured schedules and timers with trigger specs, next run times, run counts, and recent execution logs.", kind: OpKind::Sync, schema: script_ops::schedule_list_schema, run: script_ops::schedule_list },
    OpDef { name: "schedule_control", summary: "Enable, disable, immediately trigger (`run_now`), or delete a scheduled workflow/script timer.", kind: OpKind::Sync, schema: script_ops::schedule_control_schema, run: script_ops::schedule_control },
    // ---- mechanistic interpretability, controls, steering safety, telemetry, and GPU guard (mechinterp_ops) ----
    OpDef { name: "static_xray", summary: "0-GPU local-seek static whole-brain weight X-Ray over a loaded model, SafeTensors, or GGUF checkpoint with a matched orthogonal random null axis.", kind: OpKind::Sync, schema: mechinterp_ops::static_xray_schema, run: mechinterp_ops::static_xray },
    OpDef { name: "tuned_lens", summary: "Honest Logit Lens basis-rotation diagnostic, mid-generation Tuned Lens affine translator fit/eval with turn-boundary guard, or LM-head-free multi-depth concept projection.", kind: OpKind::Sync, schema: mechinterp_ops::tuned_lens_schema, run: mechinterp_ops::tuned_lens },
    OpDef { name: "steer_controls", summary: "Skeptical steering controls: scenario-paired diff-in-means, neutral PCA denoising, LODO + permutation null, matched orthogonal null synthesis, dose-coherence window analysis, and GGUF v3 pair export.", kind: OpKind::Sync, schema: mechinterp_ops::steer_controls_schema, run: mechinterp_ops::steer_controls },
    OpDef { name: "steer_guard", summary: "Lease-bounded bidirectional steering guard, 4-tier in-stream relief valve, per-token telemetry ingestion, and hash-chained audit log verification.", kind: OpKind::Sync, schema: mechinterp_ops::steer_guard_schema, run: mechinterp_ops::steer_guard },
    OpDef { name: "interocept", summary: "Read-only windowed dual-label interoception snapshot paired with live steering guard status.", kind: OpKind::Sync, schema: mechinterp_ops::interocept_schema, run: mechinterp_ops::interocept },
    OpDef { name: "flight_recorder", summary: "Multi-track flight-recorder archive operations: synthetic demo, load/save session directories, and event-pin timeline jumps.", kind: OpKind::Sync, schema: mechinterp_ops::flight_recorder_schema, run: mechinterp_ops::flight_recorder },
    OpDef { name: "hybrid_anatomy", summary: "Read-only hybrid architecture anatomy inspector for GDN/SSM, SparseAttn/QSA, PLE, multi-stream HC, shared/routed MoE, and HybridSite grammar validation.", kind: OpKind::Sync, schema: mechinterp_ops::hybrid_anatomy_schema, run: mechinterp_ops::hybrid_anatomy },
    OpDef { name: "prefix_splice_eval", summary: "Warm-prefix Copy-on-Write state splicing evaluation across isolated suffix arms with bit-exact SHA-256 zero-bleed verification.", kind: OpKind::Sync, schema: mechinterp_ops::prefix_splice_eval_schema, run: mechinterp_ops::prefix_splice_eval },
    OpDef { name: "gpu_guard_status", summary: "Read-only fail-closed GPU/UMA flock exclusivity and live/kernel-zombie process status plus zero-waste node sleep/wake lifecycle state.", kind: OpKind::Sync, schema: mechinterp_ops::gpu_guard_status_schema, run: mechinterp_ops::gpu_guard_status },
    // ---- Wave 2 Axon operations: weight merging, latent bookmarks, provenance receipts, neuron carving, quant policy (axon_ops) ----
    OpDef { name: "weight_merge", summary: "O(single-tensor) streaming SafeTensors weight merge (Task Arithmetic, TIES, DARE, SLERP) with hardened sharded path guards and inline SHA-256 provenance.", kind: OpKind::Sync, schema: axon_ops::weight_merge_schema, run: axon_ops::weight_merge },
    OpDef { name: "bookmark_manage", summary: "Manage persistent multi-kind latent vector bookmarks (vectors, subspaces, Gram matrices, SAE features, prototypes), hit traces, blobs, and lossless portable bundles.", kind: OpKind::Sync, schema: axon_ops::bookmark_manage_schema, run: axon_ops::bookmark_manage },
    OpDef { name: "bookmark_search", summary: "Read-only search and analytics over latent vector bookmarks: filtered listing, retrieval, kind-aware nearest neighbors, similarity matrices, 2D PCA, and activation trace hits.", kind: OpKind::Sync, schema: axon_ops::bookmark_search_schema, run: axon_ops::bookmark_search },
    OpDef { name: "eval_receipt", summary: "RFC-6962 dataset Merkle roots & inclusion proofs, hardened Ed25519 evaluation receipts, directed key rotation, revocation, and declarative metric policy gates.", kind: OpKind::Sync, schema: axon_ops::eval_receipt_schema, run: axon_ops::eval_receipt },
    OpDef { name: "neuron_carve", summary: "0-SGD structured MLP neuron carving with parent-anchored closed-form Ridge folding, additive Gram union, and FWHT/SRHT subspace sketching & energy routing.", kind: OpKind::Sync, schema: axon_ops::neuron_carve_schema, run: axon_ops::neuron_carve },
    OpDef { name: "quant_policy", summary: "Read-only parent -> target quantization policy matrix and container compatibility engine across SafeTensors, GGUF, LNM2, ONNX, and NPZ.", kind: OpKind::Sync, schema: axon_ops::quant_policy_schema, run: axon_ops::quant_policy },
    // ---- Hardware numeric canary, factored & streaming checkpoint spectral X-Ray, divergence, causal sweeps, & evidence bundles ----
    OpDef { name: "compute_canary", summary: "Deterministic f64-checked numeric canary for active CPU/GPU compute backends (FP32 GEMV, GEMM, and fused Q4_0 matvec).", kind: OpKind::Sync, schema: provider_ops::compute_canary_schema, run: provider_ops::compute_canary },
    OpDef { name: "xray_lora", summary: "Exact matrix-free factored QR-SVD spectral forensics for LNLR Cart-LoRA cartridges, HuggingFace PEFT/rsLoRA adapters, bank overlap matrices, and FP32-vs-packed quantization damage.", kind: OpKind::Sync, schema: xray_ops::xray_lora_schema, run: xray_ops::xray_lora },
    OpDef { name: "xray_probe", summary: "Zero-full-load checkpoint header & tensor catalog probe over local SafeTensors/GGUF or allowlisted remote HuggingFace HTTP 206 Range sources.", kind: OpKind::Sync, schema: xray_ops::xray_probe_schema, run: xray_ops::xray_probe },
    OpDef { name: "xray_diff", summary: "Streaming local or remote HTTP 206 checkpoint weight diff with canonical tensor matching, directional alpha/R², and strict coverage honesty.", kind: OpKind::Sync, schema: xray_ops::xray_diff_schema, run: xray_ops::xray_diff },
    OpDef { name: "trace_diverge", summary: "Full-dimension per-site residual divergence (L2, rel_l2, angular D, background-excess X with n>=10 null guard, full-vocab KL) between two prompts.", kind: OpKind::Sync, schema: mechinterp_ops::trace_diverge_schema, run: mechinterp_ops::trace_diverge },
    OpDef { name: "causal_sweep", summary: "Pre-committed, hash-chained causal intervention sweeps with sham bit-parity, measured restoration hash, gold-hash 4-way FIX/BREAK scoring, and receipt-only causal graph.", kind: OpKind::Sync, schema: mechinterp_ops::causal_sweep_schema, run: mechinterp_ops::causal_sweep },
    OpDef { name: "evidence_bundle", summary: "Export and independently verify RFC-6962 Merkle-hashed, optionally Ed25519-signed multi-file evidence bundles rejecting symlinks, tampering, or unmanifested files.", kind: OpKind::Sync, schema: axon_ops::evidence_bundle_schema, run: axon_ops::evidence_bundle },
];

/// Parses optional `TACHIBANA_PROVIDERS=id=url,id2=url2` env var on startup so any CLI,
/// MCP, Web, or `serve` invocation can attach local `llama-server` / vLLM / Ollama endpoints.
fn register_env_providers(registry: &crate::providers::ProviderRegistry) {
    let Ok(raw) = std::env::var("TACHIBANA_PROVIDERS") else { return };
    let api_key = std::env::var("TACHIBANA_PROVIDER_KEY").ok().filter(|s| !s.trim().is_empty());
    let supports_logprobs = std::env::var("TACHIBANA_PROVIDER_LOGPROBS")
        .ok()
        .map(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "true" | "yes"))
        .unwrap_or(false);
    let timeout_secs = std::env::var("TACHIBANA_PROVIDER_TIMEOUT_SECS")
        .ok()
        .and_then(|v| v.trim().parse::<u64>().ok())
        .filter(|&v| v > 0);
    for entry in raw.split(',').map(str::trim).filter(|s| !s.is_empty()) {
        let Some((id, url)) = entry.split_once('=') else { continue };
        let id = id.trim();
        let url = url.trim();
        if id.is_empty()
            || id == "native"
            || crate::providers::openai::validate_provider_url(url).is_err()
        {
            continue;
        }
        let mut cfg = crate::providers::openai::OpenAiProviderConfig::new(id, url);
        cfg.api_key = api_key.clone();
        cfg.supports_logprobs = supports_logprobs;
        if let Some(t) = timeout_secs {
            cfg.timeout_secs = t;
        }
        if let Ok(p) = crate::providers::openai::OpenAiHttpProvider::new(cfg) {
            registry.register(Arc::new(p));
        }
    }
}

pub fn find_op(name: &str) -> Option<&'static OpDef> {
    OPS.iter().find(|o| o.name == name)
}

/// Runs an op by name. Counts as activity for `bench`'s `contended` flag.
///
/// The common `mem_guard` argument is taken off here: it is the invocation override of a
/// sync op and the job override of a job op (see `guard`). A job op that was not started by
/// the job manager (the CLI runs it inline) is admitted here with the same plan the manager
/// would use, so there is one admission rule for jobs. A governor refusal comes back as
/// `guard::ResourceRefused`; a warning as `resource_warning` on the result.
///
/// Settings act here and nowhere else: before the op runs, arguments the caller left out
/// are filled from the context's settings (`settings::Settings::fill`), and a result that
/// settings touched carries a `settings` block saying which file, which profile and what
/// was applied. A context on built-in settings (every one that was not handed others)
/// fills nothing and adds nothing.
pub fn run_op(ctx: &Ctx, name: &str, arguments: Value, ctl: &JobCtl) -> Result<Value> {
    let op = find_op(name).ok_or_else(|| bad(format!("unknown operation {name:?}")))?;
    run_def(ctx, op, arguments, ctl)
}

/// As `run_op`, for an operation definition in hand. The CLI and the MCP server only ever
/// look operations up by name in `OPS`; the job manager runs the definition it was given
/// (`JobManager::submit`), which is how a test runs an operation that is not registered.
pub fn run_def(ctx: &Ctx, op: &OpDef, mut arguments: Value, ctl: &JobCtl) -> Result<Value> {
    let mem_guard = guard::take_mem_guard(&mut arguments)?;
    guard::check_outputs(ctx, op, &arguments)?;
    let applied = ctx.fill_call(op, &mut arguments);
    let ov = guard::overrides_for(ctx, op, ctl, mem_guard);
    let _guard = ctx.enter(op.name);
    let _frame = guard::enter(ov.clone(), op.kind == OpKind::Job);
    let _hold = if op.kind == OpKind::Job && !ctl.is_prepaid() { guard::admit(ctx, &guard::plan_for(ctx, op, &arguments), &ov)? } else { Vec::new() };
    let mut result = (op.run)(ctx, arguments, ctl)?;
    if op.kind == OpKind::Job {
        if let Some(o) = result.as_object_mut() {
            let st = ctx.governor.status();
            o.insert("oversubscribed".into(), json!(st.system.cores.map(|c| st.threads_active > c).unwrap_or(false)));
        }
    }
    if let Some(applied) = applied {
        ctx.report_settings(op, &ov, applied, &mut result);
    }
    guard::attach_warnings(&mut result, guard::take_warnings());
    Ok(result)
}

/// The argument a filled call carries from `Ctx::prefill` to `run_def`: the number of the
/// record of what was filled. It is taken off before the op sees its arguments; one that
/// names no record is left in place, and the op refuses it as any unknown argument.
pub const SETTINGS_TICKET: &str = "__settings_ticket";

/// The ops that report the settings themselves: nothing is filled into them and their
/// results carry no `settings` block.
fn is_settings_op(op: &str) -> bool {
    matches!(op, "settings_get" | "settings_set" | "settings_write" | "settings_profile")
}

/// An op's argument schema as callers see it: its own, plus the common `mem_guard`.
pub fn op_schema(op: &OpDef) -> Value {
    guard::op_schema(op)
}

// ---- shared context ----------------------------------------------------------------------

pub(crate) use crate::hash::hash_bytes;
pub use crate::hash::FileHash;

/// SHA-256 and size of a file the context depends on (the tokenizer, a model's weights).
fn hash_file(path: &Path) -> Result<FileHash> {
    crate::hash::hash_file(path).with_context(|| format!("opening {}", path.display()))
}

/// The models root, the tokenizer, the model cache, the job manager, the chat sessions and
/// the loaded adapters.
pub struct Ctx {
    pub root: PathBuf,
    pub tok: Arc<Tokenizer>,
    pub tok_hash: FileHash,
    entries: Mutex<Vec<Entry>>,
    /// model directory -> loaded model and its governor reservation
    cache: Mutex<HashMap<PathBuf, Cached>>,
    /// One lock per model directory, so two callers never load the same model twice.
    loading: Mutex<HashMap<PathBuf, Arc<Mutex<()>>>>,
    use_clock: AtomicU64,
    /// The memory governor every load, session and job is admitted by.
    pub governor: Governor,
    /// The session scope of this context: one CLI process, or the default for callers
    /// that bring no scope of their own.
    pub session: SessionScope,
    hashes: Mutex<HashMap<PathBuf, (Option<SystemTime>, FileHash)>>,
    pub jobs: jobs::JobManager,
    pub chats: chat_ops::ChatTable,
    pub envs: chat_lab_ops::EnvTable,
    /// The loaded LNLR adapters, each with a governor reservation keyed by its path.
    pub adapters: lora_ops::AdapterTable,
    /// Ops started so far, and ops running now (for `bench`'s `contended`).
    started: AtomicU64,
    in_flight: AtomicUsize,
    /// `bench {exclusive}`: one exclusive benchmark measures at a time; the others wait
    /// here and are not counted as company.
    exclusive_lane: Mutex<()>,
    exclusive_waiting: AtomicUsize,
    exclusive_started: AtomicU64,
    /// Which shell runs the ops (`cli`, `mcp`): recorded as the `source` of a flag.
    origin: OnceLock<&'static str>,
    /// The settings of this run: built-in unless the front end handed others in
    /// (`set_settings`). Session values (`settings_set`) live in them.
    settings: RwLock<Settings>,
    /// `--settings-write`: `settings_write` may write the protected file.
    settings_write: AtomicBool,
    /// The settings file the TUI reads, which `settings_write` refuses to write.
    protected_settings: Mutex<Option<PathBuf>>,
    /// What `prefill` filled, by ticket, until `run_def` collects it.
    tickets: Mutex<HashMap<u64, Applied>>,
    next_ticket: AtomicU64,
    /// The event stream of this context, the calls in flight on it and the memory-guard
    /// scopes of its clients. `Ctx::call` (in `crate::bus`) is the door every front end
    /// but the CLI calls through.
    pub bus: Arc<Bus>,
    /// The runs of the playground and the arena (`run_start` and friends).
    pub runs: crate::runs::RunTable,
    /// Production authentication, RBAC/ACL, path sandbox, budgets, and audit log.
    pub auth: Arc<crate::auth::AuthManager>,
    /// Multi-node cluster federation registry, remote dispatch, and broadcast engine.
    pub cluster: Arc<crate::cluster::ClusterManager>,
    /// Autonomous agent playbook runner and structured artifact registry.
    pub harness: Arc<crate::harness::HarnessManager>,
    /// Lab visual DAG workflow compositor library and parallel wave scheduler.
    pub workflows: Arc<crate::workflow::WorkflowManager>,
    /// TachibanaScript interpreter, stateful Jupyter-style notebook kernels, and notebook library.
    pub scripts: Arc<crate::script::ScriptManager>,
    /// Built-in cron, interval, and one-shot timer scheduler for workflows, scripts, playbooks, and ops.
    pub scheduler: Arc<crate::scheduler::SchedulerManager>,
    /// Native + external inference provider registry (tachibana-core, OpenAI HTTP+SSE, Sidecar, optional FFI).
    pub providers: Arc<crate::providers::ProviderRegistry>,
    /// Lease-bounded steering guard enforcing consent, relative-norm dose bounds, cooldowns, and Tier-4 latches.
    pub steer_guard: Mutex<crate::steer::guard::SteeringGuard>,
    /// Error recorded if the default steering audit log failed to open at context startup.
    pub audit_init_error: Option<String>,
    /// Stateful 4-tier in-stream relief valve and periodic token-loop detector paired with `steer_guard`.
    pub relief_valve: Mutex<crate::steer::guard::ReliefValve>,
    /// Per-principal rolling windowed dual-label interoception summarizers keyed by principal ID.
    pub interoception: Mutex<HashMap<String, crate::steer::guard::InteroceptionWindow>>,
    /// Zero-waste node sleep/wake and passive-probe power lifecycle state machine.
    pub node_lifecycle: Mutex<crate::gpu_guard::NodeLifecycle>,
    /// Whether `node_lifecycle` has been explicitly activated by a managed node in this context.
    node_lifecycle_managed: AtomicBool,
    /// Weak self-reference populated in `Ctx::open_with_clock` so ops like `cluster_dispatch`,
    /// `harness_run`, and `workflow_run` can invoke nested `Ctx::call` cleanly.
    self_ref: OnceLock<Weak<Ctx>>,
}

struct Cached {
    mtime: Option<SystemTime>,
    model: Arc<Model>,
    /// Keyed by the model directory: shared with every job plan naming the model.
    hold: Vec<Reservation>,
    resident_bytes: u64,
    last_used: u64,
    id: String,
}

impl Cached {
    /// The resident bytes the governor may credit when this entry is dropped: all of them
    /// when the load was admitted as fitting and the cache is the reservation's only holder,
    /// none when it was forced past the guard or a job still holds the same keyed entry.
    fn creditable(&self) -> u64 {
        // a job that named the model shares the keyed entry: while it does, the entry stays
        // on the books as resident, so nothing is credited
        let sole = |r: &Reservation| r.info().map(|i| i.holders == 1).unwrap_or(false);
        if self.hold.first().map(|r| r.fitted() && sole(r)).unwrap_or(false) {
            self.resident_bytes
        } else {
            0
        }
    }
}

/// Session reservations held for as long as the sessions live. Empty when the enclosing
/// job already reserved them.
pub struct SessionHold {
    _reservations: Vec<Reservation>,
}

impl SessionHold {
    /// Bytes this hold has on the governor's books (0 inside a job that reserved them).
    pub fn bytes(&self) -> u64 {
        self._reservations.iter().map(|r| r.bytes()).sum()
    }

    /// Whether every reservation of the hold was admitted as fitting (false for an empty
    /// hold): only then is freeing its memory credited with the governor.
    pub fn fitted(&self) -> bool {
        !self._reservations.is_empty() && self._reservations.iter().all(|r| r.fitted())
    }
}

pub struct OpGuard<'a> {
    ctx: &'a Ctx,
}

impl Drop for OpGuard<'_> {
    fn drop(&mut self) {
        self.ctx.in_flight.fetch_sub(1, Ordering::SeqCst);
    }
}

/// Ops that only read state (jobs, the books, a ledger, the event stream, the tables of a
/// front end, a run) do not disturb a benchmark: they are not counted as company for
/// `bench`'s `contended`, and `bench {exclusive}` does not wait for them.
fn is_passive(op: &str) -> bool {
    matches!(
        op,
        "job_status"
            | "job_cancel"
            | "jobs"
            | "resources"
            | "resources_policy"
            | "resources_preflight"
            | "models_loaded"
            | "flags_list"
            | "flags_get"
            | "adapters"
            | "adapter_route"
            | "events"
            | "describe"
            | "run_state"
            | "run_plan"
            | "prompts"
            | "fs_list"
            | "form_load"
            | "result_view"
            | "auth_whoami"
            | "auth_users"
            | "auth_keys"
            | "audit_log"
            | "cluster_nodes"
            | "providers"
            | "harness_status"
            | "harness_list"
            | "artifacts_list"
            | "artifact_read"
            | "workflow_list"
            | "workflow_load"
            | "workflow_status"
            | "workflow_validate"
            | "data_transform"
            | "prompt_template"
            | "script_compile"
            | "notebook_list"
            | "notebook_load"
            | "schedule_list"
            | "interocept"
            | "hybrid_anatomy"
            | "gpu_guard_status"
            | "bookmark_search"
            | "quant_policy"
            | "compute_canary"
            | "xray_lora"
            | "xray_probe"
            | "xray_diff"
    ) || is_settings_op(op)
}

static STEERING_AUDIT_SEQ: AtomicU64 = AtomicU64::new(1);

/// Opens the default fail-closed hash-chained steering audit log for a `Ctx`.
///
/// Honors `TACHIBANA_STEERING_AUDIT_LOG` when set. For checked-in test fixtures
/// (`tests/fixtures/...`), allocates an isolated temp-dir log so fixtures stay clean and
/// parallel tests never contend on a shared chain. For writable production roots, uses
/// `<root>/.tachibana/steering_audit.jsonl`; read-only roots or open errors return `Err`
/// so startup logs `tracing::warn!` and exposes `audit_init_error` honestly.
fn open_default_steering_audit_log(root: &Path) -> Result<crate::steer::guard::HashChainAuditLog> {
    if let Some(env_path) = std::env::var_os("TACHIBANA_STEERING_AUDIT_LOG") {
        let p = PathBuf::from(env_path);
        if !p.as_os_str().is_empty() {
            return crate::steer::guard::HashChainAuditLog::open(&p, true).with_context(|| {
                format!(
                    "opening TACHIBANA_STEERING_AUDIT_LOG at {}",
                    p.display()
                )
            });
        }
    }
    let is_fixture_root = root.components().any(|c| {
        matches!(
            c.as_os_str().to_str(),
            Some("fixtures") | Some("root_tiny")
        )
    });
    if is_fixture_root {
        let seq = STEERING_AUDIT_SEQ.fetch_add(1, Ordering::Relaxed);
        let p = std::env::temp_dir().join(format!(
            "tachibana-steering-audit-{}-{seq}.jsonl",
            std::process::id()
        ));
        return crate::steer::guard::HashChainAuditLog::open(&p, true)
            .with_context(|| format!("opening fixture steering audit log at {}", p.display()));
    }
    match std::fs::metadata(root) {
        Ok(m) if m.permissions().readonly() => {
            return Err(anyhow!(
                "models root {} is read-only; steering audit log cannot be initialized (set TACHIBANA_STEERING_AUDIT_LOG to a writable path)",
                root.display()
            ));
        }
        Err(err) => {
            return Err(anyhow!(
                "inspecting models root {} for steering audit log failed: {err}",
                root.display()
            ));
        }
        Ok(_) => {}
    }
    let candidate = root.join(".tachibana").join("steering_audit.jsonl");
    crate::steer::guard::HashChainAuditLog::open(&candidate, true)
        .with_context(|| format!("opening default steering audit log at {}", candidate.display()))
}

impl Ctx {
    pub fn open(root: PathBuf) -> Result<Arc<Self>> {
        Self::open_with(root, resources::global().clone())
    }

    /// As `open`, with another governor (tests use one over a `resources::FixedProbe`).
    pub fn open_with(root: PathBuf, governor: Governor) -> Result<Arc<Self>> {
        Self::open_with_clock(root, governor, Arc::new(bus::SystemClock::new()))
    }

    /// As `open_with`, with the clock the bus stamps events with and paces by (tests use a
    /// `bus::ManualClock`, so that nothing depends on real time).
    pub fn open_with_clock(root: PathBuf, governor: Governor, clock: Arc<dyn bus::Clock>) -> Result<Arc<Self>> {
        if !root.is_dir() {
            return Err(bad(format!("models root {} does not exist (use --root or LAIN_MODELS_ROOT)", root.display())));
        }
        let tok_path = root.join("tokenizers").join("lain16k.tok");
        let tok = Arc::new(Tokenizer::load(&tok_path)?);
        let tok_hash = hash_file(&tok_path)?;
        let entries = registry::scan(&root, Some(tok.vocab_size()))?;
        let providers = Arc::new(crate::providers::ProviderRegistry::with_native(&root));
        register_env_providers(&providers);
        let mut steer_guard = crate::steer::guard::SteeringGuard::new(
            crate::steer::guard::GuardPolicy::default(),
        );
        let audit_init_error = match open_default_steering_audit_log(&root) {
            Ok(audit_log) => {
                steer_guard.attach_audit_log(audit_log);
                None
            }
            Err(err) => {
                let msg = format!("{err:#}");
                tracing::warn!(
                    "failed to initialize steering audit log (fail-closed steering engage will remain blocked): {msg}"
                );
                Some(msg)
            }
        };
        let ctx = Arc::new(Self {
            root,
            tok,
            tok_hash,
            entries: Mutex::new(entries),
            cache: Mutex::new(HashMap::new()),
            loading: Mutex::new(HashMap::new()),
            use_clock: AtomicU64::new(0),
            session: governor.session("context"),
            governor,
            hashes: Mutex::new(HashMap::new()),
            jobs: jobs::JobManager::default(),
            chats: chat_ops::ChatTable::default(),
            envs: chat_lab_ops::EnvTable::default(),
            adapters: lora_ops::AdapterTable::default(),
            started: AtomicU64::new(0),
            in_flight: AtomicUsize::new(0),
            exclusive_lane: Mutex::new(()),
            exclusive_waiting: AtomicUsize::new(0),
            exclusive_started: AtomicU64::new(0),
            origin: OnceLock::new(),
            settings: RwLock::new(Settings::builtin()),
            settings_write: AtomicBool::new(false),
            protected_settings: Mutex::new(None),
            tickets: Mutex::new(HashMap::new()),
            next_ticket: AtomicU64::new(1),
            bus: Bus::new(clock),
            runs: crate::runs::RunTable::default(),
            auth: Arc::new(crate::auth::AuthManager::new_in_memory()),
            cluster: Arc::new(crate::cluster::ClusterManager::default()),
            harness: Arc::new(crate::harness::HarnessManager::default()),
            workflows: Arc::new(crate::workflow::WorkflowManager::default()),
            scripts: Arc::new(crate::script::ScriptManager::default()),
            scheduler: Arc::new(crate::scheduler::SchedulerManager::default()),
            providers,
            steer_guard: Mutex::new(steer_guard),
            audit_init_error,
            relief_valve: Mutex::new(crate::steer::guard::ReliefValve::new(
                crate::steer::guard::ReliefConfig::default(),
            )),
            interoception: Mutex::new(HashMap::new()),
            node_lifecycle: Mutex::new(crate::gpu_guard::NodeLifecycle::default()),
            node_lifecycle_managed: AtomicBool::new(false),
            self_ref: OnceLock::new(),
        });
        let _ = ctx.self_ref.set(Arc::downgrade(&ctx));
        Ok(ctx)
    }

    /// Enforces `self.steer_guard` kill-switch and Tier-4 session latch before any
    /// activation-editing or live-steering operation.
    pub(crate) fn enforce_steer_guard(&self) -> Result<()> {
        let guard = self.steer_guard.lock().unwrap_or_else(|p| p.into_inner());
        if guard.session_latched_tier4 || !guard.steering_mutation_enabled {
            return Err(forbidden(
                "steering/activation editing blocked by steer_guard (Tier-4 session latch or mutation kill-switch active)",
            ));
        }
        Ok(())
    }

    /// Marks `node_lifecycle` as actively managed by a local node controller.
    pub fn mark_node_lifecycle_managed(&self) {
        self.node_lifecycle_managed.store(true, Ordering::Relaxed);
    }

    /// Returns `true` if `node_lifecycle` has been explicitly activated by a managed node.
    pub fn is_node_lifecycle_managed(&self) -> bool {
        self.node_lifecycle_managed.load(Ordering::Relaxed)
    }

    /// Upgrades the context's internal weak self-reference to an `Arc<Ctx>`.
    pub fn self_arc(&self) -> Option<Arc<Self>> {
        self.self_ref.get().and_then(|w| w.upgrade())
    }

    /// As `open_with`, on the given settings (`set_settings`).
    pub fn open_with_settings(root: PathBuf, governor: Governor, settings: Settings) -> Result<Arc<Self>> {
        let ctx = Self::open_with(root, governor)?;
        ctx.set_settings(settings);
        Ok(ctx)
    }

    /// The settings of this run (a copy).
    pub fn settings(&self) -> Settings {
        self.settings.read().unwrap_or_else(|p| p.into_inner()).clone()
    }

    /// Reads the settings of this run in place, without copying them.
    pub fn read_settings<R>(&self, read: impl FnOnce(&Settings) -> R) -> R {
        read(&self.settings.read().unwrap_or_else(|p| p.into_inner()))
    }

    /// Makes `settings` the settings of this run: arguments left out are filled from them,
    /// `default_threads` follows `threads.default`, and what they say about the memory
    /// guard is handed to this context's governor, below the environment.
    pub fn set_settings(&self, settings: Settings) {
        let layer = settings.governor_layer();
        *self.settings.write().unwrap_or_else(|p| p.into_inner()) = settings;
        self.governor.apply_settings(layer);
        self.jobs.wake();
    }

    /// Changes the settings of this run in place (a session value, a profile picked in the
    /// TUI), then hands the governor what they now say.
    pub fn update_settings<R>(&self, change: impl FnOnce(&mut Settings) -> R) -> R {
        let (out, layer) = {
            let mut st = self.settings.write().unwrap_or_else(|p| p.into_inner());
            let out = change(&mut st);
            (out, st.governor_layer())
        };
        self.governor.apply_settings(layer);
        self.jobs.wake();
        out
    }

    /// `--settings-write`: lets `settings_write` write the protected settings file.
    pub fn allow_settings_write(&self, allow: bool) {
        self.settings_write.store(allow, Ordering::SeqCst);
    }

    pub fn settings_write_allowed(&self) -> bool {
        self.settings_write.load(Ordering::SeqCst)
    }

    /// Names the settings file the TUI reads, which `settings_write` then refuses to write
    /// unless `allow_settings_write` was called. The binary sets it for every headless
    /// run; a context nobody told has none.
    pub fn protect_settings_file(&self, path: Option<PathBuf>) {
        *self.protected_settings.lock().unwrap_or_else(|p| p.into_inner()) = path;
    }

    pub fn protected_settings_file(&self) -> Option<PathBuf> {
        self.protected_settings.lock().unwrap_or_else(|p| p.into_inner()).clone()
    }

    fn cores(&self) -> usize {
        self.governor.system().cores.or_else(|| std::thread::available_parallelism().ok().map(|n| n.get())).unwrap_or(1)
    }

    /// Fills the arguments a caller left out from this run's settings, ahead of `run_op`:
    /// for a front end that needs the filled arguments before the op runs (the MCP server
    /// plans a job's memory from them). What was filled travels with the arguments
    /// (`SETTINGS_TICKET`) and is reported by the op's result as if `run_op` had filled it.
    pub fn prefill(&self, op: &OpDef, arguments: &mut Value) {
        if is_settings_op(op.name) || !arguments.is_object() {
            return;
        }
        let applied = {
            let st = self.settings.read().unwrap_or_else(|p| p.into_inner());
            if st.is_plain() {
                return;
            }
            st.fill_on(op, arguments, &|| self.cores())
        };
        if !applied.is_empty() {
            // unique in this process, and not a number a caller would send by chance
            let ticket = (self.next_ticket.fetch_add(1, Ordering::SeqCst) << 32) | (draw_seed() & 0xffff_ffff);
            self.tickets.lock().unwrap_or_else(|p| p.into_inner()).insert(ticket, applied);
            arguments[SETTINGS_TICKET] = json!(ticket);
        }
    }

    /// The fill step of `run_def`. `None` when settings have no part in this call.
    fn fill_call(&self, op: &OpDef, arguments: &mut Value) -> Option<Applied> {
        if is_settings_op(op.name) {
            return None;
        }
        // what `prefill` filled for this call already
        let earlier = match arguments.get(SETTINGS_TICKET).and_then(|t| t.as_u64()) {
            Some(t) => self.tickets.lock().unwrap_or_else(|p| p.into_inner()).remove(&t),
            None => None,
        };
        if earlier.is_some() {
            if let Some(o) = arguments.as_object_mut() {
                o.remove(SETTINGS_TICKET);
            }
        }
        let st = self.settings.read().unwrap_or_else(|p| p.into_inner());
        if st.is_plain() && earlier.is_none() {
            return None;
        }
        let mut applied = st.fill_on(op, arguments, &|| self.cores());
        if let Some(e) = earlier {
            applied.merge(e);
        }
        Some(applied)
    }

    /// Adds the `settings` block to a result: what was filled, and the settings in force
    /// that are not arguments (`settings::START_KEYS`), each only when the settings value
    /// is the one that holds for this call.
    fn report_settings(&self, op: &OpDef, ov: &Overrides, mut applied: Applied, result: &mut Value) {
        let st = self.settings();
        // the default thread count, for an op that has no thread argument of its own
        let schema = (op.schema)();
        let has_threads = ["threads", "workers"].iter().any(|n| schema.get("properties").map(|p| p.get(*n).is_some()).unwrap_or(false));
        if !has_threads {
            if let Some((v, src)) = st.explicit(settings::key::THREADS) {
                applied.note(settings::key::THREADS, v, &src);
            }
        }
        // the memory guard: the policy when it is the settings' that decided, the headroom
        // and the safety factor unless the environment fixed them
        let (policy, scope) = self.governor.effective_policy(ov);
        if matches!(scope, resources::Scope::Profile | resources::Scope::Settings) {
            applied.note(settings::key::MEM_POLICY, json!(policy.label()), &Source::Saved);
        }
        let (layer, env_fixed) = (self.governor.settings_layer(), self.governor.env_fixed());
        if let (false, Some(mb)) = (env_fixed.0, layer.headroom_mb) {
            applied.note(settings::key::MEM_HEADROOM_MB, json!(mb), &Source::Saved);
        }
        if let (false, Some(f)) = (env_fixed.1, layer.safety) {
            applied.note(settings::key::MEM_SAFETY, json!(f), &Source::Saved);
        }
        // the models root, unless --root or the environment named it
        if let (v, Source::Profile(_) | Source::Saved) = st.lookup(settings::key::MODELS_ROOT) {
            applied.note(settings::key::MODELS_ROOT, v, &Source::Saved);
        }
        if let (Some(block), Some(o)) = (st.block(&applied), result.as_object_mut()) {
            o.insert("settings".into(), block);
        }
    }

    /// Names the shell this context serves (`"cli"`, `"mcp"`); the first call wins. A call
    /// through the bus names its own door (`bus::Caller::origin`), which outranks this:
    /// one context can serve a TUI and a web server at once.
    pub fn set_origin(&self, origin: &'static str) {
        let _ = self.origin.set(origin);
    }

    /// The door the op running on this thread was called through: the caller's origin
    /// (`tui`, `web`, `mcp`, `cli`) when the call came through the bus, else the shell this
    /// context serves (`set_origin`), else `ops` for a direct library caller. It is the
    /// `source` of a flag.
    pub fn origin(&self) -> &'static str {
        bus::origin().or_else(|| self.origin.get().copied()).unwrap_or("ops")
    }

    /// The graceful stop every front end shares: cancels the calls in flight and every
    /// job, then waits up to 1.5 s for running jobs to record that.
    pub fn shutdown(&self) {
        self.bus.cancel_all();
        self.runs.shutdown();
        self.jobs.cancel_all();
        let deadline = std::time::Instant::now() + std::time::Duration::from_millis(1500);
        for job in self.jobs.list() {
            let left = deadline.saturating_duration_since(std::time::Instant::now());
            if !job.state().finished() && !left.is_zero() {
                self.jobs.wait(&job, left);
            }
        }
    }

    fn enter(&self, op: &str) -> Option<OpGuard<'_>> {
        if is_passive(op) {
            return None;
        }
        self.started.fetch_add(1, Ordering::SeqCst);
        self.in_flight.fetch_add(1, Ordering::SeqCst);
        Some(OpGuard { ctx: self })
    }

    /// Blocks until this op is the only one running, other exclusive waiters aside, and
    /// returns the lane guard to hold while measuring. Exclusive callers take turns, so two
    /// of them never wait on each other. Nothing else is held back.
    pub fn exclusive(&self, ctl: &JobCtl) -> Result<std::sync::MutexGuard<'_, ()>> {
        struct Waiting<'a>(&'a AtomicUsize);
        impl Drop for Waiting<'_> {
            fn drop(&mut self) {
                self.0.fetch_sub(1, Ordering::SeqCst);
            }
        }
        self.exclusive_waiting.fetch_add(1, Ordering::SeqCst);
        self.exclusive_started.fetch_add(1, Ordering::SeqCst);
        let waiting = Waiting(&self.exclusive_waiting);
        let lane = loop {
            ctl.check()?;
            match self.exclusive_lane.try_lock() {
                Ok(g) => break g,
                Err(std::sync::TryLockError::Poisoned(p)) => break p.into_inner(),
                Err(std::sync::TryLockError::WouldBlock) => std::thread::sleep(std::time::Duration::from_millis(10)),
            }
        };
        drop(waiting);
        // wait for everything that is not itself queued for the lane
        while self.in_flight.load(Ordering::SeqCst).saturating_sub(self.exclusive_waiting.load(Ordering::SeqCst)) > 1 {
            ctl.check()?;
            std::thread::sleep(std::time::Duration::from_millis(10));
        }
        Ok(lane)
    }

    /// (ops started so far, ops running now), leaving out exclusive benchmarks that are
    /// only queued for their turn: they are not company for a measurement.
    pub fn busy(&self) -> (u64, usize) {
        let started = self.started.load(Ordering::SeqCst).saturating_sub(self.exclusive_started.load(Ordering::SeqCst));
        (started, self.in_flight.load(Ordering::SeqCst).saturating_sub(self.exclusive_waiting.load(Ordering::SeqCst)))
    }

    /// (ops started so far, ops running now).
    pub fn activity(&self) -> (u64, usize) {
        (self.started.load(Ordering::SeqCst), self.in_flight.load(Ordering::SeqCst))
    }

    /// Re-reads `manifest.json` and `<root>/models`.
    ///
    /// Publishes `rescanned {count}` on the topic `models` when the list of models (their
    /// ids, directories or whether each can be run) is not the one before. A rescan that
    /// finds the same models publishes nothing, so a front end may re-read `models` on
    /// the event without a loop.
    pub fn rescan(&self) -> Result<Vec<Entry>> {
        let entries = registry::scan(&self.root, Some(self.tok.vocab_size()))?;
        let key = |list: &[Entry]| list.iter().map(|e| (e.id.clone(), e.dir.clone(), e.runnable())).collect::<Vec<_>>();
        let changed = {
            let mut held = self.entries.lock().unwrap_or_else(|p| p.into_inner());
            let changed = key(&held) != key(&entries);
            *held = entries.clone();
            changed
        };
        if changed {
            self.bus.publish(bus::TOPIC_MODELS, "rescanned", json!({"count": entries.len()}));
        }
        Ok(entries)
    }

    pub fn entries(&self) -> Vec<Entry> {
        self.entries.lock().unwrap_or_else(|p| p.into_inner()).clone()
    }

    /// Returns `true` when `reference` addresses a model on a registered external
    /// (non-native) inference provider using `provider_id:model_id` syntax.
    pub fn is_external_model(&self, reference: &str) -> bool {
        if let Some((pid, mid)) = reference.split_once(':') {
            !pid.is_empty() && pid != "native" && !mid.is_empty() && self.providers.get(pid).is_some()
        } else {
            false
        }
    }

    /// Registers one or more `ID=URL` external OpenAI-compatible / `llama-server` providers.
    pub fn register_provider_specs(
        &self,
        specs: &[String],
        api_key: Option<String>,
        supports_logprobs: bool,
        timeout_secs: Option<u64>,
    ) -> Result<()> {
        for spec in specs {
            let Some((id, url)) = spec.split_once('=') else {
                return Err(bad(format!("--provider must be ID=URL (e.g. llama=http://127.0.0.1:8080), got {spec:?}")));
            };
            let id = id.trim();
            let url = url.trim();
            if id.is_empty() || id == "native" || id.contains(':') {
                return Err(bad(format!("invalid provider id {id:?}")));
            }
            crate::providers::openai::validate_provider_url(url).map_err(|e| bad(format!("{e:#}")))?;
            let mut cfg = crate::providers::openai::OpenAiProviderConfig::new(id, url);
            cfg.api_key = api_key.clone().filter(|k| !k.trim().is_empty());
            cfg.supports_logprobs = supports_logprobs;
            if let Some(t) = timeout_secs {
                cfg.timeout_secs = t.max(1);
            }
            self.providers.register(Arc::new(crate::providers::openai::OpenAiHttpProvider::new(cfg)?));
        }
        Ok(())
    }

    /// Resolves a model reference: an existing directory containing `config.json`, else an
    /// ID under `<root>/models`.
    pub fn resolve(&self, reference: &str) -> Result<Entry> {
        if reference.is_empty() {
            return Err(bad("model reference is empty"));
        }
        if self.is_external_model(reference) {
            if let Ok(model) = self.providers.resolve_and_load(reference) {
                let d = model.descriptor();
                return Err(crate::providers::CapabilityError::new(
                    &d.provider_id,
                    &d.id,
                    crate::providers::Capability::WhiteBoxProbes,
                    d.capabilities,
                )
                .into());
            }
        }
        let check_dir_allowed = |dir: &Path| -> Result<()> {
            if let Some(caller) = bus::caller() {
                if !caller.principal.paths.unrestricted {
                    caller.principal.paths.check_read(dir, &self.root)?;
                }
            }
            Ok(())
        };
        let as_dir = registry::expand_home(reference);
        if as_dir.is_dir() && as_dir.join("config.json").is_file() {
            check_dir_allowed(&as_dir)?;
            return Ok(registry::inspect_dir(&as_dir, Some(self.tok.vocab_size())));
        }
        if let Some(e) = self.entries.lock().unwrap_or_else(|p| p.into_inner()).iter().find(|e| e.id == reference) {
            check_dir_allowed(&e.dir)?;
            return Ok(e.clone());
        }
        // a model exported since the last scan
        let found = self.rescan()?.into_iter().find(|e| e.id == reference).ok_or_else(|| {
            bad(format!(
                "no model {reference:?}: not a directory with config.json and not an ID under {}",
                self.root.join("models").display()
            ))
        })?;
        check_dir_allowed(&found.dir)?;
        Ok(found)
    }

    /// Resolves and loads (or returns the cached) model. A model whose `model.safetensors`
    /// changed on disk is reloaded. An unsupported model is an error naming the reason.
    pub fn model(&self, reference: &str) -> Result<(Entry, Arc<Model>)> {
        let e = self.resolve(reference)?;
        let m = self.load(&e)?;
        Ok((e, m))
    }

    /// Loads a model, or returns the cached one, under the overrides in force on this
    /// thread (`guard::current`). See `load_with`.
    pub fn load(&self, e: &Entry) -> Result<Arc<Model>> {
        self.load_with(e, &guard::current())
    }

    fn cached(&self, e: &Entry, mtime: Option<SystemTime>) -> Option<Arc<Model>> {
        let mut cache = self.cache.lock().unwrap_or_else(|p| p.into_inner());
        let c = cache.get_mut(&e.dir)?;
        if c.mtime != mtime {
            return None;
        }
        c.last_used = self.use_clock.fetch_add(1, Ordering::Relaxed) + 1;
        Some(c.model.clone())
    }

    /// Loads a model through the governor. The plan (resident weights, keyed by the model
    /// directory so a shared model counts once, plus the transient load buffer) is made
    /// from `config.json` and the safetensors header before anything else is read. When
    /// the plan is refused, cached models nobody else holds are evicted, least recently
    /// used first, and it is tried again; a refusal that remains is `ResourceRefused`.
    pub fn load_with(&self, e: &Entry, ov: &Overrides) -> Result<Arc<Model>> {
        if let Support::Unsupported(why) = &e.support {
            return Err(anyhow!("model {} is unsupported: {why}", e.id));
        }
        let weights = e.dir.join("model.safetensors");
        let mtime = std::fs::metadata(&weights).and_then(|m| m.modified()).ok();
        if let Some(m) = self.cached(e, mtime) {
            return Ok(m);
        }
        let gate = self.loading.lock().unwrap_or_else(|p| p.into_inner()).entry(e.dir.clone()).or_default().clone();
        let _loading = gate.lock().unwrap_or_else(|p| p.into_inner());
        if let Some(m) = self.cached(e, mtime) {
            return Ok(m);
        }
        // a stale entry (the file changed on disk) gives its reservation back first
        self.cache.lock().unwrap_or_else(|p| p.into_inner()).remove(&e.dir);
        let est = resources::estimate_model(&e.dir).with_context(|| format!("estimating {}", e.id))?;
        let plan = Plan::new(format!("load {}", e.id)).model(&est).load_buffer(&est);
        // 0: nothing tried; 1: idle models evicted, asked again at once (their bytes are
        // credited); 2: asked a last time after one probe interval
        let mut evicted = 0u8;
        let mut hold = loop {
            match self.governor.admit(&plan, ov).into_result() {
                Ok((verdict, reservations)) => {
                    if let resources::Verdict::Warn { report } = &verdict {
                        guard::note_warning(report);
                    }
                    break reservations;
                }
                Err(verdict) => {
                    // evict only when it can help: the idle models must cover the shortfall,
                    // so a request that cannot fit does not flush the cache for nothing
                    let short = verdict.report().shortfall_bytes.unwrap_or(u64::MAX);
                    match evicted {
                        0 => {
                            if self.evict_for(short) == 0 {
                                return Err(guard::refused(verdict.report().clone()));
                            }
                            // the evicted bytes are credited by the governor
                            // (`credit_released`), so the next ask can use them at once
                            self.jobs.wake();
                        }
                        // the credit did not cover it (credit switched off, or the OS number
                        // unknown when the models went): freed memory shows in the OS
                        // numbers at the next sample, so let one go by and ask a last time
                        1 => std::thread::sleep(std::time::Duration::from_millis(self.governor.config().probe_ttl_ms + 30)),
                        _ => return Err(guard::refused(verdict.report().clone())),
                    }
                    evicted += 1;
                }
            }
        };
        // a call through the bus says which model it is waiting for
        bus::publish_to_call("loading", json!({"model_id": e.id}));
        let m = Arc::new(Model::load(&e.dir).with_context(|| format!("loading {}", e.id))?);
        // the load buffer is gone; the weights are now really allocated
        hold.truncate(1);
        if let Some(r) = hold.first() {
            r.mark_resident();
        }
        let last_used = self.use_clock.fetch_add(1, Ordering::Relaxed) + 1;
        self.cache
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .insert(e.dir.clone(), Cached { mtime, model: m.clone(), hold, resident_bytes: est.resident_bytes, last_used, id: e.id.clone() });
        self.jobs.wake();
        Ok(m)
    }

    pub fn is_cached(&self, e: &Entry) -> bool {
        self.cache.lock().unwrap_or_else(|p| p.into_inner()).contains_key(&e.dir)
    }

    /// Evicts cached models nobody else holds, least recently used first, until at least
    /// `need` resident bytes are freed. Evicts nothing, and returns 0, when all of them
    /// together would not free that much. The freed bytes are credited with the governor.
    fn evict_for(&self, need: u64) -> u64 {
        // the OS number before anything is freed: the credit is measured against it
        let mark = self.governor.mark_release();
        let mut cache = self.cache.lock().unwrap_or_else(|p| p.into_inner());
        let mut idle: Vec<(u64, PathBuf, u64)> = cache.iter().filter(|(_, c)| Arc::strong_count(&c.model) == 1).map(|(d, c)| (c.last_used, d.clone(), c.resident_bytes)).collect();
        let mut credit = 0u64;
        if idle.iter().map(|x| x.2).sum::<u64>() < need {
            return 0;
        }
        idle.sort();
        let mut freed = 0u64;
        for (_, dir, bytes) in idle {
            if freed >= need {
                break;
            }
            // nobody else holds the model: dropping the entry frees its weights now
            if let Some(c) = cache.remove(&dir) {
                credit += c.creditable();
            }
            freed += bytes;
        }
        drop(cache);
        self.governor.credit_released(mark, credit);
        freed
    }

    /// Drops cached models nobody else holds: the given directories, or all of them.
    /// Returns (unloaded, still in use). The freed resident bytes are credited with the
    /// governor (`Governor::credit_released`), so a load that follows at once can use them.
    pub fn unload(&self, dirs: Option<&[PathBuf]>) -> (Vec<Value>, Vec<Value>) {
        let mark = self.governor.mark_release();
        let mut freed = 0u64;
        let mut cache = self.cache.lock().unwrap_or_else(|p| p.into_inner());
        let targets: Vec<PathBuf> = match dirs {
            Some(d) => d.iter().filter(|d| cache.contains_key(*d)).cloned().collect(),
            None => cache.keys().cloned().collect(),
        };
        let (mut gone, mut kept) = (Vec::new(), Vec::new());
        for d in targets {
            let users = cache.get(&d).map(|c| Arc::strong_count(&c.model) - 1).unwrap_or(0);
            if users == 0 {
                if let Some(c) = cache.remove(&d) {
                    freed += c.creditable();
                    gone.push(json!({"model_id": c.id, "dir": d.display().to_string(), "resident_bytes": c.resident_bytes}));
                }
            } else if let Some(c) = cache.get(&d) {
                kept.push(json!({"model_id": c.id, "dir": d.display().to_string(), "users": users}));
            }
        }
        drop(cache);
        self.governor.credit_released(mark, freed);
        (gone, kept)
    }

    /// The model cache, most recently used first.
    pub fn loaded(&self) -> Vec<Value> {
        let cache = self.cache.lock().unwrap_or_else(|p| p.into_inner());
        let mut rows: Vec<(u64, Value)> = cache
            .iter()
            .map(|(d, c)| (c.last_used, json!({"model_id": c.id, "dir": d.display().to_string(), "resident_bytes": c.resident_bytes, "users": Arc::strong_count(&c.model) - 1, "reserved": !c.hold.is_empty()})))
            .collect();
        rows.sort_by(|a, b| b.0.cmp(&a.0));
        rows.into_iter().map(|(_, v)| v).collect()
    }

    /// Reserves `count` sessions of `model` at `ctx_cap` positions (0: the model's own
    /// context length) under the overrides in force on this thread. Inside a job the job's
    /// own reservation already covers its sessions, so nothing is added.
    pub fn hold_sessions(&self, model: &Model, ctx_cap: usize, count: usize, label: &str) -> Result<SessionHold> {
        if guard::prepaid() || count == 0 {
            return Ok(SessionHold { _reservations: Vec::new() });
        }
        self.hold_sessions_with(model, ctx_cap, count, label, &guard::current())
    }

    pub fn hold_sessions_with(&self, model: &Model, ctx_cap: usize, count: usize, label: &str, ov: &Overrides) -> Result<SessionHold> {
        let cap = if ctx_cap == 0 { model.cfg.seq_len } else { ctx_cap };
        let plan = Plan::new(label).sessions(format!("{} session", model.id), &resources::estimate_session(&model.cfg, cap.max(1)), count);
        Ok(SessionHold { _reservations: guard::admit(self, &plan, ov)? })
    }

    /// Reserves `bytes` of activation captures with the memory governor under the overrides
    /// in force on this thread until the returned reservations are dropped.
    pub fn hold_captures(&self, label: &str, bytes: u64) -> Result<Vec<Reservation>> {
        if bytes == 0 {
            return Ok(Vec::new());
        }
        guard::admit(self, &guard::capture_plan(label, bytes), &guard::current())
    }

    /// Brings a one-session hold to another context cap, so the reservation always matches
    /// the cap. Raising asks the governor for the extra bytes under the overrides in force
    /// on this thread, like any admission (refused, warned or let through); when it is
    /// refused the hold is unchanged. Lowering gives the difference back at once. A hold
    /// that is empty (the enclosing job reserved the session) stays empty.
    pub fn resize_session(&self, hold: &mut SessionHold, model: &Model, new_cap: usize, label: &str) -> Result<()> {
        let Some(r) = hold._reservations.first() else { return Ok(()) };
        let new = resources::estimate_session(&model.cfg, new_cap.max(1)).total_bytes;
        let old = r.bytes();
        if new > old {
            let plan = Plan::new(label).item(resources::Kind::Session, format!("{} session, context cap raised to {new_cap}", model.id), new - old);
            // the extra bytes are held by `extra` until the session's own entry has grown
            let extra = guard::admit(self, &plan, &guard::current())?;
            if !extra.iter().all(|x| x.fitted()) {
                r.clear_fitted();
            }
            r.set_bytes(new);
            drop(extra);
        } else if new < old {
            r.set_bytes(new);
            self.jobs.wake();
        }
        Ok(())
    }

    /// Threads a job gets when the caller did not say: the cores divided among the jobs
    /// running now, at least 1. A run that reads settings follows `threads.default`
    /// instead when it is set: every core, or a fixed number.
    pub fn default_threads(&self) -> usize {
        let wanted = self.settings.read().unwrap_or_else(|p| p.into_inner()).threads_default();
        match wanted {
            settings::Threads::N(n) => n.max(1),
            settings::Threads::All => self.cores().max(1),
            settings::Threads::Auto => (self.cores() / self.jobs.running().max(1)).max(1),
        }
    }

    /// The referenced models, or every runnable one under the root when `refs` is empty.
    pub fn select(&self, refs: &[String]) -> Result<Vec<Entry>> {
        if refs.is_empty() {
            let all: Vec<Entry> = self.rescan()?.into_iter().filter(|e| e.runnable()).collect();
            if all.is_empty() {
                return Err(anyhow!("no runnable models under {}", self.root.join("models").display()));
            }
            return Ok(all);
        }
        refs.iter()
            .map(|r| {
                let e = self.resolve(r)?;
                match &e.support {
                    Support::Unsupported(why) => Err(anyhow!("model {} is unsupported: {why}", e.id)),
                    _ => Ok(e),
                }
            })
            .collect()
    }

    /// SHA-256 and size of a model's weights (cached until the file changes).
    pub fn weights_hash(&self, e: &Entry) -> Result<FileHash> {
        let path = e.dir.join("model.safetensors");
        let mtime = std::fs::metadata(&path).and_then(|m| m.modified()).ok();
        if let Some((t, h)) = self.hashes.lock().unwrap_or_else(|p| p.into_inner()).get(&path) {
            if *t == mtime {
                return Ok(h.clone());
            }
        }
        let h = hash_file(&path)?;
        self.hashes.lock().unwrap_or_else(|p| p.into_inner()).insert(path, (mtime, h.clone()));
        Ok(h)
    }

    /// Adds `schema`, `tool`, `generated_utc`, and `provenance` when models were involved.
    pub fn finish(&self, op: &str, mut result: Value, models: &[&Entry]) -> Value {
        if let Some(o) = result.as_object_mut() {
            o.insert("schema".into(), json!(format!("lain-eval/{op}/v1")));
            o.insert("tool".into(), json!({"name": TOOL_NAME, "version": TOOL_VERSION}));
            o.insert("generated_utc".into(), json!(eval::utc_now().0));
            if !models.is_empty() {
                let mut seen = Vec::new();
                let mut list = Vec::new();
                for e in models {
                    if seen.contains(&&e.dir) {
                        continue;
                    }
                    seen.push(&e.dir);
                    let h = self.weights_hash(e).ok();
                    list.push(json!({
                        "model_id": e.id,
                        "dir": e.dir.display().to_string(),
                        "weights_sha256": h.as_ref().map(|h| h.sha256.clone()),
                        "weights_bytes": h.as_ref().map(|h| h.bytes),
                    }));
                }
                o.insert("provenance".into(), json!({"tokenizer": {"sha256": self.tok_hash.sha256, "bytes": self.tok_hash.bytes}, "models": list}));
            }
        }
        result
    }
}

// ---- variants ----------------------------------------------------------------------------

/// `{quant: "fp32" | "n64", top_k?: int}`. Omitted: N64-QAT at the model's own top-k.
#[derive(Debug, Clone, Deserialize, Serialize, Default, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct VariantArg {
    #[serde(default)]
    pub quant: Option<String>,
    #[serde(default)]
    pub top_k: Option<usize>,
}

pub fn variant_schema() -> Value {
    json!({
        "type": "object",
        "description": "Model variant. quant: \"n64\" (default; fake-quantized weights, BF8 activations where the model has them, INT8 KV) or \"fp32\". top_k: MoE experts active per token (default: the model's own).",
        "properties": {
            "quant": {"type": "string", "enum": ["n64", "fp32"], "default": "n64", "description": "n64: fake-quantized weights, BF8 activations where the model has them, INT8 KV. fp32: the float weights."},
            "top_k": {"type": "integer", "minimum": 1, "description": "MoE experts active per token (default: the model's own). Ignored for a dense model."}
        },
        "additionalProperties": false
    })
}

/// The spellings of `quant` an op takes, in any letter case (`variant::Accept::AnyCase`).
/// The schema's enum lists the two canonical ones; `n64-qat` and `qat` are the other names
/// of `n64`.
pub use crate::variant::{quant_name, QUANT_SPELLINGS};

/// An op's `variant.quant`: left out, N64-QAT. A spelling the parser does not take is a
/// `BadArgs` naming every one it does.
pub fn parse_quant(s: Option<&str>) -> Result<QuantMode> {
    match s {
        None => Ok(QuantMode::N64),
        Some(s) => variant::parse_quant(s, variant::Accept::AnyCase).map_err(bad),
    }
}

/// The quant mode and MoE top-k override a variant asks for on a model. A top-k on a dense
/// model is ignored; one outside `1..=n_experts` is a `BadArgs`.
pub fn resolve_variant(model: &Model, v: &Option<VariantArg>) -> Result<(QuantMode, Option<usize>)> {
    let v = v.clone().unwrap_or_default();
    let quant = parse_quant(v.quant.as_deref())?;
    if !model.cfg.is_moe() {
        return Ok((quant, None));
    }
    match v.top_k {
        Some(k) if k == 0 || k > model.cfg.n_experts => Err(bad(format!("top_k {k} outside 1..={} for {}", model.cfg.n_experts, model.id))),
        other => Ok((quant, other)),
    }
}

/// A variant as reported in results: the effective top-k for a MoE, a display label.
pub fn variant_json(model: &Model, quant: QuantMode, top_k: Option<usize>) -> Value {
    let k = if model.cfg.is_moe() { Some(top_k.unwrap_or(model.native_top_k())) } else { None };
    let label = match top_k {
        Some(k) => format!("{} k={k}", quant.label()),
        None => quant.label().to_string(),
    };
    json!({"quant": quant_name(quant), "top_k": k, "label": label})
}

static SEED_COUNTER: AtomicU64 = AtomicU64::new(0);

/// A seed for a request that did not give one. It is always returned in the result, so the
/// run can be replayed.
pub fn draw_seed() -> u64 {
    let t = SystemTime::now().duration_since(SystemTime::UNIX_EPOCH).map(|d| d.as_nanos() as u64).unwrap_or(0);
    let c = SEED_COUNTER.fetch_add(1, Ordering::Relaxed);
    let mut x = t ^ c.wrapping_mul(0x9E3779B97F4A7C15) ^ (std::process::id() as u64).rotate_left(32);
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D049BB133111EB);
    (x ^ (x >> 31)) % 1_000_000_000
}

/// `<op>-<utc stamp>-<4 hex>`.
pub fn new_job_id(op: &str) -> String {
    format!("{op}-{}-{:04x}", eval::utc_now().1, draw_seed() & 0xffff)
}

pub(crate) fn mean(xs: impl Iterator<Item = f64>) -> f64 {
    let (mut s, mut n) = (0f64, 0usize);
    for x in xs {
        s += x;
        n += 1;
    }
    if n > 0 {
        s / n as f64
    } else {
        0.0
    }
}

static TMP_FILE_SEQ: AtomicU64 = AtomicU64::new(0);

/// Writes a file through a unique temporary sibling and a rename, so concurrent writers
/// never collide and a reader never sees half of it.
pub fn write_atomic(path: &Path, bytes: &[u8]) -> Result<()> {
    if let Some(dir) = path.parent() {
        if !dir.as_os_str().is_empty() {
            std::fs::create_dir_all(dir).with_context(|| format!("creating {}", dir.display()))?;
        }
    }
    let seq = TMP_FILE_SEQ.fetch_add(1, Ordering::Relaxed);
    let name = path
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("tachibana");
    let tmp_name = format!("{name}.tmp.{}.{seq}", std::process::id());
    let tmp = match path.parent() {
        Some(dir) if !dir.as_os_str().is_empty() => dir.join(tmp_name),
        _ => PathBuf::from(tmp_name),
    };
    std::fs::write(&tmp, bytes).with_context(|| format!("writing {}", tmp.display()))?;
    std::fs::rename(&tmp, path).with_context(|| format!("renaming to {}", path.display()))?;
    Ok(())
}
