//! The operations layer: one implementation of every operation, as a function from JSON
//! arguments to a JSON result object, with no printing. The CLI (`main.rs`) and the MCP
//! server (`mcp`) are both thin shells over the `OPS` registry.
//!
//! Every result is an object carrying `schema`, `tool` and `generated_utc`; results that
//! involve a model also carry `provenance` (SHA-256 and size of each `model.safetensors`
//! and of the tokenizer), so a number can be traced to the exact weights that produced it.

pub mod chat_lab_ops;
pub mod chat_ops;
pub mod flag_ops;
pub mod guard;
pub mod interp_ops;
pub mod jobs;
pub mod lab;
pub mod lab_ops;
pub mod lora_ops;
pub mod model_ops;
pub mod run_ops;
pub mod schema;
pub mod settings_ops;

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
use std::sync::{Arc, Mutex, OnceLock, RwLock};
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
}

/// What an op tells its caller while it runs.
pub enum Note<'a> {
    Progress { done: usize, total: usize, label: &'a str },
    /// A finished piece of the result, or a streamed item (a generated token).
    Item(&'a Value),
}

type Sink = Box<dyn Fn(&Note) + Send + Sync>;

/// Cancellation and progress for one run of an op.
pub struct JobCtl {
    pub job_id: String,
    pub cancel: AtomicBool,
    prog: Mutex<Prog>,
    sink: Option<Sink>,
    /// Memory-guard overrides that come with the caller: its session scope (an MCP
    /// connection) and, for a job, the policy stored on the job.
    overrides: OnceLock<Overrides>,
    /// The job manager already holds this run's reservations.
    prepaid: AtomicBool,
}

impl JobCtl {
    pub fn new(job_id: impl Into<String>) -> Self {
        Self { job_id: job_id.into(), cancel: AtomicBool::new(false), prog: Mutex::new(Prog::default()), sink: None, overrides: OnceLock::new(), prepaid: AtomicBool::new(false) }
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
        self.prog.lock().unwrap().total = total;
    }

    pub fn progress(&self, done: usize, label: &str) {
        let total = {
            let mut p = self.prog.lock().unwrap();
            p.done = done;
            if p.label != label {
                p.label = label.to_string();
            }
            p.total
        };
        if let Some(s) = &self.sink {
            s(&Note::Progress { done, total, label });
        }
    }

    /// Records a finished piece of the result (visible to `job_status` while running).
    pub fn partial<T: Serialize>(&self, item: &T) {
        if let Ok(v) = serde_json::to_value(item) {
            if let Some(s) = &self.sink {
                s(&Note::Item(&v));
            }
            self.prog.lock().unwrap().partial.push(v);
        }
    }

    /// Passes a streamed item to the sink without keeping it.
    pub fn emit<T: Serialize>(&self, item: &T) {
        if let Some(s) = &self.sink {
            if let Ok(v) = serde_json::to_value(item) {
                s(&Note::Item(&v));
            }
        }
    }

    pub fn snapshot(&self) -> Prog {
        self.prog.lock().unwrap().clone()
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
    OpDef { name: "chat_script", summary: "Run a whole multi-turn Lain-at-NAVI chat from a list of steps (user message, optional scripted Lain reply) and return every turn, the final agent state and totals.", kind: OpKind::Job, schema: chat_ops::chat_script_schema, run: chat_ops::chat_script },
    OpDef { name: "chat_open", summary: "Open an interactive chat session (agent memory + KV cache) and return its session_id. Any number of sessions: each holds a memory-governor reservation for its KV cache until chat_close or exit. `mem_guard` here becomes the session's own policy.", kind: OpKind::Sync, schema: chat_ops::chat_open_schema, run: chat_ops::chat_open },
    OpDef { name: "chat_send", summary: "One user turn in a chat session: generated by the model, or with a scripted Lain reply that is processed exactly as model output (tags executed).", kind: OpKind::Sync, schema: chat_ops::chat_send_schema, run: chat_ops::chat_send },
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
    OpDef { name: "settings_set", summary: "Set or clear settings for this session only (this MCP connection or CLI process), in memory. An argument a later call leaves out is filled from them and that call's result says so. Nothing is written.", kind: OpKind::Sync, schema: settings_ops::settings_set_schema, run: settings_ops::settings_set },
    OpDef { name: "settings_write", summary: "Write a settings file at an explicit path: the given values, or what is in force now, as the file's values or as a named profile. No location is ever picked, and the settings file the TUI reads is refused unless the run was started with --settings-write.", kind: OpKind::Sync, schema: settings_ops::settings_write_schema, run: settings_ops::settings_write },
];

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
    matches!(op, "settings_get" | "settings_set" | "settings_write")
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

/// Ops that only read job state do not disturb a benchmark.
fn is_passive(op: &str) -> bool {
    matches!(op, "job_status" | "job_cancel" | "jobs" | "resources" | "resources_policy" | "resources_preflight" | "models_loaded" | "flags_list" | "flags_get" | "adapters" | "adapter_route") || is_settings_op(op)
}

impl Ctx {
    pub fn open(root: PathBuf) -> Result<Arc<Self>> {
        Self::open_with(root, resources::global().clone())
    }

    /// As `open`, with another governor (tests use one over a `resources::FixedProbe`).
    pub fn open_with(root: PathBuf, governor: Governor) -> Result<Arc<Self>> {
        if !root.is_dir() {
            return Err(bad(format!("models root {} does not exist (use --root or LAIN_MODELS_ROOT)", root.display())));
        }
        let tok_path = root.join("tokenizers").join("lain16k.tok");
        let tok = Arc::new(Tokenizer::load(&tok_path)?);
        let tok_hash = hash_file(&tok_path)?;
        let entries = registry::scan(&root, Some(tok.vocab_size()))?;
        Ok(Arc::new(Self {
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
        }))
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
        *self.protected_settings.lock().unwrap() = path;
    }

    pub fn protected_settings_file(&self) -> Option<PathBuf> {
        self.protected_settings.lock().unwrap().clone()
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
            self.tickets.lock().unwrap().insert(ticket, applied);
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
            Some(t) => self.tickets.lock().unwrap().remove(&t),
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

    /// Names the shell this context serves (`"cli"`, `"mcp"`); the first call wins.
    pub fn set_origin(&self, origin: &'static str) {
        let _ = self.origin.set(origin);
    }

    /// The shell this context serves: `cli`, `mcp`, or `ops` for a direct library caller.
    pub fn origin(&self) -> &'static str {
        self.origin.get().copied().unwrap_or("ops")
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
    pub fn rescan(&self) -> Result<Vec<Entry>> {
        let entries = registry::scan(&self.root, Some(self.tok.vocab_size()))?;
        *self.entries.lock().unwrap() = entries.clone();
        Ok(entries)
    }

    pub fn entries(&self) -> Vec<Entry> {
        self.entries.lock().unwrap().clone()
    }

    /// Resolves a model reference: an existing directory containing `config.json`, else an
    /// ID under `<root>/models`.
    pub fn resolve(&self, reference: &str) -> Result<Entry> {
        if reference.is_empty() {
            return Err(bad("model reference is empty"));
        }
        let as_dir = registry::expand_home(reference);
        if as_dir.is_dir() && as_dir.join("config.json").is_file() {
            return Ok(registry::inspect_dir(&as_dir, Some(self.tok.vocab_size())));
        }
        if let Some(e) = self.entries.lock().unwrap().iter().find(|e| e.id == reference) {
            return Ok(e.clone());
        }
        // a model exported since the last scan
        self.rescan()?.into_iter().find(|e| e.id == reference).ok_or_else(|| bad(format!("no model {reference:?}: not a directory with config.json and not an ID under {}", self.root.join("models").display())))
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
        let mut cache = self.cache.lock().unwrap();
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
        let gate = self.loading.lock().unwrap().entry(e.dir.clone()).or_default().clone();
        let _loading = gate.lock().unwrap_or_else(|p| p.into_inner());
        if let Some(m) = self.cached(e, mtime) {
            return Ok(m);
        }
        // a stale entry (the file changed on disk) gives its reservation back first
        self.cache.lock().unwrap().remove(&e.dir);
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
        let m = Arc::new(Model::load(&e.dir).with_context(|| format!("loading {}", e.id))?);
        // the load buffer is gone; the weights are now really allocated
        hold.truncate(1);
        if let Some(r) = hold.first() {
            r.mark_resident();
        }
        let last_used = self.use_clock.fetch_add(1, Ordering::Relaxed) + 1;
        self.cache.lock().unwrap().insert(e.dir.clone(), Cached { mtime, model: m.clone(), hold, resident_bytes: est.resident_bytes, last_used, id: e.id.clone() });
        self.jobs.wake();
        Ok(m)
    }

    pub fn is_cached(&self, e: &Entry) -> bool {
        self.cache.lock().unwrap().contains_key(&e.dir)
    }

    /// Evicts cached models nobody else holds, least recently used first, until at least
    /// `need` resident bytes are freed. Evicts nothing, and returns 0, when all of them
    /// together would not free that much. The freed bytes are credited with the governor.
    fn evict_for(&self, need: u64) -> u64 {
        // the OS number before anything is freed: the credit is measured against it
        let mark = self.governor.mark_release();
        let mut cache = self.cache.lock().unwrap();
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
        let mut cache = self.cache.lock().unwrap();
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
        let cache = self.cache.lock().unwrap();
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
        if let Some((t, h)) = self.hashes.lock().unwrap().get(&path) {
            if *t == mtime {
                return Ok(h.clone());
            }
        }
        let h = hash_file(&path)?;
        self.hashes.lock().unwrap().insert(path, (mtime, h.clone()));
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

/// Writes a file through a temporary sibling and a rename, so a reader never sees half of it.
pub fn write_atomic(path: &Path, bytes: &[u8]) -> Result<()> {
    if let Some(dir) = path.parent() {
        std::fs::create_dir_all(dir).with_context(|| format!("creating {}", dir.display()))?;
    }
    let tmp = path.with_extension(format!("{}.tmp", path.extension().map(|e| e.to_string_lossy().into_owned()).unwrap_or_default()));
    std::fs::write(&tmp, bytes).with_context(|| format!("writing {}", tmp.display()))?;
    std::fs::rename(&tmp, path).with_context(|| format!("renaming to {}", path.display()))?;
    Ok(())
}
