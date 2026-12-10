//! The ops over runs (`crate::runs`): `run_plan`, `run_start`, `run_retune`, `run_stop`,
//! `run_state`, `run_flag`, `run_close`, and `prompts`. All sync: `run_start` returns as
//! soon as the models are loaded and the run is going; the tokens arrive on the bus topic
//! `run:<run_id>`.
//!
//! A run belongs to the client of the call that started it: `run_state {}` lists that
//! client's runs, and a client that goes away takes its runs with it (`Ctx::drop_client`).
//! Every other op names a run by its id.
//!
//! Results, every one through `Ctx::finish` like any op's:
//!
//! ```text
//! prompts     -> {prompts: [{id, category, mode, text, source, tokens}], files: [{path, prompts}]}
//! run_plan    -> {slots: [{model, quant, top_k, adapter?, adapter_scale?}],   (null: left on auto)
//!                 sides: [{slot, model_id, display_name, variant: {quant, top_k, label}, own,
//!                          resolved: "explicit" | "default" | "twin" | "fallback", n64_tps}],
//!                 run_sides: [{model, variant: {quant, top_k?}, adapter?, adapter_scale?}],   (the sides as run_start takes them)
//!                 problems: [{slot, message}],
//!                 ask_first?: {limit_bytes, estimate_bytes, exceeded, models: [{model_id, bytes}]},
//!                 preflight: {verdict: "ok" | "warn" | "refuse", assessment}}
//! run_start   -> {run_id, state: "running", seed, prompt, prompt_tokens,
//!                 sides: [{side, model_id, variant, n64_tps}]}
//! run_retune  -> {run_id, variant, marker?, continued, generated, dropped, pace}
//! run_stop    -> as run_state
//! run_state   -> {run_id, state: "running" | "finished" | "stopped" | "failed", error?, seed, prompt,
//!                 params: {temperature, top_p, max_tokens, stop, chat, pace}, retuned, started_utc,
//!                 sides: [{side, model_id, variant, prefix, text,
//!                          tokens?: [{id, piece, special, logprob, entropy, rank} | {marker}],
//!                          generated, pending, mac_tps, n64_tps, prime: {prompt_tokens, dropped, ms},
//!                          stop_reason?, flagged?, adapter?}],
//!                 compare?: {pair: {a, b, common, same_tokens, first_difference, rows: [{index, a?, b?, delta?}]},
//!                            summary: [{side, n, mean_logprob, ppl, mean_entropy, mac_tps, n64_tps, differs_at}],
//!                            agreement: [[number | null]]},
//!                 flags: [{side?, label?, winner?, flag_id}]}
//!                without run_id: {runs: [{run_id, state, sides, started_utc}]} of the calling client
//! run_flag    -> {run_id, report, flag_ids}
//! run_close   -> {run_id, closed}
//! ```
//!
//! Events on `run:<run_id>`: `primed {side, prompt_tokens, dropped, seconds, prefix: [{text,
//! special}]}`, `token {side, index, id, piece, special, logprob, entropy, rank,
//! gen_seconds, mac_tps, pending}`, `marker {side, text, variant}`, `done {side, reason, generated,
//! gen_seconds}`, `state {state, error?}`, `flag {side?, label?, winner?, flag_ids}`, `closed {}`.
//!
//! A run is `finished` when every side has ended by itself, everything it sampled was shown
//! and its worker has given the models and reservations back; `stopped` when it was stopped
//! before that, with what was shown kept. `text` is the model's own: the marks of a retune
//! are in `tokens`. In a `token` event `index` counts the tokens of the side from the start
//! of the run, through any retune; `mac_tps` is the rate of the worker that sampled it;
//! `pending` is how many tokens of that side still wait behind the pace at the moment this
//! one is shown (0 in an unpaced run): `sides[].pending` of `run_state`, without the read.

use super::{args, bad, draw_seed, guard, lora_ops, parse_quant, quant_name, variant_schema, Ctx, JobCtl, VariantArg};
use crate::bus;
use crate::eval;
use crate::flag::{self, Label, Verdict};
use crate::gen::{self, GenParams};
use crate::registry::{expand_home, Entry};
use crate::runs::{self, Defaults, RunParams, Slot, WantedSide};
use crate::settings;
use anyhow::{anyhow, Result};
use serde::Deserialize;
use serde_json::{json, Value};
use std::time::Duration;

/// The client a run belongs to: that of the call on this thread. A direct `ops::run_op`
/// has no caller and owns its runs as the client `""`.
fn client() -> String {
    bus::caller().map(|c| c.client).unwrap_or_default()
}

fn p_run_id(what: &str) -> Value {
    json!({"type": "string", "description": what})
}

/// One side of a run: a model, its variant, and optionally a Cart-LoRA adapter.
fn side_schema() -> Value {
    json!({
        "type": "object",
        "description": "One side: a model and the variant it runs as.",
        "properties": {
            "model": {"type": "string", "description": "A model ID from `models`, or a directory containing config.json and model.safetensors."},
            "variant": variant_schema(),
            "adapter": lora_ops::adapter_prop_nullable("Run this side under a Cart-LoRA adapter: the path of an LNLR image or a LoRA state dict. Left out or null: the base model."),
            "adapter_scale": lora_ops::adapter_scale_prop()
        },
        "required": ["model"],
        "additionalProperties": false
    })
}

// ---- prompts -------------------------------------------------------------------------------

pub fn prompts_schema() -> Value {
    json!({
        "type": "object",
        "properties": {
            "builtin": {"type": "boolean", "default": true, "description": "Include the built-in prompts of the models root (eval_prompts.json). Default true."},
            "files": {"type": "array", "items": {"type": "string"}, "description": "Prompt files to read as well (the formats `eval` takes). A file that cannot be read as prompts is a usage error naming it."}
        },
        "additionalProperties": false
    })
}

/// `prompts`: the built-in prompts and those of the given files, with their token counts;
/// also how a front end checks an eval file before adding it. Passive.
pub fn prompts(ctx: &Ctx, a: Value, _ctl: &JobCtl) -> Result<Value> {
    let a: PromptsArgs = args(a)?;
    let mut all = Vec::new();
    if a.builtin.unwrap_or(true) {
        all.extend(eval::load_builtin(&ctx.root)?);
    }
    let mut files = Vec::new();
    for file in a.files.unwrap_or_default() {
        let path = expand_home(&file);
        let found = eval::load_custom(&path).map_err(|e| bad(format!("prompts: {file} cannot be read as prompts: {e:#}")))?;
        files.push(json!({"path": path.display().to_string(), "prompts": found.len()}));
        all.extend(found);
    }
    // the count is of the prompt as a run feeds it: with `<|bos|>` first
    let prompts: Vec<Value> = all.iter().map(|p| json!({"id": p.id, "category": p.category, "mode": p.mode, "text": p.text, "source": p.source, "tokens": ctx.tok.encode(&p.text, true, false).len()})).collect();
    Ok(ctx.finish("prompts", json!({"prompts": prompts, "files": files}), &[]))
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct PromptsArgs {
    #[serde(default)]
    builtin: Option<bool>,
    #[serde(default)]
    files: Option<Vec<String>>,
}

// ---- run_plan ------------------------------------------------------------------------------

pub fn run_plan_schema() -> Value {
    let quant = json!({"type": ["string", "null"], "enum": ["fp32", "n64", null], "description": "fp32 or n64; null or left out: auto (the default of this plan, and for a second slot of the same model the other one)."});
    let top_k = json!({"type": ["integer", "null"], "minimum": 1, "description": "MoE experts active per token; null or left out: auto (the default of this plan, else the model's own). Ignored for a dense model."});
    json!({
        "type": "object",
        "properties": {
            "slots": {
                "type": "array",
                "description": "The slots of the arena, in order; each becomes one side. Left out: the default slots (see `start`).",
                "items": {
                    "type": "object",
                    "description": "One slot: a model, with quant and top_k given or left on auto.",
                    "properties": {
                        "model": {"type": "string", "description": "A model ID from `models`, or a directory containing config.json and model.safetensors."},
                        "quant": quant,
                        "top_k": top_k,
                        "adapter": lora_ops::adapter_prop_nullable("A Cart-LoRA adapter for this slot (a path). Left out or null: the base model."),
                        "adapter_scale": lora_ops::adapter_scale_prop()
                    },
                    "required": ["model"],
                    "additionalProperties": false
                }
            },
            "defaults": {
                "type": "object",
                "description": "What a slot left on auto resolves to (the strip's precision and top-k).",
                "properties": {
                    "quant": {"type": "string", "enum": ["fp32", "n64"], "description": "The precision of a slot on auto (default n64)."},
                    "top_k": {"type": "integer", "minimum": 1, "description": "The top-k of a MoE slot on auto (default: the model's own). One that is out of range for a model falls back to the model's own, and the side says so (`resolved: \"fallback\"`)."}
                },
                "additionalProperties": false
            },
            "start": {"type": "string", "enum": ["first-two", "last-used"], "default": "first-two", "description": "With `slots` left out: the first two runnable models, or the slots the arena was last run with."},
            "ask_first_mb": {"type": ["integer", "null"], "minimum": 0, "description": "The ask-first budget of this plan in MiB, in place of the setting memory.arena_limit_mb: `ask_first` then says whether the models still to load exceed it. Left out: the setting, when this run reads one. null: no budget, whatever the setting says."}
        },
        "additionalProperties": false
    })
}

/// `run_plan`: resolves the slots of an arena run into sides, says what is wrong with any,
/// and what the memory guard and the ask-first budget would say. Pure: loads nothing,
/// reserves nothing. Passive.
pub fn run_plan(ctx: &Ctx, a: Value, ctl: &JobCtl) -> Result<Value> {
    let a: RunPlanArgs = args(a)?;
    let quant_of = |q: &Option<String>| q.as_deref().map(|q| parse_quant(Some(q))).transpose();
    let defaults = match &a.defaults {
        Some(d) => {
            if d.top_k == Some(0) {
                return Err(bad("defaults.top_k must be 1 or more"));
            }
            Defaults { quant: quant_of(&d.quant)?.unwrap_or(crate::model::QuantMode::N64), top_k: d.top_k }
        }
        None => Defaults { quant: crate::model::QuantMode::N64, top_k: None },
    };
    let last_used = match a.start.as_deref() {
        None | Some("first-two") => false,
        Some("last-used") => true,
        Some(other) => return Err(bad(format!("start must be \"first-two\" or \"last-used\", got {other:?}"))),
    };
    let slots: Vec<Slot> = match a.slots {
        Some(slots) => slots.into_iter().map(|s| Ok(Slot { quant: quant_of(&s.quant)?, model: s.model, top_k: s.top_k, adapter: s.adapter, adapter_scale: s.adapter_scale })).collect::<Result<_>>()?,
        None => {
            let runnable: Vec<String> = ctx.entries().iter().filter(|e| e.runnable()).map(|e| e.id.clone()).collect();
            let remembered: Vec<String> = if last_used { ctx.read_settings(|s| s.state("arena_slots").and_then(|v| v.as_array()).map(|a| a.iter().filter_map(|x| x.as_str().map(String::from)).collect()).unwrap_or_default()) } else { Vec::new() };
            runs::default_slots(&runnable, &remembered)
        }
    };
    let plan = runs::plan(&slots, &defaults, &|model| ctx.resolve(model))?;
    let slot_json = |s: &Slot| {
        let mut v = json!({"model": s.model, "quant": s.quant.map(quant_name), "top_k": s.top_k});
        if let Some(adapter) = &s.adapter {
            v["adapter"] = json!(adapter);
        }
        if let Some(scale) = s.adapter_scale {
            v["adapter_scale"] = json!(scale);
        }
        v
    };
    let sides: Vec<Value> = plan
        .sides
        .iter()
        .map(|p| json!({"slot": p.slot, "model_id": p.entry.id, "display_name": p.entry.display_name, "variant": runs::variant_json(p.quant, p.top_k), "own": p.own, "resolved": p.resolved, "n64_tps": p.entry.n64_tps}))
        .collect();
    // each side as `run_start` takes it
    let run_sides: Vec<Value> = plan
        .sides
        .iter()
        .map(|p| {
            let mut v = slot_json(&slots[p.slot]);
            if let Some(o) = v.as_object_mut() {
                o.remove("quant");
                o.remove("top_k");
            }
            v["variant"] = match p.top_k {
                Some(k) => json!({"quant": quant_name(p.quant), "top_k": k}),
                None => json!({"quant": quant_name(p.quant)}),
            };
            v
        })
        .collect();
    let problems: Vec<Value> = plan.problems.iter().map(|(slot, message)| json!({"slot": slot, "message": message})).collect();
    // what the memory guard would say to these loads and sessions, asked before anything is loaded
    let models: Vec<Value> = plan.sides.iter().map(|p| json!({"model": slots[p.slot].model})).collect();
    let asked = guard::resources_preflight(ctx, json!({"op": "run_start", "arguments": {"sides": models, "prompt": ""}}), ctl)?;
    let mut out = json!({
        "slots": slots.iter().map(slot_json).collect::<Vec<_>>(),
        "sides": sides,
        "run_sides": run_sides,
        "problems": problems,
        "preflight": {"verdict": asked["verdict"], "assessment": asked["assessment"]},
    });
    // the ask-first budget of the arena, on top of the guard: the call's own, else the
    // setting's; off unless one of them sets one
    let budget = match a.ask_first_mb {
        Some(own) => own,
        None => ctx.read_settings(|s| s.i64(settings::key::ARENA_LIMIT_MB)),
    };
    if let Some(mb) = budget {
        let limit = (mb.max(0) as u64).saturating_mul(1 << 20);
        let wanted: Vec<(String, std::path::PathBuf, bool)> = plan.sides.iter().map(|p| (p.entry.id.clone(), p.entry.dir.clone(), ctx.is_cached(&p.entry))).collect();
        let (need, items) = runs::ask_first_estimate(&wanted);
        out["ask_first"] = json!({"limit_bytes": limit, "estimate_bytes": need, "exceeded": need > limit, "models": items.iter().map(|(id, bytes)| json!({"model_id": id, "bytes": bytes})).collect::<Vec<_>>()});
    }
    let entries: Vec<&Entry> = plan.sides.iter().map(|p| &p.entry).collect();
    Ok(ctx.finish("run_plan", out, &entries))
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct SlotArgs {
    model: String,
    #[serde(default)]
    quant: Option<String>,
    #[serde(default)]
    top_k: Option<usize>,
    #[serde(default)]
    adapter: Option<String>,
    #[serde(default)]
    adapter_scale: Option<f64>,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct DefaultsArgs {
    #[serde(default)]
    quant: Option<String>,
    #[serde(default)]
    top_k: Option<usize>,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct RunPlanArgs {
    #[serde(default)]
    slots: Option<Vec<SlotArgs>>,
    #[serde(default)]
    defaults: Option<DefaultsArgs>,
    #[serde(default)]
    start: Option<String>,
    /// Left out: the setting. `null`: no budget. A number: that many MiB.
    #[serde(default, deserialize_with = "given")]
    ask_first_mb: Option<Option<i64>>,
}

/// An argument that was given, `null` included (`Some(None)`), told from one left out.
fn given<'de, D: serde::Deserializer<'de>>(d: D) -> std::result::Result<Option<Option<i64>>, D::Error> {
    Option::<i64>::deserialize(d).map(Some)
}

// ---- run_start -----------------------------------------------------------------------------

pub fn run_start_schema() -> Value {
    json!({
        "type": "object",
        "properties": {
            "sides": {"type": "array", "minItems": 1, "items": side_schema(), "description": "The sides, one or more, generated in lockstep on one thread from the same prompt and seed (`run_plan` resolves an arena's slots into these)."},
            "prompt": {"type": "string", "description": "Prompt text. Special tokens in it are tokenized as specials."},
            "temperature": {"type": "number", "minimum": 0, "default": 0.7, "description": "Sampling temperature (default 0.7; 0 = greedy)."},
            "top_p": {"type": "number", "default": 0.9, "description": "Nucleus mass (default 0.9; >= 1 disables)."},
            "max_tokens": {"type": "integer", "minimum": 1, "default": 128, "description": "New tokens at most (default 128)."},
            "seed": {"type": "integer", "minimum": 0, "description": "Sampling seed. Left out, one is drawn at random and returned."},
            "stop": {"type": "string", "enum": ["eos+end", "none"], "default": "eos+end", "description": "Stop tokens: <|eos|> and <|end|> (default), or none."},
            "chat": {"type": "boolean", "default": false, "description": "Wrap the prompt as one user turn of the Lain-at-NAVI template (default false)."},
            "system": {"type": "string", "description": "System text for `chat` (default: the built-in NAVI line)."},
            "pace": {"type": "boolean", "default": false, "description": "Show each side's tokens at that model's N64 speed instead of as they are sampled (default false). A stop then drops what was not shown yet."},
            "replace": p_run_id("A run of this client to close first (the run the view showed before). One that is gone already is nothing to close; another client's is refused.")
        },
        "required": ["sides", "prompt"],
        "additionalProperties": false
    })
}

/// `run_start`: loads the models and takes the session reservations before it returns (a
/// refusal of the memory guard is this call's error; idle models are released and it is
/// tried once more), then runs every side on one worker thread and publishes on
/// `run:<run_id>`.
pub fn run_start(ctx: &Ctx, a: Value, ctl: &JobCtl) -> Result<Value> {
    let a: RunStartArgs = args(a)?;
    if a.sides.is_empty() {
        return Err(bad("run_start: sides needs at least one {model, variant?}"));
    }
    let (stop, stop_name) = match a.stop.as_deref() {
        None | Some("eos+end") => (GenParams::default_stop(), "eos+end"),
        Some("none") => (Vec::new(), "none"),
        Some(other) => return Err(bad(format!("stop must be \"eos+end\" or \"none\", got {other:?}"))),
    };
    let client = client();
    // the run the view showed before goes first, so that its models and reservations are
    // free for this one (a run that is gone already is nothing to close)
    if let Some(old) = &a.replace {
        if let Some(run) = ctx.runs.get(old) {
            if run.client != client {
                return Err(bad(format!("replace: run {old:?} is another client's")));
            }
            ctx.runs.close(old);
        }
    }
    let wanted: Vec<WantedSide> = a.sides.into_iter().map(|s| WantedSide { model: s.model, variant: s.variant, adapter: s.adapter, adapter_scale: s.adapter_scale }).collect();
    let (specs, held) = runs::open_sides(ctx, &wanted)?;
    ctl.check()?;
    let text = if a.chat { gen::chat_prompt(a.system.as_deref().unwrap_or(gen::DEFAULT_SYSTEM), &[gen::Turn { user: a.prompt.clone(), lain: None }]) } else { a.prompt.clone() };
    let params = RunParams { temperature: a.temperature.unwrap_or(0.7), top_p: a.top_p.unwrap_or(0.9), max_tokens: a.max_tokens.unwrap_or(128), seed: a.seed.unwrap_or_else(draw_seed), stop, stop_name, chat: a.chat, pace: a.pace };
    let run = ctx.runs.start(ctx, &client, specs, held, text, params)?;
    let entries = run.entries();
    Ok(ctx.finish("run_start", run.started_json(), &entries.iter().collect::<Vec<_>>()))
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct SideArgs {
    model: String,
    #[serde(default)]
    variant: Option<VariantArg>,
    #[serde(default)]
    adapter: Option<String>,
    #[serde(default)]
    adapter_scale: Option<f64>,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct RunStartArgs {
    sides: Vec<SideArgs>,
    prompt: String,
    #[serde(default)]
    temperature: Option<f32>,
    #[serde(default)]
    top_p: Option<f32>,
    #[serde(default)]
    max_tokens: Option<usize>,
    #[serde(default)]
    seed: Option<u64>,
    #[serde(default)]
    stop: Option<String>,
    #[serde(default)]
    chat: bool,
    #[serde(default)]
    system: Option<String>,
    #[serde(default)]
    pace: bool,
    #[serde(default)]
    replace: Option<String>,
}

// ---- run_retune ----------------------------------------------------------------------------

pub fn run_retune_schema() -> Value {
    json!({
        "type": "object",
        "properties": {
            "run_id": p_run_id("The run, from run_start."),
            "variant": {
                "type": "object",
                "description": "The variant to go on with, for a one-sided run that is streaming or still showing what it sampled. What is left out stays as the run has it. Give this or `pace`.",
                "properties": {
                    "quant": {"type": "string", "enum": ["n64", "fp32"], "description": "n64: fake-quantized weights, BF8 activations where the model has them, INT8 KV. fp32: the float weights."},
                    "top_k": {"type": "integer", "minimum": 1, "description": "MoE experts active per token. Ignored for a dense model."}
                },
                "additionalProperties": false
            },
            "pace": {"type": "boolean", "description": "Switch pacing on or off for what follows (and for what is queued and not shown yet)."}
        },
        "required": ["run_id"],
        "additionalProperties": false
    })
}

/// `run_retune`: a new variant in mid-stream (one-sided runs only: drops what is not shown,
/// publishes a `marker`, re-primes from the prompt plus the shown tokens with a derived
/// seed and goes on with the tokens that are left), or a change of `pace` alone.
pub fn run_retune(ctx: &Ctx, a: Value, _ctl: &JobCtl) -> Result<Value> {
    let a: RunRetuneArgs = args(a)?;
    if a.variant.is_none() && a.pace.is_none() {
        return Err(bad("run_retune: give variant or pace"));
    }
    let run = ctx.runs.find(&a.run_id)?;
    // (read before anything is changed: a wrong spelling changes nothing)
    let quant = a.variant.as_ref().and_then(|v| v.quant.as_deref()).map(|q| parse_quant(Some(q))).transpose()?;
    // the variant first: what it drops is not shown by a pace that is switched off with it
    let mut out = match &a.variant {
        Some(v) => {
            let r = run.retune(ctx, quant, v.top_k)?;
            let mut out = json!({"run_id": run.run_id, "variant": r.variant, "continued": r.continued, "generated": r.generated, "dropped": r.dropped});
            if let Some(marker) = r.marker {
                out["marker"] = json!(marker);
            }
            out
        }
        None => {
            let now = run.state_json(false, None)?;
            json!({"run_id": run.run_id, "variant": now["sides"][0]["variant"], "continued": false, "generated": now["sides"][0]["generated"], "dropped": 0})
        }
    };
    if let Some(pace) = a.pace {
        run.set_pace(pace);
    }
    out["pace"] = run.state_json(false, None)?["params"]["pace"].clone();
    let entries = run.entries();
    Ok(ctx.finish("run_retune", out, &entries.iter().collect::<Vec<_>>()))
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct RetuneVariant {
    #[serde(default)]
    quant: Option<String>,
    #[serde(default)]
    top_k: Option<usize>,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct RunRetuneArgs {
    run_id: String,
    #[serde(default)]
    variant: Option<RetuneVariant>,
    #[serde(default)]
    pace: Option<bool>,
}

// ---- run_stop, run_state, run_close --------------------------------------------------------

pub fn run_stop_schema() -> Value {
    json!({"type": "object", "properties": {"run_id": p_run_id("The run to stop. What was shown is kept (state `stopped`) and can still be read and flagged.")}, "required": ["run_id"], "additionalProperties": false})
}

/// `run_stop`: stops a run and keeps what was shown. Answers as `run_state`.
pub fn run_stop(ctx: &Ctx, a: Value, _ctl: &JobCtl) -> Result<Value> {
    let a: RunIdArgs = args(a)?;
    let run = ctx.runs.find(&a.run_id)?;
    run.stop();
    let entries = run.entries();
    Ok(ctx.finish("run_stop", run.state_json(true, None)?, &entries.iter().collect::<Vec<_>>()))
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct RunIdArgs {
    run_id: String,
}

pub fn run_state_schema() -> Value {
    json!({
        "type": "object",
        "properties": {
            "run_id": p_run_id("The run. Left out: the runs of the calling client, without their text (where a reloaded front end starts)."),
            "tokens": {"type": "boolean", "default": true, "description": "Include each side's tokens with their statistics (default true)."},
            "compare": {
                "description": "Add the comparison figures: {a, b} names the two sides of the pair table (default 0 and 1); false or left out: none.",
                "anyOf": [
                    {"type": "boolean", "description": "false: no comparison. true: sides 0 and 1."},
                    {
                        "type": "object",
                        "description": "The two sides of the pair table.",
                        "properties": {
                            "a": {"type": "integer", "minimum": 0, "default": 0, "description": "The first side of the pair (default 0)."},
                            "b": {"type": "integer", "minimum": 0, "default": 1, "description": "The second side of the pair (default 1)."}
                        },
                        "additionalProperties": false
                    }
                ]
            },
            "wait_ms": {"type": "integer", "minimum": 0, "maximum": super::jobs::MAX_WAIT_MS, "default": 0, "description": "Long poll: return as soon as the run has ended, or after this many milliseconds (default 0)."}
        },
        "additionalProperties": false
    })
}

/// `run_state`: the truth about a run (the events are deltas of it), or the list of the
/// calling client's runs. Passive.
pub fn run_state(ctx: &Ctx, a: Value, ctl: &JobCtl) -> Result<Value> {
    let a: RunStateArgs = args(a)?;
    let wait_ms = a.wait_ms.unwrap_or(0);
    if wait_ms > super::jobs::MAX_WAIT_MS {
        return Err(bad(format!("wait_ms must be an integer 0..={}", super::jobs::MAX_WAIT_MS)));
    }
    let Some(run_id) = &a.run_id else {
        // (the pair of a comparison is read all the same: a wrong one is wrong for any run)
        compare_pair(&a.compare, 2)?;
        let listed: Vec<Value> = ctx.runs.of_client(&client()).iter().map(|r| r.summary_json()).collect();
        return Ok(ctx.finish("run_state", json!({"runs": listed}), &[]));
    };
    let run = ctx.runs.find(run_id)?;
    let pair = compare_pair(&a.compare, run.sides())?;
    if wait_ms > 0 {
        run.wait(Duration::from_millis(wait_ms), &|| ctl.cancelled());
        ctl.check()?;
    }
    let entries = run.entries();
    Ok(ctx.finish("run_state", run.state_json(a.tokens.unwrap_or(true), pair)?, &entries.iter().collect::<Vec<_>>()))
}

/// The two sides of the pair table `compare` names: none for `false` or nothing, sides 0
/// and 1 for `true` (the one side of a one-sided run twice), else `{a, b}` as given.
fn compare_pair(compare: &Option<Value>, sides: usize) -> Result<Option<(usize, usize)>> {
    #[derive(Deserialize)]
    #[serde(deny_unknown_fields)]
    struct Pair {
        #[serde(default)]
        a: Option<usize>,
        #[serde(default)]
        b: Option<usize>,
    }
    let second = 1.min(sides.saturating_sub(1));
    match compare {
        None | Some(Value::Null) | Some(Value::Bool(false)) => Ok(None),
        Some(Value::Bool(true)) => Ok(Some((0, second))),
        Some(v @ Value::Object(_)) => {
            let p: Pair = serde_json::from_value(v.clone()).map_err(|e| bad(format!("compare: {e}")))?;
            Ok(Some((p.a.unwrap_or(0), p.b.unwrap_or(second))))
        }
        Some(other) => Err(bad(format!("compare must be true, false or {{a, b}}, got {other}"))),
    }
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct RunStateArgs {
    #[serde(default)]
    run_id: Option<String>,
    #[serde(default)]
    tokens: Option<bool>,
    #[serde(default)]
    compare: Option<Value>,
    #[serde(default)]
    wait_ms: Option<u64>,
}

pub fn run_close_schema() -> Value {
    json!({"type": "object", "properties": {"run_id": p_run_id("The run to close: stopped if it still runs, then forgotten.")}, "required": ["run_id"], "additionalProperties": false})
}

/// `run_close`: stops a run if it runs, publishes `closed` and forgets it.
pub fn run_close(ctx: &Ctx, a: Value, _ctl: &JobCtl) -> Result<Value> {
    let a: RunIdArgs = args(a)?;
    if !ctx.runs.close(&a.run_id) {
        return Err(anyhow!("no run {:?} (it was closed, or never started)", a.run_id));
    }
    Ok(ctx.finish("run_close", json!({"run_id": a.run_id, "closed": true}), &[]))
}

// ---- run_flag ------------------------------------------------------------------------------

pub fn run_flag_schema() -> Value {
    json!({
        "type": "object",
        "properties": {
            "run_id": p_run_id("The run whose output is flagged. Its records are built from the run itself; a retuned run carries the tag live_retune."),
            "side": {"type": "integer", "minimum": 0, "default": 0, "description": "With `label`: the side that is judged (default 0)."},
            "label": {"type": "string", "enum": ["good", "bad"], "description": "Judge one side good or bad. Give this or `winner`."},
            "winner": {"type": "integer", "minimum": 0, "description": "Instead of `label`: the side that was picked, recorded as one preference against each other side. Needs every side finished."},
            "tags": {"type": ["array", "string"], "items": {"type": "string"}, "description": "Free-form tags: an array, or one string with commas or spaces between tags. Trimmed and de-duplicated."},
            "note": {"type": "string", "description": "Free text kept with the flag."},
            "rating": {"type": "number", "minimum": 1, "maximum": 5, "description": "1 (worst) to 5 (best), clamped. Scales the SFT weight of a good reply (rating / 5)."},
            "corrected_reply": {"type": "string", "description": "With `label`: what the output should have been. With it a bad output exports as a preference pair."},
            "ledger": {"type": "string", "description": "The ledger directory the records are appended to (required: no location is ever picked; an interactive front end sends the directory `settings_get` reports as in force for paths.flags)."}
        },
        "required": ["run_id", "ledger"],
        "additionalProperties": false
    })
}

/// `run_flag`: flags a side of a run good or bad, or records which side won, and appends
/// the records to the ledger. Publishes `flag` on the run's topic.
pub fn run_flag(ctx: &Ctx, a: Value, _ctl: &JobCtl) -> Result<Value> {
    let a: RunFlagArgs = args(a)?;
    if a.ledger.trim().is_empty() {
        return Err(bad("run_flag: ledger (the ledger directory, holding flags.jsonl) is required: nothing is written at a default location"));
    }
    let ledger = expand_home(&a.ledger);
    let tags = match a.tags {
        None | Some(Value::Null) => Vec::new(),
        Some(Value::String(s)) => flag::parse_tags(&s),
        Some(Value::Array(list)) => {
            let mut tags = Vec::new();
            for t in list {
                tags.extend(flag::parse_tags(t.as_str().ok_or_else(|| bad("run_flag: tags must be strings"))?));
            }
            tags
        }
        Some(other) => return Err(bad(format!("run_flag: tags must be an array of strings (or one comma-separated string), got {other}"))),
    };
    let run = ctx.runs.find(&a.run_id)?;
    let receipt = match (a.label.as_deref(), a.winner) {
        (Some(label), None) => {
            let label = Label::parse(label).ok_or_else(|| bad(format!("run_flag: label must be \"good\" or \"bad\", got {label:?}")))?;
            run.flag_side(ctx, a.side.unwrap_or(0), Verdict { label, tags, note: a.note, rating: a.rating, corrected_reply: a.corrected_reply }, &ledger)?
        }
        (None, Some(winner)) => {
            if a.side.is_some() || a.rating.is_some() || a.corrected_reply.is_some() {
                return Err(bad("run_flag: side, rating and corrected_reply go with label; a winner takes tags and note"));
            }
            run.flag_winner(ctx, winner, tags, a.note, &ledger)?
        }
        _ => return Err(bad("run_flag: give label (one side, good or bad) or winner (the side that was picked), not both")),
    };
    let entries = run.entries();
    let out = json!({"run_id": run.run_id, "flag_ids": [receipt.flag.id], "report": serde_json::to_value(&receipt)?});
    Ok(ctx.finish("run_flag", out, &entries.iter().collect::<Vec<_>>()))
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct RunFlagArgs {
    run_id: String,
    #[serde(default)]
    side: Option<usize>,
    #[serde(default)]
    label: Option<String>,
    #[serde(default)]
    winner: Option<usize>,
    #[serde(default)]
    tags: Option<Value>,
    #[serde(default)]
    note: Option<String>,
    #[serde(default)]
    rating: Option<f64>,
    #[serde(default)]
    corrected_reply: Option<String>,
    ledger: String,
}
