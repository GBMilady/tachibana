//! `generate`, `compare`, `score`, `verify`, and the jobs `eval` and `bench`.

use super::{args, bad, draw_seed, guard, lora_ops, mean, resolve_variant, variant_json, variant_schema, write_atomic, Cancelled, Ctx, JobCtl, SessionHold, VariantArg, TOOL_NAME, TOOL_VERSION};
use crate::eval::{self, EvalPrompt, Report, Variant};
use crate::gen::{self, GenEvent, GenParams, Side};
use crate::golden;
use crate::model::{Model, QuantMode, Session, Stats};
use crate::registry::{self, Entry};
use crate::sample::{SampleParams, Sampler};
use crate::tok::Utf8Stream;
use anyhow::{anyhow, Context, Result};
use serde::Deserialize;
use serde_json::{json, Value};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

/// Golden-check tolerances of the acceptance spec (`golden`, where the check itself is).
pub use crate::golden::{MAE_TOL as VERIFY_MAE_TOL, MAX_TOL as VERIFY_MAX_TOL};
pub const BENCH_TEXT: &str = "Residual connections carry information across transformer layers so gradient propagation and inference stay stable across depth. ";

fn model_prop() -> Value {
    json!({"type": "string", "description": "A model ID from `models`, a directory containing config.json and model.safetensors, or an external `provider:model_id`."})
}

// ---- generate / compare --------------------------------------------------------------------

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct GenerateArgs {
    model: String,
    prompt: String,
    #[serde(default)]
    variant: Option<VariantArg>,
    #[serde(default)]
    temperature: Option<f32>,
    #[serde(default)]
    top_p: Option<f32>,
    #[serde(default)]
    top_k: Option<usize>,
    #[serde(default)]
    min_p: Option<f32>,
    #[serde(default)]
    max_tokens: Option<usize>,
    #[serde(default)]
    seed: Option<u64>,
    #[serde(default)]
    stop: Option<String>,
    #[serde(default)]
    per_token: bool,
    #[serde(default)]
    chat: bool,
    #[serde(default)]
    system: Option<String>,
    #[serde(default)]
    enable_thinking: Option<bool>,
    #[serde(default)]
    reasoning_effort: Option<String>,
    #[serde(default)]
    record: bool,
    #[serde(default)]
    adapter: Option<String>,
    #[serde(default)]
    adapter_scale: Option<f64>,
}

fn sampling_props(o: &mut serde_json::Map<String, Value>) {
    o.insert("temperature".into(), json!({"type": "number", "minimum": 0, "default": 0.7, "description": "Sampling temperature (default 0.7; 0 = greedy)."}));
    o.insert("top_p".into(), json!({"type": "number", "default": 0.9, "description": "Nucleus mass (default 0.9; >= 1 disables)."}));
    o.insert("max_tokens".into(), json!({"type": "integer", "minimum": 1, "default": 128, "description": "New tokens at most (default 128)."}));
    o.insert("seed".into(), json!({"type": "integer", "minimum": 0, "description": "Sampling seed. Left out, one is drawn at random and returned."}));
}

pub fn generate_schema() -> Value {
    let mut props = serde_json::Map::new();
    props.insert("model".into(), model_prop());
    props.insert("models".into(), sides_schema("Instead of `model` / `variant`: any number of {model, variant?} sides, each generated on its own thread from the same prompt and seed. The result is then {seed, prompt, results: [...]} in input order."));
    props.insert("prompt".into(), json!({"type": "string", "description": "Prompt text. Special tokens in it are tokenized as specials."}));
    props.insert("variant".into(), variant_schema());
    sampling_props(&mut props);
    props.insert("top_k".into(), json!({"type": "integer", "minimum": 0, "description": "Optional top-k cap forwarded to external providers (e.g. 20 for Qwen4, 0 to disable for Inkling 2 Mini)."}));
    props.insert("min_p".into(), json!({"type": "number", "minimum": 0, "maximum": 1, "description": "Optional min-p threshold forwarded to external providers (e.g. 0 for Inkling 2 Mini)."}));
    props.insert("stop".into(), json!({"type": "string", "enum": ["eos+end", "none"], "default": "eos+end", "description": "Stop tokens: <|eos|> and <|end|> (default), or none."}));
    props.insert("per_token".into(), json!({"type": "boolean", "default": false, "description": "Include tokens: [{id, piece, logprob, entropy, rank}] (default false)."}));
    props.insert("chat".into(), json!({"type": "boolean", "default": false, "description": "Wrap the prompt as one user turn (chat template for native models; OpenAI `messages` for external providers)."}));
    props.insert("system".into(), json!({"type": "string", "description": "System text for `chat` (default: the built-in system prompt for native models; omitted if unset on external providers)."}));
    props.insert("enable_thinking".into(), json!({"type": "boolean", "description": "External providers (e.g. Qwen4): forward `chat_template_kwargs.enable_thinking` when explicitly set."}));
    props.insert("reasoning_effort".into(), json!({"type": "string", "description": "External providers (e.g. Inkling 2 Mini): forward `chat_template_kwargs.reasoning_effort` (`none`, `minimal`, `low`, `medium`, `high`, `xhigh`) only when explicitly set."}));
    props.insert("record".into(), json!({"type": "boolean", "default": false, "description": "Add `record`: the generation as a flag GenerationRecord (prompt ids, every token with its statistics, settings, seed, model and tokenizer hashes, the automatic assessment and reward), which flag_generation and flag_arena take as it is (default false). Under an `adapter` the record carries `adapter` {name, sha256, source, weight_fmt, scale, reference_checked}, so a flag on it does not pass for the base model's output."}));
    props.insert("adapter".into(), lora_ops::adapter_prop());
    props.insert("adapter_scale".into(), lora_ops::adapter_scale_prop());
    json!({"type": "object", "properties": props, "required": ["prompt"], "additionalProperties": false})
}

struct SideOut {
    /// Every sampled token in order, a stop token included.
    stats: Vec<crate::sample::TokenStat>,
    reason: Option<gen::StopReason>,
    text: String,
    tokens: Vec<Value>,
    logprobs: Vec<f64>,
    entropies: Vec<f64>,
    ids: Vec<u32>,
    stop_reason: String,
    mac_tps: f64,
    prime_ms: f64,
    prompt_tokens: usize,
    dropped: usize,
}

struct RunSpec {
    entry: Entry,
    model: Arc<Model>,
    quant: QuantMode,
    top_k: Option<usize>,
    /// The LNLR adapter this side runs under; `None` is the base model.
    adapter: Option<lora_ops::Active>,
    /// The governor reservation for this side's session.
    _hold: SessionHold,
}

fn prompt_text(prompt: &str, chat: bool, system: &Option<String>) -> String {
    if chat {
        gen::chat_prompt(system.as_deref().unwrap_or(gen::DEFAULT_SYSTEM), &[gen::Turn { user: prompt.to_string(), lain: None }])
    } else {
        prompt.to_string()
    }
}

fn stop_tokens(stop: &Option<String>) -> Result<Vec<u32>> {
    match stop.as_deref() {
        None | Some("eos+end") => Ok(GenParams::default_stop()),
        Some("none") => Ok(Vec::new()),
        Some(other) => Err(bad(format!("stop must be \"eos+end\" or \"none\", got {other:?}"))),
    }
}

/// Runs the sides in lockstep on one prompt. `stream` passes side 0's tokens to the sink.
fn run_sides(ctx: &Ctx, specs: &[RunSpec], prompt: &[u32], params: &GenParams, ctl: &JobCtl, stream: bool) -> Result<Vec<SideOut>> {
    let mut utf8: Vec<Utf8Stream> = specs.iter().map(|_| Utf8Stream::default()).collect();
    let mut prev: Vec<Option<u32>> = specs.iter().map(|_| prompt.last().copied()).collect();
    let mut out: Vec<SideOut> = specs
        .iter()
        .map(|_| SideOut { stats: Vec::new(), reason: None, text: String::new(), tokens: Vec::new(), logprobs: Vec::new(), entropies: Vec::new(), ids: Vec::new(), stop_reason: "stopped".into(), mac_tps: 0.0, prime_ms: 0.0, prompt_tokens: prompt.len(), dropped: 0 })
        .collect();
    ctl.set_total(params.max_tokens);
    let on_event = |ev: GenEvent| match ev {
        GenEvent::Primed { side, prompt_tokens, dropped, seconds } => {
            out[side].prompt_tokens = prompt_tokens;
            out[side].dropped = dropped;
            out[side].prime_ms = seconds * 1e3;
        }
        GenEvent::Token { side, index, stat, .. } => {
            let piece = utf8[side].push(ctx.tok.decode_token(prev[side], stat.id));
            prev[side] = Some(stat.id);
            let t = json!({"id": stat.id, "piece": piece, "logprob": stat.logprob, "entropy": stat.entropy, "rank": stat.rank});
            if stream && side == 0 {
                ctl.emit(&t);
                ctl.progress(index + 1, "generating");
            }
            let o = &mut out[side];
            o.stats.push(stat);
            o.text.push_str(&piece);
            o.ids.push(stat.id);
            o.logprobs.push(stat.logprob as f64);
            o.entropies.push(stat.entropy as f64);
            o.tokens.push(t);
        }
        GenEvent::Done { side, reason, tokens, gen_seconds } => {
            out[side].stop_reason = reason.label().to_string();
            out[side].reason = Some(reason);
            out[side].mac_tps = if gen_seconds > 0.0 { tokens as f64 / gen_seconds } else { 0.0 };
        }
    };
    if specs.iter().all(|s| s.adapter.is_none()) {
        let sides: Vec<Side> = specs.iter().map(|s| Side { model: s.model.clone(), quant: s.quant, top_k: s.top_k }).collect();
        gen::run(&sides, prompt, params, &ctl.cancel, on_event);
    } else {
        // `gen::Side` carries no adapter: adapted sides run through the same loop in lora_ops
        let sides: Vec<lora_ops::AdaptedSide> = specs.iter().map(|s| lora_ops::AdaptedSide { model: s.model.clone(), quant: s.quant, top_k: s.top_k, adapter: s.adapter.clone() }).collect();
        lora_ops::run_lockstep(&sides, prompt, params, &ctl.cancel, on_event)?;
    }
    for (o, u) in out.iter_mut().zip(utf8.iter_mut()) {
        o.text.push_str(&u.flush());
    }
    if ctl.cancelled() {
        return Err(anyhow::Error::new(Cancelled));
    }
    Ok(out)
}

fn side_json(spec: &RunSpec, o: SideOut, per_token: bool) -> Value {
    let n64 = spec.entry.n64_tps.filter(|t| *t > 0.0);
    let generated = o.ids.len();
    let mut v = json!({
        "model_id": spec.entry.id,
        "variant": variant_json(&spec.model, spec.quant, spec.top_k),
        "prompt_tokens": o.prompt_tokens,
        "dropped": o.dropped,
        "text": o.text,
        "generated": generated,
        "stop_reason": o.stop_reason,
        "mac_tps": o.mac_tps,
        "prime_ms": o.prime_ms,
        "n64_tps": spec.entry.n64_tps,
        "n64_est_seconds": n64.map(|t| (o.prompt_tokens + generated) as f64 / t),
        "mean_logprob": mean(o.logprobs.iter().copied()),
        "mean_entropy": mean(o.entropies.iter().copied()),
    });
    if per_token {
        v["tokens"] = Value::Array(o.tokens);
    }
    if let Some(a) = &spec.adapter {
        v["adapter"] = a.json();
    }
    v
}

/// The model, variant and adapter of one side, loaded and checked: an adapter that does
/// not fit the model is `adapter_incompatible` here, before anything runs.
fn spec(ctx: &Ctx, model: &str, variant: &Option<VariantArg>, adapter: Option<&str>, adapter_scale: Option<f64>) -> Result<RunSpec> {
    let (entry, model) = ctx.model(model)?;
    let (quant, top_k) = resolve_variant(&model, variant)?;
    let adapter = lora_ops::activate(ctx, adapter, adapter_scale, &model, &entry.id)?;
    let _hold = ctx.hold_sessions(&model, 0, 1, &format!("session on {}", entry.id))?;
    Ok(RunSpec { entry, model, quant, top_k, adapter, _hold })
}

/// The envelope keys of a single result; the merged result carries them once.
const ENVELOPE: [&str; 4] = ["schema", "tool", "generated_utc", "provenance"];

/// What a side may say about adapters: its own, or `null` to opt out of the call's.
fn side_adapter_props(p: &mut serde_json::Map<String, Value>) {
    p.insert("adapter".into(), lora_ops::adapter_prop_nullable("This side's Cart-LoRA adapter (a path, see adapter_load), instead of the call's `adapter`; null runs this side on the base model."));
    p.insert("adapter_scale".into(), json!({"type": "number", "minimum": 0, "maximum": 2, "description": "This side's adapter intensity, 0..=2 (default: the call's `adapter_scale`, else 1)."}));
}

fn side_schema(description: Option<&str>) -> Value {
    let mut p = serde_json::Map::new();
    p.insert("model".into(), model_prop());
    p.insert("variant".into(), variant_schema());
    side_adapter_props(&mut p);
    let mut v = json!({"type": "object", "properties": p, "required": ["model"], "additionalProperties": false});
    if let Some(d) = description {
        v["description"] = json!(d);
    }
    v
}

fn sides_schema(what: &str) -> Value {
    json!({"type": "array", "items": side_schema(None), "description": what})
}

/// The multi-model form of a single-model op: `models: [{model, variant?}]` (any number)
/// in place of `model` / `variant`. Each side runs the single-model op on its own thread,
/// with its own session and governor reservation; the results are merged in input order,
/// so they do not depend on scheduling. Returns the per-side results (without their
/// envelopes), the shared arguments, and the models for the provenance block.
fn fan_out(ctx: &Ctx, mut a: Value, ctl: &JobCtl, op: &str, seeded: bool, one: fn(&Ctx, Value, &JobCtl) -> Result<Value>) -> Result<(Vec<Value>, Value, Vec<Entry>)> {
    let obj = a.as_object_mut().ok_or_else(|| bad(format!("{op}: arguments must be an object")))?;
    let sides = match obj.remove("models") {
        Some(Value::Array(s)) if !s.is_empty() => s,
        _ => return Err(bad(format!("{op}: models must be a non-empty array of {{model, variant?}}"))),
    };
    if obj.contains_key("model") || obj.contains_key("variant") {
        return Err(bad(format!("{op}: give model (and variant) or models, not both")));
    }
    let mut parsed: Vec<CompareSideArgs> = Vec::new();
    for side in sides {
        parsed.push(match side {
            Value::String(model) => CompareSideArgs { model, variant: None, adapter: None, adapter_scale: None },
            other => serde_json::from_value(other).map_err(|e| bad(format!("{op}: models: {e}")))?,
        });
    }
    // one seed for every side, so the sides are comparable
    if seeded && obj.get("seed").map(|s| s.is_null()).unwrap_or(true) {
        obj.insert("seed".into(), json!(draw_seed()));
    }
    let entries: Vec<Entry> = parsed
        .iter()
        .filter(|p| !ctx.is_external_model(&p.model))
        .map(|p| ctx.resolve(&p.model))
        .collect::<Result<_>>()?;
    let children: Vec<JobCtl> = (0..parsed.len()).map(|i| JobCtl::new(format!("{}#{i}", ctl.job_id))).collect();
    let (ov, prepaid) = (guard::current(), guard::prepaid());
    let outcomes: Vec<Result<(Value, Vec<Value>)>> = std::thread::scope(|scope| {
        let handles: Vec<_> = parsed
            .iter()
            .zip(&children)
            .map(|(side, child)| {
                let mut args_i = a.clone();
                args_i["model"] = json!(side.model);
                if let Some(v) = &side.variant {
                    args_i["variant"] = serde_json::to_value(v).unwrap_or(Value::Null);
                }
                // a side's own adapter (or its `null`) replaces the call's
                if let Some(own) = &side.adapter {
                    args_i["adapter"] = json!(own);
                    if own.is_none() {
                        if let Some(o) = args_i.as_object_mut() {
                            o.remove("adapter_scale");
                        }
                    }
                }
                if let Some(scale) = side.adapter_scale {
                    args_i["adapter_scale"] = json!(scale);
                }
                let ov = ov.clone();
                scope.spawn(move || {
                    // the worker runs under the overrides of the op that started it
                    let _frame = guard::enter(ov, prepaid);
                    let r = one(ctx, args_i, child);
                    let warnings = guard::take_warnings();
                    r.map(|v| (v, warnings))
                })
            })
            .collect();
        while handles.iter().any(|h| !h.is_finished()) {
            if ctl.cancelled() {
                children.iter().for_each(|c| c.cancel.store(true, std::sync::atomic::Ordering::Relaxed));
            }
            std::thread::sleep(std::time::Duration::from_millis(2));
        }
        handles.into_iter().map(|h| h.join().unwrap_or_else(|_| Err(anyhow!("a side panicked")))).collect()
    });
    let mut results = Vec::new();
    for o in outcomes {
        let (mut v, warnings) = o?;
        guard::add_warnings(warnings);
        if let Some(o) = v.as_object_mut() {
            ENVELOPE.iter().for_each(|k| {
                o.remove(*k);
            });
        }
        results.push(v);
    }
    Ok((results, a, entries))
}

pub fn generate(ctx: &Ctx, a: Value, ctl: &JobCtl) -> Result<Value> {
    if a.get("models").map(|m| !m.is_null()).unwrap_or(false) {
        let (results, shared, entries) = fan_out(ctx, a, ctl, "generate", true, generate_one)?;
        let out = json!({"seed": shared["seed"], "prompt": results.first().map(|r| r["prompt"].clone()), "sides": results.len(), "results": results});
        return Ok(ctx.finish("generate", out, &entries.iter().collect::<Vec<_>>()));
    }
    generate_one(ctx, a, ctl)
}

/// What a side generated as a flag `GenerationRecord` (`generate {record: true}`): the
/// prompt as fed, every token, the settings and the hashes, ready for `flag_generation` and
/// `flag_arena`.
fn generation_record(ctx: &Ctx, s: &RunSpec, o: &SideOut, prompt: &[u32], params: &GenParams) -> crate::flag::GenerationRecord {
    use gen::StopReason;
    let stop = match o.reason {
        Some(StopReason::StopToken) => o.stats.last().filter(|t| params.stop.contains(&t.id)).map(|t| format!("token:{}", t.id)).unwrap_or_else(|| "stop_token".into()),
        Some(StopReason::MaxTokens) => "max_tokens".into(),
        Some(StopReason::ContextFull) => "context_full".into(),
        Some(StopReason::Cancelled) | None => "cancelled".into(),
    };
    crate::flag::generation_record(
        &ctx.tok,
        &crate::flag::GenerationInput {
            model: super::flag_ops::model_ref(ctx, &s.entry),
            // the output is the adapter's as much as the model's: the record says so
            adapter: s.adapter.as_ref().map(|a| a.run()).as_ref(),
            quant: s.quant.label(),
            top_k: s.model.cfg.is_moe().then(|| s.top_k.unwrap_or(s.model.native_top_k())),
            temperature: params.sample.temperature,
            top_p: params.sample.top_p,
            max_new: params.max_tokens,
            seed: params.seed,
            // a prompt longer than the context is fed without its head
            prompt_ids: &prompt[o.dropped.min(prompt.len())..],
            tokens: &o.stats,
            stop_ids: &params.stop,
            stop: Some(stop),
            tok_per_s: o.mac_tps,
        },
    )
}

fn generate_external(ctx: &Ctx, a: &GenerateArgs, ctl: &JobCtl) -> Result<Value> {
    let model = ctx.providers.resolve_and_load(&a.model)?;
    let desc = model.descriptor();
    if a.adapter.is_some() {
        return Err(crate::providers::CapabilityError::new(
            &desc.provider_id,
            &desc.id,
            crate::providers::Capability::AdapterHotSwap,
            desc.capabilities,
        )
        .into());
    }
    let seed = a.seed.unwrap_or_else(draw_seed);
    let temperature = a.temperature.unwrap_or(0.7);
    let top_p = a.top_p.unwrap_or(0.9);
    let max_tokens = a.max_tokens.unwrap_or(128);
    let mut messages = Vec::new();
    let prompt = if a.chat {
        if let Some(sys) = a.system.as_deref().filter(|s| !s.is_empty()) {
            messages.push(tachibana_core::chat_template::ChatMessage::system(sys));
        }
        messages.push(tachibana_core::chat_template::ChatMessage::user(&a.prompt));
        None
    } else {
        Some(a.prompt.clone())
    };
    let req = crate::providers::GenerateRequest {
        messages,
        prompt,
        max_tokens,
        temperature,
        top_p,
        top_k: a.top_k,
        min_p: a.min_p,
        repeat_penalty: None,
        seed: Some(seed),
        stop: Vec::new(),
        top_logprobs: a.per_token.then_some(5),
        enable_thinking: a.enable_thinking,
        reasoning_effort: a.reasoning_effort.clone(),
        chat_template_kwargs: None,
        extra_body: None,
    };
    let mut streamed_idx = 0usize;
    let mut on_chunk = |chunk: crate::providers::GenerateChunk| {
        if !chunk.text.is_empty() {
            ctl.emit(&json!({"index": streamed_idx, "piece": chunk.text}));
            streamed_idx += 1;
        } else if let Some(ref r) = chunk.reasoning {
            ctl.emit(&json!({"index": streamed_idx, "reasoning": r}));
            streamed_idx += 1;
        }
    };
    let resp = model.generate(&req, Some(&mut on_chunk))?;
    let generated = resp.completion_tokens.unwrap_or(streamed_idx);
    let mac_tps = resp
        .timings
        .as_ref()
        .and_then(|t| t.predicted_per_second)
        .unwrap_or_else(|| {
            if resp.elapsed_ms > 0 {
                generated as f64 / (resp.elapsed_ms as f64 / 1000.0)
            } else {
                0.0
            }
        });
    let prime_ms = resp.timings.as_ref().and_then(|t| t.prompt_ms).unwrap_or(0.0);
    let mut v = json!({
        "model_id": desc.qualified_id(),
        "provider": {
            "id": desc.provider_id,
            "model": desc.id,
            "family": desc.family,
            "format": desc.format,
            "location": desc.location,
        },
        "prompt_tokens": resp.prompt_tokens.unwrap_or(0),
        "dropped": 0,
        "text": resp.text,
        "generated": generated,
        "stop_reason": resp.finish_reason,
        "mac_tps": mac_tps,
        "prime_ms": prime_ms,
        "elapsed_ms": resp.elapsed_ms,
        "seed": seed,
        "temperature": temperature,
        "top_p": top_p,
        "prompt": a.prompt,
    });
    if let Some(ref r) = resp.reasoning {
        v["reasoning"] = json!(r);
    }
    if let Some(ref t) = resp.timings {
        v["timings"] = serde_json::to_value(t)?;
    }
    if a.per_token && !resp.logprobs.is_empty() {
        v["tokens"] = Value::Array(
            resp.logprobs
                .iter()
                .map(|lp| {
                    json!({
                        "piece": lp.token,
                        "logprob": lp.logprob,
                        "top_alternatives": lp.top_alternatives,
                    })
                })
                .collect(),
        );
    }
    Ok(ctx.finish("generate", v, &[]))
}

fn generate_one(ctx: &Ctx, a: Value, ctl: &JobCtl) -> Result<Value> {
    let a: GenerateArgs = args(a)?;
    if ctx.is_external_model(&a.model) {
        return generate_external(ctx, &a, ctl);
    }
    let s = spec(ctx, &a.model, &a.variant, a.adapter.as_deref(), a.adapter_scale)?;
    let text = prompt_text(&a.prompt, a.chat, &a.system);
    let prompt = ctx.tok.encode(&text, true, false);
    let seed = a.seed.unwrap_or_else(draw_seed);
    let (temperature, top_p) = (a.temperature.unwrap_or(0.7), a.top_p.unwrap_or(0.9));
    let params = GenParams { sample: SampleParams { temperature, top_p }, max_tokens: a.max_tokens.unwrap_or(128), seed, stop: stop_tokens(&a.stop)? };
    let o = run_sides(ctx, std::slice::from_ref(&s), &prompt, &params, ctl, true)?.pop().ok_or_else(|| anyhow!("no output"))?;
    let record = a.record.then(|| generation_record(ctx, &s, &o, &prompt, &params));
    let mut v = side_json(&s, o, a.per_token);
    if let Some(r) = record {
        v["record"] = serde_json::to_value(r)?;
    }
    v["seed"] = json!(seed);
    v["temperature"] = json!(temperature);
    v["top_p"] = json!(top_p);
    v["prompt"] = json!(text);
    Ok(ctx.finish("generate", v, &[&s.entry]))
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct CompareSideArgs {
    model: String,
    #[serde(default)]
    variant: Option<VariantArg>,
    /// Absent: the call's adapter. `null`: none. A path: this side's own.
    #[serde(default, deserialize_with = "lora_ops::de_side_adapter")]
    adapter: Option<Option<String>>,
    #[serde(default)]
    adapter_scale: Option<f64>,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct CompareArgs {
    #[serde(default)]
    a: Option<CompareSideArgs>,
    #[serde(default)]
    b: Option<CompareSideArgs>,
    /// Any number of sides; `a` / `b` is the two-sided alias.
    #[serde(default)]
    sides: Option<Vec<CompareSideArgs>>,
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
    per_token: Option<bool>,
    /// The adapter of every side that does not say otherwise.
    #[serde(default)]
    adapter: Option<String>,
    #[serde(default)]
    adapter_scale: Option<f64>,
}

pub fn compare_schema() -> Value {
    let side = |d: &str| side_schema(Some(d));
    let mut props = serde_json::Map::new();
    props.insert("a".into(), side("The first side: a model under a variant. Give `a` and `b`, or `sides`."));
    props.insert("b".into(), side("The second side."));
    props.insert("sides".into(), sides_schema("Instead of `a` / `b`: any number of {model, variant?} sides (2 or more), generated in lockstep. The result is then {sides: [...], pairs: [{a, b, common, same_tokens, agreement, first_divergence}]} over every pair of side indices."));
    props.insert("prompt".into(), json!({"type": "string", "description": "Prompt text, the same for every side. Special tokens in it are tokenized as specials."}));
    sampling_props(&mut props);
    props.insert("per_token".into(), json!({"type": "boolean", "default": true, "description": "Include each side's tokens (default true)."}));
    props.insert("adapter".into(), json!({"type": "string", "description": "A Cart-LoRA adapter (a path, see adapter_load) for every side that does not give its own `adapter`. To set a model against itself with and without an adapter, give `adapter` on one side only (or here, with `adapter: null` on the other). Each adapted side carries `adapter` {…, reference_checked}."}));
    props.insert("adapter_scale".into(), lora_ops::adapter_scale_prop());
    json!({"type": "object", "properties": props, "required": ["prompt"], "additionalProperties": false})
}

pub fn compare(ctx: &Ctx, a: Value, ctl: &JobCtl) -> Result<Value> {
    let a: CompareArgs = args(a)?;
    // `a` / `b` keeps the two-sided result shape; `sides` gives the N-sided one
    let (side_args, legacy) = match (a.a, a.b, a.sides) {
        (Some(x), Some(y), None) => (vec![x, y], true),
        (None, None, Some(s)) if s.len() >= 2 => (s, false),
        (None, None, Some(_)) => return Err(bad("compare: sides needs at least two entries")),
        _ => return Err(bad("compare: give a and b, or sides (not both)")),
    };
    if side_args.iter().any(|s| ctx.is_external_model(&s.model)) {
        let seed = a.seed.unwrap_or_else(draw_seed);
        let per_token = a.per_token.unwrap_or(false);
        let mut sides: Vec<Value> = Vec::with_capacity(side_args.len());
        let mut native_entries: Vec<Entry> = Vec::new();
        for s in &side_args {
            if !ctx.is_external_model(&s.model) {
                native_entries.push(ctx.resolve(&s.model)?);
            }
            let mut ga = json!({
                "model": s.model,
                "prompt": a.prompt,
                "temperature": a.temperature.unwrap_or(0.7),
                "top_p": a.top_p.unwrap_or(0.9),
                "max_tokens": a.max_tokens.unwrap_or(128),
                "seed": seed,
                "per_token": per_token,
            });
            if let Some(v) = &s.variant {
                ga["variant"] = serde_json::to_value(v)?;
            }
            let mut out = generate_one(ctx, ga, ctl)?;
            if let Some(o) = out.as_object_mut() {
                for k in ENVELOPE {
                    o.remove(k);
                }
            }
            sides.push(out);
        }
        let pair_chars = |i: usize, j: usize| {
            let sa: Vec<char> = sides[i]["text"].as_str().unwrap_or("").chars().collect();
            let sb: Vec<char> = sides[j]["text"].as_str().unwrap_or("").chars().collect();
            let common = sa.len().min(sb.len());
            let same = (0..common).filter(|&k| sa[k] == sb[k]).count();
            let first_divergence = (0..common).find(|&k| sa[k] != sb[k]);
            (common, same, first_divergence)
        };
        let pairs: Vec<Value> = (0..sides.len())
            .flat_map(|i| (i + 1..sides.len()).map(move |j| (i, j)))
            .map(|(i, j)| {
                let (common, same, first_divergence) = pair_chars(i, j);
                json!({"a": i, "b": j, "common": common, "same_chars": same, "agreement": if common > 0 { same as f64 / common as f64 } else { 1.0 }, "first_divergence": first_divergence})
            })
            .collect();
        let (common, same, first_divergence) = pair_chars(0, 1);
        let refs: Vec<&Entry> = native_entries.iter().collect();
        let v = if legacy {
            let b = sides.pop().unwrap();
            let a_side = sides.pop().unwrap();
            json!({"seed": seed, "prompt": a.prompt, "a": a_side, "b": b, "common": common, "same_chars": same, "first_divergence": first_divergence})
        } else {
            json!({"seed": seed, "prompt": a.prompt, "sides": sides, "pairs": pairs})
        };
        return Ok(ctx.finish("compare", v, &refs));
    }
    // every side is loaded and its adapter checked before any side generates
    let specs: Vec<RunSpec> = side_args
        .iter()
        .map(|s| {
            let (adapter, scale) = lora_ops::side_choice((a.adapter.as_deref(), a.adapter_scale), (&s.adapter, s.adapter_scale))?;
            spec(ctx, &s.model, &s.variant, adapter, scale)
        })
        .collect::<Result<_>>()?;
    if a.adapter_scale.is_some() && specs.iter().all(|s| s.adapter.is_none()) {
        return Err(bad("adapter_scale needs an adapter on at least one side"));
    }
    let prompt = ctx.tok.encode(&a.prompt, true, false);
    let seed = a.seed.unwrap_or_else(draw_seed);
    let params = GenParams { sample: SampleParams { temperature: a.temperature.unwrap_or(0.7), top_p: a.top_p.unwrap_or(0.9) }, max_tokens: a.max_tokens.unwrap_or(128), seed, stop: GenParams::default_stop() };
    let outs = run_sides(ctx, &specs, &prompt, &params, ctl, false)?;
    // pairwise agreement and first divergence, over every pair of sides
    let pair = |i: usize, j: usize| {
        let common = outs[i].ids.len().min(outs[j].ids.len());
        let same = (0..common).filter(|&t| outs[i].ids[t] == outs[j].ids[t]).count();
        let first_divergence = (0..common).find(|&t| outs[i].ids[t] != outs[j].ids[t]);
        (common, same, first_divergence)
    };
    let pairs: Vec<Value> = (0..specs.len())
        .flat_map(|i| (i + 1..specs.len()).map(move |j| (i, j)))
        .map(|(i, j)| {
            let (common, same, first_divergence) = pair(i, j);
            json!({"a": i, "b": j, "common": common, "same_tokens": same, "agreement": if common > 0 { same as f64 / common as f64 } else { 1.0 }, "first_divergence": first_divergence})
        })
        .collect();
    let (common, same, first_divergence) = pair(0, 1);
    let per_token = a.per_token.unwrap_or(true);
    let refs: Vec<&Entry> = specs.iter().map(|s| &s.entry).collect();
    let mut sides: Vec<Value> = specs.iter().zip(outs).map(|(s, o)| side_json(s, o, per_token)).collect();
    let v = if legacy {
        let b = sides.pop().unwrap();
        let a_side = sides.pop().unwrap();
        json!({"seed": seed, "prompt": a.prompt, "a": a_side, "b": b, "common": common, "same_tokens": same, "first_divergence": first_divergence})
    } else {
        json!({"seed": seed, "prompt": a.prompt, "sides": sides, "pairs": pairs})
    };
    Ok(ctx.finish("compare", v, &refs))
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct ScoreArgs {
    model: String,
    #[serde(default)]
    text: Option<String>,
    #[serde(default)]
    file: Option<String>,
    #[serde(default)]
    variant: Option<VariantArg>,
    #[serde(default)]
    per_token: bool,
    /// Token IDs to score as they are (no `<|bos|>` is added).
    #[serde(default)]
    ids: Option<Vec<u32>>,
    #[serde(default)]
    adapter: Option<String>,
    #[serde(default)]
    adapter_scale: Option<f64>,
}

pub fn score_schema() -> Value {
    json!({
        "type": "object",
        "description": "Scores `text` (or the contents of `file`, or the token IDs in `ids`). A leading <|bos|> is added to a text, not to `ids`; an input longer than the model context is cut into seq_len windows, each scored from an empty cache.",
        "properties": {
            "model": model_prop(),
            "models": sides_schema("Instead of `model` / `variant`: any number of {model, variant?} sides, each scored on its own thread. The result is then {results: [...]} in input order."),
            "text": {"type": "string", "description": "The text to score. Give this, `file` or `ids`."},
            "file": {"type": "string", "description": "A text file to score instead of `text`."},
            "ids": {"type": "array", "items": {"type": "integer", "minimum": 0}, "description": "Token IDs to score instead of `text`, fed exactly as given: no <|bos|> is added. The first ID is context only; `tokens[j]` is then the log-probability of ids[j + 1]."},
            "variant": variant_schema(),
            "per_token": {"type": "boolean", "default": false, "description": "Include tokens: [{id, piece, logprob}] for every scored token (default false)."},
            "adapter": lora_ops::adapter_prop(),
            "adapter_scale": lora_ops::adapter_scale_prop()
        },
        "required": [],
        "additionalProperties": false
    })
}

pub fn score(ctx: &Ctx, a: Value, ctl: &JobCtl) -> Result<Value> {
    if a.get("models").map(|m| !m.is_null()).unwrap_or(false) {
        let (results, _, entries) = fan_out(ctx, a, ctl, "score", false, score_one)?;
        return Ok(ctx.finish("score", json!({"sides": results.len(), "results": results}), &entries.iter().collect::<Vec<_>>()));
    }
    score_one(ctx, a, ctl)
}

fn score_one(ctx: &Ctx, a: Value, ctl: &JobCtl) -> Result<Value> {
    let a: ScoreArgs = args(a)?;
    enum Input {
        Text(String),
        Ids(Vec<u32>),
    }
    let input = match (&a.text, &a.file, a.ids) {
        (Some(t), None, None) => Input::Text(t.clone()),
        (None, Some(f), None) => {
            let p = registry::expand_home(f);
            Input::Text(std::fs::read_to_string(&p).with_context(|| format!("reading {}", p.display()))?)
        }
        (None, None, Some(ids)) => Input::Ids(ids),
        (None, None, None) => return Err(bad("give text, file or ids")),
        _ => return Err(bad("give one of text, file and ids, not several")),
    };
    let s = spec(ctx, &a.model, &a.variant, a.adapter.as_deref(), a.adapter_scale)?;
    let ids = match input {
        Input::Text(text) => ctx.tok.encode(&text, true, false),
        Input::Ids(ids) => {
            if let Some(bad_id) = ids.iter().find(|&&i| i as usize >= s.model.cfg.vocab_size) {
                return Err(bad(format!("ids: token {bad_id} is outside the vocabulary of {} tokens", s.model.cfg.vocab_size)));
            }
            ids
        }
    };
    let cap = s.model.capacity();
    ctl.set_total(ids.chunks(cap).map(|w| w.len().saturating_sub(1)).sum());
    let mut sess = Session::new(s.model.clone(), s.quant);
    if let Some(k) = s.top_k {
        sess.set_top_k(k);
    }
    if let Some(ad) = &s.adapter {
        // checked in `spec`; `reset` between windows keeps the adapter attached
        sess.set_adapter(Some(ad.adapter().clone())).map_err(|e| anyhow!("{e}"))?;
        sess.set_adapter_scale(ad.scale);
    }
    let mut sampler = Sampler::default();
    let mut stats = Stats::default();
    let (mut nll, mut n, mut windows) = (0f64, 0usize, 0usize);
    let mut tokens = Vec::new();
    let t0 = Instant::now();
    // the scoring rule of `eval`: the first token of a window is context only
    for win in ids.chunks(cap) {
        if win.len() < 2 {
            continue;
        }
        windows += 1;
        sess.reset();
        for t in 0..win.len() - 1 {
            ctl.check()?;
            let logits = sess.step(win[t]);
            let x = sampler.nll(logits, win[t + 1]);
            nll += x;
            n += 1;
            if a.per_token {
                tokens.push(json!({"id": win[t + 1], "piece": String::from_utf8_lossy(&ctx.tok.pieces[win[t + 1] as usize].text), "logprob": -x}));
            }
            if n % 32 == 0 {
                ctl.progress(n, "scoring");
            }
        }
        stats.merge(&sess.stats);
    }
    if n == 0 {
        return Err(bad("nothing to score: the text is empty (ids need at least two tokens)"));
    }
    let seconds = t0.elapsed().as_secs_f64();
    let ce = nll / n as f64;
    let mut v = json!({
        "model_id": s.entry.id,
        "variant": variant_json(&s.model, s.quant, s.top_k),
        "tokens_scored": n,
        "windows": windows,
        "ce": ce,
        "ppl": ce.exp(),
        "relu2_active_pct": stats.relu_active_frac().map(|f| f * 100.0),
        "block_active_pct": stats.block_active_frac().map(|f| f * 100.0),
        "expert_load": stats.expert_load(),
        "mac_tps": if seconds > 0.0 { n as f64 / seconds } else { 0.0 },
    });
    if a.per_token {
        v["tokens"] = Value::Array(tokens);
    }
    if let Some(ad) = &s.adapter {
        v["adapter"] = ad.json();
    }
    Ok(ctx.finish("score", v, &[&s.entry]))
}

// ---- verify (golden_check.json) ----------------------------------------------------------

#[derive(Debug, Deserialize, Default)]
#[serde(deny_unknown_fields)]
struct VerifyArgs {
    #[serde(default)]
    models: Vec<String>,
}

pub fn verify_schema() -> Value {
    json!({
        "type": "object",
        "properties": {
            "models": {"type": "array", "items": model_prop(), "description": "Models to verify (default: every runnable model under the root)."}
        },
        "additionalProperties": false
    })
}

/// One entry of a golden file as the op reports it (`golden::check` at the spec tolerances).
fn verify_variant(model: &Arc<Model>, g: &Value, name: &str, quant: QuantMode, k: Option<usize>) -> Result<Value> {
    let c = golden::check(model, g, quant, k, golden::Tolerances::default()).map_err(|e| anyhow!("{name}: {}", e.what()))?;
    let failures: Vec<String> = c.failures.iter().map(|f| f.to_string()).collect();
    Ok(json!({
        "variant": name,
        "quant": super::quant_name(quant),
        "top_k": k,
        "top8_mae": c.top8_mae,
        "max_err": c.max_err,
        "mean_delta": c.mean_delta,
        "std_delta": c.std_delta,
        "argmax_ok": c.argmax_ok,
        "top5_ok": c.top5_ok,
        "pass": failures.is_empty(),
        "failures": failures,
    }))
}

/// Compares each model with its `golden_check.json` (the PyTorch reference's top-8 logits
/// and full-vocab mean/std on a short prompt): `fp32`, `qat_sim`, and `fp32_k2` / `fp32_k4`
/// when present, at the spec tolerances. The same comparison as `tests/parity.rs`.
pub fn verify(ctx: &Ctx, a: Value, ctl: &JobCtl) -> Result<Value> {
    let a: VerifyArgs = args(a)?;
    let entries = ctx.select(&a.models)?;
    ctl.set_total(entries.len());
    let mut models = Vec::new();
    let mut all = true;
    for (mi, e) in entries.iter().enumerate() {
        ctl.check()?;
        ctl.progress(mi, &e.id);
        let run = || -> Result<Vec<Value>> {
            let path = e.dir.join(golden::FILE);
            let g: Value = serde_json::from_str(&std::fs::read_to_string(&path).with_context(|| format!("reading {}", path.display()))?).with_context(|| format!("parsing {}", path.display()))?;
            let model = ctx.load(e)?;
            let _hold = ctx.hold_sessions(&model, 0, 1, &format!("verify {}", e.id))?;
            golden::plan(&g).into_iter().map(|(name, quant, k)| verify_variant(&model, g.get(name).ok_or_else(|| anyhow!("golden_check.json has no {name:?}"))?, name, quant, k)).collect()
        };
        let m = match run() {
            Ok(variants) => {
                let pass = variants.iter().all(|v| v["pass"] == json!(true));
                json!({"model_id": e.id, "variants": variants, "pass": pass})
            }
            // a memory-guard refusal is the op's outcome, not a failed check
            Err(err) if super::guard::refusal(&err).is_some() => return Err(err),
            Err(err) => json!({"model_id": e.id, "variants": [], "pass": false, "error": format!("{err:#}")}),
        };
        all &= m["pass"] == json!(true);
        ctl.partial(&m);
        models.push(m);
    }
    ctl.progress(entries.len(), "done");
    let refs: Vec<&Entry> = entries.iter().collect();
    Ok(ctx.finish("verify", json!({"mae_tolerance": VERIFY_MAE_TOL, "max_tolerance": VERIFY_MAX_TOL, "models": models, "pass": all}), &refs))
}

// ---- job artifacts -----------------------------------------------------------------------

/// `<out_dir>/<job_id>/{status.json, result.json, report.md}`, each written through a
/// temporary file and a rename.
struct Artifacts {
    dir: PathBuf,
    op: &'static str,
    job_id: String,
}

impl Artifacts {
    fn begin(out_dir: &str, op: &'static str, ctl: &JobCtl) -> Result<Self> {
        let dir = registry::expand_home(out_dir).join(&ctl.job_id);
        let a = Self { dir, op, job_id: ctl.job_id.clone() };
        a.status("running", None)?;
        Ok(a)
    }

    fn status(&self, state: &str, error: Option<&str>) -> Result<()> {
        let v = json!({"job_id": self.job_id, "op": self.op, "state": state, "error": error, "updated_utc": eval::utc_now().0, "tool": {"name": TOOL_NAME, "version": TOOL_VERSION}});
        write_atomic(&self.dir.join("status.json"), serde_json::to_string_pretty(&v)?.as_bytes())
    }

    fn path(&self, name: &str) -> String {
        self.dir.join(name).display().to_string()
    }

    /// Records how the job ended when its body failed or was cancelled.
    fn close<T>(&self, r: Result<T>) -> Result<T> {
        if let Err(e) = &r {
            let state = if super::is_cancelled(e) { "cancelled" } else { "failed" };
            let _ = self.status(state, Some(&format!("{e:#}")));
        }
        r
    }

    fn write(&self, name: &str, bytes: &[u8]) -> Result<()> {
        write_atomic(&self.dir.join(name), bytes)
    }
}

fn pretty(v: &Value) -> Result<Vec<u8>> {
    Ok(serde_json::to_string_pretty(v)?.into_bytes())
}

// ---- eval --------------------------------------------------------------------------------

#[derive(Debug, Deserialize, Default)]
#[serde(deny_unknown_fields)]
struct EvalArgs {
    #[serde(default)]
    models: Vec<String>,
    #[serde(default)]
    variants: Option<Vec<VariantArg>>,
    #[serde(default)]
    builtin: Option<bool>,
    #[serde(default)]
    files: Vec<String>,
    #[serde(default)]
    texts: Vec<String>,
    #[serde(default)]
    out_dir: Option<String>,
    #[serde(default)]
    label: Option<String>,
    /// Models evaluated at once (default 1). Results are in input order either way.
    #[serde(default)]
    parallel_models: Option<usize>,
}

pub fn eval_schema() -> Value {
    json!({
        "type": "object",
        "properties": {
            "models": {"type": "array", "items": model_prop(), "description": "Default: every runnable model under the root."},
            "variants": {"type": "array", "items": variant_schema(), "description": "Variants to run for every model. Default per model: fp32, n64, and for a MoE with 4+ experts n64 at k=2 and k=4."},
            "builtin": {"type": "boolean", "default": true, "description": "Include <root>/eval_prompts.json (default true)."},
            "files": {"type": "array", "items": {"type": "string"}, "description": "Extra prompt files: .txt (one document), .jsonl (one prompt per line), .json (eval_prompts layout)."},
            "texts": {"type": "array", "items": {"type": "string"}, "description": "Extra inline texts, each scored as its own prompt."},
            "parallel_models": {"type": "integer", "minimum": 1, "default": 1, "description": "Models evaluated at once, each on its own thread (default 1). The results are in input order and the same numbers either way."},
            "out_dir": {"type": "string", "description": "Directory for artifacts. The job writes <out_dir>/<job_id>/{status.json, result.json, report.md}."},
            "label": {"type": "string", "description": "A free label recorded in the result (a run name, a checkpoint step)."}
        },
        "required": ["out_dir"],
        "additionalProperties": false
    })
}

fn inline_prompts(texts: &[String]) -> Vec<EvalPrompt> {
    texts.iter().enumerate().filter(|(_, t)| !t.is_empty()).map(|(i, t)| EvalPrompt { id: format!("text:{}", i + 1), category: "Inline".into(), mode: "complete".into(), text: t.clone(), source: "inline".into() }).collect()
}

/// The variants to run for one model: the requested ones (a top-k on a dense model
/// collapses onto the plain variant), else the suite's defaults.
fn eval_variants(model: &Model, requested: &Option<Vec<VariantArg>>) -> Result<Vec<Variant>> {
    let Some(list) = requested else { return Ok(eval::default_variants(model)) };
    let mut out: Vec<Variant> = Vec::new();
    for v in list {
        let (quant, top_k) = resolve_variant(model, &Some(v.clone()))?;
        let variant = Variant { quant, top_k };
        if !out.contains(&variant) {
            out.push(variant);
        }
    }
    if out.is_empty() {
        return Err(bad("variants is empty"));
    }
    Ok(out)
}

/// The rows of an eval report every list marks: `{n64_ce?: index}`, the first row with the
/// lowest cross-entropy among those that did not run in FP32 (none: the key is left out).
pub fn eval_best(results: &[crate::eval::VariantResult]) -> Value {
    let mut best: Option<usize> = None;
    for (i, r) in results.iter().enumerate() {
        if r.quant != "FP32" && best.map(|b| r.ce < results[b].ce).unwrap_or(true) {
            best = Some(i);
        }
    }
    match best {
        Some(i) => json!({"n64_ce": i}),
        None => json!({}),
    }
}

/// `best` of the rows an eval job has scored so far, in the order they arrived (the
/// `index` of its `partial` events): what stands beside each row on the stream, so that a
/// list marks the best row while the suite runs. The same rule as the result's `best`;
/// with `parallel_models` above 1 the rows arrive in another order than the result lists
/// them, and so the two indices count differently.
fn best_so_far(rows: &[Value]) -> Value {
    let mut best: Option<(usize, f64)> = None;
    for (i, r) in rows.iter().enumerate() {
        let Some(ce) = r["ce"].as_f64() else { continue };
        if r["quant"] != "FP32" && best.map(|(_, b)| ce < b).unwrap_or(true) {
            best = Some((i, ce));
        }
    }
    match best {
        Some((i, _)) => json!({"best": {"n64_ce": i}}),
        None => json!({"best": {}}),
    }
}

pub fn eval(ctx: &Ctx, a: Value, ctl: &JobCtl) -> Result<Value> {
    let a: EvalArgs = args(a)?;
    let out_dir = a.out_dir.clone().ok_or_else(|| bad("out_dir is required: the job writes <out_dir>/<job_id>/{status.json, result.json, report.md}"))?;
    let mut prompts: Vec<EvalPrompt> = if a.builtin.unwrap_or(true) { eval::load_builtin(&ctx.root)? } else { Vec::new() };
    for f in &a.files {
        prompts.extend(eval::load_custom(&registry::expand_home(f))?);
    }
    prompts.extend(inline_prompts(&a.texts));
    if prompts.is_empty() {
        return Err(bad("nothing to evaluate: builtin prompts off and no files or texts"));
    }
    let entries = ctx.select(&a.models)?;
    let art = Artifacts::begin(&out_dir, "eval", ctl)?;
    let body = || -> Result<Value> {
        let mut plan = Vec::new();
        let mut total = 0usize;
        for e in &entries {
            let model = ctx.load(e)?;
            let variants = eval_variants(&model, &a.variants)?;
            total += variants.len() * eval::planned_steps(&ctx.tok, &prompts, model.capacity());
            plan.push((e, model, variants));
        }
        ctl.set_total(total);
        let parallel = a.parallel_models.unwrap_or(1).clamp(1, plan.len().max(1));
        let mut results = Vec::new();
        if parallel <= 1 {
            let mut base = 0usize;
            for (e, model, variants) in &plan {
                for v in variants {
                    let label = format!("{} · {}", e.id, v.label());
                    let mut last = 0usize;
                    let r = eval::eval_variant(model, Some(e), &ctx.tok, &prompts, *v, &ctl.cancel, |steps| {
                        last = steps;
                        ctl.progress(base + steps, &label);
                    })
                    .ok_or_else(|| anyhow::Error::new(Cancelled))?;
                    base += last;
                    ctl.partial_with(&r, best_so_far);
                    results.push(r);
                }
            }
        } else {
            // one model per worker; each model's rows land in its own slot, so the merged
            // order is the input order whatever finishes first
            let next = std::sync::atomic::AtomicUsize::new(0);
            let steps_done = std::sync::atomic::AtomicUsize::new(0);
            let slots: Vec<std::sync::Mutex<Option<Vec<_>>>> = plan.iter().map(|_| std::sync::Mutex::new(None)).collect();
            std::thread::scope(|scope| {
                for _ in 0..parallel {
                    scope.spawn(|| loop {
                        let i = next.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                        let Some((e, model, variants)) = plan.get(i) else { break };
                        let mut rows = Vec::new();
                        for v in variants {
                            let label = format!("{} · {}", e.id, v.label());
                            let mut last = 0usize;
                            let r = eval::eval_variant(model, Some(e), &ctx.tok, &prompts, *v, &ctl.cancel, |steps| {
                                let total = steps_done.fetch_add(steps - last, std::sync::atomic::Ordering::SeqCst) + (steps - last);
                                last = steps;
                                ctl.progress(total, &label);
                            });
                            match r {
                                Some(r) => {
                                    ctl.partial_with(&r, best_so_far);
                                    rows.push(r);
                                }
                                None => return,
                            }
                        }
                        *slots[i].lock().unwrap() = Some(rows);
                    });
                }
            });
            for slot in slots {
                results.extend(slot.into_inner().unwrap().ok_or_else(|| anyhow::Error::new(Cancelled))?);
            }
        }
        let best = eval_best(&results);
        let report = Report::new(&ctx.tok, &prompts, results);
        let md = report.to_markdown();
        let refs: Vec<&Entry> = entries.iter().collect();
        let result = ctx.finish(
            "eval",
            json!({
                "job_id": ctl.job_id,
                "label": a.label,
                "parallel_models": parallel,
                "report": serde_json::to_value(&report)?,
                "best": best,
                "artifacts": {"dir": art.dir.display().to_string(), "json": art.path("result.json"), "md": art.path("report.md"), "status": art.path("status.json")},
            }),
            &refs,
        );
        art.write("report.md", md.as_bytes())?;
        art.write("result.json", &pretty(&result)?)?;
        art.status("done", None)?;
        Ok(result)
    };
    art.close(body())
}

// ---- bench -------------------------------------------------------------------------------

#[derive(Debug, Deserialize, Default)]
#[serde(deny_unknown_fields)]
struct BenchArgs {
    #[serde(default)]
    models: Vec<String>,
    #[serde(default)]
    variants: Option<Vec<VariantArg>>,
    #[serde(default)]
    prompt_tokens: Option<Vec<usize>>,
    #[serde(default)]
    new_tokens: Option<usize>,
    #[serde(default)]
    repeats: Option<usize>,
    #[serde(default)]
    warmup: Option<usize>,
    #[serde(default)]
    seed: Option<u64>,
    #[serde(default)]
    out_dir: Option<String>,
    /// Wait until no other operation is running before measuring.
    #[serde(default)]
    exclusive: bool,
}

pub fn bench_schema() -> Value {
    json!({
        "type": "object",
        "properties": {
            "models": {"type": "array", "items": model_prop(), "description": "Default: every runnable model under the root."},
            "variants": {"type": "array", "items": variant_schema(), "description": "Default per model: fp32, n64, and for a MoE with 4+ experts n64 at k=2 and k=4."},
            "prompt_tokens": {"type": "array", "items": {"type": "integer", "minimum": 2}, "default": [16], "description": "Prompt lengths to prime with (default [16]). Each must be below the model's seq_len."},
            "exclusive": {"type": "boolean", "default": false, "description": "Wait until no other operation is running before measuring (default false). Nothing is prevented from starting meanwhile: `contended` still says whether the run had company."},
            "new_tokens": {"type": "integer", "minimum": 1, "default": 256, "description": "Tokens generated per run (default 256; a run ends early at the model's context)."},
            "repeats": {"type": "integer", "minimum": 1, "default": 3, "description": "Measured runs per row (default 3)."},
            "warmup": {"type": "integer", "minimum": 0, "default": 1, "description": "Unmeasured runs before them (default 1)."},
            "seed": {"type": "integer", "minimum": 0, "description": "Sampling seed, the same for every run. Left out, one is drawn and returned."},
            "out_dir": {"type": "string", "description": "If given, artifacts go to <out_dir>/<job_id>/{status.json, result.json}."}
        },
        "additionalProperties": false
    })
}

fn spread(xs: &[f64]) -> Value {
    if xs.is_empty() {
        return json!({"median": 0.0, "min": 0.0, "max": 0.0, "stddev": 0.0});
    }
    let mut s = xs.to_vec();
    s.sort_by(|a, b| a.total_cmp(b));
    let median = if s.len() % 2 == 1 { s[s.len() / 2] } else { (s[s.len() / 2 - 1] + s[s.len() / 2]) / 2.0 };
    let mu = s.iter().sum::<f64>() / s.len() as f64;
    let stddev = if s.len() > 1 { (s.iter().map(|x| (x - mu).powi(2)).sum::<f64>() / (s.len() - 1) as f64).sqrt() } else { 0.0 };
    json!({"median": median, "min": s[0], "max": s[s.len() - 1], "stddev": stddev})
}

fn bench_prompt(ctx: &Ctx, n: usize) -> Vec<u32> {
    let mut ids = vec![ctx.tok.bos];
    let chunk = ctx.tok.encode(BENCH_TEXT, false, false);
    while ids.len() < n && !chunk.is_empty() {
        ids.extend_from_slice(&chunk);
    }
    ids.truncate(n.max(1));
    ids
}

fn bench_variants(model: &Model, requested: &Option<Vec<VariantArg>>) -> Result<Vec<(QuantMode, Option<usize>)>> {
    if let Some(list) = requested {
        let mut out = Vec::new();
        for v in list {
            let x = resolve_variant(model, &Some(v.clone()))?;
            if !out.contains(&x) {
                out.push(x);
            }
        }
        if out.is_empty() {
            return Err(bad("variants is empty"));
        }
        return Ok(out);
    }
    let caps = model.cfg.precision_capabilities(None);
    let mut out = Vec::new();
    if caps.supports_fp32 {
        out.push((QuantMode::FP32, None));
    }
    if caps.supports_n64 {
        out.push((QuantMode::N64, None));
    }
    if out.is_empty() {
        out.push((QuantMode::N64, None));
    }
    if model.cfg.is_moe() && model.cfg.n_experts >= 4 {
        let base_q = if caps.supports_n64 { QuantMode::N64 } else { QuantMode::FP32 };
        for k in [2usize, 4] {
            if k != model.native_top_k() {
                out.push((base_q, Some(k)));
            }
        }
    }
    Ok(out)
}

pub fn bench(ctx: &Ctx, a: Value, ctl: &JobCtl) -> Result<Value> {
    let a: BenchArgs = args(a)?;
    let lens = a.prompt_tokens.clone().unwrap_or_else(|| vec![16]);
    let new_tokens = a.new_tokens.unwrap_or(256);
    let repeats = a.repeats.unwrap_or(3).max(1);
    let warmup = a.warmup.unwrap_or(1);
    let seed = a.seed.unwrap_or_else(draw_seed);
    if lens.is_empty() || lens.iter().any(|&n| n < 2) || new_tokens == 0 {
        return Err(bad("prompt_tokens entries must be >= 2 and new_tokens >= 1"));
    }
    let entries = ctx.select(&a.models)?;
    let art = match &a.out_dir {
        Some(d) => Some(Artifacts::begin(d, "bench", ctl)?),
        None => None,
    };
    // exclusive: start measuring once this is the only operation running (exclusive
    // benchmarks take turns). Other work is not held back; if any starts meanwhile,
    // `contended` says so.
    let waited = Instant::now();
    let _lane = if a.exclusive {
        ctl.progress(0, "waiting for other operations to finish (exclusive)");
        Some(ctx.exclusive(ctl)?)
    } else {
        None
    };
    let exclusive_waited_s = waited.elapsed().as_secs_f64();
    let (started0, flight0) = ctx.busy();
    let (temperature, top_p) = (0.8f32, 0.95f32);
    let body = || -> Result<Value> {
        let mut plan = Vec::new();
        let mut total = 0usize;
        for e in &entries {
            let cached = ctx.is_cached(e);
            let t0 = Instant::now();
            let model = ctx.load(e)?;
            let load_ms = if cached { Value::Null } else { json!(t0.elapsed().as_secs_f64() * 1e3) };
            if let Some(n) = lens.iter().find(|&&n| n >= model.capacity()) {
                return Err(bad(format!("prompt_tokens {n} does not fit {}'s {}-token context", e.id, model.capacity())));
            }
            let variants = bench_variants(&model, &a.variants)?;
            total += variants.len() * lens.len() * (warmup + repeats);
            plan.push((e, model, variants, load_ms));
        }
        ctl.set_total(total);
        let mut rows = Vec::new();
        let mut done = 0usize;
        for (e, model, variants, load_ms) in &plan {
            for (vi, (quant, k)) in variants.iter().enumerate() {
                for &n in &lens {
                    let prompt = bench_prompt(ctx, n);
                    let label = format!("{} · {} · {}-token prompt", e.id, variant_json(model, *quant, *k)["label"].as_str().unwrap_or(""), prompt.len());
                    let (mut gen_tps, mut prime_tps, mut generated) = (Vec::new(), Vec::new(), 0usize);
                    for r in 0..warmup + repeats {
                        ctl.check()?;
                        ctl.progress(done, &label);
                        let params = GenParams { sample: SampleParams { temperature, top_p }, max_tokens: new_tokens, seed, stop: Vec::new() };
                        let (mut g, mut p) = (0.0, 0.0);
                        gen::run(&[Side { model: model.clone(), quant: *quant, top_k: *k }], &prompt, &params, &ctl.cancel, |ev| match ev {
                            GenEvent::Primed { prompt_tokens, seconds, .. } => p = prompt_tokens as f64 / seconds.max(1e-9),
                            GenEvent::Done { tokens, gen_seconds, .. } => {
                                g = tokens as f64 / gen_seconds.max(1e-9);
                                generated = tokens;
                            }
                            _ => {}
                        });
                        ctl.check()?;
                        done += 1;
                        if r >= warmup {
                            gen_tps.push(g);
                            prime_tps.push(p);
                        }
                    }
                    let row = json!({
                        "model_id": e.id,
                        "variant": variant_json(model, *quant, *k),
                        "prompt_tokens": prompt.len(),
                        "new_tokens": generated,
                        "repeats": repeats,
                        "warmup": warmup,
                        "load_ms": if vi == 0 { load_ms.clone() } else { Value::Null },
                        "gen_tps": spread(&gen_tps),
                        "prime_tps": spread(&prime_tps),
                        "n64_tps": e.n64_tps,
                    });
                    ctl.partial(&row);
                    rows.push(row);
                }
            }
        }
        ctl.progress(done, "done");
        let (started1, flight1) = ctx.busy();
        let refs: Vec<&Entry> = entries.iter().collect();
        let mut result = ctx.finish(
            "bench",
            json!({
                "job_id": ctl.job_id,
                "host": {"arch": std::env::consts::ARCH, "os": std::env::consts::OS, "cores": std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1)},
                // another operation started or was running while this one measured
                "contended": started1 != started0 || flight0 > 1 || flight1 > 1,
                "exclusive": a.exclusive,
                "exclusive_waited_s": if a.exclusive { json!(exclusive_waited_s) } else { Value::Null },
                "seed": seed,
                "temperature": temperature,
                "top_p": top_p,
                "rows": rows,
            }),
            &refs,
        );
        if let Some(art) = &art {
            result["artifacts"] = json!({"dir": art.dir.display().to_string(), "json": art.path("result.json"), "status": art.path("status.json")});
            art.write("result.json", &pretty(&result)?)?;
            art.status("done", None)?;
        }
        Ok(result)
    };
    let r = body();
    match &art {
        Some(art) => art.close(r),
        None => r,
    }
}

/// `out_dir` an op was asked to write under, for `job_status`.
pub fn out_dir_of(arguments: &Value) -> Option<String> {
    arguments.get("out_dir").and_then(|v| v.as_str()).map(|s| Path::new(s).display().to_string())
}
