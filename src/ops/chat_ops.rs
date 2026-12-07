//! Chat: the `chat_script` job and the interactive session ops `chat_open`, `chat_send`,
//! `chat_state`, `chat_edit`, `chat_close`. A session may run under a Cart-LoRA adapter
//! (`chat_open {adapter}`, `chat_edit {op: "set_adapter"}`); every turn it generates then
//! says so, with whether the reference checked such a run.

use super::{args, bad, draw_seed, guard, lora_ops, resolve_variant, variant_json, variant_schema, Cancelled, Ctx, JobCtl, SessionHold, VariantArg};
use crate::resources::SessionScope;
use crate::agent::{Kind, FLAG_LOCKED, FLAG_MODEL, FLAG_PINNED, MOODS};
use crate::chat::{self, CardMode, ChatConfig, ChatEvent, Conversation, History, KvMode, KvState, RunParams, Stop, StopMode, Turn};
use crate::model::{Model, QuantMode};
use crate::registry::{self, Entry};
use crate::sample::SampleParams;
use anyhow::{anyhow, Context, Result};
use serde::Deserialize;
use serde_json::{json, Value};
use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};


// ---- config as JSON ----------------------------------------------------------------------

pub fn history_name(h: History) -> String {
    match h {
        History::Fit => "fit".into(),
        History::All => "all".into(),
        History::Turns(n) => n.to_string(),
    }
}

pub fn parse_history(s: &str) -> Result<History> {
    match s {
        "fit" => Ok(History::Fit),
        "all" => Ok(History::All),
        n => Ok(History::Turns(n.parse().map_err(|_| bad("history: a number, \"fit\" or \"all\""))?)),
    }
}

/// A `ChatConfig` as JSON; `apply_config` accepts the same names.
pub fn config_json(c: &ChatConfig) -> Value {
    json!({
        "ctx_cap": c.ctx_cap,
        "kv_mode": c.kv_mode.label(),
        "history": history_name(c.history),
        "reply_cap": c.reply_cap,
        "reply_budget": c.reply_budget(),
        "stop": c.stop.label(),
        "card": c.card.label(),
        "episodes": c.episodes,
        "heuristics": c.heuristics,
        "exec_tags": c.exec_tags,
        "sim_tools": c.sim_tools,
        "auto_episode": c.auto_episode,
        "system": c.system,
        "prefill": c.prefill,
    })
}

pub fn config_schema() -> Value {
    json!({
        "type": "object",
        "description": "Chat settings; every field optional. Defaults: ctx_cap = the model's seq_len, kv_mode stream, history fit, reply_cap 128, stop eos+end, card verbose, everything else on, no system text, no prefill.",
        "properties": {
            "ctx_cap": {"type": "integer", "minimum": 64, "maximum": 65536, "description": "Context cap in tokens. Above the model's seq_len is a what-if the N64 runtime cannot run."},
            "kv_mode": {"type": "string", "enum": ["reset", "prefix", "stream"], "description": "How the KV cache is kept between turns: reset (refill every turn), prefix (reuse the common prefix), stream (keep feeding, folding when full)."},
            "history": {"description": "Past turns in the prompt: \"fit\", \"all\" (stream folds; cuts the card) or a number.", "type": ["string", "integer"]},
            "reply_cap": {"type": "integer", "minimum": 1, "description": "New tokens at most per reply."},
            "stop": {"type": "string", "enum": ["eos", "eos+end", "eos+end+roles"], "description": "Tokens that end a reply."},
            "card": {"type": "string", "enum": ["verbose", "compact", "off"], "description": "Memory card placed in the system turn."},
            "episodes": {"type": "boolean", "description": "Include |E: episode recall in the card."},
            "heuristics": {"type": "boolean", "description": "Path A: extract name / likes / notes from user turns."},
            "exec_tags": {"type": "boolean", "description": "Path B: execute and strip <mem:…> <rel:…> <mood:…> <ep:…> in replies."},
            "sim_tools": {"type": "boolean", "description": "Record <tool:key=val> as tool state (chat_memory.c prints it verbatim)."},
            "auto_episode": {"type": "boolean", "description": "Add the extractive episode at the end of a turn without <ep:…>."},
            "system": {"type": "string", "description": "Free text placed before the card in the system turn."},
            "prefill": {"type": "string", "description": "Text Lain's reply starts with."}
        },
        "additionalProperties": false
    })
}

/// Applies the fields of a JSON object to a `ChatConfig`. An unknown name is a `BadArgs`.
pub fn apply_config(c: &mut ChatConfig, v: &Value) -> Result<()> {
    let obj = v.as_object().ok_or_else(|| bad("config must be an object"))?;
    for (k, v) in obj {
        let s = || v.as_str().ok_or_else(|| bad(format!("config.{k} must be a string")));
        let b = || v.as_bool().ok_or_else(|| bad(format!("config.{k} must be true or false")));
        let n = || v.as_u64().map(|x| x as usize).ok_or_else(|| bad(format!("config.{k} must be a non-negative integer")));
        match k.as_str() {
            "ctx_cap" => {
                let x = n()?;
                if !(64..=65536).contains(&x) {
                    return Err(bad("config.ctx_cap must be 64..=65536"));
                }
                c.ctx_cap = x;
            }
            "kv_mode" => c.kv_mode = KvMode::parse(s()?).ok_or_else(|| bad("config.kv_mode: \"reset\", \"prefix\" or \"stream\""))?,
            "history" => c.history = if let Some(x) = v.as_u64() { History::Turns(x as usize) } else { parse_history(s()?)? },
            "reply_cap" => {
                let x = n()?;
                if x == 0 {
                    return Err(bad("config.reply_cap must be positive"));
                }
                c.reply_cap = x;
            }
            "stop" => {
                let name = s()?;
                c.stop = StopMode::ALL.into_iter().find(|m| m.label() == name).ok_or_else(|| bad("config.stop: \"eos\", \"eos+end\" or \"eos+end+roles\""))?;
            }
            "card" => c.card = CardMode::parse(s()?).ok_or_else(|| bad("config.card: \"verbose\", \"compact\" or \"off\""))?,
            "episodes" => c.episodes = b()?,
            "heuristics" => c.heuristics = b()?,
            "exec_tags" => c.exec_tags = b()?,
            "sim_tools" => c.sim_tools = b()?,
            "auto_episode" => c.auto_episode = b()?,
            "system" => c.system = s()?.to_string(),
            "prefill" => c.prefill = s()?.to_string(),
            "reply_budget" => {} // derived; accepted so a config read back can be re-applied
            other => return Err(bad(format!("unknown config field {other:?}"))),
        }
    }
    Ok(())
}

// ---- sessions ----------------------------------------------------------------------------

/// One conversation: agent memory, transcript, and the KV session that persists across turns.
pub struct ChatSession {
    pub entry: Entry,
    pub quant: QuantMode,
    pub top_k: Option<usize>,
    pub conv: Conversation,
    kv: Option<KvState>,
    pub sample: SampleParams,
    /// `Some` = the same seed every turn; `None` = one drawn per turn.
    pub seed: Option<u64>,
    /// Keeps the model loaded (and out of reach of cache eviction) while the session lives.
    model: Arc<Model>,
    /// The governor reservation for this session's KV cache, held until it is closed.
    hold: SessionHold,
    /// The session's own memory-guard scope (`chat_open {mem_guard}`, `resources_policy`).
    pub scope: SessionScope,
    /// The LNLR adapter generated turns run under, with its intensity; `None` is the base
    /// model. Holding it keeps the adapter loaded (`adapter_unload` reports it in use).
    pub adapter: Option<lora_ops::Active>,
}

#[derive(Default)]
pub struct ChatTable {
    sessions: Mutex<HashMap<String, Arc<Mutex<ChatSession>>>>,
    next: AtomicU64,
}

impl ChatTable {
    pub(super) fn get(&self, id: &str) -> Result<Arc<Mutex<ChatSession>>> {
        self.sessions.lock().unwrap().get(id).cloned().ok_or_else(|| anyhow!("no chat session {id:?} (closed, or from another server process); open one with chat_open"))
    }
    pub fn len(&self) -> usize {
        self.sessions.lock().unwrap().len()
    }
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
    /// A chat session's own memory-guard scope.
    pub fn scope(&self, id: &str) -> Result<SessionScope> {
        Ok(self.get(id)?.lock().unwrap_or_else(|p| p.into_inner()).scope.clone())
    }
}

/// The adapter arguments of an op that opens a session.
#[derive(Default)]
struct AdapterArgs<'a> {
    adapter: Option<&'a str>,
    scale: Option<f64>,
}

fn open_session(ctx: &Ctx, model: &str, variant: &Option<VariantArg>, config: &Option<Value>, temperature: Option<f32>, top_p: Option<f32>, seed: Option<u64>, ad: AdapterArgs) -> Result<(ChatSession, Arc<Model>)> {
    let (entry, model) = ctx.model(model)?;
    let (quant, top_k) = resolve_variant(&model, variant)?;
    let mut cfg = ChatConfig::for_model(&model.cfg);
    if let Some(c) = config {
        apply_config(&mut cfg, c)?;
    }
    // an adapter that does not fit the model is refused before anything is reserved
    let adapter = lora_ops::activate(ctx, ad.adapter, ad.scale, &model, &entry.id)?;
    // the session's KV cache at its context cap, reserved from open to close
    let hold = ctx.hold_sessions(&model, cfg.ctx_cap, 1, &format!("chat on {}", entry.id))?;
    let scope = ctx.governor.session(format!("chat on {}", entry.id));
    Ok((ChatSession { entry, quant, top_k, conv: Conversation::new(cfg), kv: None, sample: SampleParams { temperature: temperature.unwrap_or(0.7), top_p: top_p.unwrap_or(0.9) }, seed, model: model.clone(), hold, scope, adapter }, model))
}

/// One user turn, generated (cancellable through `ctl`) or with a scripted Lain reply.
/// A refused turn is recorded on the transcript with its notice, not returned as an error.
fn run_turn(ctx: &Ctx, s: &mut ChatSession, model: &Arc<Model>, user: &str, scripted: Option<&str>, seed: u64, ctl: &JobCtl) {
    let ChatSession { conv, kv, quant, top_k, sample, entry, adapter, .. } = s;
    if let Some(reply) = scripted {
        // nothing is generated, so no adapter acts on a scripted turn
        let _ = conv.scripted_turn(&ctx.tok, user, reply);
        return;
    }
    let Ok(prep) = conv.begin_user_turn(&ctx.tok, user) else { return };
    conv.set_run_adapter(adapter.as_ref().map(|a| a.run()));
    // what the turn ran under, with the hashes that pin the model: a flag on it needs both
    conv.set_run_info(chat::RunInfo {
        model_id: model.id.clone(),
        weights_sha256: ctx.weights_hash(entry).ok().map(|h| h.sha256),
        tokenizer_sha256: Some(ctx.tok_hash.sha256.clone()),
        quant: quant.label().to_string(),
        top_k: model.cfg.is_moe().then(|| top_k.unwrap_or(model.native_top_k())),
        temperature: sample.temperature,
        top_p: sample.top_p,
        max_new: prep.max_new,
    });
    let stop_ids = conv.cfg.stop.ids();
    let p = RunParams { quant: *quant, top_k: *top_k, kv_mode: conv.cfg.kv_mode, ctx_cap: conv.cfg.ctx_cap, max_new: prep.max_new, stop: stop_ids.clone(), sample: *sample, seed };
    let mut stop = Stop::Cancelled;
    let ran = chat::run_turn_adapted(kv, model, &p, adapter.as_ref().map(|a| (a.adapter(), a.scale)), &prep.tokens, &ctl.cancel, |ev| match ev {
        ChatEvent::Primed { reused, fed, seconds } => conv.set_prime(reused, fed, seconds, seed),
        ChatEvent::Token { stat, .. } => {
            // a stop token ends the reply; it is not part of it
            if !stop_ids.contains(&stat.id) {
                conv.reveal(&ctx.tok, &stat);
            }
        }
        ChatEvent::Done { stop: st, shifts, ctx_used, gen_seconds, .. } => {
            conv.set_done(shifts, ctx_used, gen_seconds);
            stop = st;
        }
        ChatEvent::Prime { .. } | ChatEvent::Shift { .. } => {}
    });
    // the adapter was checked against the model when it was attached and when the model
    // was switched, so this cannot fail; if it ever does the turn is closed empty and says why
    if let Err(reason) = ran {
        let n = conv.turns.len();
        conv.log.push(format!("#{n} adapter_incompatible: {reason}; nothing was generated"));
    }
    conv.finish_turn(stop);
}

fn turn_json(ctx: &Ctx, index: usize, t: &Turn, n64_tps: Option<f64>, events: &[String]) -> Value {
    let st = &t.stats;
    let mut v = json!({
        "index": index,
        "user": t.user,
        "visible": t.visible,
        "raw": t.raw,
        "mood": t.mood.map(|m| MOODS[m.min(MOODS.len() - 1)]),
        "card": t.card,
        "stop": t.stop.map(|s| s.label(&ctx.tok)),
        "scripted": t.stop == Some(Stop::Scripted),
        "stats": {
            "ctx_used": st.ctx_used,
            "ctx_cap": st.ctx_cap,
            "prompt_tokens": st.prompt_tokens,
            "reused": st.reused,
            "fed": st.fed,
            "generated": st.generated,
            "shifts": st.shifts,
            "gen_tps": st.gen_tps(),
            "seed": st.seed,
            "turns_in_context": t.turns_in_context,
            "turns_dropped": t.turns_dropped,
            "card_dropped": t.card_dropped,
            "tags": t.tags,
            "role_tokens": t.role_tokens,
            "mood_first": t.mood_first,
            "mean_logprob": st.mean_logprob(),
            "mean_entropy": st.mean_entropy(),
        },
        "events": events,
    });
    if let Some(n) = &t.notice {
        v["notice"] = json!(n);
    }
    // a turn generated under an adapter says which, and whether the reference checked it
    if let Some(a) = &t.capture.adapter {
        v["adapter"] = lora_ops::run_json(a);
    }
    if let Some((kept, cut)) = t.folded {
        v["stats"]["folded"] = json!({"kept_tail": kept, "cut": cut});
    }
    if let Some(tps) = n64_tps.filter(|x| *x > 0.0) {
        // estimates: prefill of the fed tokens and the reply, both at the model's n64_tps
        v["n64_est"] = json!({"ttft_s": st.fed as f64 / tps, "reply_s": st.generated as f64 / tps});
    }
    v
}

fn state_json(ctx: &Ctx, s: &mut ChatSession, model: &Model, include: &[String]) -> Value {
    let next_card = s.conv.card_for("");
    let m = &s.conv.memory;
    let memory: Vec<Value> = m
        .entries
        .iter()
        .enumerate()
        .map(|(i, en)| {
            json!({
                "index": i, "kind": en.kind.name(), "key": en.key, "text": en.text,
                "importance": en.importance, "valence": en.valence,
                "pinned": en.flags & FLAG_PINNED != 0, "model": en.flags & FLAG_MODEL != 0, "locked": en.flags & FLAG_LOCKED != 0,
                "created_boot": en.created_boot, "recalled_boot": en.recalled_boot, "recall_count": en.recall_count,
            })
        })
        .collect();
    let episodes: Vec<Value> = m.episodes.iter().rev().map(|ep| json!({"turn_id": ep.turn_id, "boot": ep.boot, "valence": ep.valence, "model_emitted": ep.flags & 2 != 0, "summary": ep.summary})).collect();
    let tools: Vec<Value> = m.tools.iter().map(|(k, v)| json!({"key": k, "value": v})).collect();
    let counts = |c: &[u32]| -> Value {
        let mut o = serde_json::Map::new();
        for (i, &n) in c.iter().enumerate() {
            if n > 0 {
                o.insert(String::from_utf8_lossy(&ctx.tok.pieces[i].text).into_owned(), json!(n));
            }
        }
        Value::Object(o)
    };
    let mut v = json!({
        "model_id": s.entry.id,
        "variant": variant_json(model, s.quant, s.top_k),
        "temperature": s.sample.temperature,
        "top_p": s.sample.top_p,
        "seed": s.seed,
        "config": config_json(&s.conv.cfg),
        "seq_len": model.capacity(),
        "beyond_seq_len": s.conv.cfg.ctx_cap > model.capacity(),
        "user_name": m.user_name,
        "user_nick": m.user_nick,
        "bond": {"tier": m.tier().name(), "affinity": m.affinity, "trust": m.trust, "playfulness": m.playfulness, "wired_sync": m.wired_sync},
        "mood": s.conv.mood_name(),
        "boot": m.current_boot,
        "memory": memory,
        "episodes": episodes,
        "tools": tools,
        "tools_note": "simulated: chat_memory.c does not execute <tool:> yet; the N64 prints it verbatim",
        "next_card": next_card,
        "specials_emitted": counts(&s.conv.emitted),
        "specials_in_last_prompt": counts(&s.conv.in_prompt),
        "turns": s.conv.turns.len(),
        "transcript_tokens": s.conv.transcript_tokens(&ctx.tok),
        "mood_first_rate": s.conv.mood_first_rate(),
        "n64_kv_bytes_at_cap": chat::n64_kv_bytes(&model.cfg, s.conv.cfg.ctx_cap),
        "adapter": s.adapter.as_ref().map(|a| a.json()),
    });
    for inc in include {
        match inc.as_str() {
            "last_prompt" => v["last_prompt"] = json!({"ids": s.conv.last_prompt, "text": ctx.tok.decode(&s.conv.last_prompt)}),
            "log" => v["log"] = json!(s.conv.log),
            "transcript" => v["transcript"] = Value::Array(s.conv.turns.iter().enumerate().map(|(i, t)| turn_json(ctx, i + 1, t, s.entry.n64_tps, &[])).collect()),
            _ => {}
        }
    }
    v
}

fn last_turn(ctx: &Ctx, s: &ChatSession, log_start: usize) -> Result<Value> {
    let index = s.conv.turns.len();
    let t = s.conv.turns.last().ok_or_else(|| anyhow!("the turn was not recorded"))?;
    let events = &s.conv.log[log_start.min(s.conv.log.len())..];
    Ok(turn_json(ctx, index, t, s.entry.n64_tps, events))
}

// ---- chat_script (job) -------------------------------------------------------------------

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct Step {
    user: String,
    #[serde(default)]
    scripted_reply: Option<String>,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct ChatScriptArgs {
    model: String,
    #[serde(default)]
    variant: Option<VariantArg>,
    #[serde(default)]
    config: Option<Value>,
    #[serde(default)]
    steps: Option<Vec<Step>>,
    #[serde(default)]
    script_path: Option<String>,
    #[serde(default)]
    temperature: Option<f32>,
    #[serde(default)]
    top_p: Option<f32>,
    #[serde(default)]
    seed: Option<u64>,
}

fn sampling_props(o: &mut serde_json::Map<String, Value>) {
    o.insert("temperature".into(), json!({"type": "number", "minimum": 0, "default": 0.7, "description": "Default 0.7."}));
    o.insert("top_p".into(), json!({"type": "number", "default": 0.9, "description": "Default 0.9."}));
    o.insert("seed".into(), json!({"type": "integer", "minimum": 0, "description": "The same seed for every turn. Left out, a seed is drawn per turn and returned in that turn's stats."}));
}

pub fn chat_script_schema() -> Value {
    let mut p = serde_json::Map::new();
    p.insert("model".into(), json!({"type": "string", "description": "A model ID or a model directory."}));
    p.insert("variant".into(), variant_schema());
    p.insert("config".into(), config_schema());
    p.insert(
        "steps".into(),
        json!({
            "type": "array",
            "description": "The turns, in order.",
            "items": {
                "type": "object",
                "properties": {
                    "user": {"type": "string", "description": "The user's message."},
                    "scripted_reply": {"type": "string", "description": "Lain's reply for this turn, processed exactly as model output (tags executed); nothing is generated."}
                },
                "required": ["user"],
                "additionalProperties": false
            }
        }),
    );
    p.insert("script_path".into(), json!({"type": "string", "description": "Instead of steps: a file whose lines start with '>' (user message) or '<' (scripted Lain reply to the message before it); '#' comments."}));
    sampling_props(&mut p);
    json!({"type": "object", "properties": p, "required": ["model"], "additionalProperties": false})
}

fn parse_script(path: &str) -> Result<Vec<Step>> {
    let p = registry::expand_home(path);
    let raw = std::fs::read_to_string(&p).with_context(|| format!("reading {}", p.display()))?;
    let mut steps: Vec<Step> = Vec::new();
    for (n, line) in raw.lines().enumerate() {
        let line = line.trim_end();
        if let Some(u) = line.strip_prefix('>') {
            steps.push(Step { user: u.trim_start().to_string(), scripted_reply: None });
        } else if let Some(l) = line.strip_prefix('<') {
            // a reply line starts with "< "; Lain's own text may begin with a tag
            let l = l.strip_prefix(' ').unwrap_or(l);
            match steps.last_mut() {
                Some(Step { scripted_reply: r @ None, .. }) => *r = Some(l.to_string()),
                _ => return Err(bad(format!("{path}:{}: a \"<\" reply needs a \">\" message before it", n + 1))),
            }
        } else if !line.trim().is_empty() && !line.starts_with('#') {
            return Err(bad(format!("{path}:{}: lines start with \">\", \"<\" or \"#\"", n + 1)));
        }
    }
    Ok(steps)
}

pub fn chat_script(ctx: &Ctx, a: Value, ctl: &JobCtl) -> Result<Value> {
    let a: ChatScriptArgs = args(a)?;
    let steps = match (a.steps, &a.script_path) {
        (Some(s), None) => s,
        (None, Some(p)) => parse_script(p)?,
        (Some(_), Some(_)) => return Err(bad("give steps or script_path, not both")),
        (None, None) => return Err(bad("give steps or script_path")),
    };
    if steps.is_empty() {
        return Err(bad("no steps"));
    }
    let (mut s, model) = open_session(ctx, &a.model, &a.variant, &a.config, a.temperature, a.top_p, a.seed, AdapterArgs::default())?;
    ctl.set_total(steps.len());
    let mut turns = Vec::new();
    let (mut fed, mut reused, mut generated) = (0usize, 0usize, 0usize);
    for (i, step) in steps.iter().enumerate() {
        ctl.check()?;
        ctl.progress(i, &format!("turn {} of {}", i + 1, steps.len()));
        let log_start = s.conv.log.len();
        let seed = s.seed.unwrap_or_else(draw_seed);
        run_turn(ctx, &mut s, &model, &step.user, step.scripted_reply.as_deref(), seed, ctl);
        if ctl.cancelled() {
            return Err(anyhow::Error::new(Cancelled));
        }
        let t = last_turn(ctx, &s, log_start)?;
        if let Some(turn) = s.conv.turns.last() {
            fed += turn.stats.fed;
            reused += turn.stats.reused;
            generated += turn.stats.generated;
        }
        ctl.partial(&t);
        turns.push(t);
    }
    ctl.progress(steps.len(), "done");
    let state = state_json(ctx, &mut s, &model, &["log".to_string()]);
    let out = json!({
        "model_id": s.entry.id,
        "variant": variant_json(&model, s.quant, s.top_k),
        "turns": turns,
        "state": state,
        "totals": {"fed": fed, "reused": reused, "generated": generated},
    });
    Ok(ctx.finish("chat_script", out, &[&s.entry]))
}

// ---- interactive sessions ----------------------------------------------------------------

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct ChatOpenArgs {
    model: String,
    #[serde(default)]
    variant: Option<VariantArg>,
    #[serde(default)]
    config: Option<Value>,
    #[serde(default)]
    temperature: Option<f32>,
    #[serde(default)]
    top_p: Option<f32>,
    #[serde(default)]
    seed: Option<u64>,
    #[serde(default)]
    adapter: Option<String>,
    #[serde(default)]
    adapter_scale: Option<f64>,
}

pub fn chat_open_schema() -> Value {
    let mut p = serde_json::Map::new();
    p.insert("model".into(), json!({"type": "string", "description": "A model ID or a model directory."}));
    p.insert("variant".into(), variant_schema());
    p.insert("config".into(), config_schema());
    sampling_props(&mut p);
    p.insert("adapter".into(), json!({"type": "string", "description": "Run the session's generated turns under a Cart-LoRA adapter: the path of an LNLR image or a LoRA state dict (see adapter_load; loaded here if it is not yet). The session keeps it loaded until it is closed or the adapter is changed with chat_edit {op: \"set_adapter\"}. Each generated turn then carries `adapter` {…, reference_checked}. chat_save does not write it."}));
    p.insert("adapter_scale".into(), lora_ops::adapter_scale_prop());
    json!({"type": "object", "properties": p, "required": ["model"], "additionalProperties": false})
}

pub fn chat_open(ctx: &Ctx, a: Value, _ctl: &JobCtl) -> Result<Value> {
    let a: ChatOpenArgs = args(a)?;
    // no cap on sessions: the governor reservation taken in open_session is the only brake
    let (s, model) = open_session(ctx, &a.model, &a.variant, &a.config, a.temperature, a.top_p, a.seed, AdapterArgs { adapter: a.adapter.as_deref(), scale: a.adapter_scale })?;
    let id = format!("chat-{}-{:04x}", ctx.chats.next.fetch_add(1, Ordering::Relaxed) + 1, draw_seed() & 0xffff);
    let mut out = json!({
        "session_id": id,
        "model_id": s.entry.id,
        "variant": variant_json(&model, s.quant, s.top_k),
        "config": config_json(&s.conv.cfg),
        "seq_len": model.capacity(),
        "beyond_seq_len": s.conv.cfg.ctx_cap > model.capacity(),
    });
    if let Some(ad) = &s.adapter {
        out["adapter"] = ad.json();
    }
    let entry = s.entry.clone();
    // a mem_guard on chat_open is the session's own policy until chat_close
    s.scope.set_policy(guard::current().invocation);
    ctx.chats.sessions.lock().unwrap().insert(id, Arc::new(Mutex::new(s)));
    Ok(ctx.finish("chat_open", out, &[&entry]))
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct ChatSendArgs {
    session_id: String,
    user: String,
    #[serde(default)]
    scripted_reply: Option<String>,
    #[serde(default)]
    seed: Option<u64>,
}

pub fn chat_send_schema() -> Value {
    json!({
        "type": "object",
        "properties": {
            "session_id": {"type": "string", "description": "A chat session from chat_open or chat_load."},
            "user": {"type": "string", "description": "The user's message."},
            "scripted_reply": {"type": "string", "description": "Lain's reply, processed exactly as model output (e.g. \"<mood:blush>h-hi...<mem:name=Kirt>\"); nothing is generated."},
            "seed": {"type": "integer", "minimum": 0, "description": "Seed for this turn only."}
        },
        "required": ["session_id", "user"],
        "additionalProperties": false
    })
}

pub fn chat_send(ctx: &Ctx, a: Value, ctl: &JobCtl) -> Result<Value> {
    let a: ChatSendArgs = args(a)?;
    let session = ctx.chats.get(&a.session_id)?;
    let mut s = session.lock().unwrap();
    let _scope = guard::enter_session(&s.scope);
    let model = s.model.clone();
    let log_start = s.conv.log.len();
    let seed = a.seed.or(s.seed).unwrap_or_else(draw_seed);
    run_turn(ctx, &mut s, &model, &a.user, a.scripted_reply.as_deref(), seed, ctl);
    let out = last_turn(ctx, &s, log_start)?;
    Ok(ctx.finish("chat_send", out, &[&s.entry]))
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct ChatStateArgs {
    session_id: String,
    #[serde(default)]
    include: Vec<String>,
}

pub fn chat_state_schema() -> Value {
    json!({
        "type": "object",
        "properties": {
            "session_id": {"type": "string", "description": "A chat session from chat_open or chat_load."},
            "include": {"type": "array", "items": {"type": "string", "enum": ["last_prompt", "log", "transcript"]}, "default": [], "description": "Larger parts to add: the last prompt as fed, the state-change log, every turn."}
        },
        "required": ["session_id"],
        "additionalProperties": false
    })
}

pub fn chat_state(ctx: &Ctx, a: Value, _ctl: &JobCtl) -> Result<Value> {
    let a: ChatStateArgs = args(a)?;
    if let Some(bad_inc) = a.include.iter().find(|i| !matches!(i.as_str(), "last_prompt" | "log" | "transcript")) {
        return Err(bad(format!("include: unknown part {bad_inc:?}")));
    }
    let session = ctx.chats.get(&a.session_id)?;
    let mut s = session.lock().unwrap();
    let model = s.model.clone();
    let mut out = state_json(ctx, &mut s, &model, &a.include);
    out["session_id"] = json!(a.session_id);
    Ok(ctx.finish("chat_state", out, &[&s.entry]))
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct ChatEditArgs {
    session_id: String,
    op: String,
    #[serde(default)]
    args: Option<Value>,
}

pub const EDIT_OPS: [&str; 18] = ["undo", "regenerate", "clear_turns", "new_boot", "clear_memory", "set_name", "set_nick", "adjust_rel", "set_rel", "set_mood", "upsert_memory", "forget", "delete_memory", "pin", "set_config", "set_sampling", "set_model", "set_adapter"];

/// The `args` of `chat_edit`: every argument of every edit op (each op reads its own; the
/// description of `op` lists them), the chat config fields of `set_config` among them.
fn edit_args_schema() -> Value {
    let mut props = serde_json::Map::new();
    let int = |d: &str| json!({"type": "integer", "description": d});
    props.insert("name".into(), json!({"type": "string", "description": "set_name: the user's name."}));
    props.insert("nick".into(), json!({"type": "string", "description": "set_nick: Lain's nickname for the user."}));
    props.insert("aff".into(), int("adjust_rel: change of affinity."));
    props.insert("play".into(), int("adjust_rel: change of playfulness."));
    props.insert("wired".into(), int("adjust_rel: change of wired sync."));
    props.insert("trust".into(), int("adjust_rel: change of trust. set_rel: trust, -100..=100."));
    props.insert("affinity".into(), int("set_rel: affinity, -100..=100."));
    props.insert("playfulness".into(), int("set_rel: playfulness, -100..=100."));
    props.insert("wired_sync".into(), int("set_rel: wired sync, 0..=100."));
    props.insert("mood".into(), json!({"type": ["string", "integer"], "description": "set_mood: one of the 26 expression names, or its index."}));
    props.insert("kind".into(), json!({"type": "string", "enum": ["fact", "like", "dislike", "episode", "bond", "note"], "description": "upsert_memory: what the entry is."}));
    props.insert("key".into(), json!({"type": "string", "description": "upsert_memory: the entry's key (default: derived). forget: the key to forget."}));
    props.insert("text".into(), json!({"type": "string", "description": "upsert_memory: the memory text."}));
    props.insert("importance".into(), json!({"type": "integer", "default": 7, "description": "upsert_memory: 1..=10."}));
    props.insert("valence".into(), json!({"type": "integer", "default": 0, "description": "upsert_memory: -10..=10."}));
    props.insert("pinned".into(), json!({"type": "boolean", "default": false, "description": "upsert_memory: pin the entry."}));
    props.insert("index".into(), json!({"type": "integer", "minimum": 0, "description": "delete_memory, pin: the entry's index in `memory`."}));
    props.insert("temperature".into(), json!({"type": "number", "description": "set_sampling: sampling temperature."}));
    props.insert("top_p".into(), json!({"type": "number", "description": "set_sampling: nucleus mass."}));
    props.insert("seed".into(), json!({"type": ["integer", "null"], "minimum": 0, "description": "set_sampling: the same seed every turn, or null for one drawn per turn."}));
    props.insert("model".into(), json!({"type": "string", "description": "set_model: a model ID or directory."}));
    props.insert("variant".into(), variant_schema());
    props.insert("adapter".into(), lora_ops::adapter_prop_nullable("set_adapter: the Cart-LoRA adapter generated turns run under from now on (a path, see adapter_load; loaded if it is not yet), or null for the base model. Left out, the adapter stays and only `adapter_scale` changes."));
    props.insert("adapter_scale".into(), json!({"type": "number", "minimum": 0, "maximum": 2, "description": "set_adapter: the adapter's runtime intensity, 0..=2 (default 1 for a newly set adapter)."}));
    // set_config: the chat config fields. Raising ctx_cap asks the memory governor for the
    // extra bytes; lowering it gives them back.
    if let Some(cfg) = config_schema().get("properties").and_then(|p| p.as_object()) {
        for (k, v) in cfg {
            let mut v = v.clone();
            let d = v.get("description").and_then(|d| d.as_str()).unwrap_or("").to_string();
            v["description"] = json!(format!("set_config: {d}"));
            props.insert(k.clone(), v);
        }
    }
    json!({"type": "object", "description": "Arguments of the edit op; each op reads its own, as listed under `op`. set_config takes the chat config fields; a raised ctx_cap is admitted by the memory governor like any reservation (mem_guard and the session's policy apply) and a lowered one releases.", "properties": props})
}

pub fn chat_edit_schema() -> Value {
    json!({
        "type": "object",
        "properties": {
            "session_id": {"type": "string", "description": "A chat session from chat_open or chat_load."},
            "op": {
                "type": "string",
                "enum": EDIT_OPS,
                "description": "undo (drop the last turn, restore memory); regenerate (undo + rerun the last message); clear_turns; new_boot (power cycle: transcript and KV gone, memory kept, boot + 1); clear_memory; set_name {name}; set_nick {nick}; adjust_rel {aff?, trust?, play?, wired?} deltas; set_rel {affinity?, trust?, playfulness?, wired_sync?} absolute; set_mood {mood}; upsert_memory {kind, key?, text, importance?, valence?, pinned?}; forget {key}; delete_memory {index}; pin {index} toggles; set_config {…chat config fields}; set_sampling {temperature?, top_p?, seed?}; set_model {model, variant?} (refused with adapter_incompatible when the session's adapter does not fit the new model); set_adapter {adapter?, adapter_scale?} (a path, or null for the base model; a change of adapter or of intensity empties the KV cache, so the next turn re-primes)."
            },
            "args": edit_args_schema()
        },
        "required": ["session_id", "op"],
        "additionalProperties": false
    })
}

pub fn chat_edit(ctx: &Ctx, a: Value, ctl: &JobCtl) -> Result<Value> {
    let a: ChatEditArgs = args(a)?;
    let session = ctx.chats.get(&a.session_id)?;
    let mut s = session.lock().unwrap();
    let ea = a.args.clone().unwrap_or_else(|| json!({}));
    if !ea.is_object() {
        return Err(bad("args must be an object"));
    }
    let str_arg = |k: &str| ea.get(k).and_then(|v| v.as_str()).map(str::to_string).ok_or_else(|| bad(format!("{}: args.{k} (string) is required", a.op)));
    let int_arg = |k: &str| -> Result<Option<i64>> {
        match ea.get(k) {
            None | Some(Value::Null) => Ok(None),
            Some(v) => v.as_i64().map(Some).ok_or_else(|| bad(format!("{}: args.{k} must be an integer", a.op))),
        }
    };
    let index_arg = || ea.get("index").and_then(|v| v.as_u64()).map(|v| v as usize).ok_or_else(|| bad(format!("{}: args.index (integer) is required", a.op)));
    let _scope = guard::enter_session(&s.scope);
    let mut model = s.model.clone();
    let mut turn = None;
    match a.op.as_str() {
        "undo" => {
            s.conv.undo().ok_or_else(|| anyhow!("nothing to undo"))?;
        }
        "regenerate" => {
            let user = s.conv.undo().ok_or_else(|| anyhow!("nothing to regenerate"))?;
            let log_start = s.conv.log.len();
            let seed = s.seed.unwrap_or_else(draw_seed);
            run_turn(ctx, &mut s, &model, &user, None, seed, ctl);
            turn = Some(last_turn(ctx, &s, log_start)?);
        }
        "clear_turns" => {
            s.conv.clear_turns();
            s.kv = None;
        }
        "new_boot" => {
            s.conv.new_boot();
            s.kv = None;
        }
        "clear_memory" => {
            let boot = s.conv.memory.current_boot;
            s.conv.memory.clear(boot);
            s.conv.mood = 0;
        }
        "set_name" => s.conv.memory.set_name(&str_arg("name")?),
        "set_nick" => s.conv.memory.set_nick(&str_arg("nick")?),
        "adjust_rel" => {
            let d = |k: &str| int_arg(k).map(|v| v.unwrap_or(0) as i32);
            s.conv.memory.adjust_rel(d("aff")?, d("trust")?, d("play")?, d("wired")?);
        }
        "set_rel" => {
            // absolute values, clamped as the C does
            let m = &mut s.conv.memory;
            if let Some(x) = int_arg("affinity")? {
                m.affinity = x.clamp(-100, 100) as i16;
            }
            if let Some(x) = int_arg("trust")? {
                m.trust = x.clamp(-100, 100) as i16;
            }
            if let Some(x) = int_arg("playfulness")? {
                m.playfulness = x.clamp(-100, 100) as i16;
            }
            if let Some(x) = int_arg("wired_sync")? {
                m.wired_sync = x.clamp(0, 100) as u8;
            }
        }
        "set_mood" => {
            let v = ea.get("mood").ok_or_else(|| bad("set_mood: args.mood is required"))?;
            s.conv.mood = match (v.as_str(), v.as_u64()) {
                (Some(name), _) => MOODS.iter().position(|n| n.eq_ignore_ascii_case(name)).ok_or_else(|| bad(format!("unknown mood {name:?}; one of: {}", MOODS.join(", "))))?,
                (_, Some(i)) if (i as usize) < MOODS.len() => i as usize,
                _ => return Err(bad("set_mood: args.mood is one of the 26 expression names or an index")),
            };
        }
        "upsert_memory" => {
            let kind = ea.get("kind").and_then(|v| v.as_str()).and_then(Kind::parse).ok_or_else(|| bad("upsert_memory: args.kind is fact, like, dislike, episode, bond or note"))?;
            let key = ea.get("key").and_then(|v| v.as_str()).unwrap_or("").to_string();
            let text = str_arg("text")?;
            let importance = int_arg("importance")?.unwrap_or(7) as i32;
            let valence = int_arg("valence")?.unwrap_or(0) as i32;
            let flags = if ea.get("pinned").and_then(|v| v.as_bool()).unwrap_or(false) { FLAG_PINNED } else { 0 };
            if s.conv.memory.upsert(kind, &key, &text, importance, valence, flags) < 0 {
                return Err(anyhow!("upsert_memory rejected (empty text, slur guard, or every slot locked)"));
            }
        }
        "forget" => {
            if !s.conv.memory.forget_key(&str_arg("key")?) {
                return Err(anyhow!("forget: no unlocked memory with that key"));
            }
        }
        "delete_memory" => {
            if !s.conv.memory.delete_index(index_arg()?) {
                return Err(anyhow!("delete_memory: no such entry"));
            }
        }
        "pin" => {
            if !s.conv.memory.toggle_pin(index_arg()?) {
                return Err(anyhow!("pin: no such entry"));
            }
        }
        "set_config" => {
            // checked on a copy: a change of the context cap goes through the governor
            // first, and a refusal leaves the session as it was
            let mut cfg = s.conv.cfg.clone();
            apply_config(&mut cfg, &ea)?;
            if cfg.ctx_cap != s.conv.cfg.ctx_cap {
                let label = format!("chat on {}", s.entry.id);
                ctx.resize_session(&mut s.hold, &model, cfg.ctx_cap, &label)?;
            }
            s.conv.cfg = cfg;
        }
        "set_sampling" => {
            if let Some(v) = ea.get("temperature") {
                s.sample.temperature = v.as_f64().ok_or_else(|| bad("set_sampling: temperature must be a number"))? as f32;
            }
            if let Some(v) = ea.get("top_p") {
                s.sample.top_p = v.as_f64().ok_or_else(|| bad("set_sampling: top_p must be a number"))? as f32;
            }
            if let Some(v) = ea.get("seed") {
                s.seed = if v.is_null() { None } else { Some(v.as_u64().ok_or_else(|| bad("set_sampling: seed must be a non-negative integer or null"))?) };
            }
        }
        "set_model" => {
            let variant: Option<VariantArg> = match ea.get("variant") {
                None | Some(Value::Null) => None,
                Some(v) => Some(serde_json::from_value(v.clone()).map_err(|e| bad(format!("set_model: variant: {e}")))?),
            };
            let (entry, m) = ctx.model(&str_arg("model")?)?;
            let (quant, top_k) = resolve_variant(&m, &variant)?;
            // the session's adapter must fit the new model too; refused, nothing changes
            if let Some(ad) = &s.adapter {
                lora_ops::check_compatible(ad, &m, &entry.id)?;
            }
            // the new model's KV cache is reserved before the old reservation is let go
            s.hold = ctx.hold_sessions(&m, s.conv.cfg.ctx_cap, 1, &format!("chat on {}", entry.id))?;
            s.model = m.clone();
            s.entry = entry;
            s.quant = quant;
            s.top_k = top_k;
            model = m;
        }
        "set_adapter" => {
            let scale = match ea.get("adapter_scale") {
                None | Some(Value::Null) => None,
                Some(v) => Some(v.as_f64().ok_or_else(|| bad("set_adapter: args.adapter_scale must be a number"))?),
            };
            let next = match ea.get("adapter") {
                // only the intensity changes
                None => match (&s.adapter, scale) {
                    (Some(cur), Some(_)) => Some(lora_ops::Active { handle: cur.handle.clone(), scale: lora_ops::parse_scale(scale)? }),
                    (None, Some(_)) => return Err(bad("set_adapter: adapter_scale needs an adapter (the session has none)")),
                    (_, None) => return Err(bad("set_adapter: give args.adapter (a path, or null for the base model) and / or args.adapter_scale")),
                },
                Some(Value::Null) => {
                    if scale.is_some() {
                        return Err(bad("set_adapter: adapter_scale needs an adapter"));
                    }
                    None
                }
                Some(Value::String(path)) => lora_ops::activate(ctx, Some(path), scale, &model, &s.entry.id)?,
                Some(_) => return Err(bad("set_adapter: args.adapter must be a path or null")),
            };
            // The KV cache was computed under the adapter and intensity in force until now:
            // `chat::run_turn_adapted` starts the next turn from an empty cache when either
            // differs. The transcript, the memory and the reservation stay.
            s.adapter = next;
        }
        other => return Err(bad(format!("unknown chat_edit op {other:?}; one of: {}", EDIT_OPS.join(", ")))),
    }
    let mut out = state_json(ctx, &mut s, &model, &[]);
    out["session_id"] = json!(a.session_id);
    if let Some(t) = turn {
        out["turn"] = t;
    }
    Ok(ctx.finish("chat_edit", out, &[&s.entry]))
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct ChatCloseArgs {
    session_id: String,
}

pub fn chat_close_schema() -> Value {
    json!({"type": "object", "properties": {"session_id": {"type": "string", "description": "The chat session to close."}}, "required": ["session_id"], "additionalProperties": false})
}

pub fn chat_close(ctx: &Ctx, a: Value, _ctl: &JobCtl) -> Result<Value> {
    let a: ChatCloseArgs = args(a)?;
    let removed = ctx.chats.sessions.lock().unwrap().remove(&a.session_id);
    let closed = removed.is_some();
    // Its reservation is released when the last holder of the session lets go. When that is
    // here, the KV cache it really allocated is freed now and credited with the governor:
    // the OS number shows it only at its next sample.
    if let Some(session) = removed {
        let mark = ctx.governor.mark_release();
        if let Ok(s) = Arc::try_unwrap(session) {
            let s = s.into_inner().unwrap_or_else(|p| p.into_inner());
            let kv_bytes = if s.hold.fitted() { s.kv.as_ref().map(|k| k.session.resident_bytes() as u64).unwrap_or(0) } else { 0 };
            drop(s);
            ctx.governor.credit_released(mark, kv_bytes);
        }
    }
    ctx.jobs.wake();
    Ok(ctx.finish("chat_close", json!({"session_id": a.session_id, "closed": closed}), &[]))
}

// ---- session save / load -----------------------------------------------------------------

pub fn chat_save_schema() -> Value {
    json!({
        "type": "object",
        "properties": {
            "session_id": {"type": "string", "description": "A chat session from chat_open or chat_load."},
            "path": {"type": "string", "description": "The file to write (lain-eval/chat-session/v1, docs/chat-lab.md)."},
            "note": {"type": "string", "description": "Free text kept in the file."}
        },
        "required": ["session_id", "path"],
        "additionalProperties": false
    })
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct ChatSaveArgs {
    session_id: String,
    path: String,
    #[serde(default)]
    note: Option<String>,
}

/// `chat_save`: the session as `chat::session::SessionFile`.
pub fn chat_save(ctx: &Ctx, a: Value, _ctl: &JobCtl) -> Result<Value> {
    let a: ChatSaveArgs = args(a)?;
    let session = ctx.chats.get(&a.session_id)?;
    let s = session.lock().unwrap();
    let mut file = s.conv.to_session().map_err(|e| anyhow!("{e}"))?;
    file.note = a.note.unwrap_or_default();
    let path = registry::expand_home(&a.path);
    if let Some(dir) = path.parent() {
        std::fs::create_dir_all(dir).with_context(|| format!("creating {}", dir.display()))?;
    }
    file.save(&path).map_err(|e| anyhow!("{e}"))?;
    let mut out = json!({"session_id": a.session_id, "path": path.display().to_string(), "file_schema": file.schema, "turns": file.turns.len(), "model_id": s.entry.id});
    // The session-file format is frozen and has no adapter field: say what was left out
    // rather than let a reloaded session pass for the same run.
    let adapted_turns = s.conv.turns.iter().filter(|t| t.capture.adapter.is_some()).count();
    if s.adapter.is_some() || adapted_turns > 0 {
        out["adapter_saved"] = json!(false);
        out["adapter_left_out"] = json!({
            "session_adapter": s.adapter.as_ref().map(|ad| ad.json()),
            "turns_generated_under_an_adapter": adapted_turns,
            "note": "The chat session file (lain-eval/chat-session/v1) has no adapter field, so the adapter was not written: chat_load reopens this conversation on the base model (set the adapter again with chat_edit {op: \"set_adapter\"}), and a restored turn no longer says which adapter generated it beyond its log line `#N adapter: ...` (name, payload format, intensity, file SHA-256), which chat_flag reads back when the file is flagged.",
        });
    }
    Ok(ctx.finish("chat_save", out, &[&s.entry]))
}

pub fn chat_load_schema() -> Value {
    let mut p = serde_json::Map::new();
    p.insert("path".into(), json!({"type": "string", "description": "A file written by chat_save."}));
    p.insert("model".into(), json!({"type": "string", "description": "A model ID or a model directory to continue the conversation on."}));
    p.insert("variant".into(), variant_schema());
    sampling_props(&mut p);
    json!({"type": "object", "properties": p, "required": ["path", "model"], "additionalProperties": false})
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct ChatLoadArgs {
    path: String,
    model: String,
    #[serde(default)]
    variant: Option<VariantArg>,
    #[serde(default)]
    temperature: Option<f32>,
    #[serde(default)]
    top_p: Option<f32>,
    #[serde(default)]
    seed: Option<u64>,
}

/// `chat_load`: a new session whose config, memory, transcript and counters come from the
/// file. The KV cache starts empty (the next turn primes it).
pub fn chat_load(ctx: &Ctx, a: Value, _ctl: &JobCtl) -> Result<Value> {
    let a: ChatLoadArgs = args(a)?;
    let path = registry::expand_home(&a.path);
    let file = chat::session::SessionFile::load(&path).map_err(|e| anyhow!("{}: {e}", path.display()))?;
    let conv = Conversation::from_session(&file).map_err(|e| anyhow!("{}: {e}", path.display()))?;
    let (entry, model) = ctx.model(&a.model)?;
    let (quant, top_k) = resolve_variant(&model, &a.variant)?;
    let hold = ctx.hold_sessions(&model, conv.cfg.ctx_cap, 1, &format!("chat on {}", entry.id))?;
    let scope = ctx.governor.session(format!("chat on {}", entry.id));
    scope.set_policy(guard::current().invocation);
    // a session file carries no adapter (see chat_save): the session starts on the base model
    let s = ChatSession { entry: entry.clone(), quant, top_k, conv, kv: None, sample: SampleParams { temperature: a.temperature.unwrap_or(0.7), top_p: a.top_p.unwrap_or(0.9) }, seed: a.seed, model: model.clone(), hold, scope, adapter: None };
    let id = format!("chat-{}-{:04x}", ctx.chats.next.fetch_add(1, Ordering::Relaxed) + 1, draw_seed() & 0xffff);
    let out = json!({
        "session_id": id,
        "model_id": entry.id,
        "variant": variant_json(&model, s.quant, s.top_k),
        "config": config_json(&s.conv.cfg),
        "seq_len": model.capacity(),
        "beyond_seq_len": s.conv.cfg.ctx_cap > model.capacity(),
        "turns": s.conv.turns.len(),
        "loaded_from": path.display().to_string(),
        "note": file.note,
    });
    ctx.chats.sessions.lock().unwrap().insert(id, Arc::new(Mutex::new(s)));
    Ok(ctx.finish("chat_load", out, &[&entry]))
}
