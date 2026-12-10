//! Ops over the flag-and-capture library (`flag`, `docs/flag.md`): mark a chat turn, a
//! window, a conversation, a one-off generation or an arena pick as good or bad, with
//! everything training needs to use it, and export a ledger of such flags to the files the
//! training side reads.
//!
//! Every op takes the ledger directory explicitly (`ledger`): nothing here has a default
//! write location. The CLI fills in `<root>/flags` (`flag::default_dir`) when `--ledger` is
//! left out; over MCP a call without it is a usage error. Each op is one library call, and
//! the library object (`FlagReceipt`, `ListReport`, `FlagRecord`, `ExportReport`) is
//! returned unchanged under `report`.

use super::lab::{done, lib_err, Lab};
use super::{bad, chat_ops, Ctx, JobCtl};
use crate::bus;
use crate::flag::{self, export, ArenaFlagRequest, ChatFlagRequest, GenerationFlagRequest, GenerationRecord, Label, ListFilter, ModelRef, Scope, Verdict};
use crate::registry::{expand_home, Entry};
use anyhow::Result;
use serde_json::{json, Value};
use std::path::PathBuf;

/// A model with the hashes that pin it, from the context's caches.
pub fn model_ref(ctx: &Ctx, e: &Entry) -> ModelRef {
    ModelRef { id: e.id.clone(), weights_sha256: ctx.weights_hash(e).ok().map(|h| h.sha256), tokenizer_sha256: Some(ctx.tok_hash.sha256.clone()) }
}

fn ledger_of(l: &mut Lab) -> Result<PathBuf> {
    let op = l.op;
    l.string("ledger")?.filter(|s| !s.trim().is_empty()).map(|d| expand_home(&d)).ok_or_else(|| bad(format!("{op}: ledger (the ledger directory, holding flags.jsonl) is required: nothing is read or written at a default location")))
}

fn label_of(l: &mut Lab) -> Result<Label> {
    let s = l.need_string("label")?;
    Label::parse(&s).ok_or_else(|| bad(format!("{}: label must be \"good\" or \"bad\", got {s:?}", l.op)))
}

fn scope_of(op: &str, s: &str) -> Result<Scope> {
    Scope::parse(s).ok_or_else(|| bad(format!("{op}: scope must be \"reply\", \"window\" or \"conversation\", got {s:?}")))
}

/// `tags`: an array of strings, or one string with commas or spaces between tags.
fn tags_of(l: &mut Lab) -> Result<Vec<String>> {
    match l.take("tags") {
        None => Ok(Vec::new()),
        Some(Value::String(s)) => Ok(flag::parse_tags(&s)),
        Some(Value::Array(a)) => {
            let mut tags = Vec::new();
            for t in a {
                tags.extend(flag::parse_tags(t.as_str().ok_or_else(|| bad(format!("{}: tags must be strings", l.op)))?));
            }
            Ok(tags)
        }
        Some(other) => Err(bad(format!("{}: tags must be an array of strings (or one comma-separated string), got {other}", l.op))),
    }
}

fn rating_of(l: &mut Lab) -> Result<Option<f64>> {
    match l.take("rating") {
        None => Ok(None),
        Some(v) => v.as_f64().map(Some).ok_or_else(|| bad(format!("{}: rating must be a number from 1 to 5, got {v}", l.op))),
    }
}

/// `label`, `tags`, `note`, `rating`, `corrected_reply`.
fn verdict_of(l: &mut Lab) -> Result<Verdict> {
    Ok(Verdict { label: label_of(l)?, tags: tags_of(l)?, note: l.string("note")?, rating: rating_of(l)?, corrected_reply: l.string("corrected_reply")? })
}

// ---- schemas ---------------------------------------------------------------------------------

fn p_ledger() -> (&'static str, Value) {
    ("ledger", json!({"type": "string", "description": "The ledger directory (it holds flags.jsonl and manifest.json; created when a flag is written). Required: there is no default location over MCP. The CLI fills in <root>/flags when --ledger is left out."}))
}

fn p_label() -> (&'static str, Value) {
    ("label", json!({"type": "string", "enum": ["good", "bad"], "description": "The judgement. It applies to every reply in the flag's scope."}))
}

fn p_tags() -> (&'static str, Value) {
    ("tags", json!({"type": ["array", "string"], "items": {"type": "string"}, "description": "Free-form tags (off_voice, hallucinated_memory, tag_error, loop, ...): an array, or one string with commas or spaces between tags. Trimmed and de-duplicated."}))
}

fn p_note() -> (&'static str, Value) {
    ("note", json!({"type": "string", "description": "Free text kept with the flag."}))
}

fn p_rating() -> (&'static str, Value) {
    ("rating", json!({"type": "number", "minimum": 1, "maximum": 5, "description": "1 (worst) to 5 (best), clamped. Scales the SFT weight of a good reply (rating / 5)."}))
}

fn p_corrected() -> (&'static str, Value) {
    ("corrected_reply", json!({"type": "string", "description": "What the target reply should have been. With it a bad reply exports as a preference pair (this = chosen, the model's reply = rejected)."}))
}

/// The JSON Schema of a `flag::AdapterRef`: the adapter beside a record's `model`.
pub fn adapter_ref_schema(what: &str) -> Value {
    json!({
        "type": "object",
        "description": what,
        "properties": {
            "name": {"type": "string", "description": "The adapter's name."},
            "sha256": {"type": "string", "description": "SHA-256 of the adapter file."},
            "source": {"type": "string", "description": "lnlr (an LNLR v1 image) or safetensors (a LoRA state dict)."},
            "weight_fmt": {"type": "string", "description": "How the matrices were stored: fp32, int8 or q4_0."},
            "scale": {"type": "number", "minimum": 0, "maximum": 2, "description": "The runtime intensity the text was generated at."},
            "reference_checked": {"type": "boolean", "description": "Whether the PyTorch reference was compared with such a run (FP32 matrices at intensity 1 or 0)."},
            "from_log": {"type": "boolean", "default": false, "description": "The fields were read back from a session file's log line, not from the loaded adapter."}
        },
        "required": ["name", "sha256", "weight_fmt", "scale", "reference_checked"]
    })
}

/// The JSON Schema of a `flag::GenerationRecord`: what `generate {record: true}` returns
/// under `record`, per side.
pub fn generation_record_schema(what: &str) -> Value {
    json!({
        "type": "object",
        "description": format!("{what} A GenerationRecord: the `record` of a `generate` result called with record: true (one per side under results[] with `models`)."),
        "properties": {
            "model": {
                "type": "object",
                "description": "The model that produced it, with the hashes that pin it.",
                "properties": {"id": {"type": "string"}, "weights_sha256": {"type": "string"}, "tokenizer_sha256": {"type": "string"}},
                "required": ["id"]
            },
            "adapter": adapter_ref_schema("The Cart-LoRA adapter the output was generated under (`generate {adapter, record: true}` fills it in). Absent: the base model alone."),
            "quant": {"type": "string", "description": "FP32 or N64-QAT.", "default": ""},
            "top_k": {"type": "integer", "minimum": 1, "description": "MoE experts per token; absent for a dense model."},
            "temperature": {"type": "number"},
            "top_p": {"type": "number"},
            "max_new": {"type": "integer", "minimum": 0, "description": "New tokens at most."},
            "seed": {"type": "integer", "minimum": 0},
            "prompt": {"type": "string", "description": "The prompt text, without <|bos|>."},
            "prompt_ids": {"type": "array", "items": {"type": "integer", "minimum": 0}, "description": "The prompt as fed.", "default": []},
            "output": {"type": "string", "description": "The generated text, without a stop token."},
            "tokens": {
                "type": "array",
                "default": [],
                "description": "Every generated token in order (a stop token is not among them).",
                "items": {"type": "object", "properties": {"id": {"type": "integer", "minimum": 0}, "piece": {"type": "string"}, "logprob": {"type": "number"}, "entropy": {"type": "number"}, "rank": {"type": "integer", "minimum": 0}}, "required": ["id", "logprob"]}
            },
            "stop": {"type": "string", "description": "token:<id>, max_tokens, context_full or cancelled."},
            "tok_per_s": {"type": "number", "default": 0.0},
            "assessment": {"type": "object", "description": "chat::gates::assess_reply of the output (tag errors, mood first, slop, loops)."},
            "reward": {"type": "object", "description": "rl::reward::score of the output: {total, components, failed, critique}."}
        },
        "required": ["model", "temperature", "top_p", "max_new", "seed", "prompt", "output"]
    })
}

// ---- chat_flag -------------------------------------------------------------------------------

pub fn chat_flag_schema() -> Value {
    super::lab::schema(
        &[
            ("session_id", json!({"type": "string", "description": "A live chat session of this process (from chat_open or chat_load). Give this or session_file."})),
            ("session", json!({"type": "string", "description": "Alias of session_id (the name docs/flag.md uses)."})),
            ("session_file", json!({"type": "string", "description": "Instead of a live session: a session file written by chat_save (or exported from a flag). Turns of a file saved without capture have no prompt. The file format has no adapter field: a turn generated under an adapter is recorded with what its log line kept (name, weight_fmt, scale, sha256; `from_log: true`)."})),
            ("model", json!({"type": "string", "description": "With session_file only: the model the session ran on (an ID or a directory), so the flag carries its weights and tokenizer hashes. A live session records its own model."})),
            ("scope", json!({"type": "string", "enum": ["reply", "window", "conversation", "replaced"], "description": "reply: one turn (the last answered one, or `turn`). window: the turns that were in the model's context for the latest prompt, with the system turn as fed. conversation: every turn of the log, with the whole session. replaced: the reply that chat_edit {op: \"script_reply\"} just replaced, as a pair with the reply that replaced it (the replaced one rejected, the replacement chosen as its corrected reply); a live session only, with label \"bad\" and nothing else of a verdict: the record was made when the reply was replaced, is of scope reply, and can be written once, while the replacement is still the last turn."})),
            ("turn", json!({"type": "integer", "minimum": 0, "description": "Scope reply only: the turn's index in the log (default: the last answered turn)."})),
            p_label(),
            p_tags(),
            p_note(),
            p_rating(),
            p_corrected(),
            p_ledger(),
        ],
        &["scope", "label", "ledger"],
    )
}

/// The verdict arguments and the other source of `chat_flag` that scope `replaced` does not take.
const NOT_WITH_REPLACED: [&str; 7] = ["turn", "tags", "note", "rating", "corrected_reply", "session_file", "model"];

/// `chat_flag {scope: "replaced"}`: appends the record `chat_edit {op: "script_reply"}`
/// prepared when it replaced a reply (the replaced reply rejected, the replacement chosen),
/// as it is. Nothing of a verdict is taken here: the record is sealed, and its label is bad.
fn flag_replaced(ctx: &Ctx, mut l: Lab, ctl: &JobCtl) -> Result<Value> {
    if let Some(k) = NOT_WITH_REPLACED.into_iter().find(|k| l.has(k)) {
        return Err(bad(format!("chat_flag: {k} does not go with scope \"replaced\": the record was made when the reply was replaced (the replaced reply rejected, the reply that replaced it chosen); give session_id, label \"bad\" and ledger")));
    }
    if label_of(&mut l)? != Label::Bad {
        return Err(bad("chat_flag: scope \"replaced\" records the replaced reply as the rejected one: label must be \"bad\""));
    }
    let ledger = ledger_of(&mut l)?;
    let id = match (l.string("session_id")?, l.string("session")?) {
        (Some(_), Some(_)) => return Err(bad("chat_flag: session is an alias of session_id; give one")),
        (a, b) => a.or(b).ok_or_else(|| bad("chat_flag: scope \"replaced\" needs session_id (a live chat session)"))?,
    };
    let session = ctx.chats.get(&id)?;
    let gate = chat_ops::gate(&session);
    let _idle = chat_ops::lock(&gate);
    let mut s = chat_ops::lock(&session);
    let (turn, rec) = s.take_replaced().ok_or_else(|| anyhow::anyhow!("chat_flag: no replaced reply to record: chat_edit {{op: \"script_reply\"}} replaces the last reply with a text of yours, then scope \"replaced\" records the pair, once, while that reply is still the last turn"))?;
    let receipt = match flag::record_to(&ledger, &rec) {
        Ok(r) => r,
        Err(e) => {
            // not written: the pair can still be recorded
            s.put_replaced(turn, rec);
            return lib_err(Err(e));
        }
    };
    s.mark(turn, "pair");
    let out = done(ctx, ctl, "chat_flag", &receipt, &[&s.entry], None);
    drop(s);
    ctx.bus.publish(&bus::chat_topic(&id), "changed", json!({"what": "flag"}));
    out
}

/// `chat_flag`: flag a reply, a window or a whole conversation of a live chat session or of
/// a saved session file, and append the record to the ledger. Each turn of the record
/// names the adapter it was generated under (`flag::AdapterRef`), beside the model. A live
/// session remembers what its turns were flagged as (`chat_state`'s `panel.flags`).
pub fn chat_flag(ctx: &Ctx, a: Value, ctl: &JobCtl) -> Result<Value> {
    let mut l = Lab::new("chat_flag", a, &["session_id", "session", "session_file", "model", "scope", "turn", "label", "tags", "note", "rating", "corrected_reply", "ledger"])?;
    let scope = l.need_string("scope")?;
    if scope == "replaced" {
        return flag_replaced(ctx, l, ctl);
    }
    let scope = Scope::parse(&scope).ok_or_else(|| bad(format!("chat_flag: scope must be \"reply\", \"window\", \"conversation\" or \"replaced\", got {scope:?}")))?;
    let verdict = verdict_of(&mut l)?;
    let ledger = ledger_of(&mut l)?;
    let turn = l.uint("turn")?.map(|t| t as usize);
    let live = match (l.string("session_id")?, l.string("session")?) {
        (Some(_), Some(_)) => return Err(bad("chat_flag: session is an alias of session_id; give one")),
        (a, b) => a.or(b),
    };
    let file = l.string("session_file")?;
    let model = l.string("model")?;
    let mut req = ChatFlagRequest { scope, turn, verdict, source: ctx.origin().to_string(), model: None };
    match (live, file) {
        (Some(id), None) => {
            if model.is_some() {
                return Err(bad("chat_flag: model goes with session_file; a live session records its own model"));
            }
            let session = ctx.chats.get(&id)?;
            // a reply in flight is waited for: a flag is about whole turns
            let gate = chat_ops::gate(&session);
            let _idle = chat_ops::lock(&gate);
            let mut s = chat_ops::lock(&session);
            req.model = Some(model_ref(ctx, &s.entry));
            let rec = lib_err(flag::flag_chat(&s.conv, &ctx.tok, &req))?;
            let receipt = lib_err(flag::record_to(&ledger, &rec))?;
            // the session remembers what its turns were flagged as
            let label = if rec.verdict.label == Label::Good { "good" } else { "bad" };
            for t in &rec.turns {
                s.mark(t.index, label);
            }
            let out = done(ctx, ctl, "chat_flag", &receipt, &[&s.entry], None);
            drop(s);
            ctx.bus.publish(&bus::chat_topic(&id), "changed", json!({"what": "flag"}));
            out
        }
        (None, Some(path)) => {
            let entry = match model {
                Some(m) => Some(ctx.resolve(&m)?),
                None => None,
            };
            req.model = entry.as_ref().map(|e| model_ref(ctx, e));
            let receipt = lib_err(flag::flag_session_file_to(&ledger, &expand_home(&path), &ctx.tok, &req))?;
            done(ctx, ctl, "chat_flag", &receipt, &entry.iter().collect::<Vec<_>>(), None)
        }
        _ => Err(bad("chat_flag: give exactly one of session_id (a live chat session) and session_file (a saved one)")),
    }
}

// ---- flag_generation / flag_arena ------------------------------------------------------------

pub fn flag_generation_schema() -> Value {
    super::lab::schema(&[("generation", generation_record_schema("The generation the flag is about.")), p_label(), p_tags(), p_note(), p_rating(), p_corrected(), p_ledger()], &["generation", "label", "ledger"])
}

fn generation_of(op: &str, what: &str, v: Value) -> Result<GenerationRecord> {
    serde_json::from_value(v).map_err(|e| bad(format!("{op}: {what}: {e} (pass the `record` of a `generate` result called with record: true)")))
}

/// `flag_generation`: flag a one-off generation.
pub fn flag_generation(ctx: &Ctx, a: Value, ctl: &JobCtl) -> Result<Value> {
    let mut l = Lab::new("flag_generation", a, &["generation", "label", "tags", "note", "rating", "corrected_reply", "ledger"])?;
    let generation = generation_of("flag_generation", "generation", l.take("generation").ok_or_else(|| bad("flag_generation: generation (a GenerationRecord) is required"))?)?;
    let verdict = verdict_of(&mut l)?;
    let ledger = ledger_of(&mut l)?;
    let req = GenerationFlagRequest { generation, verdict, source: ctx.origin().to_string() };
    let receipt = lib_err(flag::flag_generation_to(&ledger, &req))?;
    done(ctx, ctl, "flag_generation", &receipt, &[], None)
}

pub fn flag_arena_schema() -> Value {
    super::lab::schema(
        &[
            ("slots", json!({"type": "array", "minItems": 2, "items": generation_record_schema("One slot."), "description": "The generations of one prompt, one per model variant: the `record`s of a `generate {models: [...], record: true}` result."})),
            ("winner", json!({"type": "integer", "minimum": 0, "description": "Index into slots: the generation picked. One preference is recorded against each other slot."})),
            p_tags(),
            p_note(),
            p_ledger(),
        ],
        &["slots", "winner", "ledger"],
    )
}

/// `flag_arena`: record which of several generations of one prompt was picked.
pub fn flag_arena(ctx: &Ctx, a: Value, ctl: &JobCtl) -> Result<Value> {
    let mut l = Lab::new("flag_arena", a, &["slots", "winner", "tags", "note", "ledger"])?;
    let slots = match l.take("slots") {
        Some(Value::Array(s)) => s.into_iter().enumerate().map(|(i, v)| generation_of("flag_arena", &format!("slots[{i}]"), v)).collect::<Result<Vec<_>>>()?,
        Some(other) => return Err(bad(format!("flag_arena: slots must be an array of GenerationRecords, got {other}"))),
        None => return Err(bad("flag_arena: slots (an array of GenerationRecords) is required")),
    };
    let winner = l.uint("winner")?.ok_or_else(|| bad("flag_arena: winner (an index into slots) is required"))? as usize;
    let tags = tags_of(&mut l)?;
    let note = l.string("note")?;
    let ledger = ledger_of(&mut l)?;
    let req = ArenaFlagRequest { slots, winner, tags, note, source: ctx.origin().to_string() };
    let receipt = lib_err(flag::flag_arena_to(&ledger, &req))?;
    done(ctx, ctl, "flag_arena", &receipt, &[], None)
}

// ---- flags_list / flags_get / flags_export ---------------------------------------------------

pub fn flags_list_schema() -> Value {
    super::lab::schema(
        &[
            p_ledger(),
            ("kind", json!({"type": "string", "enum": ["chat", "generation", "arena"], "description": "Only flags of this kind."})),
            ("label", json!({"type": "string", "enum": ["good", "bad"], "description": "Only flags with this label."})),
            ("scope", json!({"type": "string", "enum": ["reply", "window", "conversation"], "description": "Only chat flags of this scope."})),
            ("model", json!({"type": "string", "description": "Only flags on this model ID."})),
            ("tag", json!({"type": "string", "description": "Only flags carrying this tag."})),
        ],
        &["ledger"],
    )
}

/// `flags_list`: the flags of a ledger, filtered. Reads only.
pub fn flags_list(ctx: &Ctx, a: Value, ctl: &JobCtl) -> Result<Value> {
    let mut l = Lab::new("flags_list", a, &["ledger", "kind", "label", "scope", "model", "tag"])?;
    let ledger = ledger_of(&mut l)?;
    let kind = l.string("kind")?;
    if let Some(k) = &kind {
        if !["chat", "generation", "arena"].contains(&k.as_str()) {
            return Err(bad(format!("flags_list: kind must be \"chat\", \"generation\" or \"arena\", got {k:?}")));
        }
    }
    let label = match l.string("label")? {
        Some(s) => Some(Label::parse(&s).ok_or_else(|| bad(format!("flags_list: label must be \"good\" or \"bad\", got {s:?}")))?),
        None => None,
    };
    let scope = match l.string("scope")? {
        Some(s) => Some(scope_of("flags_list", &s)?),
        None => None,
    };
    let filter = ListFilter { kind, label, scope, model: l.string("model")?, tag: l.string("tag")? };
    let report = lib_err(flag::list(&ledger, &filter))?;
    done(ctx, ctl, "flags_list", &report, &[], None)
}

pub fn flags_get_schema() -> Value {
    super::lab::schema(&[p_ledger(), ("id", json!({"type": "string", "description": "A flag id (16 hex digits) or a prefix of one that matches a single record."}))], &["ledger", "id"])
}

/// `flags_get`: one flag record in full. Reads only.
pub fn flags_get(ctx: &Ctx, a: Value, ctl: &JobCtl) -> Result<Value> {
    let mut l = Lab::new("flags_get", a, &["ledger", "id"])?;
    let ledger = ledger_of(&mut l)?;
    let id = l.need_string("id")?;
    let record = lib_err(flag::get(&ledger, &id))?;
    done(ctx, ctl, "flags_get", &record, &[], None)
}

pub fn flags_export_schema() -> Value {
    super::lab::schema(
        &[
            p_ledger(),
            ("out_dir", json!({"type": "string", "description": "Where the training files are written: pairs.simpo.jsonl, rejected.jsonl, weighted.sft.jsonl, sft.jsonl, sessions/<flag id>.json, export.json. Required: there is no default location over MCP. The CLI fills in <ledger>/export when --out is left out."})),
            ("reward_temperature", json!({"type": "number", "exclusiveMinimum": 0, "description": "T > 0: a good reply's SFT weight is also multiplied by exp((reward - best) / T), best being the highest reward among the good replies exported. Left out: rating / 5 only."})),
        ],
        &["ledger", "out_dir"],
    )
}

/// `flags_export`: write a ledger's flags as the files the training side reads.
pub fn flags_export(ctx: &Ctx, a: Value, ctl: &JobCtl) -> Result<Value> {
    let mut l = Lab::new("flags_export", a, &["ledger", "out_dir", "reward_temperature"])?;
    let ledger_dir = ledger_of(&mut l)?;
    let out_dir = l.need_out_dir("the export writes its files there")?;
    let reward_temperature = match l.take("reward_temperature") {
        None => None,
        Some(v) => Some(v.as_f64().filter(|t| t.is_finite() && *t > 0.0).ok_or_else(|| bad(format!("flags_export: reward_temperature must be a number above 0, got {v}")))?),
    };
    let report = lib_err(export::export(&export::ExportSpec { ledger_dir, out_dir, reward_temperature }))?;
    done(ctx, ctl, "flags_export", &report, &[], None)
}
