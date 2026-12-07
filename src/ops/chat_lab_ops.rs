//! Ops over the chat lab (`chat::scenario`, `chat::gates`, `chat::budget`), the RL lane
//! (`rl`, `rl::env`) and the corpus stager (`corpus`). Session save / load (`chat_save`,
//! `chat_load`) live in `chat_ops`, beside the session table.

use super::lab::{self, done, lib_err, p_model, p_models, p_out_dir, p_str, schema, Lab};
use super::schema::{self as sc, Obj};
use super::{bad, Ctx, JobCtl, SessionHold};
use crate::chat::session::VariantSpec;
use crate::chat::{budget, gates, scenario};
use crate::model::Model;
use crate::registry::Entry;
use crate::rl::{self, env as rl_env};
use crate::corpus;
use anyhow::{anyhow, Context as _, Result};
use serde_json::{json, Value};
use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

fn variant_of(l: &mut Lab) -> Result<VariantSpec> {
    Ok(l.typed::<VariantSpec>("variant")?.unwrap_or_default())
}

fn optional_model(ctx: &Ctx, l: &mut Lab) -> Result<Option<(Entry, Arc<Model>)>> {
    match l.string("model")? {
        Some(m) => Ok(Some(ctx.model(&m)?)),
        None => Ok(None),
    }
}


// ---- schemas of the library types -----------------------------------------------------------

fn p_out_optional() -> (&'static str, Value) {
    p_out_dir("Optional: writes <out_dir>/<job_id>/result.json. Nothing is written without it.")
}

/// A model variant as these libraries read it (`chat::session::VariantSpec`).
fn p_variant_spec() -> (&'static str, Value) {
    ("variant", sc::variant_spec("Model variant (default: N64-QAT at the model's own top-k).", Some("n64")))
}

/// `[{model, variant?}]` (a bare model ID is accepted for an item too).
fn sides_prop(name: &'static str, description: &str) -> (&'static str, Value) {
    let item = Obj::new().raw("model", sc::string("A model ID from `models`, or a directory containing config.json and model.safetensors.")).raw("variant", sc::variant_spec("Its variant (default: N64-QAT at the model's own top-k).", Some("n64"))).req(&["model"]).build();
    (name, sc::array(item, description))
}

/// `chat::session::ConfigSpec`: chat settings with every field optional.
pub fn config_spec(description: &str) -> Value {
    Obj::new()
        .describe(description)
        .raw("system", sc::string("System text (default: the built-in NAVI line)."))
        .raw("card", sc::one_of(&["verbose", "compact", "off"], "Memory card form."))
        .raw("episodes", sc::boolean("Include episode summaries in the card."))
        .raw("heuristics", sc::boolean("Run the user-turn heuristics (name, likes, bond)."))
        .raw("exec_tags", sc::boolean("Execute and strip <mem:...> <rel:...> <mood:...> <ep:...> in replies."))
        .raw("sim_tools", sc::boolean("Treat <tool:key=val> as executed."))
        .raw("auto_episode", sc::boolean("Summarise an episode automatically."))
        .raw("kv_mode", sc::one_of(&["reset", "prefix", "stream"], "How the KV cache is kept between turns."))
        .raw("ctx_cap", json!({"type": "integer", "minimum": 64, "maximum": 65536, "description": "Context cap in tokens (default: the model's seq_len)."}))
        .raw("reply_cap", json!({"type": "integer", "minimum": 1, "description": "New tokens at most per reply."}))
        .raw("history", sc::string("\"fit\", \"all\", or a number of turns as a string (\"4\")."))
        .raw("stop", sc::one_of(&["eos", "eos+end", "eos+end+roles"], "Stop tokens."))
        .raw("prefill", sc::string("Text the reply is forced to start with."))
        .closed()
        .build()
}

/// `chat::session::MemoryFile`: the agent memory of a session file.
pub fn memory_file(description: &str) -> Value {
    let entry = Obj::new()
        .raw("kind", sc::one_of(&["fact", "like", "dislike", "episode", "bond", "note"], "What the entry is."))
        .raw("key", sc::string("Normalised key (n64, user_name, ...)."))
        .raw("text", sc::string("The memory text."))
        .raw("importance", json!({"type": "integer", "minimum": 1, "maximum": 10, "description": "1..=10."}))
        .raw("valence", json!({"type": "integer", "minimum": -10, "maximum": 10, "description": "-10..=10."}))
        .raw("pinned", json!({"type": "boolean", "default": false}))
        .raw("model", json!({"type": "boolean", "default": false, "description": "Written by a model control tag."}))
        .raw("locked", json!({"type": "boolean", "default": false}))
        .raw("created_boot", json!({"type": "integer", "minimum": 0, "default": 0}))
        .raw("recalled_boot", json!({"type": "integer", "minimum": 0, "default": 0}))
        .raw("recall_count", json!({"type": "integer", "minimum": 0, "default": 0}))
        .req(&["kind", "key", "text", "importance", "valence"])
        .build();
    let tool = Obj::new().raw("key", sc::string("Tool key.")).raw("value", sc::string("Its value.")).req(&["key", "value"]).build();
    Obj::of::<crate::chat::session::MemoryFile>(json!({}))
        .describe(description)
        .d("user_name", "The user's name as Lain knows it.")
        .d("user_nick", "Lain's nickname for the user.")
        .p("affinity", json!({"type": "integer", "minimum": -100, "maximum": 100, "description": "Bond axis."}))
        .p("trust", json!({"type": "integer", "minimum": -100, "maximum": 100, "description": "Bond axis."}))
        .p("playfulness", json!({"type": "integer", "minimum": -100, "maximum": 100, "description": "Bond axis."}))
        .p("wired_sync", json!({"type": "integer", "minimum": 0, "maximum": 100, "description": "Bond axis."}))
        .p("current_boot", sc::uint("Boot counter."))
        .p("entries", sc::array(entry, "The memory entries."))
        .p("episodes", sc::array(sc::open("An episode summary as a session file writes it."), "Episode summaries."))
        .d("ep_turn_seq", "Turns since the last episode summary.")
        .d("sim_tools", "Tool state is simulated.")
        .p("tools", sc::array(tool, "Tool state recorded by <tool:key=val>."))
        .build()
}

/// `chat::scenario::Expect`: assertions on one step.
fn expect() -> Value {
    let texts = |d: &str| json!({"type": "array", "items": {"type": "string"}, "default": [], "description": d});
    let memory = Obj::new()
        .raw("key", sc::string("Normalised memory key (n64, user_name, ...)."))
        .raw("kind", sc::one_of(&["fact", "like", "dislike", "episode", "bond", "note"], "Restrict to one kind."))
        .raw("value", sc::string("Exact text."))
        .raw("value_contains", sc::string("Text contains this (case-insensitive)."))
        .raw("absent", json!({"type": "boolean", "default": false, "description": "The key must not be present."}))
        .req(&["key"])
        .closed()
        .build();
    let delta = |d: &str| sc::int(d);
    Obj::new()
        .describe("Assertions on the step. Text matches are case-insensitive substrings.")
        .raw("visible_contains", texts("The visible reply contains each of these."))
        .raw("visible_not_contains", texts("The visible reply contains none of these."))
        .raw("raw_contains", texts("The raw reply (tags included) contains each of these."))
        .raw("card_contains", texts("The memory card injected for this turn contains each of these."))
        .raw("card_not_contains", texts("The memory card contains none of these."))
        .raw("mood", sc::string("Expression set by this turn's <mood:...>."))
        .raw("mood_first", sc::boolean("The reply opens with <mood:."))
        .raw("name", sc::string("The user's name after the step."))
        .raw("nick", sc::string("The user's nickname after the step."))
        .raw("tier", sc::string("Bond tier after the step (stranger, acquaint, friend, ...)."))
        .raw("memory", json!({"type": "array", "items": memory, "default": [], "description": "Memory entries that must (or must not) be present."}))
        .raw("bond_delta", Obj::new().describe("Exact change of the bond axes over the step (heuristics and tags together).").raw("affinity", delta("Change of affinity.")).raw("trust", delta("Change of trust.")).raw("playfulness", delta("Change of playfulness.")).raw("wired", delta("Change of wired sync.")).closed().build())
        .raw("tags", sc::int("Tags the parser executed in this reply, exactly."))
        .raw("tags_min", sc::int("Tags the parser executed in this reply, at least."))
        .raw("stop", sc::string("scripted, max_tokens, context_full, cancelled or token:<id> (token:5 is <|end|>)."))
        .raw("role_tokens_max", sc::uint("Role tokens inside the reply, at most."))
        .raw("tools", json!({"type": "array", "items": {"type": "object", "properties": {"key": {"type": "string"}, "value": {"type": "string"}}, "required": ["key", "value"]}, "default": [], "description": "Tool state recorded by <tool:key=val> (needs sim_tools)."}))
        .raw("episode_contains", texts("The newest episode summary contains each of these."))
        .closed()
        .build()
}

/// `chat::scenario::Scenario`.
fn scenario_schema_obj() -> Value {
    let step = Obj::new()
        .raw("user", sc::string("The user message."))
        .raw("scripted_reply", sc::string("Lain's reply, processed as model output; nothing is generated."))
        .raw("expect", expect())
        .raw("seed", sc::uint("Seed for a generated step (default: scenario seed + step index)."))
        .req(&["user"])
        .closed()
        .build();
    Obj::of::<scenario::Scenario>(json!({"name": "", "steps": []}))
        .describe("A scenario (docs/chat-lab.md, `Scenario`). Give this or scenario_path.")
        .raw("name", sc::string("Name of the scenario."))
        .d("description", "What it tests.")
        .raw("config", config_spec("Chat settings to override; ctx_cap left out means the model's seq_len."))
        .raw("memory", memory_file("Agent memory to start from (default: empty)."))
        .raw("steps", sc::array(step, "The steps, in order: scripted (scripted_reply) or generated."))
        .raw("temperature", json!({"type": "number", "minimum": 0, "description": "Sampling for generated steps; 0 is greedy."}))
        .raw("top_p", sc::number("Nucleus mass for generated steps."))
        .raw("seed", sc::uint("Base seed for generated steps."))
        .req(&["name", "steps"])
        .closed()
        .build()
}

/// `chat::scenario::RecallSpec`.
fn recall_spec() -> Obj {
    let case = Obj::new()
        .raw("id", sc::string("Case ID."))
        .raw("memory", memory_file("Memory holding the fact."))
        .raw("question", sc::string("The user's question."))
        .raw("expect_any", sc::strings("The reply counts as a recall when it contains any of these (case-insensitive)."))
        .req(&["id", "memory", "question", "expect_any"])
        .closed()
        .build();
    Obj::of::<scenario::RecallSpec>(json!({"cases": []}))
        .raw("cases", sc::array(case, "The recall cases: each is asked with the fact in the card and again with an empty card."))
        .raw("config", config_spec("Chat settings to override."))
        .raw("variant", sc::variant_spec("Model variant (default: N64-QAT at the model's own top-k).", Some("n64")))
        .p("temperature", json!({"type": "number", "minimum": 0, "description": "0 is greedy."}))
        .raw("top_p", sc::number("Nucleus mass."))
        .p("seed", sc::uint("Sampling seed."))
        .raw("recall_min_pct", sc::number("Gate: recall with the fact in the card, at least this %."))
        .raw("empty_card_max_pct", sc::number("Gate: the answer given with an empty card (a guess or a hallucination), at most this %."))
        .req(&["cases"])
        .closed()
}

/// `chat::gates::GateSpec`.
pub fn gate_spec() -> Obj {
    let source = sc::any_of(
        "Where the rollouts come from, tagged by `kind`.",
        vec![
            sc::variant("kind", "jsonl", "A JSONL eval file: {\"text\"} or {\"messages\": [{role, content}, ...]} records, each cut at its last <|lain|>.", Obj::new().raw("path", sc::string("The file.")).req(&["path"])),
            sc::variant("kind", "records", "Rendered records (<|sys|>...<|end|>\\n<|user|>...<|end|>\\n<|lain|>...), each cut likewise.", Obj::new().raw("records", sc::strings("The records.")).req(&["records"])),
            sc::variant("kind", "replies", "Replies to assess as they are; nothing is generated and no model is needed.", Obj::new().raw("replies", sc::strings("The replies.")).req(&["replies"])),
        ],
    );
    Obj::of::<gates::GateSpec>(json!({"source": {"kind": "replies", "replies": []}}))
        .raw("source", source)
        .p("max_rollouts", sc::uint("Rollouts at most."))
        .p("max_new_tokens", sc::uint("New tokens at most per rollout."))
        .p("temperature", json!({"type": "number", "minimum": 0, "description": "0 is greedy, as eval_lain.py."}))
        .p("top_p", sc::number("Nucleus mass."))
        .p("seed", sc::uint("Sampling seed."))
        .raw("variant", sc::variant_spec("Model variant (default: N64-QAT at the model's own top-k).", Some("n64")))
        .p("sim_tools", sc::boolean("Treat <tool:key=val> as executed. Off by default: chat_memory.c prints it."))
        .p("tag_syntax_min_pct", sc::number("G-TAG threshold: replies with valid tag syntax, at least this %."))
        .raw("mood_first_min_pct", sc::number("Optional gate: replies opening with <mood:, at least this %. Without it the number is reported, not judged."))
        .raw("slop_max", sc::uint("Optional gate: replies with assistant-slop phrases, at most."))
        .raw("loops_max", sc::uint("Optional gate: replies with a repetition loop, at most."))
        .raw("leaked_max", sc::uint("Optional gate: replies with leaked special tokens, at most."))
        .p("keep_samples", sc::uint("Passing replies kept in `samples` (every failing one is kept)."))
        .req(&["source"])
}

/// `chat::budget::BudgetSpec`.
fn budget_spec() -> Obj {
    Obj::of::<budget::BudgetSpec>(json!({}))
        .p("messages", sc::strings("User messages, cycled; empty: the default set."))
        .p("turns", sc::uint("Turns per combination."))
        .p("kv_modes", sc::array(json!({"type": "string", "enum": ["reset", "prefix", "stream"]}), "KV modes to sweep; empty: all three."))
        .p("card_modes", sc::array(json!({"type": "string", "enum": ["verbose", "compact", "off"]}), "Card modes to sweep; empty: all three."))
        .raw("config", config_spec("Other chat settings (context cap, reply cap, history, ...). kv_mode and card are set per combination."))
        .raw("variant", sc::variant_spec("Model variant (default: N64-QAT at the model's own top-k).", Some("n64")))
        .p("temperature", json!({"type": "number", "minimum": 0, "description": "Sampling temperature."}))
        .p("top_p", sc::number("Nucleus mass."))
        .p("seed", sc::uint("Turn i of every combination samples with seed + i."))
        .raw("n64_tps", sc::number("The model's N64 speed in tokens per second (default: the model's metadata; without either the time estimates are left out)."))
        .closed()
}

/// `rl::RlSpec` without `out_dir`, which is the op's own argument.
fn rl_spec() -> Obj {
    let o = Obj::of::<rl::RlSpec>(json!({})).omit("out_dir");
    let (reward, pairs, boot) = (o.default_of("reward"), o.default_of("pairs"), o.default_of("bootstrap"));
    let weights = Obj::with_defaults(&reward["weights"])
        .describe("Weight of each reward component; 0 switches one off.")
        .d("protocol", "The dataset validator finds no tag error.")
        .d("mood_first", "The reply opens with <mood:.")
        .d("cartridge", "The cartridge parser leaves no tag text on screen and refuses no memory write.")
        .d("no_slop", "None of the assistant-slop phrases.")
        .d("no_loop", "No 4-gram repetition loop.")
        .d("length", "Visible word count inside the band.")
        .d("no_role_tokens", "No <|sys|> / <|user|> / <|lain|> inside the reply.")
        .d("finished", "The reply ended on a stop token instead of running to the cap.")
        .d("memory_tags", "Memory writes match what the context expects (or none, for small talk).")
        .d("recall", "The visible text contains a fact the card carried.")
        .d("judge", "Mean per-token log-likelihood of the reply under the judge models.")
        .d("policy", "Mean per-token log-probability the policy gave its own reply.")
        .d("advantage", "judge - policy.")
        .closed()
        .build();
    let reward = Obj::with_defaults(&reward).describe("The reward function (`RewardSpec`).").raw("weights", weights).d("min_words", "Visible words per turn, at least.").d("max_words", "Visible words per turn, at most.").d("sim_tools", "Treat <tool:key=val> as executed; off scores what the shipped cartridge does.").closed().build();
    let pairs = Obj::with_defaults(&pairs)
        .describe("How preference pairs are picked (`PairSpec`).")
        .p("strategy", sc::one_of(&["best_vs_worst", "best_vs_each", "all_ordered"], "best_vs_worst: one pair per pool; best_vs_each: the best against each lower candidate; all_ordered: every ordered pair with a positive margin."))
        .d("min_margin", "A pair needs reward(chosen) - reward(rejected) above this. Equal rewards never pair.")
        .d("max_per_context", "Most pairs kept per pool, largest margins first (0: no limit).")
        .d("across_policies", "Pool the candidates of every policy for a context; otherwise pair within a policy.")
        .d("require_valid_chosen", "The chosen side must be valid for the dataset validator.")
        .closed()
        .build();
    o.p("samples", sc::uint("Candidates per context per policy."))
        .p("max_new_tokens", sc::uint("New tokens at most per candidate."))
        .p("temperature", json!({"type": "number", "minimum": 0, "description": "0 is greedy (then every sample of a policy is the same)."}))
        .p("top_p", sc::number("Nucleus mass."))
        .p("seed", sc::uint("Base seed; every candidate's seed is derived from it and the context key."))
        .p("workers", sc::uint("Worker threads. 0 or left out: the cores divided among the jobs running now. Results do not depend on it."))
        .raw("reward", reward)
        .p("tags_from_reference", sc::boolean("Use the dataset's own reply as the memory-tag expectation when a record gives none."))
        .raw("pairs", pairs)
        .p("shard_contexts", sc::uint("Contexts per shard file."))
        .p("resume", sc::boolean("Reuse the complete shards already in out_dir when they belong to the same run."))
        .p("bootstrap", sc::bootstrap(&boot))
        .p("per_token", sc::boolean("Keep per-token ids / logprob / entropy on every candidate."))
        .p("keep_results", sc::boolean("Return the ranked candidates in the report (they are always in the shards)."))
        .raw("rejected_below", sc::number("Candidates below this total go to the rejected file (default: any failed component)."))
        .p("emit_weighted", sc::boolean("Also write reward-weighted SFT examples (weighted.sft.jsonl; train_lain.py --record-weights reads the weight)."))
        .p("weight_temperature", sc::number("Weight = exp((reward - best reward in the context) / this)."))
        .closed()
}

/// `rl::Context`.
fn rl_context(description: &str) -> Value {
    Obj::new()
        .describe(description)
        .raw("key", sc::string("Stable identity: seeds and resume key off it."))
        .raw("prompt", sc::string("The rendered dialogue up to and including the last <|lain|>."))
        .raw("expect_tags", json!({"type": "array", "items": {"type": "string"}, "default": [], "description": "Tags the reply should emit, as tag text (<mem:like:n64=likes N64>); compared as the memory writes the cartridge would perform."}))
        .raw("expect_no_mem", json!({"type": "boolean", "default": false, "description": "Small talk: the reply should write nothing to memory."}))
        .raw("recall_any", json!({"type": "array", "items": {"type": "string"}, "default": [], "description": "Grounded recall: the visible reply should contain one of these."}))
        .raw("reference", sc::string("The dataset's own Lain reply for this context."))
        .req(&["key", "prompt"])
        .closed()
        .build()
}

/// `corpus::StageSpec` without `out_dir`, which is the op's own argument.
fn stage_spec() -> Obj {
    let o = Obj::of::<corpus::StageSpec>(json!({"inputs": [], "registry": ""})).omit("out_dir");
    let (filter, route, dedupe, split, caps) = (o.default_of("filter"), o.default_of("route"), o.default_of("dedupe"), o.default_of("split"), o.default_of("caps"));
    let score_defaults = serde_json::to_value(corpus::ScoreSpec::default()).unwrap_or(Value::Null);
    let filter = Obj::with_defaults(&filter)
        .describe("The options of the training filter (`FilterSpec`).")
        .d("max_tokens", "Token budget with <|bos|> and <|eos|>.")
        .d("min_words", "Visible words per reply, at least.")
        .d("max_words", "Visible words per reply, at most.")
        .d("require_mood_first", "Reject a reply that does not open with <mood:.")
        .d("english_ascii_only", "Reject non-ASCII text.")
        .d("normalize_ascii_punct", "Rewrite typographic punctuation as ASCII.")
        .d("reject_rp_asterisks", "Reject *roleplay asterisks*.")
        .d("repair", "Run the training filter's repair pass before validating (it rewrites recoverable teacher mistakes and moves action tags to the end of a turn).")
        .build();
    let route = Obj::with_defaults(&route)
        .describe("How records are routed to LoRA banks (`RouteSpec`).")
        .p("mode", sc::one_of(&["declared", "auto", "declared_then_auto"], "declared: only declared banks (file or record); auto: where the cartridge's router sends it; declared_then_auto: declared when present, the router otherwise."))
        .p("text", sc::one_of(&["last_user", "all_user"], "What the router reads: the last user turn, or every user turn joined."))
        .d("bank_from_filename", "Take the bank from a lora_<bank>_raw.jsonl / lora/<bank>.jsonl file name.")
        .d("record_field", "Read a `bank` or `domain_tag` / `domain` field of the record.")
        .p("ambiguous", sc::one_of(&["first", "reject"], "A tie between banks: stage for the first highest-scoring one and list it, or reject with ambiguous_route."))
        .d("min_margin", "A winner whose lead over the runner-up is below this is ambiguous (1: ties only).")
        .d("keep_unrouted", "Stage unroutable records under _unrouted/ instead of rejecting them.")
        .raw("banks", sc::strings("Route among these bank ids only (as if only they were on the cartridge)."))
        .build();
    let dedupe = Obj::with_defaults(&dedupe).describe("Duplicate removal (`DedupeSpec`).").d("exact", "The training filter's exact duplicate rule, per bank.").raw("near_threshold", sc::number("Jaccard threshold for near-duplicates (default: off).")).d("shingle", "Words per shingle.").build();
    let split = Obj::with_defaults(&split).describe("The train / val split, by conversation (`SplitSpec`).").d("val_fraction", "Share of each bank held out as val.jsonl.").d("seed", "Seed of the split.").build();
    let caps = Obj::with_defaults(&caps).describe("Caps per bank (`CapSpec`).").raw("max_per_bank", sc::uint("Records at most per bank.")).d("balance", "Cap every bank at the size of the smallest non-empty one.").build();
    let score = Obj::with_defaults(&score_defaults)
        .describe("Score kept records with the models given in `models` (`ScoreSpec`). Left out or null: no scoring, and no model is loaded.")
        .d("fp32", "Score in FP32 instead of N64-QAT.")
        .raw("top_k", json!({"type": "integer", "minimum": 1, "description": "MoE top-k (default: the model's own)."}))
        .d("action_weight", "Weight on action-token targets in the Lain-turn CE (SFT trains with 1.5).")
        .p("threads", sc::uint("Worker threads. 0 or left out: the cores divided among the jobs running now."))
        .raw("low_quantile", sc::number("Records below this per-bank CE quantile are score_low (too easy)."))
        .raw("high_quantile", sc::number("Records above this per-bank CE quantile are score_high (too hard / off-distribution)."))
        .d("filter", "Drop flagged records instead of only reporting them.")
        .d("filter_model", "Which model's CE the quantiles use (an index into `models`).")
        .build();
    o.raw("inputs", sc::array(Obj::new().raw("path", sc::string("A JSONL file of records.")).raw("bank", sc::string("The bank every record of this file is for (default: from the file name, then from the record).")).req(&["path"]).build(), "The input files."))
        .raw("registry", sc::string("The training repo's lora_registry.json."))
        .p("dry_run", sc::boolean("Compute everything, write nothing (then out_dir is not needed)."))
        .raw("filter", filter)
        .raw("route", route)
        .raw("dedupe", dedupe)
        .raw("split", split)
        .raw("caps", caps)
        .raw("score", sc::nullable(score))
        .req(&["inputs", "registry"])
}

// ---- scenario, recall -------------------------------------------------------------------------

pub fn scenario_schema() -> Value {
    schema(
        &[
            ("model", sc::string("A model ID from `models`, or a directory containing config.json and model.safetensors. Without it only scripted steps can run.")),
            p_variant_spec(),
            ("scenario", scenario_schema_obj()),
            p_str("scenario_path", "Instead of `scenario`: a scenario JSON file."),
            p_out_optional(),
        ],
        &[],
    )
}

pub fn scenario_op(ctx: &Ctx, a: Value, ctl: &JobCtl) -> Result<Value> {
    let mut l = Lab::new("scenario", a, &["model", "variant", "scenario", "scenario_path", "out_dir"])?;
    let sc: scenario::Scenario = match (l.take("scenario"), l.string("scenario_path")?) {
        (Some(v), None) => lib_err(scenario::Scenario::from_json(&v.to_string())).map_err(|e| bad(format!("scenario: {e}")))?,
        (None, Some(p)) => {
            let p = crate::registry::expand_home(&p);
            lib_err(scenario::Scenario::from_json(&std::fs::read_to_string(&p).with_context(|| format!("reading {}", p.display()))?)).with_context(|| format!("parsing {}", p.display()))?
        }
        _ => return Err(bad("scenario: give exactly one of `scenario` and `scenario_path`")),
    };
    let variant = variant_of(&mut l)?;
    let out_dir = l.out_dir()?;
    // without a model only scripted steps can run
    let m = optional_model(ctx, &mut l)?;
    let _hold = match &m {
        Some((e, model)) => Some(ctx.hold_sessions(model, 0, 1, &format!("scenario on {}", e.id))?),
        None => None,
    };
    let report = lib_err(scenario::run(&sc, &ctx.tok, m.as_ref().map(|(_, m)| m), &variant, &ctl.cancel, &mut |p| {
        ctl.set_total(p.total);
        ctl.progress(p.step, "steps");
    }))?;
    let entries: Vec<&Entry> = m.iter().map(|(e, _)| e).collect();
    done(ctx, ctl, "scenario", &report, &entries, out_dir.as_ref())
}

pub fn recall_schema() -> Value {
    schema(&[p_model(), sc::spec("docs/chat-lab.md, `RecallSpec`", recall_spec()), p_out_optional()], &["model", "spec"])
}

pub fn recall_op(ctx: &Ctx, a: Value, ctl: &JobCtl) -> Result<Value> {
    let mut l = Lab::new("recall", a, &["model", "spec", "out_dir"])?;
    let spec: scenario::RecallSpec = l.spec()?;
    let out_dir = l.out_dir()?;
    let (e, model) = l.one_model(ctx)?;
    let _hold = ctx.hold_sessions(&model, 0, 1, &format!("recall on {}", e.id))?;
    let report = lib_err(scenario::recall(&model, &ctx.tok, &spec, &ctl.cancel, &mut |p| {
        ctl.set_total(p.total);
        ctl.progress(p.step, "cases");
    }))?;
    done(ctx, ctl, "recall", &report, &[&e], out_dir.as_ref())
}

// ---- gates, budget ----------------------------------------------------------------------------

pub fn gates_schema() -> Value {
    schema(&[("model", sc::string("A model ID or directory. Not needed when spec.source gives the replies.")), sc::spec("docs/chat-lab.md, `GateSpec`", gate_spec()), p_out_optional()], &["spec"])
}

pub fn gates_op(ctx: &Ctx, a: Value, ctl: &JobCtl) -> Result<Value> {
    let mut l = Lab::new("gates", a, &["model", "spec", "out_dir"])?;
    let spec: gates::GateSpec = l.spec()?;
    let out_dir = l.out_dir()?;
    let m = optional_model(ctx, &mut l)?;
    let _hold = match &m {
        Some((e, model)) => Some(ctx.hold_sessions(model, 0, 1, &format!("gates on {}", e.id))?),
        None => None,
    };
    let report = lib_err(gates::run(m.as_ref().map(|(_, m)| m), &ctx.tok, &spec, &ctl.cancel, &mut |p| {
        ctl.set_total(p.total);
        ctl.progress(p.done, "rollouts");
    }))?;
    let entries: Vec<&Entry> = m.iter().map(|(e, _)| e).collect();
    done(ctx, ctl, "gates", &report, &entries, out_dir.as_ref())
}

pub fn budget_schema() -> Value {
    schema(&[p_model(), sc::spec("docs/chat-lab.md, `BudgetSpec`", budget_spec()), p_out_optional()], &["model"])
}

pub fn budget_op(ctx: &Ctx, a: Value, ctl: &JobCtl) -> Result<Value> {
    let mut l = Lab::new("budget", a, &["model", "spec", "out_dir"])?;
    let mut sv = l.spec_value()?;
    let out_dir = l.out_dir()?;
    let (e, model) = l.one_model(ctx)?;
    if sv.get("n64_tps").map(|t| t.is_null()).unwrap_or(true) {
        if let Some(t) = e.n64_tps {
            sv["n64_tps"] = json!(t);
        }
    }
    let spec: budget::BudgetSpec = lab::parse_spec("budget", sv)?;
    let _hold = ctx.hold_sessions(&model, 0, 1, &format!("budget on {}", e.id))?;
    let report = lib_err(budget::run(&model, &ctx.tok, &spec, &ctl.cancel, &mut |p| {
        ctl.set_total(p.total);
        ctl.progress(p.done, &p.label);
    }))?;
    done(ctx, ctl, "budget", &report, &[&e], out_dir.as_ref())
}

// ---- RL rollouts ------------------------------------------------------------------------------

/// `[{model, variant?}]` -> policies, each model loaded through the context.
fn policies_of(ctx: &Ctx, l: &mut Lab, key: &str, entries: &mut Vec<Entry>) -> Result<Vec<rl::Policy>> {
    let Some(list) = l.take(key) else { return Ok(Vec::new()) };
    let list = list.as_array().cloned().ok_or_else(|| bad(format!("{}: {key} must be an array of {{model, variant?}}", l.op)))?;
    let mut out = Vec::new();
    for item in list {
        let (model, variant) = match &item {
            Value::String(s) => (s.clone(), VariantSpec::default()),
            Value::Object(o) => {
                let m = o.get("model").and_then(|m| m.as_str()).ok_or_else(|| bad(format!("{}: {key}: each needs \"model\"", l.op)))?.to_string();
                let v = match o.get("variant") {
                    None | Some(Value::Null) => VariantSpec::default(),
                    Some(v) => serde_json::from_value(v.clone()).map_err(|e| bad(format!("{}: {key}: variant: {e}", l.op)))?,
                };
                (m, v)
            }
            other => return Err(bad(format!("{}: {key}: expected {{model, variant?}}, got {other}", l.op))),
        };
        let (e, m) = ctx.model(&model)?;
        entries.push(e);
        out.push(rl::Policy::new(m, variant));
    }
    Ok(out)
}

fn contexts_of(l: &mut Lab) -> Result<Vec<rl::Context>> {
    match (l.typed::<Vec<rl::Context>>("contexts")?, l.string("contexts_path")?) {
        (Some(c), None) => Ok(c),
        (None, Some(p)) => Ok(lib_err(rl::Context::load_jsonl(&crate::registry::expand_home(&p)))?.0),
        _ => Err(bad(format!("{}: give exactly one of `contexts` and `contexts_path`", l.op))),
    }
}

pub fn rl_rollout_schema() -> Value {
    schema(
        &[
            sides_prop("policies", "The policies that sample candidates. Any number, at least one."),
            sides_prop("judges", "Models that score every candidate (teacher-forced log-probability). Any number; may be empty."),
            ("contexts", sc::array(rl_context("One situation a policy replies to (docs/rl.md, `Context`)."), "The contexts. Give this or contexts_path.")),
            p_str("contexts_path", "Instead of `contexts`: a JSONL of text / messages records, cut as eval_lain.py does."),
            sc::spec("docs/rl.md, `RlSpec`", rl_spec()),
            p_out_dir("Optional. Where shards, pairs.simpo.jsonl, rejected.jsonl and the manifest go; without it everything stays in the result."),
        ],
        &["policies"],
    )
}

pub fn rl_rollout(ctx: &Ctx, a: Value, ctl: &JobCtl) -> Result<Value> {
    let mut l = Lab::new("rl_rollout", a, &["policies", "judges", "contexts", "contexts_path", "spec", "out_dir"])?;
    let mut sv = l.spec_value()?;
    if sv.get("out_dir").map(|d| !d.is_null()).unwrap_or(false) {
        return Err(bad("rl_rollout: give out_dir as the op's argument, not inside spec"));
    }
    lab::default_threads(ctx, &mut sv, "workers");
    if let Some(d) = l.out_dir()? {
        sv["out_dir"] = json!(d.display().to_string());
    }
    let spec: rl::RlSpec = lab::parse_spec("rl_rollout", sv)?;
    let contexts = contexts_of(&mut l)?;
    let mut entries = Vec::new();
    let policies = policies_of(ctx, &mut l, "policies", &mut entries)?;
    let judges = policies_of(ctx, &mut l, "judges", &mut entries)?;
    if policies.is_empty() {
        return Err(bad("rl_rollout: policies must name at least one model"));
    }
    let report = lib_err(rl::run(&policies, &judges, &ctx.tok, &contexts, &spec, &ctl.cancel, &mut |p| {
        ctl.set_total(p.total);
        ctl.progress(p.done, "contexts");
    }))?;
    done(ctx, ctl, "rl_rollout", &report, &entries.iter().collect::<Vec<_>>(), None)
}

// ---- the reset / step environment -----------------------------------------------------------------

struct EnvSlot {
    env: rl_env::RlEnv,
    entries: Vec<Entry>,
    steps: u64,
    _hold: Vec<SessionHold>,
}

/// Open RL environments, by ID. No cap: each holds a governor reservation for its sessions.
#[derive(Default)]
pub struct EnvTable {
    envs: Mutex<HashMap<String, Arc<Mutex<EnvSlot>>>>,
    next: AtomicU64,
}

impl EnvTable {
    pub fn len(&self) -> usize {
        self.envs.lock().unwrap().len()
    }
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
    fn get(&self, id: &str) -> Result<Arc<Mutex<EnvSlot>>> {
        self.envs.lock().unwrap().get(id).cloned().ok_or_else(|| anyhow!("no RL environment {id:?} (closed, or from another server process); open one with rl_env_open"))
    }
}

pub fn rl_env_open_schema() -> Value {
    schema(
        &[
            ("model", sc::string("The policy model (an ID or a directory), for {type: \"sample\"} actions. Without it the caller writes every reply.")),
            p_variant_spec(),
            sides_prop("judges", "Models that score each reply."),
            sc::spec("docs/rl.md, `RlSpec`", rl_spec().describe("An episode uses the reward and sampling settings (max_new_tokens, temperature, top_p, seed, reward, tags_from_reference); the rollout-only fields are ignored.")),
        ],
        &[],
    )
}

/// `rl_env_open`: an environment with an optional policy model (for `{type: "sample"}`)
/// and judges. Without a model the caller writes every reply.
pub fn rl_env_open(ctx: &Ctx, a: Value, _ctl: &JobCtl) -> Result<Value> {
    let mut l = Lab::new("rl_env_open", a, &["model", "variant", "judges", "spec"])?;
    let spec: rl::RlSpec = l.spec()?;
    let variant = variant_of(&mut l)?;
    let mut entries = Vec::new();
    let mut holds = Vec::new();
    let policy = match optional_model(ctx, &mut l)? {
        Some((e, m)) => {
            holds.push(ctx.hold_sessions(&m, 0, 1, &format!("rl env policy {}", e.id))?);
            entries.push(e);
            Some(rl::Policy::new(m, variant))
        }
        None => None,
    };
    let judges = policies_of(ctx, &mut l, "judges", &mut entries)?;
    for j in &judges {
        holds.push(ctx.hold_sessions(&j.model, 0, 1, &format!("rl env judge {}", j.label))?);
    }
    let labels = json!({"policy": policy.as_ref().map(|p| p.label.clone()), "judges": judges.iter().map(|j| j.label.clone()).collect::<Vec<_>>()});
    let env = lib_err(rl_env::RlEnv::new(ctx.tok.clone(), spec, policy, judges))?;
    let id = format!("rlenv-{}-{:04x}", ctx.envs.next.fetch_add(1, Ordering::Relaxed) + 1, super::draw_seed() & 0xffff);
    let refs: Vec<&Entry> = entries.iter().collect();
    let out = ctx.finish("rl_env_open", json!({"env_id": id, "policy": labels["policy"], "judges": labels["judges"], "components": rl::graded_components()}), &refs);
    ctx.envs.envs.lock().unwrap().insert(id, Arc::new(Mutex::new(EnvSlot { env, entries, steps: 0, _hold: holds })));
    Ok(out)
}

pub fn rl_env_reset_schema() -> Value {
    schema(
        &[
            p_str("env_id", "From rl_env_open."),
            ("context", rl_context("The episode's context (docs/rl.md, `Context`). Give this or record.")),
            p_str("record", "Instead of `context`: one JSONL record (text / messages), cut at its last <|lain|>."),
        ],
        &["env_id"],
    )
}

pub fn rl_env_reset(ctx: &Ctx, a: Value, _ctl: &JobCtl) -> Result<Value> {
    let mut l = Lab::new("rl_env_reset", a, &["env_id", "context", "record"])?;
    let id = l.need_string("env_id")?;
    let context: rl::Context = match (l.typed::<rl::Context>("context")?, l.string("record")?) {
        (Some(c), None) => c,
        (None, Some(r)) => lib_err(rl::Context::from_record(&r, 1))?.ok_or_else(|| bad("rl_env_reset: the record has no Lain turn to cut at"))?,
        _ => return Err(bad("rl_env_reset: give exactly one of `context` and `record`")),
    };
    let slot = ctx.envs.get(&id)?;
    let mut s = slot.lock().unwrap_or_else(|p| p.into_inner());
    let obs = s.env.reset(context);
    Ok(ctx.finish("rl_env_reset", json!({"env_id": id, "observation": obs}), &[]))
}

pub fn rl_env_step_schema() -> Value {
    let action = sc::any_of(
        "What to do this step (docs/rl.md, `Action`), tagged by `type`.",
        vec![
            sc::variant("type", "reply", "A reply written by the caller (tags included, no stop token).", Obj::new().raw("text", sc::string("The reply.")).req(&["text"])),
            sc::variant("type", "sample", "Let the environment's policy model sample the reply.", Obj::new().raw("seed", sc::uint("Sampling seed (default: derived from the environment's)."))),
        ],
    );
    schema(&[p_str("env_id", "From rl_env_open."), ("action", action)], &["env_id", "action"])
}

pub fn rl_env_step(ctx: &Ctx, a: Value, _ctl: &JobCtl) -> Result<Value> {
    let mut l = Lab::new("rl_env_step", a, &["env_id", "action"])?;
    let id = l.need_string("env_id")?;
    let action: rl_env::Action = l.typed("action")?.ok_or_else(|| bad("rl_env_step: action is required"))?;
    let slot = ctx.envs.get(&id)?;
    let mut s = slot.lock().unwrap_or_else(|p| p.into_inner());
    let step = lib_err(s.env.step(action))?;
    s.steps += 1;
    let refs: Vec<&Entry> = s.entries.iter().collect();
    Ok(ctx.finish("rl_env_step", json!({"env_id": id, "step": step, "steps": s.steps}), &refs))
}

pub fn rl_env_close_schema() -> Value {
    schema(&[p_str("env_id", "From rl_env_open.")], &["env_id"])
}

pub fn rl_env_close(ctx: &Ctx, a: Value, _ctl: &JobCtl) -> Result<Value> {
    let mut l = Lab::new("rl_env_close", a, &["env_id"])?;
    let id = l.need_string("env_id")?;
    let closed = ctx.envs.envs.lock().unwrap().remove(&id).is_some();
    ctx.jobs.wake();
    Ok(ctx.finish("rl_env_close", json!({"env_id": id, "closed": closed}), &[]))
}

// ---- corpus stager ------------------------------------------------------------------------------

pub fn corpus_stage_schema() -> Value {
    schema(&[sc::spec("docs/corpus.md, `StageSpec`", stage_spec()), p_models(), p_out_dir("Where the staged corpus goes. Required unless spec.dry_run is true.")], &["spec"])
}

pub fn corpus_stage(ctx: &Ctx, a: Value, ctl: &JobCtl) -> Result<Value> {
    let mut l = Lab::new("corpus_stage", a, &["spec", "models", "out_dir"])?;
    let mut sv = l.spec_value()?;
    if sv.get("out_dir").map(|d| !d.is_null()).unwrap_or(false) {
        return Err(bad("corpus_stage: give out_dir as the op's argument, not inside spec"));
    }
    match l.out_dir()? {
        Some(d) => sv["out_dir"] = json!(d.display().to_string()),
        None if sv.get("dry_run") != Some(&json!(true)) => return Err(bad("corpus_stage: out_dir is required unless spec.dry_run is true: nothing is written to a default location")),
        None => {}
    }
    let scoring = sv.get("score").map(|s| s.is_object()).unwrap_or(false);
    if scoring {
        lab::default_threads(ctx, &mut sv["score"], "threads");
    }
    let spec: corpus::StageSpec = lab::parse_spec("corpus_stage", sv)?;
    // models are only used to score; none are loaded otherwise
    let refs = l.model_refs()?;
    let loaded = if scoring { lab::load_models(ctx, &refs)? } else { Vec::new() };
    let named: Vec<(String, Arc<Model>)> = loaded.iter().map(|(e, m)| (e.id.clone(), m.clone())).collect();
    let report = lib_err(corpus::run(&spec, &ctx.tok, &named, &ctl.cancel, &mut |p| {
        ctl.set_total(p.total);
        ctl.progress(p.done, p.phase);
    }))?;
    done(ctx, ctl, "corpus_stage", &report, &loaded.iter().map(|(e, _)| e).collect::<Vec<_>>(), None)
}
