//! The chat lab (`chat::session`, `chat::scenario`, `chat::gates`, `chat::budget`).
//!
//! These tests need a tokenizer, so they resolve the models root like `tests/chat.rs`
//! (`$LAIN_MODELS_ROOT`, else the crate's `library/`). They write only under the system temp dir.

use tachibana::chat::budget::{self, BudgetSpec};
use tachibana::chat::gates::{self, GateSource, GateSpec};
use tachibana::chat::scenario::{self, RecallCase, RecallSpec, Scenario};
use tachibana::chat::session::{ConfigSpec, MemoryFile, SessionFile, VariantSpec, SCHEMA};
use tachibana::chat::{ChatConfig, Conversation, KvMode, Stop};
use tachibana::model::Model;
use tachibana::registry::{resolve_root, scan};
use tachibana::tok::Tokenizer;
use std::path::{Path, PathBuf};
use std::sync::atomic::AtomicBool;
use std::sync::Arc;

struct Env {
    tok: Tokenizer,
    model: Arc<Model>,
    n64_tps: Option<f64>,
}

fn env() -> Env {
    let root = resolve_root(None).expect("models root");
    let tok = Tokenizer::load(&root.join("tokenizers/lain16k.tok")).unwrap();
    let entries = scan(&root, Some(tok.vocab_size())).unwrap();
    let e = entries.iter().find(|e| e.runnable()).expect("a runnable model under <root>/models");
    Env { model: Arc::new(Model::load(&e.dir).unwrap()), n64_tps: e.n64_tps, tok }
}

fn tokenizer() -> Tokenizer {
    Tokenizer::load(&resolve_root(None).expect("models root").join("tokenizers/lain16k.tok")).unwrap()
}

fn fixture(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/chat_lab").join(name)
}

fn temp_dir(tag: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("lain-eval-chat-lab-{tag}-{}", std::process::id()));
    std::fs::create_dir_all(&d).unwrap();
    d
}

fn no_cancel() -> AtomicBool {
    AtomicBool::new(false)
}

// ---- session files ---------------------------------------------------------------------------

fn scripted_conversation(tok: &Tokenizer) -> Conversation {
    let mut cfg = tachibana::chat::session::base_config(512);
    cfg.kv_mode = KvMode::Prefix;
    cfg.system = "You are Lain.".into();
    cfg.reply_cap = 48;
    let mut conv = Conversation::new(cfg);
    conv.scripted_turn(tok, "my name is Kirt. I like retro games.", "<mood:smile>...hello, Kirt.<mem:like:console=likes the N64><rel:aff=+4,trust=+2>").unwrap();
    conv.scripted_turn(tok, "you are cute when you get flustered", "<mood:blush>W-wait...<rel:aff=+5,play=+4><tool:outfit=bear_pajamas><ep:Kirt teased Lain, she blushed>").unwrap();
    conv.scripted_turn(tok, "remember that my cat is named Mika", "<mood:smile_closed>Mika. I'll keep that.<mem:fact:cat=cat is named Mika><mem:nick=Aniki>").unwrap();
    let idx = conv.memory.entries.iter().position(|e| e.key == "cat").unwrap();
    conv.memory.toggle_pin(idx);
    conv
}

#[test]
fn session_round_trip_restores_memory_and_the_next_prompt() {
    let tok = tokenizer();
    let mut conv = scripted_conversation(&tok);
    let file = conv.to_session().unwrap();
    assert_eq!(file.schema, SCHEMA);
    assert_eq!(file.turns.len(), 3);
    assert_eq!(file.mood, "smile_closed");
    assert_eq!(file.memory.user_name, "Kirt");
    assert!(file.memory.entries.iter().any(|e| e.key == "cat" && e.pinned && e.model));
    assert_eq!(file.memory.tools.len(), 1);

    // through disk: write-then-rename, strict schema check on the way back
    let dir = temp_dir("session");
    let path = dir.join("session.json");
    file.save(&path).unwrap();
    assert!(!dir.join("session.tmp").exists());
    let loaded = SessionFile::load(&path).unwrap();
    assert_eq!(loaded, file, "the file survives a JSON round trip unchanged");

    let mut restored = Conversation::from_session(&loaded).unwrap();
    assert_eq!(MemoryFile::from_memory(&restored.memory), MemoryFile::from_memory(&conv.memory), "equal memory");
    assert_eq!(restored.mood, conv.mood);
    assert_eq!(restored.emitted, conv.emitted);
    assert_eq!(restored.log, conv.log);
    assert_eq!(restored.turns.len(), 3);
    assert_eq!(restored.cfg.system, "You are Lain.");

    // the same next message composes the same prompt, token for token
    let msg = "what do you remember about my cat?";
    let a = conv.begin_user_turn(&tok, msg).unwrap();
    let b = restored.begin_user_turn(&tok, msg).unwrap();
    assert_eq!(a.tokens, b.tokens);
    assert_eq!(a.max_new, b.max_new);
    assert!(tok.decode(&a.tokens).contains("cat is named Mika"));

    // an open turn cannot be saved
    assert!(conv.to_session().is_err());
    conv.finish_turn(Stop::Cancelled);
    assert!(conv.to_session().is_ok());
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn session_load_is_strict() {
    let tok = tokenizer();
    let conv = scripted_conversation(&tok);
    let good = conv.to_session().unwrap();
    let mut wrong_schema = good.clone();
    wrong_schema.schema = "lain-eval/chat-session/v0".into();
    assert!(SessionFile::from_json(&wrong_schema.to_json()).is_err());
    // a memory the cartridge cannot hold is refused, not simulated
    let mut long_text = good.clone();
    long_text.memory.entries[0].text = "x".repeat(68);
    assert!(Conversation::from_session(&long_text).err().expect("refused").contains("67"));
    let mut bad_kind = good.clone();
    bad_kind.memory.entries[0].kind = "hobby".into();
    assert!(Conversation::from_session(&bad_kind).is_err());
    let mut bad_bond = good.clone();
    bad_bond.memory.affinity = 101;
    assert!(Conversation::from_session(&bad_bond).is_err());
    let mut non_ascii = good.clone();
    non_ascii.memory.user_name = "caf\u{e9}".into();
    assert!(Conversation::from_session(&non_ascii).is_err());
    let mut bad_mood = good.clone();
    bad_mood.mood = "happy".into();
    assert!(Conversation::from_session(&bad_mood).is_err());
    // settings: partial specs override only what they name, and reject unknown values
    let mut cfg: ChatConfig = tachibana::chat::session::base_config(512);
    ConfigSpec { card: Some("off".into()), history: Some("4".into()), ..Default::default() }.apply(&mut cfg).unwrap();
    assert_eq!((cfg.card.label(), cfg.history.label().as_str(), cfg.kv_mode.label()), ("off", "4 turns", "stream"));
    assert!(ConfigSpec { kv_mode: Some("warp".into()), ..Default::default() }.apply(&mut cfg).is_err());
    assert!(serde_json::from_str::<ConfigSpec>(r#"{"crad": "off"}"#).is_err(), "a misspelt setting is an error, not ignored");
}

// ---- scenarios -------------------------------------------------------------------------------

#[test]
fn scripted_scenario_passes_and_a_wrong_expectation_names_its_step() {
    let tok = tokenizer();
    let sc = Scenario::from_json(&std::fs::read_to_string(fixture("scenario_memory.json")).unwrap()).unwrap();
    let mut seen = 0;
    let r = scenario::run(&sc, &tok, None, &VariantSpec::default(), &no_cancel(), &mut |p| seen = p.step).unwrap();
    for s in &r.steps {
        assert!(s.passed, "step {}: {:?}", s.index, s.failures);
    }
    assert!(r.passed && r.failed_step.is_none() && !r.cancelled);
    assert_eq!((r.steps.len(), seen), (4, 4));
    assert_eq!(r.state.user_name, "Kirt");
    assert_eq!(r.mood, "smile_closed");
    assert!(r.steps[0].events.iter().any(|e| e.contains("mem like console")), "{:?}", r.steps[0].events);
    assert!(r.steps.iter().all(|s| s.scripted && s.stop.as_deref() == Some("scripted")));
    assert!(r.model_id.is_none());

    // break one expectation: the run fails and says which step and why
    let mut wrong = sc.clone();
    wrong.steps[1].expect.as_mut().unwrap().mood = Some("sad".into());
    wrong.steps[1].expect.as_mut().unwrap().bond_delta.as_mut().unwrap().affinity = Some(3);
    let r = scenario::run(&wrong, &tok, None, &VariantSpec::default(), &no_cancel(), &mut |_| {}).unwrap();
    assert!(!r.passed);
    assert_eq!(r.failed_step, Some(1));
    assert!(r.steps[0].passed && !r.steps[1].passed && r.steps[2].passed);
    assert_eq!(r.steps[1].failures.len(), 2, "{:?}", r.steps[1].failures);
    assert!(r.steps[1].failures.iter().any(|f| f.contains("mood") && f.contains("blush")));
    assert!(r.steps[1].failures.iter().any(|f| f.contains("affinity changed by +9")));

    // a generated step without a model fails that step with a clear message
    let mut gen = sc.clone();
    gen.steps[3].scripted_reply = None;
    let r = scenario::run(&gen, &tok, None, &VariantSpec::default(), &no_cancel(), &mut |_| {}).unwrap();
    assert_eq!(r.failed_step, Some(3));
    assert!(r.steps[3].failures[0].contains("no model"));

    // a scenario that cannot start is an error, not a failed step
    let mut bad = sc.clone();
    bad.config.card = Some("huge".into());
    assert!(scenario::run(&bad, &tok, None, &VariantSpec::default(), &no_cancel(), &mut |_| {}).is_err());
    assert!(Scenario::from_json(r#"{"name": "x", "steps": [{"user": "hi", "expectt": {}}]}"#).is_err());
}

#[test]
fn scenario_with_preloaded_memory_and_a_generated_step() {
    let e = env();
    let sc = Scenario {
        name: "generated".into(),
        memory: Some(MemoryFile { user_name: "Kirt".into(), affinity: 40, trust: 25, ..Default::default() }),
        config: ConfigSpec { reply_cap: Some(32), ..Default::default() },
        steps: vec![scenario::Step {
            user: "are you there?".into(),
            expect: Some(scenario::Expect { card_contains: vec!["[U:Kirt|B:friend(a+40,t+25".into()], name: Some("Kirt".into()), ..Default::default() }),
            ..Default::default()
        }],
        seed: Some(3),
        ..Default::default()
    };
    let run = || scenario::run(&sc, &e.tok, Some(&e.model), &VariantSpec::default(), &no_cancel(), &mut |_| {}).unwrap();
    let (a, b) = (run(), run());
    assert!(a.passed, "{:?}", a.steps[0].failures);
    assert!(!a.steps[0].scripted && a.steps[0].stats.generated > 0 && a.steps[0].stats.fed > 0);
    assert_eq!(a.model_id.as_deref(), Some(e.model.id.as_str()));
    assert_eq!(a.steps[0].raw, b.steps[0].raw, "greedy generation repeats");
}

// ---- gates -----------------------------------------------------------------------------------

fn scripted_gates(replies: &[&str]) -> gates::GateReport {
    let tok = tokenizer();
    let spec = GateSpec::new(GateSource::Replies { replies: replies.iter().map(|s| s.to_string()).collect() });
    gates::run(None, &tok, &spec, &no_cancel(), &mut |_| {}).unwrap()
}

#[test]
fn gates_on_scripted_text() {
    // a well-formed reply: 100 % tag syntax and mood-first, nothing leaks
    let r = scripted_gates(&["<mood:smile>...hello, Kirt.<mem:like:console=likes the N64><rel:aff=+4,trust=+2><ep:met Kirt>"]);
    assert_eq!((r.rollouts, r.tag_syntax_pct, r.mood_first_pct), (1, 100.0, 100.0));
    assert!(r.tag_errors.is_empty() && r.passed);
    assert_eq!(r.cartridge.tags_parsed, 4);
    assert_eq!((r.cartridge.leaked_replies, r.cartridge.upserts_refused, r.slop_hits, r.repeat_loops), (0, 0, 0, 0));
    assert_eq!(r.samples[0].cartridge.visible, "...hello, Kirt.");
    assert_eq!(r.verdicts[0].pass, Some(true));
    assert!(r.verdicts[1..].iter().all(|v| v.pass.is_none()), "only the documented threshold is judged by default");

    // each defect is counted under its own code
    let r = scripted_gates(&[
        "<mood:smile>fine.",
        "<mood:blush>oops<mood:smile",                              // unclosed tag
        "<mood:smile>hi <b>there</b>",                              // unknown tag (twice)
        "<mood:smile>ok<mem:fact:=value>",                          // empty memory key
        "As an AI, I'd be happy to help.",                          // slop, no mood
        "the wired is here the wired is here the wired is here the wired is here",
    ]);
    assert_eq!(r.rollouts, 6);
    assert_eq!(r.tag_errors.get("unclosed_tag"), Some(&1));
    assert_eq!(r.tag_errors.get("unknown_tag"), Some(&2));
    assert_eq!(r.tag_errors.get("mem_empty_key"), Some(&1));
    assert_eq!(r.tag_errors.len(), 3);
    assert!((r.tag_syntax_pct - 50.0).abs() < 1e-9, "3 of 6 replies are clean: {}", r.tag_syntax_pct);
    assert!((r.mood_first_pct - 100.0 * 4.0 / 6.0).abs() < 1e-9);
    assert_eq!(r.slop_hits, 1);
    assert_eq!(r.slop_phrases.get("as an ai"), Some(&1));
    assert_eq!(r.slop_phrases.get("i'd be happy to"), Some(&1));
    assert_eq!(r.repeat_loops, 1);
    assert!(!r.passed, "50 % tag syntax is below the 99.5 % gate");
    assert_eq!(r.verdicts[0].pass, Some(false));
    assert!(r.to_markdown().contains("`unknown_tag` | 2"));

    // optional thresholds turn the other gates on
    let tok = tokenizer();
    let mut spec = GateSpec::new(GateSource::Replies { replies: vec!["<mood:smile>Let's delve into it.".into()] });
    spec.slop_max = Some(0);
    spec.mood_first_min_pct = Some(90.0);
    let r = gates::run(None, &tok, &spec, &no_cancel(), &mut |_| {}).unwrap();
    assert_eq!(r.tag_syntax_pct, 100.0);
    assert!(!r.passed);
    assert_eq!(r.verdicts.iter().filter(|v| v.pass == Some(false)).count(), 1);
}

/// The Rust port of `scan_turn_tags` returns the same codes as the training validator for
/// every reply of the hand-written corpus (`tools/gen_gate_fixtures.py`).
#[test]
fn validator_port_matches_the_training_validator() {
    let replies = std::fs::read_to_string(fixture("replies.jsonl")).unwrap();
    let expected: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(fixture("validator_expected.json")).unwrap()).unwrap();
    let expected = expected["replies"].as_array().unwrap();
    let strs = |v: &serde_json::Value| -> Vec<String> { v.as_array().unwrap().iter().map(|x| x.as_str().unwrap().to_string()).collect() };
    let mut n = 0;
    let mut codes = std::collections::BTreeSet::new();
    let mut slop_checked = 0;
    for (line, want) in replies.lines().filter(|l| !l.trim().is_empty()).zip(expected) {
        let rec: serde_json::Value = serde_json::from_str(line).unwrap();
        let (id, reply) = (rec["id"].as_str().unwrap(), rec["reply"].as_str().unwrap());
        assert_eq!(want["id"].as_str().unwrap(), id, "fixture files out of step: rerun tools/gen_gate_fixtures.py");
        let got = gates::scan_turn_tags(reply, true);
        assert_eq!(got.errors, strs(&want["errors"]), "{id}: errors for {reply:?}");
        assert_eq!(got.warnings, strs(&want["warnings"]), "{id}: warnings for {reply:?}");
        let f = &want["flags"];
        assert_eq!((got.mem, got.mood, got.rel, got.ep), (f["mem"].as_bool().unwrap(), f["mood"].as_bool().unwrap(), f["rel"].as_bool().unwrap(), f["ep"].as_bool().unwrap()), "{id}: flags");
        if let Some(slop) = want.get("slop").and_then(|s| s.as_bool()) {
            assert_eq!(!gates::slop_phrases(reply).is_empty(), slop, "{id}: ASSISTANT_SLOP_RE on {reply:?}");
            slop_checked += 1;
        }
        codes.extend(got.errors);
        n += 1;
    }
    assert_eq!(n, expected.len());
    assert!(n >= 60 && codes.len() >= 20, "{n} replies, {} error codes", codes.len());
    println!("validator parity: {n} replies, {} error codes, slop regex checked on {slop_checked}", codes.len());
    // a tag in a non-Lain turn is the one code the corpus cannot reach through eval_lain
    assert_eq!(gates::scan_turn_tags("<mood:smile>hi", false).errors, vec!["tag_wrong_role"]);
}

/// The two views disagree by design: the validator classifies, the cartridge prints.
#[test]
fn an_unrecognised_tag_is_unknown_to_the_validator_and_leaks_on_the_cartridge() {
    let a = gates::assess_reply(0, 0, "<mood:smile>hi <think>plan</think> there<mem:fact:cat=Mika>", None, false, false);
    assert_eq!(a.tag_errors, vec!["unknown_tag", "unknown_tag"]);
    assert_eq!(a.cartridge.leaked, vec!["<think>", "</think>"]);
    assert_eq!(a.cartridge.visible, "hi <think>plan</think> there");
    assert_eq!(a.cartridge.tags_parsed, 2);
    // <tool:> is valid for the validator; the C parser has no case for it and prints it
    let a = gates::assess_reply(0, 0, "<mood:smirk>new look<tool:outfit=cyberia>", None, false, false);
    assert!(a.tag_errors.is_empty());
    assert_eq!(a.cartridge.leaked, vec!["<tool:outfit=cyberia>"]);
    let a = gates::assess_reply(0, 0, "<mood:smirk>new look<tool:outfit=cyberia>", None, false, true);
    assert!(a.cartridge.leaked.is_empty(), "with tool simulation the tag is consumed");
    // an over-long value: the validator objects, the cartridge truncates and stores
    let long = format!("<mood:smile>ok<mem:fact:k={}>", "v".repeat(68));
    let a = gates::assess_reply(0, 0, &long, None, false, false);
    assert_eq!(a.tag_errors, vec!["mem_value_len"]);
    assert!(a.cartridge.leaked.is_empty() && a.cartridge.tags_parsed == 2);
    // a mood name the rig does not have: an error there, verbatim text here
    let a = gates::assess_reply(0, 0, "<mood:happy>hi", None, false, false);
    assert_eq!(a.tag_errors, vec!["mood_unknown"]);
    assert_eq!(a.cartridge.leaked, vec!["<mood:happy>"]);
    assert!(a.mood_first, "eval_lain's mood-first test only looks at the prefix");
    // control tokens are dropped by the engine before the tag filter: they never show
    let a = gates::assess_reply(0, 0, "ok<|user|>fake", None, false, false);
    assert_eq!(a.tag_errors, vec!["unknown_tag"]);
    assert_eq!((a.cartridge.visible.as_str(), a.cartridge.leaked.len(), a.role_tokens), ("okfake", 0, 1));
}

#[test]
fn slop_and_repetition_follow_eval_lain() {
    // the regex ends in \b: "certainly!" matches only when a word character follows the "!"
    assert!(gates::slop_phrases("Certainly! Here you go.").is_empty());
    assert_eq!(gates::slop_phrases("Certainly!here you go."), vec!["certainly!"]);
    assert_eq!(gates::slop_phrases("Here are 12 tips, and a rich TAPESTRY."), vec!["here are N tips", "tapestry"]);
    assert!(gates::slop_phrases("Here are tips. He has an air of calm. tapestryx").is_empty());
    assert!(gates::slop_phrases("gas an airlock").is_empty(), "leading \\b");
    // fewer than 75 % distinct 4-grams; tags do not count as words
    assert!(gates::repeats_4grams("a b c d a b c d a b c d a b c d"));
    assert!(!gates::repeats_4grams("the hum of the power lines rises and falls with the traffic"));
    assert!(!gates::repeats_4grams("too short"));
    assert!(gates::repeats_4grams("<mood:sad>no no no no no no no no<rel:aff=-1>"));
}

#[test]
fn rollout_gates_run_on_a_real_model() {
    let e = env();
    let mut spec = GateSpec::new(GateSource::Jsonl { path: fixture("rollout_records.jsonl") });
    spec.max_new_tokens = 24;
    let mut seen = Vec::new();
    let a = gates::run(Some(&e.model), &e.tok, &spec, &no_cancel(), &mut |p| seen.push((p.done, p.total))).unwrap();
    assert_eq!(a.rollouts, 4, "four records have a Lain turn");
    assert_eq!(a.skipped_records, 1);
    assert_eq!(seen.last(), Some(&(4, 4)));
    assert_eq!(a.model_id.as_deref(), Some(e.model.id.as_str()));
    assert!(a.samples.iter().all(|s| s.generated <= 24));
    assert_eq!(a.cap_hits, a.samples.iter().filter(|s| s.hit_cap).count());
    // greedy rollouts repeat exactly
    let b = gates::run(Some(&e.model), &e.tok, &spec, &no_cancel(), &mut |_| {}).unwrap();
    let texts = |r: &gates::GateReport| r.samples.iter().map(|s| s.reply.clone()).collect::<Vec<_>>();
    assert_eq!(texts(&a), texts(&b));
    assert_eq!((a.tag_syntax_pct, a.mood_first_pct), (b.tag_syntax_pct, b.mood_first_pct));
    // the prompt is the record up to and including its last <|lain|>
    let line = std::fs::read_to_string(fixture("rollout_records.jsonl")).unwrap().lines().nth(4).unwrap().to_string();
    let prompt = gates::prompt_of_record(&line).unwrap().unwrap();
    assert!(prompt.ends_with("<|user|>and the knights?<|end|>\n<|lain|>") && prompt.matches("<|lain|>").count() == 2);
    assert!(gates::prompt_of_record(r#"{"messages": [{"role": "narrator", "content": "x"}]}"#).is_err());
    // rendered records and cancellation
    let mut spec2 = GateSpec::new(GateSource::Records { records: vec!["<|user|>hi<|end|>\n<|lain|>".into(), "no lain turn".into()] });
    spec2.max_new_tokens = 8;
    let c = gates::run(Some(&e.model), &e.tok, &spec2, &no_cancel(), &mut |_| {}).unwrap();
    assert_eq!((c.rollouts, c.skipped_records), (1, 1));
    let stopped = gates::run(Some(&e.model), &e.tok, &spec, &AtomicBool::new(true), &mut |_| {}).unwrap();
    assert!(stopped.cancelled && stopped.rollouts == 0 && !stopped.passed);
    assert!(gates::run(None, &e.tok, &spec, &no_cancel(), &mut |_| {}).is_err(), "rollouts need a model");
    println!("{}", a.to_markdown());
}

#[test]
fn recall_gate_asks_with_and_without_the_fact() {
    let e = env();
    let mut m = tachibana::agent::Memory::new(1);
    m.set_name("Kirt");
    m.upsert(tachibana::agent::Kind::Fact, "cat", "cat is named Mika", 9, 2, tachibana::agent::FLAG_PINNED);
    let spec = RecallSpec {
        cases: vec![RecallCase { id: "cat".into(), memory: MemoryFile::from_memory(&m), question: "what is my cat called?".into(), expect_any: vec!["Mika".into()] }],
        config: ConfigSpec { reply_cap: Some(32), ..Default::default() },
        recall_min_pct: Some(0.0),
        ..Default::default()
    };
    let r = scenario::recall(&e.model, &e.tok, &spec, &no_cancel(), &mut |_| {}).unwrap();
    assert_eq!((r.cases, r.fact_missing_from_card), (1, 0));
    let c = &r.results[0];
    assert!(c.fact_in_card && c.card.contains("cat is named Mika"), "{}", c.card);
    assert!(!c.empty_card.contains("Mika") && c.empty_card.starts_with("[U:?|B:stranger"), "{}", c.empty_card);
    assert_eq!(r.recall_hits, c.with_card_hit as usize);
    assert_eq!(r.empty_card_hits, c.empty_card_hit as usize);
    assert_eq!(r.recall_pass, Some(true));
    assert!(r.empty_card_pass.is_none());
    println!("G-MEM sample on {}: recall {:.0}% with the fact in the card, {:.0}% with an empty card", r.model_id, r.recall_pct, r.empty_card_pct);
}

// ---- turn-latency budget ---------------------------------------------------------------------

#[test]
fn budget_is_deterministic_and_shows_what_reuse_buys() {
    let e = env();
    let spec = BudgetSpec { turns: 4, kv_modes: vec!["reset".into(), "prefix".into()], card_modes: vec!["verbose".into(), "off".into()], config: ConfigSpec { reply_cap: Some(32), ..Default::default() }, seed: 7, n64_tps: e.n64_tps, ..Default::default() };
    let mut last = None;
    let a = budget::run(&e.model, &e.tok, &spec, &no_cancel(), &mut |p| last = Some((p.done, p.total))).unwrap();
    let b = budget::run(&e.model, &e.tok, &spec, &no_cancel(), &mut |_| {}).unwrap();
    assert_eq!(a, b, "counts depend on the seed only");
    assert_eq!(last, Some((16, 16)));
    assert_eq!(a.rows.len(), 4);
    let row = |kv: &str, card: &str| a.rows.iter().find(|r| r.kv_mode == kv && r.card_mode == card).unwrap();

    // reset never reuses
    assert!(row("reset", "verbose").turns.iter().all(|t| t.reused == 0 && t.fed == t.prompt_tokens));
    // card off + prefix: the second turn continues the session
    let off = row("prefix", "off");
    assert!(off.turns[1].reused > 0 && off.turns[1].fed < off.turns[1].prompt_tokens / 2, "{:?}", off.turns[1]);
    assert!(off.turns.iter().all(|t| !t.card_in_prompt));
    // card on + prefix: the head changes every turn, so reuse stays near the head of the prompt
    let on = row("prefix", "verbose");
    assert!(on.turns.iter().all(|t| t.card_in_prompt));
    assert!(on.turns[1..].iter().all(|t| t.reused < 24 && t.fed > t.prompt_tokens / 2), "{:?}", on.turns);
    assert!(on.late_fed > off.late_fed * 2.0, "card on re-primes: {} vs {}", on.late_fed, off.late_fed);

    // estimates follow from the counts
    for r in &a.rows {
        for t in &r.turns {
            assert_eq!(t.reused + t.fed, t.prompt_tokens);
            assert_eq!(t.n64_kv_bytes, tachibana::chat::n64_kv_bytes(&e.model.cfg, t.ctx_used));
            if let Some(tps) = e.n64_tps {
                assert!((t.n64_ttft_s.unwrap() - t.fed as f64 / tps).abs() < 1e-3);
                assert!((t.n64_reply_s.unwrap() - t.generated as f64 / tps).abs() < 1e-3);
            }
        }
    }
    assert_eq!(a.n64_kv_bytes_at_cap, tachibana::chat::n64_kv_bytes(&e.model.cfg, a.ctx_cap));
    // a different seed changes the replies, so the counts move
    let c = budget::run(&e.model, &e.tok, &BudgetSpec { seed: 8, ..spec.clone() }, &no_cancel(), &mut |_| {}).unwrap();
    assert_eq!(c.rows.len(), 4);
    assert!(budget::run(&e.model, &e.tok, &BudgetSpec { kv_modes: vec!["warp".into()], ..spec.clone() }, &no_cancel(), &mut |_| {}).is_err());
    let stopped = budget::run(&e.model, &e.tok, &spec, &AtomicBool::new(true), &mut |_| {}).unwrap();
    assert!(stopped.cancelled && stopped.rows.is_empty());
    // JSON round trip of the spec and the report
    let spec2: BudgetSpec = serde_json::from_str(&serde_json::to_string(&spec).unwrap()).unwrap();
    assert_eq!(spec2, spec);
    let back: budget::BudgetReport = serde_json::from_str(&a.to_json()).unwrap();
    assert_eq!(back, a);
    println!("{}", a.to_markdown());
}

/// Not a check: prints the budget table for a model over a conversation long enough to fill
/// the context (`LAIN_BUDGET_MODEL` picks the model ID, `LAIN_BUDGET_TURNS` the length).
///   cargo test --test chat_lab -- --ignored --nocapture budget_sample
#[test]
#[ignore]
fn budget_sample() {
    let root = resolve_root(None).expect("models root");
    let tok = Tokenizer::load(&root.join("tokenizers/lain16k.tok")).unwrap();
    let entries = scan(&root, Some(tok.vocab_size())).unwrap();
    let want = std::env::var("LAIN_BUDGET_MODEL").ok();
    let e = entries.iter().find(|e| e.runnable() && want.as_ref().map(|w| &e.id == w).unwrap_or(true)).expect("model");
    let model = Arc::new(Model::load(&e.dir).unwrap());
    let turns = std::env::var("LAIN_BUDGET_TURNS").ok().and_then(|t| t.parse().ok()).unwrap_or(20);
    let spec = BudgetSpec { turns, config: ConfigSpec { reply_cap: Some(64), ..Default::default() }, seed: 11, n64_tps: e.n64_tps, ..Default::default() };
    let r = budget::run(&model, &tok, &spec, &no_cancel(), &mut |_| {}).unwrap();
    println!("{}", r.to_markdown());
}

/// Every row of the "where the two views disagree" table in docs/chat-lab.md.
#[test]
fn documented_validator_vs_cartridge_differences_hold() {
    let view = |reply: &str| {
        let a = gates::assess_reply(0, 0, reply, None, false, false);
        (a.tag_errors.join(","), a.cartridge.tags_parsed, a.cartridge.leaked.len(), a.cartridge.visible)
    };
    let mem_after = |reply: &str| {
        let mut m = tachibana::agent::Memory::new(1);
        m.process_model_output(reply.as_bytes(), 4096);
        m
    };
    // no kind: the validator objects, the cartridge stores a note
    assert_eq!(view("<mem:cat=Mika>"), ("mem_missing_kind".into(), 1, 0, String::new()));
    let m = mem_after("<mem:cat=Mika>");
    assert_eq!((m.entries[0].kind.name(), m.entries[0].key.as_str(), m.entries[0].text.as_str()), ("note", "cat", "Mika"));
    // empty key: stored under the fallback key "note"
    for reply in ["<mem:fact:=v>", "<mem:note:!!!=v>"] {
        assert_eq!(view(reply).0, "mem_empty_key");
        assert_eq!(mem_after(reply).entries[0].key, "note", "{reply}");
    }
    // rel: unknown axis and non-integer delta are consumed with no effect; an empty one prints
    for reply in ["<rel:love=+3>", "<rel:aff=lots>"] {
        let (errs, tags, leaked, _) = view(reply);
        assert!(errs == "rel_bad_axis" || errs == "rel_bad_delta", "{errs}");
        assert_eq!((tags, leaked), (1, 0), "{reply}");
        assert_eq!(mem_after(reply).affinity, 0);
    }
    assert_eq!(view("<rel:>"), ("rel_empty".into(), 0, 1, "<rel:>".into()));
    // out-of-range delta: an error for the validator, clamped by the cartridge
    assert_eq!(view("<rel:aff=+500>").0, "rel_delta_range");
    assert_eq!(mem_after("<rel:aff=+500>").affinity, 100);
    // over-long episode: refused there, cut to at most 41 characters here
    let long_ep = "<ep:this summary is far too long to fit in a forty one character slot>";
    assert_eq!(view(long_ep).0, "ep_too_long");
    let stored = mem_after(long_ep).episode(0).unwrap().summary.clone();
    assert!(stored.len() <= 41 && long_ep.contains(&stored) && stored.starts_with("this summary is far too long"), "{stored:?}");
    // case: a warning there, accepted here
    let a = gates::assess_reply(0, 0, "<MOOD:BLUSH>hi", None, false, false);
    assert!(a.tag_errors.is_empty() && a.tag_warnings == vec!["mood_case"] && a.cartridge.tags_parsed == 1);
    // prose with a "<letter": an unclosed tag for the validator, plain text on the cartridge
    assert_eq!(view("if a<b then stop"), ("unclosed_tag".into(), 0, 1, "if a<b then stop".into()));
}
