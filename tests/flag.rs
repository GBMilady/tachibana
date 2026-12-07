//! Flag records, the ledger and the training exports (`tachibana::flag`), against a real
//! model from the models root.
//!
//! The models root is `$LAIN_MODELS_ROOT`, else the crate's `library/`; without one (or without
//! a tokenizer and a model in it) every test here that needs it prints a `SKIP(models-root)`
//! line and passes without running, or fails under `TACHIBANA_REQUIRE_ROOT=1`. Everything
//! is written under the system temp dir.

mod common;

use tachibana::chat::session::{SessionFile, TokenFile};
use tachibana::chat::{self, ChatConfig, ChatEvent, Conversation, KvMode, RunParams, StopMode};
use tachibana::flag::export::{self, ExportSpec};
use tachibana::flag::{self, ArenaFlagRequest, ChatFlagRequest, FlagRecord, GenerationFlagRequest, GenerationInput, GenerationRecord, Label, Ledger, ListFilter, ModelRef, Scope, TurnRecord, Verdict};
use tachibana::model::{Model, QuantMode};
use tachibana::registry::resolve_root;
use tachibana::sample::{SampleParams, TokenStat};
use tachibana::tok::Tokenizer;
use std::path::{Path, PathBuf};
use std::sync::atomic::AtomicBool;
use std::sync::{Arc, OnceLock};

struct Env {
    tok: Tokenizer,
    tok_path: PathBuf,
    model: Arc<Model>,
    model_dir: PathBuf,
}

/// The real models root, as `tests/chat.rs` resolves it; `Err` names what it lacks (the
/// tokenizer or a model), and the test is skipped: see `tests/common/mod.rs`.
fn env() -> Result<&'static Env, &'static str> {
    static ENV: OnceLock<Result<Env, String>> = OnceLock::new();
    ENV.get_or_init(|| {
        let root = resolve_root(None).map_err(|e| format!("no models root: {e:#}"))?;
        let tok_path = root.join("tokenizers/lain16k.tok");
        let tok = Tokenizer::load(&tok_path).map_err(|e| format!("no tokenizer: {e:#}"))?;
        let models = root.join("models");
        let mut dirs: Vec<_> = std::fs::read_dir(&models).map_err(|e| format!("no models directory at {}: {e}", models.display()))?.flatten().map(|e| e.path()).filter(|p| p.join("model.safetensors").is_file()).collect();
        dirs.sort();
        let model_dir = dirs.first().ok_or_else(|| format!("no model under {}", models.display()))?.clone();
        let model = Arc::new(Model::load(&model_dir).map_err(|e| format!("the model at {} does not load: {e:#}", model_dir.display()))?);
        Ok(Env { tok, tok_path, model, model_dir })
    })
    .as_ref()
    .map_err(|e| e.as_str())
}

macro_rules! env_or_skip {
    () => {
        match env() {
            Ok(e) => e,
            Err(missing) => {
                common::skip_root(missing);
                return;
            }
        }
    };
}

fn tmp(name: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("lain-eval-flag-{}-{name}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

const SAMPLE: SampleParams = SampleParams { temperature: 0.8, top_p: 0.9 };

/// A small context, so a conversation of a dozen turns has turns dropped from the prompt.
fn cfg(e: &Env) -> ChatConfig {
    let mut c = ChatConfig::for_model(&e.model.cfg);
    c.kv_mode = KvMode::Prefix;
    c.ctx_cap = 192;
    c.reply_cap = 32;
    c.system = "You are Lain.".into();
    c
}

fn user_msg(i: usize) -> String {
    format!("uniq{i:02}q is the topic")
}

fn generate(e: &Env, conv: &mut Conversation, kv: &mut Option<chat::KvState>, seed: u64, msg: &str) {
    chat::headless_turn(conv, kv, &e.tok, &e.model, QuantMode::N64, None, SAMPLE, seed, msg).unwrap();
}

/// Eight scripted turns (the first writes memory through tags), then two generated ones.
fn long_chat(e: &Env) -> Conversation {
    let mut conv = Conversation::new(cfg(e));
    conv.scripted_turn(&e.tok, &user_msg(0), "<mood:blush>h-hi…<mem:name=Kirt><mem:like:n64=likes N64><rel:aff=+5>").unwrap();
    for i in 1..8 {
        conv.scripted_turn(&e.tok, &user_msg(i), &format!("<mood:idle>reply {i}, with a few more words in it.")).unwrap();
    }
    let mut kv = None;
    generate(e, &mut conv, &mut kv, 11, &user_msg(8));
    generate(e, &mut conv, &mut kv, 12, &user_msg(9));
    conv
}

fn req(scope: Scope, label: Label) -> ChatFlagRequest {
    ChatFlagRequest { scope, turn: None, verdict: Verdict::new(label), source: "cli".into(), model: None }
}

fn indices(r: &FlagRecord) -> Vec<usize> {
    r.turns.iter().map(|t| t.index).collect()
}

/// What `train_lain.py` `render_jsonl_record` does with a row, written from its source and
/// not from the exporter.
fn render_like_training(row: &serde_json::Value) -> String {
    if let Some(t) = row.get("text").and_then(|t| t.as_str()) {
        return t.to_string();
    }
    let role = |r: &str| match r.to_lowercase().as_str() {
        "system" | "sys" => Some("<|sys|>"),
        "user" => Some("<|user|>"),
        "lain" | "assistant" => Some("<|lain|>"),
        _ => None,
    };
    let parts: Vec<String> = row["messages"]
        .as_array()
        .expect("text or messages")
        .iter()
        .filter_map(|m| role(m["role"].as_str().unwrap_or("")).map(|tag| format!("{tag}{}<|end|>", m["content"].as_str().unwrap())))
        .collect();
    parts.join("\n")
}

fn read_jsonl(path: &Path) -> Vec<serde_json::Value> {
    std::fs::read_to_string(path).unwrap().lines().filter(|l| !l.trim().is_empty()).map(|l| serde_json::from_str(l).unwrap()).collect()
}

#[test]
fn each_scope_holds_exactly_its_turns() {
    let e = env_or_skip!();
    let conv = long_chat(e);
    assert_eq!(conv.turns.len(), 10);

    // what was in the model's context for the latest prompt, read off the prompt itself
    let fed = e.tok.decode(&conv.turns[9].capture.prompt_ids);
    let in_prompt: Vec<usize> = (0..10).filter(|&i| fed.contains(&user_msg(i))).collect();
    assert!(in_prompt.len() < 10 && in_prompt.len() >= 2, "the small context must drop some turns and keep some: {in_prompt:?}");
    assert!(!in_prompt.contains(&0) && in_prompt.contains(&9));

    // reply: the last reply, or any turn by index
    let r = flag::flag_chat(&conv, &e.tok, &req(Scope::Reply, Label::Good)).unwrap();
    assert_eq!((r.schema.as_str(), r.kind.as_str(), r.scope), (flag::SCHEMA, "chat", Some(Scope::Reply)));
    assert_eq!(indices(&r), vec![9]);
    assert_eq!(r.target, Some(0));
    assert!(r.session.is_none());
    let r0 = flag::flag_chat(&conv, &e.tok, &ChatFlagRequest { turn: Some(0), ..req(Scope::Reply, Label::Bad) }).unwrap();
    assert_eq!(indices(&r0), vec![0]);
    assert!(r0.turns[0].scripted && !r0.turns[0].in_context && r0.turns[0].user == user_msg(0));
    assert!(flag::flag_chat(&conv, &e.tok, &ChatFlagRequest { turn: Some(10), ..req(Scope::Reply, Label::Bad) }).is_err());

    // window: exactly the turns of the latest prompt, and the system turn as fed
    let w = flag::flag_chat(&conv, &e.tok, &req(Scope::Window, Label::Good)).unwrap();
    assert_eq!(indices(&w), in_prompt, "window = the turns in the latest prompt");
    assert!(w.turns.iter().all(|t| t.in_context));
    assert_eq!(w.target, Some(w.turns.len() - 1));
    let sys = w.system_turn.as_deref().expect("a system turn");
    assert!(sys.starts_with("You are Lain.") && sys.contains("[U:Kirt"), "{sys}");
    assert!(fed.starts_with(&format!("<|bos|><|sys|>{sys}<|end|>")), "the system turn is the one that was fed");
    assert!(w.session.is_none());

    // conversation: the whole log, dropped turns included, and a replayable session
    let c = flag::flag_chat(&conv, &e.tok, &req(Scope::Conversation, Label::Good)).unwrap();
    assert_eq!(indices(&c), (0..10).collect::<Vec<_>>());
    for t in &c.turns {
        assert_eq!(t.in_context, in_prompt.contains(&t.index), "turn {}", t.index);
    }
    assert_eq!(c.target, Some(9));
    assert_eq!(c.system_turn, w.system_turn);
    let restored = Conversation::from_session(c.session.as_ref().expect("a session")).unwrap();
    assert_eq!(restored.turns.len(), 10);

    // nothing to flag
    let empty = Conversation::new(cfg(e));
    assert!(flag::flag_chat(&empty, &e.tok, &req(Scope::Reply, Label::Good)).is_err());
}

#[test]
fn a_turn_record_carries_what_training_needs() {
    let e = env_or_skip!();
    let conv = long_chat(e);
    let dir = tmp("record");
    let model = flag::model_ref(&e.model.id, &e.model_dir, &e.tok_path);
    assert_eq!(model.weights_sha256.as_ref().map(|h| h.len()), Some(64));
    assert_eq!(model.tokenizer_sha256.as_ref().map(|h| h.len()), Some(64));
    let mut request = req(Scope::Conversation, Label::Bad);
    request.verdict.tags = vec!["off_voice".into(), " loop ".into(), "off_voice".into()];
    request.verdict.note = Some("  drifts  ".into());
    request.verdict.rating = Some(9.0);
    request.model = Some(model.clone());
    request.source = "mcp".into();
    let receipt = flag::flag_chat_to(&dir, &conv, &e.tok, &request).unwrap();
    assert_eq!(receipt.ledger, dir.join(flag::LEDGER_FILE));
    assert_eq!((receipt.records, receipt.flag.turns, receipt.flag.label), (1, 10, Label::Bad));

    // everything below is read back from the ledger
    let rec = flag::get(&dir, &receipt.flag.id).unwrap();
    assert!(rec.tool.starts_with("tachibana ") && rec.source == "mcp" && rec.created_utc.ends_with('Z'), "{} {}", rec.tool, rec.created_utc);
    assert_eq!(rec.verdict.tags, vec!["off_voice".to_string(), "loop".to_string()]);
    assert_eq!((rec.verdict.note.as_deref(), rec.verdict.rating), (Some("drifts"), Some(5.0)));
    assert_eq!(rec.model.as_ref(), Some(&model));

    for t in &rec.turns {
        // the logged prompt text re-encodes to the logged prompt tokens
        assert_eq!(e.tok.encode(&t.prompt, true, false), t.prompt_ids, "turn {}", t.index);
        assert!(t.prompt.ends_with(&format!("<|user|>{}<|end|>\n<|lain|>", t.user)), "turn {}", t.index);
        assert_eq!(t.stats.prompt_tokens, t.prompt_ids.len());
        // the card as fed is in the prompt
        assert!(!t.card.is_empty() && t.prompt.contains(&t.card), "turn {}", t.index);
        let cfg = t.config.as_ref().expect("the chat configuration");
        assert_eq!((cfg.kv_mode.as_deref(), cfg.ctx_cap, cfg.stop.as_deref()), (Some("prefix"), Some(192), Some("eos+end")));
        assert_eq!(t.stats.ctx_cap, 192);
        assert!(t.memory_before.is_some() && t.memory_after.is_some());
        assert!(t.assessment.is_some());
        let reward = t.reward.as_ref().expect("a reward");
        assert!(reward.components.contains_key("protocol") && reward.components.contains_key("mood_first"), "{:?}", reward.components);
    }
    // memory runs through the turns: after turn k = before turn k+1
    for pair in rec.turns.windows(2) {
        assert_eq!(pair[0].memory_after, pair[1].memory_before, "turn {} -> {}", pair[0].index, pair[1].index);
    }
    assert!(rec.turns[9].turns_dropped > 0 && rec.turns[9].turns_in_context + rec.turns[9].turns_dropped == 9);

    // a scripted turn: the tags' effects are the events and the memory change
    let t0 = &rec.turns[0];
    assert!(t0.scripted && t0.tokens.is_empty() && t0.run.is_none() && t0.stop.as_deref() == Some("scripted"));
    assert_eq!(t0.visible, "h-hi…");
    assert_eq!(t0.mood.as_deref(), Some("blush"));
    assert_eq!(t0.memory_before.as_ref().unwrap().user_name, "");
    assert_eq!(t0.memory_after.as_ref().unwrap().user_name, "Kirt");
    assert!(t0.events.iter().any(|ev| ev.contains("Kirt")), "{:?}", t0.events);
    assert!(t0.events.iter().any(|ev| ev.contains("episode")), "{:?}", t0.events);

    // a generated turn: tokens with statistics, run settings, seed, stop, timing
    for (i, seed) in [(8usize, 11u64), (9, 12)] {
        let t = &rec.turns[i];
        assert!(!t.scripted && !t.tokens.is_empty(), "turn {i} generated nothing");
        assert_eq!(t.stats.seed, seed);
        assert_eq!(t.stats.generated, t.tokens.len());
        let ids: Vec<u32> = t.tokens.iter().map(|x| x.id).collect();
        assert_eq!(e.tok.decode(&ids).trim_end_matches('\u{fffd}'), t.raw.trim_end_matches('\u{fffd}'), "the tokens are the reply");
        for (x, id) in t.tokens.iter().zip(&ids) {
            assert_eq!(x.piece.as_bytes(), String::from_utf8_lossy(e.tok.decode_token(None, *id)).as_bytes());
            assert!(x.logprob <= 0.0 && x.logprob.is_finite() && x.entropy >= 0.0, "{x:?}");
        }
        let sum: f64 = t.tokens.iter().map(|x| x.logprob as f64).sum();
        assert!((sum - t.stats.sum_logprob).abs() < 1e-6);
        assert!(t.tokens.iter().any(|x| x.rank > 0) || t.tokens.iter().all(|x| x.rank == 0));
        let run = t.run.as_ref().expect("run settings");
        assert_eq!(run.model_id, e.model.id);
        assert_eq!((run.quant.as_str(), run.temperature, run.top_p), ("N64-QAT", SAMPLE.temperature, SAMPLE.top_p));
        assert!(run.max_new > 0 && run.max_new <= 32);
        assert_eq!(run.top_k.is_some(), e.model.cfg.is_moe());
        // hashes the request supplied are on the turn
        assert_eq!((&run.weights_sha256, &run.tokenizer_sha256), (&model.weights_sha256, &model.tokenizer_sha256));
        let stop = t.stop.as_deref().expect("a stop reason");
        assert!(stop.starts_with("token:") || stop == "max_tokens" || stop == "context_full", "{stop}");
        assert!(t.stats.gen_seconds > 0.0 && t.stats.fed > 0);
        assert!(reward_has(t, "policy") && reward_has(t, "finished"));
    }

    // the manifest counts what the ledger holds
    let m = Ledger::open(&dir).unwrap().manifest().unwrap();
    assert_eq!((m.records, m.by_kind.get("chat"), m.by_label.get("bad"), m.by_scope.get("conversation")), (1, Some(&1), Some(&1), Some(&1)));
    let listed = flag::list(&dir, &ListFilter { label: Some(Label::Bad), tag: Some("loop".into()), ..Default::default() }).unwrap();
    assert_eq!(listed.flags.len(), 1);
    assert!(flag::list(&dir, &ListFilter { label: Some(Label::Good), ..Default::default() }).unwrap().flags.is_empty());
}

fn reward_has(t: &TurnRecord, name: &str) -> bool {
    t.reward.as_ref().map(|r| r.components.contains_key(name)).unwrap_or(false)
}

/// Runs a prompt with the given parameters on an empty KV session; the tokens that are not
/// stop tokens, and whether the run hit its token cap.
fn run(e: &Env, p: &RunParams, prompt: &[u32]) -> (Vec<TokenStat>, chat::Stop) {
    let mut kv = None;
    let mut out = Vec::new();
    let mut stop = chat::Stop::Cancelled;
    chat::run_turn(&mut kv, &e.model, p, prompt, &AtomicBool::new(false), |ev| match ev {
        ChatEvent::Token { stat, .. } => {
            if !p.stop.contains(&stat.id) {
                out.push(stat);
            }
        }
        ChatEvent::Done { stop: s, .. } => stop = s,
        _ => {}
    });
    (out, stop)
}

#[test]
fn a_logged_turn_replays_from_its_record() {
    let e = env_or_skip!();
    let conv = long_chat(e);
    let dir = tmp("replay");
    let id = flag::flag_chat_to(&dir, &conv, &e.tok, &req(Scope::Window, Label::Good)).unwrap().flag.id;
    let rec = flag::get(&dir, &id).unwrap();
    let mut replayed = 0;
    for t in &rec.turns {
        if t.scripted {
            assert!(flag::replay_params(t).is_err());
            continue;
        }
        // only what the record holds: its prompt tokens and its settings, on an empty KV
        let p = flag::replay_params(t).unwrap();
        assert_eq!((p.seed, p.ctx_cap, p.kv_mode), (t.stats.seed, 192, KvMode::Prefix));
        assert_eq!(p.stop, StopMode::EosEnd.ids());
        let (tokens, _) = run(e, &p, &t.prompt_ids);
        let got: Vec<u32> = tokens.iter().map(|s| s.id).collect();
        let logged: Vec<u32> = t.tokens.iter().map(|s| s.id).collect();
        assert_eq!(got, logged, "turn {} does not replay", t.index);
        for (a, b) in tokens.iter().zip(&t.tokens) {
            assert!((a.logprob - b.logprob).abs() < 1e-4 && a.rank == b.rank);
        }
        replayed += 1;
    }
    assert_eq!(replayed, 2, "both generated turns are in the window");

    // the configuration the TUI runs by default: `stream`, history `fit`, the model's context
    let mut c = ChatConfig::for_model(&e.model.cfg);
    c.reply_cap = 32;
    assert_eq!(c.kv_mode, KvMode::Stream);
    let mut conv = Conversation::new(c);
    let mut kv = None;
    for (seed, msg) in [(41u64, "hello there"), (42, "do you like the wired?"), (43, "why?")] {
        generate(e, &mut conv, &mut kv, seed, msg);
    }
    let rec = flag::flag_chat(&conv, &e.tok, &req(Scope::Conversation, Label::Good)).unwrap();
    let rec: FlagRecord = serde_json::from_str(&serde_json::to_string(&rec).unwrap()).unwrap();
    for t in &rec.turns {
        let p = flag::replay_params(t).unwrap();
        assert_eq!((p.kv_mode, p.ctx_cap), (KvMode::Stream, e.model.cfg.seq_len));
        let (tokens, _) = run(e, &p, &t.prompt_ids);
        assert_eq!(tokens.iter().map(|s| s.id).collect::<Vec<_>>(), t.tokens.iter().map(|s| s.id).collect::<Vec<_>>(), "stream turn {} does not replay", t.index);
    }
}

#[test]
fn a_folded_prompt_keeps_only_whole_turns_in_the_window() {
    let e = env_or_skip!();
    let mut c = ChatConfig::for_model(&e.model.cfg);
    c.kv_mode = KvMode::Stream;
    c.history = tachibana::chat::History::All;
    c.ctx_cap = 128;
    c.reply_cap = 32;
    let mut conv = Conversation::new(c);
    for i in 0..10 {
        conv.scripted_turn(&e.tok, &user_msg(i), &format!("<mood:idle>reply {i}, with a few more words in it.")).unwrap();
    }
    let last = &conv.turns[9];
    assert!(last.folded.is_some() && last.turns_in_context == 9, "the composer sent every turn and the fold cut the prompt");
    let fed = e.tok.decode(&last.capture.prompt_ids);
    let whole: Vec<usize> = (0..9).filter(|&i| fed.contains(&format!("<|user|>{}<|end|>\n<|lain|>{}<|end|>\n", conv.turns[i].user, conv.turns[i].raw))).collect();
    assert!(!whole.is_empty() && whole.len() < 9, "{whole:?}");

    let w = flag::flag_chat(&conv, &e.tok, &req(Scope::Window, Label::Good)).unwrap();
    let mut expect = whole.clone();
    expect.push(9);
    assert_eq!(indices(&w), expect, "only turns whose whole text survived the fold are in the window");
    assert_eq!(w.system_turn, None, "the fold cut the system turn");
    assert_eq!(w.turns.last().unwrap().folded.map(|f| f[1] > 0), Some(true));

    // a conversation of folded prompts: text rows, each reply in exactly one of them
    let c = flag::flag_chat(&conv, &e.tok, &req(Scope::Conversation, Label::Good)).unwrap();
    let d = export::derive(&[c.clone()], None);
    assert!(!d.sft.is_empty());
    let texts: Vec<String> = d.sft.iter().map(|r| render_like_training(&serde_json::to_value(r).unwrap())).collect();
    for i in export::cover(&c) {
        assert!(texts.contains(&format!("{}{}<|end|>", c.turns[i].prompt, c.turns[i].raw)), "no row for turn {i}");
    }
    for t in &c.turns {
        let closed = format!("<|lain|>{}<|end|>", t.raw);
        assert_eq!(texts.iter().filter(|x| x.contains(&closed)).count(), 1, "turn {}", t.index);
    }
}

#[test]
fn sessions_round_trip_with_and_without_capture() {
    let e = env_or_skip!();
    let conv = long_chat(e);
    let file = conv.to_session().unwrap();
    assert!(file.turns.iter().all(|t| t.capture.is_some()));
    let again = SessionFile::from_json(&file.to_json()).unwrap();
    assert_eq!(again, file);
    let back = Conversation::from_session(&again).unwrap();
    let mut refile = back.to_session().unwrap();
    refile.saved_utc = file.saved_utc.clone();
    assert_eq!(refile, file, "a restored conversation saves to the same file");
    // a restored conversation flags the same turns with the same content
    let a = flag::flag_chat(&conv, &e.tok, &req(Scope::Window, Label::Good)).unwrap();
    let b = flag::flag_session(&again, &e.tok, &req(Scope::Window, Label::Good)).unwrap();
    assert_eq!(a.turns, b.turns);

    // a file from before the capture existed still loads; its turns have no prompt
    let mut v: serde_json::Value = serde_json::from_str(&file.to_json()).unwrap();
    for t in v["turns"].as_array_mut().unwrap() {
        t.as_object_mut().unwrap().remove("capture");
    }
    let old = SessionFile::from_json(&v.to_string()).unwrap();
    let conv_old = Conversation::from_session(&old).unwrap();
    assert_eq!(conv_old.turns.len(), 10);
    let r = flag::flag_chat(&conv_old, &e.tok, &req(Scope::Conversation, Label::Good)).unwrap();
    assert_eq!(r.turns.len(), 10);
    assert!(r.turns.iter().all(|t| t.prompt.is_empty() && t.tokens.is_empty() && t.reward.is_none()));
    assert_eq!(r.turns[0].raw, conv.turns[0].raw);
    let d = export::derive(&[r], None);
    assert!(d.sft.is_empty() && d.pairs.is_empty());
    assert_eq!(d.skipped.get("turn_without_prompt"), Some(&10));
}

#[test]
fn corrections_and_regenerates_become_simpo_pairs() {
    let e = env_or_skip!();
    let dir = tmp("pairs");
    let mut conv = Conversation::new(cfg(e));
    conv.scripted_turn(&e.tok, "hello there", "<mood:idle>hello.").unwrap();

    // a reply flagged bad, regenerated, and the replacement flagged good
    let mut kv = None;
    generate(e, &mut conv, &mut kv, 21, "do you like the wired?");
    let first = conv.turns[1].raw.clone();
    let bad = flag::flag_chat(&conv, &e.tok, &ChatFlagRequest { verdict: Verdict { tags: vec!["off_voice".into()], note: Some("too flat".into()), ..Verdict::new(Label::Bad) }, ..req(Scope::Reply, Label::Bad) }).unwrap();
    let user = conv.undo().unwrap();
    let mut kv = None;
    generate(e, &mut conv, &mut kv, 22, &user);
    if conv.turns[1].raw == first {
        // two seeds, one reply: replace it by hand so the pair has two sides
        conv.script_reply(&e.tok, "<mood:smile>the wired is where i am.").unwrap();
    }
    let second = conv.turns[1].raw.clone();
    assert_ne!(first, second);
    let good = flag::flag_chat(&conv, &e.tok, &ChatFlagRequest { verdict: Verdict { rating: Some(4.0), ..Verdict::new(Label::Good) }, ..req(Scope::Reply, Label::Good) }).unwrap();
    assert_eq!(bad.turns[0].prompt, good.turns[0].prompt, "a regenerate answers the same prompt");
    assert_eq!(flag::context_key(&bad.turns[0].prompt), flag::context_key(&good.turns[0].prompt));

    // a bad reply with the user's correction
    conv.scripted_turn(&e.tok, "what is your name?", "<mood:idle>I am an AI language model.").unwrap();
    let fixed = flag::flag_chat(&conv, &e.tok, &ChatFlagRequest { verdict: Verdict { corrected_reply: Some("<mood:idle>lain. ...just lain.<|end|>".into()), ..Verdict::new(Label::Bad) }, ..req(Scope::Reply, Label::Bad) }).unwrap();
    // a "correction" that repeats the reply says nothing
    let same = flag::flag_chat(&conv, &e.tok, &ChatFlagRequest { verdict: Verdict { corrected_reply: Some(" <mood:idle>I am an AI language model. ".into()), ..Verdict::new(Label::Bad) }, ..req(Scope::Reply, Label::Bad) }).unwrap();

    let ledger = Ledger::open(&dir).unwrap();
    for r in [&bad, &good, &fixed, &same] {
        ledger.append(r).unwrap();
    }
    // the same record twice, and the same judgement made twice: neither doubles a row
    ledger.append(&fixed).unwrap();
    let fixed_again = flag::flag_chat(&conv, &e.tok, &ChatFlagRequest { verdict: Verdict { corrected_reply: Some("<mood:idle>lain. ...just lain.".into()), ..Verdict::new(Label::Bad) }, ..req(Scope::Reply, Label::Bad) }).unwrap();
    ledger.append(&fixed_again).unwrap();
    assert_eq!(ledger.load().unwrap().records.len(), 6);

    let out = tmp("pairs-out");
    let report = export::export(&ExportSpec { ledger_dir: dir.clone(), out_dir: out.clone(), reward_temperature: None }).unwrap();
    assert_eq!(report.records, 5, "the record appended twice counts once");
    assert_eq!((report.pairs, report.rejected, report.weighted, report.sft, report.sessions), (2, 2, 2, 0, 0), "{report:?}");
    // a flag on one reply is no judgement of the history in its prompt: weighted row, no plain row
    assert_eq!(report.skipped.get("sft_single_reply"), Some(&3), "{:?}", report.skipped);
    assert_eq!(report.skipped.get("pair_chosen_equals_rejected"), Some(&1), "{:?}", report.skipped);
    assert_eq!(report.skipped.get("pair_duplicate"), Some(&1), "{:?}", report.skipped);
    assert_eq!(report.skipped.get("rejected_already_corrected"), Some(&2), "{:?}", report.skipped);

    let pairs = read_jsonl(&out.join("pairs.simpo.jsonl"));
    assert_eq!(pairs.len(), 2);
    let by_source = |s: &str| pairs.iter().find(|p| p["source"] == s).unwrap_or_else(|| panic!("no {s} pair")).clone();
    let c = by_source("correction");
    assert_eq!(c["prompt"].as_str().unwrap(), fixed.turns[0].prompt);
    assert_eq!(c["chosen"], "<mood:idle>lain. ...just lain.<|end|>");
    assert_eq!(c["rejected"], "<mood:idle>I am an AI language model.<|end|>");
    assert_eq!(c["chosen_policy"], "user");
    let g = by_source("regenerate");
    assert_eq!(g["prompt"].as_str().unwrap(), good.turns[0].prompt);
    assert_eq!(g["chosen"].as_str().unwrap(), format!("{second}<|end|>"));
    assert_eq!(g["rejected"].as_str().unwrap(), format!("{first}<|end|>"));
    assert_eq!((g["chosen_flag"].as_str(), g["rejected_flag"].as_str()), (Some(good.id.as_str()), Some(bad.id.as_str())));
    // as `load_simpo_pairs` reads a pair: the prompt is the logged prompt, both sides add tokens
    for p in &pairs {
        let p_ids = e.tok.encode(p["prompt"].as_str().unwrap(), true, false);
        let logged = if p["source"] == "correction" { &fixed.turns[0].prompt_ids } else { &good.turns[0].prompt_ids };
        assert_eq!(&p_ids, logged);
        for side in ["chosen", "rejected"] {
            let ids = e.tok.encode(p[side].as_str().unwrap(), false, true);
            assert!(ids.len() >= 2 && ids[ids.len() - 2] == tachibana::tok::END, "{side} ends in <|end|><|eos|>");
        }
    }

    // rejected replies for teacher rewrite: bad and not corrected, with a critique
    let rejected = read_jsonl(&out.join("rejected.jsonl"));
    let r = rejected.iter().find(|r| r["flag_id"] == bad.id.as_str()).expect("the uncorrected bad reply");
    assert_eq!((r["prompt"].as_str().unwrap(), r["rejected"].as_str().unwrap()), (bad.turns[0].prompt.as_str(), first.as_str()));
    let critique: Vec<&str> = r["critique"].as_array().unwrap().iter().map(|c| c.as_str().unwrap()).collect();
    assert_eq!(critique[0], "flagged bad by a reviewer (reply): off_voice");
    assert_eq!(critique[1], "reviewer note: too flat");
    assert_eq!(&critique[2..], &bad.turns[0].reward.as_ref().unwrap().critique.iter().map(String::as_str).collect::<Vec<_>>()[..]);
    assert!(r["reward"].is_number() && r["policy"] == e.model.id.as_str());

    // weighted SFT: the endorsed reply at rating / 5, the correction at 1
    let weighted = read_jsonl(&out.join("weighted.sft.jsonl"));
    let wg = weighted.iter().find(|w| w["label"] == "good").unwrap();
    assert_eq!(wg["text"].as_str().unwrap(), format!("{}{second}<|end|>", good.turns[0].prompt));
    assert_eq!(wg["weight"].as_f64(), Some(0.8));
    let wc = weighted.iter().find(|w| w["label"] == "corrected").unwrap();
    assert_eq!(wc["text"].as_str().unwrap(), format!("{}<mood:idle>lain. ...just lain.<|end|>", fixed.turns[0].prompt));
    assert_eq!(wc["weight"].as_f64(), Some(1.0));

    assert!(read_jsonl(&out.join("sft.jsonl")).is_empty());
    // the weighted rows are what `build_sft_examples` reads: `text` as is
    assert_eq!(render_like_training(wg), wg["text"].as_str().unwrap());

    // the same ledger exports the same bytes; so does the same set of records in another order
    let out2 = tmp("pairs-out2");
    export::export(&ExportSpec { ledger_dir: dir.clone(), out_dir: out2.clone(), reward_temperature: None }).unwrap();
    let dir3 = tmp("pairs-shuffled");
    let shuffled = Ledger::open(&dir3).unwrap();
    for r in [&fixed_again, &same, &good, &fixed, &bad] {
        shuffled.append(r).unwrap();
    }
    let out3 = tmp("pairs-out3");
    export::export(&ExportSpec { ledger_dir: dir3, out_dir: out3.clone(), reward_temperature: None }).unwrap();
    for name in ["pairs.simpo.jsonl", "rejected.jsonl", "weighted.sft.jsonl", "sft.jsonl"] {
        let a = std::fs::read(out.join(name)).unwrap();
        assert!(!a.is_empty() || name == "sft.jsonl", "{name}");
        assert_eq!(a, std::fs::read(out2.join(name)).unwrap(), "{name}: a second export differs");
        assert_eq!(a, std::fs::read(out3.join(name)).unwrap(), "{name}: the order of the ledger changed the export");
    }

    // a reward temperature scales the endorsed reply; the best one keeps its weight
    let d = export::derive(&[good.clone()], Some(1.0));
    assert_eq!(d.weighted[0].weight, 0.8);
}

#[test]
fn conversations_and_windows_export_as_fed_rows_and_a_session() {
    let e = env_or_skip!();
    let conv = long_chat(e);
    let dir = tmp("conv");
    let c = flag::flag_chat(&conv, &e.tok, &req(Scope::Conversation, Label::Good)).unwrap();
    let w = flag::flag_chat(&conv, &e.tok, &req(Scope::Window, Label::Good)).unwrap();
    let ledger = Ledger::open(&dir).unwrap();
    ledger.append(&c).unwrap();
    ledger.append(&w).unwrap();
    let out = tmp("conv-out");
    let report = export::export(&export::spec_for(&dir, &out)).unwrap();

    // every row is a prompt that was fed plus its reply, and fits the context
    let cover = export::cover(&c);
    assert!(cover.len() >= 2 && *cover.last().unwrap() == 9, "{cover:?}");
    let sft = read_jsonl(&out.join("sft.jsonl"));
    assert_eq!(report.sft, cover.len(), "the window row is the conversation's last row: {:?}", report.skipped);
    assert_eq!(report.skipped.get("sft_duplicate"), Some(&1));
    let texts: Vec<String> = sft.iter().map(render_like_training).collect();
    for &i in &cover {
        let t = &c.turns[i];
        let expect = format!("{}{}<|end|>", t.prompt, t.raw);
        assert!(texts.contains(&expect), "no row for turn {i}");
        assert!(e.tok.encode(&expect, true, true).len() <= 192 + 1, "the row of turn {i} is longer than the context");
        assert!(expect.starts_with(&format!("<|sys|>You are Lain. {}<|end|>", t.card)), "the card as fed at turn {i}");
    }
    // whole turns export as messages, the system turn (text and card as fed) first
    for row in &sft {
        let msgs = row["messages"].as_array().expect("messages");
        assert_eq!(msgs[0]["role"], "system");
        assert!(msgs[0]["content"].as_str().unwrap().starts_with("You are Lain. [U:"), "{}", msgs[0]["content"]);
        assert_eq!(msgs.last().unwrap()["role"], "lain");
        assert!(row.get("text").is_none());
    }
    // every reply of the log is in exactly one row
    for t in &c.turns {
        let closed = format!("<|lain|>{}<|end|>", t.raw);
        assert_eq!(texts.iter().filter(|x| x.contains(&closed)).count(), 1, "turn {} is in {} rows", t.index, texts.iter().filter(|x| x.contains(&closed)).count());
    }
    assert_eq!(report.weighted, cover.len());
    assert_eq!(report.pairs + report.rejected, 0);

    // the session of the flagged conversation replays
    assert_eq!(report.sessions, 1);
    let session = SessionFile::load(&out.join("sessions").join(format!("{}.json", c.id))).unwrap();
    let mut restored = Conversation::from_session(&session).unwrap();
    let mut original = Conversation::from_session(c.session.as_ref().unwrap()).unwrap();
    let a = restored.begin_user_turn(&e.tok, "and then?").unwrap();
    let b = original.begin_user_turn(&e.tok, "and then?").unwrap();
    assert_eq!(a.tokens, b.tokens);

    // a window flagged bad rejects each of its replies, with the scope in the critique
    let bad = flag::flag_chat(&conv, &e.tok, &req(Scope::Window, Label::Bad)).unwrap();
    let d = export::derive(&[bad.clone()], None);
    assert_eq!(d.rejected.len(), bad.turns.len());
    assert!(d.rejected.iter().all(|r| r.critique[0] == "flagged bad by a reviewer (window)"));
    assert!(d.sft.is_empty() && d.weighted.is_empty());
    assert_eq!(d.skipped.get("sft_bad_without_correction"), Some(&1));
}

fn gen_record(e: &Env, prompt: &str, seed: u64) -> GenerationRecord {
    let prompt_ids = e.tok.encode(prompt, true, false);
    let stop_ids = StopMode::EosEnd.ids();
    let p = RunParams { quant: QuantMode::N64, top_k: None, kv_mode: KvMode::Reset, ctx_cap: e.model.cfg.seq_len, max_new: 24, stop: stop_ids.clone(), sample: SAMPLE, seed };
    let (tokens, stop) = run(e, &p, &prompt_ids);
    flag::generation_record(
        &e.tok,
        &GenerationInput {
            model: ModelRef { id: e.model.id.clone(), ..Default::default() },
            adapter: None,
            quant: QuantMode::N64.label(),
            top_k: None,
            temperature: SAMPLE.temperature,
            top_p: SAMPLE.top_p,
            max_new: 24,
            seed,
            prompt_ids: &prompt_ids,
            tokens: &tokens,
            stop_ids: &stop_ids,
            stop: Some(chat::session::stop_label(stop)),
            tok_per_s: 10.0,
        },
    )
}

#[test]
fn generations_and_arena_picks() {
    let e = env_or_skip!();
    let dir = tmp("gen");
    let prompt = "<|user|>who are you?<|end|>\n<|lain|>";
    let slots: Vec<GenerationRecord> = [31u64, 32, 33].iter().map(|&s| gen_record(e, prompt, s)).collect();
    for g in &slots {
        assert_eq!(g.prompt, prompt);
        assert_eq!(e.tok.encode(&g.prompt, true, false), g.prompt_ids);
        assert_eq!(g.tokens.len(), g.tokens.iter().filter(|t| t.logprob <= 0.0).count());
        let ids: Vec<u32> = g.tokens.iter().map(|t| t.id).collect();
        assert_eq!(e.tok.decode(&ids).trim_end_matches('\u{fffd}'), g.output.trim_end_matches('\u{fffd}'));
        assert!(!g.tokens.is_empty() && g.stop.is_some());
    }

    // a one-off generation, flagged good and bad
    let good = flag::flag_generation_to(&dir, &GenerationFlagRequest { generation: slots[0].clone(), verdict: Verdict::new(Label::Good), source: "tui".into() }).unwrap();
    assert_eq!((good.flag.kind.as_str(), good.flag.label, good.records), ("generation", Label::Good, 1));
    let rec = flag::get(&dir, &good.flag.id).unwrap();
    let g = rec.generation.as_ref().unwrap();
    assert!(g.assessment.is_some() && g.reward.is_some(), "the automatic assessments are filled in");
    assert_eq!((g.seed, g.max_new, g.quant.as_str()), (31, 24, "N64-QAT"));
    let plain = gen_record(e, "Once upon a time", 34);
    flag::flag_generation_to(&dir, &GenerationFlagRequest { generation: plain, verdict: Verdict::new(Label::Good), source: "tui".into() }).unwrap();

    // an arena pick: the winner against each other slot
    assert!(flag::flag_arena(&ArenaFlagRequest { slots: slots[..1].to_vec(), winner: 0, tags: vec![], note: None, source: "tui".into() }).is_err());
    assert!(flag::flag_arena(&ArenaFlagRequest { slots: slots.clone(), winner: 3, tags: vec![], note: None, source: "tui".into() }).is_err());
    let pick = flag::flag_arena_to(&dir, &ArenaFlagRequest { slots: slots.clone(), winner: 1, tags: vec!["voice".into()], note: None, source: "tui".into() }).unwrap();
    let rec = flag::get(&dir, &pick.flag.id).unwrap();
    let a = rec.arena.as_ref().unwrap();
    assert_eq!(a.winner, 1);
    assert_eq!(a.preferences.iter().map(|p| (p.chosen, p.rejected)).collect::<Vec<_>>(), vec![(1, 0), (1, 2)]);
    assert!(a.slots.iter().all(|s| s.reward.is_some() && !s.tokens.is_empty()));

    let out = tmp("gen-out");
    let report = export::export(&export::spec_for(&dir, &out)).unwrap();
    let pairs = read_jsonl(&out.join("pairs.simpo.jsonl"));
    let distinct_losers = [0usize, 2].iter().filter(|&&i| slots[i].output != slots[1].output).map(|&i| slots[i].output.clone()).collect::<std::collections::BTreeSet<_>>().len();
    assert_eq!(pairs.len(), distinct_losers, "one pair per loser that differs from the winner");
    for p in &pairs {
        assert_eq!((p["source"].as_str(), p["prompt"].as_str()), (Some("arena"), Some(prompt)));
        assert_eq!(p["chosen"].as_str().unwrap(), format!("{}<|end|>", slots[1].output));
        assert_ne!(p["chosen"], p["rejected"]);
    }
    // a good generation in a Lain turn is a weighted SFT row; plain text is not (training
    // gives weight only inside a Lain turn and would drop it)
    assert_eq!((report.sft, report.weighted), (0, 1));
    assert_eq!(report.skipped.get("sft_not_a_lain_turn"), Some(&1), "{:?}", report.skipped);
    assert_eq!(report.skipped.get("sft_single_reply"), Some(&1), "{:?}", report.skipped);
    let weighted = read_jsonl(&out.join("weighted.sft.jsonl"));
    assert_eq!(render_like_training(&weighted[0]), format!("{prompt}{}<|end|>", slots[0].output));
    assert_eq!(weighted[0]["weight"].as_f64(), Some(1.0));
}

#[test]
fn a_ledger_with_a_torn_last_line_still_loads() {
    let e = env_or_skip!();
    let dir = tmp("torn");
    let mut conv = Conversation::new(cfg(e));
    conv.scripted_turn(&e.tok, "hello", "<mood:blush>h-hi…").unwrap();
    let a = flag::flag_chat(&conv, &e.tok, &req(Scope::Reply, Label::Good)).unwrap();
    let b = flag::flag_chat(&conv, &e.tok, &req(Scope::Conversation, Label::Bad)).unwrap();
    let ledger = Ledger::open(&dir).unwrap();
    ledger.append(&a).unwrap();
    ledger.append(&b).unwrap();

    // an interrupted write: half a record, cut inside the three bytes of "…"
    let line = serde_json::to_vec(&a).unwrap();
    let cut = line.windows(3).position(|w| w == "…".as_bytes()).expect("the record holds a multi-byte character") + 1;
    let mut raw = std::fs::read(ledger.path()).unwrap();
    let whole = raw.len();
    raw.extend_from_slice(&line[..cut]);
    std::fs::write(ledger.path(), &raw).unwrap();
    assert!(String::from_utf8(raw).is_err(), "the torn file is not valid UTF-8");

    let loaded = ledger.load().unwrap();
    assert_eq!((loaded.records.len(), loaded.skipped), (2, 1));
    assert_eq!(loaded.records, vec![a.clone(), b.clone()]);
    let listed = flag::list(&dir, &ListFilter::default()).unwrap();
    assert_eq!((listed.records, listed.skipped_lines, listed.flags.len()), (2, 1, 2));
    let out = tmp("torn-out");
    let report = export::export(&export::spec_for(&dir, &out)).unwrap();
    assert_eq!((report.records, report.skipped_lines), (2, 1));

    // the next append cuts the torn tail off first
    ledger.append(&a).unwrap();
    let loaded = ledger.load().unwrap();
    assert_eq!((loaded.records.len(), loaded.skipped), (3, 0));
    assert_eq!(std::fs::read(ledger.path()).unwrap().len(), whole + line.len() + 1);
    assert_eq!(ledger.manifest().unwrap().records, 3);

    // requests are plain JSON: the verdict's fields sit beside the scope
    let request: ChatFlagRequest = serde_json::from_str(r#"{"scope":"window","label":"bad","tags":["loop"],"note":"n","rating":2,"corrected_reply":"<mood:idle>ok.","source":"mcp"}"#).unwrap();
    assert_eq!((request.scope, request.verdict.label, request.turn, request.source.as_str()), (Scope::Window, Label::Bad, None, "mcp"));
    assert_eq!((request.verdict.tags.len(), request.verdict.rating, request.verdict.corrected_reply.as_deref()), (1, Some(2.0), Some("<mood:idle>ok.")));
    let minimal: ChatFlagRequest = serde_json::from_str(r#"{"scope":"reply","turn":0,"label":"good"}"#).unwrap();
    assert_eq!((minimal.turn, minimal.verdict.label, minimal.source.as_str()), (Some(0), Label::Good, ""));
    let r = flag::flag_chat(&conv, &e.tok, &minimal).unwrap();
    assert_eq!(serde_json::from_str::<FlagRecord>(&serde_json::to_string(&r).unwrap()).unwrap(), r);
    // a bad generation with an empty prompt is not a rejected row (the rewrite loader refuses it)
    let empty = GenerationRecord { prompt: String::new(), output: "x".into(), ..Default::default() };
    let g = flag::flag_generation(&GenerationFlagRequest { generation: empty, verdict: Verdict::new(Label::Bad), source: "cli".into() });
    let d = export::derive(&[g], None);
    assert!(d.rejected.is_empty());
    assert_eq!(d.skipped.get("rejected_empty_prompt"), Some(&1));

    // token statistics survive the file exactly
    let t: TokenFile = serde_json::from_str(&serde_json::to_string(&TokenFile { id: 7, piece: "…".into(), logprob: -0.123_456_79, entropy: 1.5, rank: 3 }).unwrap()).unwrap();
    assert_eq!((t.id, t.logprob, t.entropy, t.rank), (7, -0.123_456_79, 1.5, 3));
}

// ---- adapter provenance: ledgers on disk --------------------------------------------------------
//
// These need no model: they read the two ledgers under `tests/fixtures/flag`, both made
// through the ops on the hermetic `tests/fixtures/root_tiny` root.
//   * `pre-adapter`: written (and exported) by the build before flag records carried an
//     adapter: chat flags of every scope, a correction, a regenerate, generations, an arena.
//   * `adapter`: the same kinds of flags on text generated under the `tiny__tiny-l1`
//     adapters (FP32 and INT8 images, two intensities) and on the base model, written and
//     exported by the build that added the field.

fn fixture(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/flag").join(name)
}

/// The fixture's ledger copied under the temp dir (nothing is written beside a fixture),
/// and an empty directory to export into.
fn fixture_ledger(name: &str) -> (PathBuf, PathBuf) {
    let dir = tmp(&format!("fixture-{name}"));
    std::fs::copy(fixture(name).join("flags.jsonl"), dir.join("flags.jsonl")).unwrap();
    (dir.clone(), dir.join("export"))
}

const EXPORT_FILES: [&str; 4] = ["pairs.simpo.jsonl", "rejected.jsonl", "weighted.sft.jsonl", "sft.jsonl"];

/// Every key that names an adapter, anywhere in a value.
fn adapter_keys(v: &serde_json::Value) -> usize {
    match v {
        serde_json::Value::Object(o) => o.iter().map(|(k, x)| usize::from(k == "adapter" || k.ends_with("_adapter") || k.ends_with("_adapters") || k == "adapter_rows") + adapter_keys(x)).sum(),
        serde_json::Value::Array(a) => a.iter().map(adapter_keys).sum(),
        _ => 0,
    }
}

/// The export of a fixture ledger is, byte for byte, the export stored beside it.
fn assert_exports_as_stored(name: &str, ledger: &Path, out: &Path) -> export::ExportReport {
    let report = export::export(&export::spec_for(ledger, out)).unwrap();
    for file in EXPORT_FILES {
        assert!(std::fs::read(out.join(file)).unwrap() == std::fs::read(fixture(name).join("export").join(file)).unwrap(), "{name}: {file} is not the stored export");
    }
    let stored: Vec<PathBuf> = std::fs::read_dir(fixture(name).join("export/sessions")).unwrap().flatten().map(|e| e.path()).collect();
    assert_eq!(report.sessions, stored.len());
    for s in stored {
        assert!(std::fs::read(&s).unwrap() == std::fs::read(out.join("sessions").join(s.file_name().unwrap())).unwrap(), "{name}: {} is not the stored session", s.display());
    }
    report
}

#[test]
fn a_ledger_written_before_records_carried_an_adapter_loads_and_exports_as_it_did() {
    let (dir, out) = fixture_ledger("pre-adapter");
    let raw = std::fs::read_to_string(dir.join("flags.jsonl")).unwrap();
    let loaded = Ledger::open(&dir).unwrap().load().unwrap();
    assert_eq!((loaded.records.len(), loaded.skipped), (10, 0), "every old line is a record");
    let kinds: Vec<(&str, Option<Scope>)> = loaded.records.iter().map(|r| (r.kind.as_str(), r.scope)).collect();
    for want in [("chat", Some(Scope::Reply)), ("chat", Some(Scope::Window)), ("chat", Some(Scope::Conversation)), ("generation", None), ("arena", None)] {
        assert!(kinds.contains(&want), "the fixture has no {want:?} flag");
    }
    for (line, r) in raw.lines().zip(&loaded.records) {
        // no adapter appears from nowhere ...
        assert!(r.adapter.is_none() && r.turns.iter().all(|t| t.adapter.is_none() && t.history_adapters.is_empty()));
        assert!(r.generation.iter().chain(r.arena.iter().flat_map(|a| a.slots.iter())).all(|g| g.adapter.is_none()));
        // ... and a record without one is written exactly as the old build wrote it
        assert!(serde_json::to_string(r).unwrap() == line, "flag {} does not serialise to its own line", r.id);
        // so its id, a hash of those bytes, still stands
        let mut unsealed = r.clone();
        unsealed.id = String::new();
        assert_eq!(flag::sha256_hex(&serde_json::to_vec(&unsealed).unwrap())[..16], r.id);
        assert_eq!(adapter_keys(&serde_json::to_value(flag::summarize(r)).unwrap()), 0);
    }
    // the export is the one the old build wrote, in every file
    let report = assert_exports_as_stored("pre-adapter", &dir, &out);
    assert_eq!((report.records, report.pairs, report.rejected, report.weighted, report.sft, report.sessions), (10, 4, 3, 6, 4, 1));
    assert!(report.adapter_rows.is_empty());
    let on_disk: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(out.join("export.json")).unwrap()).unwrap();
    assert_eq!(adapter_keys(&on_disk), 0, "the report of an export without adapters has the keys it had");
    for file in EXPORT_FILES {
        assert!(read_jsonl(&out.join(file)).iter().all(|row| adapter_keys(row) == 0), "{file}");
    }
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn a_ledger_with_adapters_keeps_them_in_every_export_file() {
    let (dir, out) = fixture_ledger("adapter");
    let loaded = Ledger::open(&dir).unwrap().load().unwrap();
    assert_eq!((loaded.records.len(), loaded.skipped), (10, 0));
    let raw = std::fs::read_to_string(dir.join("flags.jsonl")).unwrap();
    for (line, r) in raw.lines().zip(&loaded.records) {
        assert!(serde_json::to_string(r).unwrap() == line, "flag {} does not serialise to its own line", r.id);
    }
    let by_id = |id: &str| loaded.records.iter().find(|r| r.id == id).unwrap_or_else(|| panic!("no flag {id}"));
    // the whole-conversation flag: two adapter files, three settings, and turns under none
    let conv = loaded.records.iter().find(|r| r.scope == Some(Scope::Conversation)).unwrap();
    let of = |i: usize| conv.turns[i].adapter.as_ref().map(|a| (a.weight_fmt.as_str(), a.scale, a.reference_checked, a.source.as_deref(), a.from_log));
    assert_eq!(of(0), Some(("fp32", 1.0, true, Some("lnlr"), false)));
    assert!(conv.turns[1].scripted && of(1).is_none() && of(2).is_none());
    assert_eq!(of(3), Some(("int8", 1.0, false, Some("lnlr"), false)));
    assert_eq!(of(4), Some(("fp32", 0.5, false, Some("lnlr"), false)));
    let (a0, a3, a4) = (conv.turns[0].adapter.clone().unwrap(), conv.turns[3].adapter.clone().unwrap(), conv.turns[4].adapter.clone().unwrap());
    assert!(a0.sha256.len() == 64 && a3.sha256.len() == 64 && a0.sha256 != a3.sha256 && a0.sha256 == a4.sha256 && a0.name == "tiny__tiny-l1");
    assert_eq!(conv.adapter.as_ref(), Some(&a4), "the flag's adapter is its target's");
    assert_eq!(conv.turns[4].history_adapters, vec![a3.clone()]);
    assert_eq!(flag::summarize(conv).adapter.as_deref(), Some("tiny__tiny-l1"));

    // the export is the stored one, and each file says what its replies ran under
    let report = assert_exports_as_stored("adapter", &dir, &out);
    assert_eq!(report.adapter_rows, [("pairs", 4), ("rejected", 3), ("sft", 2), ("weighted", 5)].into_iter().map(|(k, n)| (k.to_string(), n)).collect());
    let d = export::derive(&loaded.records, None);
    // rejected rows: the adapter of the reply the row rejects
    assert_eq!(d.rejected.len(), 3);
    for row in &d.rejected {
        let r = by_id(&row.flag_id);
        let want = match r.kind.as_str() {
            "chat" => r.turns[r.target.unwrap()].adapter.clone(),
            _ => r.generation.as_ref().unwrap().adapter.clone(),
        };
        assert!(want.is_some(), "every rejected reply of the fixture ran under an adapter");
        assert_eq!(row.adapter, want, "rejected row of flag {}", row.flag_id);
    }
    assert!(d.rejected.iter().any(|r| r.adapter.as_ref().map(|a| a.weight_fmt == "int8" && a.scale == 0.5).unwrap_or(false)), "the generation under the INT8 image at half intensity");
    // pairs: each side its own. The correction is the user's text against the INT8 turn;
    // the regenerate sets the base model's reply against the one at half intensity; the
    // arena pick sets the INT8 slot against an FP32 slot and against a base slot.
    let pair = |source: &str| d.pairs.iter().filter(|p| p.source == source).collect::<Vec<_>>();
    let fix = pair("correction");
    assert_eq!((fix.len(), fix[0].chosen_policy.as_str(), &fix[0].chosen_adapter, fix[0].rejected_adapter.as_ref()), (1, "user", &None, Some(&a3)));
    let regen = pair("regenerate");
    assert_eq!((regen.len(), &regen[0].chosen_adapter, regen[0].rejected_adapter.as_ref()), (1, &None, Some(&a4)));
    assert_eq!(regen[0].chosen_policy, regen[0].rejected_policy, "only the adapter tells the two sides apart");
    let arena = pair("arena");
    assert_eq!(arena.len(), 2);
    assert!(arena.iter().all(|p| p.chosen_adapter.as_ref().map(|a| a.weight_fmt == "int8" && !a.reference_checked).unwrap_or(false)));
    assert!(arena.iter().any(|p| p.rejected_adapter.is_none()) && arena.iter().any(|p| p.rejected_adapter.as_ref().map(|a| a.weight_fmt == "fp32").unwrap_or(false)));
    // weighted rows: the adapter of the row's own reply, with the policy it stands beside
    for row in &d.weighted {
        let r = by_id(&row.flag_id);
        let t = r.turns.iter().find(|t| row.text.ends_with(&format!("<|lain|>{}<|end|>", t.raw)) && row.label == "good");
        match (row.label.as_str(), t) {
            ("corrected", _) => assert!(row.adapter.is_none() && row.policy == "user"),
            (_, Some(t)) => {
                assert_eq!((&row.adapter, &row.history_adapters), (&t.adapter, &t.history_adapters), "weighted row of flag {}", row.flag_id);
            }
            _ => panic!("a weighted row that is no turn of its flag"),
        }
    }
    assert!(d.weighted.iter().any(|w| w.adapter.is_none() && w.label == "good" && w.policy == "tiny-dense"), "a base-model row names no adapter for its reply");
    assert!(d.weighted.iter().any(|w| w.adapter.as_ref() == Some(&a4)));
    // sft rows: the last reply's adapter, and those of the earlier replies the row trains on
    assert!(d.sft.iter().any(|x| x.adapter.as_ref() == Some(&a4) && x.history_adapters == vec![a3.clone()]));
    assert!(d.sft.iter().any(|x| x.adapter.is_none() && x.history_adapters == vec![a0.clone()]), "a row that ends in the scripted reply still names the adapter of the reply before it");

    // the keys the training loaders read are untouched: rows without the adapter keys are
    // the rows a build without them would write
    for row in read_jsonl(&out.join("sft.jsonl")) {
        let mut plain = row.clone();
        let o = plain.as_object_mut().unwrap();
        o.remove("adapter");
        o.remove("history_adapters");
        let mut keys: Vec<&str> = o.keys().map(String::as_str).collect();
        keys.sort();
        assert_eq!(keys, ["flag_id", "messages", "scope"]);
        assert_eq!(render_like_training(&row), render_like_training(&plain));
        for m in row["messages"].as_array().unwrap() {
            assert_eq!(m.as_object().unwrap().len(), 2, "a message is {{role, content}}: the provenance sits beside the messages");
        }
    }
    for row in read_jsonl(&out.join("pairs.simpo.jsonl")) {
        assert!(row["prompt"].is_string() && row["chosen"].is_string() && row["rejected"].is_string());
    }
    for row in read_jsonl(&out.join("rejected.jsonl")) {
        assert!(row["prompt"].is_string() && row["rejected"].is_string() && row["critique"].is_array() && row["adapter"].is_object());
    }
    for row in read_jsonl(&out.join("weighted.sft.jsonl")) {
        assert!(row["text"].is_string() && row["weight"].is_number());
    }
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn the_adapter_of_a_saved_turn_reads_back_from_its_log_line() {
    use tachibana::chat::{adapter_log_line, parse_adapter_log_line, reference_checked, AdapterRun};
    use tachibana::flag::{adapter_from_log, AdapterRef};
    use tachibana::lora::WeightFmt;
    let run = |name: &str, fmt: WeightFmt, scale: f32| AdapterRun { name: name.into(), path: "bank.lnlr".into(), sha256: "ab".repeat(32), source: "lnlr".into(), weight_fmt: fmt, rank: 4, alpha: 8.0, targets: vec!["q".into()], scale, payload_bytes: 64 };
    // the line holds what pins the adapter, whatever the name looks like
    for (name, fmt, scale) in [("tiny__tiny-l1", WeightFmt::Fp32, 1.0), ("wired (v2), final", WeightFmt::Int8, 0.5), ("a) (b", WeightFmt::Q4_0, 2.0), ("", WeightFmt::Fp32, 0.0)] {
        let a = run(name, fmt, scale);
        let line = adapter_log_line(7, &a);
        assert_eq!(parse_adapter_log_line(&line), Some((name.to_string(), fmt.label().to_string(), scale, "ab".repeat(32))), "{line}");
        let back = adapter_from_log(&["#7 lain: mem like n64 = likes N64".to_string(), line]).unwrap();
        let live = AdapterRef::of_run(&a);
        assert_eq!((back.name.as_str(), back.sha256.as_str(), back.weight_fmt.as_str(), back.scale, back.reference_checked), (live.name.as_str(), live.sha256.as_str(), live.weight_fmt.as_str(), live.scale, live.reference_checked));
        assert_eq!(live.reference_checked, reference_checked(fmt, scale).0);
        assert!(back.from_log && back.source.is_none() && !live.from_log && live.source.as_deref() == Some("lnlr"));
        assert!(back.same_run(&live));
    }
    // a session saved by the build before logged the first 12 digits: kept as they are
    let old = adapter_from_log(&["#3 adapter: tiny__tiny-l1 (int8, scale 1, sha256 0123456789ab)".to_string()]).unwrap();
    assert_eq!((old.sha256.as_str(), old.weight_fmt.as_str(), old.scale, old.reference_checked, old.from_log), ("0123456789ab", "int8", 1.0, false, true));
    // a payload format this build does not know is kept as written and is not vouched for
    let unknown = adapter_from_log(&["#3 adapter: x (q2_0, scale 1, sha256 0123456789ab)".to_string()]).unwrap();
    assert_eq!((unknown.weight_fmt.as_str(), unknown.reference_checked), ("q2_0", false));
    // the last line counts; other lines are not adapters
    let two = adapter_from_log(&["#3 adapter: a (fp32, scale 1, sha256 aa)".to_string(), "#3 adapter: b (fp32, scale 1, sha256 bb)".to_string()]).unwrap();
    assert_eq!(two.name, "b");
    for line in ["#3 lain: adapter: x (fp32, scale 1, sha256 aa)", "#3 adapter_incompatible: nope; nothing was generated", "#3 adapter: x (fp32, scale one, sha256 aa)", "#3 adapter: x (fp32, scale 1, sha256 zz)", "adapter: x (fp32, scale 1, sha256 aa)", "#3 adapter: x (fp32, scale 1)", ""] {
        assert_eq!(parse_adapter_log_line(line), None, "{line:?}");
    }
    assert!(adapter_from_log(&[]).is_none());

    // on disk the new fields are optional both ways
    let live = AdapterRef::of_run(&run("n", WeightFmt::Fp32, 1.0));
    let text = serde_json::to_string(&live).unwrap();
    assert_eq!(text, format!(r#"{{"name":"n","sha256":"{}","source":"lnlr","weight_fmt":"fp32","scale":1.0,"reference_checked":true}}"#, "ab".repeat(32)));
    assert_eq!(serde_json::from_str::<AdapterRef>(&text).unwrap(), live);
    let g: GenerationRecord = serde_json::from_str(r#"{"model":{"id":"m"},"temperature":0.7,"top_p":0.9,"max_new":8,"seed":1,"prompt":"p","output":"o"}"#).unwrap();
    assert!(g.adapter.is_none());
    assert!(!serde_json::to_string(&g).unwrap().contains("adapter"));
    let g = GenerationRecord { adapter: Some(live.clone()), ..g };
    let r = flag::flag_generation(&GenerationFlagRequest { generation: g, verdict: Verdict::new(Label::Bad), source: "cli".into() });
    assert_eq!((r.adapter.as_ref(), r.generation.as_ref().unwrap().adapter.as_ref()), (Some(&live), Some(&live)));
    assert_eq!(serde_json::from_str::<FlagRecord>(&serde_json::to_string(&r).unwrap()).unwrap(), r);
}
