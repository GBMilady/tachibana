//! The chat engine against a real model from the models root: prompt composition, the Lain
//! token protocol, and the three KV modes (`reset`, `prefix`, `stream`).
//!
//! The models root is `$LAIN_MODELS_ROOT`, else the crate's `library/`.

use tachibana::chat::{self, CardMode, ChatConfig, ChatEvent, Conversation, History, KvMode, RunParams, Stop, StopMode, REPLY_MIN_ROOM, STREAM_SHIFT_STRIDE, STREAM_SINK_TOKENS};
use tachibana::model::{Model, QuantMode};
use tachibana::registry::resolve_root;
use tachibana::sample::SampleParams;
use tachibana::tok::Tokenizer;
use std::sync::atomic::AtomicBool;
use std::sync::Arc;

struct Env {
    tok: Tokenizer,
    model: Arc<Model>,
}

fn env() -> Env {
    let root = resolve_root(None).expect("models root");
    let tok = Tokenizer::load(&root.join("tokenizers/lain16k.tok")).unwrap();
    let mut dirs: Vec<_> = std::fs::read_dir(root.join("models")).unwrap().flatten().map(|e| e.path()).filter(|p| p.join("model.safetensors").is_file()).collect();
    dirs.sort();
    let model = Arc::new(Model::load(dirs.first().expect("a model under <root>/models")).unwrap());
    Env { tok, model }
}

const SAMPLE: SampleParams = SampleParams { temperature: 0.7, top_p: 0.9 };

fn cfg(e: &Env) -> ChatConfig {
    let mut c = ChatConfig::for_model(&e.model.cfg);
    c.reply_cap = 32;
    c
}

fn turn(e: &Env, conv: &mut Conversation, kv: &mut Option<chat::KvState>, seed: u64, msg: &str) {
    chat::headless_turn(conv, kv, &e.tok, &e.model, QuantMode::N64, None, SAMPLE, seed, msg).unwrap();
}

#[test]
fn card_fields_are_single_special_tokens() {
    let e = env();
    let ids = e.tok.encode("<|sys|>[U:Kirt|B:close(a+45,t+30,p+25,w60)|M:likes N64; loves synthwave|E:u:hi;l:hello]<|end|>", false, false);
    for (id, name) in [(2u32, "<|sys|>"), (6, "[U:"), (7, "|B:"), (8, "|M:"), (23, "|E:"), (9, "]"), (5, "<|end|>")] {
        assert_eq!(ids.iter().filter(|&&t| t == id).count(), 1, "{name} must encode to exactly one token {id}: {ids:?}");
    }
    // and the action tags Lain emits
    let ids = e.tok.encode("<mood:blush>hi<mem:fact:k=v><mem:name=A><rel:aff=+1><tool:x=y><ep:s>", false, false);
    for (id, name) in [(20u32, "<mood:"), (10, "<mem:fact:"), (16, "<mem:name="), (19, "<rel:"), (21, "<tool:"), (24, "<ep:")] {
        assert_eq!(ids.iter().filter(|&&t| t == id).count(), 1, "{name}");
    }
    assert_eq!(ids.iter().filter(|&&t| t == 22).count(), 6, "each tag closes with the '>' special");
}

#[test]
fn tag_protocol_runs_through_a_scripted_reply() {
    let e = env();
    let mut conv = Conversation::new(cfg(&e));
    conv.scripted_turn(&e.tok, "hello there", "<mood:blush>h-hi...<mem:name=Kirt><mem:like:n64=likes N64><rel:aff=+5,trust=+2><tool:outfit=cyberia>").unwrap();
    let t = conv.turns.last().unwrap();
    assert_eq!(t.visible, "h-hi...");
    assert!(t.raw.contains("<mem:name=Kirt>") && t.raw.starts_with("<mood:blush>"));
    assert!(t.mood_first && t.tags == 5, "mood_first={} tags={}", t.mood_first, t.tags);
    assert_eq!(conv.mood_name(), "blush");
    assert_eq!(conv.memory.user_name, "Kirt");
    assert_eq!((conv.memory.affinity, conv.memory.trust), (5, 2));
    assert!(conv.memory.entries.iter().any(|m| m.key == "n64" && m.text == "likes N64"));
    assert_eq!(conv.memory.tools, vec![("outfit".to_string(), "cyberia".to_string())]);
    // the extractive episode of finish_reply
    assert_eq!(conv.memory.episode(0).unwrap().summary, "u:hello there;l:h-hi...");

    // the next prompt carries the card built from that state and the raw reply with its tags
    let prep = conv.begin_user_turn(&e.tok, "do you like the n64?").unwrap();
    let text = e.tok.decode(&prep.tokens);
    assert!(text.starts_with("<|bos|><|sys|>[U:Kirt|B:stranger(a+5,t+2,p+0,w0)|M:"), "{text}");
    assert!(text.contains("likes N64") && text.contains("|E:u:hello there;l:h-hi...]<|end|>\n"), "{text}");
    assert!(text.contains("<|user|>hello there<|end|>\n<|lain|><mood:blush>h-hi...<mem:name=Kirt>"), "{text}");
    assert!(text.ends_with("<|user|>do you like the n64?<|end|>\n<|lain|>"), "{text}");
    conv.finish_turn(Stop::Cancelled);

    // undo restores memory to before each turn
    conv.undo();
    conv.undo();
    assert!(conv.turns.is_empty() && conv.memory.user_name.is_empty() && conv.memory.entries.is_empty() && conv.memory.affinity == 0);
    assert_eq!(conv.mood_name(), "idle");
}

#[test]
fn heuristics_and_tool_switches() {
    let e = env();
    let mut conv = Conversation::new(cfg(&e));
    conv.scripted_turn(&e.tok, "my name is Alice. I like retro games.", "ok").unwrap();
    assert_eq!(conv.memory.user_name, "Alice");
    assert!(conv.turns[0].card.starts_with("[U:Alice|B:"), "{}", conv.turns[0].card);
    // Path A off: nothing is extracted from the user turn
    let mut c = cfg(&e);
    c.heuristics = false;
    let mut conv = Conversation::new(c);
    conv.scripted_turn(&e.tok, "my name is Alice. I like retro games.", "ok").unwrap();
    assert!(conv.memory.user_name.is_empty() && conv.memory.entries.is_empty());
    // Path B off: tags stay in the visible text and nothing runs
    let mut c = cfg(&e);
    c.exec_tags = false;
    let mut conv = Conversation::new(c);
    conv.scripted_turn(&e.tok, "hi", "<mood:smile>hey<mem:name=Bob>").unwrap();
    assert_eq!(conv.turns[0].visible, "<mood:smile>hey<mem:name=Bob>");
    assert!(conv.memory.user_name.is_empty());
    // tool simulation off: chat_memory.c behaviour, the tag prints verbatim
    let mut c = cfg(&e);
    c.sim_tools = false;
    let mut conv = Conversation::new(c);
    conv.scripted_turn(&e.tok, "hi", "new look<tool:outfit=cyberia>").unwrap();
    assert_eq!(conv.turns[0].visible, "new look<tool:outfit=cyberia>");
    assert!(conv.memory.tools.is_empty());
    // card modes
    let mut c = cfg(&e);
    c.card = CardMode::Compact;
    let mut conv = Conversation::new(c);
    conv.memory.set_name("Kirt");
    assert_eq!(conv.card_for("x"), "[U:Kirt|stranger]");
    conv.cfg.card = CardMode::Off;
    let prep = conv.begin_user_turn(&e.tok, "hi").unwrap();
    assert_eq!(e.tok.decode(&prep.tokens), "<|bos|><|user|>hi<|end|>\n<|lain|>");
}

/// Prefix reuse must not change anything but the work done: same replies as a cold KV.
#[test]
fn prefix_reuse_matches_reset_and_saves_work() {
    let e = env();
    let msgs = ["hey lain, are you awake?", "tell me about the wired", "what is protocol 7?", "it is late."];
    let run = |mode: KvMode| {
        let mut c = cfg(&e);
        c.kv_mode = mode;
        c.card = CardMode::Off; // an unchanging head lets the prefix survive
        let mut conv = Conversation::new(c);
        let mut kv = None;
        for (i, m) in msgs.iter().enumerate() {
            turn(&e, &mut conv, &mut kv, 100 + i as u64, m);
        }
        conv
    };
    let (reset, prefix) = (run(KvMode::Reset), run(KvMode::Prefix));
    for (a, b) in reset.turns.iter().zip(&prefix.turns) {
        assert_eq!(a.raw, b.raw, "prefix reuse changed a reply");
        assert_eq!(a.stats.prompt_tokens, b.stats.prompt_tokens);
        assert_eq!(a.stats.reused, 0);
        assert_eq!(a.stats.fed, a.stats.prompt_tokens);
        assert_eq!(b.stats.reused + b.stats.fed, b.stats.prompt_tokens);
        assert!((a.stats.sum_logprob - b.stats.sum_logprob).abs() < 1e-9, "logprobs differ");
    }
    let (fed_reset, fed_prefix): (usize, usize) = (reset.turns.iter().map(|t| t.stats.fed).sum(), prefix.turns.iter().map(|t| t.stats.fed).sum());
    assert!(prefix.turns[1..].iter().all(|t| t.stats.reused > 0));
    assert!(fed_prefix * 2 < fed_reset, "prefix fed {fed_prefix} vs reset {fed_reset}");
    println!("4 turns: reset fed {fed_reset} positions, prefix fed {fed_prefix}");
}

/// With the card on, the head of the prompt changes every turn (the extractive episode
/// lands in `|E:`), so the prefix breaks near the front and the whole prompt is re-primed.
#[test]
fn a_changing_card_defeats_prefix_reuse() {
    let e = env();
    let mut c = cfg(&e);
    c.kv_mode = KvMode::Prefix;
    let mut conv = Conversation::new(c);
    let mut kv = None;
    for (i, m) in ["hello", "tell me about the wired", "and the knights?"].iter().enumerate() {
        turn(&e, &mut conv, &mut kv, i as u64, m);
    }
    let t = conv.turns.last().unwrap();
    assert!(t.card.contains("|E:"));
    assert!(t.stats.reused < 24 && t.stats.fed > t.stats.prompt_tokens / 2, "reused {} of {}", t.stats.reused, t.stats.prompt_tokens);
}

#[test]
fn composer_drops_the_oldest_turns_to_leave_the_reply_budget() {
    let e = env();
    let mut c = cfg(&e);
    c.kv_mode = KvMode::Prefix;
    c.ctx_cap = 192;
    let mut conv = Conversation::new(c);
    for i in 0..12 {
        conv.scripted_turn(&e.tok, &format!("message number {i} about the wired"), &format!("<mood:idle>reply number {i}, with a few more words in it.")).unwrap();
    }
    let prep = conv.begin_user_turn(&e.tok, "what did i say first?").unwrap();
    let t = conv.turns.last().unwrap();
    assert!(prep.tokens.len() <= 192 - conv.cfg.reply_budget(), "{} tokens", prep.tokens.len());
    assert!(t.turns_dropped > 0 && t.turns_in_context > 0 && t.turns_in_context + t.turns_dropped == 12);
    let text = e.tok.decode(&prep.tokens);
    assert!(text.contains("message number 11") && !text.contains("message number 0 "), "newest kept, oldest dropped");
    assert!(text.starts_with("<|bos|><|sys|>[U:"));
    conv.finish_turn(Stop::Cancelled);

    // history limits
    conv.cfg.history = History::Turns(1);
    let prep = conv.begin_user_turn(&e.tok, "again").unwrap();
    assert_eq!(conv.turns.last().unwrap().turns_in_context, 1);
    assert_eq!(e.tok.decode(&prep.tokens).matches("<|user|>").count(), 2);
    conv.finish_turn(Stop::Cancelled);

    // a message that cannot fit at all is refused with the N64's notice (not in stream)
    conv.cfg.ctx_cap = 64;
    let long = "word ".repeat(200);
    let err = conv.begin_user_turn(&e.tok, &long).unwrap_err();
    assert_eq!(err, "That prompt is too long for the context.");
    assert!(!conv.busy() && conv.turns.last().unwrap().notice.is_some());
}

/// The default `stream` mode composes by whole turns, so the memory card stays in every
/// prompt however long the conversation gets.
#[test]
fn stream_keeps_the_card_by_default() {
    let e = env();
    let mut c = cfg(&e);
    assert_eq!((c.kv_mode, c.history), (KvMode::Stream, History::Fit));
    c.ctx_cap = 128;
    let mut conv = Conversation::new(c);
    conv.memory.set_name("Kirt");
    for i in 0..10 {
        conv.scripted_turn(&e.tok, &format!("message number {i} about the wired"), &format!("<mood:idle>reply number {i}, with a few more words in it.")).unwrap();
    }
    let prep = conv.begin_user_turn(&e.tok, "what did i say first?").unwrap();
    let t = conv.turns.last().unwrap();
    assert!(t.folded.is_none() && !t.card_dropped && !t.card.is_empty());
    assert!(prep.tokens.len() <= 128 - conv.cfg.reply_budget());
    assert_eq!((conv.in_prompt[6], conv.in_prompt[7], conv.in_prompt[9]), (1, 1, 1), "[U: |B: ] present once");
    assert!(t.turns_dropped > 0 && e.tok.decode(&prep.tokens).starts_with("<|bos|><|sys|>[U:Kirt|B:"));
}

/// `history: all` in `stream` sends everything and lets the fold cut it: 4 sink tokens +
/// the newest tail. The fold removes the system turn, and the turn says so.
#[test]
fn stream_with_all_history_folds_and_loses_the_card() {
    let e = env();
    let mut c = cfg(&e);
    c.kv_mode = KvMode::Stream;
    c.history = History::All;
    c.ctx_cap = 128;
    let mut conv = Conversation::new(c);
    for i in 0..10 {
        conv.scripted_turn(&e.tok, &format!("message number {i} about the wired"), &format!("<mood:idle>reply number {i}, with a few more words in it.")).unwrap();
    }
    let prep = conv.begin_user_turn(&e.tok, "what did i say first?").unwrap();
    let t = conv.turns.last().unwrap();
    assert_eq!(prep.tokens.len(), 128 - REPLY_MIN_ROOM);
    let (kept, cut) = t.folded.expect("folded");
    assert_eq!(kept, 128 - REPLY_MIN_ROOM - STREAM_SINK_TOKENS);
    assert!(cut > 0);
    // the four sink tokens are the head of the unfolded prompt: <|bos|><|sys|>[U:?
    assert_eq!(&prep.tokens[..3], &[0, 2, 6]);
    assert!(e.tok.decode(&prep.tokens).ends_with("<|user|>what did i say first?<|end|>\n<|lain|>"));
    assert_eq!(conv.in_prompt[7], 0, "|B: was cut with the system turn");
    assert!(t.card_dropped && t.card.is_empty(), "the turn must not claim a card it did not send");
    conv.finish_turn(Stop::Cancelled);

    // a single message too long for the context is folded too in stream, refused otherwise
    conv.cfg.history = History::Fit;
    let long = "word ".repeat(200);
    let prep = conv.begin_user_turn(&e.tok, &long).unwrap();
    assert_eq!(prep.tokens.len(), 128 - REPLY_MIN_ROOM);
    assert!(conv.turns.last().unwrap().folded.is_some() && conv.turns.last().unwrap().card_dropped);
}

#[test]
fn system_text_goes_before_the_card_and_refused_turns_are_not_history() {
    let e = env();
    let mut c = cfg(&e);
    c.kv_mode = KvMode::Prefix;
    c.system = "You are Lain Iwakura speaking directly through your NAVI terminal.".into();
    let mut conv = Conversation::new(c);
    conv.memory.set_name("Kirt");
    conv.scripted_turn(&e.tok, "hello", "<mood:smile>hi.").unwrap();
    let prep = conv.begin_user_turn(&e.tok, "again").unwrap();
    let text = e.tok.decode(&prep.tokens);
    assert!(text.starts_with("<|bos|><|sys|>You are Lain Iwakura speaking directly through your NAVI terminal. [U:Kirt|B:stranger(a+0,t+0,p+0,w0)|"), "{text}");
    assert_eq!(text.matches("<|sys|>").count(), 1);
    conv.finish_turn(Stop::Cancelled);
    // system text alone, card off
    conv.cfg.card = CardMode::Off;
    let prep = conv.begin_user_turn(&e.tok, "x").unwrap();
    assert!(e.tok.decode(&prep.tokens).starts_with("<|bos|><|sys|>You are Lain Iwakura speaking directly through your NAVI terminal.<|end|>\n<|user|>hello"));
    conv.finish_turn(Stop::Cancelled);

    // a refused turn stays visible with its notice but never enters a later prompt
    conv.cfg.ctx_cap = 96;
    let long = "word ".repeat(200);
    assert!(conv.begin_user_turn(&e.tok, &long).is_err());
    conv.cfg.ctx_cap = 512;
    let prep = conv.begin_user_turn(&e.tok, "after the refusal").unwrap();
    let text = e.tok.decode(&prep.tokens);
    assert!(!text.contains("word word") && text.contains("<|user|>hello<|end|>"), "older turns survive a refused one: {text}");
}

/// The rolling window: generation continues past the context cap, 8 positions at a time.
#[test]
fn stream_rolls_the_kv_window_past_the_cap() {
    let e = env();
    let prompt = e.tok.encode("<|user|>tell me a very long story about the wired<|end|>\n<|lain|>", true, false);
    let cap = 96;
    let p = RunParams { quant: QuantMode::N64, top_k: None, kv_mode: KvMode::Stream, ctx_cap: cap, max_new: 300, stop: Vec::new(), sample: SAMPLE, seed: 5 };
    let mut kv = None;
    let (mut tokens, mut shift_events, mut done) = (0, 0, None);
    chat::run_turn(&mut kv, &e.model, &p, &prompt, &AtomicBool::new(false), |ev| match ev {
        ChatEvent::Token { .. } => tokens += 1,
        ChatEvent::Shift { .. } => shift_events += 1,
        ChatEvent::Done { stop, generated, shifts, ctx_used, .. } => done = Some((stop, generated, shifts, ctx_used)),
        _ => {}
    });
    let (stop, generated, shifts, ctx_used) = done.unwrap();
    assert_eq!((stop, generated, tokens), (Stop::MaxTokens, 300, 300));
    // every time the cache is full, 8 positions go: ceil((prompt + 300 - cap) / 8) rolls
    let expect = (prompt.len() + 300 - cap + STREAM_SHIFT_STRIDE - 1) / STREAM_SHIFT_STRIDE;
    assert_eq!(shifts, expect);
    assert_eq!(shift_events, expect);
    assert!(ctx_used <= cap && ctx_used > cap - STREAM_SHIFT_STRIDE);
    let st = kv.as_ref().unwrap();
    assert_eq!(st.tokens.len(), st.session.pos());
    assert_eq!(&st.tokens[..STREAM_SINK_TOKENS], &prompt[..STREAM_SINK_TOKENS], "sinks stay pinned");

    // without stream the same run stops at the cap
    let p = RunParams { kv_mode: KvMode::Prefix, ..p };
    let mut kv = None;
    let mut done = None;
    chat::run_turn(&mut kv, &e.model, &p, &prompt, &AtomicBool::new(false), |ev| {
        if let ChatEvent::Done { stop, generated, .. } = ev {
            done = Some((stop, generated));
        }
    });
    assert_eq!(done.unwrap(), (Stop::ContextFull, cap - prompt.len() + 1));
}

#[test]
fn stop_modes_and_role_tokens() {
    let e = env();
    assert_eq!(StopMode::Eos.ids(), vec![1]);
    assert_eq!(StopMode::EosEnd.ids(), vec![1, 5]);
    assert_eq!(StopMode::EosEndRoles.ids(), vec![1, 5, 2, 3, 4]);
    // a control token inside a reply shows nothing, is kept in the raw text, and counts
    let mut conv = Conversation::new(cfg(&e));
    conv.begin_user_turn(&e.tok, "hi").unwrap();
    for id in e.tok.encode("ok<|user|>fake", false, false) {
        conv.reveal(&e.tok, &tachibana::sample::TokenStat { id, logprob: -1.0, entropy: 2.0, rank: 0 });
    }
    conv.finish_turn(Stop::MaxTokens);
    let t = conv.turns.last().unwrap();
    assert_eq!(t.visible, "okfake");
    assert_eq!(t.raw, "ok<|user|>fake");
    assert_eq!(t.role_tokens, 1);
    assert_eq!(conv.emitted[3], 1);
}

/// A context cap far above the trained seq_len: a conversation of several thousand tokens
/// stays in one KV session, reusing the prefix turn after turn.
#[test]
fn four_thousand_token_context() {
    let e = env();
    let mut c = cfg(&e);
    c.kv_mode = KvMode::Prefix;
    c.card = CardMode::Off;
    c.ctx_cap = 4096;
    c.reply_cap = 24;
    let mut conv = Conversation::new(c);
    // seed the transcript without the model, then generate real turns on top of it
    let filler = "the hum of the power lines rises and falls with the traffic of the packets, and somewhere a terminal is still awake. ".repeat(3);
    let mut i = 0;
    while conv.transcript_tokens(&e.tok) < 3600 {
        conv.scripted_turn(&e.tok, &format!("turn {i}: {filler}"), &format!("<mood:idle>{filler}")).unwrap();
        i += 1;
    }
    let mut kv = None;
    turn(&e, &mut conv, &mut kv, 1, "are you still there?");
    let first = conv.turns.last().unwrap().stats.clone();
    assert!(first.prompt_tokens > 3600 && first.prompt_tokens <= 4096, "prompt {}", first.prompt_tokens);
    assert_eq!(first.fed, first.prompt_tokens, "cold start primes everything");
    assert!(first.ctx_used > 3600 && first.generated > 0);
    turn(&e, &mut conv, &mut kv, 2, "what were we talking about?");
    let second = conv.turns.last().unwrap().stats.clone();
    assert!(second.reused > 3600, "second turn reuses the session: {} of {}", second.reused, second.prompt_tokens);
    assert!(second.fed < 200);
    println!(
        "{} turns, transcript {} tokens; cold prime {} tokens in {:.2}s; next turn reused {} and fed {}",
        conv.turns.len(),
        conv.transcript_tokens(&e.tok),
        first.fed,
        first.prime_seconds,
        second.reused,
        second.fed
    );
}

#[test]
fn n64_kv_ram_estimate() {
    let e = env();
    let c = &e.model.cfg;
    let per_pos = c.kv_dim() * 2 + c.n_kv_heads * 8;
    let globals = (0..c.n_layers).filter(|&l| c.layer_window(l) == 0).count();
    let sliding = c.n_layers - globals;
    let w = c.kv_sliding_window.max(0) as usize;
    assert_eq!(chat::n64_kv_bytes(c, 512), globals * 512 * per_pos + sliding * 512.min(if w == 0 { 512 } else { w }) * per_pos);
    assert_eq!(chat::n64_kv_bytes(c, 0), 0);
}
