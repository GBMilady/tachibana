//! Chat view: turns, the tag protocol, the State panel, seeds, undo and regenerate, the
//! token palette, what happens to an open turn, and the view's layout at every size.

use super::support::*;
use crate::tui::chat_view::SEC_SESSION;
use crate::tui::glyph;
use crate::tui::theme::Depth;
use crate::tui::widgets::StripKind;
use ratatui::buffer::Buffer;
use ratatui::layout::Rect;
use ratatui::style::{Color, Modifier};

/// `Tab` until the State panel has the keyboard: one press with the chat's own ring, two
/// once the transcript stands between the message and the panel (section 8 of the design).
fn to_state(a: &mut App) {
    for _ in 0..3 {
        if a.focus != Focus::Side {
            key(a, KeyCode::Tab);
        }
    }
    assert_eq!(a.focus, Focus::Side);
}

#[test]
fn chat_turns_stream_and_reuse_the_kv_prefix() {
    let mut a = chat_app();
    a.chat.conv.cfg.kv_mode = KvMode::Prefix;
    a.chat.conv.cfg.card = CardMode::Off;
    say(&mut a, "hello lain, are you there?");
    {
        let t = &a.chat.conv.turns[0];
        assert!(!t.open && t.stop.is_some() && t.notice.is_none());
        assert_eq!(t.user, "hello lain, are you there?");
        assert!(t.stats.prompt_tokens > 0);
        assert_eq!((t.stats.reused, t.stats.fed), (0, t.stats.prompt_tokens), "first turn primes everything");
        assert!(t.stats.generated <= 32);
    }
    say(&mut a, "tell me about the wired");
    assert_eq!(a.chat.conv.turns.len(), 2);
    let t = &a.chat.conv.turns[1];
    assert!(t.stats.reused > 0, "second turn reuses the session prefix");
    assert_eq!(t.stats.reused + t.stats.fed, t.stats.prompt_tokens);
    assert_eq!(t.turns_in_context, 1);
    assert!(!a.busy());
    let s = screen(&mut a, 150, 46);
    assert!(s.lines().any(|l| l.starts_with("   Chat  ")) && s.contains("│  State") && s.contains("you ▸") && s.contains("lain ▸"), "{s}");
    println!("{s}");
}

#[test]
fn scripted_reply_executes_the_tag_protocol() {
    let mut a = chat_app();
    say(&mut a, "hi");
    type_text(&mut a, "<mood:blush>h-hi...<mem:name=Kirt><mem:like:n64=likes N64><rel:aff=+5,trust=+2>");
    ctrl(&mut a, 'y');
    let conv = &a.chat.conv;
    assert_eq!(conv.turns.len(), 1, "the scripted text replaces the last reply");
    let t = &conv.turns[0];
    assert!(t.scripted && t.stop == Some(Stop::Scripted.label(&a.tok)));
    assert_eq!(t.visible, "h-hi...", "tags are stripped from what the N64 shows");
    assert!(t.raw.contains("<mem:name=Kirt>") && t.raw.contains("<rel:aff=+5,trust=+2>"), "the raw reply keeps them for the history");
    assert!(t.mood_first);
    assert_eq!(conv.memory.user_name, "Kirt");
    assert_eq!((conv.memory.affinity, conv.memory.trust), (5, 2));
    assert_eq!(a.chat.state["mood"], "blush");
    let e = conv.memory.entries.iter().find(|e| e["key"] == "n64").expect("like stored");
    assert_eq!(e["text"], "likes N64");
    assert!(e["model"] == true);
    assert!(a.chat.input.text.is_empty());
    let s = screen(&mut a, 150, 46);
    assert!(s.contains("Kirt") && s.contains("[blush]") && s.contains("likes N64"), "sidebar and transcript show the new state");
    // raw view shows the tags
    key(&mut a, KeyCode::Esc);
    key(&mut a, KeyCode::Char('v'));
    assert!(screen(&mut a, 150, 46).contains("<mem:name=Kirt>"));
    println!("{s}");
}

#[test]
fn sidebar_edits_change_the_next_card() {
    let mut a = chat_app();
    to_state(&mut a);
    assert!(a.chat_select(&Field::Name));
    key(&mut a, KeyCode::Enter);
    assert_eq!(a.focus, Focus::SideEdit);
    type_text(&mut a, "Kirt]|B:devoted");
    key(&mut a, KeyCode::Enter);
    assert_eq!(a.chat.conv.memory.user_name, "KirtB:devoted", "edits go through the C sanitiser");
    key(&mut a, KeyCode::Enter);
    ctrl(&mut a, 'u');
    type_text(&mut a, "Kirt");
    key(&mut a, KeyCode::Enter);
    assert_eq!(a.chat.conv.memory.user_name, "Kirt");
    assert!(a.chat_select(&Field::Aff));
    for _ in 0..3 {
        key(&mut a, KeyCode::Right);
    }
    key(&mut a, KeyCode::Char('+'));
    assert_eq!(a.chat.conv.memory.affinity, 13);
    // add, pin, delete a memory
    key(&mut a, KeyCode::Char('a'));
    ctrl(&mut a, 'u');
    type_text(&mut a, "like:n64=likes N64");
    key(&mut a, KeyCode::Enter);
    assert_eq!(a.chat.conv.memory.entries.len(), 1);
    assert!(a.chat_select(&Field::Mem(0)));
    key(&mut a, KeyCode::Char('p'));
    // (the two flags of an entry are `pinned` and `model` in the state: the bits stay the library's)
    assert!(a.chat.conv.memory.entries[0]["pinned"] == true);
    // the card for a message that names the memory: `chat_state {draft}`
    a.chat.input.set("n64");
    a.chat_settle();
    let card = a.chat.state["next_card"].as_str().unwrap().to_string();
    a.chat.input.set("");
    assert!(card.starts_with("[U:Kirt|B:") && card.contains("a+13") && card.contains("likes N64"), "{card}");
    key(&mut a, KeyCode::Tab);
    // the strip closes the ring when it has controls
    if a.focus == Focus::Strip {
        key(&mut a, KeyCode::Tab);
    }
    assert_eq!(a.focus, Focus::Prompt);
    say(&mut a, "what console do i like?");
    let t = a.chat.conv.turns.last().unwrap();
    assert!(t.card.starts_with("[U:Kirt|B:") && t.card.contains("likes N64"), "{}", t.card);
    // the card's special tokens were fed as single tokens
    for id in [6usize, 7, 8, 9] {
        assert!(a.chat.state["panel"]["specials"][id]["in_last_prompt"].as_u64() >= Some(1), "special {id} in the prompt");
    }
    to_state(&mut a);
    assert!(a.chat_select(&Field::Mem(0)));
    key(&mut a, KeyCode::Char('d'));
    assert!(a.chat.conv.memory.entries.is_empty());
}

#[test]
fn chat_seed_is_random_per_turn_and_fixed_repeats() {
    let mut a = chat_app();
    assert!(a.seed_random[2], "chat defaults to a random seed every turn");
    assert!(!a.seed_random[0] && !a.seed_random[1], "playground and arena default to fixed");
    say(&mut a, "tell me about the wired");
    let s1 = a.chat.conv.turns[0].stats.seed;
    ctrl(&mut a, 'r');
    wait_chat(&mut a);
    assert_eq!(a.chat.conv.turns.len(), 1);
    let s2 = a.chat.conv.turns[0].stats.seed;
    assert_ne!(s1, s2, "each turn draws a fresh seed");
    // pin the seed: the same state and seed give the same reply
    key(&mut a, KeyCode::Esc);
    assert_eq!(a.focus, Focus::Normal);
    key(&mut a, KeyCode::Char('s'));
    assert!(!a.seed_random[2]);
    ctrl(&mut a, 'r');
    wait_chat(&mut a);
    let (raw_a, seed_a) = (a.chat.conv.turns[0].raw.clone(), a.chat.conv.turns[0].stats.seed);
    ctrl(&mut a, 'r');
    wait_chat(&mut a);
    assert_eq!(a.chat.conv.turns[0].stats.seed, seed_a);
    assert_eq!(a.chat.conv.turns[0].raw, raw_a);
    assert!(screen(&mut a, 150, 46).contains(&format!("seed {seed_a}")));
}

/// A reply paced at N64 speed with tokens waiting behind the pace; false when no model at
/// hand has an N64 speed, or the reply was over before three tokens waited. (The shared
/// `open_turn` waits for the app's job to end and then expects a queue: a paced reply of
/// the core is running until its last token is shown.)
fn open_paced_turn(a: &mut App) -> bool {
    if !select_paced(a) {
        return false;
    }
    a.n64_pace = true;
    a.chat.conv.cfg.reply_cap = 32;
    type_text(a, "tell me about the wired");
    key(a, KeyCode::Enter);
    let t0 = Instant::now();
    while a.chat_busy() && !(a.chat.pending.len() >= 3 && a.chat.conv.turns.last().is_some_and(|t| !t.raw.is_empty())) {
        pump(a);
        std::thread::sleep(Duration::from_millis(2));
        assert!(t0.elapsed() < Duration::from_secs(60));
    }
    a.chat_busy() && a.chat.conv.busy()
}

/// A reply that is being generated: its first tokens are shown and its call still runs.
/// False when the reply was over first. (The shared `open_turn` returns right after Enter,
/// while the model of the first turn is still being loaded: what the keys do then is
/// `the_keys_while_the_model_loads`.)
fn open_streaming_turn(a: &mut App) -> bool {
    a.chat.conv.cfg.reply_cap = 256;
    type_text(a, "tell me about the wired");
    key(a, KeyCode::Enter);
    let t0 = Instant::now();
    while a.chat_busy() && a.chat.conv.turns.last().is_some_and(|t| t.raw.is_empty()) {
        pump(a);
        assert!(t0.elapsed() < Duration::from_secs(60));
    }
    a.running() && a.chat.conv.busy()
}

/// N64 pacing: Esc stops a paced reply and keeps what was shown; what the core had sampled
/// and not shown is dropped, so the turn is shorter than its reply would have been. (That
/// a tag which was not shown never runs is pinned where the pace is:
/// `tests/chat_bus.rs::a_tag_runs_when_its_last_token_is_shown`.)
#[test]
fn paced_esc_keeps_only_what_was_shown() {
    let mut a = chat_app();
    if !open_paced_turn(&mut a) {
        println!("SKIP: no reply could be held behind the pace");
        return;
    }
    let (shown, queued) = (a.chat.conv.turns[0].raw.clone(), a.chat.pending.len());
    assert!(queued >= 3 && !shown.is_empty());
    key(&mut a, KeyCode::Esc);
    assert!(!a.chat.conv.busy() && !a.busy(), "Esc: the view is free at once");
    assert_eq!(a.status, "stopped");
    assert_eq!(a.chat.pending.len(), 0);
    // the core has closed the turn with what it had shown
    let t = a.chat.conv.turns.last().unwrap();
    assert_eq!(t.stop, Some(Stop::Cancelled.label(&a.tok)));
    assert!(t.raw.starts_with(&shown), "what was shown is kept: {:?} then {:?}", shown, t.raw);
    assert!(t.stats.generated < 32, "the tokens that waited were dropped: {} of 32", t.stats.generated);
    // the answer of the stopped call and the last events of its turn change nothing
    for _ in 0..20 {
        pump(&mut a);
        std::thread::sleep(Duration::from_millis(2));
    }
    let t = a.chat.conv.turns.last().unwrap();
    assert!(!a.chat_busy() && t.stop == Some(Stop::Cancelled.label(&a.tok)) && t.raw.starts_with(&shown));
    assert_eq!(a.status, "stopped", "a stopped reply does not say it finished");
}

/// Entering the view and drawing it opens no session and loads no model. An edit of the State
/// panel before anything was said opens the session, since the edit is the core's to make,
/// and reserves no KV cache for it: the first message does.
#[test]
fn a_state_edit_opens_the_session_and_reserves_no_cache() {
    let (_probe, mut a) = lab_app(64 * GIB);
    a.switch_view(View::Chat);
    let _ = screen(&mut a, W, H);
    assert!(a.chat_session_id().is_none() && a.ctx.loaded().is_empty() && sessions(&a).is_empty(), "the idle view holds nothing");
    to_state(&mut a);
    assert!(a.chat_select(&Field::Aff));
    key(&mut a, KeyCode::Right);
    assert_eq!(a.chat.conv.memory.affinity, 1, "{}", a.status);
    assert!(a.chat_session_id().is_some(), "the edit was made on a session");
    assert!(sessions(&a).is_empty() && a.chat.reserved_bytes() == 0, "no KV cache before the first turn");
    assert!(screen(&mut a, W, H).contains("a+1"), "the card for the next turn has the bond");
    a.focus = Focus::Prompt;
    a.chat.conv.cfg.reply_cap = 16;
    say(&mut a, "hello");
    assert_eq!(a.chat.conv.turns.len(), 1, "{}", a.status);
    assert!(a.chat.reserved_bytes() > 0 && sessions(&a).len() == 1, "the turn reserved its cache");
    assert!(a.chat.conv.turns[0].card.contains("a+1"), "{}", a.chat.conv.turns[0].card);
    let _ = std::fs::remove_dir_all(&a.report_dir);
}

/// What the strip changes reaches the conversation before its next turn: the precision is
/// `chat_edit {op: "set_model", args: {variant}}`, the temperature `set_sampling`. The
/// session's own state says what it then runs as.
#[test]
fn strip_changes_reach_the_conversation() {
    let mut a = chat_app();
    say(&mut a, "hello");
    let (quant, held) = (a.chat.state["variant"]["quant"].clone(), a.chat.reserved_bytes());
    assert!(held > 0 && quant == if a.qat { "n64" } else { "fp32" }, "{quant}");
    // key mode: `q` is the precision
    key(&mut a, KeyCode::Esc);
    assert_eq!(a.focus, Focus::Normal);
    key(&mut a, KeyCode::Char('q'));
    a.temperature = 0.3;
    key(&mut a, KeyCode::Char('i'));
    say(&mut a, "and again");
    assert_eq!(a.chat.conv.turns.len(), 2, "{}", a.status);
    assert!(a.chat.conv.turns.iter().all(|t| t.notice.is_none() && t.stop.is_some()));
    assert_ne!(a.chat.state["variant"]["quant"], quant, "the session runs at the other precision");
    assert_eq!(a.chat.state["variant"]["quant"], if a.qat { "n64" } else { "fp32" });
    assert_eq!(a.chat.state["temperature"].as_f64().map(|t| t as f32), Some(0.3));
    assert_eq!(a.chat.conv.turns[1].stats.reused, 0, "another precision: primed from scratch");
    assert_eq!(a.chat.reserved_bytes(), held, "one cache, as before");
}

/// While the model of the first turn is being loaded the session is not there yet: Esc and
/// Ctrl-Z take the message back into the box and no turn is made; a second message, Ctrl-Y,
/// Ctrl-R and Ctrl-L say that the model is still loading and change nothing.
#[test]
fn the_keys_while_the_model_loads() {
    for action in ["esc", "ctrl-z", "enter", "ctrl-y", "ctrl-r", "ctrl-l"] {
        let mut a = chat_app();
        type_text(&mut a, "tell me about the wired");
        key(&mut a, KeyCode::Enter);
        // (nothing was drained: the call that opens the session has not answered the app)
        assert!(a.chat_busy() && a.chat.conv.turns.len() == 1 && a.chat.conv.turns[0].open, "{action}");
        match action {
            "esc" | "ctrl-z" => {
                if action == "esc" {
                    key(&mut a, KeyCode::Esc);
                } else {
                    ctrl(&mut a, 'z');
                }
                assert!(!a.chat_busy() && a.chat.conv.turns.is_empty(), "{action}");
                assert_eq!(a.chat.input.text, "tell me about the wired", "{action}");
                // the model goes on loading, and the session is there when it has
                lab_wait(&mut a, "the session", |a| a.chat_session_id().is_some());
                assert!(a.chat.conv.turns.is_empty() && !a.chat_busy(), "{action}: the turn was not made");
                ctrl(&mut a, 'u');
            }
            _ => {
                match action {
                    "enter" => {
                        type_text(&mut a, "second");
                        key(&mut a, KeyCode::Enter);
                        assert_eq!(a.chat.input.text, "second", "the message stays in the box");
                        ctrl(&mut a, 'u');
                    }
                    "ctrl-y" => {
                        type_text(&mut a, "scripted");
                        ctrl(&mut a, 'y');
                        ctrl(&mut a, 'u');
                    }
                    "ctrl-r" => ctrl(&mut a, 'r'),
                    _ => ctrl(&mut a, 'l'),
                }
                assert_eq!(a.status, "the model is still loading", "{action}");
                assert!(a.chat_busy() && a.chat.conv.turns.len() == 1, "{action}");
                wait_chat(&mut a);
                let t = &a.chat.conv.turns[0];
                assert!(a.chat.conv.turns.len() == 1 && !t.open && t.stop.is_some() && t.user == "tell me about the wired", "{action}: the turn ran");
            }
        }
        // and the chat still works
        let n = a.chat.conv.turns.len();
        say(&mut a, "are you there?");
        assert_eq!(a.chat.conv.turns.len(), n + 1, "{action}");
    }
}

#[test]
fn chat_undo_and_regenerate_restore_memory() {
    let mut a = chat_app();
    say(&mut a, "my name is Alice");
    assert_eq!(a.chat.conv.memory.user_name, "Alice", "Path A heuristic");
    assert!(!a.chat.conv.memory.entries.is_empty());
    ctrl(&mut a, 'z');
    assert!(a.chat.conv.turns.is_empty());
    assert_eq!(a.chat.conv.memory.user_name, "");
    assert!(a.chat.conv.memory.entries.is_empty() && a.chat.conv.memory.episodes.is_empty());
    assert_eq!(a.chat.input.text, "my name is Alice");
    assert_eq!(a.focus, Focus::Prompt);
    key(&mut a, KeyCode::Enter);
    wait_chat(&mut a);
    let (entries, eps) = (a.chat.conv.memory.entries.len(), a.chat.conv.memory.episodes.len());
    ctrl(&mut a, 'r');
    wait_chat(&mut a);
    assert_eq!(a.chat.conv.turns.len(), 1);
    assert_eq!(a.chat.conv.memory.user_name, "Alice");
    assert_eq!(a.chat.conv.memory.entries.len(), entries);
    assert!(a.chat.conv.memory.episodes.len() <= eps.max(1));
}

#[test]
fn chat_ctx_cap_4096_and_token_palette() {
    let mut a = chat_app();
    to_state(&mut a);
    // the context cap is a row of the Session section, which starts folded
    assert!(a.chat.collapsed[SEC_SESSION]);
    assert!(a.chat_select(&Field::CtxCap));
    assert!(!a.chat.collapsed[SEC_SESSION]);
    for _ in 0..12 {
        if a.chat.conv.cfg.ctx_cap >= 4096 {
            break;
        }
        key(&mut a, KeyCode::Right);
    }
    assert_eq!(a.chat.conv.cfg.ctx_cap, 4096);
    let seq_len = a.selected().and_then(|e| e.cfg.as_ref()).map(|c| c.seq_len).unwrap_or(0);
    if seq_len < 4096 {
        assert!(screen(&mut a, 150, 46).contains("beyond seq_len"));
    }
    key(&mut a, KeyCode::Tab);
    // the strip closes the ring when it has controls
    if a.focus == Focus::Strip {
        key(&mut a, KeyCode::Tab);
    }
    say(&mut a, "hello");
    let t = a.chat.conv.turns.last().unwrap();
    assert_eq!(t.stats.ctx_cap, 4096);
    assert!(t.stop.is_some() && t.notice.is_none());
    // the palette inserts a special at the cursor
    ctrl(&mut a, 't');
    assert_eq!(a.focus, Focus::Palette);
    assert!(screen(&mut a, 150, 46).contains("┌─ Token palette "));
    for _ in 0..4 {
        key(&mut a, KeyCode::Down);
    }
    key(&mut a, KeyCode::Enter);
    assert_eq!(a.focus, Focus::Prompt);
    assert_eq!(a.chat.input.text, "<|lain|>");
    // the context view shows the prompt as fed
    key(&mut a, KeyCode::Esc);
    key(&mut a, KeyCode::Char('x'));
    let s = screen(&mut a, 150, 46);
    assert!(s.contains("Context  last prompt") && s.contains("<|user|>hello<|end|>"));
    // Esc leaves the chat for the playground
    key(&mut a, KeyCode::Esc);
    assert_eq!(a.view, View::Playground);
}

/// Enter, Ctrl-Y, Ctrl-R, Ctrl-Z, a model switch and "new boot", each fired while a turn
/// is open (streaming, and with a paced reveal pending): nothing panics, queued tokens
/// never leak into what follows, and the conversation ends up idle and usable.
#[test]
fn chat_actions_during_an_open_turn() {
    let actions = ["enter", "ctrl-y", "ctrl-r", "ctrl-z", "model", "boot"];
    let mut ran = 0;
    for paced in [false, true] {
        for action in actions {
            let mut a = chat_app();
            if !(if paced { open_paced_turn(&mut a) } else { open_streaming_turn(&mut a) }) {
                println!("SKIP {action} paced={paced}: could not hold a turn open");
                continue;
            }
            let what = format!("{action} (paced={paced})");
            let boot = a.chat.conv.memory.current_boot;
            match action {
                "enter" => {
                    type_text(&mut a, "second message");
                    key(&mut a, KeyCode::Enter);
                    assert_eq!(a.chat.conv.turns.len(), 2, "{what}");
                    assert_eq!(a.chat.conv.turns[0].stop, Some(Stop::Cancelled.label(&a.tok)), "{what}");
                    assert!(!a.chat.conv.turns[0].open, "{what}");
                }
                "ctrl-y" => {
                    type_text(&mut a, "<mood:smile>scripted");
                    ctrl(&mut a, 'y');
                    assert_eq!(a.chat.conv.turns.len(), 1, "{what}");
                    assert!(a.chat.conv.turns[0].scripted, "{what}");
                    assert_eq!(a.chat.conv.turns[0].visible, "scripted", "{what}");
                    assert!(!a.chat_busy(), "{what}");
                }
                "ctrl-r" => {
                    ctrl(&mut a, 'r');
                    assert_eq!(a.chat.conv.turns.len(), 1, "{what}");
                }
                "ctrl-z" => {
                    ctrl(&mut a, 'z');
                    assert!(a.chat.conv.turns.is_empty() && !a.chat_busy(), "{what}");
                    assert_eq!(a.chat.input.text, "tell me about the wired", "{what}");
                    a.chat.input.set("");
                }
                "model" => {
                    if a.entries.iter().filter(|e| e.runnable()).count() < 2 {
                        continue;
                    }
                    let before = a.selected().map(|e| e.id.clone());
                    a.focus = Focus::Normal;
                    key(&mut a, KeyCode::Char(']'));
                    assert_ne!(a.selected().map(|e| e.id.clone()), before, "{what}");
                    a.focus = Focus::Prompt;
                }
                "boot" => {
                    a.focus = Focus::Side;
                    assert!(a.chat_select(&Field::NewBoot));
                    key(&mut a, KeyCode::Enter);
                    assert!(a.chat.conv.turns.is_empty() && !a.chat_busy(), "{what}");
                    assert_eq!(a.chat.conv.memory.current_boot, boot.wrapping_add(1), "{what}");
                    a.focus = Focus::Prompt;
                }
                _ => unreachable!(),
            }
            // whatever was queued for the interrupted turn is gone unless a new turn owns the queue
            if !a.running() {
                assert_eq!(a.chat.pending.len(), 0, "{what}: queued tokens survived");
            }
            a.n64_pace = false;
            wait_chat(&mut a);
            assert!(!a.chat_busy() && a.chat.pending.len() == 0, "{what}");
            assert!(a.chat.conv.turns.iter().all(|t| !t.open), "{what}");
            // and the chat still works
            let n = a.chat.conv.turns.len();
            a.chat.conv.cfg.reply_cap = 32;
            say(&mut a, "are you there?");
            assert_eq!(a.chat.conv.turns.len(), n + 1, "{what}");
            let t = a.chat.conv.turns.last().unwrap();
            assert!(!t.open && t.stop.is_some() && t.notice.is_none(), "{what}");
            ran += 1;
        }
    }
    println!("chat actions during an open turn: {ran} scenarios");
    assert!(ran >= 5, "too few scenarios ran ({ran})");
}

/// The whole 32-token special set is listed in the State panel.
#[test]
fn sidebar_lists_all_32_specials() {
    let mut a = chat_app();
    let specials: Vec<String> = (0..32).map(|i| String::from_utf8_lossy(&a.tok.pieces[i].text).into_owned()).collect();
    to_state(&mut a);
    let mut best = 0;
    for d in '1'..='9' {
        key(&mut a, KeyCode::Char(d));
        // the reference sections start folded: Enter on a folded header unfolds it
        if chat_view::side_rows(&mut a).get(a.chat.side_sel).is_some_and(|r| !r.value.is_empty()) {
            key(&mut a, KeyCode::Enter);
        }
        let s = screen(&mut a, 150, 80);
        let seen = specials.iter().filter(|t| s.contains(t.as_str())).count();
        best = best.max(seen);
        if seen == 32 && s.contains("Tokens  id, text, in prompt / emitted") {
            return;
        }
    }
    panic!("the Tokens section showed at most {best} of the 32 specials");
}

#[test]
fn mouse_chat_wheel_scrolls_what_is_under_the_pointer() {
    let mut a = chat_app();
    let tok = a.tok.clone();
    for i in 0..40 {
        a.chat.conv.scripted_turn(&tok, &format!("message {i}"), &format!("<mood:idle>reply number {i} with a few words")).unwrap();
    }
    let (tx, ty) = scroll_cell(&mut a, |s| matches!(s, Scroll::ChatTranscript(_)));
    let (sx, sy) = scroll_cell(&mut a, |s| matches!(s, Scroll::ChatSide(_)));
    wheel(&mut a, tx, ty, true);
    assert_eq!((a.chat.scroll_back, a.chat.side_scroll), (3, 0));
    wheel(&mut a, sx, sy, false);
    wheel(&mut a, sx, sy, false);
    assert_eq!((a.chat.scroll_back, a.chat.side_scroll), (3, 6), "the State panel scrolls, the transcript stays");
    assert_eq!(a.focus, Focus::Prompt, "the wheel never moves the focus");
    let _ = screen(&mut a, W, H);
    assert_eq!(a.chat.side_scroll, 6, "the list stays where the wheel left it");
    wheel(&mut a, tx, ty, false);
    assert_eq!(a.chat.scroll_back, 0);
    // Home / End in key mode
    key(&mut a, KeyCode::Esc);
    assert_eq!(a.focus, Focus::Normal);
    key(&mut a, KeyCode::Home);
    assert!(a.chat.scroll_back > 20);
    key(&mut a, KeyCode::End);
    assert_eq!(a.chat.scroll_back, 0);
    // the message box takes a click
    a.chat.input.set("abcdef");
    let (x, y) = cell_of(&mut a, |h| matches!(h, Hit::Input { which: InputBox::ChatMsg, .. })).expect("message box");
    let x0 = match a.hit_at(x, y) {
        Some(Hit::Input { x0, .. }) => x0,
        _ => unreachable!(),
    };
    mouse(&mut a, MouseEventKind::Down(MouseButton::Left), x0 + 2, y);
    assert_eq!((a.focus, a.chat.input.cursor), (Focus::Prompt, 2));
}

#[test]
fn mouse_chat_sidebar_click_selects_then_edits_and_wheel_adjusts() {
    let mut a = chat_app();
    let row = |a: &mut App, f: Field| crate::tui::chat_view::side_rows(a).iter().position(|r| r.field.as_ref() == Some(&f)).expect("row");
    let name = row(&mut a, Field::Name);
    click(&mut a, &Hit::SideRow(name));
    assert_eq!((a.focus, a.chat.side_sel), (Focus::Side, name));
    std::thread::sleep(Duration::from_millis(450)); // not a double click: the second click alone must act
    click(&mut a, &Hit::SideRow(name));
    assert_eq!(a.focus, Focus::SideEdit, "a click on the selected row is Enter");
    type_text(&mut a, "Kirt");
    // clicking another row saves the edit
    let aff = row(&mut a, Field::Aff);
    click(&mut a, &Hit::SideRow(aff));
    assert_eq!(a.chat.conv.memory.user_name, "Kirt");
    assert_eq!((a.focus, a.chat.side_sel), (Focus::Side, aff));
    // on the selected numeric row the wheel steps the value, one per notch
    wheel_on(&mut a, &Hit::SideRow(aff), true);
    wheel_on(&mut a, &Hit::SideRow(aff), true);
    assert_eq!(a.chat.conv.memory.affinity, 2);
    wheel_on(&mut a, &Hit::SideRow(aff), false);
    assert_eq!(a.chat.conv.memory.affinity, 1);
    // right click on the selected row steps back
    right_click(&mut a, &Hit::SideRow(aff));
    assert_eq!(a.chat.conv.memory.affinity, 0);
    // over any other row the wheel scrolls the list and changes nothing (the token counts
    // unfolded, so that the list is longer than the panel)
    a.chat.collapsed[SEC_SESSION + 1] = false;
    let trust = row(&mut a, Field::Trust);
    wheel_on(&mut a, &Hit::SideRow(trust), false);
    assert_eq!((a.chat.conv.memory.trust, a.chat.side_scroll), (0, 3));
    // a toggle row: select, then click again to flip it
    key(&mut a, KeyCode::Home);
    let _ = screen(&mut a, W, H);
    // a row of the Session section, which starts folded
    a.chat.collapsed[SEC_SESSION] = false;
    let raw = row(&mut a, Field::RawView);
    a.chat.side_sel = raw;
    a.chat.side_follow = true;
    assert!(!a.chat.raw_view);
    click(&mut a, &Hit::SideRow(raw));
    assert!(a.chat.raw_view, "click on the selected toggle flips it");
    // the run button sends the message
    a.chat.conv.cfg.reply_cap = 32;
    a.chat.input.set("hello");
    click(&mut a, &Hit::RunStop);
    assert!(a.chat_busy());
    wait_chat(&mut a);
    assert_eq!(a.chat.conv.turns.len(), 1);
}

#[test]
fn sidebar_sections_fold_and_session_moves_to_the_top() {
    let mut a = chat_app();
    to_state(&mut a);
    let fields = |a: &mut App| -> Vec<Option<Field>> { crate::tui::chat_view::side_rows(a).into_iter().map(|r| r.field).collect() };
    let all = fields(&mut a);
    assert!(all.contains(&Some(Field::AddMem)) && all.contains(&Some(Field::Aff)));
    // fold the identity section: its rows go, the header stays and says how many
    assert!(a.chat_select(&Field::Section(0)));
    key(&mut a, KeyCode::Enter);
    assert!(a.chat.collapsed[0]);
    let folded = fields(&mut a);
    assert!(!folded.contains(&Some(Field::Aff)) && !folded.contains(&Some(Field::Name)));
    assert!(folded.len() < all.len());
    let rows = crate::tui::chat_view::side_rows(&mut a);
    assert_eq!((rows[0].label.as_str(), rows[0].value.as_str()), ("Identity, bond, mood", "8 rows, folded"));
    let s = screen(&mut a, W, H);
    assert!(s.contains("▸ Identity, bond, mood ─") && s.contains("─ 8 rows, folded"), "{s}");
    // the selection steps over what is hidden: straight to the next section
    assert_eq!(a.chat.side_sel, 0);
    key(&mut a, KeyCode::Down);
    assert_eq!(rows[a.chat.side_sel].field, Some(Field::Section(1)));
    assert!(!screen(&mut a, W, H).contains("affinity"));
    // → unfolds, ← folds, a click on the selected header toggles
    a.chat.side_sel = 0;
    key(&mut a, KeyCode::Right);
    assert!(!a.chat.collapsed[0] && fields(&mut a).contains(&Some(Field::Aff)));
    key(&mut a, KeyCode::Left);
    assert!(a.chat.collapsed[0]);
    std::thread::sleep(Duration::from_millis(450));
    click(&mut a, &Hit::SideRow(0));
    assert!(!a.chat.collapsed[0], "a click on the selected header unfolds it");
    assert!(screen(&mut a, W, H).contains("▾ Identity, bond, mood ─"));
    // s: the Session settings come first; the section starts folded and says what it holds
    assert_eq!(fields(&mut a)[0], Some(Field::Section(0)));
    key(&mut a, KeyCode::Char('s'));
    let top = crate::tui::chat_view::side_rows(&mut a);
    assert_eq!(top[0].field, Some(Field::Section(SEC_SESSION)));
    assert_eq!(top[0].label, "Session");
    assert!(top[0].value.ends_with(" settings, folded"), "{}", top[0].value);
    assert_eq!(top[1].field, Some(Field::Section(0)), "folded: the next section follows its header");
    assert!(screen(&mut a, W, H).contains(&format!("▸ Session ─")) && screen(&mut a, W, H).contains(&format!("─ {}", top[0].value)));
    // → on its header unfolds it
    assert_eq!(a.chat.side_sel, 0);
    key(&mut a, KeyCode::Right);
    let top = crate::tui::chat_view::side_rows(&mut a);
    assert_eq!((top[0].value.as_str(), top[1].field.clone()), ("", Some(Field::CtxCap)));
    // the digits still jump to a section: 2 is the second header on screen
    key(&mut a, KeyCode::Char('2'));
    assert_eq!(top[a.chat.side_sel].field, Some(Field::Section(0)));
    key(&mut a, KeyCode::Char('s'));
    assert_eq!(fields(&mut a)[0], Some(Field::Section(0)));
}

/// The chat on the hermetic root with one scripted exchange: no model runs, so what is on
/// screen is the TUI's own text.
fn scripted_chat() -> App {
    let (_probe, mut a) = lab_app(64 * GIB);
    a.switch_view(View::Chat);
    assert_eq!((a.view, a.focus), (View::Chat, Focus::Prompt));
    let tok = a.tok.clone();
    a.chat.conv.scripted_turn(&tok, "hello lain, are you there?", "<mood:blush>hello. I am here.<mem:like:n64=likes N64>").unwrap();
    a
}

fn frame(a: &mut App, w: u16, h: u16) -> Buffer {
    let mut t = Terminal::new(TestBackend::new(w, h)).unwrap();
    t.draw(|f| ui::draw(f, a)).unwrap();
    t.backend().buffer().clone()
}

/// The rows of a frame as text, one string per row (not trimmed: a column is a character).
fn rows_of(buf: &Buffer) -> Vec<Vec<String>> {
    (0..buf.area.height).map(|y| (0..buf.area.width).map(|x| buf[(x, y)].symbol().to_string()).collect()).collect()
}

fn text_of(buf: &Buffer) -> String {
    rows_of(buf).iter().map(|r| r.concat().trim_end().to_string()).collect::<Vec<_>>().join("\n")
}

/// A cell of a frame of this size where a click resolves to a region matching `want`.
fn cell_at(a: &mut App, w: u16, h: u16, want: impl Fn(&Hit) -> bool) -> Option<(u16, u16)> {
    let _ = screen(a, w, h);
    let rects: Vec<Rect> = a.regions.borrow().hits.iter().rev().filter(|(_, hit)| want(hit)).map(|(r, _)| *r).collect();
    for r in rects {
        for y in r.y..r.y + r.height {
            for x in r.x..r.x + r.width {
                if a.hit_at(x, y).map(|hit| want(&hit)).unwrap_or(false) {
                    return Some((x, y));
                }
            }
        }
    }
    None
}

fn inside(inner: Rect, outer: Rect) -> bool {
    inner.width > 0 && inner.height > 0 && inner.x >= outer.x && inner.y >= outer.y && inner.right() <= outer.right() && inner.bottom() <= outer.bottom()
}

fn disjoint(a: Rect, b: Rect) -> bool {
    a.intersection(b).area() == 0
}

/// The six sizes the view is held to.
const SIZES: [(u16, u16); 6] = [(70, 18), (80, 24), (100, 30), (120, 36), (160, 40), (200, 50)];
/// The State panel's column with its rule, from 100 columns.
const STATE_W: u16 = 46;

/// Section 9 at every size: the work column has its title row, the turns with their marks
/// and the message section; the State panel is a side column behind a rule from 100
/// columns and absent below; nothing of the view is drawn or recorded outside the body,
/// no pane overlaps another, every glyph is one cell wide, and what the old view said
/// twice is gone.
#[test]
fn the_chat_is_whole_at_every_size() {
    for (w, h) in SIZES {
        for long in [false, true] {
            let what = format!("{w}x{h}, long conversation: {long}");
            let mut a = scripted_chat();
            if long {
                let tok = a.tok.clone();
                for i in 0..30 {
                    a.chat.conv.scripted_turn(&tok, &format!("message {i}"), &format!("<mood:idle>reply number {i}, with enough words in it to wrap at least once in a narrow work column")).unwrap();
                }
            }
            let buf = frame(&mut a, w, h);
            let (rows, text) = (rows_of(&buf), text_of(&buf));
            let body = a.layout.body;
            let row = |y: u16| rows[y as usize].concat();
            assert_eq!(body.height, h - if h >= 30 { 6 } else { 5 }, "{what}");

            // the work column: title, the turns, the marks, the message section
            assert!(row(body.y).starts_with("   Chat  Tiny"), "{what}\n{text}");
            assert!(row(body.y).contains("  N64-QAT"), "{what}: the precision is a word in the title");
            assert!(text.contains("you ▸  ") && text.contains("lain ▸ ") && text.contains("+ good  - bad  "), "{what}\n{text}");
            assert!(row(body.bottom() - 2).starts_with(" ▸ Message ──"), "{what}\n{text}");
            assert!(row(body.bottom() - 1).starts_with("   ▌ type a message"), "{what}\n{text}");
            let stats = rows.iter().map(|r| r.concat()).find(|r| r.contains("+ good  - bad")).unwrap();
            assert!(stats.starts_with("          + good"), "{what}: the stats row hangs under the reply's text: {stats}");
            for gone in ["STATE", "MESSAGE", "CHAT ", "Tab to edit", "Ctrl-Y as Lain", "kv stream", "card verbose", " reused + ", "[+]", "[-]"] {
                assert!(!text.lines().skip(body.y as usize).take(body.height as usize).any(|l| l.split('│').next().unwrap_or("").contains(gone)), "{what}: {gone} is still in the work column\n{text}");
            }

            // the frame around the view is the shell's: the tab rule holds rules and joints only
            assert!(row(body.y - 1).chars().all(|c| "─━┬".contains(c)), "{what}: {}", row(body.y - 1));
            assert!(glyph::not_one_cell_in(&buf).is_empty(), "{what}: {:?}", glyph::not_one_cell_in(&buf));

            let reg = a.regions.borrow();
            let pane = |f: Focus| reg.pane_of(f);
            let (msg, log) = (pane(Focus::Prompt).expect("the message is a pane"), pane(Focus::Normal).expect("the transcript is a pane"));
            assert!(inside(msg, body) && inside(log, body) && disjoint(msg, log), "{what}");
            assert_eq!((log.y, msg.bottom(), log.bottom()), (body.y, body.bottom(), msg.y), "{what}: the two fill the work column");
            if w >= 100 {
                // the State panel: a column behind a rule that meets the tab rule
                let x = w - STATE_W;
                assert_eq!(rows[body.y as usize - 1][x as usize], "┬", "{what}");
                for y in body.y..body.bottom() {
                    let c = rows[y as usize][x as usize].as_str();
                    assert!(c == "│" || (c == "┤" && y == msg.y) || c == "├", "{what}: {c} on the column rule, row {y}");
                    // the cell before the rule is the gutter (the scrollbar's), the one before it blank
                    let (gutter, margin) = (rows[y as usize][x as usize - 1].as_str(), rows[y as usize][x as usize - 2].as_str());
                    assert!(matches!(gutter, " " | "│" | "█" | "─"), "{what}: {gutter} in the gutter, row {y}");
                    assert!(margin == " " || (margin == "─" && y == msg.y), "{what}: text reaches the gutter on row {y}");
                }
                assert_eq!(rows[msg.y as usize][x as usize], "┤", "{what}: the message rule joins the column rule");
                let state = pane(Focus::Side).expect("the State panel is a pane");
                assert!(inside(state, body) && disjoint(state, msg) && disjoint(state, log), "{what}");
                assert_eq!((state.x, state.right(), state.bottom()), (x + 1, w, body.bottom()), "{what}");
                assert_eq!((log.right(), msg.right()), (x, x), "{what}: the work column ends at the rule");
                assert!(row(state.y)[..].contains("│  State") || row(state.y).contains("├─ State ─"), "{what}\n{text}");
                assert!(text.contains("▾ Identity, bond, mood ─") && text.contains("   name       ? (unknown)"), "{what}\n{text}");
                // sentence case, no section numbers
                for gone in ["IDENTITY", "CONTEXT", "MEMORY", "▾ 1 ", "▾ 2 "] {
                    assert!(!text.contains(gone), "{what}: {gone}");
                }
            } else {
                assert!(pane(Focus::Side).is_none() && !reg.hits.iter().any(|(_, hit)| matches!(hit, Hit::SideRow(_))), "{what}: below 100 columns the State panel is a popup, and it is closed");
                assert_eq!((log.right(), msg.right()), (w, w), "{what}");
            }
            // every region of the view is inside its pane
            let mut marks = 0;
            for (r, hit) in reg.hits.iter() {
                match hit {
                    Hit::FlagTurn { .. } => {
                        marks += 1;
                        assert!(inside(*r, log), "{what}: {hit:?} at {r:?}");
                    }
                    Hit::SideRow(_) => assert!(inside(*r, pane(Focus::Side).unwrap()), "{what}: {hit:?} at {r:?}"),
                    Hit::Input { which: InputBox::ChatMsg, .. } => assert!(inside(*r, msg), "{what}: {hit:?} at {r:?}"),
                    _ => {}
                }
            }
            assert!(marks >= 2, "{what}: the last turn's marks are on screen");
            for (r, s) in reg.scrolls.iter() {
                if matches!(s, Scroll::ChatTranscript(_) | Scroll::ChatSide(_)) {
                    assert!(inside(*r, body), "{what}: {s:?} at {r:?}");
                }
            }
            let transcript_max = reg.scrolls.iter().find_map(|(_, s)| if let Scroll::ChatTranscript(max) = s { Some(*max) } else { None }).unwrap();
            assert_eq!(transcript_max > 0, long, "{what}: a long conversation scrolls, a short one does not");
            if long {
                assert!(reg.hits.iter().any(|(r, hit)| matches!(hit, Hit::Scrollbar { target: Scroll::ChatTranscript(_), .. }) && r.x == log.right() - 1), "{what}: the scrollbar is in the gutter");
            }
        }
    }
}

/// What the transcript's foot and the long per-turn line used to say is in the State panel
/// (section 9): the prompt's make-up and the log-prob figures under Context, the session's
/// settings under Session. A turn keeps tokens, speed, seed, stop reason and its marks.
#[test]
fn a_turn_keeps_its_few_figures_and_the_rest_is_in_the_state_panel() {
    let mut a = chat_app();
    // a fixed seed, so the reply and the rows it takes are the same in every run; six digits,
    // the longest a drawn seed gets
    a.seed_random[2] = false;
    a.seed = 937_090;
    say(&mut a, "hello there");
    let t = a.chat.conv.turns[0].clone();
    assert!(t.stats.generated > 0 && t.stats.seed == 937_090, "the reply has tokens: {:?}", t.stop);
    let stop = t.stop.clone().unwrap();
    // the figures of the turn: its stats row, and the row it goes on to where one is too short
    let figures = |a: &mut App, w: u16, h: u16| -> (usize, String) {
        let s = screen(a, w, h);
        // the work column: up to the column rule, which is `├` where a header rule of the State column meets it
        let lines: Vec<&str> = s.lines().map(|l| l.split(['│', '├']).next().unwrap()).collect();
        let at = lines.iter().position(|l| l.contains("+ good  - bad")).unwrap_or_else(|| panic!("{w}x{h}: no stats row\n{s}"));
        let rows: Vec<&str> = lines[at..].iter().take_while(|l| l.starts_with("          ") && !l.trim().is_empty()).cloned().collect();
        (rows.len(), rows.join(" "))
    };
    // whatever the seed and the speed are, and at every width: none of them is dropped
    for (w, h) in SIZES {
        let (rows, stats) = figures(&mut a, w, h);
        assert!(stats.contains(&format!("{} tokens", t.stats.generated)) && stats.contains(" tok/s") && stats.contains(&format!("seed {}", t.stats.seed)) && stats.contains(&stop), "{w}x{h}: {stats}");
        assert!(!stats.contains("reused") && !stats.contains(" lp ") && !stats.contains(" H "), "{w}x{h}: {stats}");
        assert!(rows <= 2 && (w < 150 || rows == 1), "{w}x{h}: {rows} rows: {stats}");
    }
    let s = screen(&mut a, 120, 36);
    let rows = chat_view::side_rows(&mut a);
    let value = |label: &str| rows.iter().find(|r| r.label == label).map(|r| r.value.clone()).unwrap_or_else(|| panic!("no row {label}"));
    assert_eq!(value("last turn"), format!("{} prompt = {} reused + {} fed", t.stats.prompt_tokens, t.stats.reused, t.stats.fed));
    // the Context section keeps to the design's rows: the other figures of the turn are in
    // the balloon of `last turn`
    let logp = format!("{:.2} mean, entropy {:.2}", t.stats.mean_logprob(), t.stats.mean_entropy());
    let more = rows.iter().find(|r| r.label == "last turn").and_then(|r| r.more.clone()).expect("`last turn` has more to say");
    assert!(more.contains(&format!("log-p  {logp}")) && more.contains(&format!("generated  {}, window rolls", t.stats.generated)) && more.contains("in context  "), "{more}");
    assert!(s.contains("   last turn  ") && !s.contains("   log-p      ") && !s.contains("   transcript "), "{s}");
    // the foot's settings: rows of the Session section, which starts folded
    assert!(rows.iter().any(|r| r.label == "Session" && r.value.ends_with("settings, folded")));
    assert!(s.contains("Tools  0 ─") && s.contains("▸ Session ─"), "at 120x36 Tools and Session are on screen\n{s}");
    // unfolded, it also has what the session measured: the N64 rate, the turn's figures,
    // the transcript's size
    a.chat.collapsed[SEC_SESSION] = false;
    let open = chat_view::side_rows(&mut a);
    let value = |label: &str| open.iter().find(|r| r.label == label).map(|r| r.value.clone()).unwrap_or_else(|| panic!("no row {label}"));
    assert_eq!(value("log-p"), logp);
    assert!(value("transcript").starts_with("1 turn, ") && value("generated").starts_with(&format!("{}, window rolls", t.stats.generated)));
    a.chat.collapsed[SEC_SESSION] = true;
    assert!(a.chat_select(&Field::KvMode) && a.chat_select(&Field::Card) && a.chat_select(&Field::CtxCap));
    // flagged, the turn says so and still has every figure
    assert_ledger_is_temp(&a);
    fkey(&mut a, 6);
    for (w, h) in SIZES {
        let (_, stats) = figures(&mut a, w, h);
        assert!(stats.contains("flagged bad") && stats.contains(&format!("seed {}", t.stats.seed)) && stats.contains(&stop), "{w}x{h}: {stats}");
    }
    let _ = std::fs::remove_dir_all(&a.flag.dir);
    // while a reply streams, its row says what the reply is doing
    if open_turn(&mut a, false) {
        let s = screen(&mut a, 120, 36);
        assert!(s.contains(" tok/s Mac") || s.contains("priming "), "{s}");
        a.chat_stop();
    }
}

/// Below 100 columns the State panel is a popup: it is up while it has the keyboard, its
/// rows, folds and editor work by key and by mouse, a click outside lands on what is there
/// (and saves an open edit), and what the box covers takes no click.
#[test]
fn the_state_panel_is_a_popup_below_100_columns() {
    for (w, h) in [(70u16, 18u16), (80, 24), (99, 29)] {
        let what = format!("{w}x{h}");
        let mut a = scripted_chat();
        assert!(!screen(&mut a, w, h).contains("┌─ State "), "{what}: closed until it is asked for");
        to_state(&mut a);
        let buf = frame(&mut a, w, h);
        let text = text_of(&buf);
        assert!(text.contains("┌─ State ─") && text.contains("▾ Identity, bond, mood ─") && text.contains("name       ? (unknown)"), "{what}\n{text}");
        assert!(glyph::not_one_cell_in(&buf).is_empty(), "{what}");
        let body = a.layout.body;
        let (pane, row0) = {
            let reg = a.regions.borrow();
            let pane = reg.pane_of(Focus::Side).expect("the popup is the State pane");
            assert!(inside(pane, body), "{what}: {pane:?} in {body:?}");
            for (r, hit) in reg.hits.iter().filter(|(_, hit)| matches!(hit, Hit::SideRow(_))) {
                assert!(inside(*r, pane), "{what}: {hit:?} at {r:?}");
            }
            // nothing of the page is clickable through the box
            for y in pane.y..pane.bottom() {
                for x in pane.x..pane.right() {
                    assert!(matches!(reg.hit_at(x, y), Some(Hit::SideRow(_)) | Some(Hit::OverlayBody(_)) | Some(Hit::Scrollbar { .. })), "{what}: {:?} under the popup at {x},{y}", reg.hit_at(x, y));
                    assert!(!matches!(reg.tip_at(x, y), Some((Tip::Action("flags.good" | "flags.bad" | "run"), _))), "{what}: a tip of the page shows through the popup at {x},{y}");
                }
            }
            (pane, reg.find(&Hit::SideRow(0)).unwrap())
        };
        // keys: the cursor, a fold, the inline editor
        assert_eq!(a.chat.side_sel, 0);
        key(&mut a, KeyCode::Enter);
        assert!(a.chat.collapsed[0] && !screen(&mut a, w, h).contains("affinity"), "{what}: Enter folds the section");
        key(&mut a, KeyCode::Enter);
        key(&mut a, KeyCode::Down);
        key(&mut a, KeyCode::Enter);
        assert_eq!((a.focus, a.chat.editing.clone()), (Focus::SideEdit, Some(Field::Name)), "{what}");
        type_text(&mut a, "Kirt");
        let s = screen(&mut a, w, h);
        assert!(s.contains("┌─ State ─") && s.contains("name       Kirt▌"), "{what}: the popup stays up while a value is typed\n{s}");
        // a click on the border of the box does nothing; one outside saves the edit and closes it
        mouse(&mut a, MouseEventKind::Down(MouseButton::Left), pane.x, pane.y + 1);
        assert_eq!(a.focus, Focus::SideEdit, "{what}");
        let (x, y) = cell_at(&mut a, w, h, |hit| matches!(hit, Hit::Input { which: InputBox::ChatMsg, .. })).expect("the message row left of the popup");
        assert!(x < pane.x, "{what}");
        mouse(&mut a, MouseEventKind::Down(MouseButton::Left), x, y);
        assert_eq!((a.focus, a.chat.conv.memory.user_name.as_str()), (Focus::Prompt, "Kirt"), "{what}: the edit is saved, the message has the keyboard");
        assert!(!screen(&mut a, w, h).contains("┌─ State "), "{what}: and the popup is gone");
        // mouse: a row takes the cursor, the wheel scrolls the list
        to_state(&mut a);
        let _ = screen(&mut a, w, h);
        mouse(&mut a, MouseEventKind::Down(MouseButton::Left), row0.x + 4, row0.y + 2);
        assert_eq!((a.focus, a.chat.side_sel), (Focus::Side, 2), "{what}");
        wheel(&mut a, row0.x + 4, row0.y + 4, false);
        assert_eq!(a.chat.side_scroll, 3, "{what}: the wheel scrolls the popup's list");
        // Esc gives the keyboard back to the message and closes it
        key(&mut a, KeyCode::Esc);
        assert_eq!(a.focus, Focus::Prompt, "{what}");
        assert!(!screen(&mut a, w, h).contains("┌─ State "), "{what}");
    }
    // from 100 columns it is the side column, focused or not
    let mut a = scripted_chat();
    to_state(&mut a);
    let s = screen(&mut a, 100, 30);
    assert!(!s.contains("┌─ State ") && s.contains("│▸ State"), "{s}");
}

/// From 160 columns the strip holds the chat's own buttons, so the sampling values are
/// labelled rows at the top of the State column (the run settings, drawn as the
/// playground's inspector and the arena draw them), and they act as the strip's controls do.
#[test]
fn from_160_columns_the_sampling_values_are_rows_of_the_state_column() {
    for (w, h) in [(160u16, 40u16), (200, 50)] {
        let what = format!("{w}x{h}");
        let mut a = scripted_chat();
        let s = screen(&mut a, w, h);
        let body = a.layout.body;
        let strip = a.strip_items(w);
        assert!(strip.iter().all(|it| matches!(it.kind, StripKind::Button | StripKind::Right)), "{what}: the strip holds buttons there");
        assert!(strip.iter().any(|it| it.kind == StripKind::Right && it.value == "run settings are in the panel on the right"), "{what}: and says where the values are");
        assert!(s.contains("│  Run settings") && s.contains("│  Temperature               0.7") && s.contains("│  Reply cap  ") && s.contains("│  Precision                 N64-QAT") && s.contains("t  T") && s.contains("├─ State ─"), "{what}\n{s}");
        let ids: Vec<&'static str> = a.sampling_items().iter().map(|it| it.id).collect();
        assert!(ids.len() >= 6, "{what}: {ids:?}");
        for id in &ids {
            let reg = a.regions.borrow();
            let r = reg.find(&Hit::Strip(id)).unwrap_or_else(|| panic!("{what}: no row for {id}"));
            assert!(inside(r, body) && r.x == w - STATE_W + 1, "{what}: {id} at {r:?}");
            assert_eq!(reg.tip_at(r.x + 3, r.y).map(|(t, _)| t), Some(Tip::Action(id)), "{what}: {id} has its balloon");
        }
        // a click steps forward, a right click back, the wheel steps a stepper
        let r = a.regions.borrow().find(&Hit::Strip("sampling.temperature")).unwrap();
        let t0 = a.temperature;
        mouse(&mut a, MouseEventKind::Down(MouseButton::Left), r.x + 14, r.y);
        assert!(a.temperature > t0, "{what}");
        mouse(&mut a, MouseEventKind::Down(MouseButton::Right), r.x + 14, r.y);
        assert_eq!(a.temperature, t0, "{what}");
        wheel(&mut a, r.x + 14, r.y, true);
        assert!(a.temperature > t0, "{what}: the wheel steps it");
        assert_eq!(a.focus, Focus::Prompt, "{what}: the message keeps the keyboard");
        // the State panel under it still lists and scrolls
        let state = a.regions.borrow().pane_of(Focus::Side).unwrap();
        assert!(state.height >= 6 && state.bottom() == body.bottom(), "{what}: {state:?}");
        assert!(a.regions.borrow().find(&Hit::SideRow(0)).is_some(), "{what}");
    }
    // below 160 the values are on the strip, and the body has none
    let mut a = scripted_chat();
    let s = screen(&mut a, 120, 36);
    let r = a.regions.borrow().find(&Hit::Strip("sampling.temperature")).unwrap();
    assert_eq!(r.y, a.layout.strip.y);
    assert!(!s.contains("│  Run settings"), "{s}");
}

/// A frame as it is without colour: what each cell of the body shows and its attributes.
fn plain(buf: &Buffer, body: Rect) -> Vec<(String, Modifier)> {
    let mut v = Vec::new();
    for y in body.y..body.bottom() {
        for x in body.x..body.right() {
            v.push((buf[(x, y)].symbol().to_string(), buf[(x, y)].modifier));
        }
    }
    v
}

/// Without colour (`NO_COLOR`) the chat still shows which pane has the keyboard, which row
/// of the State panel or the palette the cursor is on, and what a reply was flagged as; and
/// no cell of it carries a colour, so every colour it draws is a theme role.
#[test]
fn the_chat_shows_focus_selection_and_flags_without_colour() {
    for (w, h) in [(80u16, 24u16), (120, 36), (160, 40)] {
        let what = format!("{w}x{h}");
        let mut a = scripted_chat();
        a.depth = Depth::None;
        let shot = |a: &mut App| {
            let buf = frame(a, w, h);
            let body = a.layout.body;
            let coloured = (body.y..body.bottom()).flat_map(|y| (body.x..body.right()).map(move |x| (x, y))).filter(|&(x, y)| buf[(x, y)].fg != Color::Reset || buf[(x, y)].bg != Color::Reset).count();
            assert_eq!(coloured, 0, "{what}: cells of the body carry a colour although the depth is none");
            (plain(&buf, body), text_of(&buf))
        };
        // the three panes
        let (message, text) = shot(&mut a);
        assert!(text.contains(" ▸ Message ─") && text.contains("   Chat  "), "{what}\n{text}");
        key(&mut a, KeyCode::Esc);
        assert_eq!(a.focus, Focus::Normal);
        let (log, text) = shot(&mut a);
        assert!(text.contains(" ▸ Chat  ") && text.contains(" ─ Message ─"), "{what}: the caret moved to the transcript's title\n{text}");
        assert_ne!(message, log, "{what}");
        to_state(&mut a);
        let (state, text) = shot(&mut a);
        assert!(text.contains(if w >= 160 { "├▸ State ─" } else if w >= 100 { "│▸ State" } else { "┌─ State ─" }), "{what}\n{text}");
        assert_ne!(log, state, "{what}");
        // the cursor of the State panel: a filled row, reversed without colour
        key(&mut a, KeyCode::Down);
        let (down, text) = shot(&mut a);
        assert_ne!(state, down, "{what}: one step of the cursor shows");
        assert!(text.contains("▸  name       ? (unknown)"), "{what}: the cursor row has the caret\n{text}");
        let buf = frame(&mut a, w, h);
        let r = a.regions.borrow().find(&Hit::SideRow(1)).unwrap();
        assert!(buf[(r.x + 4, r.y)].modifier.contains(Modifier::REVERSED) && !buf[(r.x + 4, r.y + 1)].modifier.contains(Modifier::REVERSED), "{what}: the cursor row is reversed, the next one is not");
        // the token palette
        key(&mut a, KeyCode::Esc);
        ctrl(&mut a, 't');
        assert_eq!(a.focus, Focus::Palette);
        let (p0, text) = shot(&mut a);
        assert!(text.contains("┌─ Token palette ─") && text.contains("│▸  0  <|bos|>"), "{what}\n{text}");
        key(&mut a, KeyCode::Down);
        let (p1, text) = shot(&mut a);
        assert!(text.contains("│▸  1  <|eos|>"), "{what}\n{text}");
        assert_ne!(p0, p1, "{what}");
        key(&mut a, KeyCode::Esc);
        // a flag: the mark turns bold and the words say what it was flagged as
        let dir = a.flag.dir.clone();
        assert_ledger_is_temp(&a);
        let (before, _) = shot(&mut a);
        fkey(&mut a, 5);
        let (after, text) = shot(&mut a);
        assert!(text.lines().any(|l| l.contains("+ good  - bad  ") && l.contains("  flagged good")), "{what}: {}\n{text}", a.status);
        assert_ne!(before, after, "{what}");
        let buf = frame(&mut a, w, h);
        let r = a.regions.borrow().find(&Hit::FlagTurn { turn: 0, good: true }).unwrap();
        assert!(buf[(r.x, r.y)].modifier.contains(Modifier::BOLD), "{what}: the mark that is set is bold");
        let _ = std::fs::remove_dir_all(dir);
    }
}

/// The token palette at the six sizes: a box inside the body, every row a region inside
/// it, and its 58 entries reachable.
#[test]
fn the_token_palette_fits_every_size() {
    for (w, h) in SIZES {
        let what = format!("{w}x{h}");
        let mut a = scripted_chat();
        ctrl(&mut a, 't');
        let buf = frame(&mut a, w, h);
        let text = text_of(&buf);
        let body = a.layout.body;
        assert!(text.contains("┌─ Token palette ─") && text.contains("<|bos|>"), "{what}\n{text}");
        assert!(glyph::not_one_cell_in(&buf).is_empty(), "{what}");
        {
            let reg = a.regions.borrow();
            let rows: Vec<Rect> = reg.hits.iter().filter(|(_, hit)| matches!(hit, Hit::PaletteItem(_))).map(|(r, _)| *r).collect();
            assert!(rows.len() >= 10 && rows.iter().all(|r| inside(*r, body)), "{what}: {} rows", rows.len());
        }
        let n = a.chat_palette_len();
        assert_eq!(n, 32 + MOODS.len());
        for _ in 0..n {
            key(&mut a, KeyCode::Down);
        }
        assert_eq!(a.chat.palette_sel, n - 1);
        let s = screen(&mut a, w, h);
        assert!(s.contains(&format!("│▸ mood {:>2}  <mood:{}>", MOODS.len() - 1, MOODS[MOODS.len() - 1])), "{what}: the last entry is on screen with the cursor\n{s}");
        key(&mut a, KeyCode::Enter);
        assert_eq!((a.focus, a.chat.input.text.clone()), (Focus::Prompt, format!("<mood:{}>", MOODS[MOODS.len() - 1])), "{what}");
    }
}

/// Every balloon the chat and the flag dialog record has words: an id no row of the action
/// table has, or a key no setting has, would open nothing and say so nowhere.
#[test]
fn every_tip_of_the_chat_has_words() {
    let check = |a: &mut App, w: u16, h: u16, what: &str, want: &[Tip]| {
        let _ = screen(a, w, h);
        let body = a.layout.body;
        let tips: Vec<Tip> = a.regions.borrow().tips.iter().filter(|(r, _)| r.y >= body.y && r.bottom() <= body.bottom()).map(|(_, t)| t.clone()).collect();
        assert!(!a.test_tips && !tips.is_empty(), "{what}");
        for t in &tips {
            let words = a.tip_text(t).unwrap_or_else(|| panic!("{what}: {t:?} has no words"));
            assert!(!words.text.is_empty() || !words.rows.is_empty(), "{what}: {t:?} says nothing");
        }
        for t in want {
            assert!(tips.contains(t), "{what}: no region has {t:?}; there are {tips:?}");
        }
    };
    let action = Tip::Action;
    // the three panes, and the marks of a reply
    let mut a = scripted_chat();
    check(&mut a, 120, 36, "chat", &[action("view.chat"), action("run"), action("chat.state"), action("flags.good"), action("flags.bad")]);
    // the Session rows explain their settings; a value that is cut has all of it
    a.chat.conv.cfg.prefill = "a prefill that is a good deal longer than the value column of the State panel".into();
    to_state(&mut a);
    // the cursor on the section's last row brings the whole section into view
    assert!(a.chat_select(&Field::FlagLedger));
    let cut = Tip::Text(format!("prefill: {}", a.chat.conv.cfg.prefill));
    check(&mut a, 120, 36, "session rows", &[Tip::Setting("chat.ctx_cap"), Tip::Setting("chat.kv_mode"), Tip::Setting("chat.reply_cap"), Tip::Setting("chat.seed_random"), Tip::Setting("chat.system"), Tip::Setting("paths.flags"), cut.clone()]);
    // the popup, and the same rows in it
    check(&mut a, 80, 24, "popup", &[action("chat.state"), Tip::Setting("chat.system"), cut]);
    // `?` on the cursor row opens that row's balloon
    assert!(a.chat_select(&Field::CtxCap));
    let _ = screen(&mut a, 120, 36);
    key(&mut a, KeyCode::Char('?'));
    assert_eq!(a.balloon.as_ref().map(|(t, _)| t.clone()), Some(Tip::Setting("chat.ctx_cap")));
    key(&mut a, KeyCode::Esc);
    // the context view, the palette, the flag dialog
    let mut a = scripted_chat();
    key(&mut a, KeyCode::Esc);
    key(&mut a, KeyCode::Char('x'));
    check(&mut a, 120, 36, "context view", &[action("chat.context")]);
    let mut a = scripted_chat();
    ctrl(&mut a, 't');
    check(&mut a, 120, 36, "palette", &[action("chat.palette")]);
    let mut a = scripted_chat();
    fkey(&mut a, 7);
    a.flag.dialog.as_mut().unwrap().ledger.set("/a/ledger/directory/with/a/path/that/is/longer/than/the/dialog/is/wide/by/a/good/margin/of/cells");
    check(&mut a, 120, 36, "flag dialog", &[action("flags.note"), Tip::Text("/a/ledger/directory/with/a/path/that/is/longer/than/the/dialog/is/wide/by/a/good/margin/of/cells".into())]);
    // from 160 columns: the sampling rows
    let mut a = scripted_chat();
    check(&mut a, 160, 40, "160 columns", &[action("sampling.temperature"), action("sampling.top_p"), action("sampling.max"), action("sampling.seed"), action("sampling.precision"), action("sampling.pace")]);
    // a replaced reply: the offer
    let mut a = chat_app();
    a.seed_random[2] = false;
    a.seed = 937_090;
    say(&mut a, "who are you?");
    assert!(!a.chat.conv.turns[0].raw.trim().is_empty(), "a reply to replace");
    type_text(&mut a, "<mood:idle>lain. ...just lain.");
    ctrl(&mut a, 'y');
    assert!(a.flag_offer_live());
    check(&mut a, 120, 36, "replaced reply", &[action("flags.pair"), action("flags.good")]);
    // the playground's marks, drawn by `flag_view` for the output pane
    let mut a = app();
    fill_pane(&mut a, 0);
    check(&mut a, 120, 36, "playground", &[action("flags.good"), action("flags.bad")]);
}
