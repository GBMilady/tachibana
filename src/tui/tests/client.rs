//! The app's client of the bus: a call made through it answers, and what the call
//! publishes reaches `App::drain`.

use super::support::*;
use tachibana::bus;

/// Runs the event loop's pass until `done`, or fails after `secs`.
fn pump_until(a: &mut App, secs: u64, what: &str, done: impl Fn(&App) -> bool) {
    let t0 = Instant::now();
    loop {
        pump(a);
        if done(a) {
            return;
        }
        assert!(t0.elapsed() < Duration::from_secs(secs), "timed out: {what}");
        std::thread::sleep(Duration::from_millis(2));
    }
}

/// The kinds of the events `drain` took off one topic, in order.
fn kinds(a: &App, topic: &str) -> Vec<&'static str> {
    a.test_events.iter().filter(|e| e.topic == topic).map(|e| e.kind).collect()
}

#[test]
fn a_call_through_the_client_answers_and_its_events_reach_drain() {
    let mut a = app();
    pump(&mut a);
    // the app is a client from its first moment: what it reads while it is built (the
    // count of the flag ledger, the books for the memory readout, the built-in prompts)
    // are calls of the TUI on the bus, made on the event loop, and nothing else is on it
    let started = |a: &App| a.test_events.iter().filter(|e| e.kind == "started").map(|e| (e.data["op"].as_str().unwrap_or_default().to_string(), e.data["client"].as_str().unwrap_or_default().to_string())).collect::<Vec<_>>();
    assert_eq!(started(&a), [("flags_list".to_string(), "tui".to_string()), ("resources".to_string(), "tui".to_string()), ("prompts".to_string(), "tui".to_string())], "the calls the app made while it was built");
    assert!(a.test_replies.is_empty(), "the app spawns nothing while it is built");
    assert!(a.test_events.iter().all(|e| e.topic.starts_with("call:tui#")), "{:?}", a.test_events);

    // on this thread: the answer is the value of the call, made as the TUI
    let here = a.client.call(None, "tokenize", json!({"text": "hello lain"})).expect("tokenize answers");
    assert!(here["ids"].as_array().map(|ids| !ids.is_empty()).unwrap_or(false), "{here}");
    pump(&mut a);
    // (the fourth call of this client: the three above came first; live clocks append a random suffix)
    let topic_prefix = bus::call_topic(&format!("{}#4", crate::tui::client::CLIENT));
    let first: Vec<_> = a.test_events.iter().filter(|e| e.topic == topic_prefix || e.topic.starts_with(&format!("{topic_prefix}-"))).map(|e| (e.kind, e.data["op"].as_str().map(String::from), e.data["client"].as_str().map(String::from), e.data["ok"].as_bool())).collect();
    assert_eq!(first, [("started", Some("tokenize".to_string()), Some("tui".to_string()), None), ("finished", None, None, Some(true))], "the call's own events reached drain, in order");

    // on a thread of its own: the id at once, the answer and the events with a later pass
    let id = a.client.spawn(Some(View::Lab), Some("lab"), "tokenize", json!({"text": "hello lain"}));
    pump_until(&mut a, 60, "the answer of a spawned call", |a| !a.test_replies.is_empty());
    let (owner, call, op, result) = a.test_replies[0].clone();
    assert_eq!((owner, call.as_str(), op.as_str()), (Some(View::Lab), id.as_str(), "tokenize"));
    assert_eq!(result.expect("the spawned call answers")["ids"], here["ids"], "the same op, the same answer");
    pump_until(&mut a, 60, "the events of a spawned call", |a| kinds(a, &bus::call_topic(&id)).len() == 2);
    assert_eq!(kinds(&a, &bus::call_topic(&id)), ["started", "finished"]);
    assert_eq!((a.client.caller(None).origin, a.client.caller(None).interactive, a.client.caller(Some("lab")).scope_label().to_string()), ("tui", true, "lab".to_string()));

    // a call in flight is the TUI's on the bus, and the bus stops it
    let long = a.client.spawn(None, None, "events", json!({"topics": ["no such topic"], "wait_ms": 20_000}));
    let mine: Vec<_> = a.ctx.bus.calls().into_iter().filter(|c| c.call_id == long).map(|c| (c.op, c.origin, c.client)).collect();
    assert_eq!(mine, [("events", "tui", "tui".to_string())], "registered before spawn returned");
    assert!(a.client.cancel(&long), "the call is found and told to stop");
    pump_until(&mut a, 20, "the answer of a cancelled call", |a| a.test_replies.len() == 2);
    assert_eq!((a.test_replies[1].0, a.test_replies[1].1.as_str()), (None, long.as_str()), "its answer is the shell's");
    assert!(!a.client.cancel(&long), "nothing is in flight any more");

    // an op that does not exist answers with that error
    let none = a.client.spawn(Some(View::Chat), None, "no_such_op", json!({}));
    pump_until(&mut a, 20, "the answer of a call of nothing", |a| a.test_replies.len() == 3);
    let (owner, call, _, result) = a.test_replies[2].clone();
    assert_eq!((owner, call), (Some(View::Chat), none));
    assert!(result.unwrap_err().contains("unknown operation"), "the error is the answer");

    // leaving takes the client's memory-guard scopes off the bus
    assert!(!a.ctx.bus.scopes_of(crate::tui::client::CLIENT).is_empty());
    a.client.close();
    assert!(a.ctx.bus.scopes_of(crate::tui::client::CLIENT).is_empty() && a.ctx.bus.calls().is_empty());
}
