//! The event stream of one browser window, and the table of windows that are still there.
//!
//! `GET /api/events` is a response that stays open: one `Subscription` of the bus, each
//! event written as a server-sent event. Nothing here decides what an event is: an event is
//! forwarded as the bus gave it, a gap included.
//!
//! A quiet stream only learns that its reader has gone when it writes, so between events
//! the socket is asked directly, twice a second. That is what makes "a window that is
//! gone" something the server knows within a second and not within a keep-alive.

use crate::bus::{Event, Subscription};
use serde_json::json;
use std::collections::HashMap;
use std::io::{Read, Write};
use std::net::TcpStream;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Mutex;
use std::time::{Duration, Instant};

/// A comment line is written when nothing else was for this long.
pub const KEEP_ALIVE: Duration = Duration::from_secs(15);
/// How often a quiet stream asks its socket whether the reader is still there.
pub const PROBE: Duration = Duration::from_millis(500);

/// One event as a server-sent event: `id` is its sequence number (what a reader passes as
/// `after` to go on from here), `event` its kind, `data` one line of JSON.
pub fn frame(e: &Event) -> String {
    format!("id: {}\nevent: {}\ndata: {}\n\n", e.seq, e.kind, json!({"topic": e.topic, "at_ms": e.at_ms, "data": e.data}))
}

/// Whether the reader has closed its end. What it may still have sent is read and dropped
/// (a stream's request has no more to say).
fn reader_gone(stream: &mut TcpStream) -> bool {
    if stream.set_nonblocking(true).is_err() {
        return true;
    }
    let mut scratch = [0u8; 512];
    let gone = loop {
        match stream.read(&mut scratch) {
            Ok(0) => break true,
            Ok(_) => continue,
            Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => break false,
            Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
            Err(_) => break true,
        }
    };
    stream.set_nonblocking(false).is_err() || gone
}

/// Forwards a subscription until the reader goes or the server stops. The head of the
/// response has been written by the caller.
pub fn run(stream: &mut TcpStream, mut sub: Subscription, stopping: &AtomicBool) {
    let mut quiet_since = Instant::now();
    while !stopping.load(Ordering::SeqCst) {
        match sub.next(PROBE) {
            Some(e) => {
                if stream.write_all(frame(&e).as_bytes()).and_then(|_| stream.flush()).is_err() {
                    return;
                }
                quiet_since = Instant::now();
            }
            None => {
                if reader_gone(stream) {
                    return;
                }
                if quiet_since.elapsed() >= KEEP_ALIVE {
                    if stream.write_all(b": keep\n\n").and_then(|_| stream.flush()).is_err() {
                        return;
                    }
                    quiet_since = Instant::now();
                }
            }
        }
    }
}

// ---- the windows ---------------------------------------------------------------------------

struct Seen {
    /// Requests of this client being served right now: calls in flight and open streams.
    busy: usize,
    /// When the last of them ended.
    idle_since: Instant,
}

/// The clients this server has served: one per browser window (`X-Tachibana-Client`). A
/// client is there while a stream of its is open or a call of its is in flight; when it has
/// had neither for the grace time it is gone, and the server tells the context
/// (`Ctx::drop_client`): its calls are cancelled, its runs closed, its chats' caches
/// released, its memory-guard scopes dropped.
#[derive(Default)]
pub struct Clients {
    seen: Mutex<HashMap<String, Seen>>,
}

/// Held while a request of a client is being served.
pub struct Busy<'a> {
    clients: &'a Clients,
    client: String,
}

impl Drop for Busy<'_> {
    fn drop(&mut self) {
        let mut seen = self.clients.seen.lock().unwrap_or_else(|p| p.into_inner());
        if let Some(s) = seen.get_mut(&self.client) {
            s.busy = s.busy.saturating_sub(1);
            s.idle_since = Instant::now();
        }
    }
}

impl Clients {
    /// A request of `client` begins.
    pub fn enter(&self, client: &str) -> Busy<'_> {
        let mut seen = self.seen.lock().unwrap_or_else(|p| p.into_inner());
        seen.entry(client.to_string()).or_insert(Seen { busy: 0, idle_since: Instant::now() }).busy += 1;
        Busy { clients: self, client: client.to_string() }
    }

    /// The clients that have been idle for `grace`: taken out of the table.
    pub fn take_gone(&self, grace: Duration) -> Vec<String> {
        let mut seen = self.seen.lock().unwrap_or_else(|p| p.into_inner());
        let gone: Vec<String> = seen.iter().filter(|(_, s)| s.busy == 0 && s.idle_since.elapsed() >= grace).map(|(c, _)| c.clone()).collect();
        for c in &gone {
            seen.remove(c);
        }
        gone
    }

    /// Every client, taken out of the table (the server stops).
    pub fn take_all(&self) -> Vec<String> {
        self.seen.lock().unwrap_or_else(|p| p.into_inner()).drain().map(|(c, _)| c).collect()
    }

    #[cfg(test)]
    fn len(&self) -> usize {
        self.seen.lock().unwrap_or_else(|p| p.into_inner()).len()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_event_is_one_frame_of_three_lines() {
        let e = Event { seq: 41, topic: "run:r1/a".into(), kind: "token", at_ms: 7, data: json!({"piece": "line\nbreak", "id": 3}), owner: None };
        let f = frame(&e);
        assert!(f.ends_with("\n\n"));
        let lines: Vec<&str> = f.trim_end().split('\n').collect();
        assert_eq!(lines.len(), 3, "a line break in the data is escaped by JSON, never a new line of the frame: {f:?}");
        assert_eq!((lines[0], lines[1]), ("id: 41", "event: token"));
        let data: serde_json::Value = serde_json::from_str(lines[2].strip_prefix("data: ").unwrap()).unwrap();
        assert_eq!(data, json!({"topic": "run:r1/a", "at_ms": 7, "data": {"piece": "line\nbreak", "id": 3}}));
    }

    #[test]
    fn a_client_is_gone_only_after_it_was_idle_for_the_grace_time() {
        let all = Clients::default();
        let grace = Duration::from_millis(60);
        let stream = all.enter("w1");
        {
            let _call = all.enter("w1");
            let _other = all.enter("w2");
        }
        std::thread::sleep(grace * 2);
        // w1 still has its stream; w2 has had nothing for the grace time
        assert_eq!(all.take_gone(grace), ["w2"]);
        assert_eq!(all.len(), 1);
        drop(stream);
        assert!(all.take_gone(grace).is_empty(), "the clock starts when the last request ends");
        std::thread::sleep(grace * 2);
        assert_eq!(all.take_gone(grace), ["w1"]);
        assert_eq!(all.len(), 0);
        // a client that comes back is a client again
        let _again = all.enter("w1");
        assert_eq!(all.take_all(), ["w1"]);
    }
}
