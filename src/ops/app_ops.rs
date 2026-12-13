//! The op `events`: the context's event stream for a front end that has no connection of
//! its own to hold open (an MCP client; the CLI). The TUI reads the same stream in process
//! (`Bus::subscribe`), the web page as server-sent events.
//!
//! One call is one poll and keeps nothing between calls: the caller hands back the
//! `cursor` of the answer before as `after`. A call of `events` publishes nothing itself
//! (`bus::QUIET_OPS`), so a poll never wakes the next one.

use super::{args, bad, Ctx, JobCtl};
use anyhow::Result;
use serde::Deserialize;
use serde_json::{json, Value};
use std::time::{Duration, Instant};

/// The most events one call returns unless `limit` says otherwise.
pub const DEFAULT_LIMIT: usize = 256;
pub const MAX_LIMIT: usize = 1000;

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct EventsArgs {
    #[serde(default)]
    after: Option<u64>,
    #[serde(default)]
    topics: Option<Vec<String>>,
    #[serde(default)]
    wait_ms: Option<u64>,
    #[serde(default)]
    limit: Option<usize>,
}

pub fn events_schema() -> Value {
    json!({
        "type": "object",
        "properties": {
            "after": {"type": "integer", "minimum": 0, "description": "The sequence number the caller has: the `cursor` of the answer before, or 0 for everything still held. Left out: from now (nothing of the past; the answer's `cursor` is where to go on)."},
            "topics": {"type": "array", "items": {"type": "string"}, "description": "The topics wanted, each a prefix: \"run:\" is every run, \"job:eval\" every eval job, \"call:7\" one call. Left out or empty: everything. Topics: call:<call_id>, run:<run_id>, chat:<session_id>, job:<job_id>, resources, settings, models."},
            "wait_ms": {"type": "integer", "minimum": 0, "maximum": super::jobs::MAX_WAIT_MS, "default": 0, "description": "Long poll: when nothing is there yet, wait up to this many milliseconds for the first event (default 0)."},
            "limit": {"type": "integer", "minimum": 1, "maximum": MAX_LIMIT, "default": DEFAULT_LIMIT, "description": "Events at most in one answer (default 256). When the answer is full, call again with its `cursor`."}
        },
        "additionalProperties": false
    })
}

/// `events`: `{events: [{seq, topic, kind, at_ms, data}], cursor, gap?: {from, to}}`.
/// `gap` says the caller fell behind the ring and names the sequence numbers it did not
/// get: it re-reads state with the state ops (`run_state`, `chat_state`, `job_status`) and
/// goes on from `cursor`.
pub fn events(ctx: &Ctx, a: Value, ctl: &JobCtl) -> Result<Value> {
    let a: EventsArgs = args(a)?;
    let wait = a.wait_ms.unwrap_or(0);
    if wait > super::jobs::MAX_WAIT_MS {
        return Err(bad(format!("wait_ms is at most {}", super::jobs::MAX_WAIT_MS)));
    }
    let limit = a.limit.unwrap_or(DEFAULT_LIMIT);
    if limit == 0 || limit > MAX_LIMIT {
        return Err(bad(format!("limit must be between 1 and {MAX_LIMIT}")));
    }
    let (principal_id, is_admin) = match crate::bus::caller() {
        Some(c) => (c.principal.id, c.principal.role == crate::auth::Role::Admin),
        None => ("local".to_string(), true),
    };
    let mut sub = ctx.bus.subscribe(a.after, &a.topics.unwrap_or_default());
    let deadline = Instant::now() + Duration::from_millis(wait);
    let (mut events, mut gap) = (Vec::new(), None);
    loop {
        // only the first event is waited for, in slices, so that a cancel is noticed
        let slice = if events.is_empty() && gap.is_none() { deadline.saturating_duration_since(Instant::now()).min(Duration::from_millis(100)) } else { Duration::ZERO };
        match sub.next(slice) {
            Some(e) if e.is_gap() => gap = Some(e.data),
            Some(e) if !crate::bus::event_visible_to(&e, &principal_id, is_admin) => continue,
            Some(e) => {
                events.push(e);
                if events.len() >= limit {
                    break;
                }
            }
            None if !events.is_empty() || gap.is_some() || Instant::now() >= deadline || ctl.cancelled() => break,
            None => {}
        }
    }
    let mut out = json!({"events": events, "cursor": sub.cursor()});
    if let Some(g) = gap {
        out["gap"] = g;
    }
    Ok(ctx.finish("events", out, &[]))
}
