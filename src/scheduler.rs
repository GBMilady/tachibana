//! Built-in Cron, Interval, and One-Shot Timer Scheduler for Tachibana.
//!
//! Schedules ANY Lab Visual DAG Workflow, TachibanaScript / Notebook, Autonomous Harness
//! Playbook, or standalone Operation on a recurring interval, 5-field cron expression, or
//! one-shot timer. Executes under the creator's `Principal` (preserving full RBAC/ACL and
//! audit trails), publishes live `scheduler` bus events, and persists to `schedules.json`.

use crate::auth::Principal;
use crate::bus::Caller;
use crate::harness::PlaybookSpec;
use crate::ops::{self, Ctx};
use crate::workflow::WorkflowGraph;
use anyhow::{Context, Result};
use chrono::{DateTime, Datelike, Duration as ChronoDuration, Timelike, Utc};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

pub const TOPIC_SCHEDULER: &str = "scheduler";
const MAX_HISTORY: usize = 20;

fn now_utc() -> String {
    Utc::now().to_rfc3339_opts(chrono::SecondsFormat::Secs, true)
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum ScheduleTrigger {
    Interval { every_s: u64 },
    Once { run_at_utc: String },
    Cron { expr: String },
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum ScheduleTarget {
    Workflow {
        #[serde(default)]
        id: Option<String>,
        #[serde(default)]
        graph: Option<WorkflowGraph>,
        #[serde(default)]
        inputs: Value,
    },
    Script {
        #[serde(default)]
        source: Option<String>,
        #[serde(default)]
        notebook_id: Option<String>,
    },
    Harness {
        spec: PlaybookSpec,
    },
    Op {
        op: String,
        #[serde(default)]
        arguments: Value,
        #[serde(default)]
        node: Option<String>,
    },
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ScheduleRunLog {
    pub started_utc: String,
    pub duration_ms: u64,
    pub ok: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub artifact_uri: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ScheduleRecord {
    pub id: String,
    pub name: String,
    pub enabled: bool,
    pub trigger: ScheduleTrigger,
    pub target: ScheduleTarget,
    pub owner: String,
    #[serde(skip_serializing)]
    #[serde(default = "Principal::local_admin")]
    pub principal: Principal,
    pub created_utc: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub next_run_utc: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub last_run_utc: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub last_status: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub last_error: Option<String>,
    pub run_count: u64,
    #[serde(default)]
    pub max_runs: Option<u64>,
    #[serde(default)]
    pub history: Vec<ScheduleRunLog>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
struct PersistedSchedules {
    #[serde(default = "default_sched_schema")]
    schema: String,
    #[serde(default)]
    schedules: Vec<ScheduleRecord>,
}

fn default_sched_schema() -> String {
    "tachibana/schedules/v1".into()
}

// ---- Pure-Rust 5-field Cron Matcher --------------------------------------------------------

fn match_field(field: &str, value: u32, min: u32, max: u32) -> Result<bool> {
    for part in field.split(',') {
        let part = part.trim();
        if part == "*" {
            return Ok(true);
        }
        let (range_part, step) = match part.split_once('/') {
            Some((r, s)) => {
                let st: u32 = s.parse().map_err(|_| ops::bad(format!("invalid cron step {s:?}")))?;
                if st == 0 {
                    return Err(ops::bad("cron step cannot be 0"));
                }
                (r, st)
            }
            None => (part, 1),
        };
        let (lo, hi) = if range_part == "*" {
            (min, max)
        } else if let Some((a, b)) = range_part.split_once('-') {
            let a: u32 = a.parse().map_err(|_| ops::bad(format!("invalid cron value {a:?}")))?;
            let b: u32 = b.parse().map_err(|_| ops::bad(format!("invalid cron value {b:?}")))?;
            (a, b)
        } else {
            let a: u32 = range_part.parse().map_err(|_| ops::bad(format!("invalid cron value {range_part:?}")))?;
            if part.contains('/') { (a, max) } else { (a, a) }
        };
        if value >= lo && value <= hi && (value - lo) % step == 0 {
            return Ok(true);
        }
    }
    Ok(false)
}

pub fn validate_cron(expr: &str) -> Result<()> {
    let parts: Vec<&str> = expr.split_whitespace().collect();
    if parts.len() != 5 {
        return Err(ops::bad("cron expression must have 5 fields: `min hour dom month dow`"));
    }
    let _ = match_field(parts[0], 0, 0, 59)?;
    let _ = match_field(parts[1], 0, 0, 23)?;
    let _ = match_field(parts[2], 1, 1, 31)?;
    let _ = match_field(parts[3], 1, 1, 12)?;
    let _ = match_field(parts[4], 0, 0, 6)?;
    Ok(())
}

pub fn next_cron_after(expr: &str, after: DateTime<Utc>) -> Result<DateTime<Utc>> {
    let parts: Vec<&str> = expr.split_whitespace().collect();
    if parts.len() != 5 {
        return Err(ops::bad("cron expression must have 5 fields"));
    }
    // Start at the next whole minute
    let mut t = (after + ChronoDuration::minutes(1))
        .with_second(0)
        .unwrap_or(after)
        .with_nanosecond(0)
        .unwrap_or(after);
    // Search up to 366 days ahead
    for _ in 0..(366 * 24 * 60) {
        let dow = t.weekday().num_days_from_sunday();
        if match_field(parts[3], t.month(), 1, 12)?
            && match_field(parts[2], t.day(), 1, 31)?
            && match_field(parts[4], dow, 0, 6)?
            && match_field(parts[1], t.hour(), 0, 23)?
            && match_field(parts[0], t.minute(), 0, 59)?
        {
            return Ok(t);
        }
        t += ChronoDuration::minutes(1);
    }
    Err(ops::bad(format!("no upcoming match found for cron {expr:?}")))
}

fn compute_next_run(trigger: &ScheduleTrigger, now: DateTime<Utc>, is_initial: bool) -> Result<Option<String>> {
    match trigger {
        ScheduleTrigger::Interval { every_s } => {
            if *every_s < 5 {
                return Err(ops::bad("interval every_s must be at least 5 seconds"));
            }
            let next = now + ChronoDuration::seconds(*every_s as i64);
            Ok(Some(next.to_rfc3339_opts(chrono::SecondsFormat::Secs, true)))
        }
        ScheduleTrigger::Once { run_at_utc } => {
            if !is_initial {
                return Ok(None);
            }
            let dt = DateTime::parse_from_rfc3339(run_at_utc)
                .map_err(|_| ops::bad("once trigger `run_at_utc` must be RFC-3339 UTC"))?
                .with_timezone(&Utc);
            Ok(Some(dt.to_rfc3339_opts(chrono::SecondsFormat::Secs, true)))
        }
        ScheduleTrigger::Cron { expr } => {
            validate_cron(expr)?;
            let next = next_cron_after(expr, now)?;
            Ok(Some(next.to_rfc3339_opts(chrono::SecondsFormat::Secs, true)))
        }
    }
}

// ---- SchedulerManager ----------------------------------------------------------------------

struct SchedState {
    store_path: Option<PathBuf>,
    items: Vec<ScheduleRecord>,
    in_flight: Vec<String>,
}

pub struct SchedulerManager {
    state: Mutex<SchedState>,
    started: AtomicBool,
    stopped: AtomicBool,
}

impl Default for SchedulerManager {
    fn default() -> Self {
        Self {
            state: Mutex::new(SchedState {
                store_path: None,
                items: Vec::new(),
                in_flight: Vec::new(),
            }),
            started: AtomicBool::new(false),
            stopped: AtomicBool::new(false),
        }
    }
}

pub fn default_schedules_path() -> Option<PathBuf> {
    crate::settings::user_path().and_then(|p| p.parent().map(|d| d.join("schedules.json")))
}

impl SchedulerManager {
    pub fn configure(&self, store_path: Option<PathBuf>) -> Result<()> {
        let mut st = self.state.lock().unwrap_or_else(|p| p.into_inner());
        st.store_path = store_path.clone();
        if let Some(p) = store_path {
            if p.exists() {
                let raw = std::fs::read_to_string(&p)
                    .with_context(|| format!("reading schedules {}", p.display()))?;
                let parsed: PersistedSchedules = serde_json::from_str(&raw)?;
                st.items = parsed.schedules;
            }
        }
        Ok(())
    }

    pub fn ensure_worker(&self, ctx: &Arc<Ctx>) {
        if self.started.swap(true, Ordering::SeqCst) {
            return;
        }
        let ctx_bg = ctx.clone();
        let _ = std::thread::Builder::new()
            .name("tachibana-scheduler".into())
            .spawn(move || {
                while !ctx_bg.scheduler.stopped.load(Ordering::Relaxed) {
                    ctx_bg.scheduler.tick(&ctx_bg);
                    std::thread::sleep(Duration::from_secs(1));
                }
            });
    }

    pub fn stop(&self) {
        self.stopped.store(true, Ordering::SeqCst);
    }

    fn save_locked(st: &SchedState) {
        let Some(path) = &st.store_path else { return };
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                let _ = std::fs::create_dir_all(parent);
            }
        }
        let payload = PersistedSchedules {
            schema: default_sched_schema(),
            schedules: st.items.clone(),
        };
        if let Ok(bytes) = serde_json::to_vec_pretty(&payload) {
            let _ = ops::write_atomic(path, &bytes);
        }
    }

    pub fn create(
        &self,
        ctx: &Arc<Ctx>,
        name: String,
        trigger: ScheduleTrigger,
        target: ScheduleTarget,
        enabled: bool,
        max_runs: Option<u64>,
        principal: Principal,
    ) -> Result<ScheduleRecord> {
        let name = name.trim().to_string();
        if name.is_empty() || name.len() > 128 {
            return Err(ops::bad("schedule name must be 1..=128 characters"));
        }
        let next_run_utc = if enabled {
            compute_next_run(&trigger, Utc::now(), true)?
        } else {
            let _ = compute_next_run(&trigger, Utc::now(), true)?;
            None
        };
        let rec = ScheduleRecord {
            id: format!("sch-{}", &uuid::Uuid::new_v4().simple().to_string()[..10]),
            name,
            enabled,
            trigger,
            target,
            owner: principal.name.clone(),
            principal,
            created_utc: now_utc(),
            next_run_utc,
            last_run_utc: None,
            last_status: None,
            last_error: None,
            run_count: 0,
            max_runs,
            history: Vec::new(),
        };
        {
            let mut st = self.state.lock().unwrap_or_else(|p| p.into_inner());
            st.items.push(rec.clone());
            Self::save_locked(&st);
        }
        self.ensure_worker(ctx);
        ctx.bus.publish(TOPIC_SCHEDULER, "created", json!({"id": rec.id, "name": rec.name, "next_run_utc": rec.next_run_utc}));
        Ok(rec)
    }

    pub fn list(&self) -> Vec<ScheduleRecord> {
        self.state.lock().unwrap_or_else(|p| p.into_inner()).items.clone()
    }

    pub fn control(&self, ctx: &Arc<Ctx>, id: &str, action: &str) -> Result<Value> {
        match action {
            "enable" | "disable" => {
                let mut st = self.state.lock().unwrap_or_else(|p| p.into_inner());
                let rec = st
                    .items
                    .iter_mut()
                    .find(|s| s.id == id)
                    .ok_or_else(|| ops::bad(format!("unknown schedule {id:?}")))?;
                rec.enabled = action == "enable";
                rec.next_run_utc = if rec.enabled {
                    compute_next_run(&rec.trigger, Utc::now(), true)?
                } else {
                    None
                };
                let out = json!(rec.clone());
                Self::save_locked(&st);
                if action == "enable" {
                    drop(st);
                    self.ensure_worker(ctx);
                }
                ctx.bus.publish(TOPIC_SCHEDULER, "updated", json!({"id": id, "action": action}));
                Ok(out)
            }
            "delete" => {
                let mut st = self.state.lock().unwrap_or_else(|p| p.into_inner());
                let before = st.items.len();
                st.items.retain(|s| s.id != id);
                let deleted = st.items.len() != before;
                Self::save_locked(&st);
                ctx.bus.publish(TOPIC_SCHEDULER, "deleted", json!({"id": id, "deleted": deleted}));
                Ok(json!({"id": id, "deleted": deleted}))
            }
            "run_now" => {
                let rec = {
                    let st = self.state.lock().unwrap_or_else(|p| p.into_inner());
                    st.items
                        .iter()
                        .find(|s| s.id == id)
                        .cloned()
                        .ok_or_else(|| ops::bad(format!("unknown schedule {id:?}")))?
                };
                let log = execute_scheduled(ctx, &rec);
                self.record_outcome(ctx, &rec.id, log.clone(), false);
                Ok(json!({"id": id, "run": log}))
            }
            other => Err(ops::bad(format!(
                "unknown schedule action {other:?} (expected enable, disable, run_now, or delete)"
            ))),
        }
    }

    fn tick(&self, ctx: &Arc<Ctx>) {
        let now = Utc::now();
        let due: Vec<ScheduleRecord> = {
            let mut st = self.state.lock().unwrap_or_else(|p| p.into_inner());
            let mut list = Vec::new();
            for s in &st.items {
                if !s.enabled || st.in_flight.contains(&s.id) {
                    continue;
                }
                if let Some(max) = s.max_runs {
                    if s.run_count >= max {
                        continue;
                    }
                }
                if let Some(next_str) = &s.next_run_utc {
                    if let Ok(dt) = DateTime::parse_from_rfc3339(next_str) {
                        if dt.with_timezone(&Utc) <= now {
                            list.push(s.clone());
                        }
                    }
                }
            }
            for s in &list {
                st.in_flight.push(s.id.clone());
            }
            list
        };

        for rec in due {
            let ctx_bg = ctx.clone();
            std::thread::spawn(move || {
                let log = execute_scheduled(&ctx_bg, &rec);
                ctx_bg.scheduler.record_outcome(&ctx_bg, &rec.id, log, true);
            });
        }
    }

    fn record_outcome(&self, ctx: &Arc<Ctx>, id: &str, log: ScheduleRunLog, advance_next: bool) {
        let mut st = self.state.lock().unwrap_or_else(|p| p.into_inner());
        st.in_flight.retain(|x| x != id);
        if let Some(rec) = st.items.iter_mut().find(|s| s.id == id) {
            rec.run_count += 1;
            rec.last_run_utc = Some(log.started_utc.clone());
            rec.last_status = Some(if log.ok { "ok".into() } else { "failed".into() });
            rec.last_error = log.error.clone();
            rec.history.push(log.clone());
            if rec.history.len() > MAX_HISTORY {
                rec.history.remove(0);
            }
            if advance_next {
                let hit_cap = rec.max_runs.map(|m| rec.run_count >= m).unwrap_or(false);
                if hit_cap {
                    rec.enabled = false;
                    rec.next_run_utc = None;
                } else {
                    match compute_next_run(&rec.trigger, Utc::now(), false) {
                        Ok(Some(next)) => rec.next_run_utc = Some(next),
                        _ => {
                            rec.enabled = false;
                            rec.next_run_utc = None;
                        }
                    }
                }
            }
        }
        Self::save_locked(&st);
        ctx.bus.publish(TOPIC_SCHEDULER, "ran", json!({"id": id, "ok": log.ok, "duration_ms": log.duration_ms, "artifact_uri": log.artifact_uri, "error": log.error}));
    }
}

fn execute_scheduled(ctx: &Arc<Ctx>, rec: &ScheduleRecord) -> ScheduleRunLog {
    let t0 = std::time::Instant::now();
    let started_utc = now_utc();
    let caller = Caller::new("scheduler", format!("sched:{}", rec.id), false)
        .with_principal(rec.principal.clone());

    let res: Result<(Value, Option<String>)> = match &rec.target {
        ScheduleTarget::Workflow { id, graph, inputs } => {
            let wf = match (graph, id) {
                (Some(g), _) => Ok(g.clone()),
                (None, Some(wid)) => ctx.workflows.load(wid),
                _ => Err(ops::bad("scheduled workflow missing `id` or `graph`")),
            };
            wf.and_then(|g| {
                let r = ctx.workflows.run_graph(ctx, caller, g, inputs.clone(), true)?;
                let art = r.artifacts.last().cloned();
                Ok((json!(r), art))
            })
        }
        ScheduleTarget::Script { source, notebook_id } => {
            let src_text = match (source, notebook_id) {
                (Some(s), _) => Ok(s.clone()),
                (None, Some(nbid)) => ctx.scripts.load_notebook(nbid).map(|nb| {
                    nb.cells
                        .into_iter()
                        .filter(|c| c.kind == "code")
                        .map(|c| c.source)
                        .collect::<Vec<_>>()
                        .join("\n")
                }),
                _ => Err(ops::bad("scheduled script missing `source` or `notebook_id`")),
            };
            src_text.and_then(|code| {
                let r = ctx.scripts.eval_script(ctx, &caller, &code, None, true, None)?;
                let art = r.artifacts.last().cloned();
                Ok((json!(r), art))
            })
        }
        ScheduleTarget::Harness { spec } => {
            ctx.harness.start_playbook(ctx, caller, spec.clone(), 20_000).map(|v| {
                let art = v.artifacts.last().cloned();
                (json!(v), art)
            })
        }
        ScheduleTarget::Op { op, arguments, node } => {
            let target = node.as_deref().unwrap_or("local");
            ctx.cluster
                .dispatch(ctx, &caller, target, op, arguments.clone(), 120)
                .map(|(_, v)| (v, None))
        }
    };

    let dur = t0.elapsed().as_millis() as u64;
    match res {
        Ok((val, existing_art)) => {
            let uri = existing_art.or_else(|| {
                let art = ctx.harness.record_artifact(
                    "scheduled_run",
                    format!("Schedule `{}` ({})", rec.name, rec.id),
                    "scheduler",
                    Some(rec.id.clone()),
                    Some(format!("ran in {dur} ms")),
                    val,
                );
                Some(art.uri)
            });
            ScheduleRunLog {
                started_utc,
                duration_ms: dur,
                ok: true,
                error: None,
                artifact_uri: uri,
            }
        }
        Err(e) => ScheduleRunLog {
            started_utc,
            duration_ms: dur,
            ok: false,
            error: Some(format!("{e:#}")),
            artifact_uri: None,
        },
    }
}
