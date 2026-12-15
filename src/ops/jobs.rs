//! The job manager (a thread per job, no cap) and the ops `job_status`, `job_cancel`, `jobs`.
//!
//! A `Job`-kind op called through the MCP server is submitted here and runs on its own
//! thread, beside any number of other jobs. The only brake is the memory governor: a job
//! starts when its reservation (`guard::plan_for`: its models, sessions and workers) is
//! granted. A job that could never fit, even alone, is refused at submit; one that fits but
//! not now stays `queued` with `waiting_on: "memory"` and starts, first come first served,
//! when enough is released. The reservation is given back when the job ends, is cancelled
//! or panics. The CLI runs the same op inline instead (`run_op` admits it the same way).
//!
//! Every job publishes on the context's bus, topic `job:<job_id>`: `state {state,
//! elapsed_s?, waiting_on?, ..}` whenever its state changes or it starts waiting for memory
//! (the first `queued` is `{state}` alone; a wait carries what the status says of it:
//! `waiting_bytes`, `shortfall_bytes`, `waiting_message` or `waiting_behind`; `running` and
//! the states a job ends in carry `elapsed_s`, the seconds it has run), and through its
//! control `progress {done, total, label, elapsed_s}`, `partial {index, item, elapsed_s}`
//! (an op may say more beside a row: the eval's `best`) and `item`; a model it loads is
//! `loading {model_id}`. A job
//! submitted from inside a call through the bus (`Ctx::call`) runs under that call's caller:
//! the job's thread re-enters the caller's frame, so the op reads the same origin.

use super::{args, bad, guard, is_bad_args, is_cancelled, new_job_id, run_def, Ctx, JobCtl, OpDef};
use crate::bus;
use crate::resources::{Overrides, Policy, SessionScope};
use anyhow::{anyhow, Result};
use serde::Deserialize;
use serde_json::{json, Value};
use std::collections::VecDeque;
use std::sync::atomic::Ordering;
use std::sync::{Arc, Condvar, Mutex, Weak};
use std::time::{Duration, Instant};

pub const MAX_WAIT_MS: u64 = 25_000;

#[derive(Debug, Clone)]
pub enum JobState {
    Queued,
    Running,
    Done(Value),
    Failed(String),
    Cancelled,
}

impl JobState {
    pub fn name(&self) -> &'static str {
        match self {
            JobState::Queued => "queued",
            JobState::Running => "running",
            JobState::Done(_) => "done",
            JobState::Failed(_) => "failed",
            JobState::Cancelled => "cancelled",
        }
    }
    pub fn finished(&self) -> bool {
        !matches!(self, JobState::Queued | JobState::Running)
    }
}

pub struct Job {
    pub id: String,
    pub op: &'static str,
    pub owner_id: String,
    /// The definition the job runs (the one it was submitted with).
    def: &'static OpDef,
    pub ctl: JobCtl,
    pub out_dir: Option<String>,
    arguments: Mutex<Option<Value>>,
    /// Changed only by `JobManager::change`, which never leaves a finished state.
    state: Mutex<JobState>,
    /// Every state the job has been in, in order (`queued` first).
    history: Mutex<Vec<&'static str>>,
    created: Instant,
    started: Mutex<Option<Instant>>,
    ended: Mutex<Option<Instant>>,
    /// The `mem_guard` the job was submitted with: applied to everything it starts.
    pub mem_guard: Option<Policy>,
    /// `{waiting_on: "memory", ...}` while the job is queued behind the governor.
    waiting: Mutex<Option<Value>>,
    /// The governor's refusal (`guard::refusal_json`) when the job was refused.
    refusal: Mutex<Option<Value>>,
}

impl Job {
    pub fn state(&self) -> JobState {
        self.state.lock().unwrap_or_else(|p| p.into_inner()).clone()
    }

    /// The names of the states the job has been in, in order. A finished state is the last
    /// one: `running` never follows `cancelled`.
    pub fn history(&self) -> Vec<&'static str> {
        self.history.lock().unwrap_or_else(|p| p.into_inner()).clone()
    }

    /// The structured refusal, when the governor refused this job.
    pub fn refusal(&self) -> Option<Value> {
        self.refusal.lock().unwrap_or_else(|p| p.into_inner()).clone()
    }

    /// What a queued job is waiting for (`{"waiting_on": "memory", ...}`).
    pub fn waiting(&self) -> Option<Value> {
        self.waiting.lock().unwrap_or_else(|p| p.into_inner()).clone()
    }

    /// The job as `job_status` reports it.
    pub fn status(&self, with_result: bool, with_partial: bool) -> Value {
        let state = self.state();
        let prog = self.ctl.snapshot();
        let started = *self.started.lock().unwrap_or_else(|p| p.into_inner());
        let ended = *self.ended.lock().unwrap_or_else(|p| p.into_inner());
        let elapsed = match (started, ended) {
            (Some(s), Some(e)) => e.duration_since(s).as_secs_f64(),
            (Some(s), None) => s.elapsed().as_secs_f64(),
            _ => 0.0,
        };
        let mut v = json!({
            "job_id": self.id,
            "op": self.op,
            "state": state.name(),
            "progress": {"done": prog.done, "total": prog.total, "label": prog.label},
            "elapsed_s": elapsed,
            "queued_s": started.map(|s| s.duration_since(self.created).as_secs_f64()).unwrap_or_else(|| self.created.elapsed().as_secs_f64()),
        });
        if let Some(d) = &self.out_dir {
            v["out_dir"] = json!(d);
        }
        if let Some(p) = self.mem_guard {
            v["mem_guard"] = json!(p);
        }
        if matches!(state, JobState::Queued) {
            if let Some(w) = self.waiting() {
                for (k, x) in w.as_object().into_iter().flatten() {
                    v[k.as_str()] = x.clone();
                }
            }
        }
        if let Some(r) = self.refusal() {
            v["resource_refused"] = r;
        }
        if with_partial && !prog.partial.is_empty() && !matches!(state, JobState::Done(_)) {
            // (what the op said of the rows so far stands beside them: the eval's `best`)
            for (k, x) in prog.beside {
                v[k.as_str()] = x;
            }
            v["partial"] = Value::Array(prog.partial);
        }
        match state {
            JobState::Done(r) if with_result => v["result"] = r,
            JobState::Failed(e) => v["error"] = json!(e),
            _ => {}
        }
        v
    }
}

/// The `state` event of a job that starts to wait for memory: `queued`, with what its
/// status says of the wait (`waiting_on`, and `waiting_bytes`, `shortfall_bytes`,
/// `waiting_message` or `waiting_behind`).
fn waiting_event(mut waiting: Value) -> Value {
    waiting["state"] = json!(JobState::Queued.name());
    waiting
}

#[derive(Default)]
pub struct JobManager {
    jobs: Mutex<Vec<Arc<Job>>>,
    /// Jobs waiting for their reservation, in submit order. Only the head asks.
    queue: Mutex<VecDeque<String>>,
    /// Bumped whenever a job changes state or memory is released, to wake long polls and
    /// the head of the queue.
    changed: (Mutex<u64>, Condvar),
}

/// Sets the job's final state if its thread unwinds past the runner.
struct Finish {
    ctx: Arc<Ctx>,
    job: Arc<Job>,
}

impl Drop for Finish {
    fn drop(&mut self) {
        if !self.job.state().finished() {
            self.ctx.jobs.set_state(&self.job, JobState::Failed(format!("the operation panicked ({} did not finish)", self.job.op)));
        }
    }
}

impl JobManager {
    fn bump(&self) {
        *self.changed.0.lock().unwrap_or_else(|p| p.into_inner()) += 1;
        self.changed.1.notify_all();
    }

    /// Wakes waiting jobs and long polls (memory was released, or a policy changed).
    pub fn wake(&self) {
        self.bump();
    }

    /// The one place a job changes state. The check and the change happen under the state
    /// lock, so a cancel and a start that race are decided one way or the other, and a
    /// finished state is final: nothing follows `done`, `failed` or `cancelled`. `from` says
    /// which unfinished state the job may be in. Returns whether the state changed.
    fn change(&self, job: &Job, to: JobState, from: impl Fn(&JobState) -> bool) -> bool {
        {
            let mut state = job.state.lock().unwrap_or_else(|p| p.into_inner());
            if state.finished() || !from(&state) {
                return false;
            }
            let at = Instant::now();
            let now = Some(at);
            if to.finished() {
                *job.ended.lock().unwrap_or_else(|p| p.into_inner()) = now;
            } else if matches!(to, JobState::Running) {
                *job.started.lock().unwrap_or_else(|p| p.into_inner()) = now;
                job.ctl.mark_began(at);
            }
            job.history.lock().unwrap_or_else(|p| p.into_inner()).push(to.name());
            let name = to.name();
            *state = to;
            // how long the job has run: 0 as it begins, its whole time as it ends (a job
            // that ends without having run has none)
            let elapsed = job
                .started
                .lock()
                .unwrap_or_else(|p| p.into_inner())
                .map(|s| at.duration_since(s).as_secs_f64())
                .unwrap_or(0.0);
            // under the state lock, so the events of a job are in the order of its states
            job.ctl.publish("state", json!({"state": name, "elapsed_s": elapsed}));
        }
        self.bump();
        true
    }

    /// `queued -> running`, when the job's reservation has been granted. Refused when the
    /// job was cancelled meanwhile: `cancel` raises the flag and then sets a queued job
    /// `cancelled` under the same lock, so whichever of the two comes first, `running`
    /// never follows `cancelled`.
    fn start(&self, job: &Job) -> bool {
        self.change(job, JobState::Running, |s| matches!(s, JobState::Queued) && !job.ctl.cancelled())
    }

    /// Ends a job (`done`, `failed`, `cancelled`). A job that has already ended keeps the
    /// state it ended in.
    fn set_state(&self, job: &Job, s: JobState) {
        debug_assert!(s.finished());
        self.change(job, s, |_| true);
    }

    /// Jobs running now.
    pub fn running(&self) -> usize {
        self.jobs
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .iter()
            .filter(|j| matches!(j.state(), JobState::Running))
            .count()
    }

    /// Jobs queued behind the governor now.
    pub fn waiting(&self) -> usize {
        self.queue.lock().unwrap_or_else(|p| p.into_inner()).len()
    }

    fn leave_queue(&self, id: &str) {
        self.queue.lock().unwrap_or_else(|p| p.into_inner()).retain(|x| x != id);
        self.bump();
    }

    /// Starts a `Job`-kind op on its own thread and returns at once. The session scope is
    /// the one in force on the calling thread, else the context's. See `submit_in`. The
    /// job runs the definition it is given, registered in `OPS` or not.
    pub fn submit(&self, ctx: &Arc<Ctx>, op: &'static OpDef, arguments: Value) -> Arc<Job> {
        self.submit_in(ctx, op, arguments, guard::current().session)
    }

    /// As `submit`, on behalf of a session scope (an MCP connection). A job the governor
    /// says could never fit, even with nothing else reserved, comes back already `failed`,
    /// carrying the refusal (`Job::refusal`).
    pub fn submit_in(&self, ctx: &Arc<Ctx>, op: &'static OpDef, arguments: Value, session: Option<SessionScope>) -> Arc<Job> {
        let id = new_job_id(op.name);
        let owner_id = bus::caller()
            .map(|c| c.principal.id)
            .unwrap_or_else(|| "local".to_string());
        // an invalid mem_guard is reported by the op itself (a usage error)
        let mem_guard = arguments.get(crate::resources::OVERRIDE_FIELD).and_then(|v| guard::parse_policy(v).ok().flatten());
        let ov = Overrides { invocation: None, job: mem_guard, session: Some(session.unwrap_or_else(|| ctx.session.clone())) };
        let plan = guard::plan_for(ctx, op, &arguments);
        let job = Arc::new(Job {
            ctl: JobCtl::new(id.clone()).on_bus(&ctx.bus, bus::job_topic(&id)),
            id,
            op: op.name,
            owner_id,
            def: op,
            out_dir: super::run_ops::out_dir_of(&arguments),
            arguments: Mutex::new(Some(arguments)),
            state: Mutex::new(JobState::Queued),
            history: Mutex::new(vec![JobState::Queued.name()]),
            created: Instant::now(),
            started: Mutex::new(None),
            ended: Mutex::new(None),
            mem_guard,
            waiting: Mutex::new(None),
            refusal: Mutex::new(None),
        });
        job.ctl.set_overrides(ov.clone());
        job.ctl.set_prepaid();
        self.jobs.lock().unwrap_or_else(|p| p.into_inner()).push(job.clone());
        job.ctl.publish("state", json!({"state": JobState::Queued.name()}));
        // the caller of the call this job is submitted from, for the job's own thread; what
        // that thread publishes about its work (a model it loads) goes to the job's topic
        let frame = bus::CallFrame::current().map(|f| f.on_topic(bus::job_topic(&job.id)));

        // could it ever fit? Alone means: with nothing else pending on the books
        let verdict = ctx.governor.preflight(&plan, &ov);
        let report = verdict.report();
        if verdict.is_refuse() && report.shortfall_bytes.unwrap_or(0) > report.reserved_pending_bytes {
            *job.refusal.lock().unwrap_or_else(|p| p.into_inner()) = Some(guard::refusal_json(report));
            self.set_state(&job, JobState::Failed(format!("resource_refused: {}", report.message)));
            return job;
        }

        self.queue.lock().unwrap_or_else(|p| p.into_inner()).push_back(job.id.clone());
        let weak: Weak<Ctx> = Arc::downgrade(ctx);
        let job2 = job.clone();
        let spawned = std::thread::Builder::new().name(format!("job {}", job.id)).spawn(move || {
            let job = job2;
            // wait for the reservation, first come first served
            let mut admission_warning: Option<Value> = None;
            let (ctx, hold) = loop {
                let Some(ctx) = weak.upgrade() else { return };
                if job.ctl.cancelled() || job.state().finished() {
                    ctx.jobs.leave_queue(&job.id);
                    if !job.state().finished() {
                        ctx.jobs.set_state(&job, JobState::Cancelled);
                    }
                    return;
                }
                let head = ctx.jobs.queue.lock().unwrap_or_else(|p| p.into_inner()).front().map(|x| *x == job.id).unwrap_or(true);
                if head {
                    let adm = ctx.governor.admit(&plan, &ov);
                    if adm.admitted() {
                        if let crate::resources::Verdict::Warn { report } = &adm.verdict {
                            guard::warn_on(&ctx.bus, report);
                            admission_warning = serde_json::to_value(report).ok();
                        }
                        ctx.jobs.leave_queue(&job.id);
                        break (ctx, adm.reservations);
                    }
                    let r = adm.verdict.report();
                    let waiting = json!({"waiting_on": "memory", "waiting_bytes": r.needed_bytes, "shortfall_bytes": r.shortfall_bytes, "waiting_message": r.message});
                    let first = job.waiting.lock().unwrap_or_else(|p| p.into_inner()).replace(waiting.clone()).is_none();
                    if first {
                        // (the event says what the status says: what it waits for, and how much)
                        job.ctl.publish("state", waiting_event(waiting));
                        ctx.jobs.bump();
                    }
                } else if job.waiting.lock().unwrap_or_else(|p| p.into_inner()).is_none() {
                    let front_id = ctx.jobs.queue.lock().unwrap_or_else(|p| p.into_inner()).front().cloned();
                    let waiting = json!({"waiting_on": "memory", "waiting_behind": front_id});
                    *job.waiting.lock().unwrap_or_else(|p| p.into_inner()) = Some(waiting.clone());
                    job.ctl.publish("state", waiting_event(waiting));
                    ctx.jobs.bump();
                }
                let g = ctx.jobs.changed.0.lock().unwrap_or_else(|p| p.into_inner());
                let _ = ctx.jobs.changed.1.wait_timeout(g, Duration::from_millis(40)).unwrap_or_else(|p| p.into_inner());
            };
            *job.waiting.lock().unwrap_or_else(|p| p.into_inner()) = None;
            // queued -> running, unless a cancel arrived while the job was being admitted:
            // then the reservation goes back first and the job ends `cancelled` without
            // ever having been `running`
            if !ctx.jobs.start(&job) {
                drop(hold);
                ctx.jobs.set_state(&job, JobState::Cancelled);
                ctx.jobs.wake();
                return;
            }
            let finish = Finish { ctx: ctx.clone(), job: job.clone() };
            let _frame = frame.as_ref().map(|f| f.enter());
            let arguments = job.arguments.lock().unwrap_or_else(|p| p.into_inner()).take().unwrap_or(Value::Null);
            let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| run_def(&ctx, job.def, arguments, &job.ctl)));
            let state = match r {
                Ok(Ok(mut v)) => {
                    // the job was let in under `warn`: its result says so
                    if let (Some(w), Some(o)) = (admission_warning, v.as_object_mut()) {
                        o.entry("resource_warning").or_insert(w);
                    }
                    JobState::Done(v)
                }
                Ok(Err(e)) if is_cancelled(&e) || job.ctl.cancelled() => JobState::Cancelled,
                Ok(Err(e)) if is_bad_args(&e) => JobState::Failed(format!("invalid arguments: {e:#}")),
                Ok(Err(e)) => {
                    if let Some(a) = guard::refusal(&e) {
                        *job.refusal.lock().unwrap_or_else(|p| p.into_inner()) = Some(guard::refusal_json(a));
                        JobState::Failed(format!("resource_refused: {e:#}"))
                    } else {
                        JobState::Failed(format!("{e:#}"))
                    }
                }
                // the worker unwound: say what it said, and give everything back below
                Err(payload) => {
                    let what = payload.downcast_ref::<&str>().map(|s| s.to_string()).or_else(|| payload.downcast_ref::<String>().cloned());
                    JobState::Failed(match what {
                        Some(w) => format!("the operation panicked: {w}"),
                        None => "the operation panicked".into(),
                    })
                }
            };
            // give the memory back before anyone is told the job has ended
            drop(hold);
            ctx.jobs.set_state(&job, state);
            drop(finish);
        });
        if let Err(e) = spawned {
            self.leave_queue(&job.id);
            self.set_state(&job, JobState::Failed(format!("could not start a thread for the job: {e}")));
        }
        job
    }

    pub fn get(&self, id: &str) -> Option<Arc<Job>> {
        self.jobs.lock().unwrap_or_else(|p| p.into_inner()).iter().find(|j| j.id == id).cloned()
    }

    pub fn list(&self) -> Vec<Arc<Job>> {
        self.jobs.lock().unwrap_or_else(|p| p.into_inner()).clone()
    }

    /// Sets a job's cancel flag; a job still queued is cancelled on the spot. A job that
    /// is being admitted at this moment either is set `cancelled` here, and then never
    /// starts, or has just become `running`, and then notices the flag at its next check
    /// (`start`).
    pub fn cancel(&self, job: &Job) {
        job.ctl.cancel.store(true, Ordering::SeqCst);
        self.change(job, JobState::Cancelled, |s| matches!(s, JobState::Queued));
    }

    pub fn cancel_all(&self) {
        for j in self.list() {
            if !j.state().finished() {
                self.cancel(&j);
            }
        }
    }

    /// Blocks until the job has finished or `wait` has passed.
    pub fn wait(&self, job: &Job, wait: Duration) {
        let deadline = Instant::now() + wait;
        let mut g = self.changed.0.lock().unwrap_or_else(|p| p.into_inner());
        while !job.state().finished() {
            let now = Instant::now();
            if now >= deadline {
                break;
            }
            g = self
                .changed
                .1
                .wait_timeout(g, (deadline - now).min(Duration::from_millis(200)))
                .unwrap_or_else(|p| p.into_inner())
                .0;
        }
    }
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct JobStatusArgs {
    job_id: String,
    #[serde(default)]
    wait_ms: Option<u64>,
}

pub fn job_status_schema() -> Value {
    json!({
        "type": "object",
        "properties": {
            "job_id": {"type": "string", "description": "The job, as returned when it was submitted."},
            "wait_ms": {"type": "integer", "minimum": 0, "maximum": MAX_WAIT_MS, "default": 0, "description": "Long poll: return as soon as the job finishes, or after this many milliseconds (default 0)."}
        },
        "required": ["job_id"],
        "additionalProperties": false
    })
}

fn find(ctx: &Ctx, id: &str) -> Result<Arc<Job>> {
    ctx.jobs.get(id).ok_or_else(|| anyhow!("no job {id:?} in this process (jobs live as long as the server that started them)"))
}

pub fn job_status(ctx: &Ctx, a: Value, _ctl: &JobCtl) -> Result<Value> {
    let a: JobStatusArgs = args(a)?;
    let wait = a.wait_ms.unwrap_or(0);
    if wait > MAX_WAIT_MS {
        return Err(bad(format!("wait_ms is at most {MAX_WAIT_MS}")));
    }
    let job = find(ctx, &a.job_id)?;
    if wait > 0 {
        ctx.jobs.wait(&job, Duration::from_millis(wait));
    }
    Ok(ctx.finish("job_status", job.status(true, true), &[]))
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct JobCancelArgs {
    job_id: String,
}

pub fn job_cancel_schema() -> Value {
    json!({"type": "object", "properties": {"job_id": {"type": "string", "description": "The job to cancel."}}, "required": ["job_id"], "additionalProperties": false})
}

pub fn job_cancel(ctx: &Ctx, a: Value, _ctl: &JobCtl) -> Result<Value> {
    let a: JobCancelArgs = args(a)?;
    let job = find(ctx, &a.job_id)?;
    let (caller_id, is_admin) = match bus::caller() {
        Some(c) => (c.principal.id, c.principal.role == crate::auth::Role::Admin),
        None => ("local".to_string(), true),
    };
    if !is_admin && job.owner_id != caller_id {
        return Err(super::forbidden(format!(
            "cannot cancel job {} owned by another principal",
            job.id
        )));
    }
    ctx.jobs.cancel(&job);
    // a running job notices at its next step; give it a moment so the reply shows the outcome
    ctx.jobs.wait(&job, Duration::from_millis(1500));
    Ok(ctx.finish("job_cancel", job.status(false, true), &[]))
}

pub fn jobs_schema() -> Value {
    json!({"type": "object", "properties": {}, "additionalProperties": false})
}

pub fn jobs(ctx: &Ctx, a: Value, _ctl: &JobCtl) -> Result<Value> {
    if a.as_object().map(|o| !o.is_empty()).unwrap_or(!a.is_null()) {
        return Err(bad("jobs takes no arguments"));
    }
    let list: Vec<Value> = ctx.jobs.list().iter().map(|j| j.status(false, false)).collect();
    Ok(ctx.finish("jobs", json!({"jobs": list}), &[]))
}
