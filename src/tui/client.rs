//! The TUI's client of the bus: how the app calls an operation, and how it hears of what
//! happens. Supports both in-process `Ctx` (local mode) and authenticated `RemoteClient`
//! (network client mode via `tachibana --connect <url> --token <tok>`).

use super::View;
use anyhow::Result;
use serde_json::Value;
use std::cell::RefCell;
use std::sync::mpsc::{channel, Receiver, Sender};
use std::sync::Arc;
use std::time::Duration;
use tachibana::bus::{Caller, Event, Subscription};
use tachibana::client::RemoteClient;
use tachibana::ops::Ctx;

/// The name of this client on the bus: a process has one TUI. Runs and memory-guard scopes
/// belong to it and go with it (`Client::close`).
pub const CLIENT: &str = "tui";

/// The answer of a call that ran on a thread of its own.
pub struct Reply {
    /// The view that made the call; none: the shell.
    pub owner: Option<View>,
    /// What `spawn` returned.
    pub call_id: String,
    #[allow(dead_code)]
    pub op: String,
    /// The op's result, or its error (`tachibana::bus::error_kind` tells a refusal of the
    /// memory guard, a cancel, forbidden and wrong arguments apart).
    pub result: Result<Value>,
}

enum Backend {
    Local {
        ctx: Arc<Ctx>,
        events: Subscription,
    },
    Remote {
        remote: Arc<RemoteClient>,
        events: Receiver<Event>,
    },
}

pub struct Client {
    backend: Backend,
    caller: Caller,
    tx: Sender<Reply>,
    rx: Receiver<Reply>,
    /// The calls made on this thread (`call`) since the events were last read to their
    /// end: every event of such a call is on the stream already, and whoever made the
    /// call has its answer.
    here: RefCell<Vec<String>>,
}

impl Client {
    /// Local in-process client of a context.
    pub fn new(ctx: &Arc<Ctx>) -> Self {
        let (tx, rx) = channel();
        Self {
            backend: Backend::Local { ctx: ctx.clone(), events: ctx.bus.subscribe(None, &[]) },
            caller: Caller::tui(CLIENT),
            tx,
            rx,
            here: RefCell::new(Vec::new()),
        }
    }

    /// Authenticated network client talking to a remote `tachibana serve` daemon.
    pub fn remote(remote: Arc<RemoteClient>) -> Self {
        let (tx, rx) = channel();
        let events = remote.subscribe_events();
        Self {
            backend: Backend::Remote { remote, events },
            caller: Caller::tui(CLIENT),
            tx,
            rx,
            here: RefCell::new(Vec::new()),
        }
    }

    pub fn caller(&self, scope: Option<&str>) -> Caller {
        match scope {
            Some(label) => self.caller.clone().in_scope(label),
            None => self.caller.clone(),
        }
    }

    /// Calls an op synchronously on this thread and returns its answer.
    pub fn call(&self, scope: Option<&str>, op: &str, arguments: Value) -> Result<Value> {
        match &self.backend {
            Backend::Local { ctx, .. } => {
                let caller = self.caller(scope);
                let call_id = ctx.bus.new_call_id(&caller.client);
                self.here.borrow_mut().push(call_id.clone());
                ctx.call(&caller, &call_id, op, arguments)
            }
            Backend::Remote { remote, .. } => {
                let call_id = remote.new_call_id();
                self.here.borrow_mut().push(call_id.clone());
                remote.call_with_id(&call_id, scope, op, arguments)
            }
        }
    }

    pub fn made_here(&self, call_id: &str) -> bool {
        self.here.borrow().iter().any(|id| id == call_id)
    }

    /// Calls an op on a worker thread and returns its call id immediately.
    pub fn spawn(&self, owner: Option<View>, scope: Option<&str>, op: &str, arguments: Value) -> String {
        match &self.backend {
            Backend::Local { ctx, .. } => {
                let caller = self.caller(scope);
                let call_id = ctx.bus.new_call_id(&caller.client);
                let (tx, id, name) = (self.tx.clone(), call_id.clone(), op.to_string());
                match ctx.open_call(&caller, &call_id, op) {
                    Ok(call) => {
                        std::thread::spawn(move || {
                            let result = call.run(arguments);
                            let _ = tx.send(Reply { owner, call_id: id, op: name, result });
                        });
                    }
                    Err(e) => {
                        let _ = tx.send(Reply { owner, call_id: id, op: name, result: Err(e) });
                    }
                }
                call_id
            }
            Backend::Remote { remote, .. } => {
                let call_id = remote.new_call_id();
                let (tx, id, name) = (self.tx.clone(), call_id.clone(), op.to_string());
                let scope_owned = scope.map(str::to_string);
                let remote_bg = remote.clone();
                std::thread::spawn(move || {
                    let result = remote_bg.call_with_id(&id, scope_owned.as_deref(), &name, arguments);
                    let _ = tx.send(Reply { owner, call_id: id, op: name, result });
                });
                call_id
            }
        }
    }

    /// Stops a call in flight.
    pub fn cancel(&self, call_id: &str) -> bool {
        match &self.backend {
            Backend::Local { ctx, .. } => ctx.bus.cancel(call_id),
            Backend::Remote { remote, .. } => remote.cancel(call_id),
        }
    }

    /// The next event of the bus, if one is waiting.
    pub fn event(&mut self) -> Option<Event> {
        let ev = match &mut self.backend {
            Backend::Local { events, .. } => events.next(Duration::ZERO),
            Backend::Remote { events, .. } => events.try_recv().ok(),
        };
        if ev.is_none() {
            self.here.borrow_mut().clear();
        }
        ev
    }

    pub fn reply(&mut self) -> Option<Reply> {
        self.rx.try_recv().ok()
    }

    pub fn close(&self) {
        match &self.backend {
            Backend::Local { ctx, .. } => ctx.drop_client(&self.caller.client),
            Backend::Remote { remote, .. } => remote.close(),
        }
    }
}
