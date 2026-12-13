//! Continuous iteration-level batching scheduler (`BatchScheduler`) for concurrent
//! multi-request decode over [`Model`] (`Lain64`) and [`StandardTransformerArch`] (HF / GGUF).
//!
//! Admits queued requests up to `max_batch_size`, runs chunked GEMM `prefill` on entry,
//! executes one coalesced `step_batch` GEMM across all active decoding streams per tick,
//! and immediately evicts finished slots so waiting requests enter on the next tick.

use crate::arch::ArchSession;
use crate::backend::{default_backend, ComputeBackend};
use crate::capabilities::ExecutionPolicy;
use crate::model::{Model, QuantMode, Session};
use crate::sample::{Rng, SampleParams, Sampler};
use crate::transformer::{StandardTransformerArch, TransformerSession};
use std::collections::VecDeque;
use std::sync::Arc;

/// One generation request submitted to [`BatchScheduler`].
#[derive(Debug, Clone)]
pub struct BatchRequest {
    pub id: u64,
    pub prompt: Vec<u32>,
    pub max_tokens: usize,
    pub sample: SampleParams,
    pub seed: u64,
    pub stop_tokens: Vec<u32>,
}

/// Reason a batched sequence retired from its slot.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BatchStopReason {
    StopToken,
    MaxTokens,
    ContextFull,
}

/// Completed generation output for one request.
#[derive(Debug, Clone)]
pub struct BatchCompleted {
    pub id: u64,
    pub tokens: Vec<u32>,
    pub reason: BatchStopReason,
}

/// One step event emitted by [`BatchScheduler::tick`].
#[derive(Debug, Clone)]
pub enum BatchEvent {
    Token { id: u64, token: u32 },
    Finished(BatchCompleted),
}

enum EngineKind {
    Lain64 { model: Arc<Model>, quant: QuantMode },
    Transformer { model: Arc<StandardTransformerArch> },
}

enum ActiveSession {
    Lain64(Session),
    Transformer(TransformerSession),
}

impl ActiveSession {
    fn logits(&self) -> &[f32] {
        match self {
            ActiveSession::Lain64(s) => s.logits(),
            ActiveSession::Transformer(s) => s.logits(),
        }
    }
    fn remaining(&self) -> usize {
        match self {
            ActiveSession::Lain64(s) => s.remaining(),
            ActiveSession::Transformer(s) => s.remaining(),
        }
    }
}

struct Slot {
    req: BatchRequest,
    session: ActiveSession,
    rng: Rng,
    sampler: Sampler,
    generated: Vec<u32>,
}

/// Continuous iteration-level decode scheduler coalescing active sessions into batched GEMMs.
pub struct BatchScheduler {
    engine: EngineKind,
    backend: Arc<dyn ComputeBackend>,
    max_batch_size: usize,
    max_seq_len: usize,
    queue: VecDeque<BatchRequest>,
    active: Vec<Slot>,
    ticks: u64,
    coalesced_tokens: u64,
}

impl BatchScheduler {
    pub fn for_lain64(model: Arc<Model>, quant: QuantMode, max_batch_size: usize) -> Self {
        let max_seq_len = model.capacity();
        Self {
            engine: EngineKind::Lain64 { model, quant },
            backend: default_backend(),
            max_batch_size: max_batch_size.max(1),
            max_seq_len,
            queue: VecDeque::new(),
            active: Vec::new(),
            ticks: 0,
            coalesced_tokens: 0,
        }
    }

    pub fn for_transformer(model: Arc<StandardTransformerArch>, max_batch_size: usize) -> Self {
        let max_seq_len = model.cfg.max_seq_len;
        Self {
            engine: EngineKind::Transformer { model },
            backend: default_backend(),
            max_batch_size: max_batch_size.max(1),
            max_seq_len,
            queue: VecDeque::new(),
            active: Vec::new(),
            ticks: 0,
            coalesced_tokens: 0,
        }
    }

    pub fn with_backend(mut self, backend: Arc<dyn ComputeBackend>) -> Self {
        self.backend = backend;
        self
    }

    pub fn enqueue(&mut self, req: BatchRequest) {
        self.queue.push_back(req);
    }

    pub fn pending_count(&self) -> usize {
        self.queue.len()
    }

    pub fn active_count(&self) -> usize {
        self.active.len()
    }

    pub fn is_idle(&self) -> bool {
        self.queue.is_empty() && self.active.is_empty()
    }

    pub fn stats(&self) -> (u64, u64) {
        (self.ticks, self.coalesced_tokens)
    }

    /// Runs one iteration-level scheduling tick:
    /// 1. Admits waiting requests up to `max_batch_size` and prefills their prompts.
    /// 2. Samples next token for every active slot, retiring completed slots immediately.
    /// 3. Steps all continuing slots together via ONE coalesced `step_batch` GEMM!
    pub fn tick(&mut self) -> Vec<BatchEvent> {
        let mut events = Vec::new();

        // 1. Admit waiting requests into free slots and prefill via chunked GEMM.
        while self.active.len() < self.max_batch_size {
            let Some(req) = self.queue.pop_front() else { break };
            let cap = self.max_seq_len.max(req.prompt.len() + req.max_tokens + 1);
            let mut session = match &self.engine {
                EngineKind::Lain64 { model, quant } => {
                    let mut s = Session::with_backend(model.clone(), *quant, cap, self.backend.clone(), ExecutionPolicy::Fast);
                    let dropped = req.prompt.len().saturating_sub(cap.saturating_sub(1));
                    if !req.prompt[dropped..].is_empty() {
                        s.prefill(&req.prompt[dropped..]);
                    }
                    ActiveSession::Lain64(s)
                }
                EngineKind::Transformer { model } => {
                    let mut s = TransformerSession::new(model.clone(), cap, self.backend.clone(), ExecutionPolicy::Fast);
                    let dropped = req.prompt.len().saturating_sub(cap.saturating_sub(1));
                    if !req.prompt[dropped..].is_empty() {
                        s.prefill(&req.prompt[dropped..]);
                    }
                    ActiveSession::Transformer(s)
                }
            };
            let _ = &mut session;
            self.active.push(Slot {
                rng: Rng::new(req.seed),
                sampler: Sampler::default(),
                generated: Vec::new(),
                req,
                session,
            });
        }

        if self.active.is_empty() {
            return events;
        }
        self.ticks += 1;

        // 2. Sample next token for each active slot and separate continuing vs finished slots.
        let mut step_tokens = Vec::with_capacity(self.active.len());
        let mut keep = Vec::with_capacity(self.active.len());
        let slots = std::mem::take(&mut self.active);
        for mut slot in slots {
            if slot.req.max_tokens == 0 || slot.req.prompt.is_empty() {
                events.push(BatchEvent::Finished(BatchCompleted {
                    id: slot.req.id,
                    tokens: slot.generated,
                    reason: BatchStopReason::MaxTokens,
                }));
                continue;
            }
            let next_tok = slot.sampler.sample(slot.session.logits(), slot.req.sample, &mut slot.rng);
            slot.generated.push(next_tok);
            events.push(BatchEvent::Token { id: slot.req.id, token: next_tok });

            let hit_stop = slot.req.stop_tokens.contains(&next_tok);
            let hit_max = slot.generated.len() >= slot.req.max_tokens;
            let hit_ctx = slot.session.remaining() == 0;

            if hit_stop || hit_max || hit_ctx {
                let reason = if hit_stop {
                    BatchStopReason::StopToken
                } else if hit_max {
                    BatchStopReason::MaxTokens
                } else {
                    BatchStopReason::ContextFull
                };
                events.push(BatchEvent::Finished(BatchCompleted {
                    id: slot.req.id,
                    tokens: slot.generated,
                    reason,
                }));
            } else {
                step_tokens.push(next_tok);
                keep.push(slot);
            }
        }
        self.active = keep;

        // 3. Coalesced batched decode step across all continuing active sessions!
        if !self.active.is_empty() {
            self.coalesced_tokens += self.active.len() as u64;
            match &self.engine {
                EngineKind::Lain64 { .. } => {
                    let mut refs: Vec<&mut Session> = self
                        .active
                        .iter_mut()
                        .map(|s| match &mut s.session {
                            ActiveSession::Lain64(sess) => sess,
                            _ => unreachable!(),
                        })
                        .collect();
                    Session::step_batch(&mut refs, &step_tokens);
                }
                EngineKind::Transformer { .. } => {
                    let mut refs: Vec<&mut TransformerSession> = self
                        .active
                        .iter_mut()
                        .map(|s| match &mut s.session {
                            ActiveSession::Transformer(sess) => sess,
                            _ => unreachable!(),
                        })
                        .collect();
                    TransformerSession::step_batch(&mut refs, &step_tokens);
                }
            }
        }

        events
    }

    /// Drives the scheduler until all queued and active requests finish.
    pub fn run_all(&mut self) -> Vec<BatchCompleted> {
        let mut done = Vec::new();
        while !self.is_idle() {
            for ev in self.tick() {
                if let BatchEvent::Finished(c) = ev {
                    done.push(c);
                }
            }
        }
        done
    }
}
