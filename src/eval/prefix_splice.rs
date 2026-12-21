//! Warm-prefix state splicing & bit-exact isolated trial rollback for fast long-context evals.
//!
//! When evaluating many suffix arms, ablations, or steering interventions against a shared
//! prompt prefix, prefilling the prefix from scratch for every trial wastes `O(N * prefix_len)`
//! compute. This module prefills the shared prefix once into an immutable [`PrefixCheckpoint`],
//! forks an O(1) Copy-on-Write [`Session`] clone per [`TrialArm`], runs suffix scoring and
//! optional generation in isolation, and verifies that the checkpoint's bit-exact SHA-256 state
//! digest is untouched after every trial.

use crate::model::{Edit, Model, Probe, QuantMode, Session, Trace};
use crate::sample::{Rng, SampleParams, Sampler};
use crate::state::{LayerState, PagedKvLayer, RecurrentLayerState};
use anyhow::{bail, Result};
use serde::{Deserialize, Deserializer, Serialize, Serializer};
use sha2::{Digest, Sha256};
use std::sync::Arc;
use std::time::Instant;

/// JSON report schema version for warm-prefix splice evaluations.
pub const SCHEMA: &str = "tachibana/prefix-splice/v1";

mod f64_nan_as_null {
    use super::*;

    pub fn serialize<S: Serializer>(v: &f64, s: S) -> std::result::Result<S::Ok, S::Error> {
        if v.is_finite() {
            s.serialize_f64(*v)
        } else {
            s.serialize_none()
        }
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(d: D) -> std::result::Result<f64, D::Error> {
        let opt = Option::<f64>::deserialize(d)?;
        Ok(opt.unwrap_or(f64::NAN))
    }
}

/// Strictly deterministic argmax over a logit slice.
///
/// Selection rules:
/// 1. Among all finite values (`v.is_finite()`), picks the highest value; on an exact tie
///    (`v == best`, including `-0.0` vs `+0.0`), the **lowest** token index wins.
/// 2. `NaN` values are always ignored when any non-`NaN` value exists.
/// 3. If no finite values exist, prefers `+inf`, then `-inf` (lowest index on ties),
///    falling back to `0` for empty or all-`NaN` slices.
pub fn deterministic_argmax(logits: &[f32]) -> usize {
    let mut best_finite: Option<(usize, f32)> = None;
    for (idx, &v) in logits.iter().enumerate() {
        if v.is_finite() {
            match best_finite {
                None => best_finite = Some((idx, v)),
                Some((_, best_v)) if v > best_v => best_finite = Some((idx, v)),
                _ => {}
            }
        }
    }
    if let Some((idx, _)) = best_finite {
        return idx;
    }
    if let Some(idx) = logits.iter().position(|v| v.is_infinite() && v.is_sign_positive()) {
        return idx;
    }
    if let Some(idx) = logits.iter().position(|v| v.is_infinite() && v.is_sign_negative()) {
        return idx;
    }
    0
}

/// Computes a bit-exact SHA-256 hex digest of an `f32` slice (exact IEEE-754 bit patterns).
pub fn logits_sha256(logits: &[f32]) -> String {
    let mut hasher = Sha256::new();
    hasher.update(b"tachibana-logits-v1");
    hasher.update((logits.len() as u64).to_le_bytes());
    for &v in logits {
        hasher.update(v.to_bits().to_le_bytes());
    }
    crate::hash::hex(&hasher.finalize())
}

fn hash_kv_layer(hasher: &mut Sha256, kv: &PagedKvLayer) {
    hasher.update((kv.n_kv_heads as u64).to_le_bytes());
    hasher.update((kv.head_dim as u64).to_le_bytes());
    hasher.update((kv.len() as u64).to_le_bytes());
    let dtype_label = kv.dtype().label().as_bytes();
    hasher.update((dtype_label.len() as u64).to_le_bytes());
    hasher.update(dtype_label);
    for g in 0..kv.n_kv_heads {
        let (k, v) = kv.kv_slice(g);
        hasher.update((k.len() as u64).to_le_bytes());
        for &x in k {
            hasher.update(x.to_bits().to_le_bytes());
        }
        hasher.update((v.len() as u64).to_le_bytes());
        for &x in v {
            hasher.update(x.to_bits().to_le_bytes());
        }
    }
}

fn hash_recurrent_layer(hasher: &mut Sha256, rec: &RecurrentLayerState) {
    hasher.update((rec.step as u64).to_le_bytes());
    hasher.update((rec.conv_state.len() as u64).to_le_bytes());
    for &x in rec.conv_state.iter() {
        hasher.update(x.to_bits().to_le_bytes());
    }
    hasher.update((rec.ssm_state.len() as u64).to_le_bytes());
    for &x in rec.ssm_state.iter() {
        hasher.update(x.to_bits().to_le_bytes());
    }
}

/// Computes a bit-exact SHA-256 hex digest of a [`Session`]'s mutable inference state:
/// position, capacity, active top-k, logits buffer, and every layer's KV / recurrent state.
pub fn session_state_sha256(session: &Session) -> String {
    let mut hasher = Sha256::new();
    hasher.update(b"tachibana-session-state-v1");
    hasher.update((session.pos() as u64).to_le_bytes());
    hasher.update((session.capacity() as u64).to_le_bytes());
    hasher.update((session.top_k() as u64).to_le_bytes());

    let logits = session.logits();
    hasher.update((logits.len() as u64).to_le_bytes());
    for &v in logits {
        hasher.update(v.to_bits().to_le_bytes());
    }

    let layers = session.layer_states();
    hasher.update((layers.len() as u64).to_le_bytes());
    for st in layers {
        match st {
            LayerState::Kv(kv) => {
                hasher.update([0u8]);
                hash_kv_layer(&mut hasher, kv);
            }
            LayerState::Recurrent(rec) => {
                hasher.update([1u8]);
                hash_recurrent_layer(&mut hasher, rec);
            }
            LayerState::Hybrid { kv, recurrent } => {
                hasher.update([2u8]);
                hash_kv_layer(&mut hasher, kv);
                hash_recurrent_layer(&mut hasher, recurrent);
            }
        }
    }

    crate::hash::hex(&hasher.finalize())
}

fn validate_tokens(tokens: &[u32], vocab_size: usize, label: &str) -> Result<()> {
    for (i, &tok) in tokens.iter().enumerate() {
        if (tok as usize) >= vocab_size {
            bail!("{label}[{i}] token {tok} out of vocabulary (vocab_size={vocab_size})");
        }
    }
    Ok(())
}

/// Immutable warm-prefix session snapshot with its bit-exact SHA-256 state digest.
///
/// The internal [`Session`] is never mutated after capture; every trial arm receives an O(1)
/// Copy-on-Write [`Session::fork`] clone, and post-trial integrity is checked against
/// [`PrefixCheckpoint::state_sha256`].
pub struct PrefixCheckpoint {
    session: Session,
    prefix_tokens: Vec<u32>,
    prefix_len: usize,
    prefill_ms: f64,
    state_sha256: String,
}

impl PrefixCheckpoint {
    /// Prefills `prefix_tokens` once into a new [`Session`] using the model's default capacity.
    pub fn capture(model: Arc<Model>, quant: QuantMode, prefix_tokens: &[u32]) -> Result<Self> {
        let cap = model.capacity();
        Self::capture_with_capacity(model, quant, cap, prefix_tokens)
    }

    /// Prefills `prefix_tokens` once into a new [`Session`] with explicit KV capacity `capacity`.
    pub fn capture_with_capacity(model: Arc<Model>, quant: QuantMode, capacity: usize, prefix_tokens: &[u32]) -> Result<Self> {
        let session = Session::with_capacity(model, quant, capacity);
        Self::capture_from_session(session, prefix_tokens)
    }

    /// Resets `session` and prefills `prefix_tokens` once, preserving `session`'s configured
    /// quantization plan/grid, MoE `top_k`, execution policy, backend, and adapter.
    pub fn capture_from_session(mut session: Session, prefix_tokens: &[u32]) -> Result<Self> {
        let vocab_size = session.model.cfg.vocab_size;
        validate_tokens(prefix_tokens, vocab_size, "prefix_tokens")?;
        if prefix_tokens.len() > session.capacity() {
            bail!(
                "prefix length {} exceeds session capacity {}",
                prefix_tokens.len(),
                session.capacity()
            );
        }
        session.reset();
        let t0 = Instant::now();
        if !prefix_tokens.is_empty() {
            session.prefill(prefix_tokens);
        }
        let prefill_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let state_sha256 = session_state_sha256(&session);
        let prefix_len = prefix_tokens.len();
        Ok(Self {
            session,
            prefix_tokens: prefix_tokens.to_vec(),
            prefix_len,
            prefill_ms,
            state_sha256,
        })
    }

    /// Wraps an already-prefilled [`Session`] at `session.pos() == prefix_tokens.len()`.
    pub fn from_warm_session(session: Session, prefix_tokens: Vec<u32>, prefill_ms: f64) -> Result<Self> {
        if session.pos() != prefix_tokens.len() {
            bail!(
                "warm session pos {} does not match prefix_tokens len {}",
                session.pos(),
                prefix_tokens.len()
            );
        }
        let state_sha256 = session_state_sha256(&session);
        let prefix_len = prefix_tokens.len();
        Ok(Self {
            session,
            prefix_tokens,
            prefix_len,
            prefill_ms,
            state_sha256,
        })
    }

    /// Returns a bit-exact, Copy-on-Write isolated clone of the checkpoint session.
    ///
    /// Mutations in the returned [`Session`] trigger page-level CoW only on touched pages
    /// and can never modify the checkpoint's shared prefix state.
    pub fn fork_clean(&self) -> Session {
        self.session.fork()
    }

    /// Recomputes the checkpoint's SHA-256 digest and checks that it matches the captured
    /// digest and prefix position bit-for-bit.
    pub fn verify_isolation(&self) -> bool {
        self.session.pos() == self.prefix_len && session_state_sha256(&self.session) == self.state_sha256
    }

    /// Read-only access to the underlying warm checkpoint session.
    pub fn session(&self) -> &Session {
        &self.session
    }

    /// The exact token IDs prefilled into this checkpoint.
    pub fn prefix_tokens(&self) -> &[u32] {
        &self.prefix_tokens
    }

    /// Number of tokens in the shared prefix.
    pub fn prefix_len(&self) -> usize {
        self.prefix_len
    }

    /// Wall-clock milliseconds spent prefilling the shared prefix.
    pub fn prefill_ms(&self) -> f64 {
        self.prefill_ms
    }

    /// Bit-exact SHA-256 hex digest of the checkpoint's state at capture time.
    pub fn state_sha256(&self) -> &str {
        &self.state_sha256
    }

    /// Next-token logits right after the shared prefix.
    pub fn logits(&self) -> &[f32] {
        self.session.logits()
    }

    /// Maximum context positions supported by the checkpoint's session.
    pub fn capacity(&self) -> usize {
        self.session.capacity()
    }

    /// Remaining context positions available for suffix + generation tokens.
    pub fn remaining(&self) -> usize {
        self.session.remaining()
    }

    /// `(total_pages, shared_pages)` across all layers' paged KV caches.
    pub fn cow_stats(&self) -> (usize, usize) {
        self.session.cow_stats()
    }
}

/// Configuration for one isolated suffix trial arm run on top of a [`PrefixCheckpoint`].
///
/// Any attached `probe` / `edits` apply strictly to the suffix and generation steps of this
/// arm (`pos >= prefix_len`) and never leak back into the shared prefix checkpoint or sibling
/// arms.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TrialArm {
    /// Human-readable arm identifier (e.g. `"baseline"`, `"steer-pos"`, `"ablate-l0"`).
    pub id: String,
    /// Suffix token IDs evaluated on top of the warm prefix.
    pub suffix_tokens: Vec<u32>,
    /// Optional probe (captures and/or edits) attached only to this arm's forked session.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub probe: Option<Probe>,
    /// Optional activation/routing edits merged into this arm's probe (if any).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub edits: Vec<Edit>,
    /// Optional number of continuation tokens to generate after the suffix.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_gen_tokens: Option<usize>,
    /// Deterministic PRNG seed for sampled generation.
    #[serde(default)]
    pub seed: u64,
    /// Optional sampling temperature (`None` or `<= 0.0` uses deterministic tie-broken argmax).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub temperature: Option<f32>,
    /// Optional nucleus (`top_p`) cutoff for sampled generation (`None` or `>= 1.0` disables it).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub top_p: Option<f32>,
    /// When `true`, retain the full final logits vector in [`TrialArmResult::final_logits`].
    #[serde(default)]
    pub capture_final_logits: bool,
}

impl TrialArm {
    /// Creates a plain suffix-scoring arm with deterministic defaults.
    pub fn new(id: impl Into<String>, suffix_tokens: Vec<u32>) -> Self {
        Self {
            id: id.into(),
            suffix_tokens,
            probe: None,
            edits: Vec::new(),
            max_gen_tokens: None,
            seed: 0,
            temperature: None,
            top_p: None,
            capture_final_logits: false,
        }
    }

    pub fn with_probe(mut self, probe: Probe) -> Self {
        self.probe = Some(probe);
        self
    }

    pub fn with_edits(mut self, edits: Vec<Edit>) -> Self {
        self.edits = edits;
        self
    }

    pub fn with_max_gen_tokens(mut self, max_gen_tokens: usize) -> Self {
        self.max_gen_tokens = Some(max_gen_tokens);
        self
    }

    pub fn with_seed(mut self, seed: u64) -> Self {
        self.seed = seed;
        self
    }

    pub fn with_sampling(mut self, temperature: f32, top_p: f32) -> Self {
        self.temperature = Some(temperature);
        self.top_p = Some(top_p);
        self
    }

    pub fn with_capture_final_logits(mut self, capture: bool) -> Self {
        self.capture_final_logits = capture;
        self
    }

    fn effective_probe(&self) -> Option<Probe> {
        match (&self.probe, self.edits.is_empty()) {
            (Some(p), true) => Some(p.clone()),
            (Some(p), false) => {
                let mut merged = p.clone();
                merged.edits.extend(self.edits.iter().cloned());
                Some(merged)
            }
            (None, false) => Some(Probe::edits(self.edits.iter().cloned())),
            (None, true) => None,
        }
    }
}

/// Evaluation metrics and isolation proof for one [`TrialArm`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TrialArmResult {
    pub id: String,
    pub suffix_tokens_len: usize,
    pub tokens_scored: usize,
    /// Mean negative log-likelihood (nats) over scored suffix tokens (`NaN` if 0 tokens scored).
    #[serde(with = "f64_nan_as_null")]
    pub ce: f64,
    /// Perplexity `exp(ce)` (`NaN` if 0 tokens scored).
    #[serde(with = "f64_nan_as_null")]
    pub ppl: f64,
    /// Signed CE delta relative to the report's baseline arm (`arm.ce - baseline_ce`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub delta_ce: Option<f64>,
    /// Deterministic tie-broken argmax token ID on the final logits after `[prefix + suffix]`.
    pub top1_token: Option<u32>,
    /// Logit value of `top1_token`.
    pub top1_logit: Option<f32>,
    /// Count of scored suffix targets matching the deterministic argmax prediction.
    pub top1_hits: usize,
    /// Fraction of scored suffix targets matching the deterministic argmax prediction.
    pub top1_accuracy: Option<f64>,
    /// Bit-exact SHA-256 digest of the final logits buffer after `[prefix + suffix]`.
    pub final_logits_sha256: Option<String>,
    /// Optional full final logits vector (present when `TrialArm::capture_final_logits` is true).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub final_logits: Option<Vec<f32>>,
    /// Continuation tokens generated after the suffix (up to `max_gen_tokens`).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub generated_tokens: Vec<u32>,
    /// Probe traces captured during suffix stepping (populated only when probe captures sites).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub traces: Vec<Trace>,
    /// Wall-clock duration in milliseconds for this isolated trial arm.
    pub elapsed_ms: f64,
    /// `true` iff the shared [`PrefixCheckpoint`] SHA-256 digest was unchanged after the arm ran.
    pub isolation_verified: bool,
    /// Checkpoint SHA-256 digest observed immediately after this trial completed.
    pub post_trial_checkpoint_sha256: String,
}

/// Complete warm-prefix spliced evaluation report across one or more [`TrialArm`]s.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SpliceEvalReport {
    pub schema: String,
    pub prefix_tokens_len: usize,
    pub prefix_prefill_ms: f64,
    pub prefix_state_sha256: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub baseline_arm_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub baseline_ce: Option<f64>,
    pub arms: Vec<TrialArmResult>,
    /// Prefix token evaluations avoided by splicing: `(arms.len().saturating_sub(1)) * prefix_tokens_len`.
    pub total_tokens_saved: usize,
    /// Token-work ratio `(arms.len() * P + sum(S_i)) / (P + sum(S_i))` (`>= 1.0`).
    pub estimated_prefill_speedup: f64,
    /// `true` iff every arm verified bit-exact invariance of the shared prefix checkpoint.
    pub all_arms_isolated: bool,
}

impl SpliceEvalReport {
    /// Serializes this report as pretty-printed JSON.
    pub fn to_json(&self) -> String {
        serde_json::to_string_pretty(self).unwrap_or_else(|_| "{}".into())
    }
}

/// Executes isolated suffix trial arms against a single warm [`PrefixCheckpoint`].
pub struct WarmPrefixSplicer {
    checkpoint: PrefixCheckpoint,
}

impl WarmPrefixSplicer {
    /// Prefills `prefix_tokens` once using the model's default capacity.
    pub fn new(model: Arc<Model>, quant: QuantMode, prefix_tokens: &[u32]) -> Result<Self> {
        Ok(Self {
            checkpoint: PrefixCheckpoint::capture(model, quant, prefix_tokens)?,
        })
    }

    /// Prefills `prefix_tokens` once with an explicit KV cache capacity.
    pub fn with_capacity(model: Arc<Model>, quant: QuantMode, capacity: usize, prefix_tokens: &[u32]) -> Result<Self> {
        Ok(Self {
            checkpoint: PrefixCheckpoint::capture_with_capacity(model, quant, capacity, prefix_tokens)?,
        })
    }

    /// Resets `session` and prefills `prefix_tokens` once, preserving session configuration.
    pub fn from_session(session: Session, prefix_tokens: &[u32]) -> Result<Self> {
        Ok(Self {
            checkpoint: PrefixCheckpoint::capture_from_session(session, prefix_tokens)?,
        })
    }

    /// Constructs a splicer directly from an existing [`PrefixCheckpoint`].
    pub fn from_checkpoint(checkpoint: PrefixCheckpoint) -> Self {
        Self { checkpoint }
    }

    /// Read-only access to the underlying warm [`PrefixCheckpoint`].
    pub fn checkpoint(&self) -> &PrefixCheckpoint {
        &self.checkpoint
    }

    /// Consumes the splicer and returns its [`PrefixCheckpoint`].
    pub fn into_checkpoint(self) -> PrefixCheckpoint {
        self.checkpoint
    }

    /// Runs a single [`TrialArm`] on an isolated CoW fork of the warm prefix checkpoint and
    /// verifies that the checkpoint's bit-exact SHA-256 digest is unchanged afterward.
    pub fn run_arm(&self, arm: &TrialArm) -> Result<TrialArmResult> {
        let vocab_size = self.checkpoint.session().model.cfg.vocab_size;
        validate_tokens(&arm.suffix_tokens, vocab_size, &format!("arm '{}' suffix_tokens", arm.id))?;

        let prefix_len = self.checkpoint.prefix_len();
        let cap = self.checkpoint.capacity();
        if prefix_len + arm.suffix_tokens.len() > cap {
            bail!(
                "arm '{}' prefix ({}) + suffix ({}) exceeds session capacity ({})",
                arm.id,
                prefix_len,
                arm.suffix_tokens.len(),
                cap
            );
        }

        let t0 = Instant::now();
        let mut fork = self.checkpoint.fork_clean();
        let effective_probe = arm.effective_probe();
        let collect_traces = effective_probe
            .as_ref()
            .is_some_and(|p| !p.capture.is_empty() || !p.capture_ext.is_empty());
        if let Some(probe) = effective_probe {
            fork.set_probe(Some(probe));
        }

        let mut sampler = Sampler::default();
        let mut nll_sum = 0.0f64;
        let mut tokens_scored = 0usize;
        let mut top1_hits = 0usize;
        let mut traces = Vec::new();

        if prefix_len > 0 {
            for &tok in &arm.suffix_tokens {
                let logits = fork.logits();
                nll_sum += sampler.nll(logits, tok);
                if deterministic_argmax(logits) as u32 == tok {
                    top1_hits += 1;
                }
                tokens_scored += 1;
                fork.step(tok);
                if collect_traces {
                    traces.push(fork.take_trace());
                }
            }
        } else {
            for (i, &tok) in arm.suffix_tokens.iter().enumerate() {
                if i > 0 {
                    let logits = fork.logits();
                    nll_sum += sampler.nll(logits, tok);
                    if deterministic_argmax(logits) as u32 == tok {
                        top1_hits += 1;
                    }
                    tokens_scored += 1;
                }
                fork.step(tok);
                if collect_traces {
                    traces.push(fork.take_trace());
                }
            }
        }

        let (top1_token, top1_logit, final_logits_sha256, final_logits) = if fork.pos() > 0 && !fork.logits().is_empty() {
            let logits = fork.logits();
            let top1 = deterministic_argmax(logits);
            (
                Some(top1 as u32),
                Some(logits[top1]),
                Some(logits_sha256(logits)),
                arm.capture_final_logits.then(|| logits.to_vec()),
            )
        } else {
            (None, None, None, None)
        };

        let mut generated_tokens = Vec::new();
        if let Some(max_gen) = arm.max_gen_tokens {
            if max_gen > 0 && fork.pos() > 0 && !fork.logits().is_empty() {
                generated_tokens.reserve(max_gen);
                let mut rng = Rng::new(arm.seed);
                let temp = arm.temperature.unwrap_or(0.0);
                let top_p = arm.top_p.unwrap_or(1.0);
                for gen_idx in 0..max_gen {
                    let next_tok = if temp <= 0.0 {
                        deterministic_argmax(fork.logits()) as u32
                    } else {
                        sampler.sample(fork.logits(), SampleParams { temperature: temp, top_p }, &mut rng)
                    };
                    generated_tokens.push(next_tok);
                    if gen_idx + 1 < max_gen {
                        if fork.remaining() == 0 {
                            break;
                        }
                        fork.step(next_tok);
                    }
                }
            }
        }

        // Explicitly drop the trial fork before re-hashing the checkpoint so any CoW page
        // handles owned by the trial are released.
        drop(fork);

        let post_trial_checkpoint_sha256 = session_state_sha256(self.checkpoint.session());
        let isolation_verified = self.checkpoint.session().pos() == prefix_len
            && post_trial_checkpoint_sha256 == self.checkpoint.state_sha256();
        let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;

        let ce = if tokens_scored > 0 {
            nll_sum / tokens_scored as f64
        } else {
            f64::NAN
        };
        let ppl = ce.exp();
        let top1_accuracy = if tokens_scored > 0 {
            Some(top1_hits as f64 / tokens_scored as f64)
        } else {
            None
        };

        Ok(TrialArmResult {
            id: arm.id.clone(),
            suffix_tokens_len: arm.suffix_tokens.len(),
            tokens_scored,
            ce,
            ppl,
            delta_ce: None,
            top1_token,
            top1_logit,
            top1_hits,
            top1_accuracy,
            final_logits_sha256,
            final_logits,
            generated_tokens,
            traces,
            elapsed_ms,
            isolation_verified,
            post_trial_checkpoint_sha256,
        })
    }

    /// Evaluates every arm against the warm prefix checkpoint, using the first finite-CE arm
    /// as the baseline for per-arm `delta_ce`.
    pub fn evaluate(&self, arms: &[TrialArm]) -> Result<SpliceEvalReport> {
        self.build_report(arms, None)
    }

    /// Evaluates every arm against the warm prefix checkpoint, computing `delta_ce` against
    /// the arm with identifier `baseline_id`.
    pub fn evaluate_with_baseline(&self, arms: &[TrialArm], baseline_id: &str) -> Result<SpliceEvalReport> {
        self.build_report(arms, Some(baseline_id))
    }

    fn build_report(&self, arms: &[TrialArm], baseline_id: Option<&str>) -> Result<SpliceEvalReport> {
        let mut results = Vec::with_capacity(arms.len());
        for arm in arms {
            results.push(self.run_arm(arm)?);
        }

        let (baseline_arm_id, baseline_ce) = match baseline_id {
            Some(target_id) => {
                let Some(found) = results.iter().find(|r| r.id == target_id) else {
                    bail!("baseline arm '{target_id}' not found in trial arms");
                };
                let ce = found.ce.is_finite().then_some(found.ce);
                (Some(found.id.clone()), ce)
            }
            None => match results.iter().find(|r| r.ce.is_finite()) {
                Some(first) => (Some(first.id.clone()), Some(first.ce)),
                None => (results.first().map(|r| r.id.clone()), None),
            },
        };

        if let Some(base_ce) = baseline_ce {
            for r in &mut results {
                if r.ce.is_finite() {
                    r.delta_ce = Some(r.ce - base_ce);
                }
            }
        }

        let prefix_tokens_len = self.checkpoint.prefix_len();
        let n_arms = results.len();
        let total_tokens_saved = n_arms.saturating_sub(1) * prefix_tokens_len;
        let suffix_total: usize = results.iter().map(|r| r.suffix_tokens_len).sum();
        let estimated_prefill_speedup = if n_arms <= 1 || prefix_tokens_len == 0 {
            1.0
        } else {
            let unshared = (n_arms * prefix_tokens_len + suffix_total) as f64;
            let spliced = (prefix_tokens_len + suffix_total) as f64;
            if spliced > 0.0 {
                unshared / spliced
            } else {
                1.0
            }
        };
        let all_arms_isolated = results.iter().all(|r| r.isolation_verified);

        Ok(SpliceEvalReport {
            schema: SCHEMA.to_string(),
            prefix_tokens_len,
            prefix_prefill_ms: self.checkpoint.prefill_ms(),
            prefix_state_sha256: self.checkpoint.state_sha256().to_string(),
            baseline_arm_id,
            baseline_ce,
            arms: results,
            total_tokens_saved,
            estimated_prefill_speedup,
            all_arms_isolated,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::{Site, When};
    use crate::state::KV_PAGE_TOKENS;
    use std::path::{Path, PathBuf};

    fn fixture_model_dir(name: &str) -> PathBuf {
        Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("tests")
            .join("fixtures")
            .join("root_tiny")
            .join("models")
            .join(name)
    }

    fn load_fixture_model(name: &str) -> Arc<Model> {
        let dir = fixture_model_dir(name);
        Arc::new(Model::load(&dir).unwrap_or_else(|e| panic!("failed to load fixture '{name}': {e:#}")))
    }

    /// Reference from-scratch evaluation on a brand-new `Session` (no prefix sharing).
    fn eval_from_scratch(
        model: Arc<Model>,
        quant: QuantMode,
        prefix_tokens: &[u32],
        arm: &TrialArm,
    ) -> (f64, f64, Option<u32>, Option<Vec<f32>>, usize, Vec<u32>) {
        let cap = model.capacity();
        let mut s = Session::with_capacity(model, quant, cap);
        let mut sampler = Sampler::default();

        for &tok in prefix_tokens {
            s.step(tok);
        }

        if let Some(probe) = arm.effective_probe() {
            s.set_probe(Some(probe));
        }

        let mut nll_sum = 0.0f64;
        let mut scored = 0usize;
        let mut top1_hits = 0usize;

        if !prefix_tokens.is_empty() {
            for &tok in &arm.suffix_tokens {
                let logits = s.logits();
                nll_sum += sampler.nll(logits, tok);
                if deterministic_argmax(logits) as u32 == tok {
                    top1_hits += 1;
                }
                scored += 1;
                s.step(tok);
            }
        } else {
            for (i, &tok) in arm.suffix_tokens.iter().enumerate() {
                if i > 0 {
                    let logits = s.logits();
                    nll_sum += sampler.nll(logits, tok);
                    if deterministic_argmax(logits) as u32 == tok {
                        top1_hits += 1;
                    }
                    scored += 1;
                }
                s.step(tok);
            }
        }

        let (top1, final_logits) = if s.pos() > 0 && !s.logits().is_empty() {
            (Some(deterministic_argmax(s.logits()) as u32), Some(s.logits().to_vec()))
        } else {
            (None, None)
        };

        let mut generated = Vec::new();
        if let Some(max_gen) = arm.max_gen_tokens {
            if max_gen > 0 && s.pos() > 0 && !s.logits().is_empty() {
                let mut rng = Rng::new(arm.seed);
                let temp = arm.temperature.unwrap_or(0.0);
                let top_p = arm.top_p.unwrap_or(1.0);
                for gen_idx in 0..max_gen {
                    let next_tok = if temp <= 0.0 {
                        deterministic_argmax(s.logits()) as u32
                    } else {
                        sampler.sample(s.logits(), SampleParams { temperature: temp, top_p }, &mut rng)
                    };
                    generated.push(next_tok);
                    if gen_idx + 1 < max_gen {
                        if s.remaining() == 0 {
                            break;
                        }
                        s.step(next_tok);
                    }
                }
            }
        }

        let ce = if scored > 0 { nll_sum / scored as f64 } else { f64::NAN };
        let ppl = ce.exp();
        (ce, ppl, top1, final_logits, top1_hits, generated)
    }

    #[test]
    fn bit_exact_equivalence_across_kv_page_boundaries_and_quant_modes() {
        let model = load_fixture_model("tiny-dense");
        let vocab = model.cfg.vocab_size as u32;

        // Prefix crosses KV_PAGE_TOKENS (32) so both full shared pages and a partial tail page
        // exercise CoW page cloning during each isolated suffix fork.
        let prefix: Vec<u32> = (0..(KV_PAGE_TOKENS + 8)).map(|i| ((i * 13 + 3) as u32) % vocab).collect();
        let suffix_a: Vec<u32> = (0..12).map(|i| ((i * 29 + 7) as u32) % vocab).collect();
        let suffix_b: Vec<u32> = (0..18).map(|i| ((i * 37 + 19) as u32) % vocab).collect();

        for quant in [QuantMode::FP32, QuantMode::N64] {
            let splicer = WarmPrefixSplicer::new(model.clone(), quant, &prefix).unwrap();

            let arm_a = TrialArm::new("arm-a", suffix_a.clone())
                .with_max_gen_tokens(6)
                .with_seed(42)
                .with_capture_final_logits(true);
            let arm_b = TrialArm::new("arm-b", suffix_b.clone())
                .with_max_gen_tokens(6)
                .with_seed(1337)
                .with_sampling(0.8, 0.9)
                .with_capture_final_logits(true);

            let report = splicer.evaluate(&[arm_a.clone(), arm_b.clone()]).unwrap();
            assert_eq!(report.schema, SCHEMA);
            assert_eq!(report.prefix_tokens_len, prefix.len());
            assert_eq!(report.arms.len(), 2);
            assert!(report.all_arms_isolated);
            assert_eq!(report.total_tokens_saved, prefix.len());
            assert!(report.estimated_prefill_speedup > 1.0);
            assert_eq!(report.baseline_arm_id.as_deref(), Some("arm-a"));
            assert_eq!(report.baseline_ce.map(f64::to_bits), Some(report.arms[0].ce.to_bits()));
            assert_eq!(report.arms[0].delta_ce, Some(0.0));
            assert_eq!(
                report.arms[1].delta_ce.map(f64::to_bits),
                Some((report.arms[1].ce - report.arms[0].ce).to_bits())
            );

            for (arm, res) in [(&arm_a, &report.arms[0]), (&arm_b, &report.arms[1])] {
                let (ref_ce, ref_ppl, ref_top1, ref_logits, ref_hits, ref_gen) =
                    eval_from_scratch(model.clone(), quant, &prefix, arm);
                assert!(res.isolation_verified);
                assert_eq!(res.post_trial_checkpoint_sha256, report.prefix_state_sha256);
                assert_eq!(res.ce.to_bits(), ref_ce.to_bits(), "CE bit mismatch on {}", arm.id);
                assert_eq!(res.ppl.to_bits(), ref_ppl.to_bits(), "PPL bit mismatch on {}", arm.id);
                assert_eq!(res.top1_token, ref_top1, "top-1 mismatch on {}", arm.id);
                assert_eq!(res.top1_hits, ref_hits, "top-1 hits mismatch on {}", arm.id);
                assert_eq!(res.generated_tokens, ref_gen, "generated tokens mismatch on {}", arm.id);

                let spliced_logits = res.final_logits.as_ref().expect("captured logits");
                let ref_logits = ref_logits.expect("ref logits");
                assert_eq!(spliced_logits.len(), ref_logits.len());
                for (idx, (&a, &b)) in spliced_logits.iter().zip(ref_logits.iter()).enumerate() {
                    assert_eq!(
                        a.to_bits(),
                        b.to_bits(),
                        "logit[{idx}] bit mismatch on {} ({quant:?}): {a} vs {b}",
                        arm.id
                    );
                }
                assert_eq!(
                    res.final_logits_sha256.as_deref(),
                    Some(logits_sha256(&ref_logits).as_str())
                );
            }

            // Report must round-trip cleanly through serde_json.
            let roundtrip: SpliceEvalReport = serde_json::from_str(&report.to_json()).unwrap();
            assert_eq!(roundtrip.schema, SCHEMA);
            assert_eq!(roundtrip.prefix_state_sha256, report.prefix_state_sha256);
            assert_eq!(roundtrip.arms.len(), 2);
            assert!(roundtrip.all_arms_isolated);
        }
    }

    #[test]
    fn zero_cross_trial_bleed_under_heavy_edits_and_long_suffixes() {
        let model = load_fixture_model("tiny-dense");
        let vocab = model.cfg.vocab_size as u32;
        let dim = model.cfg.dim;

        // Shared prefix with partial page tail so Arm A mutates shared tail page via CoW.
        let prefix: Vec<u32> = (0..(KV_PAGE_TOKENS + 5)).map(|i| ((i * 11 + 2) as u32) % vocab).collect();
        let long_suffix_a: Vec<u32> = (0..(KV_PAGE_TOKENS + 10)).map(|i| ((i * 17 + 9) as u32) % vocab).collect();
        let suffix_b: Vec<u32> = (0..10).map(|i| ((i * 23 + 5) as u32) % vocab).collect();

        // Reference clean run of Arm B without Arm A ever existing.
        let clean_splicer = WarmPrefixSplicer::new(model.clone(), QuantMode::FP32, &prefix).unwrap();
        let arm_b = TrialArm::new("clean-arm-b", suffix_b.clone())
            .with_max_gen_tokens(5)
            .with_capture_final_logits(true);
        let expected_b = clean_splicer.run_arm(&arm_b).unwrap();

        // Now run heavy-mutation Arm A first, then Arm B on the same splicer.
        let splicer = WarmPrefixSplicer::new(model.clone(), QuantMode::FP32, &prefix).unwrap();
        let initial_sha = splicer.checkpoint().state_sha256().to_string();

        let steer_vec = vec![75.0f32; dim];
        let heavy_probe = Probe::capture([Site::ResidPost(0), Site::FinalNorm])
            .with_edit(Edit::add(Site::ResidPost(0), steer_vec, 1.0))
            .with_edit(Edit::zero(Site::FfnHidden(1), (0..32).collect()))
            .with_edit(Edit::scale(Site::ResidPost(2), 0, -50.0));
        let extra_edits = vec![Edit::Set {
            site: Site::Logits,
            index: 0,
            value: 1000.0,
            when: When::Always,
        }];

        let arm_a = TrialArm::new("mutating-arm-a", long_suffix_a)
            .with_probe(heavy_probe)
            .with_edits(extra_edits)
            .with_max_gen_tokens(8)
            .with_capture_final_logits(true);

        let report = splicer.evaluate(&[arm_a, arm_b]).unwrap();
        assert!(report.all_arms_isolated);
        assert_eq!(report.prefix_state_sha256, initial_sha);
        assert!(splicer.checkpoint().verify_isolation());

        // Arm A's forced logit edit must have actually taken effect on Arm A.
        assert_eq!(report.arms[0].top1_token, Some(0));
        assert_eq!(report.arms[0].traces.len(), KV_PAGE_TOKENS + 10);
        assert!(report.arms[0].isolation_verified);
        assert_eq!(report.arms[0].post_trial_checkpoint_sha256, initial_sha);

        // Arm B must be 100% bit-identical to the clean untouched run (zero cross-trial bleed).
        let actual_b = &report.arms[1];
        assert!(actual_b.isolation_verified);
        assert_eq!(actual_b.post_trial_checkpoint_sha256, initial_sha);
        assert_eq!(actual_b.ce.to_bits(), expected_b.ce.to_bits());
        assert_eq!(actual_b.ppl.to_bits(), expected_b.ppl.to_bits());
        assert_eq!(actual_b.top1_token, expected_b.top1_token);
        assert_eq!(actual_b.final_logits_sha256, expected_b.final_logits_sha256);
        assert_eq!(actual_b.generated_tokens, expected_b.generated_tokens);
        let a_logits = actual_b.final_logits.as_ref().unwrap();
        let e_logits = expected_b.final_logits.as_ref().unwrap();
        for (i, (&x, &y)) in a_logits.iter().zip(e_logits.iter()).enumerate() {
            assert_eq!(x.to_bits(), y.to_bits(), "cross-trial bleed at logit[{i}]");
        }
    }

    #[test]
    fn zero_cross_trial_bleed_with_moe_expert_routing_edits() {
        let model = load_fixture_model("tiny-moe");
        let vocab = model.cfg.vocab_size as u32;
        let prefix: Vec<u32> = (0..16).map(|i| ((i * 7 + 1) as u32) % vocab).collect();
        let suffix: Vec<u32> = (0..8).map(|i| ((i * 19 + 4) as u32) % vocab).collect();

        let splicer = WarmPrefixSplicer::new(model.clone(), QuantMode::FP32, &prefix).unwrap();
        let baseline_arm = TrialArm::new("baseline", suffix.clone()).with_capture_final_logits(true);
        let banned_arm = TrialArm::new("ban-expert-0", suffix.clone())
            .with_edits(vec![Edit::ban_experts(0, vec![0]), Edit::force_experts(1, vec![2, 3])])
            .with_capture_final_logits(true);
        let repeat_arm = TrialArm::new("repeat-baseline", suffix).with_capture_final_logits(true);

        let report = splicer
            .evaluate_with_baseline(&[baseline_arm, banned_arm, repeat_arm], "baseline")
            .unwrap();
        assert!(report.all_arms_isolated);
        assert_eq!(report.total_tokens_saved, 2 * prefix.len());
        assert_eq!(report.arms[0].ce.to_bits(), report.arms[2].ce.to_bits());
        assert_eq!(report.arms[0].final_logits_sha256, report.arms[2].final_logits_sha256);
        assert_eq!(report.arms[2].delta_ce, Some(0.0));
        // The MoE routing intervention should actually alter logits compared to baseline.
        assert_ne!(report.arms[0].final_logits_sha256, report.arms[1].final_logits_sha256);
    }

    #[test]
    fn deterministic_argmax_tie_breaks_lowest_index_and_ignores_nans() {
        // Exact tie -> lowest index wins.
        assert_eq!(deterministic_argmax(&[1.0, 3.5, 3.5, 3.5, 2.0]), 1);
        // Signed zero tie (-0.0 == +0.0) -> lowest index wins.
        assert_eq!(deterministic_argmax(&[-1.0, -0.0, 0.0, -2.0]), 1);
        // Negative finite ties -> lowest index wins.
        assert_eq!(deterministic_argmax(&[f32::NAN, -10.0, -5.0, -5.0, f32::NAN]), 2);
        // Leading / interspersed NaNs are safely ignored.
        assert_eq!(deterministic_argmax(&[f32::NAN, f32::NAN, 4.25, f32::NAN, 4.25]), 2);
        // Finite logits take precedence over non-finite +/-inf overflow values.
        assert_eq!(deterministic_argmax(&[f32::INFINITY, 2.0, 5.0, f32::NEG_INFINITY]), 2);
        // Fallback when no finite logits exist: +inf > -inf > NaN, lowest index on ties.
        assert_eq!(deterministic_argmax(&[f32::NAN, f32::NEG_INFINITY, f32::INFINITY, f32::INFINITY]), 2);
        assert_eq!(deterministic_argmax(&[f32::NAN, f32::NEG_INFINITY, f32::NEG_INFINITY]), 1);
        // All-NaN and empty slices are NaN-safe and return 0.
        assert_eq!(deterministic_argmax(&[f32::NAN, f32::NAN]), 0);
        assert_eq!(deterministic_argmax(&[]), 0);
    }

    #[test]
    fn handles_empty_prefix_empty_suffix_and_validation_errors() {
        let model = load_fixture_model("tiny-dense");
        let vocab = model.cfg.vocab_size as u32;

        // Empty prefix still matches from-scratch suffix scoring bit-for-bit.
        let suffix: Vec<u32> = (0..8).map(|i| ((i * 5 + 1) as u32) % vocab).collect();
        let empty_prefix_splicer = WarmPrefixSplicer::new(model.clone(), QuantMode::FP32, &[]).unwrap();
        let arm = TrialArm::new("no-prefix", suffix.clone()).with_capture_final_logits(true);
        let res = empty_prefix_splicer.run_arm(&arm).unwrap();
        let (ref_ce, ref_ppl, ref_top1, ref_logits, ref_hits, _) =
            eval_from_scratch(model.clone(), QuantMode::FP32, &[], &arm);
        assert_eq!(res.tokens_scored, suffix.len() - 1);
        assert_eq!(res.ce.to_bits(), ref_ce.to_bits());
        assert_eq!(res.ppl.to_bits(), ref_ppl.to_bits());
        assert_eq!(res.top1_token, ref_top1);
        assert_eq!(res.top1_hits, ref_hits);
        assert_eq!(res.final_logits.as_deref(), ref_logits.as_deref());

        // Empty suffix with generation works and serializes NaN CE cleanly as JSON null -> NaN.
        let splicer = WarmPrefixSplicer::new(model.clone(), QuantMode::FP32, &[1, 2, 3, 4]).unwrap();
        let gen_only = TrialArm::new("gen-only", vec![]).with_max_gen_tokens(4);
        let report = splicer.evaluate(&[gen_only]).unwrap();
        assert_eq!(report.arms[0].tokens_scored, 0);
        assert!(report.arms[0].ce.is_nan());
        assert!(report.arms[0].ppl.is_nan());
        assert_eq!(report.arms[0].generated_tokens.len(), 4);
        assert!(report.all_arms_isolated);
        let roundtrip: SpliceEvalReport = serde_json::from_str(&report.to_json()).unwrap();
        assert!(roundtrip.arms[0].ce.is_nan());
        assert!(roundtrip.arms[0].ppl.is_nan());

        // Out-of-vocab tokens and capacity overflow are cleanly rejected.
        assert!(WarmPrefixSplicer::new(model.clone(), QuantMode::FP32, &[vocab]).is_err());
        assert!(splicer.run_arm(&TrialArm::new("bad-tok", vec![vocab + 10])).is_err());
        assert!(splicer.run_arm(&TrialArm::new("too-long", vec![1; model.capacity()])).is_err());
        assert!(splicer.evaluate_with_baseline(&[], "missing").is_err());
    }
}
