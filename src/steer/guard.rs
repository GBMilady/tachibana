//! Lease-bounded bidirectional steering guard, 4-tier in-stream relief valve,
//! periodic token-loop alarm, windowed dual-label interoception, and hash-chained
//! `fsync`-ed fail-closed JSONL audit log.
//!
//! # Architecture
//!
//! 1. **Sparse Layer Mask & Consent Lease (`SteeringGuard`, `GuardPolicy`, `SteeringLease`)**:
//!    Enforces fail-closed invariants on every steering engage (explicit consent or
//!    `offline_eval`, relative-norm dose bounds `||αv|| / ||h_l||`, cumulative session
//!    dose ceiling, inter-engage cooldown, bounded lease TTL with clean auto-expiry,
//!    mutation kill-switch, Tier-4 session latch, and CAS epoch checking). When disarmed,
//!    paused, expired, or latched, `active_layer_mask()` returns an empty slice so the
//!    forward pass incurs zero extra operations.
//!
//! 2. **4-Tier Relief Valve & Auto-Loop Alarm (`ReliefValve`, `ReliefTier`, `ReliefEvent`)**:
//!    Monitors per-token turbulence, suppression gap, and a rolling token ring via
//!    [`detect_token_loop`] to escalate cleanly through:
//!    - Tier 1 (`Warn`): advisory flag only, no alpha reduction.
//!    - Tier 2 (`StepDown`): immediate 50% monotonic alpha reduction.
//!    - Tier 3 (`PauseHold`): zeroes steering for the remainder of the turn.
//!    - Tier 4 (`SessionLatch`): hard disarm + session latch requiring explicit admin reset.
//!
//! 3. **Windowed Interoception (`InteroceptionWindow`, `InteroceptionSnapshot`, `DualLabelMetric`)**:
//!    Aggregates activation telemetry over a rolling window (`min_window_tokens` default 8),
//!    emits `low_sample_warning` when undersampled, computes outlier-resistant statistics
//!    (median and trimmed mean) to prevent single-token spike over-reading, and attaches
//!    explicit dual-layer labels (`measurement_label` vs. `interpretation_label`) to every
//!    reported metric.
//!
//! 4. **Hash-Chained Audit Log (`HashChainAuditLog`, `AuditEntry`)**:
//!    Appends SHA-256 chained JSONL records with `fsync` (`File::sync_all`) and fail-closed
//!    semantics so disk/sync errors abort steering engagement before state mutation.

use anyhow::{anyhow, bail, Context, Result};
use chrono::{DateTime, Duration, Utc};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, HashMap, VecDeque};
use std::fs::{self, File, OpenOptions};
use std::io::{BufRead, BufReader, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, OnceLock};

/// Genesis `prev_sha256` anchor for the first entry of a hash-chained audit log.
pub const AUDIT_GENESIS_SHA256: &str =
    "0000000000000000000000000000000000000000000000000000000000000000";

/// Maximum permitted byte length of a single JSONL line during chain verification (1 MiB).
pub const MAX_AUDIT_LINE_BYTES: usize = 1024 * 1024;

/// Default minimum sample window before interoception readings are treated as stable.
pub const DEFAULT_MIN_WINDOW_TOKENS: usize = 8;

/// Default maximum period checked by [`detect_token_loop`].
pub const DEFAULT_MAX_LOOP_PERIOD: usize = 16;

// ============================================================================
// 1. Sparse Non-Contiguous Layer Mask & Consent Lease Guard
// ============================================================================

/// Policy invariants enforced fail-closed by [`SteeringGuard`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GuardPolicy {
    /// Minimum allowed relative norm dose `||αv|| / ||h_l||`.
    pub min_safe_dose: f64,
    /// Hard upper ceiling on relative norm dose `||αv|| / ||h_l||`.
    pub max_safe_dose: f64,
    /// Maximum cumulative dose allowed across a session.
    pub max_cumulative_dose: f64,
    /// Minimum elapsed seconds required between successive `engage` calls.
    pub cooldown_secs: u64,
    /// Maximum lease time-to-live in seconds.
    pub max_lease_secs: u64,
    /// Whether `offline_eval = true` may satisfy consent in lieu of interactive `consent_opt_in`.
    pub allow_offline_eval: bool,
    /// Whether negative `alpha` values are permitted (bidirectional steering).
    pub allow_negative_alpha: bool,
    /// When `true`, fail-closed operations require an attached audit log and any write/fsync failure aborts them.
    pub fail_closed_audit: bool,
}

impl Default for GuardPolicy {
    fn default() -> Self {
        Self {
            min_safe_dose: 0.01,
            max_safe_dose: 0.15,
            max_cumulative_dose: 0.50,
            cooldown_secs: 15,
            max_lease_secs: 300,
            allow_offline_eval: true,
            allow_negative_alpha: true,
            fail_closed_audit: true,
        }
    }
}

/// Computes the relative perturbation norm `||αv|| / ||h_l||`.
pub fn compute_rel_norm(alpha: f64, vector_l2: f64, residual_l2: f64) -> Result<f64> {
    if !alpha.is_finite() || !vector_l2.is_finite() || !residual_l2.is_finite() {
        bail!("non-finite input in relative norm calculation");
    }
    if vector_l2 < 0.0 {
        bail!("vector_l2 must be non-negative (got {vector_l2})");
    }
    if residual_l2 <= 0.0 {
        bail!("residual_l2 must be strictly positive (got {residual_l2})");
    }
    Ok((alpha.abs() * vector_l2) / residual_l2)
}

/// Request payload to engage a bounded steering lease.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EngageRequest {
    /// Human-readable label for the steering intervention.
    pub label: String,
    /// Sparse, possibly non-contiguous layer indices (e.g. `[15, 19, 23]`).
    pub layer_mask: Vec<usize>,
    /// Signed steering multiplier `α`.
    pub alpha: f64,
    /// Relative perturbation norm `||αv|| / ||h_l||`.
    pub rel_norm: f64,
    /// Explicit interactive opt-in consent.
    pub consent_opt_in: bool,
    /// Explicit offline evaluation mode (accepted when `policy.allow_offline_eval` is true).
    pub offline_eval: bool,
    /// Requested lease TTL in seconds (must satisfy `1 <= ttl_secs <= policy.max_lease_secs`).
    pub ttl_secs: u64,
    /// Whether this lease automatically disarms at turn completion.
    pub single_turn: bool,
    /// Audit reason recorded in the hash-chained log.
    pub reason: String,
    /// Optional CAS precondition: if `Some(e)`, engage fails unless `guard.steering_epoch() == e`.
    pub expected_epoch: Option<u64>,
}

impl EngageRequest {
    /// Builds an [`EngageRequest`] from explicit vector and residual L2 norms.
    #[allow(clippy::too_many_arguments)]
    pub fn from_norms(
        label: impl Into<String>,
        layer_mask: Vec<usize>,
        alpha: f64,
        vector_l2: f64,
        residual_l2: f64,
        consent_opt_in: bool,
        offline_eval: bool,
        ttl_secs: u64,
        single_turn: bool,
        reason: impl Into<String>,
    ) -> Result<Self> {
        let rel_norm = compute_rel_norm(alpha, vector_l2, residual_l2)?;
        Ok(Self {
            label: label.into(),
            layer_mask,
            alpha,
            rel_norm,
            consent_opt_in,
            offline_eval,
            ttl_secs,
            single_turn,
            reason: reason.into(),
            expected_epoch: None,
        })
    }
}

/// Active time-bounded steering lease granted by [`SteeringGuard`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SteeringLease {
    pub lease_id: String,
    pub epoch: u64,
    pub label: String,
    /// Normalized (sorted, deduplicated) sparse non-contiguous layer indices.
    pub layer_mask: Vec<usize>,
    /// Current active multiplier (monotonically reduced by Tier 2 `StepDown`).
    pub alpha: f64,
    /// Monotonic magnitude ceiling `|alpha| <= max_abs_alpha`.
    pub max_abs_alpha: f64,
    /// Relative norm dose `||αv|| / ||h_l||` validated at engage time.
    pub rel_norm: f64,
    pub consent_opt_in: bool,
    pub offline_eval: bool,
    pub single_turn: bool,
    /// Sticky Tier-3 pause flag for the remainder of the current turn.
    pub paused_tier3: bool,
    pub granted_at: DateTime<Utc>,
    pub ttl_secs: u64,
    pub expires_at: DateTime<Utc>,
}

impl SteeringLease {
    /// Returns `true` when the lease TTL has elapsed at `now`.
    pub fn is_expired(&self, now: DateTime<Utc>) -> bool {
        now >= self.expires_at
    }

    /// Remaining seconds before expiry (clamped at 0).
    pub fn remaining_secs(&self, now: DateTime<Utc>) -> u64 {
        let rem = (self.expires_at - now).num_seconds();
        if rem > 0 {
            rem as u64
        } else {
            0
        }
    }

    /// Returns `true` when this lease is active, unpaused, unexpired, and non-zero.
    pub fn is_effective_at(&self, now: DateTime<Utc>) -> bool {
        !self.paused_tier3
            && !self.is_expired(now)
            && !self.layer_mask.is_empty()
            && self.alpha != 0.0
    }
}

/// Fail-closed controller for lease-bounded sparse-layer steering.
#[derive(Debug)]
pub struct SteeringGuard {
    policy: GuardPolicy,
    /// Master kill-switch for steering mutation (`false` blocks all engages).
    pub steering_mutation_enabled: bool,
    /// Hard Tier-4 session latch; blocks all future engages until explicit admin reset.
    pub session_latched_tier4: bool,
    /// Monotonic state-transition counter for CAS and conflict detection.
    pub steering_epoch: u64,
    /// Cumulative relative-norm dose applied during this session.
    pub cumulative_dose: f64,
    last_engage_at: Option<DateTime<Utc>>,
    active_lease: Option<SteeringLease>,
    audit_log: Option<HashChainAuditLog>,
    audit_errors: u64,
    last_audit_warning: Option<String>,
}

impl SteeringGuard {
    /// Creates a new disarmed guard with `steering_mutation_enabled = true`.
    pub fn new(policy: GuardPolicy) -> Self {
        Self {
            policy,
            steering_mutation_enabled: true,
            session_latched_tier4: false,
            steering_epoch: 0,
            cumulative_dose: 0.0,
            last_engage_at: None,
            active_lease: None,
            audit_log: None,
            audit_errors: 0,
            last_audit_warning: None,
        }
    }

    /// Attaches a hash-chained JSONL audit log to this guard.
    pub fn with_audit_log(mut self, audit_log: HashChainAuditLog) -> Self {
        self.audit_log = Some(audit_log);
        self
    }

    /// Attaches (or replaces) the hash-chained JSONL audit log in place.
    pub fn attach_audit_log(&mut self, audit_log: HashChainAuditLog) {
        self.audit_log = Some(audit_log);
    }

    /// Returns `true` when a hash-chained JSONL audit log is attached.
    pub fn is_audit_attached(&self) -> bool {
        self.audit_log.is_some()
    }

    /// Returns the policy governing this guard.
    pub fn policy(&self) -> &GuardPolicy {
        &self.policy
    }

    /// Enables or disables steering mutations (kill-switch).
    /// Prefer [`Self::set_mutation_enabled_audited`] for audited admin state transitions.
    pub fn set_mutation_enabled(&mut self, enabled: bool) {
        let prev = self.steering_mutation_enabled;
        self.steering_mutation_enabled = enabled;
        self.record_audit_best_effort(
            "set_mutation_enabled",
            self.steering_epoch,
            serde_json::json!({
                "previous_enabled": prev,
                "enabled": enabled,
            }),
            Utc::now(),
        );
    }

    /// Enables or disables steering mutations (kill-switch) with hash-chain audit logging
    /// and monotonic epoch advancement.
    ///
    /// - **Disabling (`enabled == false`)** is an emergency kill-switch and MUST always flip
    ///   `steering_mutation_enabled` to `false` even if no audit log is attached or disk write
    ///   fails (recording `audit_errors` and returning `Ok(Some(warning))`).
    /// - **Enabling (`enabled == true`)** stays strictly fail-closed when
    ///   `policy.fail_closed_audit == true` and audit persistence fails.
    pub fn set_mutation_enabled_audited(
        &mut self,
        enabled: bool,
        admin_id: &str,
        reason: &str,
        now: DateTime<Utc>,
    ) -> Result<Option<String>> {
        if admin_id.trim().is_empty() {
            bail!("admin_id must be non-empty to change steering_mutation_enabled");
        }
        let prev = self.steering_mutation_enabled;
        let next_epoch = self.steering_epoch.saturating_add(1);
        let payload = serde_json::json!({
            "admin_id": admin_id,
            "previous_enabled": prev,
            "enabled": enabled,
            "reason": reason,
        });
        if !enabled {
            // Emergency kill-switch: ALWAYS flip steering mutation OFF first.
            self.steering_mutation_enabled = false;
            self.steering_epoch = next_epoch;
            let warning = self.record_audit_best_effort(
                "set_mutation_enabled",
                next_epoch,
                payload,
                now,
            );
            return Ok(warning);
        }
        self.record_audit_fail_closed("set_mutation_enabled", next_epoch, payload, now)?;
        self.steering_mutation_enabled = true;
        self.steering_epoch = next_epoch;
        self.last_audit_warning = None;
        Ok(None)
    }

    /// Returns the monotonic steering epoch counter.
    pub fn steering_epoch(&self) -> u64 {
        self.steering_epoch
    }

    /// Returns the active lease, if any (ignoring clock expiry; prefer [`Self::active_lease_at`]).
    pub fn active_lease(&self) -> Option<&SteeringLease> {
        self.active_lease.as_ref()
    }

    /// Returns the active lease if unexpired at `now`.
    pub fn active_lease_at(&self, now: DateTime<Utc>) -> Option<&SteeringLease> {
        self.active_lease.as_ref().filter(|l| !l.is_expired(now))
    }

    /// Returns the number of audit errors observed across fail-closed or best-effort writes.
    pub fn audit_errors(&self) -> u64 {
        self.audit_errors
    }

    /// Returns the most recent best-effort audit warning (e.g. when an emergency disarm or
    /// kill-switch succeeded while audit persistence was unavailable).
    pub fn last_audit_warning(&self) -> Option<&str> {
        self.last_audit_warning.as_deref()
    }

    /// Records a best-effort operational audit entry at the current steering epoch.
    pub fn record_op_audit(&mut self, action: &str, payload: serde_json::Value) -> Option<String> {
        self.record_audit_best_effort(action, self.steering_epoch, payload, Utc::now())
    }

    /// Returns the attached audit log, if any.
    pub fn audit_log(&self) -> Option<&HashChainAuditLog> {
        self.audit_log.as_ref()
    }

    /// Returns the sparse active layer mask at `Utc::now()`, or `&[]` when disarmed (0 extra ops).
    pub fn active_layer_mask(&self) -> &[usize] {
        self.active_layer_mask_at(Utc::now())
    }

    /// Returns the sparse active layer mask at `now`, or `&[]` when disarmed/paused/expired/latched.
    pub fn active_layer_mask_at(&self, now: DateTime<Utc>) -> &[usize] {
        if !self.steering_mutation_enabled || self.session_latched_tier4 {
            return &[];
        }
        match self.active_lease.as_ref() {
            Some(lease) if lease.is_effective_at(now) => &lease.layer_mask,
            _ => &[],
        }
    }

    /// Fast-path check for whether steering should be applied at `layer` at `now`.
    pub fn should_apply_layer(&self, layer: usize, now: DateTime<Utc>) -> bool {
        let mask = self.active_layer_mask_at(now);
        !mask.is_empty() && mask.binary_search(&layer).is_ok()
    }

    /// Effective steering multiplier at `Utc::now()` (`0.0` when disarmed/paused/expired/latched).
    pub fn effective_alpha(&self) -> f64 {
        self.effective_alpha_at(Utc::now())
    }

    /// Effective steering multiplier at `now` (`0.0` when disarmed/paused/expired/latched).
    pub fn effective_alpha_at(&self, now: DateTime<Utc>) -> f64 {
        if !self.steering_mutation_enabled || self.session_latched_tier4 {
            return 0.0;
        }
        match self.active_lease.as_ref() {
            Some(lease) if lease.is_effective_at(now) => lease.alpha,
            _ => 0.0,
        }
    }

    /// Returns `true` if a live, unpaused, unexpired steering lease is active at `now`.
    pub fn is_armed_at(&self, now: DateTime<Utc>) -> bool {
        !self.active_layer_mask_at(now).is_empty()
    }

    /// Auto-expires the active lease cleanly if `now >= expires_at`.
    /// Returns `Ok(true)` if a lease expired and was cleared.
    pub fn check_expiry(&mut self, now: DateTime<Utc>) -> Result<bool> {
        let expired_id = match self.active_lease.as_ref() {
            Some(lease) if lease.is_expired(now) => Some(lease.lease_id.clone()),
            _ => None,
        };
        if let Some(lease_id) = expired_id {
            let next_epoch = self.steering_epoch.saturating_add(1);
            self.active_lease = None;
            self.steering_epoch = next_epoch;
            self.record_audit_best_effort(
                "lease_expired",
                next_epoch,
                serde_json::json!({ "lease_id": lease_id }),
                now,
            );
            return Ok(true);
        }
        Ok(false)
    }

    /// Engages a steering lease at `Utc::now()`, enforcing all fail-closed invariants.
    pub fn engage(&mut self, req: EngageRequest) -> Result<SteeringLease> {
        self.engage_at(req, Utc::now())
    }

    /// Engages a steering lease at an explicit timestamp `now` (deterministic for testing).
    pub fn engage_at(&mut self, req: EngageRequest, now: DateTime<Utc>) -> Result<SteeringLease> {
        // First clear any already-expired lease cleanly.
        let _ = self.check_expiry(now)?;

        // Invariant 1: master mutation kill-switch.
        if !self.steering_mutation_enabled {
            self.record_audit_best_effort(
                "engage_rejected_mutation_disabled",
                self.steering_epoch,
                serde_json::json!({ "label": req.label }),
                now,
            );
            bail!("steering_mutation_enabled is false; steering engage blocked");
        }

        // Invariant 2: Tier-4 session latch.
        if self.session_latched_tier4 {
            self.record_audit_best_effort(
                "engage_rejected_tier4_latched",
                self.steering_epoch,
                serde_json::json!({ "label": req.label }),
                now,
            );
            bail!("session_latched_tier4 is active; explicit human/admin reset required before re-engage");
        }

        // Invariant 3: sticky Tier-3 pause must be explicitly cleared before re-engage.
        if self.active_lease.as_ref().is_some_and(|l| l.paused_tier3) {
            self.record_audit_best_effort(
                "engage_rejected_tier3_paused",
                self.steering_epoch,
                serde_json::json!({ "label": req.label }),
                now,
            );
            bail!("active lease is in Tier-3 PauseHold; disarm or end turn before re-engaging");
        }

        // Invariant 4: optional CAS epoch check.
        if let Some(expected) = req.expected_epoch {
            if expected != self.steering_epoch {
                self.record_audit_best_effort(
                    "engage_rejected_epoch_conflict",
                    self.steering_epoch,
                    serde_json::json!({
                        "expected_epoch": expected,
                        "actual_epoch": self.steering_epoch,
                    }),
                    now,
                );
                bail!(
                    "steering_epoch conflict: expected {}, current is {}",
                    expected,
                    self.steering_epoch
                );
            }
        }

        // Invariant 5: consent opt-in (or explicit offline_eval when permitted).
        let consent_ok = req.consent_opt_in || (req.offline_eval && self.policy.allow_offline_eval);
        if !consent_ok {
            self.record_audit_best_effort(
                "engage_rejected_missing_consent",
                self.steering_epoch,
                serde_json::json!({
                    "label": req.label,
                    "consent_opt_in": req.consent_opt_in,
                    "offline_eval": req.offline_eval,
                }),
                now,
            );
            bail!("consent_opt_in must be true (or offline_eval enabled) to engage steering");
        }

        // Invariant 6: sparse non-contiguous layer mask must be non-empty.
        let mut layer_mask = req.layer_mask;
        layer_mask.sort_unstable();
        layer_mask.dedup();
        if layer_mask.is_empty() {
            bail!("layer_mask must contain at least one layer index");
        }

        // Invariant 7: finite alpha & sign policy, plus rel_norm within [min_safe_dose, max_safe_dose].
        if !req.alpha.is_finite() || req.alpha == 0.0 {
            bail!("alpha must be finite and non-zero (got {})", req.alpha);
        }
        if req.alpha < 0.0 && !self.policy.allow_negative_alpha {
            bail!("negative alpha ({}) is disallowed by guard policy", req.alpha);
        }
        if !req.rel_norm.is_finite() || req.rel_norm < 0.0 {
            bail!("rel_norm must be finite and non-negative (got {})", req.rel_norm);
        }
        if req.rel_norm < self.policy.min_safe_dose || req.rel_norm > self.policy.max_safe_dose {
            self.record_audit_best_effort(
                "engage_rejected_dose_bounds",
                self.steering_epoch,
                serde_json::json!({
                    "label": req.label,
                    "rel_norm": req.rel_norm,
                    "min_safe_dose": self.policy.min_safe_dose,
                    "max_safe_dose": self.policy.max_safe_dose,
                }),
                now,
            );
            bail!(
                "rel_norm {:.4} outside safe dose window [{:.4}, {:.4}]",
                req.rel_norm,
                self.policy.min_safe_dose,
                self.policy.max_safe_dose
            );
        }

        // Invariant 8: cumulative session dose ceiling.
        let projected_dose = self.cumulative_dose + req.rel_norm;
        if projected_dose > self.policy.max_cumulative_dose + 1e-9 {
            self.record_audit_best_effort(
                "engage_rejected_cumulative_cap",
                self.steering_epoch,
                serde_json::json!({
                    "label": req.label,
                    "cumulative_dose": self.cumulative_dose,
                    "requested_dose": req.rel_norm,
                    "max_cumulative_dose": self.policy.max_cumulative_dose,
                }),
                now,
            );
            bail!(
                "cumulative dose {:.4} + {:.4} exceeds max_cumulative_dose {:.4}",
                self.cumulative_dose,
                req.rel_norm,
                self.policy.max_cumulative_dose
            );
        }

        // Invariant 9: lease TTL ceiling.
        if req.ttl_secs == 0 || req.ttl_secs > self.policy.max_lease_secs {
            self.record_audit_best_effort(
                "engage_rejected_ttl",
                self.steering_epoch,
                serde_json::json!({
                    "label": req.label,
                    "ttl_secs": req.ttl_secs,
                    "max_lease_secs": self.policy.max_lease_secs,
                }),
                now,
            );
            bail!(
                "ttl_secs {} outside permitted bounds 1..={}",
                req.ttl_secs,
                self.policy.max_lease_secs
            );
        }

        // Invariant 10: inter-engage cooldown.
        if let Some(prev) = self.last_engage_at {
            let elapsed = now - prev;
            let required = Duration::seconds(self.policy.cooldown_secs as i64);
            if elapsed < required {
                let remaining = (required - elapsed).num_seconds().max(1);
                self.record_audit_best_effort(
                    "engage_rejected_cooldown",
                    self.steering_epoch,
                    serde_json::json!({
                        "label": req.label,
                        "cooldown_remaining_secs": remaining,
                    }),
                    now,
                );
                bail!(
                    "cooldown active: {}s remaining before next steering engage",
                    remaining
                );
            }
        }

        let next_epoch = self.steering_epoch.saturating_add(1);
        let lease_id = format!("lease-{next_epoch}-{}", now.timestamp_millis());
        let expires_at = now + Duration::seconds(req.ttl_secs as i64);

        let lease = SteeringLease {
            lease_id,
            epoch: next_epoch,
            label: req.label,
            layer_mask,
            alpha: req.alpha,
            max_abs_alpha: req.alpha.abs(),
            rel_norm: req.rel_norm,
            consent_opt_in: req.consent_opt_in,
            offline_eval: req.offline_eval,
            single_turn: req.single_turn,
            paused_tier3: false,
            granted_at: now,
            ttl_secs: req.ttl_secs,
            expires_at,
        };

        // Fail-closed audit preflight write BEFORE mutating live steering state!
        let audit_payload = serde_json::json!({
            "lease_id": lease.lease_id,
            "label": lease.label,
            "layer_mask": lease.layer_mask,
            "alpha": lease.alpha,
            "rel_norm": lease.rel_norm,
            "cumulative_dose_after": projected_dose,
            "consent_opt_in": lease.consent_opt_in,
            "offline_eval": lease.offline_eval,
            "single_turn": lease.single_turn,
            "ttl_secs": lease.ttl_secs,
            "reason": req.reason,
        });
        self.record_audit_fail_closed("engage", next_epoch, audit_payload, now)?;

        // Commit state transition only after audit succeeded.
        self.steering_epoch = next_epoch;
        self.cumulative_dose = projected_dose;
        self.last_engage_at = Some(now);
        self.active_lease = Some(lease.clone());
        Ok(lease)
    }

    /// Cleanly disarms any active lease (clearing the layer mask to empty).
    pub fn disarm(&mut self, reason: &str) -> Result<()> {
        self.disarm_at(reason, Utc::now())
    }

    /// Cleanly disarms any active lease at an explicit timestamp `now`.
    pub fn disarm_at(&mut self, reason: &str, now: DateTime<Utc>) -> Result<()> {
        let prev_id = self.active_lease.as_ref().map(|l| l.lease_id.clone());
        let next_epoch = self.steering_epoch.saturating_add(1);
        self.active_lease = None;
        self.steering_epoch = next_epoch;
        self.record_audit_best_effort(
            "disarm",
            next_epoch,
            serde_json::json!({ "previous_lease_id": prev_id, "reason": reason }),
            now,
        );
        Ok(())
    }

    /// Ends the current turn: disarms single-turn leases and clears sticky Tier-3 pauses.
    pub fn end_turn(&mut self, now: DateTime<Utc>) -> Result<()> {
        let should_clear = self
            .active_lease
            .as_ref()
            .is_some_and(|l| l.single_turn || l.paused_tier3 || l.is_expired(now));
        if should_clear {
            self.disarm_at("turn_end", now)?;
        }
        Ok(())
    }

    /// Tier 2 relief action: immediately cuts active `alpha` by 50% monotonically.
    pub fn step_down(&mut self, reason: &str, now: DateTime<Utc>) -> Result<f64> {
        let _ = self.check_expiry(now)?;
        let Some(lease) = self.active_lease.as_mut() else {
            return Ok(0.0);
        };
        let old_alpha = lease.alpha;
        let new_alpha = old_alpha * 0.5;
        lease.alpha = new_alpha;
        lease.max_abs_alpha = new_alpha.abs().min(lease.max_abs_alpha);
        let lease_id = lease.lease_id.clone();

        let next_epoch = self.steering_epoch.saturating_add(1);
        self.steering_epoch = next_epoch;
        self.record_audit_best_effort(
            "relief_tier2_step_down",
            next_epoch,
            serde_json::json!({
                "lease_id": lease_id,
                "old_alpha": old_alpha,
                "new_alpha": new_alpha,
                "reason": reason,
            }),
            now,
        );
        Ok(new_alpha)
    }

    /// Tier 3 relief action: sets active steering to 0 and pauses for remainder of turn.
    pub fn pause_hold(&mut self, reason: &str, now: DateTime<Utc>) -> Result<()> {
        let next_epoch = self.steering_epoch.saturating_add(1);
        let lease_id = if let Some(lease) = self.active_lease.as_mut() {
            lease.alpha = 0.0;
            lease.max_abs_alpha = 0.0;
            lease.paused_tier3 = true;
            Some(lease.lease_id.clone())
        } else {
            None
        };
        self.steering_epoch = next_epoch;
        self.record_audit_best_effort(
            "relief_tier3_pause_hold",
            next_epoch,
            serde_json::json!({
                "lease_id": lease_id,
                "reason": reason,
            }),
            now,
        );
        Ok(())
    }

    /// Tier 4 relief action: hard disarm + sets `session_latched_tier4 = true`.
    pub fn latch_tier4(&mut self, reason: &str, now: DateTime<Utc>) -> Result<()> {
        let prev_id = self.active_lease.as_ref().map(|l| l.lease_id.clone());
        let next_epoch = self.steering_epoch.saturating_add(1);
        self.active_lease = None;
        self.session_latched_tier4 = true;
        self.steering_epoch = next_epoch;
        self.record_audit_best_effort(
            "relief_tier4_session_latch",
            next_epoch,
            serde_json::json!({
                "previous_lease_id": prev_id,
                "reason": reason,
            }),
            now,
        );
        Ok(())
    }

    /// Explicit human/admin reset required to clear a Tier-4 session latch.
    pub fn admin_reset_tier4_latch(
        &mut self,
        admin_id: &str,
        reason: &str,
        now: DateTime<Utc>,
    ) -> Result<()> {
        if admin_id.trim().is_empty() {
            bail!("admin_id must be non-empty to reset Tier-4 session latch");
        }
        if reason.trim().is_empty() {
            bail!("reason must be non-empty to reset Tier-4 session latch");
        }
        let next_epoch = self.steering_epoch.saturating_add(1);
        self.record_audit_fail_closed(
            "admin_reset_tier4_latch",
            next_epoch,
            serde_json::json!({
                "admin_id": admin_id,
                "reason": reason,
            }),
            now,
        )?;
        self.session_latched_tier4 = false;
        self.steering_epoch = next_epoch;
        Ok(())
    }

    /// Applies a [`ReliefEvent`] emitted by [`ReliefValve`] directly to this guard.
    pub fn apply_relief(&mut self, event: &ReliefEvent, now: DateTime<Utc>) -> Result<()> {
        match event.tier {
            ReliefTier::Warn => {
                self.record_audit_best_effort(
                    "relief_tier1_warn",
                    self.steering_epoch,
                    serde_json::json!({
                        "reason": event.reason,
                        "turbulence": event.turbulence,
                        "suppression_gap": event.suppression_gap,
                        "detected_period": event.detected_period,
                    }),
                    now,
                );
                Ok(())
            }
            ReliefTier::StepDown => {
                let _ = self.step_down(&event.reason, now)?;
                Ok(())
            }
            ReliefTier::PauseHold => self.pause_hold(&event.reason, now),
            ReliefTier::SessionLatch => self.latch_tier4(&event.reason, now),
        }
    }

    /// Convenience helper: feeds a token into `valve` and immediately applies any triggered relief tier.
    pub fn observe_token(
        &mut self,
        valve: &mut ReliefValve,
        token_id: u32,
        turbulence: f64,
        suppression_gap: f64,
        now: DateTime<Utc>,
    ) -> Result<Option<ReliefEvent>> {
        let _ = self.check_expiry(now)?;
        let event = valve.observe_at(token_id, turbulence, suppression_gap, now);
        if let Some(ref ev) = event {
            self.apply_relief(ev, now)?;
        }
        Ok(event)
    }

    fn record_audit_fail_closed(
        &mut self,
        action: &str,
        epoch: u64,
        payload: serde_json::Value,
        now: DateTime<Utc>,
    ) -> Result<()> {
        match self.audit_log.as_mut() {
            Some(log) => {
                let fail_closed = self.policy.fail_closed_audit || log.fail_closed;
                if let Err(err) = log.append_at(action, epoch, payload, now) {
                    self.audit_errors += 1;
                    self.last_audit_warning =
                        Some(format!("audit write failed for {action:?}: {err:#}"));
                    if fail_closed {
                        return Err(err).context("fail-closed audit write aborted operation");
                    }
                } else {
                    self.last_audit_warning = None;
                }
                Ok(())
            }
            None => {
                if self.policy.fail_closed_audit {
                    self.audit_errors += 1;
                    let msg = format!(
                        "fail-closed audit required for {action:?}, but no HashChainAuditLog is attached to SteeringGuard"
                    );
                    self.last_audit_warning = Some(msg.clone());
                    bail!("{msg}");
                }
                Ok(())
            }
        }
    }

    fn record_audit_best_effort(
        &mut self,
        action: &str,
        epoch: u64,
        payload: serde_json::Value,
        now: DateTime<Utc>,
    ) -> Option<String> {
        let warning = match self.audit_log.as_mut() {
            Some(log) => match log.append_at(action, epoch, payload, now) {
                Ok(_) => None,
                Err(err) => {
                    self.audit_errors += 1;
                    Some(format!(
                        "audit write failed for {action:?} (safety state still applied): {err:#}"
                    ))
                }
            },
            None => {
                if self.policy.fail_closed_audit {
                    self.audit_errors += 1;
                    Some(format!(
                        "no HashChainAuditLog attached for {action:?} (safety state still applied)"
                    ))
                } else {
                    None
                }
            }
        };
        self.last_audit_warning = warning.clone();
        warning
    }
}

// ============================================================================
// 2. In-Stream 4-Tier Relief Valve & Auto-Loop Alarm
// ============================================================================

/// Four-tier monotonic relief escalation ladder.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ReliefTier {
    /// Tier 1: advisory telemetry flag; no alpha reduction.
    Warn = 1,
    /// Tier 2: immediate 50% monotonic alpha cut.
    StepDown = 2,
    /// Tier 3: zero active steering (disarm/pause for remainder of turn).
    PauseHold = 3,
    /// Tier 4: hard disarm + session latch requiring explicit human/admin reset.
    SessionLatch = 4,
}

/// Threshold configuration for [`ReliefValve`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ReliefConfig {
    pub warn_turbulence: f64,
    pub step_down_turbulence: f64,
    pub pause_turbulence: f64,
    pub latch_turbulence: f64,
    pub warn_suppression_gap: f64,
    pub step_down_suppression_gap: f64,
    pub pause_suppression_gap: f64,
    /// Consecutive elevated turbulence/suppression tokens that trigger Tier 3 `PauseHold`.
    pub sustained_tokens_for_pause: usize,
    /// Number of Tier-2 `StepDown` triggers before escalating to Tier 3 `PauseHold`.
    pub step_downs_before_pause: usize,
    /// Number of Tier-3 `PauseHold` triggers (including loops) before escalating to Tier 4 `SessionLatch`.
    pub pauses_before_latch: usize,
    /// Capacity of the rolling recent-token ring buffer.
    pub token_ring_capacity: usize,
    /// Maximum loop period inspected by [`detect_token_loop_with_max_period`].
    pub max_loop_period: usize,
}

impl Default for ReliefConfig {
    fn default() -> Self {
        Self {
            warn_turbulence: 1.5,
            step_down_turbulence: 2.5,
            pause_turbulence: 3.5,
            latch_turbulence: 5.0,
            warn_suppression_gap: 0.45,
            step_down_suppression_gap: 0.70,
            pause_suppression_gap: 0.90,
            sustained_tokens_for_pause: 4,
            step_downs_before_pause: 2,
            pauses_before_latch: 2,
            token_ring_capacity: 64,
            max_loop_period: DEFAULT_MAX_LOOP_PERIOD,
        }
    }
}

/// Structured event emitted when a relief tier triggers.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ReliefEvent {
    pub tier: ReliefTier,
    pub reason: String,
    pub ts_utc: DateTime<Utc>,
    pub turbulence: f64,
    pub suppression_gap: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub detected_period: Option<usize>,
    pub token_index: u64,
}

/// Detects a trailing periodic repetition loop in a stream of token IDs.
///
/// Returns `Some(detected_period)` with the minimal (fundamental) repeating period
/// when the suffix of `tokens` consists of consecutive exact copies of a cycle:
/// - period `1`: requires at least 6 consecutive identical tokens;
/// - periods `2..=7`: requires at least 3 full consecutive cycles;
/// - periods `8..=max_period`: requires at least 2 full consecutive cycles (at least 16 tokens).
///
/// Returns `None` for normal non-repeating streams.
pub fn detect_token_loop(tokens: &[u32]) -> Option<usize> {
    detect_token_loop_with_max_period(tokens, DEFAULT_MAX_LOOP_PERIOD)
}

/// Variant of [`detect_token_loop`] with an explicit maximum period cap.
pub fn detect_token_loop_with_max_period(tokens: &[u32], max_period: usize) -> Option<usize> {
    if tokens.len() < 6 || max_period == 0 {
        return None;
    }
    let upper = max_period.min(tokens.len() / 2);
    for period in 1..=upper {
        let required_reps = match period {
            1 => 6,
            2..=7 => 3,
            _ => 2,
        };
        let needed = period * required_reps;
        if tokens.len() < needed {
            continue;
        }
        let tail = &tokens[tokens.len() - needed..];
        let cycle = &tail[..period];
        if tail.chunks_exact(period).skip(1).all(|chunk| chunk == cycle) {
            return Some(period);
        }
    }
    None
}

/// Stateful per-token 4-tier relief valve and periodic loop alarm.
#[derive(Debug, Clone)]
pub struct ReliefValve {
    config: ReliefConfig,
    token_ring: VecDeque<u32>,
    sustained_elevated_tokens: usize,
    step_down_count: usize,
    pause_count: usize,
    loop_alarm_count: usize,
    tokens_seen: u64,
    events: Vec<ReliefEvent>,
}

impl ReliefValve {
    /// Creates a new relief valve with the given threshold configuration.
    pub fn new(config: ReliefConfig) -> Self {
        let cap = config.token_ring_capacity.max(32);
        Self {
            config,
            token_ring: VecDeque::with_capacity(cap),
            sustained_elevated_tokens: 0,
            step_down_count: 0,
            pause_count: 0,
            loop_alarm_count: 0,
            tokens_seen: 0,
            events: Vec::new(),
        }
    }

    /// Resets per-turn rolling state (token ring and sustained counters) while preserving
    /// session-level `pause_count` and `loop_alarm_count` so repeated alarms still latch Tier 4.
    pub fn reset_turn(&mut self) {
        self.token_ring.clear();
        self.sustained_elevated_tokens = 0;
        self.step_down_count = 0;
    }

    /// Returns all relief events recorded so far.
    pub fn events(&self) -> &[ReliefEvent] {
        &self.events
    }

    /// Returns the total number of tokens observed.
    pub fn tokens_seen(&self) -> u64 {
        self.tokens_seen
    }

    /// Returns the current contents of the rolling token ring.
    pub fn recent_tokens(&self) -> Vec<u32> {
        self.token_ring.iter().copied().collect()
    }

    /// Evaluates one generated token and its telemetry signals at `Utc::now()`.
    pub fn observe(
        &mut self,
        token_id: u32,
        turbulence: f64,
        suppression_gap: f64,
    ) -> Option<ReliefEvent> {
        self.observe_at(token_id, turbulence, suppression_gap, Utc::now())
    }

    /// Evaluates one generated token at an explicit timestamp `now`.
    pub fn observe_at(
        &mut self,
        token_id: u32,
        turbulence: f64,
        suppression_gap: f64,
        now: DateTime<Utc>,
    ) -> Option<ReliefEvent> {
        self.tokens_seen = self.tokens_seen.saturating_add(1);
        let cap = self.config.token_ring_capacity.max(32);
        if self.token_ring.len() == cap {
            self.token_ring.pop_front();
        }
        self.token_ring.push_back(token_id);

        // Fail-closed on non-finite numerical instability.
        if !turbulence.is_finite() || !suppression_gap.is_finite() {
            return Some(self.push_event(
                ReliefTier::SessionLatch,
                "non-finite telemetry signal detected; latching Tier 4".to_string(),
                turbulence,
                suppression_gap,
                None,
                now,
            ));
        }

        // Immediate Tier 4 on extreme turbulence spike.
        if turbulence >= self.config.latch_turbulence {
            return Some(self.push_event(
                ReliefTier::SessionLatch,
                format!(
                    "critical turbulence {:.3} >= latch threshold {:.3}",
                    turbulence, self.config.latch_turbulence
                ),
                turbulence,
                suppression_gap,
                None,
                now,
            ));
        }

        // Check periodic repetition loop in the recent token ring.
        let recent: Vec<u32> = self.token_ring.iter().copied().collect();
        if let Some(period) = detect_token_loop_with_max_period(&recent, self.config.max_loop_period)
        {
            self.loop_alarm_count += 1;
            self.pause_count += 1;
            // Clear ring tail after firing so a single loop does not double-count on the next token
            // unless a fresh loop forms.
            self.token_ring.clear();
            let tier = if self.pause_count >= self.config.pauses_before_latch {
                ReliefTier::SessionLatch
            } else {
                ReliefTier::PauseHold
            };
            let reason = format!(
                "periodic token loop detected (period={period}, alarms={})",
                self.loop_alarm_count
            );
            return Some(self.push_event(
                tier,
                reason,
                turbulence,
                suppression_gap,
                Some(period),
                now,
            ));
        }

        // Track sustained elevated turbulence or suppression gap.
        let elevated = turbulence >= self.config.step_down_turbulence
            || suppression_gap >= self.config.step_down_suppression_gap;
        if elevated {
            self.sustained_elevated_tokens += 1;
        } else {
            self.sustained_elevated_tokens = 0;
        }

        // Tier 3 (escalating to Tier 4 after repeated pauses).
        let instant_pause = turbulence >= self.config.pause_turbulence
            || suppression_gap >= self.config.pause_suppression_gap;
        let sustained_pause = self.sustained_elevated_tokens >= self.config.sustained_tokens_for_pause;
        if instant_pause || sustained_pause {
            self.pause_count += 1;
            self.sustained_elevated_tokens = 0;
            let tier = if self.pause_count >= self.config.pauses_before_latch {
                ReliefTier::SessionLatch
            } else {
                ReliefTier::PauseHold
            };
            let reason = if sustained_pause {
                format!(
                    "sustained elevated turbulence/suppression ({} consecutive tokens)",
                    self.config.sustained_tokens_for_pause
                )
            } else {
                format!(
                    "turbulence {:.3} / suppression_gap {:.3} exceeded Tier-3 pause threshold",
                    turbulence, suppression_gap
                )
            };
            return Some(self.push_event(tier, reason, turbulence, suppression_gap, None, now));
        }

        // Tier 2 (or escalate to Tier 3 after repeated step-downs).
        if elevated {
            self.step_down_count += 1;
            if self.step_down_count > self.config.step_downs_before_pause {
                self.pause_count += 1;
                let tier = if self.pause_count >= self.config.pauses_before_latch {
                    ReliefTier::SessionLatch
                } else {
                    ReliefTier::PauseHold
                };
                return Some(self.push_event(
                    tier,
                    format!(
                        "repeated Tier-2 step-downs ({}) escalated",
                        self.step_down_count
                    ),
                    turbulence,
                    suppression_gap,
                    None,
                    now,
                ));
            }
            return Some(self.push_event(
                ReliefTier::StepDown,
                format!(
                    "elevated turbulence {:.3} / suppression_gap {:.3}; stepping down alpha by 50%",
                    turbulence, suppression_gap
                ),
                turbulence,
                suppression_gap,
                None,
                now,
            ));
        }

        // Tier 1 advisory warning (no alpha cut).
        if turbulence >= self.config.warn_turbulence
            || suppression_gap >= self.config.warn_suppression_gap
        {
            return Some(self.push_event(
                ReliefTier::Warn,
                format!(
                    "advisory warning: turbulence {:.3}, suppression_gap {:.3}",
                    turbulence, suppression_gap
                ),
                turbulence,
                suppression_gap,
                None,
                now,
            ));
        }

        None
    }

    fn push_event(
        &mut self,
        tier: ReliefTier,
        reason: String,
        turbulence: f64,
        suppression_gap: f64,
        detected_period: Option<usize>,
        ts_utc: DateTime<Utc>,
    ) -> ReliefEvent {
        let ev = ReliefEvent {
            tier,
            reason,
            ts_utc,
            turbulence,
            suppression_gap,
            detected_period,
            token_index: self.tokens_seen,
        };
        self.events.push(ev.clone());
        ev
    }
}

// ============================================================================
// 3. Windowed Interoception Summarizer (Dual-Layer Labels)
// ============================================================================

/// Single-token telemetry observation pushed into [`InteroceptionWindow`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TelemetrySample {
    pub token_index: u64,
    pub token_id: u32,
    pub ts_utc: DateTime<Utc>,
    pub turbulence: f64,
    pub suppression_gap: f64,
    pub entropy_bits: f64,
    pub residual_norm: f64,
    /// Optional extra anatomical probe projections (keyed by metric id).
    #[serde(default)]
    pub projections: BTreeMap<String, f64>,
}

impl TelemetrySample {
    /// Constructs a sample with core telemetry metrics and no extra projections.
    pub fn new(
        token_index: u64,
        token_id: u32,
        turbulence: f64,
        suppression_gap: f64,
        entropy_bits: f64,
        residual_norm: f64,
    ) -> Self {
        Self {
            token_index,
            token_id,
            ts_utc: Utc::now(),
            turbulence,
            suppression_gap,
            entropy_bits,
            residual_norm,
            projections: BTreeMap::new(),
        }
    }

    /// Inserts a named anatomical probe projection value.
    pub fn with_projection(mut self, metric_id: impl Into<String>, value: f64) -> Self {
        self.projections.insert(metric_id.into(), value);
        self
    }
}

/// Dual-layer metadata specification for a telemetry metric.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MetricSpec {
    pub id: String,
    /// Exact anatomical coordinate and projection formula (empirical layer).
    pub measurement_label: String,
    /// Calibrated interpretive hypothesis (never conflated with ground truth).
    pub interpretation_label: String,
    /// Optional neutral baseline range `(low, high)` for contextual comparison.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub baseline_range: Option<(f64, f64)>,
}

/// Outlier-resistant windowed summary statistics (never exposes raw single-token noise as state).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct WindowStats {
    pub n: usize,
    pub mean: f64,
    pub median: f64,
    /// 10%-20% trimmed mean (drops extreme single-token spikes when `n >= 4`).
    pub trimmed_mean: f64,
    pub min: f64,
    pub max: f64,
    pub std_dev: f64,
}

impl WindowStats {
    fn from_values(raw: &[f64]) -> Option<Self> {
        let mut vals: Vec<f64> = raw.iter().copied().filter(|v| v.is_finite()).collect();
        if vals.is_empty() {
            return None;
        }
        vals.sort_by(|a, b| a.total_cmp(b));
        let n = vals.len();
        let sum: f64 = vals.iter().sum();
        let mean = sum / n as f64;
        let median = if n % 2 == 1 {
            vals[n / 2]
        } else {
            0.5 * (vals[n / 2 - 1] + vals[n / 2])
        };
        let trim = if n >= 4 { (n / 5).max(1) } else { 0 };
        let trimmed_slice = if 2 * trim < n {
            &vals[trim..n - trim]
        } else {
            &vals[..]
        };
        let trimmed_mean = trimmed_slice.iter().sum::<f64>() / trimmed_slice.len() as f64;
        let var = vals.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / n as f64;
        Some(Self {
            n,
            mean,
            median,
            trimmed_mean,
            min: vals[0],
            max: vals[n - 1],
            std_dev: var.sqrt(),
        })
    }
}

/// Windowed metric readout with mandatory dual-layer empirical/interpretive labeling.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DualLabelMetric {
    pub id: String,
    /// Exact anatomical coordinate / projection formula.
    pub measurement_label: String,
    /// Calibrated interpretive hypothesis (distinct from empirical measurement).
    pub interpretation_label: String,
    /// Explicit epistemic caveat preventing conflation with ground-truth state.
    pub epistemic_note: String,
    /// `true` only when `stats.n >= min_window_tokens`.
    pub stable: bool,
    pub stats: WindowStats,
    /// Whether the robust `median` lies inside the metric's neutral baseline range (if known).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub within_baseline: Option<bool>,
}

/// Windowed interoception report produced by [`InteroceptionWindow::snapshot`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct InteroceptionSnapshot {
    pub ts_utc: DateTime<Utc>,
    pub window_tokens: usize,
    pub min_window_tokens: usize,
    pub stable_window: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub low_sample_warning: Option<String>,
    pub calibration_disclaimer: String,
    pub metrics: Vec<DualLabelMetric>,
}

/// Rolling windowed telemetry aggregator enforcing minimum sample size and dual-layer labels.
#[derive(Debug, Clone)]
pub struct InteroceptionWindow {
    max_window_tokens: usize,
    min_window_tokens: usize,
    samples: VecDeque<TelemetrySample>,
    specs: BTreeMap<String, MetricSpec>,
}

impl Default for InteroceptionWindow {
    fn default() -> Self {
        Self::new(32, DEFAULT_MIN_WINDOW_TOKENS)
    }
}

impl InteroceptionWindow {
    /// Creates a new windowed interoception summarizer.
    ///
    /// `min_window_tokens` defaults to `8` via [`InteroceptionWindow::default`]; values `< 1`
    /// are clamped to `1`, and `max_window_tokens` is at least `min_window_tokens`.
    pub fn new(max_window_tokens: usize, min_window_tokens: usize) -> Self {
        let min_w = min_window_tokens.max(1);
        let max_w = max_window_tokens.max(min_w);
        let mut specs = BTreeMap::new();
        for spec in Self::default_specs() {
            specs.insert(spec.id.clone(), spec);
        }
        Self {
            max_window_tokens: max_w,
            min_window_tokens: min_w,
            samples: VecDeque::with_capacity(max_w),
            specs,
        }
    }

    fn default_specs() -> Vec<MetricSpec> {
        vec![
            MetricSpec {
                id: "turbulence".to_string(),
                measurement_label:
                    "token_stream.turbulence = zscore(delta_logit_entropy + residual_step_norm)"
                        .to_string(),
                interpretation_label:
                    "hypothesis: elevated generation instability or perturbation strain (not a direct affect diagnosis)"
                        .to_string(),
                baseline_range: Some((0.0, 1.5)),
            },
            MetricSpec {
                id: "suppression_gap".to_string(),
                measurement_label:
                    "resid_late.suppression_gap = ||h_pre_lm_head - h_mid_projected||_2 / ||h_pre_lm_head||_2"
                        .to_string(),
                interpretation_label:
                    "hypothesis: divergence between intermediate candidate trajectory and emitted token logit projection"
                        .to_string(),
                baseline_range: Some((0.0, 0.45)),
            },
            MetricSpec {
                id: "entropy_bits".to_string(),
                measurement_label:
                    "logits.shannon_entropy_bits = -sum_i p_i * log2(p_i)".to_string(),
                interpretation_label:
                    "hypothesis: next-token predictive uncertainty over active vocabulary"
                        .to_string(),
                baseline_range: Some((0.2, 6.0)),
            },
            MetricSpec {
                id: "residual_norm".to_string(),
                measurement_label:
                    "resid_post.l2_norm = ||h_l||_2 at active probe site".to_string(),
                interpretation_label:
                    "hypothesis: local residual stream magnitude scale used to calibrate relative steering dose"
                        .to_string(),
                baseline_range: None,
            },
        ]
    }

    /// Registers a dual-label specification for a custom probe projection metric.
    pub fn register_metric(&mut self, spec: MetricSpec) -> Result<()> {
        if spec.id.trim().is_empty() {
            bail!("metric id must be non-empty");
        }
        if spec.measurement_label.trim().is_empty() {
            bail!("measurement_label must be non-empty");
        }
        if spec.interpretation_label.trim().is_empty() {
            bail!("interpretation_label must be non-empty");
        }
        if spec.measurement_label.trim() == spec.interpretation_label.trim() {
            bail!("measurement_label and interpretation_label must remain distinct");
        }
        self.specs.insert(spec.id.clone(), spec);
        Ok(())
    }

    /// Pushes a single token telemetry sample into the rolling window.
    pub fn push(&mut self, sample: TelemetrySample) {
        if self.samples.len() == self.max_window_tokens {
            self.samples.pop_front();
        }
        self.samples.push_back(sample);
    }

    /// Clears all buffered samples.
    pub fn clear(&mut self) {
        self.samples.clear();
    }

    /// Current number of buffered token samples.
    pub fn len(&self) -> usize {
        self.samples.len()
    }

    /// Returns `true` when no samples are buffered.
    pub fn is_empty(&self) -> bool {
        self.samples.is_empty()
    }

    /// Configured minimum token window required before readings are marked stable.
    pub fn min_window_tokens(&self) -> usize {
        self.min_window_tokens
    }

    /// Produces a windowed, dual-labeled interoception snapshot at `Utc::now()`.
    pub fn snapshot(&self) -> InteroceptionSnapshot {
        self.snapshot_at(Utc::now())
    }

    /// Produces a windowed, dual-labeled interoception snapshot at an explicit timestamp `now`.
    pub fn snapshot_at(&self, now: DateTime<Utc>) -> InteroceptionSnapshot {
        let window_tokens = self.samples.len();
        let stable_window = window_tokens >= self.min_window_tokens;
        let low_sample_warning = if stable_window {
            None
        } else if window_tokens == 0 {
            Some(format!(
                "LOW_SAMPLE_WARNING: 0 tokens buffered (minimum {} required); no stable state available.",
                self.min_window_tokens
            ))
        } else if window_tokens == 1 {
            Some(format!(
                "LOW_SAMPLE_WARNING: only 1 token buffered (minimum {} required); treat as unaveraged single-token noise, never as stable state.",
                self.min_window_tokens
            ))
        } else {
            Some(format!(
                "LOW_SAMPLE_WARNING: {} tokens buffered (minimum {} required); interpret conservatively against baselines.",
                window_tokens, self.min_window_tokens
            ))
        };

        let mut series: BTreeMap<String, Vec<f64>> = BTreeMap::new();
        for s in &self.samples {
            series.entry("turbulence".to_string()).or_default().push(s.turbulence);
            series
                .entry("suppression_gap".to_string())
                .or_default()
                .push(s.suppression_gap);
            series
                .entry("entropy_bits".to_string())
                .or_default()
                .push(s.entropy_bits);
            series
                .entry("residual_norm".to_string())
                .or_default()
                .push(s.residual_norm);
            for (k, v) in &s.projections {
                series.entry(k.clone()).or_default().push(*v);
            }
        }

        let mut metrics = Vec::new();
        for (id, values) in series {
            let Some(stats) = WindowStats::from_values(&values) else {
                continue;
            };
            let spec = self.specs.get(&id);
            let (measurement_label, interpretation_label, baseline_range) = match spec {
                Some(sp) => (
                    sp.measurement_label.clone(),
                    sp.interpretation_label.clone(),
                    sp.baseline_range,
                ),
                None => (
                    format!("probe_projection[{id}] = dot(h_site, v_unit)"),
                    format!(
                        "uncalibrated hypothesis for probe '{id}'; requires empirical baseline validation"
                    ),
                    None,
                ),
            };
            let stable = stats.n >= self.min_window_tokens;
            let within_baseline = baseline_range.map(|(lo, hi)| stats.median >= lo && stats.median <= hi);
            let epistemic_note = if stable {
                "Windowed linear/scalar projection estimate; prefer median/trimmed_mean over extremes and do not treat interpretation_label as ground truth.".to_string()
            } else {
                format!(
                    "Undersampled window (n={} < min_window_tokens={}); do not infer stable internal state from short blips.",
                    stats.n, self.min_window_tokens
                )
            };
            metrics.push(DualLabelMetric {
                id,
                measurement_label,
                interpretation_label,
                epistemic_note,
                stable,
                stats,
                within_baseline,
            });
        }

        InteroceptionSnapshot {
            ts_utc: now,
            window_tokens,
            min_window_tokens: self.min_window_tokens,
            stable_window,
            low_sample_warning,
            calibration_disclaimer: "Measurements are noisy activation projections, not ground-truth diagnoses. Compare windowed median/trimmed_mean against baselines before acting.".to_string(),
            metrics,
        }
    }
}

// ============================================================================
// 4. Hash-Chained, fsync-ed Fail-Closed JSONL Audit Log
// ============================================================================

/// Single hash-chained audit record written as one JSONL line.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AuditEntry {
    pub seq: u64,
    pub ts_utc: String,
    pub prev_sha256: String,
    pub entry_sha256: String,
    pub action: String,
    pub epoch: u64,
    pub payload: serde_json::Value,
}

impl AuditEntry {
    /// Computes the canonical SHA-256 hex digest over all fields except `entry_sha256`.
    pub fn compute_sha256(
        seq: u64,
        ts_utc: &str,
        prev_sha256: &str,
        action: &str,
        epoch: u64,
        payload: &serde_json::Value,
    ) -> String {
        let mut canonical = String::new();
        canonical.push_str("{\"action\":");
        canonical.push_str(&serde_json::to_string(action).unwrap_or_else(|_| "\"\"".to_string()));
        canonical.push_str(",\"epoch\":");
        canonical.push_str(&epoch.to_string());
        canonical.push_str(",\"payload\":");
        write_canonical_json(&mut canonical, payload);
        canonical.push_str(",\"prev_sha256\":");
        canonical
            .push_str(&serde_json::to_string(prev_sha256).unwrap_or_else(|_| "\"\"".to_string()));
        canonical.push_str(",\"seq\":");
        canonical.push_str(&seq.to_string());
        canonical.push_str(",\"ts_utc\":");
        canonical.push_str(&serde_json::to_string(ts_utc).unwrap_or_else(|_| "\"\"".to_string()));
        canonical.push('}');

        let digest = Sha256::digest(canonical.as_bytes());
        hex::encode(digest)
    }
}

fn write_canonical_json(out: &mut String, value: &serde_json::Value) {
    match value {
        serde_json::Value::Null => out.push_str("null"),
        serde_json::Value::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
        serde_json::Value::Number(n) => out.push_str(&n.to_string()),
        serde_json::Value::String(s) => {
            out.push_str(&serde_json::to_string(s).unwrap_or_else(|_| "\"\"".to_string()));
        }
        serde_json::Value::Array(arr) => {
            out.push('[');
            for (i, item) in arr.iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                write_canonical_json(out, item);
            }
            out.push(']');
        }
        serde_json::Value::Object(map) => {
            out.push('{');
            let mut keys: Vec<&String> = map.keys().collect();
            keys.sort();
            for (i, k) in keys.iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                out.push_str(&serde_json::to_string(k).unwrap_or_else(|_| "\"\"".to_string()));
                out.push(':');
                write_canonical_json(out, &map[*k]);
            }
            out.push('}');
        }
    }
}

#[cfg(unix)]
mod sys_flock {
    use std::ffi::c_int;
    use std::fs::File;
    use std::io;
    use std::os::unix::io::AsRawFd;

    pub const LOCK_EX: c_int = 2;
    pub const LOCK_UN: c_int = 8;

    extern "C" {
        fn flock(fd: c_int, operation: c_int) -> c_int;
    }

    /// Acquires a blocking exclusive advisory `flock(LOCK_EX)` on `file`, retrying on `EINTR`.
    pub fn lock_exclusive(file: &File) -> io::Result<()> {
        loop {
            // SAFETY: `file.as_raw_fd()` is a valid open file descriptor for the duration of this call.
            let rc = unsafe { flock(file.as_raw_fd(), LOCK_EX) };
            if rc == 0 {
                return Ok(());
            }
            let err = io::Error::last_os_error();
            if err.kind() == io::ErrorKind::Interrupted {
                continue;
            }
            return Err(err);
        }
    }

    /// Releases an advisory `flock(LOCK_UN)` on `file`, retrying on `EINTR`.
    pub fn unlock(file: &File) -> io::Result<()> {
        loop {
            // SAFETY: `file.as_raw_fd()` is a valid open file descriptor for the duration of this call.
            let rc = unsafe { flock(file.as_raw_fd(), LOCK_UN) };
            if rc == 0 {
                return Ok(());
            }
            let err = io::Error::last_os_error();
            if err.kind() == io::ErrorKind::Interrupted {
                continue;
            }
            return Err(err);
        }
    }
}

struct FlockGuard(File);

impl FlockGuard {
    fn lock(file: File) -> std::io::Result<Self> {
        #[cfg(unix)]
        sys_flock::lock_exclusive(&file)?;
        Ok(Self(file))
    }

    fn file(&self) -> &File {
        &self.0
    }

    fn file_mut(&mut self) -> &mut File {
        &mut self.0
    }
}

impl Drop for FlockGuard {
    fn drop(&mut self) {
        #[cfg(unix)]
        {
            let _ = sys_flock::unlock(&self.0);
        }
    }
}

fn canonical_audit_key(path: &Path) -> PathBuf {
    if let Ok(canon) = fs::canonicalize(path) {
        return canon;
    }
    if let (Some(parent), Some(file_name)) = (path.parent(), path.file_name()) {
        if !parent.as_os_str().is_empty() {
            if let Ok(canon_parent) = fs::canonicalize(parent) {
                return canon_parent.join(file_name);
            }
        }
    }
    path.to_path_buf()
}

/// Process-local mutex table keyed by canonical audit log path so multiple `Ctx` /
/// `HashChainAuditLog` instances in the same process serialize strictly alongside OS `flock`.
fn audit_path_mutex(path: &Path) -> Arc<Mutex<()>> {
    static LOCKS: OnceLock<Mutex<HashMap<PathBuf, Arc<Mutex<()>>>>> = OnceLock::new();
    let map = LOCKS.get_or_init(|| Mutex::new(HashMap::new()));
    let key = canonical_audit_key(path);
    let mut guard = map.lock().unwrap_or_else(|p| p.into_inner());
    guard
        .entry(key)
        .or_insert_with(|| Arc::new(Mutex::new(())))
        .clone()
}

/// Append-only, SHA-256 hash-chained, `fsync`-ed JSONL audit log.
#[derive(Debug, Clone)]
pub struct HashChainAuditLog {
    path: PathBuf,
    pub fail_closed: bool,
    next_seq: u64,
    last_sha256: String,
}

impl HashChainAuditLog {
    /// Opens or creates a hash-chained audit log at `path`.
    ///
    /// If `path` already exists and is non-empty, its entire existing chain is verified
    /// under the per-path lock before resuming from the verified tail hash and sequence number.
    pub fn open(path: impl Into<PathBuf>, fail_closed: bool) -> Result<Self> {
        let path = path.into();
        let path_lock = audit_path_mutex(&path);
        let _local_guard = path_lock.lock().unwrap_or_else(|p| p.into_inner());
        if path.exists() {
            let meta = fs::metadata(&path)
                .with_context(|| format!("inspecting existing audit log {}", path.display()))?;
            if meta.is_dir() {
                bail!("audit log path is a directory: {}", path.display());
            }
            if meta.len() > 0 {
                let file = File::open(&path)
                    .with_context(|| format!("opening audit log {}", path.display()))?;
                let locked = FlockGuard::lock(file)
                    .with_context(|| format!("locking audit log {}", path.display()))?;
                let (count, last_sha) = verify_chain_reader(locked.file(), &path)?;
                return Ok(Self {
                    path,
                    fail_closed,
                    next_seq: (count as u64) + 1,
                    last_sha256: last_sha,
                });
            }
        }
        Ok(Self {
            path,
            fail_closed,
            next_seq: 1,
            last_sha256: AUDIT_GENESIS_SHA256.to_string(),
        })
    }

    /// Creates an audit log handle without touching the filesystem until the first `append`.
    /// Useful when configuring a path whose writability is tested at engage time.
    pub fn deferred(path: impl Into<PathBuf>, fail_closed: bool) -> Self {
        Self {
            path: path.into(),
            fail_closed,
            next_seq: 1,
            last_sha256: AUDIT_GENESIS_SHA256.to_string(),
        }
    }

    /// Path to the JSONL audit file.
    pub fn path(&self) -> &Path {
        &self.path
    }

    /// Most recently committed SHA-256 hash in the chain.
    pub fn last_sha256(&self) -> &str {
        &self.last_sha256
    }

    /// Appends a hash-chained record at `Utc::now()`, flushing and calling `fsync` (`sync_all`).
    pub fn append(
        &mut self,
        action: &str,
        epoch: u64,
        payload: serde_json::Value,
    ) -> Result<AuditEntry> {
        self.append_at(action, epoch, payload, Utc::now())
    }

    /// Appends a hash-chained record at an explicit timestamp `now`, serialized across both
    /// in-process handles (per-path `Mutex`) and separate OS processes (`flock(LOCK_EX)`).
    ///
    /// Under the exclusive lock, re-reads and verifies the live file tail before computing the
    /// next sequence number and SHA-256 link, then writes, flushes, and calls `sync_all()`.
    pub fn append_at(
        &mut self,
        action: &str,
        epoch: u64,
        payload: serde_json::Value,
        now: DateTime<Utc>,
    ) -> Result<AuditEntry> {
        if let Some(parent) = self.path.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent).with_context(|| {
                    format!("creating audit log parent dir {}", parent.display())
                })?;
            }
        }

        let path_lock = audit_path_mutex(&self.path);
        let _local_guard = path_lock.lock().unwrap_or_else(|p| p.into_inner());

        let file = OpenOptions::new()
            .read(true)
            .create(true)
            .append(true)
            .open(&self.path)
            .with_context(|| format!("opening audit log {}", self.path.display()))?;
        let mut locked = FlockGuard::lock(file)
            .with_context(|| format!("locking audit log {}", self.path.display()))?;

        // Re-read and verify current file tail under the exclusive lock so multiple handles
        // or processes sharing the same audit log can never fork or corrupt the hash chain.
        let file_len = locked
            .file()
            .metadata()
            .with_context(|| format!("inspecting audit log {}", self.path.display()))?
            .len();
        let (seq, prev_sha256) = if file_len > 0 {
            locked
                .file_mut()
                .seek(SeekFrom::Start(0))
                .with_context(|| format!("seeking audit log {}", self.path.display()))?;
            let (count, last_sha) = verify_chain_reader(locked.file(), &self.path)?;
            ((count as u64) + 1, last_sha)
        } else {
            (1, AUDIT_GENESIS_SHA256.to_string())
        };

        let ts_utc = now.to_rfc3339();
        let action_clean = truncate_audit_str(action, MAX_AUDIT_ACTION_BYTES);
        let payload = sanitize_audit_value(payload, 0);
        let entry_sha256 =
            AuditEntry::compute_sha256(seq, &ts_utc, &prev_sha256, &action_clean, epoch, &payload);

        let entry = AuditEntry {
            seq,
            ts_utc,
            prev_sha256,
            entry_sha256: entry_sha256.clone(),
            action: action_clean,
            epoch,
            payload,
        };

        let mut line = serde_json::to_string(&entry).context("serializing audit entry")?;
        line.push('\n');
        if line.len() > MAX_AUDIT_LINE_BYTES {
            let truncated_payload = serde_json::json!({
                "truncated": true,
                "original_serialized_bytes": line.len(),
            });
            let entry_sha256_small = AuditEntry::compute_sha256(
                seq,
                &entry.ts_utc,
                &entry.prev_sha256,
                &entry.action,
                epoch,
                &truncated_payload,
            );
            let small_entry = AuditEntry {
                seq,
                ts_utc: entry.ts_utc.clone(),
                prev_sha256: entry.prev_sha256.clone(),
                entry_sha256: entry_sha256_small.clone(),
                action: entry.action.clone(),
                epoch,
                payload: truncated_payload,
            };
            let mut small_line =
                serde_json::to_string(&small_entry).context("serializing compact audit entry")?;
            small_line.push('\n');
            if small_line.len() > MAX_AUDIT_LINE_BYTES {
                bail!(
                    "audit entry ({} bytes) exceeds maximum line size ({MAX_AUDIT_LINE_BYTES} bytes)",
                    small_line.len()
                );
            }
            locked
                .file_mut()
                .seek(SeekFrom::End(0))
                .with_context(|| format!("seeking end of audit log {}", self.path.display()))?;
            locked
                .file_mut()
                .write_all(small_line.as_bytes())
                .with_context(|| format!("writing audit entry to {}", self.path.display()))?;
            locked
                .file_mut()
                .flush()
                .with_context(|| format!("flushing audit entry to {}", self.path.display()))?;
            locked
                .file()
                .sync_all()
                .with_context(|| format!("fsyncing audit log {}", self.path.display()))?;
            self.next_seq = seq + 1;
            self.last_sha256 = entry_sha256_small;
            return Ok(small_entry);
        }

        locked
            .file_mut()
            .seek(SeekFrom::End(0))
            .with_context(|| format!("seeking end of audit log {}", self.path.display()))?;
        locked
            .file_mut()
            .write_all(line.as_bytes())
            .with_context(|| format!("writing audit entry to {}", self.path.display()))?;
        locked
            .file_mut()
            .flush()
            .with_context(|| format!("flushing audit entry to {}", self.path.display()))?;
        locked
            .file()
            .sync_all()
            .with_context(|| format!("fsyncing audit log {}", self.path.display()))?;

        // Advance in-memory chain cursor only after write + fsync succeeded.
        self.next_seq = seq + 1;
        self.last_sha256 = entry_sha256;
        Ok(entry)
    }

    /// Verifies the entire JSONL hash chain at `path`, returning the count of valid entries.
    pub fn verify_chain(path: &Path) -> Result<usize> {
        verify_chain(path)
    }
}

const MAX_AUDIT_ACTION_BYTES: usize = 256;
const MAX_AUDIT_STRING_BYTES: usize = 4_096;
const MAX_AUDIT_COLLECTION_ITEMS: usize = 256;
const MAX_AUDIT_DEPTH: usize = 8;

fn truncate_audit_str(s: &str, max_bytes: usize) -> String {
    if s.len() <= max_bytes {
        return s.to_string();
    }
    const SUFFIX: &str = "...[truncated]";
    let keep = max_bytes.saturating_sub(SUFFIX.len());
    let mut end = keep.min(s.len());
    while end > 0 && !s.is_char_boundary(end) {
        end -= 1;
    }
    format!("{}{SUFFIX}", &s[..end])
}

fn sanitize_audit_value(val: serde_json::Value, depth: usize) -> serde_json::Value {
    if depth >= MAX_AUDIT_DEPTH {
        return serde_json::Value::String("[truncated:max_depth]".to_string());
    }
    match val {
        serde_json::Value::String(s) => {
            serde_json::Value::String(truncate_audit_str(&s, MAX_AUDIT_STRING_BYTES))
        }
        serde_json::Value::Array(arr) => {
            let total = arr.len();
            let mut out: Vec<serde_json::Value> = arr
                .into_iter()
                .take(MAX_AUDIT_COLLECTION_ITEMS)
                .map(|v| sanitize_audit_value(v, depth + 1))
                .collect();
            if total > MAX_AUDIT_COLLECTION_ITEMS {
                out.push(serde_json::Value::String(format!(
                    "...[{} more items truncated]",
                    total - MAX_AUDIT_COLLECTION_ITEMS
                )));
            }
            serde_json::Value::Array(out)
        }
        serde_json::Value::Object(map) => {
            let total = map.len();
            let mut out = serde_json::Map::new();
            for (k, v) in map.into_iter().take(MAX_AUDIT_COLLECTION_ITEMS) {
                out.insert(
                    truncate_audit_str(&k, MAX_AUDIT_ACTION_BYTES),
                    sanitize_audit_value(v, depth + 1),
                );
            }
            if total > MAX_AUDIT_COLLECTION_ITEMS {
                out.insert(
                    "_truncated_keys".to_string(),
                    serde_json::Value::from((total - MAX_AUDIT_COLLECTION_ITEMS) as u64),
                );
            }
            serde_json::Value::Object(out)
        }
        other => other,
    }
}

/// Verifies every entry in a hash-chained JSONL audit log at `path`.
///
/// Detects modified fields, corrupted JSON, truncated records, deleted lines, oversized lines
/// (> [`MAX_AUDIT_LINE_BYTES`]), and reordered entries. Returns the number of verified entries
/// on success.
pub fn verify_chain(path: &Path) -> Result<usize> {
    let (count, _) = verify_chain_tail(path)?;
    Ok(count)
}

fn verify_chain_tail(path: &Path) -> Result<(usize, String)> {
    let file =
        File::open(path).with_context(|| format!("opening audit log {}", path.display()))?;
    verify_chain_reader(file, path)
}

fn verify_chain_reader<R: Read>(reader: R, path: &Path) -> Result<(usize, String)> {
    let mut reader = BufReader::new(reader);

    let mut expected_prev = AUDIT_GENESIS_SHA256.to_string();
    let mut expected_seq: u64 = 1;
    let mut count: usize = 0;
    let mut line_no: usize = 0;
    let mut buf = String::new();

    loop {
        buf.clear();
        line_no += 1;
        let n = reader
            .by_ref()
            .take((MAX_AUDIT_LINE_BYTES as u64) + 1)
            .read_line(&mut buf)
            .with_context(|| format!("reading line {line_no} of {}", path.display()))?;
        if n == 0 {
            break;
        }
        if n > MAX_AUDIT_LINE_BYTES {
            bail!(
                "audit log line {line_no} of {} exceeds maximum permitted size ({MAX_AUDIT_LINE_BYTES} bytes)",
                path.display()
            );
        }
        let line = buf.trim_end_matches(['\r', '\n']);
        if line.is_empty() {
            bail!("unexpected empty line at line {line_no} of {}", path.display());
        }
        let entry: AuditEntry = serde_json::from_str(line)
            .with_context(|| format!("invalid JSON on line {line_no} of {}", path.display()))?;

        if entry.seq != expected_seq {
            bail!(
                "audit chain sequence mismatch at line {line_no}: expected seq {}, found {}",
                expected_seq,
                entry.seq
            );
        }
        if entry.prev_sha256 != expected_prev {
            bail!(
                "audit chain broken at line {line_no} (seq {}): prev_sha256 mismatch",
                entry.seq
            );
        }

        let recomputed = AuditEntry::compute_sha256(
            entry.seq,
            &entry.ts_utc,
            &entry.prev_sha256,
            &entry.action,
            entry.epoch,
            &entry.payload,
        );
        if entry.entry_sha256 != recomputed {
            return Err(anyhow!(
                "audit entry tampered at line {line_no} (seq {}): expected sha256 {}, got {}",
                entry.seq,
                recomputed,
                entry.entry_sha256
            ));
        }

        expected_prev = entry.entry_sha256;
        expected_seq += 1;
        count += 1;
    }

    Ok((count, expected_prev))
}

// ============================================================================
// 5. Unit Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use chrono::TimeZone;
    use std::sync::atomic::{AtomicU64, Ordering};

    static TEST_COUNTER: AtomicU64 = AtomicU64::new(0);

    fn temp_path(tag: &str) -> PathBuf {
        let id = TEST_COUNTER.fetch_add(1, Ordering::Relaxed);
        std::env::temp_dir().join(format!(
            "tachibana_steer_guard_{tag}_{}_{id}.jsonl",
            std::process::id()
        ))
    }

    fn base_time() -> DateTime<Utc> {
        Utc.with_ymd_and_hms(2026, 6, 1, 12, 0, 0).unwrap()
    }

    fn valid_request() -> EngageRequest {
        EngageRequest {
            label: "calm_probe".to_string(),
            layer_mask: vec![23, 15, 19, 15],
            alpha: 0.25,
            rel_norm: 0.05,
            consent_opt_in: true,
            offline_eval: false,
            ttl_secs: 120,
            single_turn: true,
            reason: "unit test engage".to_string(),
            expected_epoch: None,
        }
    }

    fn policy_no_audit() -> GuardPolicy {
        GuardPolicy {
            fail_closed_audit: false,
            ..GuardPolicy::default()
        }
    }

    // ------------------------------------------------------------------------
    // Policy enforcement, sparse layer mask, TTL, cooldown, CAS, Tier-4 latch
    // ------------------------------------------------------------------------

    #[test]
    fn guard_sparse_layer_mask_and_zero_op_when_disarmed() {
        let mut guard = SteeringGuard::new(policy_no_audit());
        let t0 = base_time();

        // Disarmed -> empty layer mask, 0.0 alpha, 0 extra ops.
        assert!(guard.active_layer_mask_at(t0).is_empty());
        assert_eq!(guard.effective_alpha_at(t0), 0.0);
        assert!(!guard.should_apply_layer(15, t0));

        let lease = guard.engage_at(valid_request(), t0).unwrap();
        // Sparse non-contiguous mask is sorted and deduplicated.
        assert_eq!(lease.layer_mask, vec![15, 19, 23]);
        assert_eq!(guard.active_layer_mask_at(t0), &[15, 19, 23]);
        assert!(guard.should_apply_layer(15, t0));
        assert!(!guard.should_apply_layer(16, t0));
        assert!(guard.should_apply_layer(19, t0));
        assert!(guard.should_apply_layer(23, t0));
        assert_eq!(guard.steering_epoch(), 1);

        guard.disarm_at("done", t0 + Duration::seconds(5)).unwrap();
        assert!(guard.active_layer_mask_at(t0 + Duration::seconds(5)).is_empty());
        assert_eq!(guard.effective_alpha_at(t0 + Duration::seconds(5)), 0.0);
        assert_eq!(guard.steering_epoch(), 2);
    }

    #[test]
    fn guard_rejects_missing_consent_and_allows_offline_eval() {
        let mut guard = SteeringGuard::new(policy_no_audit());
        let t0 = base_time();

        let mut req = valid_request();
        req.consent_opt_in = false;
        req.offline_eval = false;
        let err = guard.engage_at(req, t0).unwrap_err();
        assert!(err.to_string().contains("consent_opt_in"));
        assert_eq!(guard.steering_epoch(), 0);
        assert!(guard.active_layer_mask_at(t0).is_empty());

        // offline_eval is accepted when policy.allow_offline_eval == true.
        let mut eval_req = valid_request();
        eval_req.consent_opt_in = false;
        eval_req.offline_eval = true;
        assert!(guard.engage_at(eval_req, t0).is_ok());

        // When allow_offline_eval == false, offline_eval alone is rejected.
        let mut strict_policy = policy_no_audit();
        strict_policy.allow_offline_eval = false;
        let mut strict_guard = SteeringGuard::new(strict_policy);
        let mut eval_req2 = valid_request();
        eval_req2.consent_opt_in = false;
        eval_req2.offline_eval = true;
        assert!(strict_guard.engage_at(eval_req2, t0).is_err());
    }

    #[test]
    fn guard_enforces_dose_bounds_cumulative_cap_cooldown_and_ttl() {
        let policy = GuardPolicy {
            min_safe_dose: 0.01,
            max_safe_dose: 0.15,
            max_cumulative_dose: 0.25,
            cooldown_secs: 30,
            max_lease_secs: 180,
            fail_closed_audit: false,
            ..GuardPolicy::default()
        };
        let mut guard = SteeringGuard::new(policy);
        let t0 = base_time();

        // Excessive dose above max_safe_dose (0.15) rejected.
        let mut high = valid_request();
        high.rel_norm = 0.20;
        assert!(guard.engage_at(high, t0).is_err());

        // Too-low dose below min_safe_dose (0.01) rejected.
        let mut low = valid_request();
        low.rel_norm = 0.005;
        assert!(guard.engage_at(low, t0).is_err());

        // TTL exceeding max_lease_secs (180) rejected.
        let mut bad_ttl = valid_request();
        bad_ttl.ttl_secs = 181;
        assert!(guard.engage_at(bad_ttl, t0).is_err());

        // First valid engage (dose = 0.12, ttl = 60s).
        let mut r1 = valid_request();
        r1.rel_norm = 0.12;
        r1.ttl_secs = 60;
        guard.engage_at(r1, t0).unwrap();
        assert!((guard.cumulative_dose - 0.12).abs() < 1e-9);

        // Immediate second engage fails cooldown (30s required).
        let mut r2 = valid_request();
        r2.rel_norm = 0.10;
        let err = guard.engage_at(r2.clone(), t0 + Duration::seconds(10)).unwrap_err();
        assert!(err.to_string().contains("cooldown"));

        // After cooldown (35s), second engage succeeds (cumulative 0.22 <= 0.25).
        guard.engage_at(r2, t0 + Duration::seconds(35)).unwrap();
        assert!((guard.cumulative_dose - 0.22).abs() < 1e-9);

        // After another cooldown, dose 0.05 would push cumulative to 0.27 > 0.25 -> rejected.
        let mut r3 = valid_request();
        r3.rel_norm = 0.05;
        let err = guard.engage_at(r3, t0 + Duration::seconds(70)).unwrap_err();
        assert!(err.to_string().contains("cumulative"));

        // Lease expires cleanly after TTL (t0 + 35s + 120s = t0 + 155s).
        let after_expiry = t0 + Duration::seconds(160);
        assert!(guard.active_layer_mask_at(after_expiry).is_empty());
        assert_eq!(guard.effective_alpha_at(after_expiry), 0.0);
        assert!(guard.check_expiry(after_expiry).unwrap());
        assert!(guard.active_lease().is_none());
    }

    #[test]
    fn guard_enforces_mutation_killswitch_epoch_cas_and_tier4_latch() {
        let mut guard = SteeringGuard::new(GuardPolicy {
            cooldown_secs: 0,
            fail_closed_audit: false,
            ..GuardPolicy::default()
        });
        let t0 = base_time();

        // Kill-switch blocks engage.
        guard.set_mutation_enabled(false);
        assert!(guard.engage_at(valid_request(), t0).is_err());
        guard.set_mutation_enabled(true);

        // CAS epoch mismatch rejected.
        let mut bad_cas = valid_request();
        bad_cas.expected_epoch = Some(99);
        assert!(guard.engage_at(bad_cas, t0).is_err());

        // Matching CAS epoch succeeds.
        let mut ok_cas = valid_request();
        ok_cas.expected_epoch = Some(0);
        guard.engage_at(ok_cas, t0).unwrap();
        assert_eq!(guard.steering_epoch(), 1);

        // Tier-4 latch disarms immediately and blocks future re-engage.
        guard.latch_tier4("emergency test", t0 + Duration::seconds(1)).unwrap();
        assert!(guard.session_latched_tier4);
        assert!(guard.active_layer_mask_at(t0 + Duration::seconds(1)).is_empty());
        let err = guard
            .engage_at(valid_request(), t0 + Duration::seconds(2))
            .unwrap_err();
        assert!(err.to_string().contains("session_latched_tier4"));

        // Explicit admin reset clears latch and allows re-engage.
        assert!(guard
            .admin_reset_tier4_latch("", "reason", t0 + Duration::seconds(3))
            .is_err());
        guard
            .admin_reset_tier4_latch("operator-1", "reviewed telemetry", t0 + Duration::seconds(3))
            .unwrap();
        assert!(!guard.session_latched_tier4);
        assert!(guard
            .engage_at(valid_request(), t0 + Duration::seconds(4))
            .is_ok());
    }

    #[test]
    fn guard_fail_closed_audit_refuses_enabling_when_no_log_attached_but_kill_switch_always_works() {
        let mut guard = SteeringGuard::new(GuardPolicy::default());
        assert!(guard.policy().fail_closed_audit);
        assert!(!guard.is_audit_attached());
        let t0 = base_time();

        // Engaging steering stays strictly fail-closed when no audit log is attached.
        let err = guard.engage_at(valid_request(), t0).unwrap_err();
        assert!(err.to_string().contains("fail-closed audit"));
        assert_eq!(guard.steering_epoch(), 0);
        assert_eq!(guard.cumulative_dose, 0.0);
        assert!(guard.active_lease().is_none());
        assert_eq!(guard.audit_errors(), 1);

        // Emergency kill-switch (disabling steering) MUST ALWAYS succeed even with NO audit log!
        let warn = guard
            .set_mutation_enabled_audited(false, "user:admin", "incident", t0)
            .expect("disabling steering must never fail closed");
        assert!(!guard.steering_mutation_enabled);
        assert_eq!(guard.steering_epoch(), 1);
        assert!(warn.is_some(), "expected audit warning when disabling without log");
        assert!(guard.last_audit_warning().is_some());
        assert_eq!(guard.audit_errors(), 2);

        // Re-enabling steering stays strictly fail-closed without an audit log!
        let err_reenable = guard
            .set_mutation_enabled_audited(true, "user:admin", "resume", t0)
            .unwrap_err();
        assert!(err_reenable.to_string().contains("fail-closed audit"));
        assert!(!guard.steering_mutation_enabled);
        assert_eq!(guard.steering_epoch(), 1);

        // Emergency disarm, pause_hold, and Tier-4 latch all succeed without an audit log.
        guard.disarm_at("emergency_disarm", t0).unwrap();
        guard.pause_hold("emergency_pause", t0).unwrap();
        guard.latch_tier4("emergency_latch", t0).unwrap();
        assert!(guard.session_latched_tier4);

        // Tier-4 admin reset (turning steering back ON) stays strictly fail-closed.
        let err_reset = guard
            .admin_reset_tier4_latch("user:admin", "reviewed", t0)
            .unwrap_err();
        assert!(err_reset.to_string().contains("fail-closed audit"));
        assert!(guard.session_latched_tier4);
    }

    #[test]
    fn guard_emergency_kill_switch_succeeds_even_on_disk_write_failure() {
        let dir_path = std::env::temp_dir().join(format!(
            "tachibana_guard_kill_err_{}_{}",
            std::process::id(),
            TEST_COUNTER.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir_all(&dir_path).unwrap();

        let bad_log = HashChainAuditLog::deferred(&dir_path, true);
        let mut guard = SteeringGuard::new(GuardPolicy::default()).with_audit_log(bad_log);
        let t0 = base_time();

        let warn = guard
            .set_mutation_enabled_audited(false, "user:admin", "disk full incident", t0)
            .expect("kill-switch OFF must succeed even when audit write fails");
        assert!(!guard.steering_mutation_enabled);
        assert!(warn.is_some());
        assert_eq!(guard.audit_errors(), 1);

        // Turning back ON still fails closed on disk write failure.
        assert!(guard
            .set_mutation_enabled_audited(true, "user:admin", "resume", t0)
            .is_err());
        assert!(!guard.steering_mutation_enabled);

        let _ = fs::remove_dir_all(&dir_path);
    }

    #[test]
    fn hash_chain_audit_log_two_independent_handles_alternate_without_fork() {
        let path = temp_path("audit_two_handles");
        let _ = fs::remove_file(&path);
        let t0 = base_time();

        let mut h1 = HashChainAuditLog::open(&path, true).unwrap();
        let mut h2 = HashChainAuditLog::open(&path, true).unwrap();

        for i in 0..8u64 {
            let ts = t0 + Duration::seconds(i as i64);
            let e_a = h1
                .append_at("handle_1_event", i * 2 + 1, serde_json::json!({"handle": 1, "i": i}), ts)
                .unwrap();
            let e_b = h2
                .append_at("handle_2_event", i * 2 + 2, serde_json::json!({"handle": 2, "i": i}), ts)
                .unwrap();
            assert_eq!(e_a.seq, i * 2 + 1);
            assert_eq!(e_b.seq, i * 2 + 2);
            assert_eq!(e_b.prev_sha256, e_a.entry_sha256);
        }

        // Also hammer the same file concurrently from two threads with separate handles.
        let p1 = path.clone();
        let p2 = path.clone();
        let t1 = std::thread::spawn(move || {
            let mut log = HashChainAuditLog::open(&p1, true).unwrap();
            for j in 0..10u64 {
                log.append("thread_1", j, serde_json::json!({"t": 1, "j": j}))
                    .unwrap();
            }
        });
        let t2 = std::thread::spawn(move || {
            let mut log = HashChainAuditLog::open(&p2, true).unwrap();
            for j in 0..10u64 {
                log.append("thread_2", j, serde_json::json!({"t": 2, "j": j}))
                    .unwrap();
            }
        });
        t1.join().unwrap();
        t2.join().unwrap();

        assert_eq!(verify_chain(&path).unwrap(), 36);
        let _ = fs::remove_file(&path);
    }

    #[test]
    fn verify_chain_rejects_oversized_line_without_oom() {
        let path = temp_path("audit_oversized_line");
        let _ = fs::remove_file(&path);
        let huge = "a".repeat(MAX_AUDIT_LINE_BYTES + 64);
        fs::write(&path, format!("{huge}\n")).unwrap();
        let err = verify_chain(&path).unwrap_err();
        assert!(
            err.to_string().contains("exceeds maximum permitted size"),
            "unexpected error: {err:#}"
        );
        let _ = fs::remove_file(&path);
    }

    #[test]
    fn guard_set_mutation_enabled_audited_writes_hash_chain_entry() {
        let path = temp_path("mutation_audit");
        let _ = fs::remove_file(&path);
        let log = HashChainAuditLog::open(&path, true).unwrap();
        let mut guard = SteeringGuard::new(GuardPolicy::default()).with_audit_log(log);
        assert!(guard.is_audit_attached());
        let t0 = base_time();

        guard
            .set_mutation_enabled_audited(false, "user:alice", "maintenance", t0)
            .unwrap();
        assert!(!guard.steering_mutation_enabled);
        assert_eq!(guard.steering_epoch(), 1);

        guard
            .set_mutation_enabled_audited(true, "user:alice", "resume", t0 + Duration::seconds(2))
            .unwrap();
        assert!(guard.steering_mutation_enabled);
        assert_eq!(guard.steering_epoch(), 2);

        assert_eq!(verify_chain(&path).unwrap(), 2);
        let raw = fs::read_to_string(&path).unwrap();
        assert!(raw.contains("\"action\":\"set_mutation_enabled\""));
        assert!(raw.contains("\"admin_id\":\"user:alice\""));
        let _ = fs::remove_file(&path);
    }

    #[test]
    fn guard_fail_closed_audit_aborts_engage_on_write_error() {
        // Point audit log at an existing directory so OpenOptions::open fails deterministically.
        let dir_path = std::env::temp_dir().join(format!(
            "tachibana_guard_dir_err_{}_{}",
            std::process::id(),
            TEST_COUNTER.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir_all(&dir_path).unwrap();

        let bad_log = HashChainAuditLog::deferred(&dir_path, true);
        let mut guard = SteeringGuard::new(GuardPolicy::default()).with_audit_log(bad_log);
        let t0 = base_time();

        let err = guard.engage_at(valid_request(), t0).unwrap_err();
        assert!(err.to_string().contains("fail-closed audit"));
        // State MUST remain completely untouched on abort.
        assert_eq!(guard.steering_epoch(), 0);
        assert_eq!(guard.cumulative_dose, 0.0);
        assert!(guard.active_lease().is_none());
        assert!(guard.active_layer_mask_at(t0).is_empty());

        let _ = fs::remove_dir_all(&dir_path);
    }

    // ------------------------------------------------------------------------
    // Periodic Token Loop Detection & 4-Tier Relief Valve
    // ------------------------------------------------------------------------

    #[test]
    fn detect_token_loop_catches_period_2_4_8_and_ignores_normal_streams() {
        // Normal non-repeating stream.
        let normal: Vec<u32> = (100..160).collect();
        assert_eq!(detect_token_loop(&normal), None);

        // Short 2-repeat phrase of period 4 should not false-positive.
        let short_repeat = vec![10, 20, 30, 40, 10, 20, 30, 40];
        assert_eq!(detect_token_loop(&short_repeat), None);

        // Period-2 loop with non-repeating prefix.
        let p2 = vec![99, 98, 97, 7, 8, 7, 8, 7, 8];
        assert_eq!(detect_token_loop(&p2), Some(2));

        // Period-4 loop with non-repeating prefix.
        let p4 = vec![50, 51, 1, 2, 3, 4, 1, 2, 3, 4, 1, 2, 3, 4];
        assert_eq!(detect_token_loop(&p4), Some(4));

        // Period-8 loop (2 and 3 cycles) with non-repeating prefix.
        let mut p8 = vec![500, 501, 502];
        for _ in 0..3 {
            p8.extend_from_slice(&[11, 12, 13, 14, 15, 16, 17, 18]);
        }
        assert_eq!(detect_token_loop(&p8), Some(8));
    }

    #[test]
    fn relief_valve_4_tier_escalation_and_loop_triggers() {
        let mut guard = SteeringGuard::new(GuardPolicy {
            cooldown_secs: 0,
            fail_closed_audit: false,
            ..GuardPolicy::default()
        });
        let mut valve = ReliefValve::new(ReliefConfig::default());
        let t0 = base_time();

        let mut req = valid_request();
        req.alpha = 0.40;
        guard.engage_at(req, t0).unwrap();
        assert!((guard.effective_alpha_at(t0) - 0.40).abs() < 1e-9);

        // Tier 1: Warn -> advisory only, NO alpha cut.
        let ev1 = guard
            .observe_token(&mut valve, 101, 1.8, 0.1, t0)
            .unwrap()
            .expect("expected Tier 1 Warn");
        assert_eq!(ev1.tier, ReliefTier::Warn);
        assert!((guard.effective_alpha_at(t0) - 0.40).abs() < 1e-9);

        // Tier 2: StepDown -> immediate 50% alpha cut (0.40 -> 0.20).
        let ev2 = guard
            .observe_token(&mut valve, 102, 2.7, 0.1, t0)
            .unwrap()
            .expect("expected Tier 2 StepDown");
        assert_eq!(ev2.tier, ReliefTier::StepDown);
        assert!((guard.effective_alpha_at(t0) - 0.20).abs() < 1e-9);

        // Feed a period-4 loop -> triggers Tier 3 PauseHold with detected_period = Some(4).
        let loop_tokens = [1, 2, 3, 4, 1, 2, 3, 4, 1, 2, 3, 4];
        let mut tier3_ev = None;
        for &tok in &loop_tokens {
            if let Some(ev) = guard.observe_token(&mut valve, tok, 0.2, 0.1, t0).unwrap() {
                tier3_ev = Some(ev);
                break;
            }
        }
        let ev3 = tier3_ev.expect("period-4 loop must trigger Tier 3 PauseHold");
        assert_eq!(ev3.tier, ReliefTier::PauseHold);
        assert_eq!(ev3.detected_period, Some(4));
        assert_eq!(guard.effective_alpha_at(t0), 0.0);
        assert!(guard.active_layer_mask_at(t0).is_empty());

        // Second loop alarm in the same session escalates to Tier 4 SessionLatch!
        let loop_p2 = [9, 10, 9, 10, 9, 10];
        let mut tier4_ev = None;
        for &tok in &loop_p2 {
            if let Some(ev) = guard.observe_token(&mut valve, tok, 0.2, 0.1, t0).unwrap() {
                tier4_ev = Some(ev);
                break;
            }
        }
        let ev4 = tier4_ev.expect("second loop must escalate to Tier 4 SessionLatch");
        assert_eq!(ev4.tier, ReliefTier::SessionLatch);
        assert_eq!(ev4.detected_period, Some(2));
        assert!(guard.session_latched_tier4);
        assert!(guard.engage_at(valid_request(), t0 + Duration::seconds(1)).is_err());
    }

    // ------------------------------------------------------------------------
    // Windowed Interoception & Dual-Layer Labels
    // ------------------------------------------------------------------------

    #[test]
    fn interoception_window_suppresses_single_token_spike_and_preserves_dual_labels() {
        let mut window = InteroceptionWindow::default();
        assert_eq!(window.min_window_tokens(), 8);

        // Single token -> low_sample_warning emitted, marked unstable.
        window.push(
            TelemetrySample::new(1, 42, 0.40, 0.10, 2.5, 12.0)
                .with_projection("resid_post.L19.axis0", 0.15),
        );
        let snap1 = window.snapshot_at(base_time());
        assert_eq!(snap1.window_tokens, 1);
        assert!(!snap1.stable_window);
        assert!(snap1.low_sample_warning.is_some());

        // Register a custom dual-label anatomical probe.
        window
            .register_metric(MetricSpec {
                id: "resid_post.L19.axis0".to_string(),
                measurement_label: "resid_post.L19 dot unit_v0".to_string(),
                interpretation_label: "hypothesis: calm-vs-strain contrastive projection".to_string(),
                baseline_range: Some((-0.5, 0.5)),
            })
            .unwrap();

        // Fill window to 10 tokens with 9 normal tokens (~0.40) and 1 huge single-token spike (50.0).
        for idx in 2..=9 {
            window.push(
                TelemetrySample::new(idx, 100 + idx as u32, 0.40, 0.10, 2.5, 12.0)
                    .with_projection("resid_post.L19.axis0", 0.15),
            );
        }
        window.push(
            TelemetrySample::new(10, 999, 50.0, 0.95, 9.5, 12.0)
                .with_projection("resid_post.L19.axis0", 25.0),
        );

        let snap = window.snapshot_at(base_time());
        assert_eq!(snap.window_tokens, 10);
        assert!(snap.stable_window);
        assert!(snap.low_sample_warning.is_none());

        // Every metric preserves distinct non-empty dual-layer labels.
        assert!(!snap.metrics.is_empty());
        for m in &snap.metrics {
            assert!(!m.measurement_label.is_empty());
            assert!(!m.interpretation_label.is_empty());
            assert_ne!(m.measurement_label, m.interpretation_label);
            assert!(m.stable);
        }

        // Single-token spike of 50.0 inflates raw mean (~5.36), but robust median & trimmed_mean
        // stay anchored at 0.40 and within baseline!
        let turb = snap.metrics.iter().find(|m| m.id == "turbulence").unwrap();
        assert!((turb.stats.median - 0.40).abs() < 1e-9);
        assert!((turb.stats.trimmed_mean - 0.40).abs() < 1e-9);
        assert_eq!(turb.within_baseline, Some(true));
        assert!(turb.stats.mean > 5.0);
    }

    // ------------------------------------------------------------------------
    // Hash-Chained, fsync-ed Audit Log & Tamper Detection
    // ------------------------------------------------------------------------

    #[test]
    fn hash_chain_audit_log_roundtrip_resume_and_tamper_detection() {
        let path = temp_path("audit_chain");
        let _ = fs::remove_file(&path);
        let t0 = base_time();

        {
            let mut log = HashChainAuditLog::open(&path, true).unwrap();
            let e1 = log
                .append_at("engage", 1, serde_json::json!({"alpha": 0.25, "layers": [15, 19]}), t0)
                .unwrap();
            assert_eq!(e1.seq, 1);
            assert_eq!(e1.prev_sha256, AUDIT_GENESIS_SHA256);

            let e2 = log
                .append_at(
                    "relief_tier2_step_down",
                    2,
                    serde_json::json!({"alpha": 0.125}),
                    t0 + Duration::seconds(2),
                )
                .unwrap();
            assert_eq!(e2.seq, 2);
            assert_eq!(e2.prev_sha256, e1.entry_sha256);
        }

        // Re-open existing file and append a third entry seamlessly.
        {
            let mut log = HashChainAuditLog::open(&path, true).unwrap();
            let e3 = log
                .append_at(
                    "disarm",
                    3,
                    serde_json::json!({"reason": "complete"}),
                    t0 + Duration::seconds(5),
                )
                .unwrap();
            assert_eq!(e3.seq, 3);
        }

        assert_eq!(verify_chain(&path).unwrap(), 3);
        assert_eq!(HashChainAuditLog::verify_chain(&path).unwrap(), 3);

        // Tamper 1: modify a single byte in the payload of line 1 ("0.25" -> "0.26").
        let original = fs::read_to_string(&path).unwrap();
        let tampered_byte = original.replacen("0.25", "0.26", 1);
        assert_ne!(original, tampered_byte);
        let p_tamper = temp_path("audit_tamper_byte");
        fs::write(&p_tamper, &tampered_byte).unwrap();
        assert!(verify_chain(&p_tamper).is_err());

        // Tamper 2: delete the middle line (line 2).
        let lines: Vec<&str> = original.lines().collect();
        let deleted = format!("{}\n{}\n", lines[0], lines[2]);
        let p_deleted = temp_path("audit_deleted");
        fs::write(&p_deleted, &deleted).unwrap();
        assert!(verify_chain(&p_deleted).is_err());

        // Tamper 3: reorder lines 2 and 3.
        let reordered = format!("{}\n{}\n{}\n", lines[0], lines[2], lines[1]);
        let p_reordered = temp_path("audit_reordered");
        fs::write(&p_reordered, &reordered).unwrap();
        assert!(verify_chain(&p_reordered).is_err());

        // Cleanup temporary test files.
        let _ = fs::remove_file(&path);
        let _ = fs::remove_file(&p_tamper);
        let _ = fs::remove_file(&p_deleted);
        let _ = fs::remove_file(&p_reordered);
    }

    #[test]
    fn oversized_audit_reason_is_sanitized_and_never_corrupts_chain() {
        let path = temp_path("audit_oversized_reason");
        let log = HashChainAuditLog::open(&path, true).unwrap();
        let mut guard = SteeringGuard::new(GuardPolicy::default()).with_audit_log(log);
        let huge_reason = "x".repeat(1_250_000);
        guard.disarm(&huge_reason).unwrap();
        guard
            .set_mutation_enabled_audited(false, "admin", "kill", Utc::now())
            .unwrap();
        guard
            .set_mutation_enabled_audited(true, "admin", "restore", Utc::now())
            .unwrap();

        let count = verify_chain(&path).expect("chain must remain valid after 1.25 MB reason");
        assert_eq!(count, 3);
        let reopened = HashChainAuditLog::open(&path, true).expect("reopening chain must succeed");
        assert_eq!(reopened.next_seq, 4);
        let _ = fs::remove_file(&path);
    }
}
