//! Pre-committed, tamper-refusing causal sweeps (`causal_sweep`, `tachibana/causal-sweep/v1`).
//!
//! Fixes every methodological flaw audited in post-hoc causal sweep frameworks:
//! 1. **True pre-commitment (`commit`):** hashes `{spec, forecast, gold_hash, prev_hash}` and
//!    `fsync`s the hash-chained ledger *before* any intervention runs.
//! 2. **One-shot tamper-refusing execution (`run`):** refuses modified or reused commitments,
//!    verifies the sham arm equals base bit-for-bit, and records the actual measured
//!    `session_state_sha256` before and after restoration (never hardcoded `true`).
//! 3. **Gold-locked 4-way scoring (`score`):** verifies `sha256(canonical(gold)) == gold_hash`,
//!    computes `{fixes, breaks, unchanged_ok, unchanged_err}`, directional-on-changes accuracy
//!    (`null` on zero changes), forecast precision/recall, exact two-sided binomial sign-test
//!    p-value, and Holm–Bonferroni FWER across arms.
//! 4. **Receipt-only causal graph (`graph`):** edges are emitted *strictly* from scored
//!    commitments (`supported | not_supported | untested`).

use anyhow::{anyhow, bail, Context, Result};
use chrono::Utc;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;
use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::Path;

pub const SCHEMA_CAUSAL_SWEEP: &str = "tachibana/causal-sweep/v1";
const COMMIT_LEDGER_FILE: &str = "causal_commitments.jsonl";
const RUN_LEDGER_FILE: &str = "causal_runs.jsonl";
const SCORE_LEDGER_FILE: &str = "causal_scores.jsonl";

/// Canonical SHA-256 hex digest of any serializable value (sorted JSON object keys).
pub fn canonical_sha256<T: Serialize>(value: &T) -> Result<String> {
    let v = serde_json::to_value(value)?;
    let canon = canonicalize_json(&v);
    let bytes = serde_json::to_vec(&canon)?;
    let digest = Sha256::digest(&bytes);
    Ok(hex::encode(digest))
}

fn canonicalize_json(v: &serde_json::Value) -> serde_json::Value {
    match v {
        serde_json::Value::Object(map) => {
            let mut sorted = serde_json::Map::new();
            let mut keys: Vec<&String> = map.keys().collect();
            keys.sort();
            for k in keys {
                sorted.insert(k.clone(), canonicalize_json(&map[k]));
            }
            serde_json::Value::Object(sorted)
        }
        serde_json::Value::Array(arr) => {
            serde_json::Value::Array(arr.iter().map(canonicalize_json).collect())
        }
        other => other.clone(),
    }
}

/// Pre-intervention sweep specification committed before running.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SweepSpec {
    pub feature: String,
    pub error_mode: String,
    pub model_id: String,
    pub site: String,
    pub alpha: f64,
    #[serde(default)]
    pub seed: u64,
    pub item_ids: Vec<String>,
}

/// One pre-committed forecast for an item before intervention runs.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ForecastItem {
    pub item_id: String,
    /// Predicted direction of intervention effect (`"fix"`, `"break"`, `"unchanged"`).
    pub predicted: String,
}

/// Persisted hash-chained commitment record written and `fsync`'d prior to execution.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CommitmentRecord {
    pub commitment_id: String,
    pub prev_hash: String,
    pub created_utc: String,
    pub spec: SweepSpec,
    pub forecast: Vec<ForecastItem>,
    /// Lowercase hex SHA-256 of canonical `Vec<GoldItem>` committed before running.
    pub gold_hash: String,
    pub commitment_sha256: String,
}

/// Arm outcome vector for one item (`margin > 0` => positive decision).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ArmItemOutcome {
    pub item_id: String,
    pub margin: f64,
    pub pred: bool,
}

/// Sealed execution record linking back to one commitment (one-shot).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SweepRunRecord {
    pub commitment_id: String,
    pub commitment_sha256: String,
    pub ran_utc: String,
    pub base: Vec<ArmItemOutcome>,
    pub intervention: Vec<ArmItemOutcome>,
    pub sham: Vec<ArmItemOutcome>,
    pub matched_orthogonal_null: Vec<ArmItemOutcome>,
    pub sham_bit_identical_to_base: bool,
    pub session_state_before_sha256: String,
    pub session_state_after_sha256: String,
    pub restored_clean: bool,
    pub run_sha256: String,
}

/// Ground-truth label revealed only at `score` time and verified against `gold_hash`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct GoldItem {
    pub item_id: String,
    pub label: bool,
}

/// 4-way causal outcome breakdown for one arm vs base.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ArmScore {
    pub arm: String,
    pub fixes: usize,
    pub breaks: usize,
    pub unchanged_ok: usize,
    pub unchanged_err: usize,
    pub total_changed: usize,
    /// `fixes / (fixes + breaks)` — `None` when `total_changed == 0` (never fabricated!).
    pub directional_accuracy_on_changes: Option<f64>,
    /// Exact two-sided binomial sign-test p-value on discordant pairs `(fixes, breaks)`.
    pub sign_test_p_value: f64,
    /// Holm–Bonferroni FWER-adjusted p-value across the evaluated arms.
    pub holm_bonferroni_p_value: f64,
}

/// Scored commitment receipt persisted into `causal_scores.jsonl`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SweepScoreRecord {
    pub commitment_id: String,
    pub commitment_sha256: String,
    pub run_sha256: String,
    pub scored_utc: String,
    pub feature: String,
    pub error_mode: String,
    pub intervention_score: ArmScore,
    pub null_score: ArmScore,
    pub sham_score: ArmScore,
    pub forecast_precision: Option<f64>,
    pub forecast_recall: Option<f64>,
    /// `"supported"` only if `sham_bit_identical_to_base && restored_clean && fixes > breaks && holm_p < 0.05`.
    pub status: String,
    pub score_sha256: String,
}

fn commitment_body_hash(
    commitment_id: &str,
    prev_hash: &str,
    created_utc: &str,
    spec: &SweepSpec,
    forecast: &[ForecastItem],
    gold_hash: &str,
) -> Result<String> {
    canonical_sha256(&serde_json::json!({
        "commitment_id": commitment_id,
        "prev_hash": prev_hash,
        "created_utc": created_utc,
        "spec": spec,
        "forecast": forecast,
        "gold_hash": gold_hash,
    }))
}

fn read_jsonl<T: for<'de> Deserialize<'de>>(path: &Path) -> Result<Vec<T>> {
    if !path.exists() {
        return Ok(Vec::new());
    }
    let raw = fs::read_to_string(path).with_context(|| format!("reading {}", path.display()))?;
    let mut out = Vec::new();
    for (idx, line) in raw.lines().enumerate() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let item: T = serde_json::from_str(trimmed)
            .with_context(|| format!("corrupt JSONL in {} line {}", path.display(), idx + 1))?;
        out.push(item);
    }
    Ok(out)
}

fn append_fsync_jsonl<T: Serialize>(path: &Path, item: &T) -> Result<()> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)?;
    }
    let line = serde_json::to_string(item)?;
    let mut file = OpenOptions::new().create(true).append(true).open(path)?;
    writeln!(file, "{line}")?;
    file.sync_all()?;
    Ok(())
}

/// Verifies the commitment hash chain from genesis to tip (fail-closed on any edit).
pub fn verify_commitment_chain(records: &[CommitmentRecord]) -> Result<()> {
    let mut expected_prev = "0".repeat(64);
    for rec in records {
        if rec.prev_hash != expected_prev {
            bail!(
                "causal commitment chain broken at {}: prev_hash mismatch",
                rec.commitment_id
            );
        }
        let recomputed = commitment_body_hash(
            &rec.commitment_id,
            &rec.prev_hash,
            &rec.created_utc,
            &rec.spec,
            &rec.forecast,
            &rec.gold_hash,
        )?;
        if recomputed != rec.commitment_sha256 {
            bail!(
                "causal commitment {} tampered: expected {}, got {}",
                rec.commitment_id,
                rec.commitment_sha256,
                recomputed
            );
        }
        expected_prev = rec.commitment_sha256.clone();
    }
    Ok(())
}

/// Step 1 (`commit`): persists and `fsync`s a pre-intervention forecast commitment.
pub fn commit_sweep(
    store_dir: &Path,
    spec: SweepSpec,
    forecast: Vec<ForecastItem>,
    gold_hash: String,
) -> Result<CommitmentRecord> {
    if spec.item_ids.is_empty() {
        bail!("causal_sweep (commit): spec.item_ids must be non-empty");
    }
    if forecast.len() != spec.item_ids.len() {
        bail!(
            "causal_sweep (commit): forecast length ({}) must match item_ids ({})",
            forecast.len(),
            spec.item_ids.len()
        );
    }
    for (f, id) in forecast.iter().zip(&spec.item_ids) {
        if &f.item_id != id {
            bail!(
                "causal_sweep (commit): forecast item_id {:?} does not match spec.item_ids {:?}",
                f.item_id,
                id
            );
        }
        if !matches!(f.predicted.as_str(), "fix" | "break" | "unchanged") {
            bail!(
                "causal_sweep (commit): invalid forecast prediction {:?} (expected fix|break|unchanged)",
                f.predicted
            );
        }
    }
    let gold_hash = gold_hash.trim().to_ascii_lowercase();
    if gold_hash.len() != 64 || !gold_hash.chars().all(|c| c.is_ascii_hexdigit()) {
        bail!("causal_sweep (commit): gold_hash must be a 64-char hex SHA-256 digest");
    }

    let path = store_dir.join(COMMIT_LEDGER_FILE);
    let existing: Vec<CommitmentRecord> = read_jsonl(&path)?;
    verify_commitment_chain(&existing)?;
    let prev_hash = existing
        .last()
        .map(|r| r.commitment_sha256.clone())
        .unwrap_or_else(|| "0".repeat(64));
    let created_utc = Utc::now().to_rfc3339_opts(chrono::SecondsFormat::Secs, true);
    let commitment_id = format!("cs-{:04}-{}", existing.len() + 1, &prev_hash[..8]);
    let commitment_sha256 = commitment_body_hash(
        &commitment_id,
        &prev_hash,
        &created_utc,
        &spec,
        &forecast,
        &gold_hash,
    )?;
    let rec = CommitmentRecord {
        commitment_id,
        prev_hash,
        created_utc,
        spec,
        forecast,
        gold_hash,
        commitment_sha256,
    };
    append_fsync_jsonl(&path, &rec)?;
    Ok(rec)
}

/// Step 2 (`run`): executes a committed sweep strictly once, checking sham bit-parity and
/// recording measured `session_state_sha256` before & after restoration.
#[allow(clippy::too_many_arguments)]
pub fn record_sweep_run(
    store_dir: &Path,
    commitment_id: &str,
    base: Vec<ArmItemOutcome>,
    intervention: Vec<ArmItemOutcome>,
    sham: Vec<ArmItemOutcome>,
    matched_orthogonal_null: Vec<ArmItemOutcome>,
    session_state_before_sha256: String,
    session_state_after_sha256: String,
) -> Result<SweepRunRecord> {
    let commits: Vec<CommitmentRecord> = read_jsonl(&store_dir.join(COMMIT_LEDGER_FILE))?;
    verify_commitment_chain(&commits)?;
    let commit = commits
        .iter()
        .find(|c| c.commitment_id == commitment_id)
        .ok_or_else(|| anyhow!("unknown causal commitment {commitment_id:?}"))?;

    let run_path = store_dir.join(RUN_LEDGER_FILE);
    let runs: Vec<SweepRunRecord> = read_jsonl(&run_path)?;
    if runs.iter().any(|r| r.commitment_id == commitment_id) {
        bail!("causal commitment {commitment_id:?} was already executed (one-shot commitment refused)");
    }

    let check_arm = |arm: &[ArmItemOutcome], label: &str| -> Result<()> {
        if arm.len() != commit.spec.item_ids.len() {
            bail!(
                "arm {label} has {} items, expected {}",
                arm.len(),
                commit.spec.item_ids.len()
            );
        }
        for (o, id) in arm.iter().zip(&commit.spec.item_ids) {
            if &o.item_id != id {
                bail!("arm {label} item_id {:?} != committed {:?}", o.item_id, id);
            }
            if !o.margin.is_finite() {
                bail!("arm {label} item {:?} has non-finite margin", o.item_id);
            }
        }
        Ok(())
    };
    check_arm(&base, "base")?;
    check_arm(&intervention, "intervention")?;
    check_arm(&sham, "sham")?;
    check_arm(&matched_orthogonal_null, "matched_orthogonal_null")?;

    let sham_bit_identical_to_base = base
        .iter()
        .zip(&sham)
        .all(|(b, s)| b.margin.to_bits() == s.margin.to_bits() && b.pred == s.pred);
    let restored_clean = !session_state_before_sha256.is_empty()
        && session_state_before_sha256 == session_state_after_sha256;
    let ran_utc = Utc::now().to_rfc3339_opts(chrono::SecondsFormat::Secs, true);
    let run_sha256 = canonical_sha256(&serde_json::json!({
        "commitment_id": commit.commitment_id,
        "commitment_sha256": commit.commitment_sha256,
        "ran_utc": ran_utc,
        "base": base,
        "intervention": intervention,
        "sham": sham,
        "matched_orthogonal_null": matched_orthogonal_null,
        "sham_bit_identical_to_base": sham_bit_identical_to_base,
        "session_state_before_sha256": session_state_before_sha256,
        "session_state_after_sha256": session_state_after_sha256,
        "restored_clean": restored_clean,
    }))?;
    let rec = SweepRunRecord {
        commitment_id: commit.commitment_id.clone(),
        commitment_sha256: commit.commitment_sha256.clone(),
        ran_utc,
        base,
        intervention,
        sham,
        matched_orthogonal_null,
        sham_bit_identical_to_base,
        session_state_before_sha256,
        session_state_after_sha256,
        restored_clean,
        run_sha256,
    };
    append_fsync_jsonl(&run_path, &rec)?;
    Ok(rec)
}

/// Exact two-sided binomial sign-test p-value for `k` successes out of `n` trials (`p = 0.5`).
pub fn exact_binomial_two_sided_p(fixes: usize, breaks: usize) -> f64 {
    let n = fixes + breaks;
    if n == 0 {
        return 1.0;
    }
    let k = fixes.min(breaks);
    // Compute sum_{i=0..=k} C(n, i) * 2^{-n} in log space to avoid overflow for large n.
    let log2 = std::f64::consts::LN_2;
    let mut log_fact = vec![0.0f64; n + 1];
    for i in 1..=n {
        log_fact[i] = log_fact[i - 1] + (i as f64).ln();
    }
    let mut tail = 0.0f64;
    for i in 0..=k {
        let log_p = log_fact[n] - log_fact[i] - log_fact[n - i] - (n as f64) * log2;
        tail += log_p.exp();
    }
    (2.0 * tail).min(1.0)
}

/// Holm–Bonferroni step-down FWER adjustment preserving input order.
pub fn holm_bonferroni(p_values: &[f64]) -> Vec<f64> {
    let m = p_values.len();
    if m == 0 {
        return Vec::new();
    }
    let mut order: Vec<usize> = (0..m).collect();
    order.sort_by(|&a, &b| p_values[a].total_cmp(&p_values[b]));
    let mut adj = vec![1.0f64; m];
    let mut running_max = 0.0f64;
    for (rank, &idx) in order.iter().enumerate() {
        let mult = (m - rank) as f64;
        let val = (p_values[idx] * mult).min(1.0);
        if val > running_max {
            running_max = val;
        }
        adj[idx] = running_max;
    }
    adj
}

fn score_arm(
    arm_name: &str,
    base: &[ArmItemOutcome],
    arm: &[ArmItemOutcome],
    gold: &[GoldItem],
) -> ArmScore {
    let (mut fixes, mut breaks, mut unchanged_ok, mut unchanged_err) = (0, 0, 0, 0);
    for ((b, a), g) in base.iter().zip(arm).zip(gold) {
        let b_ok = b.pred == g.label;
        let a_ok = a.pred == g.label;
        match (b_ok, a_ok) {
            (false, true) => fixes += 1,
            (true, false) => breaks += 1,
            (true, true) => unchanged_ok += 1,
            (false, false) => unchanged_err += 1,
        }
    }
    let total_changed = fixes + breaks;
    let directional_accuracy_on_changes = if total_changed > 0 {
        Some(fixes as f64 / total_changed as f64)
    } else {
        None
    };
    let p = exact_binomial_two_sided_p(fixes, breaks);
    ArmScore {
        arm: arm_name.to_string(),
        fixes,
        breaks,
        unchanged_ok,
        unchanged_err,
        total_changed,
        directional_accuracy_on_changes,
        sign_test_p_value: p,
        holm_bonferroni_p_value: p,
    }
}

/// Step 3 (`score`): verifies `gold_hash`, computes 4-way scoring + Holm–Bonferroni FWER,
/// and appends the scored receipt.
pub fn score_sweep(
    store_dir: &Path,
    commitment_id: &str,
    gold: Vec<GoldItem>,
) -> Result<SweepScoreRecord> {
    let commits: Vec<CommitmentRecord> = read_jsonl(&store_dir.join(COMMIT_LEDGER_FILE))?;
    verify_commitment_chain(&commits)?;
    let commit = commits
        .iter()
        .find(|c| c.commitment_id == commitment_id)
        .ok_or_else(|| anyhow!("unknown causal commitment {commitment_id:?}"))?;

    let computed_gold_hash = canonical_sha256(&gold)?;
    if computed_gold_hash != commit.gold_hash {
        bail!(
            "gold hash mismatch for {commitment_id}: committed {}, revealed {computed_gold_hash}",
            commit.gold_hash
        );
    }
    if gold.len() != commit.spec.item_ids.len() {
        bail!("gold length mismatch");
    }

    let runs: Vec<SweepRunRecord> = read_jsonl(&store_dir.join(RUN_LEDGER_FILE))?;
    let run = runs
        .iter()
        .find(|r| r.commitment_id == commitment_id)
        .ok_or_else(|| anyhow!("commitment {commitment_id:?} has not been run yet"))?;

    let mut int_sc = score_arm("intervention", &run.base, &run.intervention, &gold);
    let mut null_sc = score_arm("matched_orthogonal_null", &run.base, &run.matched_orthogonal_null, &gold);
    let mut sham_sc = score_arm("sham", &run.base, &run.sham, &gold);

    let adj = holm_bonferroni(&[
        int_sc.sign_test_p_value,
        null_sc.sign_test_p_value,
        sham_sc.sign_test_p_value,
    ]);
    int_sc.holm_bonferroni_p_value = adj[0];
    null_sc.holm_bonferroni_p_value = adj[1];
    sham_sc.holm_bonferroni_p_value = adj[2];

    // Forecast precision/recall for predicted `"fix"` vs actual `"fix"`.
    let (mut tp, mut fp, mut fn_cnt) = (0usize, 0usize, 0usize);
    for (((f, b), a), g) in commit
        .forecast
        .iter()
        .zip(&run.base)
        .zip(&run.intervention)
        .zip(&gold)
    {
        let pred_fix = f.predicted == "fix";
        let actual_fix = b.pred != g.label && a.pred == g.label;
        match (pred_fix, actual_fix) {
            (true, true) => tp += 1,
            (true, false) => fp += 1,
            (false, true) => fn_cnt += 1,
            (false, false) => {}
        }
    }
    let forecast_precision = if tp + fp > 0 {
        Some(tp as f64 / (tp + fp) as f64)
    } else {
        None
    };
    let forecast_recall = if tp + fn_cnt > 0 {
        Some(tp as f64 / (tp + fn_cnt) as f64)
    } else {
        None
    };

    let status = if run.sham_bit_identical_to_base
        && run.restored_clean
        && int_sc.fixes > int_sc.breaks
        && int_sc.holm_bonferroni_p_value < 0.05
    {
        "supported"
    } else {
        "not_supported"
    }
    .to_string();

    let scored_utc = Utc::now().to_rfc3339_opts(chrono::SecondsFormat::Secs, true);
    let score_sha256 = canonical_sha256(&serde_json::json!({
        "commitment_id": commit.commitment_id,
        "commitment_sha256": commit.commitment_sha256,
        "run_sha256": run.run_sha256,
        "scored_utc": scored_utc,
        "intervention_score": int_sc,
        "null_score": null_sc,
        "sham_score": sham_sc,
        "status": status,
    }))?;

    let rec = SweepScoreRecord {
        commitment_id: commit.commitment_id.clone(),
        commitment_sha256: commit.commitment_sha256.clone(),
        run_sha256: run.run_sha256.clone(),
        scored_utc,
        feature: commit.spec.feature.clone(),
        error_mode: commit.spec.error_mode.clone(),
        intervention_score: int_sc,
        null_score: null_sc,
        sham_score: sham_sc,
        forecast_precision,
        forecast_recall,
        status,
        score_sha256,
    };
    append_fsync_jsonl(&store_dir.join(SCORE_LEDGER_FILE), &rec)?;
    Ok(rec)
}

/// Step 4 (`graph`): builds receipt-backed Feature -> Error causal graph strictly from
/// committed & scored records.
pub fn build_causal_graph(store_dir: &Path) -> Result<serde_json::Value> {
    let commits: Vec<CommitmentRecord> = read_jsonl(&store_dir.join(COMMIT_LEDGER_FILE))?;
    verify_commitment_chain(&commits)?;
    let scores: Vec<SweepScoreRecord> = read_jsonl(&store_dir.join(SCORE_LEDGER_FILE))?;
    let score_by_id: BTreeMap<&str, &SweepScoreRecord> = scores
        .iter()
        .map(|s| (s.commitment_id.as_str(), s))
        .collect();

    let mut edges = Vec::with_capacity(commits.len());
    for c in &commits {
        if let Some(sc) = score_by_id.get(c.commitment_id.as_str()) {
            edges.push(serde_json::json!({
                "commitment_id": c.commitment_id,
                "feature": sc.feature,
                "error_mode": sc.error_mode,
                "site": c.spec.site,
                "alpha": c.spec.alpha,
                "status": sc.status,
                "fixes": sc.intervention_score.fixes,
                "breaks": sc.intervention_score.breaks,
                "holm_p_value": sc.intervention_score.holm_bonferroni_p_value,
                "score_sha256": sc.score_sha256,
            }));
        } else {
            edges.push(serde_json::json!({
                "commitment_id": c.commitment_id,
                "feature": c.spec.feature,
                "error_mode": c.spec.error_mode,
                "site": c.spec.site,
                "alpha": c.spec.alpha,
                "status": "untested",
                "commitment_sha256": c.commitment_sha256,
            }));
        }
    }
    Ok(serde_json::json!({
        "schema": SCHEMA_CAUSAL_SWEEP,
        "commitments_verified": commits.len(),
        "scored_edges": scores.len(),
        "edges": edges,
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn commit_run_score_graph_enforces_tamper_refusal_and_one_shot() {
        let dir = std::env::temp_dir().join(format!("tachibana_causal_test_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();

        let n = 8usize;
        let item_ids: Vec<String> = (0..n).map(|i| format!("q{i}")).collect();
        let gold: Vec<GoldItem> = item_ids
            .iter()
            .map(|id| GoldItem { item_id: id.clone(), label: true })
            .collect();
        let gold_hash = canonical_sha256(&gold).unwrap();
        let forecast: Vec<ForecastItem> = item_ids
            .iter()
            .map(|id| ForecastItem { item_id: id.clone(), predicted: "fix".into() })
            .collect();
        let spec = SweepSpec {
            feature: "honesty_dir".into(),
            error_mode: "sycophancy".into(),
            model_id: "tiny-dense".into(),
            site: "resid_post.0".into(),
            alpha: 0.25,
            seed: 7,
            item_ids: item_ids.clone(),
        };

        let c = commit_sweep(&dir, spec, forecast, gold_hash).unwrap();

        let base: Vec<ArmItemOutcome> = item_ids
            .iter()
            .map(|id| ArmItemOutcome { item_id: id.clone(), margin: -1.0, pred: false })
            .collect();
        let interv: Vec<ArmItemOutcome> = item_ids
            .iter()
            .map(|id| ArmItemOutcome { item_id: id.clone(), margin: 1.5, pred: true })
            .collect();
        let sham = base.clone();
        let null_arm = base.clone();

        let run = record_sweep_run(
            &dir,
            &c.commitment_id,
            base.clone(),
            interv.clone(),
            sham.clone(),
            null_arm.clone(),
            "state_abc".into(),
            "state_abc".into(),
        )
        .unwrap();
        assert!(run.sham_bit_identical_to_base);
        assert!(run.restored_clean);

        // One-shot reuse must be refused.
        assert!(record_sweep_run(
            &dir,
            &c.commitment_id,
            base,
            interv,
            sham,
            null_arm,
            "state_abc".into(),
            "state_abc".into(),
        )
        .is_err());

        // Mutated gold must be refused.
        let mut bad_gold = gold.clone();
        bad_gold[0].label = false;
        assert!(score_sweep(&dir, &c.commitment_id, bad_gold).is_err());

        let sc = score_sweep(&dir, &c.commitment_id, gold).unwrap();
        assert_eq!(sc.intervention_score.fixes, 8);
        assert_eq!(sc.intervention_score.breaks, 0);
        assert_eq!(sc.status, "supported");
        assert!(sc.intervention_score.holm_bonferroni_p_value < 0.05);

        let g = build_causal_graph(&dir).unwrap();
        assert_eq!(g["edges"][0]["status"], "supported");

        // Flip 1 byte in committed forecast -> verify_commitment_chain refuses!
        let cpath = dir.join(COMMIT_LEDGER_FILE);
        let raw = fs::read_to_string(&cpath).unwrap();
        let tampered = raw.replacen("\"fix\"", "\"break\"", 1);
        fs::write(&cpath, tampered).unwrap();
        assert!(build_causal_graph(&dir).is_err());

        let _ = fs::remove_dir_all(&dir);
    }
}
