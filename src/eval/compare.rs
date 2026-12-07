//! Run-to-run comparison: two report files (the v1 `Report` or the v2 `SuiteReport`),
//! rows matched by model, variant and dataset, CE deltas with intervals, and a
//! regression verdict.
//!
//! How the interval of a delta is formed, best available first:
//! * `paired-bootstrap`: both rows carry per-document sums over the same documents
//!   (`SuiteSpec::keep_per_doc`);
//! * `interval`: both rows carry a `ci95`; the half-widths are combined as independent
//!   (root of the sum of squares), which is conservative for runs on the same documents;
//! * `point`: no interval (v1 reports have none), the delta alone is compared with the
//!   threshold.

use super::stats::{paired_bootstrap, BootstrapSpec};
use anyhow::{anyhow, bail, Context, Result};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::path::Path;

pub const SCHEMA: &str = "lain-eval/compare/v1";

fn d_threshold() -> f64 {
    0.01
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CompareSpec {
    /// A row regressed when its CE rose by more than this many nats (B against A) and,
    /// where an interval exists, the interval lies above zero.
    #[serde(default = "d_threshold")]
    pub threshold: f64,
    #[serde(default)]
    pub bootstrap: BootstrapSpec,
}

impl Default for CompareSpec {
    fn default() -> Self {
        Self { threshold: d_threshold(), bootstrap: BootstrapSpec::default() }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CompareRow {
    pub model_id: String,
    pub variant: String,
    pub dataset: String,
    pub ce_a: f64,
    pub ce_b: f64,
    /// `ce_b - ce_a`: positive is worse.
    pub delta: f64,
    pub ci95: Option<[f64; 2]>,
    /// `paired-bootstrap`, `interval` or `point`.
    pub method: String,
    pub tokens_a: u64,
    pub tokens_b: u64,
    pub regressed: bool,
    pub improved: bool,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CompareReport {
    pub schema: String,
    pub a: String,
    pub b: String,
    pub threshold: f64,
    pub rows: Vec<CompareRow>,
    /// Rows of one report with no partner in the other (`model / variant / dataset`).
    pub only_in_a: Vec<String>,
    pub only_in_b: Vec<String>,
    /// Any row regressed.
    pub regressed: bool,
}

struct Row {
    model: String,
    variant: String,
    dataset: String,
    ce: f64,
    tokens: u64,
    ci95: Option<[f64; 2]>,
    per_doc: Option<Vec<(f64, f64)>>,
}

fn pair(v: &Value) -> Option<[f64; 2]> {
    let a = v.as_array()?;
    Some([a.first()?.as_f64()?, a.get(1)?.as_f64()?])
}

/// Rows of a v1 `Report` or a v2 `SuiteReport`, with a label for the report.
fn rows_of(v: &Value) -> Result<(String, Vec<Row>)> {
    let s = |x: &Value, k: &str| x.get(k).and_then(|y| y.as_str()).unwrap_or("").to_string();
    if v.get("schema").and_then(|x| x.as_str()) == Some(super::suite::SCHEMA) {
        let rows = v.get("rows").and_then(|r| r.as_array()).ok_or_else(|| anyhow!("v2 report without rows"))?;
        let out = rows
            .iter()
            .map(|r| Row {
                model: s(r, "model_id"),
                variant: s(r, "variant"),
                dataset: s(r, "dataset"),
                ce: r.get("ce").and_then(|x| x.as_f64()).unwrap_or(f64::NAN),
                tokens: r.get("tokens").and_then(|x| x.as_u64()).unwrap_or(0),
                ci95: r.get("ci95").and_then(pair),
                per_doc: r.get("per_doc").and_then(|p| p.as_array()).map(|a| a.iter().filter_map(pair).map(|[n, d]| (n, d)).collect()),
            })
            .collect();
        return Ok((format!("suite v2, {}", s(v, "generated_utc")), out));
    }
    if let Some(results) = v.get("results").and_then(|r| r.as_array()) {
        // v1: one row per model and variant over the whole prompt set
        let builtin = v.get("prompts").and_then(|p| p.as_array()).map(|ps| ps.iter().all(|p| p.get("source").and_then(|x| x.as_str()) == Some("eval_prompts.json"))).unwrap_or(true);
        let dataset = if builtin { "builtin" } else { "v1-prompts" };
        let out = results
            .iter()
            .map(|r| Row {
                model: s(r, "model_id"),
                variant: s(r, "variant"),
                dataset: dataset.to_string(),
                ce: r.get("ce").and_then(|x| x.as_f64()).unwrap_or(f64::NAN),
                tokens: r.get("tokens_scored").and_then(|x| x.as_u64()).unwrap_or(0),
                ci95: None,
                per_doc: None,
            })
            .collect();
        return Ok((format!("report v1, {}", s(v, "generated_utc")), out));
    }
    bail!("not an eval report: neither a `{}` schema nor a v1 `results` array", super::suite::SCHEMA)
}

/// Compares report B against report A (both as parsed JSON).
pub fn compare(a: &Value, b: &Value, spec: &CompareSpec) -> Result<CompareReport> {
    let (a_label, a_rows) = rows_of(a).context("report A")?;
    let (b_label, b_rows) = rows_of(b).context("report B")?;
    let key = |r: &Row| format!("{} / {} / {}", r.model, r.variant, r.dataset);
    let mut rows = Vec::new();
    let mut only_in_a = Vec::new();
    for ra in &a_rows {
        let Some(rb) = b_rows.iter().find(|rb| rb.model == ra.model && rb.variant == ra.variant && rb.dataset == ra.dataset) else {
            only_in_a.push(key(ra));
            continue;
        };
        let delta = rb.ce - ra.ce;
        let paired = match (&ra.per_doc, &rb.per_doc) {
            (Some(pa), Some(pb)) => paired_bootstrap(pa, pb, &spec.bootstrap),
            _ => None,
        };
        let (ci95, method) = if let Some(p) = paired {
            (Some(p.ci95), "paired-bootstrap")
        } else if let (Some(ca), Some(cb)) = (ra.ci95, rb.ci95) {
            let hw = (((ca[1] - ca[0]) / 2.0).powi(2) + ((cb[1] - cb[0]) / 2.0).powi(2)).sqrt();
            (Some([delta - hw, delta + hw]), "interval")
        } else {
            (None, "point")
        };
        let regressed = delta > spec.threshold && ci95.map(|c| c[0] > 0.0).unwrap_or(true);
        let improved = delta < -spec.threshold && ci95.map(|c| c[1] < 0.0).unwrap_or(true);
        rows.push(CompareRow { model_id: ra.model.clone(), variant: ra.variant.clone(), dataset: ra.dataset.clone(), ce_a: ra.ce, ce_b: rb.ce, delta, ci95, method: method.to_string(), tokens_a: ra.tokens, tokens_b: rb.tokens, regressed, improved });
    }
    let only_in_b = b_rows.iter().filter(|rb| !a_rows.iter().any(|ra| ra.model == rb.model && ra.variant == rb.variant && ra.dataset == rb.dataset)).map(key).collect();
    let regressed = rows.iter().any(|r| r.regressed);
    Ok(CompareReport { schema: SCHEMA.to_string(), a: a_label, b: b_label, threshold: spec.threshold, rows, only_in_a, only_in_b, regressed })
}

/// Compares two report files.
pub fn compare_files(a: &Path, b: &Path, spec: &CompareSpec) -> Result<CompareReport> {
    let read = |p: &Path| -> Result<Value> { serde_json::from_str(&std::fs::read_to_string(p).with_context(|| format!("reading {}", p.display()))?).with_context(|| format!("parsing {}", p.display())) };
    let mut r = compare(&read(a)?, &read(b)?, spec)?;
    r.a = format!("{} ({})", a.display(), r.a);
    r.b = format!("{} ({})", b.display(), r.b);
    Ok(r)
}

impl CompareReport {
    pub fn to_json(&self) -> String {
        serde_json::to_string_pretty(self).unwrap_or_else(|_| "{}".into())
    }

    pub fn to_markdown(&self) -> String {
        let mut s = format!("# Eval comparison\n\nA: {}\nB: {}\n\nVerdict: **{}** (threshold {:+.4} nats).\n\n", self.a, self.b, if self.regressed { "REGRESSED" } else { "no regression" }, self.threshold);
        s.push_str("| Model | Variant | Dataset | CE A | CE B | Δ | 95 % CI | Method | |\n|---|---|---|---:|---:|---:|---|---|---|\n");
        for r in &self.rows {
            let ci = r.ci95.map(|c| format!("[{:+.4}, {:+.4}]", c[0], c[1])).unwrap_or_else(|| "—".into());
            let mark = if r.regressed {
                "regressed"
            } else if r.improved {
                "improved"
            } else {
                ""
            };
            s.push_str(&format!("| {} | {} | {} | {:.4} | {:.4} | {:+.4} | {} | {} | {} |\n", r.model_id, r.variant, r.dataset, r.ce_a, r.ce_b, r.delta, ci, r.method, mark));
        }
        for (label, list) in [("Only in A", &self.only_in_a), ("Only in B", &self.only_in_b)] {
            if !list.is_empty() {
                s.push_str(&format!("\n{label}: {}\n", list.join("; ")));
            }
        }
        s
    }
}
