//! The golden check: a model against its `golden_check.json` (the PyTorch reference's
//! top-8 logits and full-vocabulary mean / std on a short prompt), at the tolerances of
//! the acceptance spec. One routine for the `verify` op and for the watcher's `verify`
//! step; the comparison is the one `tests/parity.rs` makes.
//!
//! What is here: the tolerances, which entries of a golden file are checked and in which
//! mode, and the check of one entry. What stays with each caller: reading the file, what a
//! missing file or entry means, and the shape of its result.

use crate::model::{Model, QuantMode, Session};
use serde_json::Value;
use std::fmt;
use std::sync::Arc;

/// The file, inside a model directory.
pub const FILE: &str = "golden_check.json";
/// Mean absolute error over the reference's top-8 logits, and the bound on the
/// full-vocabulary mean and std: strictly below this.
pub const MAE_TOL: f64 = 1e-4;
/// The largest error over the top-8 logits: strictly below this.
pub const MAX_TOL: f64 = 1e-3;

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Tolerances {
    pub mae: f64,
    pub max: f64,
}

impl Default for Tolerances {
    fn default() -> Self {
        Self { mae: MAE_TOL, max: MAX_TOL }
    }
}

/// The entries to check in a golden file, in order: `(entry name, mode, MoE top-k)`.
/// `fp32` and `qat_sim` always; `fp32_k2` / `fp32_k4` when the file has them (a MoE).
pub fn plan(g: &Value) -> Vec<(&'static str, QuantMode, Option<usize>)> {
    let mut plan = vec![("fp32", QuantMode::FP32, None), ("qat_sim", QuantMode::N64, None)];
    if g.get("fp32_k2").is_some() {
        plan.push(("fp32_k2", QuantMode::FP32, Some(2)));
    }
    if g.get("fp32_k4").is_some() {
        plan.push(("fp32_k4", QuantMode::FP32, Some(4)));
    }
    plan
}

/// An entry that cannot be checked at all.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum EntryError {
    /// `prompt_ids` or `top8_ids` is not an array.
    NotArray(&'static str),
    /// `prompt_ids` or `top8_ids` holds something that is not a token ID.
    BadId(&'static str),
    NoTopLogits,
    /// Empty or over-long prompt, fewer than five reference logits, IDs and logits of
    /// different lengths, or an ID outside the vocabulary.
    Malformed,
}

impl EntryError {
    /// The `verify` op's wording, which it prefixes with the entry's name.
    pub fn what(&self) -> &'static str {
        match self {
            EntryError::NotArray(_) => "expected an array",
            EntryError::BadId(_) => "bad token id",
            EntryError::NoTopLogits => "no top8_logits",
            EntryError::Malformed => "malformed golden entry",
        }
    }
}

/// The watcher's wording.
impl fmt::Display for EntryError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            EntryError::NotArray(field) | EntryError::BadId(field) => write!(f, "no {field}"),
            other => f.write_str(other.what()),
        }
    }
}

impl std::error::Error for EntryError {}

/// One way an entry is outside the tolerances.
#[derive(Debug, Clone, PartialEq)]
pub enum Failure {
    Mae { mae: f64, tol: f64 },
    Max { max: f64, tol: f64 },
    MeanStd { mean_delta: f64, std_delta: f64 },
    Argmax { got: u32, want: u32 },
    Top5 { got: Vec<u32>, want: Vec<u32> },
}

impl Failure {
    /// As `Display`, but a top-5 mismatch without the two lists: the watcher's ledger line.
    pub fn terse(&self) -> String {
        match self {
            Failure::Top5 { .. } => "top-5 differs".to_string(),
            other => other.to_string(),
        }
    }
}

impl fmt::Display for Failure {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Failure::Mae { mae, tol } => write!(f, "top-8 logit MAE {mae:.3e} >= {tol:.0e}"),
            Failure::Max { max, tol } => write!(f, "max logit error {max:.3e} >= {tol:.0e}"),
            Failure::MeanStd { mean_delta, std_delta } => write!(f, "full-vocab mean/std off by {mean_delta:.3e}/{std_delta:.3e}"),
            Failure::Argmax { got, want } => write!(f, "argmax {got} != {want}"),
            Failure::Top5 { got, want } => write!(f, "top-5 {got:?} != {want:?}"),
        }
    }
}

/// One entry checked: the numbers, and every way it is outside the tolerances.
#[derive(Debug, Clone, PartialEq)]
pub struct Check {
    pub top8_mae: f64,
    pub max_err: f64,
    pub mean_delta: f64,
    pub std_delta: f64,
    pub argmax_ok: bool,
    pub top5_ok: bool,
    pub failures: Vec<Failure>,
}

impl Check {
    pub fn pass(&self) -> bool {
        self.failures.is_empty()
    }
}

fn ids(g: &Value, field: &'static str) -> Result<Vec<u32>, EntryError> {
    g[field].as_array().ok_or(EntryError::NotArray(field))?.iter().map(|x| x.as_u64().map(|x| x as u32).ok_or(EntryError::BadId(field))).collect()
}

/// Feeds the entry's prompt to `model` in `quant` (at `top_k` experts when given) and
/// compares the last position's logits with the entry: top-8 MAE below `tol.mae`, top-8
/// max error below `tol.max`, full-vocabulary mean and std within `tol.mae`, the same
/// argmax and the same top-5.
pub fn check(model: &Arc<Model>, g: &Value, quant: QuantMode, top_k: Option<usize>, tol: Tolerances) -> Result<Check, EntryError> {
    let prompt = ids(g, "prompt_ids")?;
    let top_ids = ids(g, "top8_ids")?;
    let top_logits: Vec<f64> = g["top8_logits"].as_array().ok_or(EntryError::NoTopLogits)?.iter().filter_map(|x| x.as_f64()).collect();
    if prompt.is_empty() || prompt.len() > model.capacity() || top_ids.len() < 5 || top_ids.len() != top_logits.len() || top_ids.iter().chain(&prompt).any(|&i| i as usize >= model.cfg.vocab_size) {
        return Err(EntryError::Malformed);
    }
    let mut s = Session::new(model.clone(), quant);
    if let Some(k) = top_k {
        s.set_top_k(k);
    }
    let logits = s.feed(&prompt).to_vec();
    let mut order: Vec<u32> = (0..logits.len() as u32).collect();
    order.sort_by(|&a, &b| logits[b as usize].total_cmp(&logits[a as usize]));
    let errs: Vec<f64> = top_ids.iter().zip(&top_logits).map(|(&i, &l)| (logits[i as usize] as f64 - l).abs()).collect();
    let mae = errs.iter().sum::<f64>() / errs.len() as f64;
    let max = errs.iter().cloned().fold(0.0, f64::max);
    let n = logits.len() as f64;
    let mu = logits.iter().map(|&v| v as f64).sum::<f64>() / n;
    let std = (logits.iter().map(|&v| (v as f64 - mu).powi(2)).sum::<f64>() / (n - 1.0)).sqrt();
    let d_mean = (mu - g["logit_mean"].as_f64().unwrap_or(f64::NAN)).abs();
    let d_std = (std - g["logit_std"].as_f64().unwrap_or(f64::NAN)).abs();
    let argmax_ok = order[0] == top_ids[0];
    let top5_ok = order[..5] == top_ids[..5];
    // `!(x < tol)`, not `x >= tol`: a NaN is a failure
    let mut failures = Vec::new();
    if !(mae < tol.mae) {
        failures.push(Failure::Mae { mae, tol: tol.mae });
    }
    if !(max < tol.max) {
        failures.push(Failure::Max { max, tol: tol.max });
    }
    if !(d_mean < tol.mae) || !(d_std < tol.mae) {
        failures.push(Failure::MeanStd { mean_delta: d_mean, std_delta: d_std });
    }
    if !argmax_ok {
        failures.push(Failure::Argmax { got: order[0], want: top_ids[0] });
    }
    if !top5_ok {
        failures.push(Failure::Top5 { got: order[..5].to_vec(), want: top_ids[..5].to_vec() });
    }
    Ok(Check { top8_mae: mae, max_err: max, mean_delta: d_mean, std_delta: d_std, argmax_ok, top5_ok, failures })
}
