//! Teacher-forced scoring of one document, with the masks and buckets training reports.
//!
//! * all tokens: every target given the tokens before it (`eval_lain_val_ce` "total",
//!   `eval_validation_ce`);
//! * buckets, as `eval_lain_val_ce` (`ablate_codesign.py`): `special` when the target ID is
//!   below 32, `post_special` when the input is and the target is not, `plain` otherwise;
//! * Lain turns only, as `build_sft_examples` (`train_lain.py`): a target counts from the
//!   position whose input is `<|lain|>` up to and including the `<|end|>` or `<|eos|>`
//!   target, with an optional weight on action-token targets (IDs 10..=24). The weighted CE
//!   is `sum(w * nll) / sum(w)`; with weight 1.0 it is the masked CE of `compute_eval_ppl`
//!   (`eval_lain.py`).

use super::data::{Doc, LongDocs};
use crate::model::{Session, Stats};
use crate::sample::{argmax, Sampler};
use serde::{Deserialize, Serialize};
use std::sync::atomic::{AtomicBool, Ordering};

pub const SPECIAL_ID_CAP: u32 = 32;
pub const ID_EOS: u32 = 1;
pub const ID_LAIN: u32 = 4;
pub const ID_END: u32 = 5;
pub const ACTION_ID_MIN: u32 = 10;
pub const ACTION_ID_MAX: u32 = 24;

/// Which targets the headline CE of a row is taken over.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Mask {
    All,
    LainTurns,
}

pub const BUCKETS: [&str; 3] = ["special", "post_special", "plain"];

/// Sums for one document; ratios are formed after pooling documents.
#[derive(Debug, Clone, Default)]
pub struct DocScore {
    pub windows: u32,
    /// Scored targets.
    pub tokens: u64,
    pub nll: f64,
    /// Lain-turn mask: sum of weights, weighted NLL, targets with weight > 0.
    pub lain_weight: f64,
    pub lain_nll: f64,
    pub lain_tokens: u64,
    /// `special`, `post_special`, `plain`.
    pub bucket_nll: [f64; 3],
    pub bucket_n: [u64; 3],
    /// Targets that were the model's argmax.
    pub top1: u64,
    /// Bytes of text behind the scored targets, when the document carries byte counts.
    pub bytes: Option<u64>,
    pub stats: Stats,
}

/// Per-target loss weights of `build_sft_examples` over consecutive pairs of `tokens`:
/// 0 outside Lain turns, 1 inside, `action_weight` on action-token targets inside.
pub fn lain_weights(tokens: &[u32], action_weight: f64) -> Vec<f64> {
    let mut w = Vec::with_capacity(tokens.len().saturating_sub(1));
    let mut in_lain = false;
    for pair in tokens.windows(2) {
        let (x, y) = (pair[0], pair[1]);
        if x == ID_LAIN {
            in_lain = true;
        }
        w.push(if in_lain {
            if (ACTION_ID_MIN..=ACTION_ID_MAX).contains(&y) {
                action_weight
            } else {
                1.0
            }
        } else {
            0.0
        });
        if y == ID_END || y == ID_EOS {
            in_lain = false;
        }
    }
    w
}

/// The (start, length) token windows a document is scored in for a context of `cap`.
pub fn windows_of(len: usize, cap: usize, long: LongDocs) -> Vec<(usize, usize)> {
    match long {
        LongDocs::Truncate => {
            let n = len.min(cap + 1);
            if n >= 2 {
                vec![(0, n)]
            } else {
                Vec::new()
            }
        }
        LongDocs::Windows => (0..len).step_by(cap.max(1)).map(|s| (s, (len - s).min(cap))).filter(|&(_, n)| n >= 2).collect(),
    }
}

/// Targets a document contributes for a context of `cap`.
pub fn scored_targets(len: usize, cap: usize, long: LongDocs) -> usize {
    windows_of(len, cap, long).iter().map(|&(_, n)| n - 1).sum()
}

/// Scores one document on a session (reset before each window). Token IDs must be below the
/// model's vocabulary. Returns `None` when cancelled.
pub fn score_doc(session: &mut Session, sampler: &mut Sampler, doc: &Doc, long: LongDocs, action_weight: f64, cancel: &AtomicBool) -> Option<DocScore> {
    let cap = session.capacity();
    let toks = &doc.tokens;
    // the Lain mask is defined on the sequence training would see
    let seen = match long {
        LongDocs::Truncate => &toks[..toks.len().min(cap + 1)],
        LongDocs::Windows => &toks[..],
    };
    let weights = lain_weights(seen, action_weight);
    let mut out = DocScore { bytes: doc.token_bytes.as_ref().map(|_| 0), ..Default::default() };
    for (start, n) in windows_of(toks.len(), cap, long) {
        session.reset();
        out.windows += 1;
        for j in 0..n - 1 {
            if cancel.load(Ordering::Relaxed) {
                return None;
            }
            let i = start + j;
            let (x, y) = (toks[i], toks[i + 1]);
            let logits = session.step(x);
            let nll = sampler.nll(logits, y);
            out.top1 += (argmax(logits) == y) as u64;
            out.tokens += 1;
            out.nll += nll;
            let w = weights[i];
            if w > 0.0 {
                out.lain_weight += w;
                out.lain_nll += w * nll;
                out.lain_tokens += 1;
            }
            let b = if y < SPECIAL_ID_CAP {
                0
            } else if x < SPECIAL_ID_CAP {
                1
            } else {
                2
            };
            out.bucket_nll[b] += nll;
            out.bucket_n[b] += 1;
            if let (Some(total), Some(tb)) = (out.bytes.as_mut(), doc.token_bytes.as_ref()) {
                *total += tb[i + 1] as u64;
            }
        }
        out.stats.merge(&session.stats);
    }
    Some(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lain_weights_follow_build_sft_examples() {
        // <|bos|> <|user|> 40 <|end|> <|lain|> <mood:(20) 41 >(22) 42 <|end|> <|eos|>
        let t = [0u32, 3, 40, 5, 4, 20, 41, 22, 42, 5, 1];
        assert_eq!(lain_weights(&t, 1.5), vec![0.0, 0.0, 0.0, 0.0, 1.5, 1.0, 1.5, 1.0, 1.0, 0.0]);
        // a reply cut before its <|end|> stays in the mask to the end
        assert_eq!(lain_weights(&[4, 50, 51], 1.0), vec![1.0, 1.0]);
        assert!(lain_weights(&[7], 1.0).is_empty());
    }

    #[test]
    fn windows_follow_the_two_rules() {
        assert_eq!(windows_of(10, 4, LongDocs::Truncate), vec![(0, 5)]);
        assert_eq!(windows_of(3, 4, LongDocs::Truncate), vec![(0, 3)]);
        assert_eq!(windows_of(10, 4, LongDocs::Windows), vec![(0, 4), (4, 4), (8, 2)]);
        assert_eq!(windows_of(9, 4, LongDocs::Windows), vec![(0, 4), (4, 4)]);
        assert_eq!(scored_targets(10, 4, LongDocs::Windows), 7);
        assert_eq!(scored_targets(10, 4, LongDocs::Truncate), 4);
        assert_eq!(scored_targets(1, 4, LongDocs::Truncate), 0);
    }
}
