//! Near-duplicate detection. This is this tool's design: the training filter only drops
//! exact duplicates (`filter_slop.py::filter_jsonl`, the `duplicate` reason).
//!
//! Measure: Jaccard similarity of word `k`-shingles (default 3) over the lower-cased visible
//! Lain turns with punctuation removed. Candidates come from MinHash signatures with LSH
//! banding, so the cost stays near linear; every candidate pair is then checked with the
//! exact Jaccard value. A record is a near-duplicate when its similarity to an earlier kept
//! record of the same bank reaches the threshold.

use std::collections::{HashMap, HashSet};

const HASHES: usize = 32;
const BANDS: usize = 16;
const ROWS: usize = HASHES / BANDS;

fn fnv1a(bytes: &[u8], seed: u64) -> u64 {
    let mut h = 0xcbf29ce484222325u64 ^ seed.wrapping_mul(0x9E3779B97F4A7C15);
    for &b in bytes {
        h ^= b as u64;
        h = h.wrapping_mul(0x100000001b3);
    }
    // final avalanche so close inputs do not give close hashes
    h ^= h >> 33;
    h = h.wrapping_mul(0xff51afd7ed558ccd);
    h ^= h >> 33;
    h
}

/// Stable 64-bit hash used for every deterministic ordering in the stager.
pub fn stable_hash(text: &str, seed: u64) -> u64 {
    fnv1a(text.as_bytes(), seed)
}

/// The shingle set of a text: hashes of each run of `k` consecutive normalised words.
/// A text shorter than `k` words is one shingle.
pub fn shingles(text: &str, k: usize) -> HashSet<u64> {
    let norm: String = text.chars().map(|c| if c.is_alphanumeric() { c.to_ascii_lowercase() } else { ' ' }).collect();
    let words: Vec<&str> = norm.split_whitespace().collect();
    let k = k.max(1);
    let mut out = HashSet::new();
    if words.is_empty() {
        return out;
    }
    if words.len() < k {
        out.insert(fnv1a(words.join(" ").as_bytes(), 0));
        return out;
    }
    for w in words.windows(k) {
        out.insert(fnv1a(w.join(" ").as_bytes(), 0));
    }
    out
}

pub fn jaccard(a: &HashSet<u64>, b: &HashSet<u64>) -> f64 {
    if a.is_empty() && b.is_empty() {
        return 1.0;
    }
    let inter = a.iter().filter(|x| b.contains(x)).count();
    inter as f64 / (a.len() + b.len() - inter) as f64
}

fn signature(sh: &HashSet<u64>) -> [u64; HASHES] {
    let mut sig = [u64::MAX; HASHES];
    for &s in sh {
        for (i, slot) in sig.iter_mut().enumerate() {
            // one multiply-xorshift permutation per signature position
            let mut h = s ^ (i as u64 + 1).wrapping_mul(0x9E3779B97F4A7C15);
            h ^= h >> 31;
            h = h.wrapping_mul(0xbf58476d1ce4e5b9);
            h ^= h >> 29;
            if h < *slot {
                *slot = h;
            }
        }
    }
    sig
}

/// For each text, in order: `Some((index of the earlier kept text it duplicates, similarity))`
/// or `None` when it is kept. Deterministic for a given order.
pub fn near_duplicates(texts: &[&str], k: usize, threshold: f64) -> Vec<Option<(usize, f64)>> {
    let mut out = vec![None; texts.len()];
    let mut kept_shingles: Vec<Option<HashSet<u64>>> = vec![None; texts.len()];
    let mut buckets: HashMap<(usize, u64), Vec<usize>> = HashMap::new();
    for (i, t) in texts.iter().enumerate() {
        let sh = shingles(t, k);
        let sig = signature(&sh);
        let keys: Vec<(usize, u64)> = (0..BANDS)
            .map(|b| {
                let mut h = 0xcbf29ce484222325u64;
                for r in 0..ROWS {
                    h = (h ^ sig[b * ROWS + r]).wrapping_mul(0x100000001b3);
                }
                (b, h)
            })
            .collect();
        let mut candidates: Vec<usize> = keys.iter().filter_map(|key| buckets.get(key)).flatten().copied().collect();
        candidates.sort_unstable();
        candidates.dedup();
        let mut best: Option<(usize, f64)> = None;
        for c in candidates {
            if let Some(other) = &kept_shingles[c] {
                let j = jaccard(&sh, other);
                if j >= threshold && best.map(|(_, bj)| j > bj).unwrap_or(true) {
                    best = Some((c, j));
                }
            }
        }
        if best.is_some() {
            out[i] = best;
        } else {
            for key in keys {
                buckets.entry(key).or_default().push(i);
            }
            kept_shingles[i] = Some(sh);
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shingle_similarity() {
        let a = shingles("The hum of the power lines is loud tonight.", 3);
        let b = shingles("the hum of the power lines is loud tonight", 3);
        assert_eq!(jaccard(&a, &b), 1.0, "case and punctuation do not count");
        let c = shingles("The hum of the power lines is quiet tonight.", 3);
        let j = jaccard(&a, &c);
        assert!(j > 0.3 && j < 0.8, "{j}");
        assert_eq!(shingles("hi", 3).len(), 1);
        assert!(shingles("", 3).is_empty());
    }

    #[test]
    fn finds_near_duplicates_and_keeps_the_first() {
        let texts = [
            "I can hear your console humming from here, it sounds warm and old and a little tired tonight.",
            "Nothing like the first one at all, this is about protocol seven and the knights.",
            "I can hear your console humming from here, it sounds warm and old and a little tired today.",
            "I can hear your console humming from here, it sounds warm and old and a little tired tonight!",
            "Completely different words about a bear and pajamas and a monitor in a dark room.",
        ];
        let r = near_duplicates(&texts, 3, 0.8);
        assert!(r[0].is_none() && r[1].is_none() && r[4].is_none());
        assert_eq!(r[2].map(|(i, _)| i), Some(0));
        assert_eq!(r[3], Some((0, 1.0)));
        // order-stable
        assert_eq!(near_duplicates(&texts, 3, 0.8), r);
        // a threshold of 1.0 keeps the merely similar one
        assert!(near_duplicates(&texts, 3, 1.0)[2].is_none());
    }
}
