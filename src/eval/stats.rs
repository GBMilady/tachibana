//! Bootstrap statistics over documents. Every estimate is a ratio of sums
//! (`sum(numerator) / sum(denominator)`, for example NLL over tokens), so resampling is over
//! whole documents and long documents weigh more, as they do in the pooled CE.

use crate::sample::Rng;
use serde::{Deserialize, Serialize};

fn d_resamples() -> usize {
    1000
}
fn d_seed() -> u64 {
    1337
}
fn d_level() -> f64 {
    0.95
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct BootstrapSpec {
    /// 0 turns intervals off (they collapse to the point estimate).
    #[serde(default = "d_resamples")]
    pub resamples: usize,
    #[serde(default = "d_seed")]
    pub seed: u64,
    #[serde(default = "d_level")]
    pub level: f64,
}

impl Default for BootstrapSpec {
    fn default() -> Self {
        Self { resamples: d_resamples(), seed: d_seed(), level: d_level() }
    }
}

/// Uniform index below `n`.
pub fn pick(rng: &mut Rng, n: usize) -> usize {
    (((rng.next_u64() >> 11) as u128 * n as u128) >> 53) as usize
}

pub fn ratio(items: &[(f64, f64)]) -> f64 {
    let (num, den) = items.iter().fold((0.0, 0.0), |(a, b), &(n, d)| (a + n, b + d));
    if den > 0.0 {
        num / den
    } else {
        f64::NAN
    }
}

/// Linear-interpolated quantile of a sorted slice.
fn quantile(sorted: &[f64], q: f64) -> f64 {
    if sorted.is_empty() {
        return f64::NAN;
    }
    let pos = q.clamp(0.0, 1.0) * (sorted.len() - 1) as f64;
    let (lo, hi) = (pos.floor() as usize, pos.ceil() as usize);
    sorted[lo] + (sorted[hi] - sorted[lo]) * (pos - lo as f64)
}

fn interval(mut samples: Vec<f64>, level: f64, point: f64) -> [f64; 2] {
    samples.retain(|v| v.is_finite());
    if samples.is_empty() {
        return [point, point];
    }
    samples.sort_by(|a, b| a.total_cmp(b));
    let tail = (1.0 - level.clamp(0.0, 1.0)) / 2.0;
    [quantile(&samples, tail), quantile(&samples, 1.0 - tail)]
}

/// Percentile bootstrap interval for `sum(num) / sum(den)` over documents.
pub fn bootstrap_ratio(items: &[(f64, f64)], spec: &BootstrapSpec) -> [f64; 2] {
    let point = ratio(items);
    let n = items.len();
    if n == 0 || spec.resamples == 0 {
        return [point, point];
    }
    let mut rng = Rng::new(spec.seed);
    let mut samples = Vec::with_capacity(spec.resamples);
    for _ in 0..spec.resamples {
        let (mut num, mut den) = (0.0, 0.0);
        for _ in 0..n {
            let (a, b) = items[pick(&mut rng, n)];
            num += a;
            den += b;
        }
        samples.push(if den > 0.0 { num / den } else { f64::NAN });
    }
    interval(samples, spec.level, point)
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct PairedDelta {
    /// `ratio(b) - ratio(a)`.
    pub delta: f64,
    pub ci95: [f64; 2],
    /// The interval excludes zero.
    pub significant: bool,
}

/// Paired bootstrap for the difference of two ratios measured on the same documents: each
/// resample draws the same documents for both sides. `None` when the sides do not have the
/// same number of documents.
pub fn paired_bootstrap(a: &[(f64, f64)], b: &[(f64, f64)], spec: &BootstrapSpec) -> Option<PairedDelta> {
    if a.len() != b.len() || a.is_empty() {
        return None;
    }
    let delta = ratio(b) - ratio(a);
    let n = a.len();
    if spec.resamples == 0 {
        return Some(PairedDelta { delta, ci95: [delta, delta], significant: delta != 0.0 });
    }
    let mut rng = Rng::new(spec.seed);
    let mut samples = Vec::with_capacity(spec.resamples);
    for _ in 0..spec.resamples {
        let (mut an, mut ad, mut bn, mut bd) = (0.0, 0.0, 0.0, 0.0);
        for _ in 0..n {
            let i = pick(&mut rng, n);
            an += a[i].0;
            ad += a[i].1;
            bn += b[i].0;
            bd += b[i].1;
        }
        samples.push(if ad > 0.0 && bd > 0.0 { bn / bd - an / ad } else { f64::NAN });
    }
    let ci95 = interval(samples, spec.level, delta);
    Some(PairedDelta { delta, ci95, significant: ci95[0] > 0.0 || ci95[1] < 0.0 })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn interval_of_a_known_case() {
        // 400 documents of one token each, half with loss 0 and half with loss 1: the mean is
        // 0.5 with standard error 0.025, so the 95 % interval is 0.5 +- 0.049
        let items: Vec<(f64, f64)> = (0..400).map(|i| ((i % 2) as f64, 1.0)).collect();
        let ci = bootstrap_ratio(&items, &BootstrapSpec { resamples: 4000, seed: 7, level: 0.95 });
        assert!((ci[0] - 0.451).abs() < 0.008 && (ci[1] - 0.549).abs() < 0.008, "{ci:?}");
        // identical documents: no spread at all
        let same = vec![(2.0, 4.0); 50];
        assert_eq!(bootstrap_ratio(&same, &BootstrapSpec::default()), [0.5, 0.5]);
        // seeded
        let spec = BootstrapSpec { resamples: 200, seed: 3, level: 0.95 };
        assert_eq!(bootstrap_ratio(&items, &spec), bootstrap_ratio(&items, &spec));
        assert_eq!(bootstrap_ratio(&[], &spec)[0].is_nan(), true);
    }

    #[test]
    fn a_side_compared_with_itself_has_no_difference() {
        let items: Vec<(f64, f64)> = (0..64).map(|i| (1.0 + (i % 7) as f64, 3.0 + (i % 5) as f64)).collect();
        let d = paired_bootstrap(&items, &items, &BootstrapSpec::default()).unwrap();
        assert_eq!((d.delta, d.ci95, d.significant), (0.0, [0.0, 0.0], false));
        // a constant shift on every document is detected with a tight interval
        let worse: Vec<(f64, f64)> = items.iter().map(|&(n, d)| (n + 0.1 * d, d)).collect();
        let d = paired_bootstrap(&items, &worse, &BootstrapSpec::default()).unwrap();
        assert!((d.delta - 0.1).abs() < 1e-12 && d.significant && (d.ci95[1] - d.ci95[0]) < 1e-9, "{d:?}");
        assert!(paired_bootstrap(&items, &items[..10], &BootstrapSpec::default()).is_none());
    }
}
