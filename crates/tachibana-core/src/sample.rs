//! Sampling (temperature + nucleus, as `LainModel.generate`) and per-token distribution
//! statistics. The RNG is a seeded xoshiro256++; it is deterministic per seed but does not
//! reproduce torch's `multinomial` stream.

use crate::blas::exp_inplace;

#[derive(Debug, Clone)]
pub struct Rng {
    s: [u64; 4],
}

impl Rng {
    pub fn new(seed: u64) -> Self {
        // splitmix64 expansion
        let mut z = seed;
        let mut next = || {
            z = z.wrapping_add(0x9E3779B97F4A7C15);
            let mut x = z;
            x = (x ^ (x >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
            x = (x ^ (x >> 27)).wrapping_mul(0x94D049BB133111EB);
            x ^ (x >> 31)
        };
        Self { s: [next(), next(), next(), next()] }
    }

    pub fn next_u64(&mut self) -> u64 {
        let s = &mut self.s;
        let r = s[0].wrapping_add(s[3]).rotate_left(23).wrapping_add(s[0]);
        let t = s[1] << 17;
        s[2] ^= s[0];
        s[3] ^= s[1];
        s[1] ^= s[2];
        s[0] ^= s[3];
        s[2] ^= t;
        s[3] = s[3].rotate_left(45);
        r
    }

    /// Uniform in [0, 1).
    pub fn next_f64(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 * (1.0 / (1u64 << 53) as f64)
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SampleParams {
    /// `<= 0` is greedy argmax.
    pub temperature: f32,
    /// Nucleus mass; `>= 1` (or `<= 0`) disables it.
    pub top_p: f32,
}

/// What the model thought of one emitted token, measured on its own T=1 distribution.
#[derive(Debug, Clone, Copy, Default)]
pub struct TokenStat {
    pub id: u32,
    /// ln p(token), nats.
    pub logprob: f32,
    /// Entropy of the next-token distribution, nats.
    pub entropy: f32,
    /// Rank of the token in the distribution (0 = argmax).
    pub rank: u32,
}

pub fn argmax(logits: &[f32]) -> u32 {
    let mut best = 0;
    for (i, &v) in logits.iter().enumerate() {
        if v > logits[best] {
            best = i;
        }
    }
    best as u32
}

/// Reusable buffers for sampling over the vocabulary.
#[derive(Default)]
pub struct Sampler {
    probs: Vec<f32>,
    idx: Vec<u32>,
}

impl Sampler {
    /// `(log Z, entropy)` of softmax(logits), in nats.
    fn log_z_entropy(&mut self, logits: &[f32]) -> (f64, f64) {
        let m = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        self.probs.clear();
        self.probs.extend(logits.iter().map(|&l| l - m));
        exp_inplace(&mut self.probs);
        let z: f64 = self.probs.iter().map(|&p| p as f64).sum();
        let log_z = m as f64 + z.ln();
        // H = log Z - E[logit]
        let e: f64 = self.probs.iter().zip(logits).map(|(&p, &l)| p as f64 * l as f64).sum::<f64>() / z;
        (log_z, (log_z - e).max(0.0))
    }

    /// Statistics of `id` under the model's T=1 distribution.
    pub fn stat(&mut self, logits: &[f32], id: u32) -> TokenStat {
        let (log_z, h) = self.log_z_entropy(logits);
        let l = logits[id as usize];
        let rank = logits.iter().filter(|&&v| v > l).count() as u32;
        TokenStat { id, logprob: (l as f64 - log_z) as f32, entropy: h as f32, rank }
    }

    /// Natural-log probability of `id` (exact CE term), f64.
    pub fn nll(&mut self, logits: &[f32], id: u32) -> f64 {
        let (log_z, _) = self.log_z_entropy(logits);
        log_z - logits[id as usize] as f64
    }

    /// Temperature + nucleus sampling, following the reference `generate`: softmax(logits/T),
    /// keep tokens whose preceding cumulative mass is <= top_p, renormalize, draw.
    pub fn sample(&mut self, logits: &[f32], p: SampleParams, rng: &mut Rng) -> u32 {
        if p.temperature <= 0.0 {
            return argmax(logits);
        }
        let m = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let inv_t = 1.0 / p.temperature;
        self.probs.clear();
        self.probs.extend(logits.iter().map(|&l| (l - m) * inv_t));
        exp_inplace(&mut self.probs);
        let z: f64 = self.probs.iter().map(|&v| v as f64).sum();
        let u = rng.next_f64();
        if !(p.top_p > 0.0 && p.top_p < 1.0) {
            let target = u * z;
            let mut acc = 0f64;
            for (i, &v) in self.probs.iter().enumerate() {
                acc += v as f64;
                if acc > target {
                    return i as u32;
                }
            }
            return argmax(logits);
        }
        // Sort only as many of the largest probabilities as the nucleus needs.
        let n = self.probs.len();
        self.idx.clear();
        self.idx.extend(0..n as u32);
        let probs = &self.probs;
        let limit = p.top_p as f64 * z;
        let mut take = 64.min(n);
        loop {
            if take < n {
                self.idx.select_nth_unstable_by(take - 1, |&a, &b| probs[b as usize].total_cmp(&probs[a as usize]).then(a.cmp(&b)));
            }
            self.idx[..take].sort_unstable_by(|&a, &b| probs[b as usize].total_cmp(&probs[a as usize]).then(a.cmp(&b)));
            // nucleus = longest prefix whose *preceding* mass is <= top_p
            let mut before = 0f64;
            let mut kept = 0usize;
            let mut mass = 0f64;
            let mut closed = false;
            for &i in &self.idx[..take] {
                if before > limit {
                    closed = true;
                    break;
                }
                let v = probs[i as usize] as f64;
                kept += 1;
                mass += v;
                before += v;
            }
            if closed || take == n {
                let target = u * mass;
                let mut acc = 0f64;
                for &i in &self.idx[..kept] {
                    acc += probs[i as usize] as f64;
                    if acc > target {
                        return i;
                    }
                }
                return self.idx[kept.saturating_sub(1)];
            }
            take = (take * 4).min(n);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn greedy_and_determinism() {
        let logits: Vec<f32> = (0..100).map(|i| ((i * 37) % 100) as f32 * 0.1).collect();
        let mut s = Sampler::default();
        assert_eq!(s.sample(&logits, SampleParams { temperature: 0.0, top_p: 0.9 }, &mut Rng::new(1)), argmax(&logits));
        let p = SampleParams { temperature: 0.8, top_p: 0.9 };
        let a: Vec<u32> = { let mut r = Rng::new(7); (0..50).map(|_| s.sample(&logits, p, &mut r)).collect() };
        let b: Vec<u32> = { let mut r = Rng::new(7); (0..50).map(|_| s.sample(&logits, p, &mut r)).collect() };
        assert_eq!(a, b);
    }

    #[test]
    fn nucleus_excludes_the_tail() {
        // p = [0.5, 0.3, 0.15, 0.05]; top_p 0.7 keeps tokens whose preceding mass <= 0.7: {0, 1}
        let logits: Vec<f32> = [0.5f32, 0.3, 0.15, 0.05].iter().map(|p| p.ln()).collect();
        let mut s = Sampler::default();
        let mut r = Rng::new(3);
        let p = SampleParams { temperature: 1.0, top_p: 0.7 };
        for _ in 0..500 {
            assert!(s.sample(&logits, p, &mut r) < 2);
        }
    }

    #[test]
    fn stat_matches_closed_form() {
        let logits = vec![0f32; 8];
        let mut s = Sampler::default();
        let st = s.stat(&logits, 3);
        assert!((st.logprob - (1f32 / 8.0).ln()).abs() < 1e-6);
        assert!((st.entropy - 8f32.ln()).abs() < 1e-6);
    }
}
