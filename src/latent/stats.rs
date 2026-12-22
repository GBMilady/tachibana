//! Geometry statistics of a capture store.

use super::project::jacobi_eigh;
use super::{dot64, norm64, parse_site, seeded_sample, Histogram, Store, TOKEN_CLASSES};
use crate::model::{AnySite, Site};
use anyhow::Result;
use serde::{Deserialize, Serialize};
use std::sync::atomic::{AtomicBool, Ordering};

pub const STATS_SCHEMA: &str = "lain-eval/latent-stats/v1";

fn d_sample() -> usize {
    512
}
fn d_rel() -> f64 {
    1e-4
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct StatsSpec {
    /// Sites to report; empty = every site in the store.
    #[serde(default)]
    pub sites: Vec<String>,
    /// Rows sampled for the mean pairwise cosine.
    #[serde(default = "d_sample")]
    pub cosine_sample: usize,
    #[serde(default)]
    pub seed: u64,
    /// A dimension is near-constant when its variance is below this fraction of the
    /// median variance.
    #[serde(default = "d_rel")]
    pub near_constant_rel: f64,
}

impl Default for StatsSpec {
    fn default() -> Self {
        Self { sites: Vec::new(), cosine_sample: d_sample(), seed: 0, near_constant_rel: d_rel() }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ClassRow {
    pub class: String,
    pub rows: usize,
    pub norm_mean: f64,
    /// Cosine between the class mean and the mean of every row.
    pub cosine_to_mean: Option<f64>,
    /// Norm of (class mean - overall mean).
    pub offset_norm: Option<f64>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SiteReport {
    pub site: String,
    pub dim: usize,
    pub rows: usize,
    pub norm_mean: f64,
    pub norm_min: f64,
    pub norm_max: f64,
    pub norm_hist: Histogram,
    /// Norm of the mean vector: how far the cloud sits from the origin.
    pub mean_norm: f64,
    pub total_variance: f64,
    /// `(sum of eigenvalues)^2 / sum of squares`: the effective number of dimensions.
    pub participation_ratio: Option<f64>,
    /// Analytical matched-`(N, d)` isotropic Gaussian Marchenko–Pastur null participation ratio
    /// `d / (1 + (d + 1) / N)`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mp_null_pr: Option<f64>,
    /// Spectral concentration relative to matched Marchenko–Pastur null (`mp_null_pr / participation_ratio`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pr_tightness_vs_null: Option<f64>,
    /// Sun et al. massive-activation ratio: `max_i Var(x_i) / median_i Var(x_i)`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_over_median_coord_var: Option<f64>,
    /// Participation ratio after removing top-`min(16, d/4)` highest-variance outlier channels.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub drop16_outlier_pr: Option<f64>,
    /// Participation ratio of the unit-variance correlation matrix `R_ij = C_ij / sqrt(C_ii C_jj)`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub zscore_corr_pr: Option<f64>,
    /// Between-class vs within-class Fisher SNR across token classes (diagnoses Neural Collapse erasure).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub class_fisher_snr: Option<f64>,
    /// Spectral shell diagnosis (`functional_thin_shell`, `trivial_zero_erasure`, `signal_collapse`, or `isotropic_or_unclassified`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub shell_status: Option<String>,
    /// Share of the variance on the first principal axis.
    pub top_eigenvalue_share: Option<f64>,
    pub top_eigenvalues: Vec<f64>,
    /// Mean cosine between pairs of sampled rows (anisotropy; 0 for an isotropic cloud).
    pub mean_pairwise_cosine: Option<f64>,
    pub cosine_pairs: usize,
    /// Dimensions whose variance is exactly zero.
    pub dead_dims: Vec<usize>,
    /// Dimensions with a variance below `near_constant_rel` x the median (dead ones excluded).
    pub near_constant_dims: Vec<usize>,
    pub classes: Vec<ClassRow>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct NormStep {
    pub site: String,
    pub norm_mean: f64,
    /// Ratio to the previous residual-stream site in the store.
    pub growth: Option<f64>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct StatsReport {
    pub schema: String,
    pub model_id: String,
    pub model_sha256: Option<String>,
    pub quant: String,
    pub exact: bool,
    pub rows: usize,
    pub sites: Vec<SiteReport>,
    /// Mean row norm along the residual stream (`embed`, `resid_post.0`, …), for the stream
    /// sites the store holds, in layer order.
    pub norm_growth: Vec<NormStep>,
}

fn stream_order(site: AnySite) -> Option<usize> {
    match site {
        AnySite::Base(Site::Embed) => Some(0),
        AnySite::Base(Site::ResidPost(l)) => Some(l + 1),
        _ => None,
    }
}

/// Statistics of the chosen sites. `Ok(None)` when cancelled.
pub fn run(store: &Store, spec: &StatsSpec, cancel: &AtomicBool, progress: &mut dyn FnMut(usize, usize)) -> Result<Option<StatsReport>> {
    let names: Vec<String> = if spec.sites.is_empty() { store.meta.sites.iter().map(|s| s.site.clone()).collect() } else { spec.sites.iter().map(|s| store.site(s).map(|m| m.site.clone())).collect::<Result<_>>()? };
    let mut sites = Vec::with_capacity(names.len());
    for (n, name) in names.iter().enumerate() {
        if cancel.load(Ordering::Relaxed) {
            return Ok(None);
        }
        let meta = store.site(name)?.clone();
        let st = store.stats(name)?;
        let d = meta.dim;
        let total_variance: f64 = st.variance.iter().sum();
        let (mut pr, mut share, mut top) = (None, None, Vec::new());
        let mut drop16_outlier_pr: Option<f64> = None;
        let mut zscore_corr_pr: Option<f64> = None;
        if meta.covariance.is_some() && meta.rows >= 2 {
            let cov = store.covariance(name)?;
            // sum of squared eigenvalues = squared Frobenius norm, no decomposition needed
            let frob: f64 = cov.iter().map(|x| x * x).sum();
            let trace: f64 = (0..d).map(|i| cov[i * d + i]).sum();
            if frob > 0.0 {
                pr = Some(trace * trace / frob);
            }
            // Sun et al. massive-activation guard: PR after dropping top-k variance channels
            // plus scale-invariant correlation-matrix PR.
            let drop_k = 16usize.min(d / 4);
            if d > drop_k + 1 {
                let mut order: Vec<usize> = (0..d).collect();
                order.sort_by(|&a, &b| cov[b * d + b].total_cmp(&cov[a * d + a]));
                let mut dropped = vec![false; d];
                for &idx in order.iter().take(drop_k) {
                    dropped[idx] = true;
                }
                let (mut sub_tr, mut sub_frob) = (0.0f64, 0.0f64);
                for i in 0..d {
                    if dropped[i] {
                        continue;
                    }
                    sub_tr += cov[i * d + i];
                    for j in 0..d {
                        if dropped[j] {
                            continue;
                        }
                        let v = cov[i * d + j];
                        sub_frob += v * v;
                    }
                }
                if sub_frob > 0.0 {
                    drop16_outlier_pr = Some(sub_tr * sub_tr / sub_frob);
                }
            }
            let stds: Vec<f64> = (0..d).map(|i| cov[i * d + i].max(0.0).sqrt()).collect();
            let active_dims: Vec<usize> = (0..d).filter(|&i| stds[i] > 1e-12).collect();
            if active_dims.len() >= 2 {
                let corr_tr = active_dims.len() as f64;
                let mut corr_frob = 0.0f64;
                for &i in &active_dims {
                    for &j in &active_dims {
                        let r = cov[i * d + j] / (stds[i] * stds[j]);
                        corr_frob += r * r;
                    }
                }
                if corr_frob > 0.0 {
                    zscore_corr_pr = Some(corr_tr * corr_tr / corr_frob);
                }
            }
            let Some((values, _)) = jacobi_eigh(&cov, d, cancel) else { return Ok(None) };
            if trace > 0.0 {
                share = Some(values[0] / trace);
            }
            top = values.iter().take(8).cloned().collect();
        }
        let mp_null_pr = if meta.rows >= 2 && d > 0 {
            Some((d as f64) / (1.0 + ((d + 1) as f64) / (meta.rows as f64)))
        } else {
            None
        };
        let pr_tightness_vs_null = match (mp_null_pr, pr) {
            (Some(null_pr), Some(real_pr)) if real_pr > 0.0 => Some(null_pr / real_pr),
            _ => None,
        };
        // anisotropy on a seeded sample of rows
        let sample = seeded_sample(meta.rows, spec.cosine_sample, spec.seed);
        let mut rows: Vec<Vec<f32>> = Vec::with_capacity(sample.len());
        let mut reader = store.rows(name)?;
        for &r in &sample {
            if reader.position() != r {
                reader.seek(r)?;
            }
            let mut v = vec![0f32; d];
            reader.read_into(&mut v)?;
            rows.push(v);
        }
        let norms: Vec<f64> = rows.iter().map(|r| norm64(r)).collect();
        let (mut cos_sum, mut pairs) = (0f64, 0usize);
        for i in 0..rows.len() {
            if cancel.load(Ordering::Relaxed) {
                return Ok(None);
            }
            for j in i + 1..rows.len() {
                if norms[i] > 0.0 && norms[j] > 0.0 {
                    cos_sum += dot64(&rows[i], &rows[j]) / (norms[i] * norms[j]);
                    pairs += 1;
                }
            }
        }
        let mut sorted = st.variance.clone();
        sorted.sort_by(|a, b| a.total_cmp(b));
        let median = if sorted.is_empty() { 0.0 } else { sorted[sorted.len() / 2] };
        let max_var = sorted.last().copied().unwrap_or(0.0);
        let max_over_median_coord_var = if median > 1e-18 {
            Some(max_var / median)
        } else {
            None
        };
        let dead: Vec<usize> = (0..d).filter(|&i| st.variance[i] == 0.0).collect();
        let near: Vec<usize> = (0..d).filter(|&i| st.variance[i] > 0.0 && st.variance[i] < spec.near_constant_rel * median).collect();
        let mean_norm = st.mean.iter().map(|x| x * x).sum::<f64>().sqrt();
        let classes: Vec<ClassRow> = st
            .classes
            .iter()
            .map(|c| {
                let (mut cosine, mut offset) = (None, None);
                if !c.mean.is_empty() {
                    let cn = c.mean.iter().map(|x| x * x).sum::<f64>().sqrt();
                    let dot: f64 = c.mean.iter().zip(&st.mean).map(|(a, b)| a * b).sum();
                    if cn > 0.0 && mean_norm > 0.0 {
                        cosine = Some(dot / (cn * mean_norm));
                    }
                    offset = Some(c.mean.iter().zip(&st.mean).map(|(a, b)| (a - b) * (a - b)).sum::<f64>().sqrt());
                }
                ClassRow { class: c.class.clone(), rows: c.rows, norm_mean: c.norm_mean, cosine_to_mean: cosine, offset_norm: offset }
            })
            .collect();
        // Between-class variance `sum_c (n_c / N) * ||mu_c - mu||^2` vs within-class variance `total_variance - var_between`.
        let class_fisher_snr = if meta.rows > 0 && total_variance > 0.0 {
            let mut active_classes = 0usize;
            let mut var_between = 0.0f64;
            for c in &classes {
                if c.rows > 0 {
                    if let Some(off) = c.offset_norm {
                        active_classes += 1;
                        var_between += (c.rows as f64 / meta.rows as f64) * off * off;
                    }
                }
            }
            if active_classes >= 2 {
                let var_within = (total_variance - var_between).max(1e-12);
                Some(var_between / var_within)
            } else {
                None
            }
        } else {
            None
        };
        let shell_status = if st.norm_mean < 1e-2 {
            "trivial_zero_erasure"
        } else if class_fisher_snr.map(|snr| snr < 0.05).unwrap_or(false) {
            "signal_collapse"
        } else if pr_tightness_vs_null.map(|t| t > 1.25).unwrap_or(false) {
            "functional_thin_shell"
        } else {
            "isotropic_or_unclassified"
        }
        .to_string();
        debug_assert_eq!(st.classes.len(), TOKEN_CLASSES.len());
        sites.push(SiteReport {
            site: name.clone(),
            dim: d,
            rows: meta.rows,
            norm_mean: st.norm_mean,
            norm_min: st.norm_min,
            norm_max: st.norm_max,
            norm_hist: st.norm_hist.clone(),
            mean_norm,
            total_variance,
            participation_ratio: pr,
            mp_null_pr,
            pr_tightness_vs_null,
            max_over_median_coord_var,
            drop16_outlier_pr,
            zscore_corr_pr,
            class_fisher_snr,
            shell_status: Some(shell_status),
            top_eigenvalue_share: share,
            top_eigenvalues: top,
            mean_pairwise_cosine: (pairs > 0).then(|| cos_sum / pairs as f64),
            cosine_pairs: pairs,
            dead_dims: dead,
            near_constant_dims: near,
            classes,
        });
        progress(n + 1, names.len());
    }
    let mut stream: Vec<(usize, &SiteReport)> = sites.iter().filter_map(|s| parse_site(&s.site).and_then(stream_order).map(|o| (o, s))).collect();
    stream.sort_by_key(|(o, _)| *o);
    let mut norm_growth = Vec::new();
    let mut prev: Option<f64> = None;
    for (_, s) in stream {
        norm_growth.push(NormStep { site: s.site.clone(), norm_mean: s.norm_mean, growth: prev.filter(|p| *p > 0.0).map(|p| s.norm_mean / p) });
        prev = Some(s.norm_mean);
    }
    Ok(Some(StatsReport {
        schema: STATS_SCHEMA.into(),
        model_id: store.meta.model_id.clone(),
        model_sha256: store.meta.model_sha256.clone(),
        quant: store.meta.quant_label.clone(),
        exact: store.meta.exact,
        rows: store.meta.rows,
        sites,
        norm_growth,
    }))
}
