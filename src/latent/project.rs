//! PCA of a stored site from its covariance, with a cyclic Jacobi eigensolver written here
//! (no linear-algebra dependency; the real models have `d = 320`).

use super::{seeded_sample, token_class, Store, TOKEN_CLASSES};
use anyhow::{bail, Result};
use serde::{Deserialize, Serialize};
use std::sync::atomic::{AtomicBool, Ordering};

pub const PCA_SCHEMA: &str = "lain-eval/latent-pca/v1";

/// Eigen-decomposition of a symmetric `n x n` matrix (row-major) by cyclic Jacobi
/// rotations. Returns the eigenvalues in descending order and the matching unit
/// eigenvectors as rows; each vector's sign makes its largest-magnitude entry positive.
/// `None` when cancelled.
pub fn jacobi_eigh(a: &[f64], n: usize, cancel: &AtomicBool) -> Option<(Vec<f64>, Vec<Vec<f64>>)> {
    assert_eq!(a.len(), n * n, "matrix is not n x n");
    let mut a = a.to_vec();
    // V accumulates the rotations: columns are eigenvectors
    let mut v = vec![0f64; n * n];
    for i in 0..n {
        v[i * n + i] = 1.0;
    }
    let total: f64 = a.iter().map(|x| x * x).sum();
    let tiny = total * 1e-30;
    for _sweep in 0..100 {
        let mut off = 0f64;
        for i in 0..n {
            for j in i + 1..n {
                off += a[i * n + j] * a[i * n + j];
            }
        }
        if off <= tiny {
            break;
        }
        if cancel.load(Ordering::Relaxed) {
            return None;
        }
        for p in 0..n {
            for q in p + 1..n {
                let apq = a[p * n + q];
                if apq == 0.0 {
                    continue;
                }
                let (app, aqq) = (a[p * n + p], a[q * n + q]);
                // skip rotations that cannot change the diagonal in f64
                if apq.abs() < 1e-300 || apq.abs() <= f64::EPSILON * 1e-3 * (app.abs() + aqq.abs()) {
                    a[p * n + q] = 0.0;
                    a[q * n + p] = 0.0;
                    continue;
                }
                let theta = (aqq - app) / (2.0 * apq);
                let t = theta.signum() / (theta.abs() + (theta * theta + 1.0).sqrt());
                let t = if theta == 0.0 { 1.0 } else { t };
                let c = 1.0 / (t * t + 1.0).sqrt();
                let s = t * c;
                // A <- J^T A J on rows / columns p and q
                for k in 0..n {
                    let (akp, akq) = (a[k * n + p], a[k * n + q]);
                    a[k * n + p] = c * akp - s * akq;
                    a[k * n + q] = s * akp + c * akq;
                }
                for k in 0..n {
                    let (apk, aqk) = (a[p * n + k], a[q * n + k]);
                    a[p * n + k] = c * apk - s * aqk;
                    a[q * n + k] = s * apk + c * aqk;
                }
                a[p * n + q] = 0.0;
                a[q * n + p] = 0.0;
                for k in 0..n {
                    let (vkp, vkq) = (v[k * n + p], v[k * n + q]);
                    v[k * n + p] = c * vkp - s * vkq;
                    v[k * n + q] = s * vkp + c * vkq;
                }
            }
        }
    }
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&i, &j| a[j * n + j].total_cmp(&a[i * n + i]).then(i.cmp(&j)));
    let values: Vec<f64> = order.iter().map(|&i| a[i * n + i]).collect();
    let vectors: Vec<Vec<f64>> = order
        .iter()
        .map(|&col| {
            let mut e: Vec<f64> = (0..n).map(|k| v[k * n + col]).collect();
            let big = e.iter().cloned().fold(0f64, |m, x| if x.abs() > m.abs() { x } else { m });
            if big < 0.0 {
                for x in &mut e {
                    *x = -*x;
                }
            }
            e
        })
        .collect();
    Some((values, vectors))
}

fn d_components() -> usize {
    8
}
fn d_points() -> usize {
    2000
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ProjectSpec {
    pub site: String,
    /// Principal components to return (the points use the first two).
    #[serde(default = "d_components")]
    pub components: usize,
    /// Rows to project, a seeded sample of the store.
    #[serde(default = "d_points")]
    pub points: usize,
    #[serde(default)]
    pub seed: u64,
}

impl ProjectSpec {
    pub fn new(site: &str) -> Self {
        Self { site: site.into(), components: d_components(), points: d_points(), seed: 0 }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Point {
    pub row: usize,
    pub x: f64,
    pub y: f64,
    #[serde(default)]
    pub z: f64,
    pub token: u32,
    pub class: String,
    pub doc: u32,
    pub pos: u32,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ProjectReport {
    pub schema: String,
    pub model_id: String,
    pub model_sha256: Option<String>,
    pub quant: String,
    pub exact: bool,
    pub site: String,
    pub dim: usize,
    pub rows: usize,
    /// Sum of the eigenvalues (trace of the covariance).
    pub total_variance: f64,
    /// Every eigenvalue, descending.
    pub eigenvalues: Vec<f64>,
    /// Share of the total variance of each returned component.
    pub explained: Vec<f64>,
    /// `[k][d]` unit vectors.
    pub components: Vec<Vec<f64>>,
    /// The sampled rows, centred on the store mean and projected on components 0 and 1.
    pub points: Vec<Point>,
}

/// PCA of one stored site. `Ok(None)` when cancelled.
pub fn run(store: &Store, spec: &ProjectSpec, cancel: &AtomicBool, progress: &mut dyn FnMut(usize, usize)) -> Result<Option<ProjectReport>> {
    let site = store.site(&spec.site)?.clone();
    if site.rows < 2 {
        bail!("site {} has {} rows; PCA needs at least two", site.site, site.rows);
    }
    let cov = store.covariance(&site.site)?;
    let d = site.dim;
    let Some((values, vectors)) = jacobi_eigh(&cov, d, cancel) else { return Ok(None) };
    let total: f64 = values.iter().sum();
    let k = spec.components.clamp(1, d);
    let stats = store.stats(&site.site)?;
    let index = store.index()?;
    let sample = seeded_sample(site.rows, spec.points, spec.seed);
    let mut reader = store.rows(&site.site)?;
    let mut buf = vec![0f32; d];
    let mut points = Vec::with_capacity(sample.len());
    let second = if k > 1 { 1 } else { 0 };
    let third = if k > 2 { 2 } else { 0 };
    for (n, &r) in sample.iter().enumerate() {
        if cancel.load(Ordering::Relaxed) {
            return Ok(None);
        }
        if reader.position() != r {
            reader.seek(r)?;
        }
        reader.read_into(&mut buf)?;
        let proj = |c: &[f64]| buf.iter().zip(&stats.mean).zip(c).map(|((x, m), c)| (*x as f64 - m) * c).sum::<f64>();
        let ix = index[r];
        points.push(Point {
            row: r,
            x: proj(&vectors[0]),
            y: if k > 1 { proj(&vectors[second]) } else { 0.0 },
            z: if k > 2 { proj(&vectors[third]) } else { 0.0 },
            token: ix.token,
            class: TOKEN_CLASSES[token_class(ix.token)].to_string(),
            doc: ix.doc,
            pos: ix.pos,
        });
        if n % 256 == 255 {
            progress(n + 1, sample.len());
        }
    }
    progress(sample.len(), sample.len());
    Ok(Some(ProjectReport {
        schema: PCA_SCHEMA.into(),
        model_id: store.meta.model_id.clone(),
        model_sha256: store.meta.model_sha256.clone(),
        quant: store.meta.quant_label.clone(),
        exact: store.meta.exact,
        site: site.site.clone(),
        dim: d,
        rows: site.rows,
        total_variance: total,
        explained: values[..k].iter().map(|v| if total > 0.0 { v / total } else { 0.0 }).collect(),
        eigenvalues: values,
        components: vectors[..k].to_vec(),
        points,
    }))
}
