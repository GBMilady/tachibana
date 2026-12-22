//! Full-dimension pairwise residual divergence (`trace_diverge`, `tachibana/trace-diverge/v1`).
//!
//! Replaces misleading cross-report 3D PCA coordinate subtraction with exact full-width
//! residual comparison (`l2`, `rel_l2`, angular `d = 1 - cosine`), optional background-excess
//! `x` & `x_percentile` over `>= 10` reference pairs, full-vocab `KL(A || B)`, and explicit
//! `different_context` tagging after `token_paths_diverged_at`.

use super::{capture_run, check_tokens, check_top_k, invalid, log_softmax, site_name, Common, Header, Progress, TraceError};
use crate::model::{Model, Site};
use serde::{Deserialize, Serialize};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

pub const SCHEMA: &str = "tachibana/trace-diverge/v1";
/// Minimum number of reference prompt pairs required before background-excess `x` is reported.
pub const MIN_REFERENCE_PAIRS: usize = 10;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AlignMode {
    Position,
    Last,
}

impl Default for AlignMode {
    fn default() -> Self {
        Self::Position
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DivergeSpec {
    pub a: Vec<u32>,
    pub b: Vec<u32>,
    /// Optional background reference token pairs `[(ref_a, ref_b), ...]` for excess `x`.
    /// When fewer than `MIN_REFERENCE_PAIRS` (10) pairs are supplied, `x` and `x_percentile` stay `null`.
    #[serde(default)]
    pub references: Vec<(Vec<u32>, Vec<u32>)>,
    /// Optional explicit residual site names (`embed`, `resid_post.L`, `resid_mid.L`); defaults to `embed` + all `resid_post.L`.
    #[serde(default)]
    pub sites: Option<Vec<String>>,
    #[serde(default)]
    pub align: AlignMode,
    #[serde(flatten)]
    pub common: Common,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DivergeRow {
    pub site: String,
    pub position_a: usize,
    pub position_b: usize,
    pub different_context: bool,
    pub norm_a: f64,
    pub norm_b: f64,
    pub l2: f64,
    pub rel_l2: f64,
    /// Scale- and orthogonal-rotation-invariant angular distance `1 - cos(h_a, h_b)` in `[0, 2]`.
    pub d: f64,
    /// Background-excess angular divergence `d - mean(d_ref)` (`None` if `< 10` reference pairs).
    pub x: Option<f64>,
    /// Empirical percentile of `d` against reference pairs in `[0, 1]` (`None` if `< 10` reference pairs).
    pub x_percentile: Option<f64>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DivergeReport {
    #[serde(flatten)]
    pub header: Header,
    pub align: AlignMode,
    pub n_reference_pairs: usize,
    pub token_paths_diverged_at: Option<usize>,
    /// Full-vocabulary `KL(P_a || P_b)` in nats at the final aligned position.
    pub full_vocab_kl: f64,
    pub rows: Vec<DivergeRow>,
}

fn default_sites(model: &Model) -> Vec<Site> {
    let mut s = Vec::with_capacity(model.cfg.n_layers + 1);
    s.push(Site::Embed);
    for l in 0..model.cfg.n_layers {
        s.push(Site::ResidPost(l));
    }
    s
}

fn resolve_sites(model: &Model, requested: Option<&[String]>) -> Result<Vec<Site>, TraceError> {
    let Some(list) = requested else {
        return Ok(default_sites(model));
    };
    if list.is_empty() {
        return Ok(default_sites(model));
    }
    let mut out = Vec::with_capacity(list.len());
    for raw in list {
        let Some(any) = crate::trace::parse_site(raw) else {
            return invalid(format!("trace_diverge: unknown site {raw:?}"));
        };
        match any {
            crate::model::AnySite::Base(site) => {
                let is_resid = matches!(
                    site,
                    Site::Embed
                        | Site::ResidPre(_)
                        | Site::AttnOut(_)
                        | Site::ResidMid(_)
                        | Site::FfnOut(_)
                        | Site::ResidPost(_)
                        | Site::FinalNorm
                );
                if !is_resid {
                    return invalid(format!("trace_diverge: site {raw:?} is not a residual-width site"));
                }
                if let Site::ResidPre(l)
                | Site::AttnOut(l)
                | Site::ResidMid(l)
                | Site::FfnOut(l)
                | Site::ResidPost(l) = site
                {
                    if l >= model.cfg.n_layers {
                        return invalid(format!(
                            "trace_diverge: site {raw:?} layer {l} >= n_layers ({})",
                            model.cfg.n_layers
                        ));
                    }
                }
                out.push(site);
            }
            _ => return invalid(format!("trace_diverge: extended site {raw:?} not supported")),
        }
    }
    Ok(out)
}

/// Exact full-dimension distance metrics between two equal-length vectors in `f64`.
pub fn pair_vector_metrics(a: &[f32], b: &[f32]) -> (f64, f64, f64, f64, f64) {
    let (mut na2, mut nb2, mut d2, mut dot) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);
    for (&x, &y) in a.iter().zip(b) {
        let xf = x as f64;
        let yf = y as f64;
        let diff = yf - xf;
        na2 += xf * xf;
        nb2 += yf * yf;
        d2 += diff * diff;
        dot += xf * yf;
    }
    let norm_a = na2.sqrt();
    let norm_b = nb2.sqrt();
    let l2 = d2.sqrt();
    let denom = norm_a.max(norm_b).max(1e-12);
    let rel_l2 = if l2 == 0.0 { 0.0 } else { l2 / denom };
    let d = if l2 == 0.0 {
        0.0
    } else if norm_a > 0.0 && norm_b > 0.0 {
        (1.0 - (dot / (norm_a * norm_b)).clamp(-1.0, 1.0)).max(0.0)
    } else {
        1.0
    };
    (norm_a, norm_b, l2, rel_l2, d)
}

fn full_vocab_kl_nats(logits_a: &[f32], logits_b: &[f32]) -> f64 {
    let la = log_softmax(logits_a);
    let lb = log_softmax(logits_b);
    let mut kl = 0.0f64;
    for (&a, &b) in la.iter().zip(&lb) {
        let pa = (a as f64).exp();
        if pa > 0.0 {
            kl += pa * ((a as f64) - (b as f64));
        }
    }
    kl.max(0.0)
}

pub fn run(
    model: &Arc<Model>,
    spec: &DivergeSpec,
    cancel: &AtomicBool,
    progress: &mut dyn FnMut(Progress),
) -> Result<DivergeReport, TraceError> {
    check_tokens(model, &spec.a, "trace_diverge(a)")?;
    check_tokens(model, &spec.b, "trace_diverge(b)")?;
    check_top_k(model, spec.common.top_k)?;
    let sites = resolve_sites(model, spec.sites.as_deref())?;
    let plan = spec.common.quant;

    let mut total_steps = spec.a.len() + spec.b.len();
    for (ra, rb) in &spec.references {
        check_tokens(model, ra, "trace_diverge(ref_a)")?;
        check_tokens(model, rb, "trace_diverge(ref_b)")?;
        total_steps += ra.len() + rb.len();
    }

    let mut done = 0usize;
    let mut bump = |label: &str| {
        done += 1;
        progress(Progress {
            done,
            total: total_steps,
            label: label.to_string(),
        });
    };

    let (traces_a, logits_a) = {
        let mut s = super::session(model, plan, spec.common.top_k, spec.a.len());
        s.set_probe(Some(crate::model::Probe::capture(sites.clone())));
        let mut out = Vec::with_capacity(spec.a.len());
        for &tok in &spec.a {
            if cancel.load(Ordering::Relaxed) {
                return Err(TraceError::Cancelled);
            }
            s.step(tok);
            out.push(s.take_trace());
            bump("run A");
        }
        (out, s.logits().to_vec())
    };
    let (traces_b, logits_b) = {
        let mut s = super::session(model, plan, spec.common.top_k, spec.b.len());
        s.set_probe(Some(crate::model::Probe::capture(sites.clone())));
        let mut out = Vec::with_capacity(spec.b.len());
        for &tok in &spec.b {
            if cancel.load(Ordering::Relaxed) {
                return Err(TraceError::Cancelled);
            }
            s.step(tok);
            out.push(s.take_trace());
            bump("run B");
        }
        (out, s.logits().to_vec())
    };

    // Collect per-site background `d` values at the last position of each reference pair.
    let mut ref_d_by_site: Vec<Vec<f64>> = vec![Vec::with_capacity(spec.references.len()); sites.len()];
    for (ra, rb) in &spec.references {
        let ta = capture_run(model, plan, spec.common.top_k, ra, sites.clone(), cancel, &mut |_| bump("ref A"))?;
        let tb = capture_run(model, plan, spec.common.top_k, rb, sites.clone(), cancel, &mut |_| bump("ref B"))?;
        let last_a = ta.last().unwrap();
        let last_b = tb.last().unwrap();
        for (si, &site) in sites.iter().enumerate() {
            if let (Some(va), Some(vb)) = (last_a.get(site), last_b.get(site)) {
                let (_, _, _, _, d) = pair_vector_metrics(va, vb);
                ref_d_by_site[si].push(d);
            }
        }
    }

    let min_len = spec.a.len().min(spec.b.len());
    let token_paths_diverged_at = (0..min_len)
        .find(|&i| spec.a[i] != spec.b[i])
        .or_else(|| (spec.a.len() != spec.b.len()).then_some(min_len));

    let pairs: Vec<(usize, usize)> = match spec.align {
        AlignMode::Position => (0..min_len).map(|i| (i, i)).collect(),
        AlignMode::Last => vec![(spec.a.len() - 1, spec.b.len() - 1)],
    };

    let n_ref = spec.references.len();
    let mut rows = Vec::with_capacity(sites.len() * pairs.len());
    for (si, &site) in sites.iter().enumerate() {
        let sname = site_name(site);
        let ref_ds = &ref_d_by_site[si];
        let ref_mean = if ref_ds.len() >= MIN_REFERENCE_PAIRS {
            Some(ref_ds.iter().sum::<f64>() / (ref_ds.len() as f64))
        } else {
            None
        };
        for &(pa, pb) in &pairs {
            let va = traces_a[pa]
                .get(site)
                .ok_or_else(|| TraceError::Invalid(format!("missing capture for {sname} at pos {pa}")))?;
            let vb = traces_b[pb]
                .get(site)
                .ok_or_else(|| TraceError::Invalid(format!("missing capture for {sname} at pos {pb}")))?;
            let (norm_a, norm_b, l2, rel_l2, d) = pair_vector_metrics(va, vb);
            let different_context = match (spec.align, token_paths_diverged_at) {
                (AlignMode::Position, Some(at)) => pa >= at,
                (AlignMode::Last, Some(_)) => true,
                _ => false,
            };
            let (x, x_percentile) = if let Some(mu) = ref_mean {
                let le = ref_ds.iter().filter(|&&rd| rd <= d).count();
                (Some(d - mu), Some(le as f64 / ref_ds.len() as f64))
            } else {
                (None, None)
            };
            rows.push(DivergeRow {
                site: sname.clone(),
                position_a: pa,
                position_b: pb,
                different_context,
                norm_a,
                norm_b,
                l2,
                rel_l2,
                d,
                x,
                x_percentile,
            });
        }
    }

    let full_vocab_kl = full_vocab_kl_nats(&logits_a, &logits_b);
    Ok(DivergeReport {
        header: Header::new(SCHEMA, model, plan, spec.common.top_k, &sites),
        align: spec.align,
        n_reference_pairs: n_ref,
        token_paths_diverged_at,
        full_vocab_kl,
        rows,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn identical_vectors_give_exact_zero_and_orthogonal_rotation_preserves_metrics() {
        let a = vec![1.0f32, 2.0, -3.0, 0.5];
        let b = vec![-0.5f32, 2.5, -1.0, 1.5];
        let (_, _, l2_0, rel_0, d_0) = pair_vector_metrics(&a, &a);
        assert_eq!(l2_0, 0.0);
        assert_eq!(rel_0, 0.0);
        assert_eq!(d_0, 0.0);

        let (na1, nb1, l2_1, rel_1, d_1) = pair_vector_metrics(&a, &b);
        // Apply an exact 2x2 Givens rotation in planes (0,1) and (2,3).
        let (c, s) = (0.6f32, 0.8f32);
        let rot = |v: &[f32]| -> Vec<f32> {
            vec![
                c * v[0] - s * v[1],
                s * v[0] + c * v[1],
                c * v[2] - s * v[3],
                s * v[2] + c * v[3],
            ]
        };
        let (na2, nb2, l2_2, rel_2, d_2) = pair_vector_metrics(&rot(&a), &rot(&b));
        assert!((na1 - na2).abs() < 1e-6);
        assert!((nb1 - nb2).abs() < 1e-6);
        assert!((l2_1 - l2_2).abs() < 1e-6);
        assert!((rel_1 - rel_2).abs() < 1e-6);
        assert!((d_1 - d_2).abs() < 1e-6);
    }
}
