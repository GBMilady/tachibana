//! Persistent multi-kind vector bookmarks, norm-preserving quantization, content-addressed
//! blob overflow, compact 6-byte activation hit traces, and latent analytics.
//!
//! # Storage Layout
//!
//! Under `<root>/.tachibana/bookmarks/` (or a custom directory passed to [`BookmarkStore::open_at`]):
//! - `store.json` — atomically written JSON state (`schema = "tachibana/bookmarks/v1"`).
//! - `store.lock` — stable lockfile serialized across threads (per-canonical-path `Mutex`)
//!   and processes (`flock(LOCK_EX)` with `EINTR` retry).
//! - `blobs/<sha256>.bin` — content-addressed binary blobs for payloads exceeding
//!   [`INLINE_BUDGET_BYTES`] (64 KiB) and optional retained raw activations, verified against
//!   their SHA-256 digest on every read.

use super::project::jacobi_eigh;
use crate::hash::sha256_hex;
pub use crate::tensor::{bf16_to_f32, f16_to_f32};
use anyhow::{anyhow, bail, Context, Result};
use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::fs::{self, File, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

/// Schema identifier for the persisted bookmark store (`store.json`).
pub const SCHEMA_BOOKMARK_STORE: &str = "tachibana/bookmarks/v1";

/// Schema identifier for lossless portable bookmark bundles.
pub const SCHEMA_BOOKMARK_BUNDLE: &str = "tachibana/bookmarks-bundle/v1";

/// Maximum payload size stored inline in `store.json`; larger payloads spill to `blobs/`.
pub const INLINE_BUDGET_BYTES: usize = 64 * 1024;

/// Fixed binary size of a single hit record: `bookmark_id: u32 LE` + `score_f16: u16 LE`.
pub const HIT_RECORD_BYTES: usize = 6;

/// Maximum finite magnitude representable in IEEE-754 binary16.
const F16_MAX_FINITE: f32 = 65_504.0;

static TMP_FILE_COUNTER: AtomicU64 = AtomicU64::new(1);

// ============================================================================
// 1. Exact IEEE-754 F16 / BF16 Encoders (Round-to-Nearest-Even)
// ============================================================================

/// Converts `f32` to IEEE-754 binary16 (`f16`) with exact round-to-nearest-even,
/// including exact subnormal rounding at the `unbiased == -25` half-ULP boundary.
#[inline]
pub fn f32_to_f16(v: f32) -> u16 {
    let bits = v.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32;
    let frac = bits & 0x007F_FFFF;

    if exp == 255 {
        return if frac == 0 {
            sign | 0x7C00
        } else {
            sign | 0x7E00 | ((frac >> 13) as u16)
        };
    }

    let unbiased = exp - 127;
    if unbiased > 15 {
        return sign | 0x7C00;
    }
    if unbiased < -25 {
        return sign;
    }
    if unbiased < -14 {
        // Subnormal binary16: `unbiased` is in -25..=-15, so `shift` is in 1..=11
        // and `total_shift = shift + 13` is in 14..=24.
        let shift = (-14 - unbiased) as u32;
        let total_shift = shift + 13;
        let sig = frac | 0x0080_0000;
        let mant = sig >> total_shift;
        let mask = (1u32 << total_shift) - 1;
        let rem = sig & mask;
        let half = 1u32 << (total_shift - 1);
        let round = u32::from(rem > half || (rem == half && (mant & 1) != 0));
        return sign | ((mant + round) as u16);
    }

    let h_exp = ((unbiased + 15) as u16) << 10;
    let mant = (frac >> 13) as u16;
    let rem = frac & 0x1FFF;
    let round = u16::from(rem > 0x1000 || (rem == 0x1000 && (mant & 1) != 0));
    sign | (h_exp + mant + round)
}

/// Converts `f32` to `bfloat16` with exact round-to-nearest-even.
#[inline]
pub fn f32_to_bf16(v: f32) -> u16 {
    let bits = v.to_bits();
    let exp = (bits >> 23) & 0xFF;
    if exp == 255 {
        return if (bits & 0x007F_FFFF) == 0 {
            (bits >> 16) as u16
        } else {
            ((bits >> 16) as u16) | 0x0040
        };
    }
    let lsb = (bits >> 16) & 1;
    let rounding_bias = 0x7FFF + lsb;
    (bits.wrapping_add(rounding_bias) >> 16) as u16
}

// ============================================================================
// 2. Closed 5-Kind Representation Vocabulary & Norm-Preserving Quantization
// ============================================================================

/// Closed 5-kind representation vocabulary for stored latent artifacts.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BookmarkKind {
    /// Single direction or activation vector (`shape: [dim]`).
    #[default]
    Vector,
    /// Orthonormal basis rows spanning a rank-`r` subspace (`shape: [rank, dim]`).
    Subspace,
    /// Symmetric positive semi-definite Gram / covariance matrix (`shape: [dim, dim]`).
    GramMatrix,
    /// Sparse autoencoder (SAE) or dictionary feature direction (`shape: [dim]`).
    SparseFeature,
    /// Cluster or class centroid prototype (`shape: [dim]`).
    Prototype,
}

impl BookmarkKind {
    /// Returns `true` for 1D vector-shaped kinds (`Vector`, `SparseFeature`, `Prototype`).
    #[inline]
    pub const fn is_vector_like(self) -> bool {
        matches!(
            self,
            BookmarkKind::Vector | BookmarkKind::SparseFeature | BookmarkKind::Prototype
        )
    }
}

/// Element encoding used to persist a bookmark's payload bytes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BookmarkDtype {
    #[default]
    F32,
    F16,
    Bf16,
    I8,
    I4,
}

impl BookmarkDtype {
    /// Exact encoded byte length for `elem_count` scalar elements.
    pub fn encoded_bytes(self, elem_count: usize) -> Result<usize> {
        match self {
            BookmarkDtype::F32 => elem_count
                .checked_mul(4)
                .ok_or_else(|| anyhow!("f32 byte length overflow for {elem_count} elements")),
            BookmarkDtype::F16 | BookmarkDtype::Bf16 => elem_count
                .checked_mul(2)
                .ok_or_else(|| anyhow!("16-bit byte length overflow for {elem_count} elements")),
            BookmarkDtype::I8 => Ok(elem_count),
            BookmarkDtype::I4 => Ok(elem_count.div_ceil(2)),
        }
    }
}

/// Similarity / scoring metric used by neighbor search, similarity matrices, and hit traces.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SimilarityMetric {
    /// Scale-invariant similarity (vector cosine, Grassmannian projection, Gram Frobenius cosine).
    #[default]
    Cosine,
    /// Norm-preserving inner product / energy (signed dot product, `||Qx||_2`, `x^T G x`).
    Dot,
}

/// Output of norm-preserving quantization before inline/blob storage placement.
#[derive(Debug, Clone, PartialEq)]
pub struct EncodedTensor {
    pub dtype: BookmarkDtype,
    pub bytes: Vec<u8>,
    pub l2_norm: f32,
    pub quant_scale: f32,
}

/// Validates that all entries are finite and computes exact `f64` L2 norm.
fn validate_finite_and_norm(values: &[f32]) -> Result<f32> {
    let mut sum_sq = 0.0f64;
    for (idx, &v) in values.iter().enumerate() {
        if !v.is_finite() {
            bail!("non-finite value at index {idx}: {v}");
        }
        let d = v as f64;
        sum_sq += d * d;
    }
    let norm = sum_sq.sqrt();
    if !norm.is_finite() || norm > f32::MAX as f64 {
        bail!("tensor L2 norm overflow ({norm})");
    }
    Ok(norm as f32)
}

/// Quantizes `values` into `dtype` while preserving exact `l2_norm` and rejecting `NaN`/`Inf`.
///
/// - `F32`: stores exact little-endian `f32` bytes (`quant_scale = 1.0`) alongside exact `l2_norm`.
/// - `F16` / `Bf16`: normalizes by `l2_norm` first so arbitrarily large or small magnitudes never
///   overflow/underflow half precision, and restores exact magnitude via `dequant * l2_norm`.
/// - `I8`: unit-normalizes, scales symmetrically to `[-127, 127]` (`quant_scale = max_abs / 127`).
/// - `I4`: unit-normalizes, scales symmetrically to `[-7, 7]` (`quant_scale = max_abs / 7`), and
///   packs two signed 4-bit nibbles per byte (low nibble = even index, high nibble = odd index).
pub fn encode_values(values: &[f32], dtype: BookmarkDtype) -> Result<EncodedTensor> {
    let l2_norm = validate_finite_and_norm(values)?;
    let n = values.len();

    if dtype == BookmarkDtype::F32 {
        let mut bytes = Vec::with_capacity(dtype.encoded_bytes(n)?);
        for &v in values {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        return Ok(EncodedTensor {
            dtype,
            bytes,
            l2_norm,
            quant_scale: 1.0,
        });
    }

    if l2_norm == 0.0 {
        return Ok(EncodedTensor {
            dtype,
            bytes: vec![0u8; dtype.encoded_bytes(n)?],
            l2_norm: 0.0,
            quant_scale: 0.0,
        });
    }

    let inv_norm = 1.0f64 / (l2_norm as f64);
    match dtype {
        BookmarkDtype::F32 => unreachable!(),
        BookmarkDtype::F16 => {
            let mut bytes = Vec::with_capacity(dtype.encoded_bytes(n)?);
            for &v in values {
                let unit = ((v as f64) * inv_norm) as f32;
                bytes.extend_from_slice(&f32_to_f16(unit).to_le_bytes());
            }
            Ok(EncodedTensor {
                dtype,
                bytes,
                l2_norm,
                quant_scale: 1.0,
            })
        }
        BookmarkDtype::Bf16 => {
            let mut bytes = Vec::with_capacity(dtype.encoded_bytes(n)?);
            for &v in values {
                let unit = ((v as f64) * inv_norm) as f32;
                bytes.extend_from_slice(&f32_to_bf16(unit).to_le_bytes());
            }
            Ok(EncodedTensor {
                dtype,
                bytes,
                l2_norm,
                quant_scale: 1.0,
            })
        }
        BookmarkDtype::I8 => {
            let mut max_abs = 0.0f64;
            for &v in values {
                let u = ((v as f64) * inv_norm).abs();
                if u > max_abs {
                    max_abs = u;
                }
            }
            let quant_scale = (max_abs / 127.0) as f32;
            let mut bytes = Vec::with_capacity(n);
            if quant_scale == 0.0 {
                bytes.resize(n, 0);
            } else {
                let inv_scale = 127.0 / max_abs;
                for &v in values {
                    let u = (v as f64) * inv_norm;
                    let q = (u * inv_scale).round().clamp(-127.0, 127.0) as i8;
                    bytes.push(q as u8);
                }
            }
            Ok(EncodedTensor {
                dtype,
                bytes,
                l2_norm,
                quant_scale,
            })
        }
        BookmarkDtype::I4 => {
            let mut max_abs = 0.0f64;
            for &v in values {
                let u = ((v as f64) * inv_norm).abs();
                if u > max_abs {
                    max_abs = u;
                }
            }
            let quant_scale = (max_abs / 7.0) as f32;
            let byte_len = dtype.encoded_bytes(n)?;
            let mut bytes = vec![0u8; byte_len];
            if quant_scale > 0.0 {
                let inv_scale = 7.0 / max_abs;
                for (i, &v) in values.iter().enumerate() {
                    let u = (v as f64) * inv_norm;
                    let q = (u * inv_scale).round().clamp(-7.0, 7.0) as i8;
                    let nib = (q as u8) & 0x0F;
                    if i % 2 == 0 {
                        bytes[i / 2] |= nib;
                    } else {
                        bytes[i / 2] |= nib << 4;
                    }
                }
            }
            Ok(EncodedTensor {
                dtype,
                bytes,
                l2_norm,
                quant_scale,
            })
        }
    }
}

/// Decodes quantized payload bytes back to `f32`, restoring true magnitude via `l2_norm`.
pub fn decode_values(
    bytes: &[u8],
    dtype: BookmarkDtype,
    elem_count: usize,
    l2_norm: f32,
    quant_scale: f32,
) -> Result<Vec<f32>> {
    if !l2_norm.is_finite() || l2_norm < 0.0 {
        bail!("invalid stored l2_norm: {l2_norm}");
    }
    if !quant_scale.is_finite() || quant_scale < 0.0 {
        bail!("invalid stored quant_scale: {quant_scale}");
    }
    let expected = dtype.encoded_bytes(elem_count)?;
    if bytes.len() != expected {
        bail!(
            "payload byte length mismatch for {dtype:?} ({elem_count} elems): expected {expected}, got {}",
            bytes.len()
        );
    }

    let mut out = Vec::with_capacity(elem_count);
    match dtype {
        BookmarkDtype::F32 => {
            for (idx, chunk) in bytes.chunks_exact(4).enumerate() {
                let v = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
                if !v.is_finite() {
                    bail!("corrupt non-finite f32 value at index {idx}");
                }
                out.push(v);
            }
        }
        BookmarkDtype::F16 => {
            let scale = l2_norm as f64;
            for (idx, chunk) in bytes.chunks_exact(2).enumerate() {
                let u = f16_to_f32(u16::from_le_bytes([chunk[0], chunk[1]]));
                if !u.is_finite() {
                    bail!("corrupt non-finite f16 value at index {idx}");
                }
                out.push(((u as f64) * scale) as f32);
            }
        }
        BookmarkDtype::Bf16 => {
            let scale = l2_norm as f64;
            for (idx, chunk) in bytes.chunks_exact(2).enumerate() {
                let u = bf16_to_f32(u16::from_le_bytes([chunk[0], chunk[1]]));
                if !u.is_finite() {
                    bail!("corrupt non-finite bf16 value at index {idx}");
                }
                out.push(((u as f64) * scale) as f32);
            }
        }
        BookmarkDtype::I8 => {
            let combined = (quant_scale as f64) * (l2_norm as f64);
            for &b in bytes {
                let q = (b as i8) as f64;
                out.push((q * combined) as f32);
            }
        }
        BookmarkDtype::I4 => {
            let combined = (quant_scale as f64) * (l2_norm as f64);
            for i in 0..elem_count {
                let raw = if i % 2 == 0 {
                    bytes[i / 2] & 0x0F
                } else {
                    (bytes[i / 2] >> 4) & 0x0F
                };
                // Sign-extend 4-bit two's complement nibble; clamp -8 to -7 for symmetry.
                let signed = if raw >= 8 { (raw as i8) - 16 } else { raw as i8 };
                let q = signed.clamp(-7, 7) as f64;
                out.push((q * combined) as f32);
            }
        }
    }
    Ok(out)
}

// ============================================================================
// 3. Real Mathematical Primitives for All 5 Bookmark Kinds
// ============================================================================

/// Result of projecting a vector `x` onto a rank-`r` subspace with orthonormal rows `Q`.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct SubspaceProjection {
    /// Euclidean norm of the projection `||Q x||_2`.
    pub proj_norm: f64,
    /// Squared projection energy `||Q x||_2^2`.
    pub proj_energy: f64,
    /// Fraction of `x`'s squared energy captured by the subspace: `||Q x||_2^2 / ||x||_2^2`.
    pub proj_fraction: f64,
}

/// Validates structural shape and finiteness (safe for already-quantized payloads on reload/import).
fn validate_shape_structural(
    kind: BookmarkKind,
    shape: &[usize],
    values: &[f32],
    dim: usize,
) -> Result<()> {
    if dim == 0 {
        bail!("space dimension must be positive");
    }
    let _ = validate_finite_and_norm(values)?;

    match kind {
        BookmarkKind::Vector | BookmarkKind::SparseFeature | BookmarkKind::Prototype => {
            if shape != [dim] {
                bail!("{kind:?} bookmark requires shape [{dim}], got {shape:?}");
            }
            if values.len() != dim {
                bail!(
                    "{kind:?} bookmark requires {dim} elements, got {}",
                    values.len()
                );
            }
        }
        BookmarkKind::Subspace => {
            if shape.len() != 2 {
                bail!("Subspace bookmark requires 2D shape [rank, dim], got {shape:?}");
            }
            let (rank, cols) = (shape[0], shape[1]);
            if rank == 0 {
                bail!("Subspace bookmark rank must be >= 1");
            }
            if cols != dim {
                bail!("Subspace column width {cols} does not match space dimension {dim}");
            }
            if rank > dim {
                bail!("Subspace rank {rank} cannot exceed space dimension {dim}");
            }
            let expected = rank
                .checked_mul(dim)
                .ok_or_else(|| anyhow!("Subspace shape [{rank}, {dim}] overflows usize"))?;
            if values.len() != expected {
                bail!(
                    "Subspace [{rank}, {dim}] requires {expected} elements, got {}",
                    values.len()
                );
            }
        }
        BookmarkKind::GramMatrix => {
            if shape != [dim, dim] {
                bail!("GramMatrix bookmark requires square shape [{dim}, {dim}], got {shape:?}");
            }
            let expected = dim
                .checked_mul(dim)
                .ok_or_else(|| anyhow!("GramMatrix shape [{dim}, {dim}] overflows usize"))?;
            if values.len() != expected {
                bail!(
                    "GramMatrix [{dim}, {dim}] requires {expected} elements, got {}",
                    values.len()
                );
            }
        }
    }
    Ok(())
}

/// Validates that `shape` and `values` conform to `kind` inside a space of width `dim`,
/// including non-empty basis rows for `Subspace` and symmetry + non-negative diagonal for `GramMatrix`.
fn validate_shape_and_values(
    kind: BookmarkKind,
    shape: &[usize],
    values: &[f32],
    dim: usize,
) -> Result<()> {
    validate_shape_structural(kind, shape, values, dim)?;

    match kind {
        BookmarkKind::Vector | BookmarkKind::SparseFeature | BookmarkKind::Prototype => {}
        BookmarkKind::Subspace => {
            let rank = shape[0];
            for r in 0..rank {
                let row = &values[r * dim..(r + 1) * dim];
                let norm_sq: f64 = row.iter().map(|&v| (v as f64) * (v as f64)).sum();
                if norm_sq <= 1e-12 {
                    bail!("Subspace basis row {r} has zero norm");
                }
            }
        }
        BookmarkKind::GramMatrix => {
            let max_abs = values
                .iter()
                .fold(0.0f64, |m, &v| m.max((v as f64).abs()));
            let sym_tol = 1e-3 * max_abs.max(1.0);
            let diag_tol = -1e-4 * max_abs.max(1.0);
            for i in 0..dim {
                let diag = values[i * dim + i] as f64;
                if diag < diag_tol {
                    bail!(
                        "GramMatrix must be positive semi-definite: diagonal[{i},{i}] = {diag}"
                    );
                }
                for j in (i + 1)..dim {
                    let a = values[i * dim + j] as f64;
                    let b = values[j * dim + i] as f64;
                    if (a - b).abs() > sym_tol {
                        bail!(
                            "GramMatrix must be symmetric: entry ({i},{j})={a} != ({j},{i})={b}"
                        );
                    }
                }
            }
        }
    }
    Ok(())
}

/// Computes exact signed dot product `a · b` in `f64`, preserving magnitudes.
pub fn dot_product(a: &[f32], b: &[f32]) -> Result<f64> {
    if a.len() != b.len() {
        bail!("dot_product length mismatch: {} vs {}", a.len(), b.len());
    }
    let mut sum = 0.0f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        if !x.is_finite() || !y.is_finite() {
            bail!("non-finite input in dot_product");
        }
        sum += (x as f64) * (y as f64);
    }
    Ok(sum)
}

/// Computes cosine similarity `dot(a, b) / (||a||_2 ||b||_2)` in `f64`.
/// Returns `0.0` if either vector has zero L2 norm.
pub fn cosine_similarity(a: &[f32], b: &[f32]) -> Result<f64> {
    if a.len() != b.len() {
        bail!(
            "cosine_similarity length mismatch: {} vs {}",
            a.len(),
            b.len()
        );
    }
    let mut dot = 0.0f64;
    let mut na = 0.0f64;
    let mut nb = 0.0f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        if !x.is_finite() || !y.is_finite() {
            bail!("non-finite input in cosine_similarity");
        }
        let xd = x as f64;
        let yd = y as f64;
        dot += xd * yd;
        na += xd * xd;
        nb += yd * yd;
    }
    if na == 0.0 || nb == 0.0 {
        return Ok(0.0);
    }
    Ok((dot / (na.sqrt() * nb.sqrt())).clamp(-1.0, 1.0))
}

/// Modified Gram-Schmidt orthonormalization of a row-major `[rank, dim]` basis in `f64`.
fn orthonormalize_rows_f64(values: &[f32], rank: usize, dim: usize) -> Result<Vec<Vec<f64>>> {
    if rank == 0 || dim == 0 || rank > dim {
        bail!("invalid subspace dimensions [{rank}, {dim}]");
    }
    if values.len() != rank.saturating_mul(dim) {
        bail!(
            "subspace element count {} != {} * {}",
            values.len(),
            rank,
            dim
        );
    }
    let mut basis: Vec<Vec<f64>> = Vec::with_capacity(rank);
    for r in 0..rank {
        let mut v: Vec<f64> = values[r * dim..(r + 1) * dim]
            .iter()
            .map(|&x| {
                if !x.is_finite() {
                    return f64::NAN;
                }
                x as f64
            })
            .collect();
        if v.iter().any(|x| !x.is_finite()) {
            bail!("non-finite entry in subspace basis row {r}");
        }
        // Two passes of Modified Gram-Schmidt for numerical stability.
        for _pass in 0..2 {
            for prev in &basis {
                let proj: f64 = v.iter().zip(prev.iter()).map(|(a, b)| a * b).sum();
                for (a, b) in v.iter_mut().zip(prev.iter()) {
                    *a -= proj * b;
                }
            }
        }
        let norm: f64 = v.iter().map(|x| x * x).sum::<f64>().sqrt();
        if norm <= 1e-10 {
            bail!("subspace basis is rank-deficient at row {r}");
        }
        for x in &mut v {
            *x /= norm;
        }
        basis.push(v);
    }
    Ok(basis)
}

/// Orthonormalizes a `[rank, dim]` row-major basis using two-pass Modified Gram-Schmidt.
pub fn orthonormalize_rows(values: &[f32], rank: usize, dim: usize) -> Result<Vec<f32>> {
    let basis = orthonormalize_rows_f64(values, rank, dim)?;
    let mut out = Vec::with_capacity(rank * dim);
    for row in basis {
        out.extend(row.into_iter().map(|x| x as f32));
    }
    Ok(out)
}

/// Computes Grassmannian projection similarity `||Q_A Q_B^T||_F^2 / min(r_A, r_B)` in `[0, 1]`.
pub fn subspace_grassmann_similarity(
    a: &[f32],
    rank_a: usize,
    b: &[f32],
    rank_b: usize,
    dim: usize,
) -> Result<f64> {
    let qa = orthonormalize_rows_f64(a, rank_a, dim)?;
    let qb = orthonormalize_rows_f64(b, rank_b, dim)?;
    let mut frob_sq = 0.0f64;
    for ra in &qa {
        for rb in &qb {
            let d: f64 = ra.iter().zip(rb.iter()).map(|(x, y)| x * y).sum();
            frob_sq += d * d;
        }
    }
    let denom = rank_a.min(rank_b) as f64;
    Ok((frob_sq / denom).clamp(0.0, 1.0))
}

/// Computes unnormalized Grassmannian projection overlap `||Q_A Q_B^T||_F^2`.
fn subspace_grassmann_overlap(
    a: &[f32],
    rank_a: usize,
    b: &[f32],
    rank_b: usize,
    dim: usize,
) -> Result<f64> {
    let qa = orthonormalize_rows_f64(a, rank_a, dim)?;
    let qb = orthonormalize_rows_f64(b, rank_b, dim)?;
    let mut frob_sq = 0.0f64;
    for ra in &qa {
        for rb in &qb {
            let d: f64 = ra.iter().zip(rb.iter()).map(|(x, y)| x * y).sum();
            frob_sq += d * d;
        }
    }
    Ok(frob_sq)
}

/// Projects vector `x` (`[dim]`) onto subspace `Q` (`[rank, dim]`), returning `||Q x||_2`,
/// `||Q x||_2^2`, and energy fraction `||Q x||_2^2 / ||x||_2^2`.
pub fn subspace_vector_projection(
    q: &[f32],
    rank: usize,
    dim: usize,
    x: &[f32],
) -> Result<SubspaceProjection> {
    if x.len() != dim {
        bail!(
            "subspace_vector_projection dim mismatch: vector len {} != {dim}",
            x.len()
        );
    }
    let mut x_norm_sq = 0.0f64;
    for (idx, &v) in x.iter().enumerate() {
        if !v.is_finite() {
            bail!("non-finite vector entry at index {idx}");
        }
        let d = v as f64;
        x_norm_sq += d * d;
    }
    let basis = orthonormalize_rows_f64(q, rank, dim)?;
    let mut proj_energy = 0.0f64;
    for row in &basis {
        let c: f64 = row.iter().zip(x.iter()).map(|(a, &b)| a * (b as f64)).sum();
        proj_energy += c * c;
    }
    let proj_norm = proj_energy.sqrt();
    let proj_fraction = if x_norm_sq > 0.0 {
        (proj_energy / x_norm_sq).clamp(0.0, 1.0)
    } else {
        0.0
    };
    Ok(SubspaceProjection {
        proj_norm,
        proj_energy,
        proj_fraction,
    })
}

/// Computes Frobenius cosine `tr(G_A G_B) / (||G_A||_F ||G_B||_F)` for two symmetric `[dim, dim]`
/// Gram matrices.
pub fn gram_frobenius_cosine(a: &[f32], b: &[f32], dim: usize) -> Result<f64> {
    let expected = dim
        .checked_mul(dim)
        .ok_or_else(|| anyhow!("Gram dimension overflow: {dim}"))?;
    if a.len() != expected || b.len() != expected {
        bail!(
            "gram_frobenius_cosine expects {expected} elements each, got {} and {}",
            a.len(),
            b.len()
        );
    }
    let mut tr = 0.0f64;
    let mut na = 0.0f64;
    let mut nb = 0.0f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        if !x.is_finite() || !y.is_finite() {
            bail!("non-finite entry in gram_frobenius_cosine");
        }
        let xd = x as f64;
        let yd = y as f64;
        tr += xd * yd;
        na += xd * xd;
        nb += yd * yd;
    }
    if na == 0.0 || nb == 0.0 {
        return Ok(0.0);
    }
    Ok((tr / (na.sqrt() * nb.sqrt())).clamp(-1.0, 1.0))
}

/// Computes quadratic energy `x^T G x` for a `[dim, dim]` Gram matrix `G` and vector `x`.
pub fn gram_quadratic_energy(g: &[f32], dim: usize, x: &[f32]) -> Result<f64> {
    let expected = dim
        .checked_mul(dim)
        .ok_or_else(|| anyhow!("Gram dimension overflow: {dim}"))?;
    if g.len() != expected {
        bail!(
            "gram_quadratic_energy expects {expected} matrix entries, got {}",
            g.len()
        );
    }
    if x.len() != dim {
        bail!(
            "gram_quadratic_energy expects vector of len {dim}, got {}",
            x.len()
        );
    }
    for (idx, &v) in x.iter().enumerate() {
        if !v.is_finite() {
            bail!("non-finite vector entry at index {idx}");
        }
    }
    let mut total = 0.0f64;
    for i in 0..dim {
        let xi = x[i] as f64;
        let row = &g[i * dim..(i + 1) * dim];
        let mut row_dot = 0.0f64;
        for j in 0..dim {
            let gij = row[j] as f64;
            if !gij.is_finite() {
                bail!("non-finite Gram entry at ({i},{j})");
            }
            row_dot += gij * (x[j] as f64);
        }
        total += xi * row_dot;
    }
    Ok(total)
}

/// Computes `tr(Q G Q^T)` for subspace `Q` (`[rank, dim]`) and symmetric Gram matrix `G` (`[dim, dim]`).
fn subspace_gram_trace(q: &[f32], rank: usize, g: &[f32], dim: usize) -> Result<(f64, f64)> {
    let basis = orthonormalize_rows_f64(q, rank, dim)?;
    let mut g_frob_sq = 0.0f64;
    for &v in g {
        let d = v as f64;
        g_frob_sq += d * d;
    }
    let mut tr = 0.0f64;
    for row in &basis {
        for i in 0..dim {
            let qi = row[i];
            let g_row = &g[i * dim..(i + 1) * dim];
            let mut acc = 0.0f64;
            for j in 0..dim {
                acc += (g_row[j] as f64) * row[j];
            }
            tr += qi * acc;
        }
    }
    Ok((tr, g_frob_sq.sqrt()))
}

/// Unified pairwise comparison between two decoded bookmarks of any combination of the 5 kinds.
fn score_bookmark_pair(
    kind_a: BookmarkKind,
    shape_a: &[usize],
    vals_a: &[f32],
    kind_b: BookmarkKind,
    shape_b: &[usize],
    vals_b: &[f32],
    dim: usize,
    metric: SimilarityMetric,
) -> Result<f64> {
    match (kind_a.is_vector_like(), kind_b.is_vector_like()) {
        (true, true) => match metric {
            SimilarityMetric::Cosine => cosine_similarity(vals_a, vals_b),
            SimilarityMetric::Dot => dot_product(vals_a, vals_b),
        },
        (true, false) => score_vector_against_non_vector(vals_a, kind_b, shape_b, vals_b, dim, metric),
        (false, true) => score_vector_against_non_vector(vals_b, kind_a, shape_a, vals_a, dim, metric),
        (false, false) => match (kind_a, kind_b) {
            (BookmarkKind::Subspace, BookmarkKind::Subspace) => {
                let (ra, rb) = (shape_a[0], shape_b[0]);
                match metric {
                    SimilarityMetric::Cosine => subspace_grassmann_similarity(vals_a, ra, vals_b, rb, dim),
                    SimilarityMetric::Dot => subspace_grassmann_overlap(vals_a, ra, vals_b, rb, dim),
                }
            }
            (BookmarkKind::GramMatrix, BookmarkKind::GramMatrix) => match metric {
                SimilarityMetric::Cosine => gram_frobenius_cosine(vals_a, vals_b, dim),
                SimilarityMetric::Dot => dot_product(vals_a, vals_b),
            },
            (BookmarkKind::Subspace, BookmarkKind::GramMatrix) => {
                let rank = shape_a[0];
                let (tr, g_frob) = subspace_gram_trace(vals_a, rank, vals_b, dim)?;
                match metric {
                    SimilarityMetric::Dot => Ok(tr),
                    SimilarityMetric::Cosine => {
                        let denom = (rank as f64).sqrt() * g_frob;
                        Ok(if denom > 0.0 { tr / denom } else { 0.0 })
                    }
                }
            }
            (BookmarkKind::GramMatrix, BookmarkKind::Subspace) => {
                let rank = shape_b[0];
                let (tr, g_frob) = subspace_gram_trace(vals_b, rank, vals_a, dim)?;
                match metric {
                    SimilarityMetric::Dot => Ok(tr),
                    SimilarityMetric::Cosine => {
                        let denom = (rank as f64).sqrt() * g_frob;
                        Ok(if denom > 0.0 { tr / denom } else { 0.0 })
                    }
                }
            }
            _ => unreachable!("vector-like kinds handled above"),
        },
    }
}

fn score_vector_against_non_vector(
    vec: &[f32],
    other_kind: BookmarkKind,
    other_shape: &[usize],
    other_vals: &[f32],
    dim: usize,
    metric: SimilarityMetric,
) -> Result<f64> {
    match other_kind {
        BookmarkKind::Subspace => {
            let proj = subspace_vector_projection(other_vals, other_shape[0], dim, vec)?;
            match metric {
                SimilarityMetric::Cosine => Ok(proj.proj_fraction),
                SimilarityMetric::Dot => Ok(proj.proj_norm),
            }
        }
        BookmarkKind::GramMatrix => {
            let quad = gram_quadratic_energy(other_vals, dim, vec)?;
            match metric {
                SimilarityMetric::Dot => Ok(quad),
                SimilarityMetric::Cosine => {
                    let x_sq: f64 = vec.iter().map(|&v| (v as f64) * (v as f64)).sum();
                    let g_frob: f64 = other_vals
                        .iter()
                        .map(|&v| (v as f64) * (v as f64))
                        .sum::<f64>()
                        .sqrt();
                    let denom = x_sq * g_frob;
                    Ok(if denom > 0.0 { quad / denom } else { 0.0 })
                }
            }
        }
        _ => unreachable!("only Subspace and GramMatrix are non-vector kinds"),
    }
}

/// Scores a query activation vector `x` against any bookmark kind.
fn score_vector_against_bookmark(
    x: &[f32],
    kind: BookmarkKind,
    shape: &[usize],
    vals: &[f32],
    dim: usize,
    metric: SimilarityMetric,
) -> Result<f64> {
    if kind.is_vector_like() {
        match metric {
            SimilarityMetric::Cosine => cosine_similarity(x, vals),
            SimilarityMetric::Dot => dot_product(x, vals),
        }
    } else {
        score_vector_against_non_vector(x, kind, shape, vals, dim, metric)
    }
}

// ============================================================================
// 4. Content-Addressed BlobStore (Overflow > 64 KiB + SHA-256 Verification)
// ============================================================================

/// Validates that `id` is strictly 64 lowercase hexadecimal characters (no path traversal).
pub fn validate_sha256_hex(id: &str) -> Result<()> {
    if id.len() != 64 || !id.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f')) {
        bail!("invalid content-addressed SHA-256 id: {id:?}");
    }
    Ok(())
}

/// Atomic temp-file write + `fsync` + `rename` inside the target's parent directory.
fn write_atomic_durable(path: &Path, bytes: &[u8]) -> Result<()> {
    let parent = path
        .parent()
        .ok_or_else(|| anyhow!("target path has no parent: {}", path.display()))?;
    if !parent.as_os_str().is_empty() {
        fs::create_dir_all(parent)
            .with_context(|| format!("creating directory {}", parent.display()))?;
    }
    let file_name = path
        .file_name()
        .and_then(|n| n.to_str())
        .ok_or_else(|| anyhow!("invalid target filename: {}", path.display()))?;
    let nonce = TMP_FILE_COUNTER.fetch_add(1, Ordering::Relaxed);
    let tmp = parent.join(format!(".{file_name}.{}.{nonce}.tmp", std::process::id()));

    let write_res = (|| -> Result<()> {
        let mut f = OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&tmp)
            .with_context(|| format!("creating temp file {}", tmp.display()))?;
        f.write_all(bytes)
            .with_context(|| format!("writing temp file {}", tmp.display()))?;
        f.flush()
            .with_context(|| format!("flushing temp file {}", tmp.display()))?;
        f.sync_all()
            .with_context(|| format!("fsyncing temp file {}", tmp.display()))?;
        drop(f);
        fs::rename(&tmp, path)
            .with_context(|| format!("renaming {} -> {}", tmp.display(), path.display()))?;
        Ok(())
    })();

    if write_res.is_err() {
        let _ = fs::remove_file(&tmp);
    }
    write_res
}

/// Content-addressed binary blob store (`<blobs_dir>/<sha256>.bin`) with strict hex ID
/// validation and SHA-256 verification on read.
#[derive(Debug, Clone)]
pub struct BlobStore {
    dir: PathBuf,
}

impl BlobStore {
    /// Creates a `BlobStore` handle rooted at `dir`.
    pub fn new(dir: impl Into<PathBuf>) -> Self {
        Self { dir: dir.into() }
    }

    /// Returns the root directory where `<sha256>.bin` files live.
    pub fn dir(&self) -> &Path {
        &self.dir
    }

    /// Resolves `<blobs_dir>/<sha256>.bin` after strict 64-hex validation.
    pub fn blob_path(&self, sha256: &str) -> Result<PathBuf> {
        validate_sha256_hex(sha256)?;
        Ok(self.dir.join(format!("{sha256}.bin")))
    }

    /// Writes `bytes` content-addressed by its SHA-256 digest and returns the 64-char hex id.
    pub fn put(&self, bytes: &[u8]) -> Result<String> {
        let digest = sha256_hex(bytes);
        let path = self.blob_path(&digest)?;
        if path.is_file() {
            if let Ok(existing) = fs::read(&path) {
                if sha256_hex(&existing) == digest {
                    return Ok(digest);
                }
            }
        }
        write_atomic_durable(&path, bytes)?;
        Ok(digest)
    }

    /// Reads and SHA-256-verifies the blob identified by `sha256`.
    pub fn get(&self, sha256: &str) -> Result<Vec<u8>> {
        let path = self.blob_path(sha256)?;
        let bytes = fs::read(&path)
            .with_context(|| format!("reading blob {sha256} from {}", path.display()))?;
        let actual = sha256_hex(&bytes);
        if actual != sha256 {
            bail!(
                "blob integrity mismatch for {sha256}: disk contents hash to {actual}"
            );
        }
        Ok(bytes)
    }

    /// Returns `true` if a file for `sha256` exists (validating hex id format first).
    pub fn contains(&self, sha256: &str) -> Result<bool> {
        Ok(self.blob_path(sha256)?.is_file())
    }

    /// Removes the blob file for `sha256` if present; returns `true` if deleted.
    pub fn delete(&self, sha256: &str) -> Result<bool> {
        let path = self.blob_path(sha256)?;
        if path.is_file() {
            fs::remove_file(&path)
                .with_context(|| format!("removing blob {}", path.display()))?;
            return Ok(true);
        }
        Ok(false)
    }

    /// Lists all valid 64-hex blob IDs currently present in the blob directory.
    pub fn list_ids(&self) -> Result<Vec<String>> {
        if !self.dir.exists() {
            return Ok(Vec::new());
        }
        let mut ids = Vec::new();
        for entry in fs::read_dir(&self.dir)
            .with_context(|| format!("listing blobs dir {}", self.dir.display()))?
        {
            let entry = entry?;
            let name = entry.file_name();
            let Some(name) = name.to_str() else {
                continue;
            };
            if let Some(stem) = name.strip_suffix(".bin") {
                if validate_sha256_hex(stem).is_ok() {
                    ids.push(stem.to_string());
                }
            }
        }
        ids.sort();
        Ok(ids)
    }
}

/// Inline (`<= 64 KiB`) or content-addressed blob (`> 64 KiB`) storage descriptor.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "storage", rename_all = "snake_case")]
pub enum PayloadStorage {
    Inline {
        data_hex: String,
        byte_len: usize,
        sha256: String,
    },
    Blob {
        sha256: String,
        byte_len: usize,
    },
}

impl PayloadStorage {
    /// Stores `bytes` inline if `<= INLINE_BUDGET_BYTES`, otherwise spills to `blobs`.
    pub fn store(bytes: &[u8], blobs: &BlobStore) -> Result<Self> {
        let sha256 = sha256_hex(bytes);
        if bytes.len() <= INLINE_BUDGET_BYTES {
            Ok(PayloadStorage::Inline {
                data_hex: hex::encode(bytes),
                byte_len: bytes.len(),
                sha256,
            })
        } else {
            let stored = blobs.put(bytes)?;
            debug_assert_eq!(stored, sha256);
            Ok(PayloadStorage::Blob {
                sha256: stored,
                byte_len: bytes.len(),
            })
        }
    }

    /// Loads and SHA-256-verifies the raw payload bytes from inline hex or `blobs`.
    pub fn load(&self, blobs: &BlobStore) -> Result<Vec<u8>> {
        match self {
            PayloadStorage::Inline {
                data_hex,
                byte_len,
                sha256,
            } => {
                validate_sha256_hex(sha256)?;
                let bytes = hex::decode(data_hex).context("decoding inline payload hex")?;
                if bytes.len() != *byte_len {
                    bail!(
                        "inline payload byte_len mismatch: header says {byte_len}, decoded {}",
                        bytes.len()
                    );
                }
                let actual = sha256_hex(&bytes);
                if actual != *sha256 {
                    bail!("inline payload SHA-256 mismatch: expected {sha256}, got {actual}");
                }
                Ok(bytes)
            }
            PayloadStorage::Blob { sha256, byte_len } => {
                let bytes = blobs.get(sha256)?;
                if bytes.len() != *byte_len {
                    bail!(
                        "blob {sha256} byte_len mismatch: header says {byte_len}, disk has {}",
                        bytes.len()
                    );
                }
                Ok(bytes)
            }
        }
    }

    /// Returns `true` when this payload is stored externally in `BlobStore`.
    #[inline]
    pub fn is_blob(&self) -> bool {
        matches!(self, PayloadStorage::Blob { .. })
    }

    /// Content SHA-256 hex digest of the raw encoded payload bytes.
    #[inline]
    pub fn sha256(&self) -> &str {
        match self {
            PayloadStorage::Inline { sha256, .. } | PayloadStorage::Blob { sha256, .. } => sha256,
        }
    }

    /// Byte length of the raw encoded payload bytes.
    #[inline]
    pub fn byte_len(&self) -> usize {
        match self {
            PayloadStorage::Inline { byte_len, .. } | PayloadStorage::Blob { byte_len, .. } => {
                *byte_len
            }
        }
    }
}

// ============================================================================
// 5. Cross-Process Advisory File Locking (flock + per-canonical-path Mutex)
// ============================================================================

#[cfg(unix)]
mod sys_flock {
    use std::ffi::c_int;
    use std::fs::File;
    use std::io;
    use std::os::unix::io::AsRawFd;

    pub const LOCK_SH: c_int = 1;
    pub const LOCK_EX: c_int = 2;
    pub const LOCK_UN: c_int = 8;

    extern "C" {
        fn flock(fd: c_int, operation: c_int) -> c_int;
    }

    pub fn lock_shared(file: &File) -> io::Result<()> {
        loop {
            // SAFETY: `file.as_raw_fd()` is a valid open descriptor for this call.
            let rc = unsafe { flock(file.as_raw_fd(), LOCK_SH) };
            if rc == 0 {
                return Ok(());
            }
            let err = io::Error::last_os_error();
            if err.kind() == io::ErrorKind::Interrupted {
                continue;
            }
            return Err(err);
        }
    }

    pub fn lock_exclusive(file: &File) -> io::Result<()> {
        loop {
            // SAFETY: `file.as_raw_fd()` is a valid open descriptor for this call.
            let rc = unsafe { flock(file.as_raw_fd(), LOCK_EX) };
            if rc == 0 {
                return Ok(());
            }
            let err = io::Error::last_os_error();
            if err.kind() == io::ErrorKind::Interrupted {
                continue;
            }
            return Err(err);
        }
    }

    pub fn unlock(file: &File) -> io::Result<()> {
        loop {
            // SAFETY: `file.as_raw_fd()` is a valid open descriptor for this call.
            let rc = unsafe { flock(file.as_raw_fd(), LOCK_UN) };
            if rc == 0 {
                return Ok(());
            }
            let err = io::Error::last_os_error();
            if err.kind() == io::ErrorKind::Interrupted {
                continue;
            }
            return Err(err);
        }
    }
}

struct FlockGuard {
    _file: File,
}

impl FlockGuard {
    fn lock_exclusive(file: File) -> std::io::Result<Self> {
        #[cfg(unix)]
        sys_flock::lock_exclusive(&file)?;
        Ok(Self { _file: file })
    }

    fn lock_shared(file: File) -> std::io::Result<Self> {
        #[cfg(unix)]
        sys_flock::lock_shared(&file)?;
        Ok(Self { _file: file })
    }
}

impl Drop for FlockGuard {
    fn drop(&mut self) {
        #[cfg(unix)]
        {
            let _ = sys_flock::unlock(&self._file);
        }
    }
}

fn canonical_lock_key(path: &Path) -> PathBuf {
    if let Ok(canon) = fs::canonicalize(path) {
        return canon;
    }
    if let (Some(parent), Some(file_name)) = (path.parent(), path.file_name()) {
        if !parent.as_os_str().is_empty() {
            if let Ok(canon_parent) = fs::canonicalize(parent) {
                return canon_parent.join(file_name);
            }
        }
    }
    path.to_path_buf()
}

fn store_path_mutex(lock_path: &Path) -> Arc<Mutex<()>> {
    static LOCKS: OnceLock<Mutex<HashMap<PathBuf, Arc<Mutex<()>>>>> = OnceLock::new();
    let map = LOCKS.get_or_init(|| Mutex::new(HashMap::new()));
    let key = canonical_lock_key(lock_path);
    let mut guard = map.lock().unwrap_or_else(|p| p.into_inner());
    guard
        .entry(key)
        .or_insert_with(|| Arc::new(Mutex::new(())))
        .clone()
}

// ============================================================================
// 6. Compact 6-Byte Hit Records & Activation Traces
// ============================================================================

/// One bookmark activation hit decoded from a compact 6-byte hit record.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct BookmarkHit {
    pub bookmark_id: u32,
    pub score: f32,
}

/// Encodes `hits` into compact 6-byte records (`bookmark_id: u32 LE` + `score_f16: u16 LE`).
///
/// Finite scores in `[-65504, +65504]` are preserved directly in IEEE-754 `f16` without
/// `[-1, 1]` clamping; finite scores beyond `±65504` saturate cleanly to `±65504` while exact
/// `f32` extremes remain recorded in `ActivationTrace::{max_score, min_score}`.
pub fn encode_hit_records(hits: &[BookmarkHit]) -> Result<Vec<u8>> {
    let mut out = Vec::with_capacity(hits.len().saturating_mul(HIT_RECORD_BYTES));
    for (idx, h) in hits.iter().enumerate() {
        if !h.score.is_finite() {
            bail!(
                "non-finite hit score at index {idx} (bookmark_id={}): {}",
                h.bookmark_id,
                h.score
            );
        }
        let clamped = h.score.clamp(-F16_MAX_FINITE, F16_MAX_FINITE);
        let score_bits = f32_to_f16(clamped);
        out.extend_from_slice(&h.bookmark_id.to_le_bytes());
        out.extend_from_slice(&score_bits.to_le_bytes());
    }
    Ok(out)
}

/// Decodes compact 6-byte hit records (`bookmark_id: u32 LE` + `score_f16: u16 LE`).
pub fn decode_hit_records(bytes: &[u8]) -> Result<Vec<BookmarkHit>> {
    if bytes.len() % HIT_RECORD_BYTES != 0 {
        bail!(
            "hit record buffer length {} is not a multiple of {HIT_RECORD_BYTES}",
            bytes.len()
        );
    }
    let mut out = Vec::with_capacity(bytes.len() / HIT_RECORD_BYTES);
    for (idx, chunk) in bytes.chunks_exact(HIT_RECORD_BYTES).enumerate() {
        let bookmark_id = u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
        let score_bits = u16::from_le_bytes([chunk[4], chunk[5]]);
        let score = f16_to_f32(score_bits);
        if !score.is_finite() {
            bail!("corrupt non-finite f16 hit score at record {idx} (bookmark_id={bookmark_id})");
        }
        out.push(BookmarkHit { bookmark_id, score });
    }
    Ok(out)
}

/// Compact activation trace recording both highest-positive (`top_hits`) and
/// most-negative/suppressing (`bottom_hits`) bookmark hits for an inference event.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ActivationTrace {
    pub id: u64,
    pub space: String,
    pub event_id: String,
    pub prompt_sha256: String,
    pub pooling: String,
    pub metric: SimilarityMetric,
    pub evaluated_bookmarks: usize,
    pub max_score: f32,
    pub min_score: f32,
    /// Hex-encoded 6-byte records sorted descending by score.
    pub top_hits_hex: String,
    /// Hex-encoded 6-byte records sorted ascending by score (most negative first).
    pub bottom_hits_hex: String,
    /// Optional content-addressed SHA-256 of the retained raw `f32` activation vector in `BlobStore`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub raw_blob_sha256: Option<String>,
    pub created_at: DateTime<Utc>,
}

impl ActivationTrace {
    /// Decodes the raw 6-byte binary table for `top_hits`.
    pub fn top_hits_bytes(&self) -> Result<Vec<u8>> {
        hex::decode(&self.top_hits_hex).context("decoding top_hits_hex")
    }

    /// Decodes the raw 6-byte binary table for `bottom_hits`.
    pub fn bottom_hits_bytes(&self) -> Result<Vec<u8>> {
        hex::decode(&self.bottom_hits_hex).context("decoding bottom_hits_hex")
    }

    /// Decodes `top_hits` (highest positive bookmark hits).
    pub fn top_hits(&self) -> Result<Vec<BookmarkHit>> {
        decode_hit_records(&self.top_hits_bytes()?)
    }

    /// Decodes `bottom_hits` (most negative / suppressing bookmark hits).
    pub fn bottom_hits(&self) -> Result<Vec<BookmarkHit>> {
        decode_hit_records(&self.bottom_hits_bytes()?)
    }
}

// ============================================================================
// 7. Store Schema, Requests, Analytics Reports, & Bundles
// ============================================================================

/// Registered vector space with immutable `dimension` and `dtype` once populated.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct VectorSpace {
    pub name: String,
    pub dimension: usize,
    pub dtype: BookmarkDtype,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub site: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub description: Option<String>,
    pub created_at: DateTime<Utc>,
}

/// Specification passed to [`BookmarkStore::register_space`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct VectorSpaceSpec {
    pub name: String,
    pub dimension: usize,
    #[serde(default)]
    pub dtype: BookmarkDtype,
    #[serde(default)]
    pub model_id: Option<String>,
    #[serde(default)]
    pub site: Option<String>,
    #[serde(default)]
    pub description: Option<String>,
}

impl VectorSpaceSpec {
    /// Creates a minimal space specification with default metadata.
    pub fn new(name: impl Into<String>, dimension: usize, dtype: BookmarkDtype) -> Self {
        Self {
            name: name.into(),
            dimension,
            dtype,
            model_id: None,
            site: None,
            description: None,
        }
    }
}

/// Persisted multi-kind vector bookmark with exact `shape`, `l2_norm`, unlimited tags, and
/// inline or content-addressed blob payload.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct VectorBookmark {
    pub id: u32,
    pub space: String,
    pub label: String,
    pub kind: BookmarkKind,
    pub dtype: BookmarkDtype,
    pub shape: Vec<usize>,
    pub l2_norm: f32,
    pub quant_scale: f32,
    pub payload: PayloadStorage,
    /// Unlimited deduplicated, sorted tags (no 64-tag bitmask ceiling).
    #[serde(default)]
    pub tags: Vec<String>,
    #[serde(default)]
    pub metadata: serde_json::Value,
    pub created_at: DateTime<Utc>,
    pub updated_at: DateTime<Utc>,
}

impl VectorBookmark {
    /// Total number of scalar elements implied by `shape`.
    pub fn elem_count(&self) -> Result<usize> {
        let mut total = 1usize;
        for &d in &self.shape {
            total = total
                .checked_mul(d)
                .ok_or_else(|| anyhow!("bookmark {} shape {:?} overflow", self.id, self.shape))?;
        }
        Ok(total)
    }
}

/// Request payload for [`BookmarkStore::add_bookmark`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AddBookmarkRequest {
    pub space: String,
    pub label: String,
    #[serde(default)]
    pub kind: BookmarkKind,
    /// Explicit tensor shape; if `None`, defaults to `[values.len()]` for vector-like kinds
    /// or `[dim, dim]` for `GramMatrix`. Required for `Subspace`.
    #[serde(default)]
    pub shape: Option<Vec<usize>>,
    pub values: Vec<f32>,
    #[serde(default)]
    pub tags: Vec<String>,
    #[serde(default)]
    pub metadata: serde_json::Value,
}

impl AddBookmarkRequest {
    /// Convenience constructor for a 1D vector bookmark (`BookmarkKind::Vector`).
    pub fn vector(
        space: impl Into<String>,
        label: impl Into<String>,
        values: Vec<f32>,
    ) -> Self {
        let dim = values.len();
        Self {
            space: space.into(),
            label: label.into(),
            kind: BookmarkKind::Vector,
            shape: Some(vec![dim]),
            values,
            tags: Vec::new(),
            metadata: serde_json::Value::Null,
        }
    }

    /// Convenience constructor for a `Subspace` bookmark (`shape: [rank, dim]`).
    pub fn subspace(
        space: impl Into<String>,
        label: impl Into<String>,
        rank: usize,
        dim: usize,
        values: Vec<f32>,
    ) -> Self {
        Self {
            space: space.into(),
            label: label.into(),
            kind: BookmarkKind::Subspace,
            shape: Some(vec![rank, dim]),
            values,
            tags: Vec::new(),
            metadata: serde_json::Value::Null,
        }
    }

    /// Convenience constructor for a `GramMatrix` bookmark (`shape: [dim, dim]`).
    pub fn gram_matrix(
        space: impl Into<String>,
        label: impl Into<String>,
        dim: usize,
        values: Vec<f32>,
    ) -> Self {
        Self {
            space: space.into(),
            label: label.into(),
            kind: BookmarkKind::GramMatrix,
            shape: Some(vec![dim, dim]),
            values,
            tags: Vec::new(),
            metadata: serde_json::Value::Null,
        }
    }

    /// Sets bookmark kind.
    pub fn with_kind(mut self, kind: BookmarkKind) -> Self {
        self.kind = kind;
        self
    }

    /// Sets bookmark tags (unlimited, deduplicated on write).
    pub fn with_tags<I, S>(mut self, tags: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        self.tags = tags.into_iter().map(Into::into).collect();
        self
    }

    /// Sets structured JSON metadata.
    pub fn with_metadata(mut self, metadata: serde_json::Value) -> Self {
        self.metadata = metadata;
        self
    }
}

/// Optional filter for listing, neighbor search, similarity matrices, and PCA.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct BookmarkFilter {
    #[serde(default)]
    pub kind: Option<BookmarkKind>,
    /// All listed tags must be present on the bookmark.
    #[serde(default)]
    pub required_tags: Vec<String>,
    /// If non-empty, at least one listed tag must be present on the bookmark.
    #[serde(default)]
    pub any_tags: Vec<String>,
    /// Case-insensitive substring match against `bookmark.label`.
    #[serde(default)]
    pub label_contains: Option<String>,
}

impl BookmarkFilter {
    fn matches(&self, b: &VectorBookmark) -> bool {
        if let Some(k) = self.kind {
            if b.kind != k {
                return false;
            }
        }
        if !self.required_tags.is_empty() {
            for req in &self.required_tags {
                let needle = req.trim();
                if needle.is_empty() {
                    continue;
                }
                if b.tags.binary_search_by(|t| t.as_str().cmp(needle)).is_err() {
                    return false;
                }
            }
        }
        if !self.any_tags.is_empty() {
            let mut matched = false;
            for cand in &self.any_tags {
                let needle = cand.trim();
                if !needle.is_empty()
                    && b.tags.binary_search_by(|t| t.as_str().cmp(needle)).is_ok()
                {
                    matched = true;
                    break;
                }
            }
            if !matched {
                return false;
            }
        }
        if let Some(sub) = &self.label_contains {
            if !b.label.to_lowercase().contains(&sub.to_lowercase()) {
                return false;
            }
        }
        true
    }
}

/// Query target for [`BookmarkStore::neighbors`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "query", rename_all = "snake_case")]
pub enum NeighborQuery {
    /// Score an arbitrary query vector of length `space.dimension`.
    Vector { vector: Vec<f32> },
    /// Score all other bookmarks in the space against an existing bookmark of any kind.
    BookmarkId { id: u32 },
}

/// One scored neighbor entry returned by [`BookmarkStore::neighbors`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BookmarkNeighbor {
    pub bookmark_id: u32,
    pub label: String,
    pub kind: BookmarkKind,
    pub score: f64,
    pub l2_norm: f32,
    pub tags: Vec<String>,
}

/// One projected bookmark point returned by [`BookmarkStore::project_2d`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Pca2dPoint {
    pub bookmark_id: u32,
    pub label: String,
    pub kind: BookmarkKind,
    pub x: f64,
    pub y: f64,
    pub tags: Vec<String>,
}

/// Deterministic 2D PCA projection report over a space's vector-like bookmarks.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Pca2dReport {
    pub space: String,
    pub dimension: usize,
    pub points: Vec<Pca2dPoint>,
    pub explained_variance_ratio: [f64; 2],
    pub total_variance: f64,
    pub skipped_non_vector: usize,
}

/// Pairwise similarity matrix across bookmarks in a space.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SimilarityMatrixReport {
    pub space: String,
    pub metric: SimilarityMetric,
    pub bookmark_ids: Vec<u32>,
    pub labels: Vec<String>,
    pub kinds: Vec<BookmarkKind>,
    pub matrix: Vec<Vec<f64>>,
}

/// Request payload for [`BookmarkStore::trace_hits`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TraceHitsRequest {
    pub space: String,
    pub event_id: String,
    pub prompt_sha256: String,
    pub pooling: String,
    pub activation: Vec<f32>,
    #[serde(default)]
    pub metric: SimilarityMetric,
    /// Number of highest-scoring positive hits to keep in `top_hits`.
    pub top_k: usize,
    /// Number of lowest-scoring (most negative/suppressing) hits to keep in `bottom_hits`.
    pub bottom_k: usize,
    /// Optional filter restricting which bookmarks in the space are scored.
    #[serde(default)]
    pub filter: Option<BookmarkFilter>,
    /// When `true`, writes the raw `f32` LE activation bytes into `BlobStore` and records
    /// `raw_blob_sha256`.
    #[serde(default)]
    pub retain_raw_activation: bool,
    /// When `true`, persists the trace in `store.json`.
    #[serde(default = "default_true")]
    pub persist: bool,
}

fn default_true() -> bool {
    true
}

/// Lossless portable export bundle containing spaces, bookmarks, traces, and all referenced blobs.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BookmarkBundle {
    pub schema: String,
    pub exported_at: DateTime<Utc>,
    pub spaces: Vec<VectorSpace>,
    pub bookmarks: Vec<VectorBookmark>,
    pub traces: Vec<ActivationTrace>,
    /// Referenced content-addressed blobs (`sha256 -> lowercase hex bytes`).
    #[serde(default)]
    pub blobs: BTreeMap<String, String>,
}

/// Conflict-handling strategy for [`BookmarkStore::import_bundle`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ImportMode {
    /// Merge into the existing store, remapping colliding bookmark/trace IDs cleanly.
    #[default]
    Merge,
    /// Replace the existing store state with the bundle's spaces, bookmarks, and traces.
    Replace,
}

/// Summary of an [`BookmarkStore::import_bundle`] operation.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ImportReport {
    pub spaces_imported: usize,
    pub bookmarks_imported: usize,
    pub traces_imported: usize,
    pub blobs_written: usize,
    /// Mapping from bundle bookmark ID -> local store bookmark ID.
    pub bookmark_id_map: BTreeMap<u32, u32>,
}

/// Summary of a full store integrity check.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct IntegrityReport {
    pub spaces: usize,
    pub bookmarks: usize,
    pub traces: usize,
    pub blobs_verified: usize,
}

/// Internal persisted representation of `store.json`.
#[derive(Debug, Clone, Serialize, Deserialize)]
struct PersistedStore {
    schema: String,
    next_bookmark_id: u32,
    next_trace_id: u64,
    spaces: BTreeMap<String, VectorSpace>,
    bookmarks: BTreeMap<u32, VectorBookmark>,
    traces: Vec<ActivationTrace>,
}

impl Default for PersistedStore {
    fn default() -> Self {
        Self {
            schema: SCHEMA_BOOKMARK_STORE.to_string(),
            next_bookmark_id: 1,
            next_trace_id: 1,
            spaces: BTreeMap::new(),
            bookmarks: BTreeMap::new(),
            traces: Vec::new(),
        }
    }
}

fn normalize_tags(tags: Vec<String>) -> Vec<String> {
    let mut set = BTreeSet::new();
    for t in tags {
        let trimmed = t.trim();
        if !trimmed.is_empty() {
            set.insert(trimmed.to_string());
        }
    }
    set.into_iter().collect()
}

fn validate_space_name(name: &str) -> Result<String> {
    let trimmed = name.trim();
    if trimmed.is_empty() {
        bail!("space name must be non-empty");
    }
    if trimmed.len() > 256 {
        bail!("space name exceeds 256 bytes");
    }
    if trimmed.chars().any(|c| c.is_control()) {
        bail!("space name cannot contain control characters");
    }
    Ok(trimmed.to_string())
}

fn validate_persisted_state(state: &PersistedStore) -> Result<()> {
    if state.schema != SCHEMA_BOOKMARK_STORE {
        bail!(
            "unsupported bookmark store schema {:?}, expected {SCHEMA_BOOKMARK_STORE:?}",
            state.schema
        );
    }
    if state.next_bookmark_id == 0 {
        bail!("invalid next_bookmark_id 0 (must be >= 1)");
    }
    if state.next_trace_id == 0 {
        bail!("invalid next_trace_id 0 (must be >= 1)");
    }
    if let Some(&max_bm_id) = state.bookmarks.keys().next_back() {
        if state.next_bookmark_id <= max_bm_id {
            bail!(
                "invalid next_bookmark_id {} <= max existing bookmark id {max_bm_id}",
                state.next_bookmark_id
            );
        }
    }
    if let Some(max_trace_id) = state.traces.iter().map(|t| t.id).max() {
        if state.next_trace_id <= max_trace_id {
            bail!(
                "invalid next_trace_id {} <= max existing trace id {max_trace_id}",
                state.next_trace_id
            );
        }
    }
    for (name, sp) in &state.spaces {
        if sp.name != *name {
            bail!("space key {name:?} mismatches inner name {:?}", sp.name);
        }
        if sp.dimension == 0 {
            bail!("space {name:?} has invalid dimension 0");
        }
    }
    for (&id, b) in &state.bookmarks {
        if b.id != id {
            bail!("bookmark key {id} mismatches inner id {}", b.id);
        }
        let sp = state.spaces.get(&b.space).ok_or_else(|| {
            anyhow!("bookmark {id} references missing space {:?}", b.space)
        })?;
        if b.dtype != sp.dtype {
            bail!(
                "bookmark {id} dtype {:?} mismatches space {:?} dtype {:?}",
                b.dtype,
                sp.name,
                sp.dtype
            );
        }
        if !b.l2_norm.is_finite() || b.l2_norm < 0.0 {
            bail!("bookmark {id} has invalid l2_norm {}", b.l2_norm);
        }
        if !b.quant_scale.is_finite() || b.quant_scale < 0.0 {
            bail!("bookmark {id} has invalid quant_scale {}", b.quant_scale);
        }
        let elems = b.elem_count()?;
        let expected_bytes = b.dtype.encoded_bytes(elems)?;
        if b.payload.byte_len() != expected_bytes {
            bail!(
                "bookmark {id} payload byte_len {} != expected {expected_bytes}",
                b.payload.byte_len()
            );
        }
        validate_sha256_hex(b.payload.sha256())?;
    }
    for t in &state.traces {
        if !state.spaces.contains_key(&t.space) {
            bail!(
                "trace {} references missing space {:?}",
                t.id,
                t.space
            );
        }
        if !t.max_score.is_finite() || !t.min_score.is_finite() {
            bail!(
                "trace {} has non-finite score range (max_score={}, min_score={})",
                t.id,
                t.max_score,
                t.min_score
            );
        }
        if let Some(sha) = &t.raw_blob_sha256 {
            validate_sha256_hex(sha)?;
        }
    }
    Ok(())
}

// ============================================================================
// 8. Persistent BookmarkStore
// ============================================================================

/// Cross-process-locked, atomically persisted store for multi-kind vector bookmarks and
/// compact activation hit traces.
#[derive(Debug, Clone)]
pub struct BookmarkStore {
    store_dir: PathBuf,
    blobs: BlobStore,
    read_only: bool,
}

impl BookmarkStore {
    /// Opens or initializes the bookmark store under `<root>/.tachibana/bookmarks`.
    pub fn open(root: &Path) -> Result<Self> {
        Self::open_at(root.join(".tachibana").join("bookmarks"))
    }

    /// Opens or initializes the bookmark store directly at `store_dir`.
    pub fn open_at(store_dir: impl Into<PathBuf>) -> Result<Self> {
        let store_dir = store_dir.into();
        fs::create_dir_all(&store_dir)
            .with_context(|| format!("creating bookmark store dir {}", store_dir.display()))?;
        let blobs = BlobStore::new(store_dir.join("blobs"));
        fs::create_dir_all(blobs.dir())
            .with_context(|| format!("creating bookmark blobs dir {}", blobs.dir().display()))?;
        let store = Self {
            store_dir,
            blobs,
            read_only: false,
        };
        // Validate existing store.json if present (under lock).
        let _ = store.with_locked_read(|_| Ok(()))?;
        Ok(store)
    }

    /// Opens a bookmark store in strictly read-only mode without creating any files or directories.
    ///
    /// Performs zero `create_dir_all` calls. If `store.lock` already exists, acquires a shared
    /// advisory lock (`LOCK_SH`) without creating it; otherwise reads `store.json` directly
    /// (safe against atomic-rename writers).
    pub fn open_read_only(store_dir: impl Into<PathBuf>) -> Result<Self> {
        let store_dir = store_dir.into();
        let blobs = BlobStore::new(store_dir.join("blobs"));
        let store = Self {
            store_dir,
            blobs,
            read_only: true,
        };
        let _ = store.with_locked_read(|_| Ok(()))?;
        Ok(store)
    }

    /// Root directory of this store (`store.json`, `store.lock`, `blobs/`).
    pub fn store_dir(&self) -> &Path {
        &self.store_dir
    }

    /// Path to `store.json`.
    pub fn store_file(&self) -> PathBuf {
        self.store_dir.join("store.json")
    }

    /// Content-addressed [`BlobStore`] used for `> 64 KiB` overflow and retained raw activations.
    pub fn blobs(&self) -> &BlobStore {
        &self.blobs
    }

    fn lock_file_path(&self) -> PathBuf {
        self.store_dir.join("store.lock")
    }

    fn load_unlocked(&self) -> Result<PersistedStore> {
        let path = self.store_file();
        if !path.exists() {
            return Ok(PersistedStore::default());
        }
        let raw = fs::read_to_string(&path)
            .with_context(|| format!("reading bookmark store {}", path.display()))?;
        if raw.trim().is_empty() {
            return Ok(PersistedStore::default());
        }
        let state: PersistedStore = serde_json::from_str(&raw)
            .with_context(|| format!("parsing bookmark store {}", path.display()))?;
        validate_persisted_state(&state)?;
        Ok(state)
    }

    fn save_unlocked(&self, state: &PersistedStore) -> Result<()> {
        validate_persisted_state(state)?;
        let json = serde_json::to_vec_pretty(state).context("serializing bookmark store")?;
        write_atomic_durable(&self.store_file(), &json)
    }

    fn acquire_flock_exclusive(&self, lock_path: &Path) -> Result<FlockGuard> {
        let lock_file = OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(false)
            .open(lock_path)
            .with_context(|| format!("opening store lock {}", lock_path.display()))?;
        FlockGuard::lock_exclusive(lock_file)
            .with_context(|| format!("locking {}", lock_path.display()))
    }

    fn try_acquire_flock_shared(&self, lock_path: &Path) -> Result<Option<FlockGuard>> {
        match OpenOptions::new().read(true).open(lock_path) {
            Ok(lock_file) => {
                let guard = FlockGuard::lock_shared(lock_file)
                    .with_context(|| format!("shared-locking {}", lock_path.display()))?;
                Ok(Some(guard))
            }
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(None),
            Err(e) => Err(e)
                .with_context(|| format!("opening store lock read-only {}", lock_path.display())),
        }
    }

    fn with_locked_read<T>(&self, f: impl FnOnce(&PersistedStore) -> Result<T>) -> Result<T> {
        let lock_path = self.lock_file_path();
        let mutex = store_path_mutex(&lock_path);
        let _local = mutex.lock().unwrap_or_else(|p| p.into_inner());
        let _flock = if self.read_only {
            self.try_acquire_flock_shared(&lock_path)?
        } else {
            fs::create_dir_all(&self.store_dir)
                .with_context(|| format!("ensuring store dir {}", self.store_dir.display()))?;
            Some(self.acquire_flock_exclusive(&lock_path)?)
        };
        let state = self.load_unlocked()?;
        f(&state)
    }

    fn with_exclusive_lock<T>(&self, f: impl FnOnce() -> Result<T>) -> Result<T> {
        if self.read_only {
            bail!("cannot acquire exclusive write lock on a read-only bookmark store");
        }
        fs::create_dir_all(&self.store_dir)
            .with_context(|| format!("ensuring store dir {}", self.store_dir.display()))?;
        let lock_path = self.lock_file_path();
        let mutex = store_path_mutex(&lock_path);
        let _local = mutex.lock().unwrap_or_else(|p| p.into_inner());
        let _flock = self.acquire_flock_exclusive(&lock_path)?;
        f()
    }

    fn with_locked_write<T>(
        &self,
        f: impl FnOnce(&mut PersistedStore) -> Result<T>,
    ) -> Result<T> {
        if self.read_only {
            bail!("cannot mutate bookmark store opened in read-only mode");
        }
        fs::create_dir_all(&self.store_dir)
            .with_context(|| format!("ensuring store dir {}", self.store_dir.display()))?;
        let lock_path = self.lock_file_path();
        let mutex = store_path_mutex(&lock_path);
        let _local = mutex.lock().unwrap_or_else(|p| p.into_inner());
        let _flock = self.acquire_flock_exclusive(&lock_path)?;
        let mut state = self.load_unlocked()?;
        let out = f(&mut state)?;
        self.save_unlocked(&state)?;
        Ok(out)
    }

    // ---- Spaces --------------------------------------------------------------------------

    /// Registers a new vector space, or idempotently updates metadata of an existing space.
    ///
    /// Rejects conflicting `dimension` or `dtype` changes whenever bookmarks or traces already
    /// exist in that space, preventing silent corruption of stored `vector_bytes`.
    pub fn register_space(&self, spec: VectorSpaceSpec) -> Result<VectorSpace> {
        let name = validate_space_name(&spec.name)?;
        if spec.dimension == 0 {
            bail!("space {name:?} dimension must be > 0");
        }
        self.with_locked_write(|state| {
            let existing_bookmarks = state
                .bookmarks
                .values()
                .filter(|b| b.space == name)
                .count();
            let existing_traces = state.traces.iter().filter(|t| t.space == name).count();

            if let Some(existing) = state.spaces.get_mut(&name) {
                let conflict =
                    existing.dimension != spec.dimension || existing.dtype != spec.dtype;
                if conflict && (existing_bookmarks > 0 || existing_traces > 0) {
                    bail!(
                        "cannot re-register space {name:?} with dimension={} dtype={:?}: \
                         existing space has dimension={} dtype={:?} with {existing_bookmarks} \
                         bookmarks and {existing_traces} traces",
                        spec.dimension,
                        spec.dtype,
                        existing.dimension,
                        existing.dtype
                    );
                }
                existing.dimension = spec.dimension;
                existing.dtype = spec.dtype;
                if spec.model_id.is_some() {
                    existing.model_id = spec.model_id;
                }
                if spec.site.is_some() {
                    existing.site = spec.site;
                }
                if spec.description.is_some() {
                    existing.description = spec.description;
                }
                return Ok(existing.clone());
            }

            let space = VectorSpace {
                name: name.clone(),
                dimension: spec.dimension,
                dtype: spec.dtype,
                model_id: spec.model_id,
                site: spec.site,
                description: spec.description,
                created_at: Utc::now(),
            };
            state.spaces.insert(name, space.clone());
            Ok(space)
        })
    }

    /// Returns a registered space by name.
    pub fn get_space(&self, name: &str) -> Result<Option<VectorSpace>> {
        self.with_locked_read(|state| Ok(state.spaces.get(name).cloned()))
    }

    /// Lists all registered spaces in deterministic name order.
    pub fn list_spaces(&self) -> Result<Vec<VectorSpace>> {
        self.with_locked_read(|state| Ok(state.spaces.values().cloned().collect()))
    }

    /// Deletes a registered space. When `cascade == false`, refuses if bookmarks or traces exist.
    pub fn delete_space(&self, name: &str, cascade: bool) -> Result<bool> {
        self.with_locked_write(|state| {
            if !state.spaces.contains_key(name) {
                return Ok(false);
            }
            let n_bm = state
                .bookmarks
                .values()
                .filter(|b| b.space == name)
                .count();
            let n_tr = state.traces.iter().filter(|t| t.space == name).count();
            if !cascade && (n_bm > 0 || n_tr > 0) {
                bail!(
                    "cannot delete space {name:?} while {n_bm} bookmarks and {n_tr} traces exist \
                     (pass cascade=true to delete them)"
                );
            }
            state.spaces.remove(name);
            state.bookmarks.retain(|_, b| b.space != name);
            state.traces.retain(|t| t.space != name);
            Ok(true)
        })
    }

    // ---- Bookmarks -----------------------------------------------------------------------

    /// Adds a validated, norm-preserving bookmark to a registered space.
    pub fn add_bookmark(&self, req: AddBookmarkRequest) -> Result<VectorBookmark> {
        let label = req.label.trim().to_string();
        if label.is_empty() {
            bail!("bookmark label must be non-empty");
        }
        let tags = normalize_tags(req.tags);

        self.with_locked_write(|state| {
            let space = state
                .spaces
                .get(&req.space)
                .ok_or_else(|| anyhow!("unregistered space {:?}", req.space))?
                .clone();

            let shape = match req.shape {
                Some(s) => s,
                None => match req.kind {
                    BookmarkKind::Vector
                    | BookmarkKind::SparseFeature
                    | BookmarkKind::Prototype => vec![space.dimension],
                    BookmarkKind::GramMatrix => vec![space.dimension, space.dimension],
                    BookmarkKind::Subspace => {
                        bail!("Subspace bookmark requires explicit shape [rank, dim]")
                    }
                },
            };

            validate_shape_and_values(req.kind, &shape, &req.values, space.dimension)?;
            let encoded = encode_values(&req.values, space.dtype)?;
            let payload = PayloadStorage::store(&encoded.bytes, &self.blobs)?;

            let id = state.next_bookmark_id;
            state.next_bookmark_id = id
                .checked_add(1)
                .ok_or_else(|| anyhow!("bookmark id u32 space exhausted"))?;
            let now = Utc::now();

            let bookmark = VectorBookmark {
                id,
                space: space.name,
                label,
                kind: req.kind,
                dtype: space.dtype,
                shape,
                l2_norm: encoded.l2_norm,
                quant_scale: encoded.quant_scale,
                payload,
                tags,
                metadata: req.metadata,
                created_at: now,
                updated_at: now,
            };
            state.bookmarks.insert(id, bookmark.clone());
            Ok(bookmark)
        })
    }

    /// Retrieves a single bookmark by ID.
    pub fn get_bookmark(&self, id: u32) -> Result<Option<VectorBookmark>> {
        self.with_locked_read(|state| Ok(state.bookmarks.get(&id).cloned()))
    }

    /// Lists bookmarks, optionally filtered by space and [`BookmarkFilter`].
    pub fn list_bookmarks(
        &self,
        space: Option<&str>,
        filter: Option<&BookmarkFilter>,
    ) -> Result<Vec<VectorBookmark>> {
        self.with_locked_read(|state| {
            let mut out = Vec::new();
            for b in state.bookmarks.values() {
                if let Some(sp) = space {
                    if b.space != sp {
                        continue;
                    }
                }
                if let Some(flt) = filter {
                    if !flt.matches(b) {
                        continue;
                    }
                }
                out.push(b.clone());
            }
            Ok(out)
        })
    }

    /// Replaces the tag set of an existing bookmark (unlimited tags, deduplicated & sorted).
    pub fn update_bookmark_tags(&self, id: u32, tags: Vec<String>) -> Result<VectorBookmark> {
        let tags = normalize_tags(tags);
        self.with_locked_write(|state| {
            let bm = state
                .bookmarks
                .get_mut(&id)
                .ok_or_else(|| anyhow!("bookmark {id} not found"))?;
            bm.tags = tags;
            bm.updated_at = Utc::now();
            Ok(bm.clone())
        })
    }

    /// Deletes a bookmark by ID; returns `true` if it existed.
    pub fn delete_bookmark(&self, id: u32) -> Result<bool> {
        self.with_locked_write(|state| Ok(state.bookmarks.remove(&id).is_some()))
    }

    /// Decodes a bookmark's payload (inline or SHA-256-verified blob) back into `Vec<f32>`
    /// with true magnitude restored via `l2_norm`.
    pub fn decode_bookmark(&self, bookmark: &VectorBookmark) -> Result<Vec<f32>> {
        let raw = bookmark.payload.load(&self.blobs)?;
        let elems = bookmark.elem_count()?;
        decode_values(
            &raw,
            bookmark.dtype,
            elems,
            bookmark.l2_norm,
            bookmark.quant_scale,
        )
    }

    /// Looks up a bookmark by ID and decodes its `f32` values.
    pub fn decode_bookmark_by_id(&self, id: u32) -> Result<(VectorBookmark, Vec<f32>)> {
        let bm = self
            .get_bookmark(id)?
            .ok_or_else(|| anyhow!("bookmark {id} not found"))?;
        let vals = self.decode_bookmark(&bm)?;
        Ok((bm, vals))
    }

    // ---- Analytics: Pairwise Comparison, Neighbors, Similarity Matrix, 2D PCA ------------

    /// Computes kind-aware similarity or energy between two bookmarks in the same space.
    pub fn compare_bookmarks(
        &self,
        id_a: u32,
        id_b: u32,
        metric: SimilarityMetric,
    ) -> Result<f64> {
        let (a, b, dim) = self.with_locked_read(|state| {
            let a = state
                .bookmarks
                .get(&id_a)
                .ok_or_else(|| anyhow!("bookmark {id_a} not found"))?
                .clone();
            let b = state
                .bookmarks
                .get(&id_b)
                .ok_or_else(|| anyhow!("bookmark {id_b} not found"))?
                .clone();
            if a.space != b.space {
                bail!(
                    "cannot compare bookmarks from different spaces ({:?} vs {:?})",
                    a.space,
                    b.space
                );
            }
            let dim = state
                .spaces
                .get(&a.space)
                .ok_or_else(|| anyhow!("space {:?} not found", a.space))?
                .dimension;
            Ok((a, b, dim))
        })?;

        let vals_a = self.decode_bookmark(&a)?;
        let vals_b = self.decode_bookmark(&b)?;
        score_bookmark_pair(a.kind, &a.shape, &vals_a, b.kind, &b.shape, &vals_b, dim, metric)
    }

    /// Finds top-`k` nearest bookmarks in `space`, optionally filtered by `min_score` and tags.
    pub fn neighbors(
        &self,
        space: &str,
        query: &NeighborQuery,
        metric: SimilarityMetric,
        top_k: usize,
        min_score: Option<f64>,
        filter: Option<&BookmarkFilter>,
    ) -> Result<Vec<BookmarkNeighbor>> {
        if let Some(ms) = min_score {
            if !ms.is_finite() {
                bail!("min_score must be finite (got {ms})");
            }
        }

        let (dim, query_bookmark, candidates) = self.with_locked_read(|state| {
            let sp = state
                .spaces
                .get(space)
                .ok_or_else(|| anyhow!("unregistered space {space:?}"))?;
            let qbm = match query {
                NeighborQuery::BookmarkId { id } => {
                    let b = state
                        .bookmarks
                        .get(id)
                        .ok_or_else(|| anyhow!("query bookmark {id} not found"))?;
                    if b.space != space {
                        bail!(
                            "query bookmark {id} belongs to space {:?}, not {space:?}",
                            b.space
                        );
                    }
                    Some(b.clone())
                }
                NeighborQuery::Vector { vector } => {
                    if vector.len() != sp.dimension {
                        bail!(
                            "query vector length {} != space {space:?} dimension {}",
                            vector.len(),
                            sp.dimension
                        );
                    }
                    let _ = validate_finite_and_norm(vector)?;
                    None
                }
            };

            let exclude_id = qbm.as_ref().map(|b| b.id);
            let mut cands = Vec::new();
            for b in state.bookmarks.values() {
                if b.space != space {
                    continue;
                }
                if exclude_id == Some(b.id) {
                    continue;
                }
                if let Some(flt) = filter {
                    if !flt.matches(b) {
                        continue;
                    }
                }
                cands.push(b.clone());
            }
            Ok((sp.dimension, qbm, cands))
        })?;

        if top_k == 0 || candidates.is_empty() {
            return Ok(Vec::new());
        }

        let query_bm_vals = match &query_bookmark {
            Some(b) => Some(self.decode_bookmark(b)?),
            None => None,
        };

        let mut scored = Vec::with_capacity(candidates.len());
        for cand in candidates {
            let cand_vals = self.decode_bookmark(&cand)?;
            let score = match (query, &query_bookmark, &query_bm_vals) {
                (NeighborQuery::Vector { vector }, _, _) => {
                    score_vector_against_bookmark(vector, cand.kind, &cand.shape, &cand_vals, dim, metric)?
                }
                (NeighborQuery::BookmarkId { .. }, Some(qbm), Some(qvals)) => score_bookmark_pair(
                    qbm.kind,
                    &qbm.shape,
                    qvals,
                    cand.kind,
                    &cand.shape,
                    &cand_vals,
                    dim,
                    metric,
                )?,
                _ => unreachable!(),
            };
            if let Some(thresh) = min_score {
                if score < thresh {
                    continue;
                }
            }
            scored.push(BookmarkNeighbor {
                bookmark_id: cand.id,
                label: cand.label,
                kind: cand.kind,
                score,
                l2_norm: cand.l2_norm,
                tags: cand.tags,
            });
        }

        scored.sort_by(|a, b| {
            b.score
                .total_cmp(&a.score)
                .then_with(|| a.bookmark_id.cmp(&b.bookmark_id))
        });
        scored.truncate(top_k);
        Ok(scored)
    }

    /// Computes the symmetric `N x N` pairwise similarity/energy matrix for bookmarks in `space`.
    pub fn similarity_matrix(
        &self,
        space: &str,
        metric: SimilarityMetric,
        filter: Option<&BookmarkFilter>,
    ) -> Result<SimilarityMatrixReport> {
        let (dim, bookmarks) = self.with_locked_read(|state| {
            let sp = state
                .spaces
                .get(space)
                .ok_or_else(|| anyhow!("unregistered space {space:?}"))?;
            let mut bms = Vec::new();
            for b in state.bookmarks.values() {
                if b.space != space {
                    continue;
                }
                if let Some(flt) = filter {
                    if !flt.matches(b) {
                        continue;
                    }
                }
                bms.push(b.clone());
            }
            Ok((sp.dimension, bms))
        })?;

        let n = bookmarks.len();
        let mut decoded = Vec::with_capacity(n);
        for b in &bookmarks {
            decoded.push(self.decode_bookmark(b)?);
        }

        let mut matrix = vec![vec![0.0f64; n]; n];
        for i in 0..n {
            let diag = score_bookmark_pair(
                bookmarks[i].kind,
                &bookmarks[i].shape,
                &decoded[i],
                bookmarks[i].kind,
                &bookmarks[i].shape,
                &decoded[i],
                dim,
                metric,
            )?;
            matrix[i][i] = diag;
            for j in (i + 1)..n {
                let s = score_bookmark_pair(
                    bookmarks[i].kind,
                    &bookmarks[i].shape,
                    &decoded[i],
                    bookmarks[j].kind,
                    &bookmarks[j].shape,
                    &decoded[j],
                    dim,
                    metric,
                )?;
                matrix[i][j] = s;
                matrix[j][i] = s;
            }
        }

        Ok(SimilarityMatrixReport {
            space: space.to_string(),
            metric,
            bookmark_ids: bookmarks.iter().map(|b| b.id).collect(),
            labels: bookmarks.iter().map(|b| b.label.clone()).collect(),
            kinds: bookmarks.iter().map(|b| b.kind).collect(),
            matrix,
        })
    }

    /// Deterministic 2D PCA over mean-centered vector-like bookmarks in `space`, with safe
    /// fallback for `N < 2`.
    pub fn project_2d(
        &self,
        space: &str,
        filter: Option<&BookmarkFilter>,
    ) -> Result<Pca2dReport> {
        let (dim, bookmarks) = self.with_locked_read(|state| {
            let sp = state
                .spaces
                .get(space)
                .ok_or_else(|| anyhow!("unregistered space {space:?}"))?;
            let mut bms = Vec::new();
            for b in state.bookmarks.values() {
                if b.space != space {
                    continue;
                }
                if let Some(flt) = filter {
                    if !flt.matches(b) {
                        continue;
                    }
                }
                bms.push(b.clone());
            }
            Ok((sp.dimension, bms))
        })?;

        let mut vec_bms = Vec::new();
        let mut skipped_non_vector = 0usize;
        for b in bookmarks {
            if b.kind.is_vector_like() {
                vec_bms.push(b);
            } else {
                skipped_non_vector += 1;
            }
        }

        let n = vec_bms.len();
        if n == 0 {
            return Ok(Pca2dReport {
                space: space.to_string(),
                dimension: dim,
                points: Vec::new(),
                explained_variance_ratio: [0.0, 0.0],
                total_variance: 0.0,
                skipped_non_vector,
            });
        }
        if n == 1 {
            let b = &vec_bms[0];
            return Ok(Pca2dReport {
                space: space.to_string(),
                dimension: dim,
                points: vec![Pca2dPoint {
                    bookmark_id: b.id,
                    label: b.label.clone(),
                    kind: b.kind,
                    x: 0.0,
                    y: 0.0,
                    tags: b.tags.clone(),
                }],
                explained_variance_ratio: [0.0, 0.0],
                total_variance: 0.0,
                skipped_non_vector,
            });
        }

        let mut rows: Vec<Vec<f64>> = Vec::with_capacity(n);
        let mut mean = vec![0.0f64; dim];
        for b in &vec_bms {
            let v = self.decode_bookmark(b)?;
            let row: Vec<f64> = v.iter().map(|&x| x as f64).collect();
            for j in 0..dim {
                mean[j] += row[j];
            }
            rows.push(row);
        }
        for m in &mut mean {
            *m /= n as f64;
        }
        let mut total_sq = 0.0f64;
        for row in &mut rows {
            for j in 0..dim {
                row[j] -= mean[j];
                total_sq += row[j] * row[j];
            }
        }
        let denom = (n - 1) as f64;
        let total_variance = total_sq / denom;

        if total_variance <= 1e-18 {
            let points = vec_bms
                .iter()
                .map(|b| Pca2dPoint {
                    bookmark_id: b.id,
                    label: b.label.clone(),
                    kind: b.kind,
                    x: 0.0,
                    y: 0.0,
                    tags: b.tags.clone(),
                })
                .collect();
            return Ok(Pca2dReport {
                space: space.to_string(),
                dimension: dim,
                points,
                explained_variance_ratio: [0.0, 0.0],
                total_variance: 0.0,
                skipped_non_vector,
            });
        }

        let (pc0, pc1, eig0, eig1) = compute_top2_pcs(&rows, dim, denom);

        let explained = [
            (eig0.max(0.0) / total_variance).clamp(0.0, 1.0),
            (eig1.max(0.0) / total_variance).clamp(0.0, 1.0),
        ];

        let mut points = Vec::with_capacity(n);
        for (i, b) in vec_bms.iter().enumerate() {
            let x: f64 = rows[i].iter().zip(pc0.iter()).map(|(a, c)| a * c).sum();
            let y: f64 = if let Some(ref c1) = pc1 {
                rows[i].iter().zip(c1.iter()).map(|(a, c)| a * c).sum()
            } else {
                0.0
            };
            points.push(Pca2dPoint {
                bookmark_id: b.id,
                label: b.label.clone(),
                kind: b.kind,
                x,
                y,
                tags: b.tags.clone(),
            });
        }

        Ok(Pca2dReport {
            space: space.to_string(),
            dimension: dim,
            points,
            explained_variance_ratio: explained,
            total_variance,
            skipped_non_vector,
        })
    }

    // ---- Activation Hit Traces -----------------------------------------------------------

    /// Scores `req.activation` against all bookmarks in `req.space`, encoding both `top_hits`
    /// (highest positive) and `bottom_hits` (most negative/suppressing) as compact 6-byte
    /// records, and optionally persists the trace and raw activation blob.
    pub fn trace_hits(&self, req: TraceHitsRequest) -> Result<ActivationTrace> {
        if self.read_only && (req.persist || req.retain_raw_activation) {
            bail!("cannot persist trace or raw activation blob on a read-only bookmark store");
        }
        if req.event_id.trim().is_empty() {
            bail!("trace event_id must be non-empty");
        }
        let _ = validate_finite_and_norm(&req.activation)?;

        let (dim, bookmarks) = self.with_locked_read(|state| {
            let sp = state
                .spaces
                .get(&req.space)
                .ok_or_else(|| anyhow!("unregistered space {:?}", req.space))?;
            if req.activation.len() != sp.dimension {
                bail!(
                    "activation length {} != space {:?} dimension {}",
                    req.activation.len(),
                    sp.name,
                    sp.dimension
                );
            }
            let mut bms = Vec::new();
            for b in state.bookmarks.values() {
                if b.space != req.space {
                    continue;
                }
                if let Some(ref flt) = req.filter {
                    if !flt.matches(b) {
                        continue;
                    }
                }
                bms.push(b.clone());
            }
            Ok((sp.dimension, bms))
        })?;

        let mut all_hits: Vec<(u32, f64)> = Vec::with_capacity(bookmarks.len());
        let mut max_score = f64::NEG_INFINITY;
        let mut min_score = f64::INFINITY;

        for bm in &bookmarks {
            let vals = self.decode_bookmark(bm)?;
            let score = score_vector_against_bookmark(
                &req.activation,
                bm.kind,
                &bm.shape,
                &vals,
                dim,
                req.metric,
            )?;
            if !score.is_finite() {
                bail!("non-finite score computed for bookmark {}", bm.id);
            }
            if score > max_score {
                max_score = score;
            }
            if score < min_score {
                min_score = score;
            }
            all_hits.push((bm.id, score));
        }

        let (max_f32, min_f32) = if all_hits.is_empty() {
            (0.0f32, 0.0f32)
        } else {
            let max_f32 = max_score as f32;
            let min_f32 = min_score as f32;
            if !max_f32.is_finite() || !min_f32.is_finite() {
                bail!(
                    "trace score range overflows f32 (max_score={max_score}, min_score={min_score})"
                );
            }
            (max_f32, min_f32)
        };

        let mut desc = all_hits.clone();
        desc.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        let top_hits: Vec<BookmarkHit> = desc
            .into_iter()
            .take(req.top_k)
            .map(|(bookmark_id, s)| BookmarkHit {
                bookmark_id,
                score: s as f32,
            })
            .collect();

        let mut asc = all_hits;
        asc.sort_by(|a, b| a.1.total_cmp(&b.1).then_with(|| a.0.cmp(&b.0)));
        let bottom_hits: Vec<BookmarkHit> = asc
            .into_iter()
            .take(req.bottom_k)
            .map(|(bookmark_id, s)| BookmarkHit {
                bookmark_id,
                score: s as f32,
            })
            .collect();

        let top_hits_hex = hex::encode(encode_hit_records(&top_hits)?);
        let bottom_hits_hex = hex::encode(encode_hit_records(&bottom_hits)?);

        let raw_activation_bytes = if req.retain_raw_activation {
            let mut raw = Vec::with_capacity(req.activation.len() * 4);
            for &v in &req.activation {
                raw.extend_from_slice(&v.to_le_bytes());
            }
            Some(raw)
        } else {
            None
        };

        let mut trace = ActivationTrace {
            id: 0,
            space: req.space,
            event_id: req.event_id,
            prompt_sha256: req.prompt_sha256,
            pooling: req.pooling,
            metric: req.metric,
            evaluated_bookmarks: bookmarks.len(),
            max_score: max_f32,
            min_score: min_f32,
            top_hits_hex,
            bottom_hits_hex,
            raw_blob_sha256: None,
            created_at: Utc::now(),
        };

        if req.persist {
            trace = self.with_locked_write(|state| {
                if !state.spaces.contains_key(&trace.space) {
                    bail!("unregistered space {:?}", trace.space);
                }
                let id = state.next_trace_id;
                let next_id = id
                    .checked_add(1)
                    .ok_or_else(|| anyhow!("trace id u64 space exhausted"))?;
                if let Some(ref raw) = raw_activation_bytes {
                    trace.raw_blob_sha256 = Some(self.blobs.put(raw)?);
                }
                state.next_trace_id = next_id;
                trace.id = id;
                state.traces.push(trace.clone());
                Ok(trace)
            })?;
        } else if let Some(ref raw) = raw_activation_bytes {
            trace.raw_blob_sha256 = Some(self.with_exclusive_lock(|| self.blobs.put(raw))?);
        }

        Ok(trace)
    }

    /// Lists persisted activation traces (newest first if `limit` is provided, otherwise in ID order).
    pub fn list_traces(
        &self,
        space: Option<&str>,
        limit: Option<usize>,
    ) -> Result<Vec<ActivationTrace>> {
        self.with_locked_read(|state| {
            let mut out: Vec<ActivationTrace> = state
                .traces
                .iter()
                .filter(|t| match space {
                    None => true,
                    Some(s) => t.space == s,
                })
                .cloned()
                .collect();
            if let Some(lim) = limit {
                if out.len() > lim {
                    let start = out.len() - lim;
                    out = out.split_off(start);
                }
            }
            Ok(out)
        })
    }

    /// Retrieves one persisted activation trace by ID.
    pub fn get_trace(&self, id: u64) -> Result<Option<ActivationTrace>> {
        self.with_locked_read(|state| Ok(state.traces.iter().find(|t| t.id == id).cloned()))
    }

    // ---- Lossless Bundle Export / Import & Maintenance -----------------------------------

    /// Exports spaces, bookmarks, traces, and all referenced `BlobStore` artifacts into a
    /// self-contained lossless [`BookmarkBundle`].
    pub fn export_bundle(&self, space_filter: Option<&str>) -> Result<BookmarkBundle> {
        let (spaces, bookmarks, traces) = self.with_locked_read(|state| {
            if let Some(sp) = space_filter {
                if !state.spaces.contains_key(sp) {
                    bail!("cannot export unregistered space {sp:?}");
                }
            }
            let spaces: Vec<VectorSpace> = state
                .spaces
                .values()
                .filter(|s| match space_filter {
                    None => true,
                    Some(f) => s.name == f,
                })
                .cloned()
                .collect();
            let bookmarks: Vec<VectorBookmark> = state
                .bookmarks
                .values()
                .filter(|b| match space_filter {
                    None => true,
                    Some(f) => b.space == f,
                })
                .cloned()
                .collect();
            let traces: Vec<ActivationTrace> = state
                .traces
                .iter()
                .filter(|t| match space_filter {
                    None => true,
                    Some(f) => t.space == f,
                })
                .cloned()
                .collect();
            Ok((spaces, bookmarks, traces))
        })?;

        let mut needed_blobs = BTreeSet::new();
        for b in &bookmarks {
            if let PayloadStorage::Blob { sha256, .. } = &b.payload {
                needed_blobs.insert(sha256.clone());
            }
        }
        for t in &traces {
            if let Some(sha) = &t.raw_blob_sha256 {
                needed_blobs.insert(sha.clone());
            }
        }

        let mut blobs = BTreeMap::new();
        for sha in needed_blobs {
            let bytes = self.blobs.get(&sha)?;
            blobs.insert(sha, hex::encode(bytes));
        }

        Ok(BookmarkBundle {
            schema: SCHEMA_BOOKMARK_BUNDLE.to_string(),
            exported_at: Utc::now(),
            spaces,
            bookmarks,
            traces,
            blobs,
        })
    }

    /// Exports a lossless bundle atomically to `path` as pretty-printed JSON.
    pub fn export_bundle_to_file(
        &self,
        path: &Path,
        space_filter: Option<&str>,
    ) -> Result<BookmarkBundle> {
        let bundle = self.export_bundle(space_filter)?;
        let json = serde_json::to_vec_pretty(&bundle).context("serializing bookmark bundle")?;
        write_atomic_durable(path, &json)?;
        Ok(bundle)
    }

    /// Imports a [`BookmarkBundle`] losslessly, verifying every blob SHA-256, space
    /// compatibility, and payload digest before writing any blobs or mutating store state.
    pub fn import_bundle(
        &self,
        bundle: &BookmarkBundle,
        mode: ImportMode,
    ) -> Result<ImportReport> {
        if self.read_only {
            bail!("cannot import bundle into a read-only bookmark store");
        }
        if bundle.schema != SCHEMA_BOOKMARK_BUNDLE {
            bail!(
                "unsupported bundle schema {:?}, expected {SCHEMA_BOOKMARK_BUNDLE:?}",
                bundle.schema
            );
        }

        // Pre-validate every bundled blob in memory before touching disk or store state.
        let mut decoded_blobs: BTreeMap<String, Vec<u8>> = BTreeMap::new();
        for (sha, hex_data) in &bundle.blobs {
            validate_sha256_hex(sha)?;
            let bytes = hex::decode(hex_data)
                .with_context(|| format!("decoding bundle blob hex for {sha}"))?;
            let actual = sha256_hex(&bytes);
            if actual != *sha {
                bail!("bundle blob integrity mismatch for {sha}: actual sha256 {actual}");
            }
            decoded_blobs.insert(sha.clone(), bytes);
        }

        // Build lookup of bundle spaces.
        let mut bundle_spaces: BTreeMap<String, VectorSpace> = BTreeMap::new();
        for sp in &bundle.spaces {
            let name = validate_space_name(&sp.name)?;
            if sp.dimension == 0 {
                bail!("bundle space {name:?} has dimension 0");
            }
            if bundle_spaces.insert(name.clone(), sp.clone()).is_some() {
                bail!("bundle contains duplicate space {name:?}");
            }
        }

        // Validate bookmark uniqueness and all self-contained bookmark payloads in memory.
        let mut seen_bundle_bm_ids = BTreeSet::new();
        for b in &bundle.bookmarks {
            if !seen_bundle_bm_ids.insert(b.id) {
                bail!("bundle contains duplicate bookmark id {}", b.id);
            }
            let sp = bundle_spaces.get(&b.space).ok_or_else(|| {
                anyhow!(
                    "bundle bookmark {} references space {:?} not in bundle.spaces",
                    b.id,
                    b.space
                )
            })?;
            if b.dtype != sp.dtype {
                bail!(
                    "bundle bookmark {} dtype {:?} mismatches space {:?} dtype {:?}",
                    b.id,
                    b.dtype,
                    sp.name,
                    sp.dtype
                );
            }
            match &b.payload {
                PayloadStorage::Inline {
                    data_hex,
                    byte_len,
                    sha256,
                } => {
                    validate_sha256_hex(sha256)?;
                    let bytes = hex::decode(data_hex).with_context(|| {
                        format!("decoding inline hex for bundle bookmark {}", b.id)
                    })?;
                    if bytes.len() != *byte_len || sha256_hex(&bytes) != *sha256 {
                        bail!("bundle bookmark {} inline payload integrity mismatch", b.id);
                    }
                    let elems = b.elem_count()?;
                    let values = decode_values(&bytes, b.dtype, elems, b.l2_norm, b.quant_scale)?;
                    validate_shape_structural(b.kind, &b.shape, &values, sp.dimension)?;
                }
                PayloadStorage::Blob { sha256, byte_len } => {
                    validate_sha256_hex(sha256)?;
                    if let Some(b_bytes) = decoded_blobs.get(sha256) {
                        if b_bytes.len() != *byte_len {
                            bail!(
                                "bundle bookmark {} blob {sha256} byte_len mismatch ({} != {byte_len})",
                                b.id,
                                b_bytes.len()
                            );
                        }
                        let elems = b.elem_count()?;
                        let values =
                            decode_values(b_bytes, b.dtype, elems, b.l2_norm, b.quant_scale)?;
                        validate_shape_structural(b.kind, &b.shape, &values, sp.dimension)?;
                    }
                }
            }
        }

        // Validate every trace inside the bundle in memory.
        for t in &bundle.traces {
            if !bundle_spaces.contains_key(&t.space) {
                bail!(
                    "bundle trace {} references space {:?} not in bundle.spaces",
                    t.id,
                    t.space
                );
            }
            if !t.max_score.is_finite() || !t.min_score.is_finite() {
                bail!(
                    "bundle trace {} has non-finite score range (max_score={}, min_score={})",
                    t.id,
                    t.max_score,
                    t.min_score
                );
            }
            let _ = t.top_hits()?;
            let _ = t.bottom_hits()?;
            if let Some(sha) = &t.raw_blob_sha256 {
                validate_sha256_hex(sha)?;
            }
        }

        self.with_locked_write(|state| {
            // Verify any blob references not embedded in `bundle.blobs` under the exclusive lock
            // so concurrent `gc_blobs` cannot race them, and BEFORE writing any new blobs.
            for b in &bundle.bookmarks {
                if let PayloadStorage::Blob { sha256, byte_len } = &b.payload {
                    if !decoded_blobs.contains_key(sha256) {
                        if !self.blobs.contains(sha256)? {
                            bail!(
                                "bundle bookmark {} references missing blob {sha256}",
                                b.id
                            );
                        }
                        let bytes = self.blobs.get(sha256)?;
                        if bytes.len() != *byte_len {
                            bail!(
                                "bundle bookmark {} blob {sha256} byte_len mismatch ({} != {byte_len})",
                                b.id,
                                bytes.len()
                            );
                        }
                        let sp = &bundle_spaces[&b.space];
                        let elems = b.elem_count()?;
                        let values =
                            decode_values(&bytes, b.dtype, elems, b.l2_norm, b.quant_scale)?;
                        validate_shape_structural(b.kind, &b.shape, &values, sp.dimension)?;
                    }
                }
            }
            for t in &bundle.traces {
                if let Some(sha) = &t.raw_blob_sha256 {
                    if !decoded_blobs.contains_key(sha) {
                        if !self.blobs.contains(sha)? {
                            bail!("bundle trace {} references missing raw blob {sha}", t.id);
                        }
                        let _ = self.blobs.get(sha)?;
                    }
                }
            }

            let mut next_state = if mode == ImportMode::Replace {
                PersistedStore::default()
            } else {
                state.clone()
            };

            // Validate space compatibility with existing state before mutating or writing blobs.
            for (name, sp) in &bundle_spaces {
                if let Some(existing) = next_state.spaces.get(name) {
                    let conflict =
                        existing.dimension != sp.dimension || existing.dtype != sp.dtype;
                    let has_items = next_state.bookmarks.values().any(|b| b.space == *name)
                        || next_state.traces.iter().any(|t| t.space == *name);
                    if conflict && has_items {
                        bail!(
                            "cannot import space {name:?} (dim={}, dtype={:?}) over incompatible \
                             populated space (dim={}, dtype={:?})",
                            sp.dimension,
                            sp.dtype,
                            existing.dimension,
                            existing.dtype
                        );
                    }
                }
            }

            for (name, sp) in &bundle_spaces {
                next_state.spaces.insert(name.clone(), sp.clone());
            }

            let mut id_map = BTreeMap::new();
            for b in &bundle.bookmarks {
                let target_id = if !next_state.bookmarks.contains_key(&b.id) && b.id > 0 {
                    b.id
                } else {
                    let mut next = next_state.next_bookmark_id.max(1);
                    while next_state.bookmarks.contains_key(&next) {
                        next = next
                            .checked_add(1)
                            .ok_or_else(|| anyhow!("bookmark id u32 space exhausted"))?;
                    }
                    next
                };
                id_map.insert(b.id, target_id);
                let mut cloned = b.clone();
                cloned.id = target_id;
                cloned.tags = normalize_tags(cloned.tags);
                next_state.bookmarks.insert(target_id, cloned);
                if target_id >= next_state.next_bookmark_id {
                    next_state.next_bookmark_id = target_id
                        .checked_add(1)
                        .ok_or_else(|| anyhow!("bookmark id u32 space exhausted"))?;
                }
            }

            let mut used_trace_ids: BTreeSet<u64> =
                next_state.traces.iter().map(|x| x.id).collect();
            for t in &bundle.traces {
                let mut cloned = t.clone();
                // Remap bookmark IDs inside compact 6-byte hit records (dropping unmapped IDs).
                cloned.top_hits_hex = remap_hits_hex(&cloned.top_hits_hex, &id_map)?;
                cloned.bottom_hits_hex = remap_hits_hex(&cloned.bottom_hits_hex, &id_map)?;
                let target_trace_id = if cloned.id > 0 && !used_trace_ids.contains(&cloned.id) {
                    cloned.id
                } else {
                    let mut next = next_state.next_trace_id.max(1);
                    while used_trace_ids.contains(&next) {
                        next = next
                            .checked_add(1)
                            .ok_or_else(|| anyhow!("trace id u64 space exhausted"))?;
                    }
                    next
                };
                used_trace_ids.insert(target_trace_id);
                cloned.id = target_trace_id;
                if target_trace_id >= next_state.next_trace_id {
                    next_state.next_trace_id = target_trace_id
                        .checked_add(1)
                        .ok_or_else(|| anyhow!("trace id u64 space exhausted"))?;
                }
                next_state.traces.push(cloned);
            }

            validate_persisted_state(&next_state)?;

            // All validations & ID allocations succeeded — now write verified blobs under the
            // exclusive lock so `gc_blobs` cannot race and failures leave zero orphan blobs.
            let mut blobs_written = 0usize;
            for (sha, bytes) in &decoded_blobs {
                if !self.blobs.contains(sha)? {
                    let stored = self.blobs.put(bytes)?;
                    debug_assert_eq!(&stored, sha);
                    blobs_written += 1;
                }
            }

            *state = next_state;

            Ok(ImportReport {
                spaces_imported: bundle_spaces.len(),
                bookmarks_imported: bundle.bookmarks.len(),
                traces_imported: bundle.traces.len(),
                blobs_written,
                bookmark_id_map: id_map,
            })
        })
    }

    /// Reads a JSON bundle file from `path` and imports it via [`Self::import_bundle`].
    pub fn import_bundle_from_file(
        &self,
        path: &Path,
        mode: ImportMode,
    ) -> Result<ImportReport> {
        let raw = fs::read_to_string(path)
            .with_context(|| format!("reading bookmark bundle {}", path.display()))?;
        let bundle: BookmarkBundle = serde_json::from_str(&raw)
            .with_context(|| format!("parsing bookmark bundle {}", path.display()))?;
        self.import_bundle(&bundle, mode)
    }

    /// Deletes unreferenced `<sha256>.bin` files from `blobs/`, returning the count removed.
    /// Runs under the exclusive store lock so no writer can attach a blob mid-GC.
    pub fn gc_blobs(&self) -> Result<usize> {
        self.with_exclusive_lock(|| {
            let state = self.load_unlocked()?;
            let mut live = BTreeSet::new();
            for b in state.bookmarks.values() {
                if let PayloadStorage::Blob { sha256, .. } = &b.payload {
                    live.insert(sha256.clone());
                }
            }
            for t in &state.traces {
                if let Some(sha) = &t.raw_blob_sha256 {
                    live.insert(sha.clone());
                }
            }
            let mut removed = 0usize;
            for id in self.blobs.list_ids()? {
                if !live.contains(&id) && self.blobs.delete(&id)? {
                    removed += 1;
                }
            }
            Ok(removed)
        })
    }

    /// Performs an end-to-end integrity audit of `store.json`, all inline & external blobs,
    /// and all trace hit tables.
    pub fn verify_integrity(&self) -> Result<IntegrityReport> {
        self.with_locked_read(|state| {
            let mut verified_blobs = BTreeSet::new();
            for b in state.bookmarks.values() {
                let raw = b.payload.load(&self.blobs)?;
                if let PayloadStorage::Blob { sha256, .. } = &b.payload {
                    verified_blobs.insert(sha256.clone());
                }
                let elems = b.elem_count()?;
                let vals = decode_values(&raw, b.dtype, elems, b.l2_norm, b.quant_scale)?;
                let sp = &state.spaces[&b.space];
                validate_shape_structural(b.kind, &b.shape, &vals, sp.dimension)?;
            }
            for t in &state.traces {
                let _ = t.top_hits()?;
                let _ = t.bottom_hits()?;
                if let Some(sha) = &t.raw_blob_sha256 {
                    let _ = self.blobs.get(sha)?;
                    verified_blobs.insert(sha.clone());
                }
            }
            Ok(IntegrityReport {
                spaces: state.spaces.len(),
                bookmarks: state.bookmarks.len(),
                traces: state.traces.len(),
                blobs_verified: verified_blobs.len(),
            })
        })
    }
}

fn remap_hits_hex(hex_str: &str, id_map: &BTreeMap<u32, u32>) -> Result<String> {
    if hex_str.is_empty() {
        return Ok(String::new());
    }
    let bytes = hex::decode(hex_str).context("decoding hit table hex")?;
    let hits = decode_hit_records(&bytes)?;
    let remapped: Vec<BookmarkHit> = hits
        .into_iter()
        .filter_map(|mut h| {
            let mapped = *id_map.get(&h.bookmark_id)?;
            h.bookmark_id = mapped;
            Some(h)
        })
        .collect();
    Ok(hex::encode(encode_hit_records(&remapped)?))
}

// ============================================================================
// 9. Deterministic Top-2 PCA Helper (Primal Jacobi / Dual Gram Jacobi / Power)
// ============================================================================

fn canonicalize_sign(v: &mut [f64]) {
    let mut best_abs = 0.0f64;
    let mut best_val = 0.0f64;
    for &x in v.iter() {
        let a = x.abs();
        if a > best_abs {
            best_abs = a;
            best_val = x;
        }
    }
    if best_val < 0.0 {
        for x in v.iter_mut() {
            *x = -*x;
        }
    }
}

fn compute_top2_pcs(
    centered: &[Vec<f64>],
    dim: usize,
    denom: f64,
) -> (Vec<f64>, Option<Vec<f64>>, f64, f64) {
    let n = centered.len();
    if dim == 1 {
        let var: f64 = centered.iter().map(|r| r[0] * r[0]).sum::<f64>() / denom;
        return (vec![1.0], None, var, 0.0);
    }

    let cancel = AtomicBool::new(false);

    // Primal covariance Jacobi when dim <= n and dim <= 256.
    if dim <= n && dim <= 256 {
        let mut cov = vec![0.0f64; dim * dim];
        for row in centered {
            for i in 0..dim {
                let ri = row[i];
                for j in i..dim {
                    cov[i * dim + j] += ri * row[j];
                }
            }
        }
        for i in 0..dim {
            for j in i..dim {
                let v = cov[i * dim + j] / denom;
                cov[i * dim + j] = v;
                cov[j * dim + i] = v;
            }
        }
        if let Some((vals, vecs)) = jacobi_eigh(&cov, dim, &cancel) {
            let mut pc0 = vecs[0].clone();
            canonicalize_sign(&mut pc0);
            let mut pc1 = vecs[1].clone();
            canonicalize_sign(&mut pc1);
            return (pc0, Some(pc1), vals[0], vals[1]);
        }
    }

    // Dual Gram Jacobi when n <= 256 (exact & fast even for dim = 4096).
    if n <= 256 {
        let mut gram = vec![0.0f64; n * n];
        for i in 0..n {
            for j in i..n {
                let d: f64 = centered[i]
                    .iter()
                    .zip(centered[j].iter())
                    .map(|(a, b)| a * b)
                    .sum::<f64>()
                    / denom;
                gram[i * n + j] = d;
                gram[j * n + i] = d;
            }
        }
        if let Some((vals, vecs)) = jacobi_eigh(&gram, n, &cancel) {
            let lift = |u: &[f64]| -> Option<Vec<f64>> {
                let mut v = vec![0.0f64; dim];
                for (i, &ui) in u.iter().enumerate() {
                    for j in 0..dim {
                        v[j] += ui * centered[i][j];
                    }
                }
                let norm: f64 = v.iter().map(|x| x * x).sum::<f64>().sqrt();
                if norm <= 1e-15 {
                    return None;
                }
                for x in &mut v {
                    *x /= norm;
                }
                canonicalize_sign(&mut v);
                Some(v)
            };
            let pc0 = lift(&vecs[0]).unwrap_or_else(|| {
                let mut e = vec![0.0f64; dim];
                e[0] = 1.0;
                e
            });
            let pc1 = if vals.len() > 1 && vals[1] > 1e-15 {
                lift(&vecs[1])
            } else {
                None
            };
            let eig1 = if pc1.is_some() { vals[1] } else { 0.0 };
            return (pc0, pc1, vals[0], eig1);
        }
    }

    // Fallback for large N > 256 and large dim > 256: deterministic power iteration + deflation.
    let power_pc = |deflate: Option<&[f64]>| -> (Vec<f64>, f64) {
        // Deterministic seed: pick centered row with largest L2 norm (orthogonalized against deflate).
        let mut best_row: Vec<f64> = vec![0.0; dim];
        let mut best_norm = -1.0f64;
        for row in centered {
            let mut r = row.clone();
            if let Some(d) = deflate {
                let p: f64 = r.iter().zip(d.iter()).map(|(a, b)| a * b).sum();
                for (a, b) in r.iter_mut().zip(d.iter()) {
                    *a -= p * b;
                }
            }
            let norm: f64 = r.iter().map(|x| x * x).sum::<f64>().sqrt();
            if norm > best_norm {
                best_norm = norm;
                best_row = r;
            }
        }
        if best_norm <= 1e-15 {
            let mut e = vec![0.0; dim];
            e[0] = 1.0;
            return (e, 0.0);
        }
        let mut v = best_row;
        for x in &mut v {
            *x /= best_norm;
        }
        let mut eig = 0.0f64;
        for _ in 0..64 {
            let mut w = vec![0.0f64; dim];
            for row in centered {
                let dot: f64 = row.iter().zip(v.iter()).map(|(a, b)| a * b).sum();
                for j in 0..dim {
                    w[j] += dot * row[j];
                }
            }
            for x in &mut w {
                *x /= denom;
            }
            if let Some(d) = deflate {
                let p: f64 = w.iter().zip(d.iter()).map(|(a, b)| a * b).sum();
                for (a, b) in w.iter_mut().zip(d.iter()) {
                    *a -= p * b;
                }
            }
            let norm: f64 = w.iter().map(|x| x * x).sum::<f64>().sqrt();
            if norm <= 1e-15 {
                eig = 0.0;
                break;
            }
            eig = norm;
            for x in &mut w {
                *x /= norm;
            }
            v = w;
        }
        canonicalize_sign(&mut v);
        (v, eig)
    };

    let (pc0, eig0) = power_pc(None);
    let (pc1_vec, eig1) = power_pc(Some(&pc0));
    let pc1 = if eig1 > 1e-15 { Some(pc1_vec) } else { None };
    (pc0, pc1, eig0, eig1)
}

// ============================================================================
// 10. Comprehensive Unit Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    struct TempDirGuard {
        path: PathBuf,
    }

    impl TempDirGuard {
        fn new(prefix: &str) -> Self {
            let nonce = TMP_FILE_COUNTER.fetch_add(1, Ordering::Relaxed);
            let path = std::env::temp_dir().join(format!(
                "tachibana_bookmarks_{prefix}_{}_{nonce}",
                std::process::id()
            ));
            let _ = fs::remove_dir_all(&path);
            fs::create_dir_all(&path).unwrap();
            Self { path }
        }

        fn path(&self) -> &Path {
            &self.path
        }
    }

    impl Drop for TempDirGuard {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.path);
        }
    }

    #[test]
    fn f32_to_f16_subnormal_and_tie_to_even_rounding() {
        // Exact halfway between 0 and smallest positive subnormal (2^-25): rounds to even (0x0000).
        let exact_half = f32::from_bits((127 - 25) << 23);
        assert_eq!(f32_to_f16(exact_half), 0x0000);
        assert_eq!(f32_to_f16(-exact_half), 0x8000);

        // Just above 2^-25 (unbiased == -25, frac == 1): MUST round up to smallest subnormal 0x0001!
        let above_half = f32::from_bits(((127 - 25) << 23) | 1);
        assert_eq!(f32_to_f16(above_half), 0x0001);
        assert_eq!(f32_to_f16(-above_half), 0x8001);

        // Smaller than 2^-25 (unbiased == -26): rounds to signed zero.
        let below_half = f32::from_bits(((127 - 26) << 23) | 0x007F_FFFF);
        assert_eq!(f32_to_f16(below_half), 0x0000);
        assert_eq!(f32_to_f16(-below_half), 0x8000);

        // Tie-to-even in subnormals: 1.5 * 2^-24 -> 0x0002, 2.5 * 2^-24 -> 0x0002.
        let one_half_sub = f32::from_bits(((127 - 24) << 23) | 0x0040_0000);
        assert_eq!(f32_to_f16(one_half_sub), 0x0002);
        let two_half_sub = f32::from_bits(((127 - 23) << 23) | 0x0020_0000);
        assert_eq!(f32_to_f16(two_half_sub), 0x0002);

        // Subnormal-to-normal carry: 1023.5 * 2^-24 -> smallest normal 0x0400 (2^-14).
        let carry_normal = f32::from_bits(((127 - 15) << 23) | 0x007F_E000);
        assert_eq!(f32_to_f16(carry_normal), 0x0400);

        // Max finite f16 and overflow boundary.
        assert_eq!(f32_to_f16(65_504.0), 0x7BFF);
        assert_eq!(f32_to_f16(-65_504.0), 0xFBFF);
        assert_eq!(f32_to_f16(65_520.0), 0x7C00);
        assert_eq!(f32_to_f16(f32::INFINITY), 0x7C00);
        assert_eq!(f32_to_f16(f32::NEG_INFINITY), 0xFC00);
        assert!(f16_to_f32(f32_to_f16(f32::NAN)).is_nan());
    }

    #[test]
    fn all_five_dtypes_roundtrip_preserve_l2_norm_and_reject_non_finite() {
        // Reject NaN and Inf up front across all dtypes (never silently zeroed).
        for dtype in [
            BookmarkDtype::F32,
            BookmarkDtype::F16,
            BookmarkDtype::Bf16,
            BookmarkDtype::I8,
            BookmarkDtype::I4,
        ] {
            assert!(encode_values(&[1.0, f32::NAN, 2.0], dtype).is_err());
            assert!(encode_values(&[1.0, f32::INFINITY, 2.0], dtype).is_err());
            assert!(encode_values(&[f32::NEG_INFINITY, 0.0], dtype).is_err());
        }

        // Large magnitude vector (exceeds raw f16 max 65504!) proves norm-preserving scaling works.
        let values = vec![120_000.0f32, -80_000.0, 40_000.0, 0.0, -20_000.0, 60_000.0, 10_000.0];
        let true_norm: f32 = values.iter().map(|&x| (x as f64) * (x as f64)).sum::<f64>().sqrt() as f32;

        let cases = [
            (BookmarkDtype::F32, 0.0f64, values.len() * 4),
            (BookmarkDtype::F16, 2e-3, values.len() * 2),
            (BookmarkDtype::Bf16, 2e-2, values.len() * 2),
            (BookmarkDtype::I8, 2e-2, values.len()),
            (BookmarkDtype::I4, 0.25, values.len().div_ceil(2)),
        ];

        for (dtype, rel_tol, expected_bytes) in cases {
            let enc = encode_values(&values, dtype).unwrap();
            assert_eq!(enc.bytes.len(), expected_bytes, "byte size for {dtype:?}");
            assert!((enc.l2_norm - true_norm).abs() <= true_norm * 1e-6);

            let dec = decode_values(&enc.bytes, dtype, values.len(), enc.l2_norm, enc.quant_scale).unwrap();
            assert_eq!(dec.len(), values.len());
            let cos = cosine_similarity(&values, &dec).unwrap();
            assert!(
                cos >= 1.0 - rel_tol.max(1e-12),
                "{dtype:?} cosine fidelity too low: {cos}"
            );
            let dec_norm: f32 = dec.iter().map(|&x| (x as f64) * (x as f64)).sum::<f64>().sqrt() as f32;
            let norm_rel_err = ((dec_norm - true_norm).abs() / true_norm) as f64;
            assert!(
                norm_rel_err <= rel_tol,
                "{dtype:?} restored magnitude drifted: got {dec_norm}, want {true_norm} (rel={norm_rel_err})"
            );
        }

        // I4 is 8x smaller than F32 for even lengths.
        let big = vec![1.0f32; 64];
        let f32_enc = encode_values(&big, BookmarkDtype::F32).unwrap();
        let i4_enc = encode_values(&big, BookmarkDtype::I4).unwrap();
        assert_eq!(f32_enc.bytes.len(), i4_enc.bytes.len() * 8);

        // Zero vector roundtrips cleanly without NaN.
        for dtype in [
            BookmarkDtype::F32,
            BookmarkDtype::F16,
            BookmarkDtype::Bf16,
            BookmarkDtype::I8,
            BookmarkDtype::I4,
        ] {
            let enc = encode_values(&[0.0, 0.0, 0.0], dtype).unwrap();
            assert_eq!(enc.l2_norm, 0.0);
            let dec = decode_values(&enc.bytes, dtype, 3, enc.l2_norm, enc.quant_scale).unwrap();
            assert_eq!(dec, vec![0.0, 0.0, 0.0]);
        }
    }

    #[test]
    fn all_five_bookmark_kinds_real_math_and_validation() {
        let tmp = TempDirGuard::new("five_kinds");
        let store = BookmarkStore::open(tmp.path()).unwrap();
        store
            .register_space(VectorSpaceSpec::new("resid_mid", 4, BookmarkDtype::F32))
            .unwrap();

        // 1. Vector, SparseFeature, Prototype (norm-preserving dot & cosine)
        let v1 = store
            .add_bookmark(AddBookmarkRequest::vector("resid_mid", "vec_a", vec![3.0, 4.0, 0.0, 0.0]))
            .unwrap();
        let sf = store
            .add_bookmark(
                AddBookmarkRequest::vector("resid_mid", "sae_feat", vec![6.0, 8.0, 0.0, 0.0])
                    .with_kind(BookmarkKind::SparseFeature),
            )
            .unwrap();
        let proto = store
            .add_bookmark(
                AddBookmarkRequest::vector("resid_mid", "proto_orth", vec![0.0, 0.0, 5.0, 0.0])
                    .with_kind(BookmarkKind::Prototype),
            )
            .unwrap();

        assert!((store.compare_bookmarks(v1.id, sf.id, SimilarityMetric::Cosine).unwrap() - 1.0).abs() < 1e-6);
        assert!((store.compare_bookmarks(v1.id, sf.id, SimilarityMetric::Dot).unwrap() - 50.0).abs() < 1e-5);
        assert!(store.compare_bookmarks(v1.id, proto.id, SimilarityMetric::Cosine).unwrap().abs() < 1e-6);

        // 2. Subspace: Grassmannian projection similarity + vector projection energy/fraction
        // Q_A = span(e0, e1), Q_B = rotated basis of same span(e0, e1), Q_C = span(e2, e3).
        let s = std::f32::consts::FRAC_1_SQRT_2;
        let sub_a = store
            .add_bookmark(AddBookmarkRequest::subspace(
                "resid_mid",
                "sub_xy",
                2,
                4,
                vec![1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0],
            ))
            .unwrap();
        let sub_b = store
            .add_bookmark(AddBookmarkRequest::subspace(
                "resid_mid",
                "sub_xy_rot",
                2,
                4,
                vec![s, s, 0.0, 0.0, -s, s, 0.0, 0.0],
            ))
            .unwrap();
        let sub_c = store
            .add_bookmark(AddBookmarkRequest::subspace(
                "resid_mid",
                "sub_zw",
                2,
                4,
                vec![0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0],
            ))
            .unwrap();

        // Identical subspace under basis rotation -> Grassmann similarity = 1.0.
        assert!(
            (store
                .compare_bookmarks(sub_a.id, sub_b.id, SimilarityMetric::Cosine)
                .unwrap()
                - 1.0)
                .abs()
                < 1e-6
        );
        // Orthogonal subspaces -> Grassmann similarity = 0.0.
        assert!(
            store
                .compare_bookmarks(sub_a.id, sub_c.id, SimilarityMetric::Cosine)
                .unwrap()
                .abs()
                < 1e-6
        );
        // Point projection onto sub_xy for x = [3, 4, 0, 5] -> ||Qx|| = 5, fraction = 25/50 = 0.5.
        let proj = subspace_vector_projection(
            &store.decode_bookmark(&sub_a).unwrap(),
            2,
            4,
            &[3.0, 4.0, 0.0, 5.0],
        )
        .unwrap();
        assert!((proj.proj_norm - 5.0).abs() < 1e-6);
        assert!((proj.proj_energy - 25.0).abs() < 1e-6);
        assert!((proj.proj_fraction - 0.5).abs() < 1e-6);
        // Vector vs Subspace via store API: v1=[3,4,0,0] lies 100% in sub_xy with ||Q v1||_2 = 5.
        assert!(
            (store
                .compare_bookmarks(v1.id, sub_a.id, SimilarityMetric::Cosine)
                .unwrap()
                - 1.0)
                .abs()
                < 1e-6
        );
        assert!(
            (store
                .compare_bookmarks(v1.id, sub_a.id, SimilarityMetric::Dot)
                .unwrap()
                - 5.0)
                .abs()
                < 1e-6
        );

        // 3. GramMatrix: Frobenius cosine & quadratic energy x^T G x
        // G_A = diag(4, 1, 0, 0), G_B = diag(8, 2, 0, 0) (collinear -> Frobenius cosine 1.0)
        // G_C = diag(0, 0, 1, 1) (orthogonal -> Frobenius cosine 0.0)
        let g_a = store
            .add_bookmark(AddBookmarkRequest::gram_matrix(
                "resid_mid",
                "gram_a",
                4,
                vec![
                    4.0, 0.0, 0.0, 0.0,
                    0.0, 1.0, 0.0, 0.0,
                    0.0, 0.0, 0.0, 0.0,
                    0.0, 0.0, 0.0, 0.0,
                ],
            ))
            .unwrap();
        let g_b = store
            .add_bookmark(AddBookmarkRequest::gram_matrix(
                "resid_mid",
                "gram_b",
                4,
                vec![
                    8.0, 0.0, 0.0, 0.0,
                    0.0, 2.0, 0.0, 0.0,
                    0.0, 0.0, 0.0, 0.0,
                    0.0, 0.0, 0.0, 0.0,
                ],
            ))
            .unwrap();
        let g_c = store
            .add_bookmark(AddBookmarkRequest::gram_matrix(
                "resid_mid",
                "gram_c",
                4,
                vec![
                    0.0, 0.0, 0.0, 0.0,
                    0.0, 0.0, 0.0, 0.0,
                    0.0, 0.0, 1.0, 0.0,
                    0.0, 0.0, 0.0, 1.0,
                ],
            ))
            .unwrap();

        assert!(
            (store
                .compare_bookmarks(g_a.id, g_b.id, SimilarityMetric::Cosine)
                .unwrap()
                - 1.0)
                .abs()
                < 1e-6
        );
        assert!(
            store
                .compare_bookmarks(g_a.id, g_c.id, SimilarityMetric::Cosine)
                .unwrap()
                .abs()
                < 1e-6
        );
        // Quadratic energy: v1=[3,4,0,0], x^T diag(4,1,0,0) x = 4*9 + 1*16 = 52.
        assert!(
            (store
                .compare_bookmarks(v1.id, g_a.id, SimilarityMetric::Dot)
                .unwrap()
                - 52.0)
                .abs()
                < 1e-5
        );

        // Validation rejects asymmetric GramMatrix, negative diagonal, and zero-row Subspace.
        assert!(store
            .add_bookmark(AddBookmarkRequest::gram_matrix(
                "resid_mid",
                "asym",
                4,
                vec![
                    1.0, 5.0, 0.0, 0.0,
                    0.0, 1.0, 0.0, 0.0,
                    0.0, 0.0, 1.0, 0.0,
                    0.0, 0.0, 0.0, 1.0,
                ],
            ))
            .is_err());
        assert!(store
            .add_bookmark(AddBookmarkRequest::gram_matrix(
                "resid_mid",
                "neg_diag",
                4,
                vec![
                    -1.0, 0.0, 0.0, 0.0,
                    0.0, 1.0, 0.0, 0.0,
                    0.0, 0.0, 1.0, 0.0,
                    0.0, 0.0, 0.0, 1.0,
                ],
            ))
            .is_err());
        assert!(store
            .add_bookmark(AddBookmarkRequest::subspace(
                "resid_mid",
                "zero_row",
                2,
                4,
                vec![1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            ))
            .is_err());

        // Pairwise similarity matrix handles all 5 kinds together symmetrically.
        let sim = store
            .similarity_matrix("resid_mid", SimilarityMetric::Cosine, None)
            .unwrap();
        assert_eq!(sim.bookmark_ids.len(), 9);
        for i in 0..9 {
            for j in 0..9 {
                assert!(
                    (sim.matrix[i][j] - sim.matrix[j][i]).abs() < 1e-6,
                    "similarity matrix asymmetric at ({i},{j})"
                );
            }
        }
    }

    #[test]
    fn blob_store_overflow_above_64kib_tamper_detection_and_path_traversal_guard() {
        let tmp = TempDirGuard::new("blob_overflow");
        let store = BookmarkStore::open(tmp.path()).unwrap();

        // 160x160 f32 Gram matrix = 25,600 * 4 = 102,400 bytes (> 64 KiB INLINE_BUDGET_BYTES).
        let dim = 160usize;
        store
            .register_space(VectorSpaceSpec::new("large_gram", dim, BookmarkDtype::F32))
            .unwrap();
        let mut gram = vec![0.0f32; dim * dim];
        for i in 0..dim {
            gram[i * dim + i] = (i as f32) + 1.0;
        }
        let large_bm = store
            .add_bookmark(AddBookmarkRequest::gram_matrix("large_gram", "diag_160", dim, gram.clone()))
            .unwrap();
        assert!(large_bm.payload.is_blob(), "payload > 64 KiB must spill to BlobStore");
        assert_eq!(large_bm.payload.byte_len(), dim * dim * 4);
        assert_eq!(store.decode_bookmark(&large_bm).unwrap(), gram);

        // Small vector in same space (160 * 4 = 640 bytes <= 64 KiB) stays inline.
        let small_bm = store
            .add_bookmark(AddBookmarkRequest::vector("large_gram", "small_v", vec![1.0; dim]))
            .unwrap();
        assert!(!small_bm.payload.is_blob(), "payload <= 64 KiB must stay inline");

        // Strict hex ID validation blocks all path traversal attempts.
        assert!(store.blobs().get("../store.json").is_err());
        assert!(store.blobs().get("a/b").is_err());
        assert!(store.blobs().get(&"A".repeat(64)).is_err());
        assert!(store.blobs().get("deadbeef").is_err());

        // Tampering with the spilled blob file is caught immediately on decode & integrity audit.
        let blob_path = store.blobs().blob_path(large_bm.payload.sha256()).unwrap();
        let mut corrupted = fs::read(&blob_path).unwrap();
        corrupted[0] ^= 0xFF;
        fs::write(&blob_path, &corrupted).unwrap();
        assert!(store.decode_bookmark(&large_bm).is_err());
        assert!(store.verify_integrity().is_err());
    }

    #[test]
    fn unlimited_tags_exceeding_64_tag_ceiling() {
        let tmp = TempDirGuard::new("unlimited_tags");
        let store = BookmarkStore::open(tmp.path()).unwrap();
        store
            .register_space(VectorSpaceSpec::new("tag_space", 4, BookmarkDtype::F32))
            .unwrap();

        // 85 distinct tags on a single bookmark (well beyond any 64-bit bitmask ceiling!).
        let tags: Vec<String> = (0..85).map(|i| format!("concept_{i:03}")).collect();
        let bm = store
            .add_bookmark(
                AddBookmarkRequest::vector("tag_space", "polysemantic", vec![1.0, 2.0, 3.0, 4.0])
                    .with_tags(tags.clone()),
            )
            .unwrap();
        assert_eq!(bm.tags.len(), 85);

        // Filter on tags above index 64 works seamlessly.
        let flt = BookmarkFilter {
            required_tags: vec!["concept_000".into(), "concept_072".into(), "concept_084".into()],
            ..Default::default()
        };
        let found = store.list_bookmarks(Some("tag_space"), Some(&flt)).unwrap();
        assert_eq!(found.len(), 1);
        assert_eq!(found[0].id, bm.id);
    }

    #[test]
    fn unbounded_scores_and_compact_6byte_top_and_bottom_hit_traces() {
        let tmp = TempDirGuard::new("hit_traces");
        let store = BookmarkStore::open(tmp.path()).unwrap();
        store
            .register_space(VectorSpaceSpec::new("trace_space", 3, BookmarkDtype::F32))
            .unwrap();

        let b_pos_big = store
            .add_bookmark(AddBookmarkRequest::vector("trace_space", "strong_pos", vec![100.0, 0.0, 0.0]))
            .unwrap();
        let b_pos_mid = store
            .add_bookmark(AddBookmarkRequest::vector("trace_space", "mid_pos", vec![15.0, 0.0, 0.0]))
            .unwrap();
        let _b_zero = store
            .add_bookmark(AddBookmarkRequest::vector("trace_space", "neutral", vec![0.0, 1.0, 0.0]))
            .unwrap();
        let b_neg_mid = store
            .add_bookmark(AddBookmarkRequest::vector("trace_space", "mid_neg", vec![-25.0, 0.0, 0.0]))
            .unwrap();
        let b_neg_big = store
            .add_bookmark(AddBookmarkRequest::vector("trace_space", "strong_neg", vec![-200.0, 0.0, 0.0]))
            .unwrap();

        // Activation [12.0, 0.0, 0.0] produces unbounded signed dot scores:
        // +1200, +180, 0, -300, -2400 (all well outside [-1, 1]!).
        let trace = store
            .trace_hits(TraceHitsRequest {
                space: "trace_space".into(),
                event_id: "evt-001".into(),
                prompt_sha256: sha256_hex(b"present day, present time"),
                pooling: "last_token".into(),
                activation: vec![12.0, 0.0, 0.0],
                metric: SimilarityMetric::Dot,
                top_k: 2,
                bottom_k: 2,
                filter: None,
                retain_raw_activation: true,
                persist: true,
            })
            .unwrap();

        assert_eq!(trace.id, 1);
        assert_eq!(trace.evaluated_bookmarks, 5);
        assert!((trace.max_score - 1200.0).abs() < 1e-3);
        assert!((trace.min_score - (-2400.0)).abs() < 1e-3);
        assert!(trace.raw_blob_sha256.is_some());

        // Exact 6 bytes per hit record!
        assert_eq!(trace.top_hits_bytes().unwrap().len(), 2 * HIT_RECORD_BYTES);
        assert_eq!(trace.bottom_hits_bytes().unwrap().len(), 2 * HIT_RECORD_BYTES);

        let top = trace.top_hits().unwrap();
        assert_eq!(top[0].bookmark_id, b_pos_big.id);
        assert!((top[0].score - 1200.0).abs() <= 2.0);
        assert_eq!(top[1].bookmark_id, b_pos_mid.id);
        assert!((top[1].score - 180.0).abs() <= 1.0);

        let bottom = trace.bottom_hits().unwrap();
        assert_eq!(bottom[0].bookmark_id, b_neg_big.id);
        assert!((bottom[0].score - (-2400.0)).abs() <= 4.0);
        assert_eq!(bottom[1].bookmark_id, b_neg_mid.id);
        assert!((bottom[1].score - (-300.0)).abs() <= 1.0);

        // Verify trace persisted and raw activation blob is intact.
        let reloaded = store.get_trace(trace.id).unwrap().unwrap();
        assert_eq!(reloaded, trace);
        let raw_bytes = store
            .blobs()
            .get(trace.raw_blob_sha256.as_ref().unwrap())
            .unwrap();
        assert_eq!(raw_bytes.len(), 12);
    }

    #[test]
    fn space_mutation_protection_and_referential_integrity() {
        let tmp = TempDirGuard::new("space_guard");
        let store = BookmarkStore::open(tmp.path()).unwrap();

        store
            .register_space(VectorSpaceSpec::new("guarded", 8, BookmarkDtype::F16))
            .unwrap();

        // While empty, changing dimension or dtype is allowed cleanly.
        store
            .register_space(VectorSpaceSpec::new("guarded", 4, BookmarkDtype::I8))
            .unwrap();
        assert_eq!(store.get_space("guarded").unwrap().unwrap().dimension, 4);

        // Once populated, conflicting dimension or dtype MUST be rejected.
        store
            .add_bookmark(AddBookmarkRequest::vector("guarded", "b1", vec![1.0, 2.0, 3.0, 4.0]))
            .unwrap();
        assert!(store
            .register_space(VectorSpaceSpec::new("guarded", 8, BookmarkDtype::I8))
            .is_err());
        assert!(store
            .register_space(VectorSpaceSpec::new("guarded", 4, BookmarkDtype::F32))
            .is_err());

        // Idempotent metadata update with matching dimension & dtype succeeds.
        let mut meta_update = VectorSpaceSpec::new("guarded", 4, BookmarkDtype::I8);
        meta_update.description = Some("updated description".into());
        let updated = store.register_space(meta_update).unwrap();
        assert_eq!(updated.description.as_deref(), Some("updated description"));

        // Non-cascade delete is rejected while bookmarks exist.
        assert!(store.delete_space("guarded", false).is_err());
        assert!(store.delete_space("guarded", true).unwrap());
        assert!(store.get_space("guarded").unwrap().is_none());
    }

    #[test]
    fn deterministic_pca_2d_and_neighbors_with_threshold() {
        let tmp = TempDirGuard::new("pca_neighbors");
        let store = BookmarkStore::open(tmp.path()).unwrap();
        store
            .register_space(VectorSpaceSpec::new("pca_sp", 4, BookmarkDtype::F32))
            .unwrap();

        // N = 0 fallback.
        let r0 = store.project_2d("pca_sp", None).unwrap();
        assert!(r0.points.is_empty());
        assert_eq!(r0.explained_variance_ratio, [0.0, 0.0]);

        // N = 1 fallback.
        let b1 = store
            .add_bookmark(AddBookmarkRequest::vector("pca_sp", "p1", vec![10.0, 0.0, 0.0, 0.0]))
            .unwrap();
        let r1 = store.project_2d("pca_sp", None).unwrap();
        assert_eq!(r1.points.len(), 1);
        assert_eq!(r1.points[0].x, 0.0);
        assert_eq!(r1.points[0].y, 0.0);

        // Add points spanning a clear 2D plane (x variance >> y variance >> z=w=0).
        let _b2 = store
            .add_bookmark(AddBookmarkRequest::vector("pca_sp", "p2", vec![-10.0, 0.0, 0.0, 0.0]))
            .unwrap();
        let _b3 = store
            .add_bookmark(AddBookmarkRequest::vector("pca_sp", "p3", vec![0.0, 2.0, 0.0, 0.0]))
            .unwrap();
        let _b4 = store
            .add_bookmark(AddBookmarkRequest::vector("pca_sp", "p4", vec![0.0, -2.0, 0.0, 0.0]))
            .unwrap();

        let r4_a = store.project_2d("pca_sp", None).unwrap();
        let r4_b = store.project_2d("pca_sp", None).unwrap();
        assert_eq!(r4_a, r4_b, "PCA 2D must be completely deterministic");
        assert_eq!(r4_a.points.len(), 4);
        assert!(
            (r4_a.explained_variance_ratio[0] + r4_a.explained_variance_ratio[1] - 1.0).abs() < 1e-6
        );
        assert!(r4_a.explained_variance_ratio[0] > r4_a.explained_variance_ratio[1]);
        // p1=[10,0,0,0] projects to (+10, 0) under canonical positive sign.
        let p1_pt = r4_a.points.iter().find(|p| p.bookmark_id == b1.id).unwrap();
        assert!((p1_pt.x - 10.0).abs() < 1e-6);
        assert!(p1_pt.y.abs() < 1e-6);

        // Neighbors with user threshold filters out orthogonal & negative vectors.
        let nbrs = store
            .neighbors(
                "pca_sp",
                &NeighborQuery::Vector {
                    vector: vec![1.0, 0.0, 0.0, 0.0],
                },
                SimilarityMetric::Cosine,
                10,
                Some(0.5),
                None,
            )
            .unwrap();
        assert_eq!(nbrs.len(), 1);
        assert_eq!(nbrs[0].bookmark_id, b1.id);
        assert!((nbrs[0].score - 1.0).abs() < 1e-6);
    }

    #[test]
    fn lossless_bundle_export_and_import_with_blobs_and_traces() {
        let src_tmp = TempDirGuard::new("bundle_src");
        let dst_tmp = TempDirGuard::new("bundle_dst");
        let src = BookmarkStore::open(src_tmp.path()).unwrap();
        let dst = BookmarkStore::open(dst_tmp.path()).unwrap();

        let dim = 140usize; // 140x140 f32 Gram = 78,400 bytes > 64 KiB -> BlobStore spill!
        src.register_space(VectorSpaceSpec::new("exp", dim, BookmarkDtype::F32))
            .unwrap();

        let mut gram = vec![0.0f32; dim * dim];
        for i in 0..dim {
            gram[i * dim + i] = (i as f32 + 1.0) * 0.5;
        }
        let b_gram = src
            .add_bookmark(
                AddBookmarkRequest::gram_matrix("exp", "big_gram", dim, gram.clone())
                    .with_tags(["gram", "spilled"]),
            )
            .unwrap();
        assert!(b_gram.payload.is_blob());

        let mut vec_vals = vec![0.0f32; dim];
        vec_vals[0] = 3.0;
        vec_vals[1] = 4.0;
        let b_vec = src
            .add_bookmark(AddBookmarkRequest::vector("exp", "inline_vec", vec_vals.clone()))
            .unwrap();
        assert!(!b_vec.payload.is_blob());

        let trace = src
            .trace_hits(TraceHitsRequest {
                space: "exp".into(),
                event_id: "evt-bundle".into(),
                prompt_sha256: sha256_hex(b"bundle prompt"),
                pooling: "mean".into(),
                activation: vec_vals.clone(),
                metric: SimilarityMetric::Dot,
                top_k: 2,
                bottom_k: 2,
                filter: None,
                retain_raw_activation: true,
                persist: true,
            })
            .unwrap();

        let bundle_path = src_tmp.path().join("export.json");
        let bundle = src.export_bundle_to_file(&bundle_path, None).unwrap();
        assert_eq!(bundle.spaces.len(), 1);
        assert_eq!(bundle.bookmarks.len(), 2);
        assert_eq!(bundle.traces.len(), 1);
        // Both the spilled Gram blob AND the retained raw activation blob are included.
        assert_eq!(bundle.blobs.len(), 2);

        // Import into fresh destination store and verify lossless fidelity.
        let report = dst
            .import_bundle_from_file(&bundle_path, ImportMode::Replace)
            .unwrap();
        assert_eq!(report.spaces_imported, 1);
        assert_eq!(report.bookmarks_imported, 2);
        assert_eq!(report.traces_imported, 1);
        assert_eq!(report.blobs_written, 2);

        let dst_gram = dst.decode_bookmark_by_id(b_gram.id).unwrap().1;
        assert_eq!(dst_gram, gram);
        let dst_vec = dst.decode_bookmark_by_id(b_vec.id).unwrap().1;
        assert_eq!(dst_vec, vec_vals);
        let dst_trace = dst.get_trace(trace.id).unwrap().unwrap();
        assert_eq!(dst_trace.top_hits().unwrap(), trace.top_hits().unwrap());
        assert_eq!(dst_trace.bottom_hits().unwrap(), trace.bottom_hits().unwrap());
        assert_eq!(dst.verify_integrity().unwrap().blobs_verified, 2);

        // Merge into an already-populated store remaps colliding IDs & updates trace hit IDs.
        let merge_report = dst.import_bundle(&bundle, ImportMode::Merge).unwrap();
        assert_eq!(dst.list_bookmarks(Some("exp"), None).unwrap().len(), 4);
        let remapped_vec_id = merge_report.bookmark_id_map[&b_vec.id];
        assert_ne!(remapped_vec_id, b_vec.id);
        let merged_traces = dst.list_traces(Some("exp"), None).unwrap();
        assert_eq!(merged_traces.len(), 2);
        let second_top_ids: Vec<u32> = merged_traces[1]
            .top_hits()
            .unwrap()
            .into_iter()
            .map(|h| h.bookmark_id)
            .collect();
        assert!(second_top_ids.contains(&remapped_vec_id));
    }

    #[test]
    fn concurrent_writers_and_blob_gc_stay_consistent() {
        let tmp = TempDirGuard::new("concurrent");
        let store = BookmarkStore::open(tmp.path()).unwrap();
        store
            .register_space(VectorSpaceSpec::new("shared", 8, BookmarkDtype::F16))
            .unwrap();

        let mut handles = Vec::new();
        for t in 0..4usize {
            let st = store.clone();
            handles.push(std::thread::spawn(move || {
                for i in 0..8usize {
                    let mut v = vec![0.0f32; 8];
                    v[t] = (i as f32) + 1.0;
                    v[(t + 1) % 8] = 0.5;
                    st.add_bookmark(AddBookmarkRequest::vector(
                        "shared",
                        format!("t{t}_i{i}"),
                        v,
                    ))
                    .unwrap();
                }
            }));
        }
        for h in handles {
            h.join().unwrap();
        }

        let all = store.list_bookmarks(Some("shared"), None).unwrap();
        assert_eq!(all.len(), 32);
        let ids: BTreeSet<u32> = all.iter().map(|b| b.id).collect();
        assert_eq!(ids.len(), 32);

        // Put an orphaned blob and verify gc_blobs cleans it up without touching live blobs.
        let orphan = store.blobs().put(b"orphaned payload").unwrap();
        assert!(store.blobs().contains(&orphan).unwrap());
        assert_eq!(store.gc_blobs().unwrap(), 1);
        assert!(!store.blobs().contains(&orphan).unwrap());
        assert_eq!(store.verify_integrity().unwrap().bookmarks, 32);
    }

    #[test]
    fn trace_hits_rejects_f32_overflow_with_zero_top_k_without_bricking_store() {
        let tmp = TempDirGuard::new("f32_overflow");
        let store = BookmarkStore::open(tmp.path()).unwrap();
        store
            .register_space(VectorSpaceSpec::new("overflow_sp", 2, BookmarkDtype::F32))
            .unwrap();
        store
            .add_bookmark(AddBookmarkRequest::vector(
                "overflow_sp",
                "huge_pos",
                vec![1e25_f32, 0.0],
            ))
            .unwrap();

        // Dot product 1e25 * 1e25 = 1e50 (finite in f64, overflows f32::MAX to +inf).
        // With top_k = 0 and bottom_k = 0, previously encode_hit_records never saw it and
        // max_score serialized as JSON null, bricking store.json!
        let pos_err = store.trace_hits(TraceHitsRequest {
            space: "overflow_sp".into(),
            event_id: "evt-overflow-pos".into(),
            prompt_sha256: sha256_hex(b"overflow"),
            pooling: "last".into(),
            activation: vec![1e25_f32, 0.0],
            metric: SimilarityMetric::Dot,
            top_k: 0,
            bottom_k: 0,
            filter: None,
            retain_raw_activation: true,
            persist: true,
        });
        assert!(pos_err.is_err(), "positive f32 overflow must be rejected");

        // Negative overflow (-1e50 -> -inf) must also be rejected cleanly.
        let neg_err = store.trace_hits(TraceHitsRequest {
            space: "overflow_sp".into(),
            event_id: "evt-overflow-neg".into(),
            prompt_sha256: sha256_hex(b"overflow-neg"),
            pooling: "last".into(),
            activation: vec![-1e25_f32, 0.0],
            metric: SimilarityMetric::Dot,
            top_k: 0,
            bottom_k: 0,
            filter: None,
            retain_raw_activation: true,
            persist: true,
        });
        assert!(neg_err.is_err(), "negative f32 overflow must be rejected");

        // Store remains completely readable, intact, and has zero orphan blobs!
        assert!(store.blobs().list_ids().unwrap().is_empty());
        let reopened = BookmarkStore::open_at(store.store_dir()).unwrap();
        assert_eq!(reopened.list_bookmarks(Some("overflow_sp"), None).unwrap().len(), 1);
        assert!(reopened.list_traces(Some("overflow_sp"), None).unwrap().is_empty());
        assert_eq!(reopened.verify_integrity().unwrap().bookmarks, 1);
    }

    #[test]
    fn open_read_only_creates_zero_files_or_directories() {
        // Case 1: completely nonexistent store directory.
        let tmp = TempDirGuard::new("readonly_none");
        let missing_dir = tmp.path().join("never_created");
        assert!(!missing_dir.exists());

        let ro = BookmarkStore::open_read_only(&missing_dir).unwrap();
        assert!(ro.list_spaces().unwrap().is_empty());
        assert!(ro.list_bookmarks(None, None).unwrap().is_empty());
        assert!(ro.list_traces(None, None).unwrap().is_empty());
        assert_eq!(ro.verify_integrity().unwrap().bookmarks, 0);
        assert!(
            !missing_dir.exists(),
            "open_read_only must not create missing store directory"
        );
        assert!(ro
            .register_space(VectorSpaceSpec::new("sp", 4, BookmarkDtype::F32))
            .is_err());
        assert!(ro.gc_blobs().is_err());
        assert!(!missing_dir.exists());

        // Case 2: directory containing ONLY store.json (no store.lock, no blobs/).
        let src_tmp = TempDirGuard::new("readonly_src");
        let src = BookmarkStore::open_at(src_tmp.path()).unwrap();
        src.register_space(VectorSpaceSpec::new("sp", 2, BookmarkDtype::F32))
            .unwrap();
        src.add_bookmark(AddBookmarkRequest::vector("sp", "unit_x", vec![1.0, 0.0]))
            .unwrap();

        let snap_dir = tmp.path().join("snapshot_only");
        fs::create_dir_all(&snap_dir).unwrap();
        fs::copy(src.store_file(), snap_dir.join("store.json")).unwrap();
        assert!(!snap_dir.join("store.lock").exists());
        assert!(!snap_dir.join("blobs").exists());

        let ro_snap = BookmarkStore::open_read_only(&snap_dir).unwrap();
        assert_eq!(ro_snap.list_spaces().unwrap().len(), 1);
        let bms = ro_snap.list_bookmarks(Some("sp"), None).unwrap();
        assert_eq!(bms.len(), 1);
        assert_eq!(ro_snap.decode_bookmark(&bms[0]).unwrap(), vec![1.0, 0.0]);
        let nbrs = ro_snap
            .neighbors(
                "sp",
                &NeighborQuery::Vector {
                    vector: vec![1.0, 0.0],
                },
                SimilarityMetric::Cosine,
                5,
                None,
                None,
            )
            .unwrap();
        assert_eq!(nbrs.len(), 1);
        let trace = ro_snap
            .trace_hits(TraceHitsRequest {
                space: "sp".into(),
                event_id: "ro-query".into(),
                prompt_sha256: String::new(),
                pooling: "query".into(),
                activation: vec![1.0, 0.0],
                metric: SimilarityMetric::Cosine,
                top_k: 5,
                bottom_k: 5,
                filter: None,
                retain_raw_activation: false,
                persist: false,
            })
            .unwrap();
        assert_eq!(trace.evaluated_bookmarks, 1);
        assert_eq!(ro_snap.verify_integrity().unwrap().bookmarks, 1);
        assert!(
            !snap_dir.join("store.lock").exists(),
            "open_read_only must not create store.lock"
        );
        assert!(
            !snap_dir.join("blobs").exists(),
            "open_read_only must not create blobs/"
        );

        // Case 3: read-only open when store.lock DOES exist uses shared lock and rejects writes.
        let ro_existing = BookmarkStore::open_read_only(src.store_dir()).unwrap();
        assert_eq!(ro_existing.list_bookmarks(Some("sp"), None).unwrap().len(), 1);
        assert!(ro_existing
            .add_bookmark(AddBookmarkRequest::vector("sp", "blocked", vec![0.0, 1.0]))
            .is_err());
    }

    #[test]
    fn validation_and_import_hardening_counters_duplicates_orphans_and_unmapped_hits() {
        let tmp = TempDirGuard::new("hardening");
        let store = BookmarkStore::open_at(tmp.path()).unwrap();
        store
            .register_space(VectorSpaceSpec::new("sp", 2, BookmarkDtype::F32))
            .unwrap();
        let b1 = store
            .add_bookmark(AddBookmarkRequest::vector("sp", "v1", vec![1.0, 0.0]))
            .unwrap();
        let b2 = store
            .add_bookmark(AddBookmarkRequest::vector("sp", "v2", vec![0.0, 1.0]))
            .unwrap();
        store
            .trace_hits(TraceHitsRequest {
                space: "sp".into(),
                event_id: "evt-1".into(),
                prompt_sha256: String::new(),
                pooling: "last".into(),
                activation: vec![1.0, 0.5],
                metric: SimilarityMetric::Dot,
                top_k: 2,
                bottom_k: 2,
                filter: None,
                retain_raw_activation: false,
                persist: true,
            })
            .unwrap();

        // 1. Hand-edited store.json with low next_bookmark_id or low next_trace_id is rejected.
        let orig_raw = fs::read_to_string(store.store_file()).unwrap();
        let mut bad_bm: serde_json::Value = serde_json::from_str(&orig_raw).unwrap();
        bad_bm["next_bookmark_id"] = serde_json::json!(b2.id);
        fs::write(store.store_file(), serde_json::to_vec_pretty(&bad_bm).unwrap()).unwrap();
        assert!(BookmarkStore::open_read_only(store.store_dir()).is_err());

        let mut bad_tr: serde_json::Value = serde_json::from_str(&orig_raw).unwrap();
        bad_tr["next_trace_id"] = serde_json::json!(1);
        fs::write(store.store_file(), serde_json::to_vec_pretty(&bad_tr).unwrap()).unwrap();
        assert!(BookmarkStore::open_read_only(store.store_dir()).is_err());

        // Restore valid store.json.
        fs::write(store.store_file(), &orig_raw).unwrap();

        // 2. Duplicate bookmark IDs in bundle are rejected.
        let mut dup_bundle = store.export_bundle(None).unwrap();
        let dup_bm = dup_bundle.bookmarks[0].clone();
        dup_bundle.bookmarks.push(dup_bm);
        assert!(store.import_bundle(&dup_bundle, ImportMode::Merge).is_err());

        // 3. Failed import due to space conflict writes ZERO orphan blobs.
        let conflict_dst_tmp = TempDirGuard::new("conflict_dst");
        let conflict_dst = BookmarkStore::open_at(conflict_dst_tmp.path()).unwrap();
        conflict_dst
            .register_space(VectorSpaceSpec::new("sp", 4, BookmarkDtype::F32))
            .unwrap();
        conflict_dst
            .add_bookmark(AddBookmarkRequest::vector(
                "sp",
                "other_dim",
                vec![1.0, 0.0, 0.0, 0.0],
            ))
            .unwrap();
        let mut bundle_with_blob = store.export_bundle(None).unwrap();
        let fake_blob = b"unreferenced-on-conflict";
        bundle_with_blob
            .blobs
            .insert(sha256_hex(fake_blob), hex::encode(fake_blob));
        assert!(conflict_dst
            .import_bundle(&bundle_with_blob, ImportMode::Merge)
            .is_err());
        assert!(
            conflict_dst.blobs().list_ids().unwrap().is_empty(),
            "failed import_bundle must leave zero orphan blobs"
        );

        // 4. Unmapped hit IDs in imported traces are dropped rather than aliasing local bookmarks.
        let mut unmapped_bundle = store.export_bundle(None).unwrap();
        // Remove b2 from bundle.bookmarks while leaving b2's hit inside the trace.
        unmapped_bundle.bookmarks.retain(|b| b.id == b1.id);
        let dst_tmp = TempDirGuard::new("unmapped_dst");
        let dst = BookmarkStore::open_at(dst_tmp.path()).unwrap();
        dst.register_space(VectorSpaceSpec::new("sp", 2, BookmarkDtype::F32))
            .unwrap();
        let local_1 = dst
            .add_bookmark(AddBookmarkRequest::vector("sp", "local_1", vec![1.0, 0.0]))
            .unwrap();
        let local_2 = dst
            .add_bookmark(AddBookmarkRequest::vector("sp", "local_2", vec![0.0, 1.0]))
            .unwrap();
        assert_eq!(local_1.id, b1.id);
        assert_eq!(local_2.id, b2.id);

        let rep = dst
            .import_bundle(&unmapped_bundle, ImportMode::Merge)
            .unwrap();
        let remapped_b1 = rep.bookmark_id_map[&b1.id];
        let imported_traces = dst.list_traces(Some("sp"), None).unwrap();
        assert_eq!(imported_traces.len(), 1);
        let top_ids: Vec<u32> = imported_traces[0]
            .top_hits()
            .unwrap()
            .into_iter()
            .map(|h| h.bookmark_id)
            .collect();
        assert_eq!(top_ids, vec![remapped_b1]);
        assert!(
            !top_ids.contains(&local_2.id),
            "unmapped bundle bookmark id must be dropped, not alias local bookmark"
        );
    }
}
