//! O(single-tensor) streaming SafeTensors weight merging with hardened header validation,
//! sharded path-traversal protection, inline SHA-256 provenance, and exact math.
//!
//! Supported checkpoint layouts:
//! - Single `.safetensors` files.
//! - HuggingFace sharded checkpoints (`*.safetensors.index.json`) with strict relative-path,
//!   symlink, and canonicalized directory containment checks.
//! - Model directories containing `model.safetensors.index.json` or `model.safetensors`.
//!
//! Supported merge algorithms ([`MergeMethod`]):
//! - [`MergeMethod::TaskArithmetic`]: `W_base + sum_i w_i * (W_i - W_base)` (or weighted
//!   average `sum_i w_i * W_i` when `base` is `None`).
//! - [`MergeMethod::Ties`]: Yadav et al. TIES with `f64` accumulation, deterministic top-`density`
//!   magnitude trimming (`total_cmp` + index tie-break), signed-weight sign election
//!   `sum_i (w_i * trimmed_i)`, agreeing-term averaging that preserves weight magnitude, and
//!   explicit outer `lambda` scaling (default `1.0`).
//! - [`MergeMethod::Dare`]: Deterministic SplitMix64 Bernoulli delta drop keyed by
//!   `(seed, fnv1a_64(tensor_name), branch_idx, elem_idx)` with exact `1.0 / (1.0 - drop_rate)`
//!   rescaling and decimal-string `seed` provenance for `u64 > 2^53` fidelity.
//! - [`MergeMethod::Slerp`]: Exact 2-branch `f64`-accumulated spherical linear interpolation
//!   with finite-input checks and continuous LERP fallback when `norm < 1e-12`, `theta < 1e-4`,
//!   or `sin(theta) < 1e-6`.
//!
//! Memory footprint stays `O(single-tensor)` for all four algorithms, including multi-branch
//! TIES, by streaming branches one at a time and writing the output SafeTensors file in a
//! single sequential pass through an inline SHA-256 writer backed by an atomic temporary file.

use crate::tensor::{bf16_to_f32, f16_to_f32, f32_to_bf16, f32_to_f16};
use anyhow::{anyhow, bail, Context, Result};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, BTreeSet};
use std::fs::{self, File};
use std::io::{BufReader, BufWriter, Read, Seek, SeekFrom, Write};
use std::path::{Component, Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::Instant;

/// Canonical report and SafeTensors `__metadata__` provenance schema identifier.
pub const SCHEMA_WEIGHT_MERGE: &str = "tachibana/weight-merge/v1";

/// Maximum SafeTensors JSON header size accepted by the streaming reader (128 MiB).
pub const MAX_ST_HEADER_BYTES: usize = 128 << 20;

const IO_BUF_CAPACITY: usize = 256 * 1024;
const HASH_BUF_CAPACITY: usize = 1 << 20;
const CANCEL_CHECK_STRIDE_MASK: usize = 0xFFFF;

const SLERP_MIN_NORM: f64 = 1e-12;
const SLERP_MIN_THETA: f64 = 1e-4;
const SLERP_MIN_SIN_THETA: f64 = 1e-6;

static TEMP_FILE_COUNTER: AtomicU64 = AtomicU64::new(0);

// ---- Public API types -------------------------------------------------------------------

/// Floating-point storage dtype supported for weight merging and output encoding.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MergeDtype {
    #[serde(alias = "F32")]
    F32,
    #[serde(alias = "F16")]
    F16,
    #[serde(alias = "BF16")]
    BF16,
}

impl MergeDtype {
    /// Canonical SafeTensors dtype string (`"F32"`, `"F16"`, `"BF16"`).
    #[inline]
    pub const fn as_st_str(self) -> &'static str {
        match self {
            MergeDtype::F32 => "F32",
            MergeDtype::F16 => "F16",
            MergeDtype::BF16 => "BF16",
        }
    }

    /// Lowercase label matching Tachibana conventions.
    #[inline]
    pub const fn label(self) -> &'static str {
        match self {
            MergeDtype::F32 => "f32",
            MergeDtype::F16 => "f16",
            MergeDtype::BF16 => "bf16",
        }
    }

    /// Exact byte width per scalar element.
    #[inline]
    pub const fn elem_bytes(self) -> usize {
        match self {
            MergeDtype::F32 => 4,
            MergeDtype::F16 | MergeDtype::BF16 => 2,
        }
    }
}

fn default_ties_lambda() -> f32 {
    1.0
}

/// Weight-merging algorithm and hyperparameters.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "method", rename_all = "snake_case")]
pub enum MergeMethod {
    /// `W_base + sum_i w_i * (W_i - W_base)` when `base` is `Some`, or `sum_i w_i * W_i`
    /// when `base` is `None`.
    TaskArithmetic { weights: Vec<f32> },
    /// Yadav et al. TIES with top-`density` trimming, signed-weight sign election,
    /// agreeing-term averaging, and explicit outer scaling factor `lambda` (default `1.0`).
    Ties {
        weights: Vec<f32>,
        density: f32,
        #[serde(default = "default_ties_lambda")]
        lambda: f32,
    },
    /// DARE: deterministic SplitMix64 Bernoulli drop of task deltas with `1 / (1 - drop_rate)`
    /// rescaling.
    Dare {
        weights: Vec<f32>,
        drop_rate: f32,
        seed: u64,
    },
    /// Exact 2-branch `f64`-accumulated spherical linear interpolation (`t` in `[0.0, 1.0]`).
    Slerp { t: f32 },
}

impl MergeMethod {
    /// Stable snake_case method identifier for reports and `__metadata__`.
    #[inline]
    pub const fn method_name(&self) -> &'static str {
        match self {
            MergeMethod::TaskArithmetic { .. } => "task_arithmetic",
            MergeMethod::Ties { .. } => "ties",
            MergeMethod::Dare { .. } => "dare",
            MergeMethod::Slerp { .. } => "slerp",
        }
    }
}

/// Configuration for a streaming SafeTensors weight-merge operation.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MergeRequest {
    /// Optional base checkpoint path (required for `Ties` and `Dare`; optional for
    /// `TaskArithmetic`; must be `None` for `Slerp`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub base: Option<PathBuf>,
    /// Input branch checkpoint paths.
    pub branches: Vec<PathBuf>,
    /// Destination `.safetensors` file path (required when `dry_run == false`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub output: Option<PathBuf>,
    /// Merge algorithm and hyperparameters.
    pub method: MergeMethod,
    /// Optional output dtype override for merged floating-point tensors (`F32`/`F16`/`BF16`).
    /// When `None`, each merged float tensor preserves its reference dtype (`base` if present,
    /// else branch 0). Non-float passthrough tensors always keep their exact original dtype.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub output_dtype: Option<MergeDtype>,
    /// When `true`, validates headers and cross-branch compatibility and returns a full merge
    /// plan without reading payloads or writing any output file.
    #[serde(default)]
    pub dry_run: bool,
    /// When `true`, non-float tensors (`I64`, `I32`, `U8`, etc.) that differ across branches
    /// pass through branch 0's raw bytes instead of returning an error.
    #[serde(default)]
    pub allow_passthrough_first: bool,
}

/// Action taken (or planned during `dry_run`) for one tensor in a merge.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TensorMergeAction {
    /// Floating-point tensor merged via the configured algorithm.
    Merged,
    /// Non-float tensor verified byte-identical across all branches and passed through.
    PassthroughExact,
    /// Non-float tensor differed across branches; passed through branch 0
    /// (`allow_passthrough_first == true`).
    PassthroughFirst,
    /// Dry-run plan entry for a floating-point tensor.
    PlannedMerge,
    /// Dry-run plan entry for a non-float tensor (exact byte check runs on execution).
    PlannedPassthrough,
}

/// Per-tensor summary recorded in [`MergeReport`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TensorMergeSummary {
    pub name: String,
    pub shape: Vec<usize>,
    pub input_dtype: String,
    pub output_dtype: String,
    pub num_elements: u64,
    pub output_bytes: u64,
    pub action: TensorMergeAction,
    /// For `Slerp` on executed float tensors: `true` if near-zero norm or collinearity
    /// triggered the continuous LERP fallback.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub slerp_lerp_fallback: Option<bool>,
}

/// Structured result of [`run_weight_merge`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MergeReport {
    pub schema: String,
    pub method: String,
    pub dry_run: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub base_path: Option<PathBuf>,
    pub branch_paths: Vec<PathBuf>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub output_path: Option<PathBuf>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub base_sha256: Option<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub branch_sha256s: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub output_sha256: Option<String>,
    pub total_tensors: usize,
    pub merged_tensors: usize,
    pub passthrough_tensors: usize,
    pub total_elements: u64,
    pub total_payload_bytes: u64,
    pub total_file_bytes: u64,
    pub elapsed_ms: u64,
    pub metadata: BTreeMap<String, String>,
    pub tensors: Vec<TensorMergeSummary>,
}

// ---- Cooperative cancellation -----------------------------------------------------------

#[inline]
fn check_cancelled(cancel: Option<&AtomicBool>) -> Result<()> {
    if let Some(flag) = cancel {
        if flag.load(Ordering::Relaxed) {
            return Err(anyhow!("cancelled"));
        }
    }
    Ok(())
}

// ---- Wire dtype classification ----------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum WireDtype {
    F64,
    F32,
    F16,
    BF16,
    F8E4M3,
    F8E5M2,
    I64,
    U64,
    I32,
    U32,
    I16,
    U16,
    I8,
    U8,
    Bool,
}

impl WireDtype {
    fn from_st_str(s: &str) -> Result<Self> {
        match s {
            "F64" => Ok(WireDtype::F64),
            "F32" => Ok(WireDtype::F32),
            "F16" => Ok(WireDtype::F16),
            "BF16" => Ok(WireDtype::BF16),
            "F8_E4M3" => Ok(WireDtype::F8E4M3),
            "F8_E5M2" => Ok(WireDtype::F8E5M2),
            "I64" => Ok(WireDtype::I64),
            "U64" => Ok(WireDtype::U64),
            "I32" => Ok(WireDtype::I32),
            "U32" => Ok(WireDtype::U32),
            "I16" => Ok(WireDtype::I16),
            "U16" => Ok(WireDtype::U16),
            "I8" => Ok(WireDtype::I8),
            "U8" => Ok(WireDtype::U8),
            "BOOL" => Ok(WireDtype::Bool),
            other => bail!("unsupported safetensors dtype {other:?}"),
        }
    }

    #[inline]
    const fn as_st_str(self) -> &'static str {
        match self {
            WireDtype::F64 => "F64",
            WireDtype::F32 => "F32",
            WireDtype::F16 => "F16",
            WireDtype::BF16 => "BF16",
            WireDtype::F8E4M3 => "F8_E4M3",
            WireDtype::F8E5M2 => "F8_E5M2",
            WireDtype::I64 => "I64",
            WireDtype::U64 => "U64",
            WireDtype::I32 => "I32",
            WireDtype::U32 => "U32",
            WireDtype::I16 => "I16",
            WireDtype::U16 => "U16",
            WireDtype::I8 => "I8",
            WireDtype::U8 => "U8",
            WireDtype::Bool => "BOOL",
        }
    }

    #[inline]
    const fn elem_bytes(self) -> usize {
        match self {
            WireDtype::F64 | WireDtype::I64 | WireDtype::U64 => 8,
            WireDtype::F32 | WireDtype::I32 | WireDtype::U32 => 4,
            WireDtype::F16 | WireDtype::BF16 | WireDtype::I16 | WireDtype::U16 => 2,
            WireDtype::F8E4M3 | WireDtype::F8E5M2 | WireDtype::I8 | WireDtype::U8 | WireDtype::Bool => 1,
        }
    }

    #[inline]
    const fn as_merge_float(self) -> Option<MergeDtype> {
        match self {
            WireDtype::F32 => Some(MergeDtype::F32),
            WireDtype::F16 => Some(MergeDtype::F16),
            WireDtype::BF16 => Some(MergeDtype::BF16),
            _ => None,
        }
    }

    #[inline]
    const fn is_unsupported_float(self) -> bool {
        matches!(self, WireDtype::F64 | WireDtype::F8E4M3 | WireDtype::F8E5M2)
    }
}

impl From<MergeDtype> for WireDtype {
    #[inline]
    fn from(dt: MergeDtype) -> Self {
        match dt {
            MergeDtype::F32 => WireDtype::F32,
            MergeDtype::F16 => WireDtype::F16,
            MergeDtype::BF16 => WireDtype::BF16,
        }
    }
}

// ---- Header-only streaming SafeTensors reader -------------------------------------------

#[derive(Debug, Clone)]
struct ShardSpec {
    rel_label: String,
    canon_path: PathBuf,
}

#[derive(Debug, Clone)]
struct TensorLocation {
    dtype: WireDtype,
    shape: Vec<usize>,
    shard_idx: usize,
    abs_offset: u64,
    byte_len: usize,
}

#[derive(Deserialize)]
struct ShardedIndexJson {
    weight_map: BTreeMap<String, String>,
}

#[derive(Debug)]
struct StreamingCheckpoint {
    display_name: String,
    sharded: bool,
    index_canon_path: Option<PathBuf>,
    shards: Vec<ShardSpec>,
    tensors: BTreeMap<String, TensorLocation>,
    open_shard: Option<(usize, BufReader<File>)>,
}

fn checked_shape_elements_and_bytes(
    shape: &[usize],
    elem_bytes: usize,
    tensor_name: &str,
) -> Result<(u64, u64, usize)> {
    let mut num_elems: u64 = 1;
    for &dim in shape {
        let dim_u64 = u64::try_from(dim)
            .map_err(|_| anyhow!("tensor {tensor_name:?} dimension {dim} overflows u64"))?;
        num_elems = num_elems
            .checked_mul(dim_u64)
            .ok_or_else(|| anyhow!("tensor {tensor_name:?} shape product overflow ({shape:?})"))?;
    }
    let byte_len_u64 = num_elems
        .checked_mul(elem_bytes as u64)
        .ok_or_else(|| {
            anyhow!(
                "tensor {tensor_name:?} byte size overflow ({num_elems} * {elem_bytes})"
            )
        })?;
    let byte_len = usize::try_from(byte_len_u64).map_err(|_| {
        anyhow!("tensor {tensor_name:?} byte length {byte_len_u64} exceeds usize::MAX")
    })?;
    Ok((num_elems, byte_len_u64, byte_len))
}

/// Validates that a relative shard path from a HuggingFace `.index.json` has zero `..`, root,
/// or prefix components, traverses no symlinks inside `canon_dir`, and canonicalizes inside
/// `canon_dir`.
fn resolve_guarded_shard_path(
    canon_dir: &Path,
    rel: &str,
    index_path: &Path,
) -> Result<PathBuf> {
    if rel.is_empty() || rel.contains('\0') {
        bail!("invalid empty or NUL shard path {rel:?} in {}", index_path.display());
    }
    let rel_path = Path::new(rel);
    if rel_path.is_absolute() {
        bail!("shard path {rel:?} must be relative in {}", index_path.display());
    }

    let mut cur = canon_dir.to_path_buf();
    let mut normal_components = 0usize;
    for comp in rel_path.components() {
        match comp {
            Component::CurDir => {}
            Component::Normal(seg) => {
                normal_components += 1;
                cur.push(seg);
                let meta = fs::symlink_metadata(&cur).with_context(|| {
                    format!(
                        "stat shard component {} (from {rel:?}) in {}",
                        cur.display(),
                        index_path.display()
                    )
                })?;
                if meta.file_type().is_symlink() {
                    bail!(
                        "shard path {rel:?} traverses symlink {} in {}",
                        cur.display(),
                        index_path.display()
                    );
                }
            }
            Component::ParentDir | Component::RootDir | Component::Prefix(_) => {
                bail!(
                    "shard path {rel:?} escapes index directory in {}",
                    index_path.display()
                );
            }
        }
    }

    if normal_components == 0 {
        bail!("shard path {rel:?} does not name a file in {}", index_path.display());
    }

    let canon_shard = fs::canonicalize(&cur).with_context(|| {
        format!(
            "canonicalizing shard {} in {}",
            cur.display(),
            index_path.display()
        )
    })?;
    if !canon_shard.starts_with(canon_dir) {
        bail!(
            "shard path {rel:?} resolves outside index directory {}",
            canon_dir.display()
        );
    }
    if !canon_shard.is_file() {
        bail!("shard path {rel:?} is not a regular file in {}", index_path.display());
    }
    Ok(canon_shard)
}

fn read_single_st_header(
    path: &Path,
    shard_idx: usize,
    cancel: Option<&AtomicBool>,
) -> Result<BTreeMap<String, TensorLocation>> {
    check_cancelled(cancel)?;
    let mut f = File::open(path).with_context(|| format!("opening {}", path.display()))?;
    let file_len = f
        .metadata()
        .with_context(|| format!("stat {}", path.display()))?
        .len();
    if file_len < 8 {
        bail!(
            "safetensors file {} too small ({file_len} bytes < 8)",
            path.display()
        );
    }

    let mut len_buf = [0u8; 8];
    f.read_exact(&mut len_buf)
        .with_context(|| format!("reading header length in {}", path.display()))?;
    let header_len_u64 = u64::from_le_bytes(len_buf);
    if header_len_u64 == 0 {
        bail!("safetensors header length is 0 in {}", path.display());
    }
    if header_len_u64 > MAX_ST_HEADER_BYTES as u64 {
        bail!(
            "safetensors header too large ({header_len_u64} bytes > {MAX_ST_HEADER_BYTES}) in {}",
            path.display()
        );
    }
    let data_base_offset = 8u64
        .checked_add(header_len_u64)
        .ok_or_else(|| anyhow!("safetensors header offset overflow in {}", path.display()))?;
    if data_base_offset > file_len {
        bail!(
            "safetensors header extends past EOF ({data_base_offset} > {file_len}) in {}",
            path.display()
        );
    }
    let payload_len = file_len - data_base_offset;
    let header_len = usize::try_from(header_len_u64)
        .map_err(|_| anyhow!("safetensors header length overflows usize in {}", path.display()))?;
    let mut header_bytes = vec![0u8; header_len];
    f.read_exact(&mut header_bytes)
        .with_context(|| format!("reading header JSON in {}", path.display()))?;

    let v: serde_json::Value = serde_json::from_slice(&header_bytes)
        .with_context(|| format!("parsing safetensors JSON header in {}", path.display()))?;
    let obj = v.as_object().ok_or_else(|| {
        anyhow!("safetensors header root must be a JSON object in {}", path.display())
    })?;

    let mut out = BTreeMap::new();
    for (idx, (name, entry)) in obj.iter().enumerate() {
        if (idx & 63) == 0 {
            check_cancelled(cancel)?;
        }
        if name == "__metadata__" {
            continue;
        }
        let entry_obj = entry.as_object().ok_or_else(|| {
            anyhow!("tensor {name:?} header entry must be a JSON object in {}", path.display())
        })?;
        let dtype_str = entry_obj
            .get("dtype")
            .and_then(|d| d.as_str())
            .ok_or_else(|| anyhow!("tensor {name:?} missing string dtype in {}", path.display()))?;
        let dtype = WireDtype::from_st_str(dtype_str)
            .with_context(|| format!("tensor {name:?} in {}", path.display()))?;

        let shape_arr = entry_obj
            .get("shape")
            .and_then(|s| s.as_array())
            .ok_or_else(|| anyhow!("tensor {name:?} missing shape array in {}", path.display()))?;
        let mut shape = Vec::with_capacity(shape_arr.len());
        for dim_val in shape_arr {
            // Exact integer parsing only (never as_f64()).
            let dim_u64 = dim_val.as_u64().ok_or_else(|| {
                anyhow!("tensor {name:?} has non-u64 shape dimension {dim_val} in {}", path.display())
            })?;
            let dim = usize::try_from(dim_u64).map_err(|_| {
                anyhow!("tensor {name:?} shape dimension {dim_u64} exceeds usize::MAX in {}", path.display())
            })?;
            shape.push(dim);
        }

        let (_num_elems, expected_bytes_u64, byte_len) =
            checked_shape_elements_and_bytes(&shape, dtype.elem_bytes(), name)?;

        let offsets = entry_obj
            .get("data_offsets")
            .and_then(|o| o.as_array())
            .filter(|a| a.len() == 2)
            .ok_or_else(|| {
                anyhow!("tensor {name:?} missing 2-element data_offsets in {}", path.display())
            })?;
        // Exact integer parsing only (never as_f64()).
        let start = offsets[0].as_u64().ok_or_else(|| {
            anyhow!(
                "tensor {name:?} has non-u64 start offset {} in {}",
                offsets[0],
                path.display()
            )
        })?;
        let end = offsets[1].as_u64().ok_or_else(|| {
            anyhow!(
                "tensor {name:?} has non-u64 end offset {} in {}",
                offsets[1],
                path.display()
            )
        })?;
        if end < start {
            bail!(
                "tensor {name:?} has inverted data_offsets [{start}, {end}] in {}",
                path.display()
            );
        }
        if end > payload_len {
            bail!(
                "tensor {name:?} data_offsets end {end} exceeds payload_len {payload_len} in {}",
                path.display()
            );
        }
        let span = end - start;
        if span != expected_bytes_u64 {
            bail!(
                "tensor {name:?} data_offsets span {span} != expected {expected_bytes_u64} bytes for shape {shape:?} dtype {} in {}",
                dtype.as_st_str(),
                path.display()
            );
        }
        let abs_offset = data_base_offset
            .checked_add(start)
            .ok_or_else(|| anyhow!("tensor {name:?} abs_offset overflow in {}", path.display()))?;
        let abs_end = data_base_offset
            .checked_add(end)
            .ok_or_else(|| anyhow!("tensor {name:?} abs_end overflow in {}", path.display()))?;
        if abs_end > file_len {
            bail!(
                "tensor {name:?} extends past EOF ({abs_end} > {file_len}) in {}",
                path.display()
            );
        }

        out.insert(
            name.clone(),
            TensorLocation {
                dtype,
                shape,
                shard_idx,
                abs_offset,
                byte_len,
            },
        );
    }

    Ok(out)
}

fn display_label_for_path(path: &Path) -> String {
    path.file_name()
        .map(|s| s.to_string_lossy().into_owned())
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| "checkpoint".to_string())
}

impl StreamingCheckpoint {
    fn open(path: &Path, cancel: Option<&AtomicBool>) -> Result<Self> {
        check_cancelled(cancel)?;
        if path.is_file() {
            let is_index = path
                .file_name()
                .and_then(|n| n.to_str())
                .map(|n| n.ends_with(".index.json"))
                .unwrap_or(false);
            if is_index {
                return Self::open_sharded(path, cancel);
            }
            return Self::open_single(path, cancel);
        }
        if path.is_dir() {
            let index = path.join("model.safetensors.index.json");
            if index.is_file() {
                return Self::open_sharded(&index, cancel);
            }
            let single = path.join("model.safetensors");
            if single.is_file() {
                return Self::open_single(&single, cancel);
            }
            bail!(
                "no model.safetensors.index.json or model.safetensors found in {}",
                path.display()
            );
        }
        bail!("checkpoint path does not exist: {}", path.display());
    }

    fn open_single(path: &Path, cancel: Option<&AtomicBool>) -> Result<Self> {
        let canon = fs::canonicalize(path)
            .with_context(|| format!("canonicalizing {}", path.display()))?;
        let tensors = read_single_st_header(&canon, 0, cancel)?;
        if tensors.is_empty() {
            bail!("safetensors checkpoint {} contains 0 tensors", path.display());
        }
        let label = display_label_for_path(path);
        Ok(Self {
            display_name: label.clone(),
            sharded: false,
            index_canon_path: None,
            shards: vec![ShardSpec {
                rel_label: label,
                canon_path: canon,
            }],
            tensors,
            open_shard: None,
        })
    }

    fn open_sharded(index_path: &Path, cancel: Option<&AtomicBool>) -> Result<Self> {
        check_cancelled(cancel)?;
        let index_canon = fs::canonicalize(index_path)
            .with_context(|| format!("canonicalizing sharded index {}", index_path.display()))?;
        let dir = match index_path.parent() {
            Some(p) if !p.as_os_str().is_empty() => p,
            _ => Path::new("."),
        };
        let canon_dir = fs::canonicalize(dir).with_context(|| {
            format!("canonicalizing sharded index directory {}", dir.display())
        })?;

        let max_bytes = MAX_ST_HEADER_BYTES as u64;
        let file = File::open(&index_canon)
            .with_context(|| format!("opening sharded index {}", index_path.display()))?;
        let mut raw_bytes = Vec::new();
        file.take(max_bytes + 1)
            .read_to_end(&mut raw_bytes)
            .with_context(|| format!("reading sharded index {}", index_path.display()))?;
        if (raw_bytes.len() as u64) > max_bytes {
            bail!(
                "sharded index {} too large (> {MAX_ST_HEADER_BYTES} bytes)",
                index_path.display()
            );
        }
        let raw = String::from_utf8(raw_bytes)
            .with_context(|| format!("decoding UTF-8 sharded index {}", index_path.display()))?;
        let idx: ShardedIndexJson = serde_json::from_str(&raw)
            .with_context(|| format!("parsing sharded index {}", index_path.display()))?;
        if idx.weight_map.is_empty() {
            bail!("sharded index {} has empty weight_map", index_path.display());
        }

        // Resolve every shard path with traversal + symlink guards, deduplicating deterministically.
        let mut canon_to_shard_idx: BTreeMap<PathBuf, usize> = BTreeMap::new();
        let mut shards: Vec<ShardSpec> = Vec::new();
        let mut tensor_to_shard: BTreeMap<String, usize> = BTreeMap::new();

        for (tensor_name, rel) in &idx.weight_map {
            check_cancelled(cancel)?;
            let canon_shard = resolve_guarded_shard_path(&canon_dir, rel, index_path)?;
            let shard_idx = if let Some(&existing) = canon_to_shard_idx.get(&canon_shard) {
                existing
            } else {
                let next = shards.len();
                canon_to_shard_idx.insert(canon_shard.clone(), next);
                shards.push(ShardSpec {
                    rel_label: rel.clone(),
                    canon_path: canon_shard,
                });
                next
            };
            tensor_to_shard.insert(tensor_name.clone(), shard_idx);
        }

        // Read each shard header once.
        let mut shard_headers = Vec::with_capacity(shards.len());
        for (shard_idx, shard) in shards.iter().enumerate() {
            check_cancelled(cancel)?;
            shard_headers.push(read_single_st_header(&shard.canon_path, shard_idx, cancel)?);
        }

        // Bind every mapped tensor strictly to its declared shard.
        let mut tensors = BTreeMap::new();
        for (tensor_name, shard_idx) in tensor_to_shard {
            let loc = shard_headers[shard_idx].get(&tensor_name).cloned().ok_or_else(|| {
                anyhow!(
                    "sharded index {} maps tensor {:?} to shard {:?}, but tensor is missing from shard header",
                    index_path.display(),
                    tensor_name,
                    shards[shard_idx].rel_label
                )
            })?;
            tensors.insert(tensor_name, loc);
        }

        if tensors.is_empty() {
            bail!("sharded checkpoint {} resolved 0 tensors", index_path.display());
        }

        Ok(Self {
            display_name: display_label_for_path(index_path),
            sharded: true,
            index_canon_path: Some(index_canon),
            shards,
            tensors,
            open_shard: None,
        })
    }

    fn all_canon_paths(&self) -> Vec<&Path> {
        let mut out = Vec::with_capacity(self.shards.len() + usize::from(self.index_canon_path.is_some()));
        if let Some(p) = &self.index_canon_path {
            out.push(p.as_path());
        }
        for s in &self.shards {
            out.push(s.canon_path.as_path());
        }
        out
    }

    fn reader_for_shard(&mut self, shard_idx: usize) -> Result<&mut BufReader<File>> {
        let need_reopen = match &self.open_shard {
            Some((open_idx, _)) => *open_idx != shard_idx,
            None => true,
        };
        if need_reopen {
            let path = &self.shards[shard_idx].canon_path;
            let file = File::open(path)
                .with_context(|| format!("opening shard {}", path.display()))?;
            self.open_shard = Some((shard_idx, BufReader::with_capacity(IO_BUF_CAPACITY, file)));
        }
        Ok(&mut self.open_shard.as_mut().expect("open_shard populated").1)
    }

    fn read_tensor_bytes(&mut self, name: &str) -> Result<Vec<u8>> {
        let loc = self
            .tensors
            .get(name)
            .ok_or_else(|| anyhow!("missing tensor {name:?} in {}", self.display_name))?;
        let shard_idx = loc.shard_idx;
        let abs_offset = loc.abs_offset;
        let byte_len = loc.byte_len;
        if byte_len == 0 {
            return Ok(Vec::new());
        }
        let rdr = self.reader_for_shard(shard_idx)?;
        rdr.seek(SeekFrom::Start(abs_offset))
            .with_context(|| format!("seeking tensor {name:?} at offset {abs_offset}"))?;
        let mut buf = vec![0u8; byte_len];
        rdr.read_exact(&mut buf)
            .with_context(|| format!("reading {byte_len} bytes for tensor {name:?}"))?;
        Ok(buf)
    }

    fn read_tensor_f32_finite(
        &mut self,
        name: &str,
        source_label: &str,
        cancel: Option<&AtomicBool>,
    ) -> Result<Vec<f32>> {
        let loc = self
            .tensors
            .get(name)
            .ok_or_else(|| anyhow!("missing tensor {name:?} in {source_label}"))?;
        let merge_dt = loc.dtype.as_merge_float().ok_or_else(|| {
            anyhow!(
                "tensor {name:?} in {source_label} has non-mergeable dtype {}",
                loc.dtype.as_st_str()
            )
        })?;
        let raw = self.read_tensor_bytes(name)?;
        decode_float_bytes_finite(&raw, merge_dt, name, source_label, cancel)
    }

    fn compute_sha256(&self, cancel: Option<&AtomicBool>) -> Result<String> {
        check_cancelled(cancel)?;
        if !self.sharded {
            return sha256_file_with_cancel(&self.shards[0].canon_path, cancel);
        }
        let mut hasher = Sha256::new();
        hasher.update(b"tachibana-sharded-safetensors-v1\0");
        if let Some(idx_path) = &self.index_canon_path {
            let idx_hash = sha256_file_with_cancel(idx_path, cancel)?;
            hasher.update(b"index\0");
            hasher.update(idx_hash.as_bytes());
            hasher.update(b"\n");
        }
        let mut ordered: Vec<&ShardSpec> = self.shards.iter().collect();
        ordered.sort_by(|a, b| a.rel_label.cmp(&b.rel_label));
        for shard in ordered {
            check_cancelled(cancel)?;
            let sh = sha256_file_with_cancel(&shard.canon_path, cancel)?;
            hasher.update(shard.rel_label.as_bytes());
            hasher.update(b"\0");
            hasher.update(sh.as_bytes());
            hasher.update(b"\n");
        }
        Ok(crate::hash::hex(&hasher.finalize()))
    }
}

fn sha256_file_with_cancel(path: &Path, cancel: Option<&AtomicBool>) -> Result<String> {
    check_cancelled(cancel)?;
    let mut f = File::open(path).with_context(|| format!("hashing {}", path.display()))?;
    let mut hasher = Sha256::new();
    let mut buf = vec![0u8; HASH_BUF_CAPACITY];
    loop {
        check_cancelled(cancel)?;
        let n = f
            .read(&mut buf)
            .with_context(|| format!("reading {} for SHA-256", path.display()))?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    Ok(crate::hash::hex(&hasher.finalize()))
}

// ---- Float decode / encode with explicit finite validation ------------------------------

fn decode_float_bytes_finite(
    raw: &[u8],
    dtype: MergeDtype,
    tensor_name: &str,
    source_label: &str,
    cancel: Option<&AtomicBool>,
) -> Result<Vec<f32>> {
    let eb = dtype.elem_bytes();
    if raw.len() % eb != 0 {
        bail!(
            "tensor {tensor_name:?} in {source_label} byte length {} not divisible by {eb}",
            raw.len()
        );
    }
    let n = raw.len() / eb;
    let mut out = Vec::with_capacity(n);
    match dtype {
        MergeDtype::F32 => {
            for (idx, chunk) in raw.chunks_exact(4).enumerate() {
                if (idx & CANCEL_CHECK_STRIDE_MASK) == 0 {
                    check_cancelled(cancel)?;
                }
                let v = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
                if !v.is_finite() {
                    bail!(
                        "non-finite input value ({v}) in tensor {tensor_name:?} ({source_label}, element {idx})"
                    );
                }
                out.push(v);
            }
        }
        MergeDtype::F16 => {
            for (idx, chunk) in raw.chunks_exact(2).enumerate() {
                if (idx & CANCEL_CHECK_STRIDE_MASK) == 0 {
                    check_cancelled(cancel)?;
                }
                let v = f16_to_f32(u16::from_le_bytes([chunk[0], chunk[1]]));
                if !v.is_finite() {
                    bail!(
                        "non-finite input value ({v}) in tensor {tensor_name:?} ({source_label}, element {idx})"
                    );
                }
                out.push(v);
            }
        }
        MergeDtype::BF16 => {
            for (idx, chunk) in raw.chunks_exact(2).enumerate() {
                if (idx & CANCEL_CHECK_STRIDE_MASK) == 0 {
                    check_cancelled(cancel)?;
                }
                let v = bf16_to_f32(u16::from_le_bytes([chunk[0], chunk[1]]));
                if !v.is_finite() {
                    bail!(
                        "non-finite input value ({v}) in tensor {tensor_name:?} ({source_label}, element {idx})"
                    );
                }
                out.push(v);
            }
        }
    }
    Ok(out)
}

fn encode_float_slice_finite(
    values: &[f32],
    dtype: MergeDtype,
    tensor_name: &str,
    cancel: Option<&AtomicBool>,
) -> Result<Vec<u8>> {
    let cap = values
        .len()
        .checked_mul(dtype.elem_bytes())
        .ok_or_else(|| anyhow!("output byte buffer overflow for tensor {tensor_name:?}"))?;
    let mut out = Vec::with_capacity(cap);
    match dtype {
        MergeDtype::F32 => {
            for (idx, &v) in values.iter().enumerate() {
                if (idx & CANCEL_CHECK_STRIDE_MASK) == 0 {
                    check_cancelled(cancel)?;
                }
                if !v.is_finite() {
                    bail!(
                        "non-finite merged value ({v}) in tensor {tensor_name:?} (element {idx})"
                    );
                }
                out.extend_from_slice(&v.to_le_bytes());
            }
        }
        MergeDtype::F16 => {
            for (idx, &v) in values.iter().enumerate() {
                if (idx & CANCEL_CHECK_STRIDE_MASK) == 0 {
                    check_cancelled(cancel)?;
                }
                if !v.is_finite() {
                    bail!(
                        "non-finite merged value ({v}) in tensor {tensor_name:?} (element {idx})"
                    );
                }
                out.extend_from_slice(&f32_to_f16(v).to_le_bytes());
            }
        }
        MergeDtype::BF16 => {
            for (idx, &v) in values.iter().enumerate() {
                if (idx & CANCEL_CHECK_STRIDE_MASK) == 0 {
                    check_cancelled(cancel)?;
                }
                if !v.is_finite() {
                    bail!(
                        "non-finite merged value ({v}) in tensor {tensor_name:?} (element {idx})"
                    );
                }
                out.extend_from_slice(&f32_to_bf16(v).to_le_bytes());
            }
        }
    }
    Ok(out)
}

// ---- Deterministic PRNG & hash for DARE -------------------------------------------------

#[inline]
fn fnv1a_64(bytes: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in bytes {
        h ^= b as u64;
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}

#[inline]
fn splitmix64_mix(mut z: u64) -> u64 {
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

#[inline]
fn dare_branch_key(seed: u64, tensor_name: &str, branch_idx: usize) -> u64 {
    let tensor_hash = fnv1a_64(tensor_name.as_bytes());
    let s0 = splitmix64_mix(seed.wrapping_add(0x9e37_79b9_7f4a_7c15));
    let s1 = splitmix64_mix(s0 ^ tensor_hash.wrapping_mul(0xbf58_476d_1ce4_e5b9));
    splitmix64_mix(
        s1 ^ (branch_idx as u64)
            .wrapping_add(1)
            .wrapping_mul(0x94d0_49bb_1331_11eb),
    )
}

/// Deterministic uniform `[0.0, 1.0)` sample keyed by `(seed, fnv1a_64(tensor_name), branch_idx, elem_idx)`.
#[inline]
fn dare_elem_u01(branch_key: u64, elem_idx: usize) -> f64 {
    let mixed = splitmix64_mix(
        branch_key.wrapping_add((elem_idx as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15)),
    );
    ((mixed >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
}

// ---- Request validation & merge planning ------------------------------------------------

fn validate_request(req: &MergeRequest) -> Result<()> {
    if req.branches.is_empty() {
        bail!("weight merge requires at least one branch checkpoint");
    }
    if !req.dry_run {
        match &req.output {
            Some(p) if !p.as_os_str().is_empty() => {
                if p.is_dir() {
                    bail!("output path {} is a directory, expected a .safetensors file path", p.display());
                }
            }
            _ => bail!("output path is required when dry_run is false"),
        }
    }

    match &req.method {
        MergeMethod::TaskArithmetic { weights } => {
            if weights.len() != req.branches.len() {
                bail!(
                    "task_arithmetic weights length ({}) != branches length ({})",
                    weights.len(),
                    req.branches.len()
                );
            }
            for (i, &w) in weights.iter().enumerate() {
                if !w.is_finite() {
                    bail!("task_arithmetic weight[{i}] must be finite, got {w}");
                }
            }
        }
        MergeMethod::Ties {
            weights,
            density,
            lambda,
        } => {
            if req.base.is_none() {
                bail!("ties merge requires a base checkpoint");
            }
            if weights.len() != req.branches.len() {
                bail!(
                    "ties weights length ({}) != branches length ({})",
                    weights.len(),
                    req.branches.len()
                );
            }
            for (i, &w) in weights.iter().enumerate() {
                if !w.is_finite() {
                    bail!("ties weight[{i}] must be finite, got {w}");
                }
            }
            if !density.is_finite() || *density <= 0.0 || *density > 1.0 {
                bail!("ties density must be finite and in (0.0, 1.0], got {density}");
            }
            if !lambda.is_finite() {
                bail!("ties lambda must be finite, got {lambda}");
            }
        }
        MergeMethod::Dare {
            weights,
            drop_rate,
            ..
        } => {
            if req.base.is_none() {
                bail!("dare merge requires a base checkpoint");
            }
            if weights.len() != req.branches.len() {
                bail!(
                    "dare weights length ({}) != branches length ({})",
                    weights.len(),
                    req.branches.len()
                );
            }
            for (i, &w) in weights.iter().enumerate() {
                if !w.is_finite() {
                    bail!("dare weight[{i}] must be finite, got {w}");
                }
            }
            if !drop_rate.is_finite() || *drop_rate < 0.0 || *drop_rate >= 1.0 {
                bail!("dare drop_rate must be finite and in [0.0, 1.0), got {drop_rate}");
            }
        }
        MergeMethod::Slerp { t } => {
            if req.base.is_some() {
                bail!("slerp interpolates directly between 2 branches and does not accept a base checkpoint");
            }
            if req.branches.len() != 2 {
                bail!(
                    "slerp requires exactly 2 branch checkpoints, got {}",
                    req.branches.len()
                );
            }
            if !t.is_finite() || *t < 0.0 || *t > 1.0 {
                bail!("slerp t must be finite and in [0.0, 1.0], got {t}");
            }
        }
    }

    Ok(())
}

#[derive(Debug, Clone)]
enum PlannedKind {
    Float { out_dtype: MergeDtype },
    Passthrough,
}

#[derive(Debug, Clone)]
struct PlannedTensor {
    name: String,
    shape: Vec<usize>,
    input_dtype: WireDtype,
    output_dtype: WireDtype,
    num_elems: u64,
    output_bytes: u64,
    data_start: u64,
    data_end: u64,
    kind: PlannedKind,
}

fn validate_tensor_set_equality(
    expected: &BTreeSet<String>,
    candidate: &StreamingCheckpoint,
    candidate_label: &str,
) -> Result<()> {
    let cand_keys: BTreeSet<String> = candidate.tensors.keys().cloned().collect();
    if &cand_keys == expected {
        return Ok(());
    }
    let missing: Vec<&str> = expected
        .difference(&cand_keys)
        .take(5)
        .map(String::as_str)
        .collect();
    let extra: Vec<&str> = cand_keys
        .difference(expected)
        .take(5)
        .map(String::as_str)
        .collect();
    bail!(
        "tensor name mismatch in {candidate_label} ({}): missing={missing:?}, extra={extra:?}",
        candidate.display_name
    );
}

fn build_merge_plan(
    req: &MergeRequest,
    base: Option<&StreamingCheckpoint>,
    branches: &[StreamingCheckpoint],
    cancel: Option<&AtomicBool>,
) -> Result<(Vec<PlannedTensor>, u64)> {
    let ref_ckpt = base.unwrap_or(&branches[0]);
    let expected_names: BTreeSet<String> = ref_ckpt.tensors.keys().cloned().collect();

    if let Some(b) = base {
        validate_tensor_set_equality(&expected_names, b, "base")?;
    }
    for (i, branch) in branches.iter().enumerate() {
        check_cancelled(cancel)?;
        validate_tensor_set_equality(&expected_names, branch, &format!("branch[{i}]"))?;
    }

    let mut plan = Vec::with_capacity(expected_names.len());
    let mut cursor: u64 = 0;

    for (idx, name) in expected_names.iter().enumerate() {
        if (idx & 63) == 0 {
            check_cancelled(cancel)?;
        }
        let ref_loc = &ref_ckpt.tensors[name];
        if ref_loc.dtype.is_unsupported_float() {
            bail!(
                "tensor {name:?} has unsupported float dtype {} (supported merge floats: F32, F16, BF16)",
                ref_loc.dtype.as_st_str()
            );
        }

        let is_float = ref_loc.dtype.as_merge_float().is_some();

        // Check shape & dtype compatibility against base (if present) and EVERY branch.
        for (b_idx, branch) in branches.iter().enumerate() {
            let loc = &branch.tensors[name];
            if loc.shape != ref_loc.shape {
                bail!(
                    "tensor {name:?} shape mismatch: reference has {:?}, branch[{b_idx}] has {:?}",
                    ref_loc.shape,
                    loc.shape
                );
            }
            if loc.dtype.is_unsupported_float() {
                bail!(
                    "tensor {name:?} in branch[{b_idx}] has unsupported float dtype {}",
                    loc.dtype.as_st_str()
                );
            }
            if is_float {
                if loc.dtype.as_merge_float().is_none() {
                    bail!(
                        "tensor {name:?} dtype mismatch: reference is float {}, branch[{b_idx}] is non-float {}",
                        ref_loc.dtype.as_st_str(),
                        loc.dtype.as_st_str()
                    );
                }
            } else if loc.dtype != ref_loc.dtype {
                bail!(
                    "non-float tensor {name:?} dtype mismatch: reference is {}, branch[{b_idx}] is {}",
                    ref_loc.dtype.as_st_str(),
                    loc.dtype.as_st_str()
                );
            }
        }

        let (output_dtype, kind) = if let Some(ref_float) = ref_loc.dtype.as_merge_float() {
            let out_dt = req.output_dtype.unwrap_or(ref_float);
            (WireDtype::from(out_dt), PlannedKind::Float { out_dtype: out_dt })
        } else {
            (ref_loc.dtype, PlannedKind::Passthrough)
        };

        let (num_elems, output_bytes, _byte_len_usize) =
            checked_shape_elements_and_bytes(&ref_loc.shape, output_dtype.elem_bytes(), name)?;
        let data_start = cursor;
        let data_end = cursor
            .checked_add(output_bytes)
            .ok_or_else(|| anyhow!("total output payload byte offset overflow at tensor {name:?}"))?;
        cursor = data_end;

        plan.push(PlannedTensor {
            name: name.clone(),
            shape: ref_loc.shape.clone(),
            input_dtype: ref_loc.dtype,
            output_dtype,
            num_elems,
            output_bytes,
            data_start,
            data_end,
            kind,
        });
    }

    Ok((plan, cursor))
}

// ---- Streaming per-tensor merge kernels -------------------------------------------------

fn merge_tensor_task_arithmetic(
    name: &str,
    weights: &[f32],
    base: Option<&mut StreamingCheckpoint>,
    branches: &mut [StreamingCheckpoint],
    cancel: Option<&AtomicBool>,
) -> Result<Vec<f32>> {
    check_cancelled(cancel)?;
    if let Some(base_ckpt) = base {
        let base_vals = base_ckpt.read_tensor_f32_finite(name, "base", cancel)?;
        let mut acc: Vec<f64> = base_vals.iter().map(|&x| x as f64).collect();
        for (i, branch) in branches.iter_mut().enumerate() {
            check_cancelled(cancel)?;
            let w = weights[i] as f64;
            let b_vals = branch.read_tensor_f32_finite(name, &format!("branch[{i}]"), cancel)?;
            if b_vals.len() != acc.len() {
                bail!("internal length mismatch on tensor {name:?} in branch[{i}]");
            }
            for (idx, ((a, &b), &bv)) in acc
                .iter_mut()
                .zip(base_vals.iter())
                .zip(b_vals.iter())
                .enumerate()
            {
                if (idx & CANCEL_CHECK_STRIDE_MASK) == 0 {
                    check_cancelled(cancel)?;
                }
                *a += w * ((bv as f64) - (b as f64));
            }
        }
        finalize_f64_to_f32(&acc, name)
    } else {
        let first = branches[0].read_tensor_f32_finite(name, "branch[0]", cancel)?;
        let w0 = weights[0] as f64;
        let mut acc: Vec<f64> = first.iter().map(|&x| w0 * (x as f64)).collect();
        for (i, branch) in branches.iter_mut().enumerate().skip(1) {
            check_cancelled(cancel)?;
            let w = weights[i] as f64;
            let b_vals = branch.read_tensor_f32_finite(name, &format!("branch[{i}]"), cancel)?;
            if b_vals.len() != acc.len() {
                bail!("internal length mismatch on tensor {name:?} in branch[{i}]");
            }
            for (idx, (a, &bv)) in acc.iter_mut().zip(b_vals.iter()).enumerate() {
                if (idx & CANCEL_CHECK_STRIDE_MASK) == 0 {
                    check_cancelled(cancel)?;
                }
                *a += w * (bv as f64);
            }
        }
        finalize_f64_to_f32(&acc, name)
    }
}

/// Streaming fixed Yadav et al. TIES:
/// - Computes `delta_i = W_i - W_base` one branch at a time.
/// - Trims each branch keeping the top-`density` fraction by `|delta|` (deterministic
///   `total_cmp` with lowest-index tie-break).
/// - Elects coordinate sign from `sum_i (w_i * trimmed_i)` (respecting signed weights).
/// - Averages agreeing weighted terms `(w_i * trimmed_i)` matching the elected sign.
/// - Applies explicit outer scaling factor `lambda`.
fn merge_tensor_ties(
    name: &str,
    weights: &[f32],
    density: f32,
    lambda: f32,
    base_ckpt: &mut StreamingCheckpoint,
    branches: &mut [StreamingCheckpoint],
    cancel: Option<&AtomicBool>,
) -> Result<Vec<f32>> {
    check_cancelled(cancel)?;
    let base_vals = base_ckpt.read_tensor_f32_finite(name, "base", cancel)?;
    let n = base_vals.len();
    if n == 0 {
        return Ok(Vec::new());
    }

    let mut elected_mass = vec![0.0f64; n];
    let mut pos_sum = vec![0.0f64; n];
    let mut pos_cnt = vec![0u32; n];
    let mut neg_sum = vec![0.0f64; n];
    let mut neg_cnt = vec![0u32; n];

    let keep = if density >= 1.0 {
        n
    } else {
        (((n as f64) * (density as f64)).ceil() as usize).clamp(1, n)
    };

    for (i, branch) in branches.iter_mut().enumerate() {
        check_cancelled(cancel)?;
        let w = weights[i] as f64;
        let b_vals = branch.read_tensor_f32_finite(name, &format!("branch[{i}]"), cancel)?;
        if b_vals.len() != n {
            bail!("internal length mismatch on tensor {name:?} in branch[{i}]");
        }

        let mut delta = Vec::with_capacity(n);
        for (idx, (&bv, &base_v)) in b_vals.iter().zip(base_vals.iter()).enumerate() {
            if (idx & CANCEL_CHECK_STRIDE_MASK) == 0 {
                check_cancelled(cancel)?;
            }
            let d = (bv as f64) - (base_v as f64);
            if !d.is_finite() {
                bail!("non-finite delta in tensor {name:?} (branch[{i}], element {idx})");
            }
            delta.push(d);
        }

        if keep == n {
            for (j, &d) in delta.iter().enumerate() {
                if (j & CANCEL_CHECK_STRIDE_MASK) == 0 {
                    check_cancelled(cancel)?;
                }
                let term = w * d;
                if term > 0.0 {
                    elected_mass[j] += term;
                    pos_sum[j] += term;
                    pos_cnt[j] += 1;
                } else if term < 0.0 {
                    elected_mass[j] += term;
                    neg_sum[j] += term;
                    neg_cnt[j] += 1;
                }
            }
        } else {
            let mut indices: Vec<usize> = (0..n).collect();
            indices.select_nth_unstable_by(keep - 1, |&a, &b| {
                delta[b]
                    .abs()
                    .total_cmp(&delta[a].abs())
                    .then_with(|| a.cmp(&b))
            });
            for (k_idx, &j) in indices[..keep].iter().enumerate() {
                if (k_idx & CANCEL_CHECK_STRIDE_MASK) == 0 {
                    check_cancelled(cancel)?;
                }
                let term = w * delta[j];
                if term > 0.0 {
                    elected_mass[j] += term;
                    pos_sum[j] += term;
                    pos_cnt[j] += 1;
                } else if term < 0.0 {
                    elected_mass[j] += term;
                    neg_sum[j] += term;
                    neg_cnt[j] += 1;
                }
            }
        }
    }

    let lam = lambda as f64;
    let mut out = Vec::with_capacity(n);
    for j in 0..n {
        if (j & CANCEL_CHECK_STRIDE_MASK) == 0 {
            check_cancelled(cancel)?;
        }
        let avg = if elected_mass[j] > 0.0 && pos_cnt[j] > 0 {
            pos_sum[j] / (pos_cnt[j] as f64)
        } else if elected_mass[j] < 0.0 && neg_cnt[j] > 0 {
            neg_sum[j] / (neg_cnt[j] as f64)
        } else {
            0.0
        };
        let merged = ((base_vals[j] as f64) + lam * avg) as f32;
        if !merged.is_finite() {
            bail!("non-finite merged value ({merged}) in tensor {name:?} (element {j})");
        }
        out.push(merged);
    }

    Ok(out)
}

fn merge_tensor_dare(
    name: &str,
    weights: &[f32],
    drop_rate: f32,
    seed: u64,
    base_ckpt: &mut StreamingCheckpoint,
    branches: &mut [StreamingCheckpoint],
    cancel: Option<&AtomicBool>,
) -> Result<Vec<f32>> {
    check_cancelled(cancel)?;
    let base_vals = base_ckpt.read_tensor_f32_finite(name, "base", cancel)?;
    let n = base_vals.len();
    let mut acc: Vec<f64> = base_vals.iter().map(|&x| x as f64).collect();
    let drop_p = drop_rate as f64;
    let inv_keep = 1.0 / (1.0 - drop_p);

    for (i, branch) in branches.iter_mut().enumerate() {
        check_cancelled(cancel)?;
        let w = weights[i] as f64;
        let b_vals = branch.read_tensor_f32_finite(name, &format!("branch[{i}]"), cancel)?;
        if b_vals.len() != n {
            bail!("internal length mismatch on tensor {name:?} in branch[{i}]");
        }
        let branch_key = dare_branch_key(seed, name, i);
        for (j, ((a, &base_v), &bv)) in acc
            .iter_mut()
            .zip(base_vals.iter())
            .zip(b_vals.iter())
            .enumerate()
        {
            if (j & CANCEL_CHECK_STRIDE_MASK) == 0 {
                check_cancelled(cancel)?;
            }
            if drop_p == 0.0 || dare_elem_u01(branch_key, j) >= drop_p {
                let delta = (bv as f64) - (base_v as f64);
                *a += w * (delta * inv_keep);
            }
        }
    }

    finalize_f64_to_f32(&acc, name)
}

/// Exact 2-branch `f64`-accumulated SLERP with continuous LERP fallback.
///
/// For non-degenerate vectors with norms `n0`, `n1` and angle `theta`, interpolates direction
/// spherically and magnitude linearly (`n_t = (1 - t) * n0 + t * n1`), which reduces identically
/// to Shoemake's `s0 * v0 + s1 * v1` whenever `n0 == n1` and remains continuous with LERP as
/// `theta -> 0`.
fn merge_tensor_slerp(
    name: &str,
    t: f32,
    branches: &mut [StreamingCheckpoint],
    cancel: Option<&AtomicBool>,
) -> Result<(Vec<f32>, bool)> {
    check_cancelled(cancel)?;
    let v0 = branches[0].read_tensor_f32_finite(name, "branch[0]", cancel)?;
    let v1 = branches[1].read_tensor_f32_finite(name, "branch[1]", cancel)?;
    let n = v0.len();
    if v1.len() != n {
        bail!("internal length mismatch on tensor {name:?} in slerp");
    }
    if n == 0 {
        return Ok((Vec::new(), true));
    }

    let mut norm0_sq = 0.0f64;
    let mut norm1_sq = 0.0f64;
    let mut dot = 0.0f64;
    for (idx, (&a, &b)) in v0.iter().zip(v1.iter()).enumerate() {
        if (idx & CANCEL_CHECK_STRIDE_MASK) == 0 {
            check_cancelled(cancel)?;
        }
        let af = a as f64;
        let bf = b as f64;
        norm0_sq += af * af;
        norm1_sq += bf * bf;
        dot += af * bf;
    }

    let norm0 = norm0_sq.sqrt();
    let norm1 = norm1_sq.sqrt();
    if !norm0.is_finite() || !norm1.is_finite() || !dot.is_finite() {
        bail!("non-finite norm or dot product in slerp for tensor {name:?}");
    }

    let tf = t as f64;
    let one_minus_t = 1.0 - tf;

    let (c0, c1, used_lerp_fallback) = if norm0 < SLERP_MIN_NORM || norm1 < SLERP_MIN_NORM {
        (one_minus_t, tf, true)
    } else {
        let cos_theta = (dot / (norm0 * norm1)).clamp(-1.0, 1.0);
        let theta = cos_theta.acos();
        let sin_theta = theta.sin();
        if !theta.is_finite() || theta < SLERP_MIN_THETA || sin_theta.abs() < SLERP_MIN_SIN_THETA {
            (one_minus_t, tf, true)
        } else {
            let s0 = (one_minus_t * theta).sin() / sin_theta;
            let s1 = (tf * theta).sin() / sin_theta;
            let target_norm = one_minus_t * norm0 + tf * norm1;
            (target_norm * s0 / norm0, target_norm * s1 / norm1, false)
        }
    };

    let mut out = Vec::with_capacity(n);
    for (idx, (&a, &b)) in v0.iter().zip(v1.iter()).enumerate() {
        if (idx & CANCEL_CHECK_STRIDE_MASK) == 0 {
            check_cancelled(cancel)?;
        }
        let val = (c0 * (a as f64) + c1 * (b as f64)) as f32;
        if !val.is_finite() {
            bail!("non-finite slerp output ({val}) in tensor {name:?} (element {idx})");
        }
        out.push(val);
    }

    Ok((out, used_lerp_fallback))
}

fn finalize_f64_to_f32(acc: &[f64], tensor_name: &str) -> Result<Vec<f32>> {
    let mut out = Vec::with_capacity(acc.len());
    for (idx, &v) in acc.iter().enumerate() {
        let vf = v as f32;
        if !vf.is_finite() {
            bail!("non-finite merged value ({vf}) in tensor {tensor_name:?} (element {idx})");
        }
        out.push(vf);
    }
    Ok(out)
}

fn merge_tensor_non_float(
    name: &str,
    dtype: WireDtype,
    allow_passthrough_first: bool,
    branches: &mut [StreamingCheckpoint],
    cancel: Option<&AtomicBool>,
) -> Result<(Vec<u8>, TensorMergeAction)> {
    check_cancelled(cancel)?;
    let first = branches[0].read_tensor_bytes(name)?;
    let mut all_equal = true;
    for (i, branch) in branches.iter_mut().enumerate().skip(1) {
        check_cancelled(cancel)?;
        let other = branch.read_tensor_bytes(name)?;
        if other != first {
            if !allow_passthrough_first {
                bail!(
                    "non-float tensor {name:?} ({}) differs between branch[0] and branch[{i}]; set allow_passthrough_first=true to pass through branch[0]",
                    dtype.as_st_str()
                );
            }
            all_equal = false;
            break;
        }
    }
    let action = if all_equal {
        TensorMergeAction::PassthroughExact
    } else {
        TensorMergeAction::PassthroughFirst
    };
    Ok((first, action))
}

// ---- Provenance metadata & SafeTensors header builder -----------------------------------

fn build_params_json(req: &MergeRequest) -> Result<String> {
    let params_value = match &req.method {
        MergeMethod::TaskArithmetic { weights } => serde_json::json!({
            "method": "task_arithmetic",
            "weights": weights,
            "has_base": req.base.is_some(),
            "output_dtype": req.output_dtype.map(MergeDtype::as_st_str),
            "allow_passthrough_first": req.allow_passthrough_first,
        }),
        MergeMethod::Ties {
            weights,
            density,
            lambda,
        } => serde_json::json!({
            "method": "ties",
            "weights": weights,
            "density": density,
            "lambda": lambda,
            "output_dtype": req.output_dtype.map(MergeDtype::as_st_str),
            "allow_passthrough_first": req.allow_passthrough_first,
        }),
        MergeMethod::Dare {
            weights,
            drop_rate,
            seed,
        } => serde_json::json!({
            "method": "dare",
            "weights": weights,
            "drop_rate": drop_rate,
            // Decimal string preserves full u64 precision past JS Number.MAX_SAFE_INTEGER (2^53).
            "seed": seed.to_string(),
            "output_dtype": req.output_dtype.map(MergeDtype::as_st_str),
            "allow_passthrough_first": req.allow_passthrough_first,
        }),
        MergeMethod::Slerp { t } => serde_json::json!({
            "method": "slerp",
            "t": t,
            "output_dtype": req.output_dtype.map(MergeDtype::as_st_str),
            "allow_passthrough_first": req.allow_passthrough_first,
        }),
    };
    serde_json::to_string(&params_value).context("serializing tachibana_merge_params_json")
}

fn build_provenance_metadata(
    req: &MergeRequest,
    base_sha256: Option<&str>,
    branches: &[StreamingCheckpoint],
    branch_sha256s: &[String],
) -> Result<BTreeMap<String, String>> {
    let mut meta = BTreeMap::new();
    meta.insert(
        "tachibana_merge_schema".to_string(),
        SCHEMA_WEIGHT_MERGE.to_string(),
    );
    meta.insert(
        "tachibana_merge_method".to_string(),
        req.method.method_name().to_string(),
    );
    meta.insert(
        "tachibana_merge_base_sha256".to_string(),
        base_sha256.unwrap_or("none").to_string(),
    );

    let sources: Vec<serde_json::Value> = branches
        .iter()
        .enumerate()
        .map(|(i, b)| {
            let sha = branch_sha256s.get(i).map(String::as_str).unwrap_or("");
            serde_json::json!({
                "index": i,
                "name": b.display_name,
                "sharded": b.sharded,
                "shard_count": b.shards.len(),
                "sha256": sha,
            })
        })
        .collect();
    meta.insert(
        "tachibana_merge_sources_json".to_string(),
        serde_json::to_string(&sources).context("serializing tachibana_merge_sources_json")?,
    );
    meta.insert(
        "tachibana_merge_params_json".to_string(),
        build_params_json(req)?,
    );
    Ok(meta)
}

fn build_safetensors_header_bytes(
    plan: &[PlannedTensor],
    metadata: &BTreeMap<String, String>,
) -> Result<Vec<u8>> {
    let mut root = serde_json::Map::with_capacity(plan.len() + 1);
    let mut meta_obj = serde_json::Map::with_capacity(metadata.len());
    for (k, v) in metadata {
        meta_obj.insert(k.clone(), serde_json::Value::String(v.clone()));
    }
    root.insert("__metadata__".to_string(), serde_json::Value::Object(meta_obj));

    for item in plan {
        let mut entry = serde_json::Map::with_capacity(3);
        entry.insert(
            "dtype".to_string(),
            serde_json::Value::String(item.output_dtype.as_st_str().to_string()),
        );
        entry.insert(
            "shape".to_string(),
            serde_json::Value::Array(
                item.shape
                    .iter()
                    .map(|&d| serde_json::Value::from(d as u64))
                    .collect(),
            ),
        );
        entry.insert(
            "data_offsets".to_string(),
            serde_json::Value::Array(vec![
                serde_json::Value::from(item.data_start),
                serde_json::Value::from(item.data_end),
            ]),
        );
        root.insert(item.name.clone(), serde_json::Value::Object(entry));
    }

    let bytes = serde_json::to_vec(&serde_json::Value::Object(root))
        .context("serializing output safetensors header JSON")?;
    if bytes.len() > MAX_ST_HEADER_BYTES {
        bail!(
            "generated safetensors header ({} bytes) exceeds MAX_ST_HEADER_BYTES ({MAX_ST_HEADER_BYTES})",
            bytes.len()
        );
    }
    Ok(bytes)
}

// ---- Inline SHA-256 writer & atomic temporary output file -------------------------------

struct HashingWriter<W: Write> {
    inner: W,
    hasher: Sha256,
    bytes_written: u64,
}

impl<W: Write> HashingWriter<W> {
    fn new(inner: W) -> Self {
        Self {
            inner,
            hasher: Sha256::new(),
            bytes_written: 0,
        }
    }

    fn finish(mut self) -> Result<(W, String, u64)> {
        self.inner.flush()?;
        let digest = crate::hash::hex(&self.hasher.finalize());
        Ok((self.inner, digest, self.bytes_written))
    }
}

impl<W: Write> Write for HashingWriter<W> {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        let n = self.inner.write(buf)?;
        self.hasher.update(&buf[..n]);
        self.bytes_written += n as u64;
        Ok(n)
    }

    fn flush(&mut self) -> std::io::Result<()> {
        self.inner.flush()
    }
}

struct TempOutputFile {
    tmp_path: PathBuf,
    committed: bool,
}

impl TempOutputFile {
    fn create_for(dest: &Path) -> Result<(Self, File)> {
        let parent = match dest.parent() {
            Some(p) if !p.as_os_str().is_empty() => {
                fs::create_dir_all(p)
                    .with_context(|| format!("creating output parent directory {}", p.display()))?;
                p
            }
            _ => Path::new("."),
        };
        let fname = dest
            .file_name()
            .map(|s| s.to_string_lossy().into_owned())
            .filter(|s| !s.is_empty())
            .ok_or_else(|| anyhow!("output path {} has no file name", dest.display()))?;
        let seq = TEMP_FILE_COUNTER.fetch_add(1, Ordering::Relaxed);
        let tmp_path = parent.join(format!(
            ".{fname}.tachibana-merge-tmp.{}.{seq}",
            std::process::id()
        ));
        let file = fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&tmp_path)
            .with_context(|| format!("creating temporary output {}", tmp_path.display()))?;
        Ok((
            Self {
                tmp_path,
                committed: false,
            },
            file,
        ))
    }

    fn commit(mut self, file: File, dest: &Path) -> Result<()> {
        file.sync_all().with_context(|| {
            format!("fsyncing temporary output {}", self.tmp_path.display())
        })?;
        drop(file);
        fs::rename(&self.tmp_path, dest).with_context(|| {
            format!(
                "renaming temporary output {} to {}",
                self.tmp_path.display(),
                dest.display()
            )
        })?;
        self.committed = true;
        Ok(())
    }
}

impl Drop for TempOutputFile {
    fn drop(&mut self) {
        if !self.committed {
            let _ = fs::remove_file(&self.tmp_path);
        }
    }
}

fn ensure_output_does_not_overwrite_inputs(
    output: &Path,
    base: Option<&StreamingCheckpoint>,
    branches: &[StreamingCheckpoint],
) -> Result<()> {
    if !output.exists() {
        return Ok(());
    }
    let canon_out = fs::canonicalize(output)
        .with_context(|| format!("canonicalizing existing output {}", output.display()))?;
    if let Some(b) = base {
        for p in b.all_canon_paths() {
            if p == canon_out {
                bail!(
                    "output path {} must not overwrite base checkpoint {}",
                    output.display(),
                    p.display()
                );
            }
        }
    }
    for (i, branch) in branches.iter().enumerate() {
        for p in branch.all_canon_paths() {
            if p == canon_out {
                bail!(
                    "output path {} must not overwrite branch[{i}] checkpoint {}",
                    output.display(),
                    p.display()
                );
            }
        }
    }
    Ok(())
}

// ---- Public entrypoint ------------------------------------------------------------------

/// Runs a streaming SafeTensors weight merge (or header-only compatibility plan when
/// `req.dry_run == true`).
///
/// Memory usage is `O(single-tensor)` regardless of model size or branch count. When
/// `cancel` is provided and flipped to `true`, the merge aborts cleanly with an error
/// containing `"cancelled"` and removes any uncommitted temporary output file.
pub fn run_weight_merge(
    req: &MergeRequest,
    cancel: Option<&AtomicBool>,
) -> Result<MergeReport> {
    let started = Instant::now();
    check_cancelled(cancel)?;
    validate_request(req)?;

    let mut base_ckpt = match &req.base {
        Some(path) => Some(
            StreamingCheckpoint::open(path, cancel)
                .with_context(|| format!("opening base checkpoint {}", path.display()))?,
        ),
        None => None,
    };

    let mut branch_ckpts = Vec::with_capacity(req.branches.len());
    for (i, path) in req.branches.iter().enumerate() {
        check_cancelled(cancel)?;
        let ckpt = StreamingCheckpoint::open(path, cancel)
            .with_context(|| format!("opening branch[{i}] checkpoint {}", path.display()))?;
        branch_ckpts.push(ckpt);
    }

    let (plan, total_payload_bytes) =
        build_merge_plan(req, base_ckpt.as_ref(), &branch_ckpts, cancel)?;

    let total_elements: u64 = plan
        .iter()
        .try_fold(0u64, |acc, t| acc.checked_add(t.num_elems))
        .ok_or_else(|| anyhow!("total element count overflow"))?;

    if req.dry_run {
        let mut merged_tensors = 0usize;
        let mut passthrough_tensors = 0usize;
        let mut tensors = Vec::with_capacity(plan.len());
        for item in &plan {
            let action = match item.kind {
                PlannedKind::Float { .. } => {
                    merged_tensors += 1;
                    TensorMergeAction::PlannedMerge
                }
                PlannedKind::Passthrough => {
                    passthrough_tensors += 1;
                    TensorMergeAction::PlannedPassthrough
                }
            };
            tensors.push(TensorMergeSummary {
                name: item.name.clone(),
                shape: item.shape.clone(),
                input_dtype: item.input_dtype.as_st_str().to_string(),
                output_dtype: item.output_dtype.as_st_str().to_string(),
                num_elements: item.num_elems,
                output_bytes: item.output_bytes,
                action,
                slerp_lerp_fallback: None,
            });
        }

        let mut dry_meta = BTreeMap::new();
        dry_meta.insert(
            "tachibana_merge_schema".to_string(),
            SCHEMA_WEIGHT_MERGE.to_string(),
        );
        dry_meta.insert(
            "tachibana_merge_method".to_string(),
            req.method.method_name().to_string(),
        );
        dry_meta.insert(
            "tachibana_merge_params_json".to_string(),
            build_params_json(req)?,
        );

        return Ok(MergeReport {
            schema: SCHEMA_WEIGHT_MERGE.to_string(),
            method: req.method.method_name().to_string(),
            dry_run: true,
            base_path: req.base.clone(),
            branch_paths: req.branches.clone(),
            output_path: req.output.clone(),
            base_sha256: None,
            branch_sha256s: Vec::new(),
            output_sha256: None,
            total_tensors: tensors.len(),
            merged_tensors,
            passthrough_tensors,
            total_elements,
            total_payload_bytes,
            total_file_bytes: 0,
            elapsed_ms: started.elapsed().as_millis() as u64,
            metadata: dry_meta,
            tensors,
        });
    }

    let output_path = req
        .output
        .as_ref()
        .ok_or_else(|| anyhow!("output path is required when dry_run is false"))?;
    ensure_output_does_not_overwrite_inputs(output_path, base_ckpt.as_ref(), &branch_ckpts)?;

    // Compute input checkpoint provenance digests (streamed, cancel-aware).
    let base_sha256 = match &base_ckpt {
        Some(b) => Some(b.compute_sha256(cancel)?),
        None => None,
    };
    let mut branch_sha256s = Vec::with_capacity(branch_ckpts.len());
    for branch in &branch_ckpts {
        check_cancelled(cancel)?;
        branch_sha256s.push(branch.compute_sha256(cancel)?);
    }

    let metadata = build_provenance_metadata(
        req,
        base_sha256.as_deref(),
        &branch_ckpts,
        &branch_sha256s,
    )?;
    let header_bytes = build_safetensors_header_bytes(&plan, &metadata)?;
    let header_len_bytes = (header_bytes.len() as u64).to_le_bytes();

    let (temp_guard, file) = TempOutputFile::create_for(output_path)?;
    let mut writer = HashingWriter::new(BufWriter::with_capacity(IO_BUF_CAPACITY, file));
    writer
        .write_all(&header_len_bytes)
        .context("writing safetensors header length")?;
    writer
        .write_all(&header_bytes)
        .context("writing safetensors header JSON")?;

    let mut merged_tensors = 0usize;
    let mut passthrough_tensors = 0usize;
    let mut summaries = Vec::with_capacity(plan.len());

    for item in &plan {
        check_cancelled(cancel)?;
        let (raw_bytes, action, slerp_lerp_fallback) = match item.kind {
            PlannedKind::Float { out_dtype } => {
                merged_tensors += 1;
                let (merged_vals, slerp_fallback) = match &req.method {
                    MergeMethod::TaskArithmetic { weights } => (
                        merge_tensor_task_arithmetic(
                            &item.name,
                            weights,
                            base_ckpt.as_mut(),
                            &mut branch_ckpts,
                            cancel,
                        )?,
                        None,
                    ),
                    MergeMethod::Ties {
                        weights,
                        density,
                        lambda,
                    } => {
                        let base_ref = base_ckpt
                            .as_mut()
                            .ok_or_else(|| anyhow!("ties merge requires a base checkpoint"))?;
                        (
                            merge_tensor_ties(
                                &item.name,
                                weights,
                                *density,
                                *lambda,
                                base_ref,
                                &mut branch_ckpts,
                                cancel,
                            )?,
                            None,
                        )
                    }
                    MergeMethod::Dare {
                        weights,
                        drop_rate,
                        seed,
                    } => {
                        let base_ref = base_ckpt
                            .as_mut()
                            .ok_or_else(|| anyhow!("dare merge requires a base checkpoint"))?;
                        (
                            merge_tensor_dare(
                                &item.name,
                                weights,
                                *drop_rate,
                                *seed,
                                base_ref,
                                &mut branch_ckpts,
                                cancel,
                            )?,
                            None,
                        )
                    }
                    MergeMethod::Slerp { t } => {
                        let (vals, fallback) =
                            merge_tensor_slerp(&item.name, *t, &mut branch_ckpts, cancel)?;
                        (vals, Some(fallback))
                    }
                };
                let encoded = encode_float_slice_finite(&merged_vals, out_dtype, &item.name, cancel)?;
                (encoded, TensorMergeAction::Merged, slerp_fallback)
            }
            PlannedKind::Passthrough => {
                passthrough_tensors += 1;
                let (bytes, action) = merge_tensor_non_float(
                    &item.name,
                    item.input_dtype,
                    req.allow_passthrough_first,
                    &mut branch_ckpts,
                    cancel,
                )?;
                (bytes, action, None)
            }
        };

        if raw_bytes.len() as u64 != item.output_bytes {
            bail!(
                "internal byte-length mismatch for tensor {:?}: produced {} bytes, planned {}",
                item.name,
                raw_bytes.len(),
                item.output_bytes
            );
        }

        writer
            .write_all(&raw_bytes)
            .with_context(|| format!("writing tensor {:?} payload", item.name))?;

        summaries.push(TensorMergeSummary {
            name: item.name.clone(),
            shape: item.shape.clone(),
            input_dtype: item.input_dtype.as_st_str().to_string(),
            output_dtype: item.output_dtype.as_st_str().to_string(),
            num_elements: item.num_elems,
            output_bytes: item.output_bytes,
            action,
            slerp_lerp_fallback,
        });
    }

    let (buf_writer, output_sha256, total_file_bytes) = writer.finish()?;
    let inner_file = buf_writer
        .into_inner()
        .map_err(|e| anyhow!("flushing output safetensors file: {}", e.error()))?;

    check_cancelled(cancel)?;
    temp_guard.commit(inner_file, output_path)?;

    Ok(MergeReport {
        schema: SCHEMA_WEIGHT_MERGE.to_string(),
        method: req.method.method_name().to_string(),
        dry_run: false,
        base_path: req.base.clone(),
        branch_paths: req.branches.clone(),
        output_path: Some(output_path.clone()),
        base_sha256,
        branch_sha256s,
        output_sha256: Some(output_sha256),
        total_tensors: summaries.len(),
        merged_tensors,
        passthrough_tensors,
        total_elements,
        total_payload_bytes,
        total_file_bytes,
        elapsed_ms: started.elapsed().as_millis() as u64,
        metadata,
        tensors: summaries,
    })
}

// ---- Unit tests -------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use safetensors::{tensor::TensorView, Dtype as StCrateDtype, SafeTensors};

    static TEST_DIR_SEQ: AtomicU64 = AtomicU64::new(0);

    struct TestDir {
        path: PathBuf,
    }

    impl TestDir {
        fn new(tag: &str) -> Self {
            let seq = TEST_DIR_SEQ.fetch_add(1, Ordering::Relaxed);
            let path = std::env::temp_dir().join(format!(
                "tachibana_merge_test_{tag}_{}_{seq}",
                std::process::id()
            ));
            let _ = fs::remove_dir_all(&path);
            fs::create_dir_all(&path).expect("create test dir");
            Self { path }
        }

        fn join(&self, rel: &str) -> PathBuf {
            self.path.join(rel)
        }
    }

    impl Drop for TestDir {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.path);
        }
    }

    fn f32_bytes(xs: &[f32]) -> Vec<u8> {
        let mut out = Vec::with_capacity(xs.len() * 4);
        for &x in xs {
            out.extend_from_slice(&x.to_le_bytes());
        }
        out
    }

    fn f16_bytes(xs: &[f32]) -> Vec<u8> {
        let mut out = Vec::with_capacity(xs.len() * 2);
        for &x in xs {
            out.extend_from_slice(&f32_to_f16(x).to_le_bytes());
        }
        out
    }

    fn bf16_bytes(xs: &[f32]) -> Vec<u8> {
        let mut out = Vec::with_capacity(xs.len() * 2);
        for &x in xs {
            out.extend_from_slice(&f32_to_bf16(x).to_le_bytes());
        }
        out
    }

    fn i64_bytes(xs: &[i64]) -> Vec<u8> {
        let mut out = Vec::with_capacity(xs.len() * 8);
        for &x in xs {
            out.extend_from_slice(&x.to_le_bytes());
        }
        out
    }

    fn i32_bytes(xs: &[i32]) -> Vec<u8> {
        let mut out = Vec::with_capacity(xs.len() * 4);
        for &x in xs {
            out.extend_from_slice(&x.to_le_bytes());
        }
        out
    }

    fn write_st(path: &Path, entries: &[(&str, StCrateDtype, Vec<usize>, Vec<u8>)]) {
        if let Some(p) = path.parent() {
            fs::create_dir_all(p).expect("create parent");
        }
        let views: Vec<(&str, TensorView<'_>)> = entries
            .iter()
            .map(|(name, dt, shape, data)| {
                (*name, TensorView::new(*dt, shape.clone(), data).expect("tensor view"))
            })
            .collect();
        let bytes = safetensors::serialize(views, &None).expect("serialize safetensors");
        fs::write(path, bytes).expect("write safetensors");
    }

    fn read_st_f32(path: &Path, tensor_name: &str) -> Vec<f32> {
        let raw = fs::read(path).expect("read output safetensors");
        let st = SafeTensors::deserialize(&raw).expect("valid safetensors");
        let view = st.tensor(tensor_name).expect("tensor exists");
        match view.dtype() {
            StCrateDtype::F32 => view
                .data()
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect(),
            StCrateDtype::F16 => view
                .data()
                .chunks_exact(2)
                .map(|c| f16_to_f32(u16::from_le_bytes([c[0], c[1]])))
                .collect(),
            StCrateDtype::BF16 => view
                .data()
                .chunks_exact(2)
                .map(|c| bf16_to_f32(u16::from_le_bytes([c[0], c[1]])))
                .collect(),
            other => panic!("unexpected float dtype {other:?}"),
        }
    }

    fn read_raw_metadata(path: &Path) -> BTreeMap<String, String> {
        let raw = fs::read(path).expect("read file");
        let hlen = u64::from_le_bytes(raw[..8].try_into().unwrap()) as usize;
        let v: serde_json::Value = serde_json::from_slice(&raw[8..8 + hlen]).expect("parse header");
        let meta = v["__metadata__"].as_object().expect("__metadata__ object");
        meta.iter()
            .map(|(k, val)| (k.clone(), val.as_str().expect("string metadata").to_string()))
            .collect()
    }

    fn assert_close(actual: &[f32], expected: &[f32], tol: f32) {
        assert_eq!(actual.len(), expected.len());
        for (i, (&a, &e)) in actual.iter().zip(expected.iter()).enumerate() {
            assert!(
                (a - e).abs() <= tol,
                "mismatch at index {i}: actual={a}, expected={e}, tol={tol}"
            );
        }
    }

    #[test]
    fn task_arithmetic_with_and_without_base_exact_and_provenance() {
        let dir = TestDir::new("task_arith");
        let base = dir.join("base.safetensors");
        let b0 = dir.join("b0.safetensors");
        let b1 = dir.join("b1.safetensors");
        let out_with_base = dir.join("out_base.safetensors");
        let out_no_base = dir.join("out_nobase.safetensors");

        write_st(&base, &[("w", StCrateDtype::F32, vec![4], f32_bytes(&[10.0, 20.0, -5.0, 0.5]))]);
        write_st(&b0, &[("w", StCrateDtype::F32, vec![4], f32_bytes(&[12.0, 18.0, -1.0, 1.5]))]);
        write_st(&b1, &[("w", StCrateDtype::F32, vec![4], f32_bytes(&[14.0, 26.0, -7.0, -0.5]))]);

        // With base: W_base + 0.5 * (B0 - Base) + (-0.25) * (B1 - Base)
        // [10 + 0.5*2 - 0.25*4, 20 + 0.5*(-2) - 0.25*6, -5 + 0.5*4 - 0.25*(-2), 0.5 + 0.5*1 - 0.25*(-1)]
        // = [10.0, 17.5, -2.5, 1.25]
        let req = MergeRequest {
            base: Some(base.clone()),
            branches: vec![b0.clone(), b1.clone()],
            output: Some(out_with_base.clone()),
            method: MergeMethod::TaskArithmetic {
                weights: vec![0.5, -0.25],
            },
            output_dtype: None,
            dry_run: false,
            allow_passthrough_first: false,
        };
        let report = run_weight_merge(&req, None).expect("task arithmetic with base");
        assert_eq!(report.schema, SCHEMA_WEIGHT_MERGE);
        assert_eq!(report.method, "task_arithmetic");
        assert_eq!(report.merged_tensors, 1);
        assert_eq!(report.passthrough_tensors, 0);
        assert_close(&read_st_f32(&out_with_base, "w"), &[10.0, 17.5, -2.5, 1.25], 1e-6);

        // Verify inline SHA-256 matches actual file on disk.
        let disk_sha = crate::hash::sha256_file(&out_with_base).expect("disk sha");
        assert_eq!(report.output_sha256.as_deref(), Some(disk_sha.as_str()));

        // Verify provenance __metadata__ keys.
        let meta = read_raw_metadata(&out_with_base);
        assert_eq!(meta.get("tachibana_merge_schema").map(String::as_str), Some(SCHEMA_WEIGHT_MERGE));
        assert_eq!(meta.get("tachibana_merge_method").map(String::as_str), Some("task_arithmetic"));
        assert_eq!(meta.get("tachibana_merge_base_sha256"), report.base_sha256.as_ref());
        assert!(meta.contains_key("tachibana_merge_sources_json"));
        assert!(meta.contains_key("tachibana_merge_params_json"));

        // Without base: 0.25 * B0 + 0.75 * B1
        // = [3 + 10.5, 4.5 + 19.5, -0.25 - 5.25, 0.375 - 0.375] = [13.5, 24.0, -5.5, 0.0]
        let req_nb = MergeRequest {
            base: None,
            branches: vec![b0, b1],
            output: Some(out_no_base.clone()),
            method: MergeMethod::TaskArithmetic {
                weights: vec![0.25, 0.75],
            },
            output_dtype: None,
            dry_run: false,
            allow_passthrough_first: false,
        };
        let rep_nb = run_weight_merge(&req_nb, None).expect("task arithmetic without base");
        assert_eq!(rep_nb.base_sha256, None);
        assert_eq!(read_raw_metadata(&out_no_base).get("tachibana_merge_base_sha256").map(String::as_str), Some("none"));
        assert_close(&read_st_f32(&out_no_base, "w"), &[13.5, 24.0, -5.5, 0.0], 1e-6);
    }

    #[test]
    fn ties_negative_weights_trim_and_lambda_scaling_exact() {
        let dir = TestDir::new("ties");
        let base = dir.join("base.safetensors");
        let b0 = dir.join("b0.safetensors");
        let b1 = dir.join("b1.safetensors");
        let out_l1 = dir.join("ties_l1.safetensors");
        let out_l2 = dir.join("ties_l2.safetensors");
        let out_trim = dir.join("ties_trim.safetensors");

        // base = [10, 10, 10, 10]
        // b0   = [12, 11, 15, 10.1]  -> delta0 = [+2, +1, +5, +0.1]
        // b1   = [14,  8,  9,  6.0]  -> delta1 = [+4, -2, -1, -4.0]
        write_st(&base, &[("w", StCrateDtype::F32, vec![4], f32_bytes(&[10.0, 10.0, 10.0, 10.0]))]);
        write_st(&b0, &[("w", StCrateDtype::F32, vec![4], f32_bytes(&[12.0, 11.0, 15.0, 10.1]))]);
        write_st(&b1, &[("w", StCrateDtype::F32, vec![4], f32_bytes(&[14.0, 8.0, 9.0, 6.0]))]);

        // Test 1: density = 1.0, signed weights = [-1.5, 0.5], lambda = 1.0 vs lambda = 2.0
        // Weighted terms = w_i * delta_i:
        //   elem 0: t0 = -3.0, t1 = +2.0 -> mass = -1.0 (<0) -> agreeing: [-3.0] -> avg = -3.0
        //   elem 1: t0 = -1.5, t1 = -1.0 -> mass = -2.5 (<0) -> agreeing: [-1.5, -1.0] -> avg = -1.25
        //   elem 2: t0 = -7.5, t1 = -0.5 -> mass = -8.0 (<0) -> agreeing: [-7.5, -0.5] -> avg = -4.0
        //   elem 3: t0 = -0.15, t1 = -2.0 -> mass = -2.15 (<0) -> agreeing: [-0.15, -2.0] -> avg = -1.075
        let req_l1 = MergeRequest {
            base: Some(base.clone()),
            branches: vec![b0.clone(), b1.clone()],
            output: Some(out_l1.clone()),
            method: MergeMethod::Ties {
                weights: vec![-1.5, 0.5],
                density: 1.0,
                lambda: 1.0,
            },
            output_dtype: None,
            dry_run: false,
            allow_passthrough_first: false,
        };
        run_weight_merge(&req_l1, None).expect("ties lambda=1");
        assert_close(&read_st_f32(&out_l1, "w"), &[7.0, 8.75, 6.0, 8.925], 1e-5);

        let req_l2 = MergeRequest {
            output: Some(out_l2.clone()),
            method: MergeMethod::Ties {
                weights: vec![-1.5, 0.5],
                density: 1.0,
                lambda: 2.0,
            },
            ..req_l1.clone()
        };
        run_weight_merge(&req_l2, None).expect("ties lambda=2");
        // lambda=2 doubles every merged delta: [10 - 6, 10 - 2.5, 10 - 8, 10 - 2.15] = [4.0, 7.5, 2.0, 7.85]
        assert_close(&read_st_f32(&out_l2, "w"), &[4.0, 7.5, 2.0, 7.85], 1e-5);

        // Test 2: density = 0.5 (keep top 2 of 4 per branch by |delta|), weights = [2.0, 2.0], lambda = 1.0
        //   b0 keeps indices 2 (+5) and 0 (+2) -> trimmed0 = [+2, 0, +5, 0] -> w*t0 = [+4, 0, +10, 0]
        //   b1 keeps indices 0 (+4) and 3 (-4) -> trimmed1 = [+4, 0, 0, -4] -> w*t1 = [+8, 0, 0, -8]
        //   elem 0: both positive -> avg(+4, +8) = +6.0 -> 16.0 (weight magnitude 2.0 preserved!)
        //   elem 1: both zero -> 10.0
        //   elem 2: [+10] -> avg = +10.0 -> 20.0
        //   elem 3: [-8]  -> avg = -8.0  -> 2.0
        let req_trim = MergeRequest {
            output: Some(out_trim.clone()),
            method: MergeMethod::Ties {
                weights: vec![2.0, 2.0],
                density: 0.5,
                lambda: 1.0,
            },
            ..req_l1
        };
        run_weight_merge(&req_trim, None).expect("ties density=0.5");
        assert_close(&read_st_f32(&out_trim, "w"), &[16.0, 10.0, 20.0, 2.0], 1e-5);
    }

    #[test]
    fn dare_determinism_rescaling_and_large_u64_seed_provenance() {
        let dir = TestDir::new("dare");
        let base = dir.join("base.safetensors");
        let b0 = dir.join("b0.safetensors");
        let out_a = dir.join("dare_a.safetensors");
        let out_b = dir.join("dare_b.safetensors");
        let out_c = dir.join("dare_c.safetensors");
        let out_zero_drop = dir.join("dare_drop0.safetensors");

        let n = 4096usize;
        let base_vec = vec![1.0f32; n];
        let b0_vec = vec![2.0f32; n]; // constant delta = +1.0
        write_st(&base, &[("layer.weight", StCrateDtype::F32, vec![n], f32_bytes(&base_vec))]);
        write_st(&b0, &[("layer.weight", StCrateDtype::F32, vec![n], f32_bytes(&b0_vec))]);

        let huge_seed: u64 = u64::MAX - 17; // > 2^53
        let req_a = MergeRequest {
            base: Some(base.clone()),
            branches: vec![b0.clone()],
            output: Some(out_a.clone()),
            method: MergeMethod::Dare {
                weights: vec![1.0],
                drop_rate: 0.6,
                seed: huge_seed,
            },
            output_dtype: None,
            dry_run: false,
            allow_passthrough_first: false,
        };
        let rep_a = run_weight_merge(&req_a, None).expect("dare run A");

        let req_b = MergeRequest {
            output: Some(out_b.clone()),
            ..req_a.clone()
        };
        let rep_b = run_weight_merge(&req_b, None).expect("dare run B");

        // Bit-exact determinism across runs with same seed.
        assert_eq!(rep_a.output_sha256, rep_b.output_sha256);
        let vals_a = read_st_f32(&out_a, "layer.weight");
        let vals_b = read_st_f32(&out_b, "layer.weight");
        assert_eq!(vals_a, vals_b);

        // Every element must be either base (1.0, dropped) or 1.0 + 1.0 / (1.0 - 0.6) = 3.5 (kept).
        let mut kept_count = 0usize;
        for &v in &vals_a {
            if (v - 1.0).abs() < 1e-6 {
                // dropped
            } else if (v - 3.5).abs() < 1e-5 {
                kept_count += 1;
            } else {
                panic!("unexpected DARE rescaled value {v}");
            }
        }
        let keep_frac = kept_count as f64 / n as f64;
        assert!(
            (keep_frac - 0.4).abs() < 0.05,
            "expected ~40% kept for drop_rate=0.6, got {:.3}",
            keep_frac
        );
        // Mean of rescaled values should stay unbiased near 2.0 (base 1.0 + delta 1.0).
        let mean: f64 = vals_a.iter().map(|&x| x as f64).sum::<f64>() / n as f64;
        assert!((mean - 2.0).abs() < 0.1, "unbiased DARE mean expected ~2.0, got {mean}");

        // Different seed produces different output.
        let req_c = MergeRequest {
            output: Some(out_c.clone()),
            method: MergeMethod::Dare {
                weights: vec![1.0],
                drop_rate: 0.6,
                seed: huge_seed - 1,
            },
            ..req_a.clone()
        };
        run_weight_merge(&req_c, None).expect("dare run C");
        assert_ne!(read_st_f32(&out_c, "layer.weight"), vals_a);

        // drop_rate = 0.0 keeps every element with exact 1.0 rescale.
        let req_d0 = MergeRequest {
            output: Some(out_zero_drop.clone()),
            method: MergeMethod::Dare {
                weights: vec![0.5],
                drop_rate: 0.0,
                seed: huge_seed,
            },
            ..req_a
        };
        run_weight_merge(&req_d0, None).expect("dare drop_rate=0");
        assert_close(&read_st_f32(&out_zero_drop, "layer.weight"), &vec![1.5f32; n], 1e-6);

        // Verify seed > 2^53 is stored as exact decimal string in provenance JSON.
        let meta = read_raw_metadata(&out_a);
        let params: serde_json::Value =
            serde_json::from_str(&meta["tachibana_merge_params_json"]).expect("params json");
        assert_eq!(params["seed"].as_str(), Some(huge_seed.to_string().as_str()));
    }

    #[test]
    fn slerp_norm_preservation_and_collinear_zero_fallbacks() {
        let dir = TestDir::new("slerp");
        let b0 = dir.join("b0.safetensors");
        let b1 = dir.join("b1.safetensors");
        let out = dir.join("slerp.safetensors");

        // 1. Orthogonal equal-norm vectors (norm = 5.0): [5, 0] and [0, 5] -> at t=0.5 norm stays 5.0!
        // 2. Orthogonal different-norm vectors (norm 2.0 and 6.0): at t=0.5 norm = 4.0, angle = 45 deg!
        // 3. Collinear vectors: [1, 2, 3] and [2, 4, 6] -> LERP fallback!
        // 4. Antipodal vectors: [1, 0] and [-1, 0] -> sin(pi) ~ 0 -> LERP fallback!
        // 5. Zero-norm vector: [0, 0] and [4, 2] -> norm < 1e-12 -> LERP fallback!
        write_st(
            &b0,
            &[
                ("ortho_eq", StCrateDtype::F32, vec![2], f32_bytes(&[5.0, 0.0])),
                ("ortho_diff", StCrateDtype::F32, vec![2], f32_bytes(&[2.0, 0.0])),
                ("collinear", StCrateDtype::F32, vec![3], f32_bytes(&[1.0, 2.0, 3.0])),
                ("antipodal", StCrateDtype::F32, vec![2], f32_bytes(&[1.0, 0.0])),
                ("zero_norm", StCrateDtype::F32, vec![2], f32_bytes(&[0.0, 0.0])),
            ],
        );
        write_st(
            &b1,
            &[
                ("ortho_eq", StCrateDtype::F32, vec![2], f32_bytes(&[0.0, 5.0])),
                ("ortho_diff", StCrateDtype::F32, vec![2], f32_bytes(&[0.0, 6.0])),
                ("collinear", StCrateDtype::F32, vec![3], f32_bytes(&[2.0, 4.0, 6.0])),
                ("antipodal", StCrateDtype::F32, vec![2], f32_bytes(&[-1.0, 0.0])),
                ("zero_norm", StCrateDtype::F32, vec![2], f32_bytes(&[4.0, 2.0])),
            ],
        );

        let req = MergeRequest {
            base: None,
            branches: vec![b0, b1],
            output: Some(out.clone()),
            method: MergeMethod::Slerp { t: 0.5 },
            output_dtype: None,
            dry_run: false,
            allow_passthrough_first: false,
        };
        let rep = run_weight_merge(&req, None).expect("slerp merge");

        let eq = read_st_f32(&out, "ortho_eq");
        let eq_norm = ((eq[0] as f64).hypot(eq[1] as f64)) as f32;
        assert!((eq_norm - 5.0).abs() < 1e-5, "expected exact norm 5.0, got {eq_norm}");
        let expected_eq = 5.0 / std::f32::consts::SQRT_2;
        assert_close(&eq, &[expected_eq, expected_eq], 1e-5);

        let diff = read_st_f32(&out, "ortho_diff");
        let diff_norm = ((diff[0] as f64).hypot(diff[1] as f64)) as f32;
        assert!((diff_norm - 4.0).abs() < 1e-5, "expected interpolated norm 4.0, got {diff_norm}");
        let expected_diff = 4.0 / std::f32::consts::SQRT_2;
        assert_close(&diff, &[expected_diff, expected_diff], 1e-5);

        assert_close(&read_st_f32(&out, "collinear"), &[1.5, 3.0, 4.5], 1e-6);
        assert_close(&read_st_f32(&out, "antipodal"), &[0.0, 0.0], 1e-6);
        assert_close(&read_st_f32(&out, "zero_norm"), &[2.0, 1.0], 1e-6);

        let by_name: BTreeMap<&str, Option<bool>> = rep
            .tensors
            .iter()
            .map(|t| (t.name.as_str(), t.slerp_lerp_fallback))
            .collect();
        assert_eq!(by_name["ortho_eq"], Some(false));
        assert_eq!(by_name["ortho_diff"], Some(false));
        assert_eq!(by_name["collinear"], Some(true));
        assert_eq!(by_name["antipodal"], Some(true));
        assert_eq!(by_name["zero_norm"], Some(true));
    }

    #[test]
    fn rejects_nan_and_inf_across_all_methods() {
        let dir = TestDir::new("nonfinite");
        let clean = dir.join("clean.safetensors");
        let nan_file = dir.join("nan.safetensors");
        let inf_file = dir.join("inf.safetensors");
        let out = dir.join("out.safetensors");

        write_st(&clean, &[("w", StCrateDtype::F32, vec![2], f32_bytes(&[1.0, 2.0]))]);
        write_st(&nan_file, &[("w", StCrateDtype::F32, vec![2], f32_bytes(&[1.0, f32::NAN]))]);
        write_st(&inf_file, &[("w", StCrateDtype::F32, vec![2], f32_bytes(&[f32::INFINITY, 2.0]))]);

        let cases = vec![
            MergeRequest {
                base: Some(clean.clone()),
                branches: vec![nan_file.clone()],
                output: Some(out.clone()),
                method: MergeMethod::TaskArithmetic { weights: vec![1.0] },
                output_dtype: None,
                dry_run: false,
                allow_passthrough_first: false,
            },
            MergeRequest {
                base: Some(clean.clone()),
                branches: vec![inf_file.clone()],
                output: Some(out.clone()),
                method: MergeMethod::Ties {
                    weights: vec![1.0],
                    density: 0.5,
                    lambda: 1.0,
                },
                output_dtype: None,
                dry_run: false,
                allow_passthrough_first: false,
            },
            MergeRequest {
                base: Some(nan_file.clone()),
                branches: vec![clean.clone()],
                output: Some(out.clone()),
                method: MergeMethod::Dare {
                    weights: vec![1.0],
                    drop_rate: 0.2,
                    seed: 7,
                },
                output_dtype: None,
                dry_run: false,
                allow_passthrough_first: false,
            },
            MergeRequest {
                base: None,
                branches: vec![clean.clone(), inf_file.clone()],
                output: Some(out.clone()),
                method: MergeMethod::Slerp { t: 0.5 },
                output_dtype: None,
                dry_run: false,
                allow_passthrough_first: false,
            },
        ];

        for req in cases {
            let err = run_weight_merge(&req, None).expect_err("must reject NaN/Inf");
            assert!(
                err.to_string().contains("non-finite"),
                "unexpected error message: {err:#}"
            );
            assert!(!out.exists(), "failed merge must not leave output file behind");
        }
    }

    #[test]
    fn f16_bf16_f32_and_non_float_passthrough_rules() {
        let dir = TestDir::new("dtypes");
        let base = dir.join("base.safetensors");
        let b0 = dir.join("b0.safetensors");
        let b1 = dir.join("b1.safetensors");
        let b1_diff = dir.join("b1_diff.safetensors");
        let out_ok = dir.join("out_ok.safetensors");
        let out_first = dir.join("out_first.safetensors");

        write_st(
            &base,
            &[
                ("w_f16", StCrateDtype::F16, vec![2], f16_bytes(&[1.0, -2.0])),
                ("w_bf16", StCrateDtype::BF16, vec![2], bf16_bytes(&[4.0, 8.0])),
                ("meta_i64", StCrateDtype::I64, vec![2], i64_bytes(&[10, 20])),
                ("flags_u8", StCrateDtype::U8, vec![3], vec![1, 0, 1]),
            ],
        );
        write_st(
            &b0,
            &[
                ("w_f16", StCrateDtype::F16, vec![2], f16_bytes(&[3.0, 0.0])),
                ("w_bf16", StCrateDtype::F32, vec![2], f32_bytes(&[6.0, 10.0])),
                ("meta_i64", StCrateDtype::I64, vec![2], i64_bytes(&[42, 99])),
                ("flags_u8", StCrateDtype::U8, vec![3], vec![1, 1, 0]),
            ],
        );
        write_st(
            &b1,
            &[
                ("w_f16", StCrateDtype::F16, vec![2], f16_bytes(&[5.0, 2.0])),
                ("w_bf16", StCrateDtype::BF16, vec![2], bf16_bytes(&[8.0, 12.0])),
                ("meta_i64", StCrateDtype::I64, vec![2], i64_bytes(&[42, 99])),
                ("flags_u8", StCrateDtype::U8, vec![3], vec![1, 1, 0]),
            ],
        );
        write_st(
            &b1_diff,
            &[
                ("w_f16", StCrateDtype::F16, vec![2], f16_bytes(&[5.0, 2.0])),
                ("w_bf16", StCrateDtype::BF16, vec![2], bf16_bytes(&[8.0, 12.0])),
                ("meta_i64", StCrateDtype::I64, vec![2], i64_bytes(&[42, 100])),
                ("flags_u8", StCrateDtype::U8, vec![3], vec![1, 1, 0]),
            ],
        );

        // Exact matching non-float branches succeed and preserve output_dtype for floats only.
        let req_ok = MergeRequest {
            base: Some(base.clone()),
            branches: vec![b0.clone(), b1],
            output: Some(out_ok.clone()),
            method: MergeMethod::TaskArithmetic {
                weights: vec![0.5, 0.5],
            },
            output_dtype: Some(MergeDtype::BF16),
            dry_run: false,
            allow_passthrough_first: false,
        };
        let rep_ok = run_weight_merge(&req_ok, None).expect("mixed float + exact passthrough");
        assert_eq!(rep_ok.merged_tensors, 2);
        assert_eq!(rep_ok.passthrough_tensors, 2);

        let raw = fs::read(&out_ok).expect("read out_ok");
        let st = SafeTensors::deserialize(&raw).expect("parse out_ok");
        assert_eq!(st.tensor("w_f16").unwrap().dtype(), StCrateDtype::BF16);
        assert_eq!(st.tensor("w_bf16").unwrap().dtype(), StCrateDtype::BF16);
        assert_eq!(st.tensor("meta_i64").unwrap().dtype(), StCrateDtype::I64);
        assert_eq!(st.tensor("meta_i64").unwrap().data(), i64_bytes(&[42, 99]).as_slice());
        assert_eq!(st.tensor("flags_u8").unwrap().data(), &[1, 1, 0]);
        // w_f16: [1, -2] + 0.5*[2, 2] + 0.5*[4, 4] = [4.0, 1.0]
        assert_close(&read_st_f32(&out_ok, "w_f16"), &[4.0, 1.0], 0.05);
        // w_bf16: [4, 8] + 0.5*[2, 2] + 0.5*[4, 4] = [7.0, 11.0]
        assert_close(&read_st_f32(&out_ok, "w_bf16"), &[7.0, 11.0], 0.1);

        // Disagreeing non-float branches fail when allow_passthrough_first == false.
        let req_fail = MergeRequest {
            base: Some(base.clone()),
            branches: vec![b0.clone(), b1_diff.clone()],
            output: Some(out_first.clone()),
            method: MergeMethod::TaskArithmetic {
                weights: vec![0.5, 0.5],
            },
            output_dtype: None,
            dry_run: false,
            allow_passthrough_first: false,
        };
        assert!(run_weight_merge(&req_fail, None).is_err());
        assert!(!out_first.exists());

        // Succeeds with allow_passthrough_first == true and emits branch 0's bytes.
        let req_allow = MergeRequest {
            allow_passthrough_first: true,
            ..req_fail
        };
        let rep_allow = run_weight_merge(&req_allow, None).expect("allow_passthrough_first");
        let meta_summary = rep_allow
            .tensors
            .iter()
            .find(|t| t.name == "meta_i64")
            .expect("meta_i64 summary");
        assert_eq!(meta_summary.action, TensorMergeAction::PassthroughFirst);
        let raw_first = fs::read(&out_first).expect("read out_first");
        let st_first = SafeTensors::deserialize(&raw_first).expect("parse out_first");
        assert_eq!(st_first.tensor("meta_i64").unwrap().data(), i64_bytes(&[42, 99]).as_slice());
    }

    #[test]
    fn sharded_safetensors_roundtrip() {
        let dir = TestDir::new("sharded_rt");
        let base_dir = dir.join("base_ckpt");
        let b0_dir = dir.join("b0_ckpt");
        let b1_dir = dir.join("b1_ckpt");
        let out = dir.join("merged.safetensors");

        let make_sharded = |root: &Path, a: &[f32], b: &[f32]| {
            write_st(&root.join("model-00001-of-00002.safetensors"), &[("a.weight", StCrateDtype::F32, vec![2], f32_bytes(a))]);
            write_st(&root.join("model-00002-of-00002.safetensors"), &[("b.weight", StCrateDtype::F32, vec![2], f32_bytes(b))]);
            let idx = serde_json::json!({
                "metadata": { "total_size": 16 },
                "weight_map": {
                    "a.weight": "model-00001-of-00002.safetensors",
                    "b.weight": "model-00002-of-00002.safetensors"
                }
            });
            fs::write(root.join("model.safetensors.index.json"), idx.to_string()).expect("write index");
        };

        make_sharded(&base_dir, &[1.0, 2.0], &[10.0, 20.0]);
        make_sharded(&b0_dir, &[3.0, 4.0], &[14.0, 24.0]);
        make_sharded(&b1_dir, &[5.0, 6.0], &[18.0, 28.0]);

        let req = MergeRequest {
            base: Some(base_dir.join("model.safetensors.index.json")),
            branches: vec![b0_dir, b1_dir], // directory auto-resolution
            output: Some(out.clone()),
            method: MergeMethod::TaskArithmetic {
                weights: vec![0.5, 0.5],
            },
            output_dtype: None,
            dry_run: false,
            allow_passthrough_first: false,
        };
        let rep = run_weight_merge(&req, None).expect("sharded merge");
        assert_eq!(rep.total_tensors, 2);
        // a: [1, 2] + 0.5*[2, 2] + 0.5*[4, 4] = [4.0, 5.0]
        // b: [10, 20] + 0.5*[4, 4] + 0.5*[8, 8] = [16.0, 26.0]
        assert_close(&read_st_f32(&out, "a.weight"), &[4.0, 5.0], 1e-6);
        assert_close(&read_st_f32(&out, "b.weight"), &[16.0, 26.0], 1e-6);

        let meta = read_raw_metadata(&out);
        let sources: serde_json::Value =
            serde_json::from_str(&meta["tachibana_merge_sources_json"]).expect("sources json");
        assert_eq!(sources[0]["sharded"], true);
        assert_eq!(sources[0]["shard_count"], 2);
    }

    #[test]
    fn sharded_path_traversal_and_symlink_rejected() {
        let dir = TestDir::new("traversal");
        let escape_file = dir.join("escape.safetensors");
        write_st(&escape_file, &[("w", StCrateDtype::F32, vec![1], f32_bytes(&[1.0]))]);

        let sub = dir.join("model");
        fs::create_dir_all(&sub).expect("create sub");

        // 1. Parent traversal `../escape.safetensors`
        let idx_dotdot = sub.join("dotdot.safetensors.index.json");
        fs::write(&idx_dotdot, r#"{"weight_map":{"w":"../escape.safetensors"}}"#).unwrap();
        assert!(StreamingCheckpoint::open(&idx_dotdot, None).is_err());

        // 2. Absolute path
        let idx_abs = sub.join("abs.safetensors.index.json");
        let abs_json = serde_json::json!({
            "weight_map": { "w": escape_file.to_string_lossy() }
        })
        .to_string();
        fs::write(&idx_abs, abs_json).unwrap();
        assert!(StreamingCheckpoint::open(&idx_abs, None).is_err());

        // 3. Symlink inside directory pointing outside
        #[cfg(unix)]
        {
            let link_path = sub.join("link.safetensors");
            std::os::unix::fs::symlink(&escape_file, &link_path).expect("create symlink");
            let idx_sym = sub.join("sym.safetensors.index.json");
            fs::write(&idx_sym, r#"{"weight_map":{"w":"link.safetensors"}}"#).unwrap();
            let err = StreamingCheckpoint::open(&idx_sym, None).expect_err("must reject symlink");
            assert!(
                err.to_string().contains("symlink") || err.to_string().contains("outside"),
                "unexpected symlink error: {err:#}"
            );
        }
    }

    #[test]
    fn header_shape_overflow_and_corrupt_offsets_rejected() {
        let dir = TestDir::new("corrupt_hdr");

        let write_raw_header = |name: &str, header_json: &str, payload: &[u8]| -> PathBuf {
            let p = dir.join(name);
            let hb = header_json.as_bytes();
            let mut raw = Vec::with_capacity(8 + hb.len() + payload.len());
            raw.extend_from_slice(&(hb.len() as u64).to_le_bytes());
            raw.extend_from_slice(hb);
            raw.extend_from_slice(payload);
            fs::write(&p, raw).unwrap();
            p
        };

        // 1. Shape product overflow
        let p_overflow = write_raw_header(
            "overflow.safetensors",
            &format!(
                r#"{{"w":{{"dtype":"F32","shape":[{},2],"data_offsets":[0,4]}}}}"#,
                u64::MAX
            ),
            &[0u8; 4],
        );
        assert!(StreamingCheckpoint::open(&p_overflow, None).is_err());

        // 2. Header length exceeds MAX_ST_HEADER_BYTES
        let p_huge_hdr = dir.join("huge_hdr.safetensors");
        let mut huge_raw = Vec::new();
        huge_raw.extend_from_slice(&((MAX_ST_HEADER_BYTES as u64) + 1).to_le_bytes());
        huge_raw.extend_from_slice(b"{}");
        fs::write(&p_huge_hdr, huge_raw).unwrap();
        assert!(StreamingCheckpoint::open(&p_huge_hdr, None).is_err());

        // 3. data_base_offset > file_len (truncated header)
        let p_trunc_hdr = dir.join("trunc_hdr.safetensors");
        let mut trunc_raw = Vec::new();
        trunc_raw.extend_from_slice(&1024u64.to_le_bytes());
        trunc_raw.extend_from_slice(b"{}");
        fs::write(&p_trunc_hdr, trunc_raw).unwrap();
        assert!(StreamingCheckpoint::open(&p_trunc_hdr, None).is_err());

        // 4. end > payload_len
        let p_oob = write_raw_header(
            "oob.safetensors",
            r#"{"w":{"dtype":"F32","shape":[2],"data_offsets":[0,8]}}"#,
            &[0u8; 4],
        );
        assert!(StreamingCheckpoint::open(&p_oob, None).is_err());

        // 5. Inverted offsets
        let p_inv = write_raw_header(
            "inv.safetensors",
            r#"{"w":{"dtype":"F32","shape":[1],"data_offsets":[4,0]}}"#,
            &[0u8; 8],
        );
        assert!(StreamingCheckpoint::open(&p_inv, None).is_err());

        // 6. Floating-point offset (must reject non-u64!)
        let p_float_off = write_raw_header(
            "float_off.safetensors",
            r#"{"w":{"dtype":"F32","shape":[1],"data_offsets":[0.0,4.0]}}"#,
            &[0u8; 4],
        );
        assert!(StreamingCheckpoint::open(&p_float_off, None).is_err());

        // 7. Span mismatch (shape says 2 F32 = 8 bytes, offsets span 4 bytes)
        let p_span = write_raw_header(
            "span.safetensors",
            r#"{"w":{"dtype":"F32","shape":[2],"data_offsets":[0,4]}}"#,
            &[0u8; 8],
        );
        assert!(StreamingCheckpoint::open(&p_span, None).is_err());
    }

    #[test]
    fn mismatched_branches_rejected_up_front() {
        let dir = TestDir::new("mismatch");
        let b0 = dir.join("b0.safetensors");
        let b1_extra = dir.join("b1_extra.safetensors");
        let b1_shape = dir.join("b1_shape.safetensors");
        let b1_dtype_float_vs_int = dir.join("b1_dtype1.safetensors");
        let b0_int = dir.join("b0_int.safetensors");
        let b1_int_diff = dir.join("b1_int_diff.safetensors");
        let out = dir.join("out.safetensors");

        write_st(&b0, &[("w", StCrateDtype::F32, vec![2], f32_bytes(&[1.0, 2.0]))]);
        // Extra tensor in branch 1 MUST NOT be silently dropped!
        write_st(
            &b1_extra,
            &[
                ("w", StCrateDtype::F32, vec![2], f32_bytes(&[1.0, 2.0])),
                ("extra", StCrateDtype::F32, vec![1], f32_bytes(&[3.0])),
            ],
        );
        write_st(&b1_shape, &[("w", StCrateDtype::F32, vec![3], f32_bytes(&[1.0, 2.0, 3.0]))]);
        write_st(&b1_dtype_float_vs_int, &[("w", StCrateDtype::I64, vec![2], i64_bytes(&[1, 2]))]);

        write_st(&b0_int, &[("idx", StCrateDtype::I64, vec![2], i64_bytes(&[1, 2]))]);
        write_st(&b1_int_diff, &[("idx", StCrateDtype::I32, vec![2], i32_bytes(&[1, 2]))]);

        for (lhs, rhs) in [
            (&b0, &b1_extra),
            (&b0, &b1_shape),
            (&b0, &b1_dtype_float_vs_int),
            (&b0_int, &b1_int_diff),
        ] {
            let req = MergeRequest {
                base: None,
                branches: vec![lhs.clone(), rhs.clone()],
                output: Some(out.clone()),
                method: MergeMethod::TaskArithmetic {
                    weights: vec![0.5, 0.5],
                },
                output_dtype: None,
                dry_run: false,
                allow_passthrough_first: false,
            };
            assert!(run_weight_merge(&req, None).is_err());
            assert!(!out.exists());
        }
    }

    #[test]
    fn dry_run_returns_complete_plan_and_writes_no_file() {
        let dir = TestDir::new("dry_run");
        let b0 = dir.join("b0.safetensors");
        let b1 = dir.join("b1.safetensors");
        let b1_extra = dir.join("b1_extra.safetensors");
        let out = dir.join("should_not_exist.safetensors");

        write_st(
            &b0,
            &[
                ("a", StCrateDtype::F32, vec![2, 3], f32_bytes(&[1.0; 6])),
                ("step", StCrateDtype::I64, vec![1], i64_bytes(&[7])),
            ],
        );
        write_st(
            &b1,
            &[
                ("a", StCrateDtype::F32, vec![2, 3], f32_bytes(&[2.0; 6])),
                ("step", StCrateDtype::I64, vec![1], i64_bytes(&[7])),
            ],
        );
        write_st(
            &b1_extra,
            &[
                ("a", StCrateDtype::F32, vec![2, 3], f32_bytes(&[2.0; 6])),
                ("step", StCrateDtype::I64, vec![1], i64_bytes(&[7])),
                ("sneaky", StCrateDtype::F32, vec![1], f32_bytes(&[0.0])),
            ],
        );

        let req = MergeRequest {
            base: None,
            branches: vec![b0.clone(), b1],
            output: Some(out.clone()),
            method: MergeMethod::Slerp { t: 0.5 },
            output_dtype: Some(MergeDtype::F16),
            dry_run: true,
            allow_passthrough_first: false,
        };
        let plan = run_weight_merge(&req, None).expect("dry run succeeds");
        assert!(plan.dry_run);
        assert_eq!(plan.output_sha256, None);
        assert_eq!(plan.total_file_bytes, 0);
        assert_eq!(plan.total_tensors, 2);
        assert_eq!(plan.merged_tensors, 1);
        assert_eq!(plan.passthrough_tensors, 1);
        assert_eq!(plan.total_elements, 7);
        // 6 * 2 (F16) + 1 * 8 (I64) = 20 bytes
        assert_eq!(plan.total_payload_bytes, 20);
        assert_eq!(plan.tensors[0].action, TensorMergeAction::PlannedMerge);
        assert_eq!(plan.tensors[0].output_dtype, "F16");
        assert_eq!(plan.tensors[1].action, TensorMergeAction::PlannedPassthrough);
        assert_eq!(plan.tensors[1].output_dtype, "I64");
        assert!(!out.exists(), "dry_run must not create output file");

        // Dry run still catches extra tensors in branch 1!
        let bad_req = MergeRequest {
            branches: vec![b0, b1_extra],
            ..req
        };
        assert!(run_weight_merge(&bad_req, None).is_err());
    }

    #[test]
    fn cooperative_cancel_and_overwrite_guard() {
        let dir = TestDir::new("cancel_guard");
        let b0 = dir.join("b0.safetensors");
        let b1 = dir.join("b1.safetensors");
        let out = dir.join("out.safetensors");

        write_st(&b0, &[("w", StCrateDtype::F32, vec![4], f32_bytes(&[1.0, 2.0, 3.0, 4.0]))]);
        write_st(&b1, &[("w", StCrateDtype::F32, vec![4], f32_bytes(&[2.0, 3.0, 4.0, 5.0]))]);

        let cancel = AtomicBool::new(true);
        let req = MergeRequest {
            base: None,
            branches: vec![b0.clone(), b1.clone()],
            output: Some(out.clone()),
            method: MergeMethod::TaskArithmetic {
                weights: vec![0.5, 0.5],
            },
            output_dtype: None,
            dry_run: false,
            allow_passthrough_first: false,
        };
        let err = run_weight_merge(&req, Some(&cancel)).expect_err("must cancel");
        assert!(err.to_string().contains("cancelled"), "unexpected error: {err:#}");
        assert!(!out.exists());

        // Overwriting an input checkpoint is rejected before touching disk.
        let overwrite_req = MergeRequest {
            output: Some(b0.clone()),
            ..req
        };
        assert!(run_weight_merge(&overwrite_req, None).is_err());
        assert_close(&read_st_f32(&b0, "w"), &[1.0, 2.0, 3.0, 4.0], 1e-6);
    }
}
