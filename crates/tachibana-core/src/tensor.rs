//! Unified `WeightTensor`, zero-copy `MmapRegion`, IEEE-754 F16/BF16/FP8 converters,
//! and single-file / sharded SafeTensors archive loader.

use anyhow::{anyhow, bail, Context, Result};
use safetensors::{Dtype, SafeTensors};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
#[cfg(unix)]
use std::fs::File;
use std::path::{Path, PathBuf};
use std::sync::Arc;

// ---- IEEE-754 half / bfloat16 / OCP FP8 E4M3FN pure-Rust conversions ---------------------

/// Converts an IEEE-754 binary16 (`f16`) bit pattern to `f32`.
#[inline]
pub fn f16_to_f32(bits: u16) -> f32 {
    let sign = ((bits as u32) & 0x8000) << 16;
    let exp = (bits >> 10) & 0x1F;
    let frac = (bits & 0x03FF) as u32;
    let out = if exp == 0 {
        if frac == 0 {
            sign
        } else {
            // Subnormal: normalize mantissa
            let mut m = frac;
            let mut e = 127 - 14;
            while (m & 0x0400) == 0 {
                m <<= 1;
                e -= 1;
            }
            m &= 0x03FF;
            sign | ((e as u32) << 23) | (m << 13)
        }
    } else if exp == 31 {
        if frac == 0 {
            sign | 0x7F80_0000
        } else {
            sign | 0x7FC0_0000 | (frac << 13)
        }
    } else {
        let e = (exp as u32) + (127 - 15);
        sign | (e << 23) | (frac << 13)
    };
    f32::from_bits(out)
}

/// Converts `f32` to IEEE-754 binary16 (`f16`) with round-to-nearest-even.
#[inline]
pub fn f32_to_f16(v: f32) -> u16 {
    let bits = v.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32;
    let frac = bits & 0x007F_FFFF;
    if exp == 255 {
        return if frac == 0 { sign | 0x7C00 } else { sign | 0x7E00 };
    }
    let unbiased = exp - 127;
    if unbiased > 15 {
        return sign | 0x7C00; // overflow to Inf
    }
    if unbiased < -24 {
        return sign; // underflow to signed zero
    }
    if unbiased < -14 {
        // Subnormal half
        let shift = (-14 - unbiased) as u32;
        let mant = (frac | 0x0080_0000) >> (shift + 13);
        let rem = (frac | 0x0080_0000) & ((1u32 << (shift + 13)) - 1);
        let half = 1u32 << (shift + 12);
        let round = if rem > half || (rem == half && (mant & 1) != 0) { 1 } else { 0 };
        return sign | ((mant + round) as u16);
    }
    let h_exp = ((unbiased + 15) as u16) << 10;
    let mant = (frac >> 13) as u16;
    let rem = frac & 0x1FFF;
    let round = if rem > 0x1000 || (rem == 0x1000 && (mant & 1) != 0) { 1 } else { 0 };
    sign | (h_exp + mant + round)
}

/// Converts a `bfloat16` bit pattern to `f32`.
#[inline]
pub fn bf16_to_f32(bits: u16) -> f32 {
    f32::from_bits((bits as u32) << 16)
}

/// Converts `f32` to `bfloat16` with round-to-nearest-even.
#[inline]
pub fn f32_to_bf16(v: f32) -> u16 {
    let bits = v.to_bits();
    if v.is_nan() {
        return ((bits >> 16) as u16) | 0x0040;
    }
    let lsb = (bits >> 16) & 1;
    let rounding_bias = 0x7FFF + lsb;
    ((bits.wrapping_add(rounding_bias)) >> 16) as u16
}

/// Converts an OCP FP8 E4M3FN byte (1 sign, 4 exponent bias 7, 3 mantissa, no Inf) to `f32`.
#[inline]
pub fn fp8_e4m3_to_f32(bits: u8) -> f32 {
    FP8_E4M3_LUT[bits as usize]
}

/// Precomputed 256-entry L1-resident LUT for OCP FP8 E4M3FN -> `f32`.
pub static FP8_E4M3_LUT: [f32; 256] = {
    let mut lut = [0.0f32; 256];
    let mut i = 0usize;
    while i < 256 {
        let bits = i as u8;
        let sign = if (bits & 0x80) != 0 { -1.0f32 } else { 1.0f32 };
        let exp = (bits >> 3) & 0x0F;
        let mant = bits & 0x07;
        lut[i] = if exp == 0x0F && mant == 0x07 {
            f32::NAN
        } else if exp == 0 {
            sign * (mant as f32) * (1.0f32 / 512.0)
        } else {
            let scale = f32::from_bits(((exp as u32 + 120) << 23) | ((mant as u32) << 20));
            sign * scale
        };
        i += 1;
    }
    lut
};

/// Converts an OCP E8M0 shared exponent byte to `0.5 * 2^(e - 127)` for GGML `MXFP4` blocks.
///
/// Matches GGML's `ggml_e8m0_to_fp32_half` bit-for-bit so paired integer E2M1 table entries
/// (`2 * E2M1` in `[-12..=12]`) decode directly to exact FP32 values.
#[inline]
pub fn e8m0_to_f32_half(e: u8) -> f32 {
    let bits = if e < 2 {
        0x0020_0000u32 << (e as u32)
    } else {
        ((e as u32) - 1) << 23
    };
    f32::from_bits(bits)
}

// ---- Zero-copy MmapRegion (Unix POSIX mmap + portable fallback) --------------------------

/// Read-only memory-mapped file region (`libc::mmap` on Unix, owned `Vec<u8>` elsewhere).
pub struct MmapRegion {
    #[cfg(unix)]
    ptr: *const u8,
    #[cfg(unix)]
    len: usize,
    #[cfg(not(unix))]
    data: Vec<u8>,
}

#[cfg(unix)]
unsafe impl Send for MmapRegion {}
#[cfg(unix)]
unsafe impl Sync for MmapRegion {}

#[cfg(unix)]
impl Drop for MmapRegion {
    fn drop(&mut self) {
        if !self.ptr.is_null() && self.len > 0 {
            unsafe {
                libc::munmap(self.ptr as *mut libc::c_void, self.len);
            }
        }
    }
}

impl MmapRegion {
    /// Opens `path` as a read-only memory map (Unix) or reads it into memory (non-Unix).
    pub fn open(path: &Path) -> Result<Arc<Self>> {
        #[cfg(unix)]
        {
            use std::os::unix::io::AsRawFd;
            let file = File::open(path).with_context(|| format!("opening {}", path.display()))?;
            let len = file.metadata().with_context(|| format!("stat {}", path.display()))?.len() as usize;
            if len == 0 {
                return Ok(Arc::new(Self { ptr: std::ptr::null(), len: 0 }));
            }
            let ptr = unsafe {
                libc::mmap(
                    std::ptr::null_mut(),
                    len,
                    libc::PROT_READ,
                    libc::MAP_PRIVATE,
                    file.as_raw_fd(),
                    0,
                )
            };
            if ptr == libc::MAP_FAILED {
                return Err(std::io::Error::last_os_error()).with_context(|| format!("mmap {}", path.display()));
            }
            Ok(Arc::new(Self { ptr: ptr as *const u8, len }))
        }
        #[cfg(not(unix))]
        {
            let data = std::fs::read(path).with_context(|| format!("reading {}", path.display()))?;
            Ok(Arc::new(Self { data }))
        }
    }

    #[inline]
    pub fn as_bytes(&self) -> &[u8] {
        #[cfg(unix)]
        {
            if self.len == 0 || self.ptr.is_null() {
                &[]
            } else {
                unsafe { std::slice::from_raw_parts(self.ptr, self.len) }
            }
        }
        #[cfg(not(unix))]
        {
            &self.data
        }
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.as_bytes().len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// True when backed by OS file-mapped pages rather than private heap memory.
    #[inline]
    pub fn is_file_mapped(&self) -> bool {
        cfg!(unix)
    }
}

// ---- WeightDtype & TensorStorage ---------------------------------------------------------

/// Storage element/block type of a [`WeightTensor`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum WeightDtype {
    F32,
    F16,
    BF16,
    /// GGML Q8_0: 32 int8 values + 1 f16 scale = 34 bytes/block.
    Q8_0,
    /// GGML Q4_0: 32 4-bit values (16 bytes) + 1 f16 scale = 18 bytes/block.
    Q4_0,
    /// GGML Q4_K: 256-element super-block = 144 bytes/block.
    Q4K,
    /// GGML Q5_K: 256-element super-block = 176 bytes/block.
    Q5K,
    /// GGML Q6_K: 256-element super-block = 210 bytes/block.
    Q6K,
    /// GGML IQ4_NL: 32-element non-linear 4-bit LUT block = 18 bytes/block.
    Iq4Nl,
    /// GGML MXFP4 (OCP E2M1 + E8M0): 32-element block = 17 bytes/block.
    Mxfp4,
    /// GGML TQ1_0: 256-element base-3 ternary (48 + 4 bytes + f16 scale) = 54 bytes/block.
    TQ1_0,
    /// GGML TQ2_0: 256-element 2-bit ternary (64 bytes + f16 scale) = 66 bytes/block.
    TQ2_0,
    /// OCP FP8 E4M3FN: 1 byte per weight.
    Fp8E4M3,
}

impl WeightDtype {
    /// Number of scalar elements encoded per block (`1` for unblocked dtypes).
    #[inline]
    pub const fn block_elems(self) -> usize {
        match self {
            WeightDtype::F32 | WeightDtype::F16 | WeightDtype::BF16 | WeightDtype::Fp8E4M3 => 1,
            WeightDtype::Q8_0 | WeightDtype::Q4_0 | WeightDtype::Iq4Nl | WeightDtype::Mxfp4 => 32,
            WeightDtype::Q4K | WeightDtype::Q5K | WeightDtype::Q6K | WeightDtype::TQ1_0 | WeightDtype::TQ2_0 => 256,
        }
    }

    /// Byte size of one encoded block.
    #[inline]
    pub const fn block_bytes(self) -> usize {
        match self {
            WeightDtype::F32 => 4,
            WeightDtype::F16 | WeightDtype::BF16 => 2,
            WeightDtype::Fp8E4M3 => 1,
            WeightDtype::Q8_0 => 34,
            WeightDtype::Q4_0 => 18,
            WeightDtype::Iq4Nl => 18,
            WeightDtype::Mxfp4 => 17,
            WeightDtype::Q4K => 144,
            WeightDtype::Q5K => 176,
            WeightDtype::Q6K => 210,
            WeightDtype::TQ1_0 => 54,
            WeightDtype::TQ2_0 => 66,
        }
    }

    /// Exact bytes required to store one row of `cols` elements.
    #[inline]
    pub fn row_bytes(self, cols: usize) -> Result<usize> {
        let be = self.block_elems();
        if cols % be != 0 {
            bail!("{} requires cols ({cols}) to be divisible by block size {be}", self.label());
        }
        (cols / be)
            .checked_mul(self.block_bytes())
            .ok_or_else(|| anyhow!("{} row byte size overflow for cols={cols}", self.label()))
    }

    pub const fn label(self) -> &'static str {
        match self {
            WeightDtype::F32 => "f32",
            WeightDtype::F16 => "f16",
            WeightDtype::BF16 => "bf16",
            WeightDtype::Q8_0 => "q8_0",
            WeightDtype::Q4_0 => "q4_0",
            WeightDtype::Q4K => "q4_k",
            WeightDtype::Q5K => "q5_k",
            WeightDtype::Q6K => "q6_k",
            WeightDtype::Iq4Nl => "iq4_nl",
            WeightDtype::Mxfp4 => "mxfp4",
            WeightDtype::TQ1_0 => "tq1_0",
            WeightDtype::TQ2_0 => "tq2_0",
            WeightDtype::Fp8E4M3 => "fp8_e4m3",
        }
    }
}

/// Backing storage for a [`WeightTensor`].
#[derive(Clone)]
pub enum TensorStorage {
    /// Zero-copy slice inside a memory-mapped file region.
    Mapped { region: Arc<MmapRegion>, offset: usize, len: usize },
    /// Owned raw encoded bytes (quantized blocks, F16/BF16, wasm32, synthetic fixtures).
    OwnedBytes(Arc<[u8]>),
    /// Owned aligned `Vec<f32>` (zero-overhead direct `&[f32]` access for FP32 / QAT sets).
    OwnedF32(Arc<Vec<f32>>),
}

impl TensorStorage {
    #[inline]
    pub fn as_bytes(&self) -> &[u8] {
        match self {
            TensorStorage::Mapped { region, offset, len } => &region.as_bytes()[*offset..*offset + *len],
            TensorStorage::OwnedBytes(b) => b,
            TensorStorage::OwnedF32(v) => unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, v.len() * 4) },
        }
    }

    /// Direct `&[f32]` slice when stored as `OwnedF32` or a 4-byte-aligned little-endian `F32` region.
    #[inline]
    pub fn as_f32_slice(&self, dtype: WeightDtype) -> Option<&[f32]> {
        if dtype != WeightDtype::F32 {
            return None;
        }
        match self {
            TensorStorage::OwnedF32(v) => Some(v.as_slice()),
            TensorStorage::Mapped { .. } | TensorStorage::OwnedBytes(_) => {
                #[cfg(target_endian = "little")]
                {
                    let bytes = self.as_bytes();
                    if bytes.len() % 4 == 0 && (bytes.as_ptr() as usize) % std::mem::align_of::<f32>() == 0 {
                        return Some(unsafe { std::slice::from_raw_parts(bytes.as_ptr() as *const f32, bytes.len() / 4) });
                    }
                }
                None
            }
        }
    }

    #[inline]
    pub fn byte_len(&self) -> usize {
        match self {
            TensorStorage::Mapped { len, .. } => *len,
            TensorStorage::OwnedBytes(b) => b.len(),
            TensorStorage::OwnedF32(v) => v.len().saturating_mul(4),
        }
    }

    #[inline]
    pub fn mapped_bytes(&self) -> usize {
        match self {
            TensorStorage::Mapped { region, len, .. } if region.is_file_mapped() => *len,
            _ => 0,
        }
    }

    #[inline]
    pub fn private_bytes(&self) -> usize {
        self.byte_len().saturating_sub(self.mapped_bytes())
    }
}

/// Unified 2D weight matrix (`[rows, cols]` row-major) supporting FP32, F16, BF16, FP8,
/// and native GGML/ternary quantized blocks, plus optional Eq. (11) boundary scales.
#[derive(Clone)]
pub struct WeightTensor {
    pub rows: usize,
    pub cols: usize,
    pub dtype: WeightDtype,
    pub storage: TensorStorage,
    pub scale_in: Option<Arc<Vec<f32>>>,
    pub scale_out: Option<Arc<Vec<f32>>>,
}

impl WeightTensor {
    /// Wraps an owned `Vec<f32>` as an `F32` `WeightTensor`.
    pub fn from_f32_vec(w: Vec<f32>, rows: usize, cols: usize) -> Result<Self> {
        let need = rows
            .checked_mul(cols)
            .ok_or_else(|| anyhow!("f32 weight dimensions overflow: {rows}x{cols}"))?;
        if w.len() != need {
            bail!("f32 weight length {} != {}x{}", w.len(), rows, cols);
        }
        Ok(Self {
            rows,
            cols,
            dtype: WeightDtype::F32,
            storage: TensorStorage::OwnedF32(Arc::new(w)),
            scale_in: None,
            scale_out: None,
        })
    }

    /// Wraps an `Arc<Vec<f32>>` without copying.
    pub fn from_f32_arc(w: Arc<Vec<f32>>, rows: usize, cols: usize) -> Result<Self> {
        let need = rows
            .checked_mul(cols)
            .ok_or_else(|| anyhow!("f32 weight dimensions overflow: {rows}x{cols}"))?;
        if w.len() != need {
            bail!("f32 weight length {} != {}x{}", w.len(), rows, cols);
        }
        Ok(Self {
            rows,
            cols,
            dtype: WeightDtype::F32,
            storage: TensorStorage::OwnedF32(w),
            scale_in: None,
            scale_out: None,
        })
    }

    /// Wraps raw encoded bytes (or an `mmap` slice) after validating exact byte size.
    pub fn from_storage(storage: TensorStorage, rows: usize, cols: usize, dtype: WeightDtype) -> Result<Self> {
        let rb = dtype.row_bytes(cols)?;
        let need = rb
            .checked_mul(rows)
            .ok_or_else(|| anyhow!("{} weight [{rows}x{cols}] byte size overflow", dtype.label()))?;
        if storage.byte_len() != need {
            bail!("{} weight [{rows}x{cols}] expected {need} bytes, got {}", dtype.label(), storage.byte_len());
        }
        Ok(Self { rows, cols, dtype, storage, scale_in: None, scale_out: None })
    }

    pub fn with_scales(mut self, scale_in: Option<Arc<Vec<f32>>>, scale_out: Option<Arc<Vec<f32>>>) -> Self {
        self.scale_in = scale_in;
        self.scale_out = scale_out;
        self
    }

    #[inline]
    pub fn as_f32_slice(&self) -> Option<&[f32]> {
        self.storage.as_f32_slice(self.dtype)
    }

    /// Decodes row `r` (`[cols]`) into `out` as `f32`.
    pub fn dequantize_row(&self, row: usize, out: &mut [f32]) {
        assert!(row < self.rows && out.len() >= self.cols);
        crate::quant_kernels::dequantize_row(self, row, &mut out[..self.cols]);
    }

    /// Decodes the entire weight matrix to an `f32` vector (`[rows * cols]`).
    pub fn to_f32_vec(&self) -> Vec<f32> {
        if let Some(s) = self.as_f32_slice() {
            return s.to_vec();
        }
        let mut out = vec![0f32; self.rows * self.cols];
        for r in 0..self.rows {
            self.dequantize_row(r, &mut out[r * self.cols..(r + 1) * self.cols]);
        }
        out
    }

    /// File-backed OS-mapped bytes held by this tensor (0 for heap-owned tensors).
    pub fn mapped_bytes(&self) -> usize {
        self.storage.mapped_bytes()
    }

    /// Private heap bytes held by this tensor (including optional boundary scales).
    pub fn private_bytes(&self) -> usize {
        let scales = self
            .scale_in
            .as_ref()
            .map_or(0, |v| v.len().saturating_mul(4))
            .saturating_add(self.scale_out.as_ref().map_or(0, |v| v.len().saturating_mul(4)));
        self.storage.private_bytes().saturating_add(scales)
    }

    /// Total resident footprint (mapped + private).
    pub fn resident_bytes(&self) -> usize {
        self.mapped_bytes().saturating_add(self.private_bytes())
    }
}

// ---- SafeTensors Archive (Single-File + HuggingFace Sharded Index, mmap-backed) ----------

#[derive(Debug, Clone)]
pub struct TensorMeta {
    pub dtype: WeightDtype,
    pub shape: Vec<usize>,
    pub shard_idx: usize,
    pub data_offset: usize,
    pub data_len: usize,
}

#[derive(Deserialize)]
struct ShardedIndex {
    weight_map: BTreeMap<String, String>,
}

fn map_st_dtype(dt: Dtype) -> Result<WeightDtype> {
    match dt {
        Dtype::F32 => Ok(WeightDtype::F32),
        Dtype::F16 => Ok(WeightDtype::F16),
        Dtype::BF16 => Ok(WeightDtype::BF16),
        Dtype::F8_E4M3 => Ok(WeightDtype::Fp8E4M3),
        other => bail!("unsupported safetensors dtype {other:?}"),
    }
}

/// Memory-mapped SafeTensors loader supporting single `.safetensors` files and HuggingFace
/// sharded directories (`model.safetensors.index.json`).
pub struct SafeTensorsArchive {
    shards: Vec<Arc<MmapRegion>>,
    tensors: BTreeMap<String, TensorMeta>,
}

impl SafeTensorsArchive {
    /// Opens a single `.safetensors` file, or a model directory containing either
    /// `model.safetensors.index.json` or `model.safetensors`.
    pub fn open(path: &Path) -> Result<Self> {
        if path.is_file() {
            if path.file_name().and_then(|n| n.to_str()).map(|n| n.ends_with(".index.json")).unwrap_or(false) {
                return Self::open_sharded(path);
            }
            return Self::open_files(&[path.to_path_buf()]);
        }
        let index = path.join("model.safetensors.index.json");
        if index.is_file() {
            return Self::open_sharded(&index);
        }
        let single = path.join("model.safetensors");
        if single.is_file() {
            return Self::open_files(&[single]);
        }
        bail!("no model.safetensors or model.safetensors.index.json in {}", path.display())
    }

    fn open_sharded(index_path: &Path) -> Result<Self> {
        let dir = match index_path.parent() {
            Some(p) if !p.as_os_str().is_empty() => p,
            _ => Path::new("."),
        };
        let canon_dir = std::fs::canonicalize(dir)
            .with_context(|| format!("canonicalizing sharded index directory {}", dir.display()))?;
        let raw = std::fs::read_to_string(index_path).with_context(|| format!("reading {}", index_path.display()))?;
        let idx: ShardedIndex = serde_json::from_str(&raw).with_context(|| format!("parsing {}", index_path.display()))?;
        let mut unique_files: Vec<PathBuf> = Vec::new();
        for rel in idx.weight_map.values() {
            let rel_path = Path::new(rel);
            if rel.is_empty() || rel_path.is_absolute() {
                bail!("invalid shard path {rel:?} in {}", index_path.display());
            }
            for comp in rel_path.components() {
                match comp {
                    std::path::Component::Normal(_) | std::path::Component::CurDir => {}
                    std::path::Component::ParentDir
                    | std::path::Component::RootDir
                    | std::path::Component::Prefix(_) => {
                        bail!("shard path {rel:?} escapes index directory in {}", index_path.display());
                    }
                }
            }
            let joined = dir.join(rel_path);
            let canon_shard = std::fs::canonicalize(&joined)
                .with_context(|| format!("resolving shard {} in {}", joined.display(), index_path.display()))?;
            if !canon_shard.starts_with(&canon_dir) {
                bail!("shard path {rel:?} escapes index directory {}", dir.display());
            }
            unique_files.push(canon_shard);
        }
        unique_files.sort();
        unique_files.dedup();
        if unique_files.is_empty() {
            bail!("sharded index {} has empty weight_map", index_path.display());
        }
        Self::open_files(&unique_files)
    }

    fn open_files(files: &[PathBuf]) -> Result<Self> {
        let mut shards = Vec::with_capacity(files.len());
        let mut tensors = BTreeMap::new();
        for (shard_idx, file) in files.iter().enumerate() {
            let region = MmapRegion::open(file)?;
            let bytes = region.as_bytes();
            let base_ptr = bytes.as_ptr() as usize;
            let st = SafeTensors::deserialize(bytes).map_err(|e| anyhow!("{}: {e}", file.display()))?;
            for (name, view) in st.tensors() {
                let dtype = map_st_dtype(view.dtype())?;
                let data = view.data();
                let data_offset = (data.as_ptr() as usize).checked_sub(base_ptr).ok_or_else(|| anyhow!("invalid tensor slice offset for {name}"))?;
                tensors.insert(
                    name,
                    TensorMeta { dtype, shape: view.shape().to_vec(), shard_idx, data_offset, data_len: data.len() },
                );
            }
            shards.push(region);
        }
        Ok(Self { shards, tensors })
    }

    pub fn contains(&self, name: &str) -> bool {
        self.tensors.contains_key(name)
    }

    pub fn tensor_meta(&self, name: &str) -> Option<&TensorMeta> {
        self.tensors.get(name)
    }

    pub fn tensor_names(&self) -> impl Iterator<Item = &str> {
        self.tensors.keys().map(String::as_str)
    }

    pub fn shard_count(&self) -> usize {
        self.shards.len()
    }

    /// Loads a 2D weight matrix as a zero-copy `mmap`-backed [`WeightTensor`] in its native dtype.
    pub fn load_weight_2d(&self, name: &str) -> Result<WeightTensor> {
        let meta = self.tensors.get(name).ok_or_else(|| anyhow!("missing tensor {name}"))?;
        if meta.shape.len() != 2 {
            bail!("tensor {name} has shape {:?}, expected 2D", meta.shape);
        }
        let storage = TensorStorage::Mapped {
            region: self.shards[meta.shard_idx].clone(),
            offset: meta.data_offset,
            len: meta.data_len,
        };
        WeightTensor::from_storage(storage, meta.shape[0], meta.shape[1], meta.dtype)
    }

    /// Slices a 3D stacked weight tensor `[n, rows, cols]` (e.g. HF Transformers v5 fused MoE
    /// `mlp.experts.gate_up_proj` / `down_proj`) into `n` zero-copy `mmap`-backed 2D [`WeightTensor`]s.
    pub fn load_weight_3d_slices(&self, name: &str) -> Result<Vec<WeightTensor>> {
        let meta = self.tensors.get(name).ok_or_else(|| anyhow!("missing tensor {name}"))?;
        if meta.shape.len() != 3 {
            bail!("tensor {name} has shape {:?}, expected 3D", meta.shape);
        }
        let (n, rows, cols) = (meta.shape[0], meta.shape[1], meta.shape[2]);
        let rb = meta.dtype.row_bytes(cols)?;
        let slice_bytes = rows
            .checked_mul(rb)
            .ok_or_else(|| anyhow!("tensor {name} slice byte size overflow ({rows} * {rb})"))?;
        let total_bytes = slice_bytes
            .checked_mul(n)
            .ok_or_else(|| anyhow!("tensor {name} total byte size overflow ({n} * {rows} * {rb})"))?;
        if total_bytes != meta.data_len {
            bail!("tensor {name} byte size {} != {n} * {rows} * {rb}", meta.data_len);
        }
        let mut out = Vec::with_capacity(n);
        for i in 0..n {
            let offset = i
                .checked_mul(slice_bytes)
                .and_then(|o| meta.data_offset.checked_add(o))
                .ok_or_else(|| anyhow!("tensor {name} slice {i} offset overflow"))?;
            let storage = TensorStorage::Mapped {
                region: self.shards[meta.shard_idx].clone(),
                offset,
                len: slice_bytes,
            };
            out.push(WeightTensor::from_storage(storage, rows, cols, meta.dtype)?);
        }
        Ok(out)
    }

    /// Loads any tensor (`F32`, `F16`, `BF16`, `FP8`) as an owned `Vec<f32>`.
    pub fn load_f32_vec(&self, name: &str) -> Result<Vec<f32>> {
        let meta = self.tensors.get(name).ok_or_else(|| anyhow!("missing tensor {name}"))?;
        let data = &self.shards[meta.shard_idx].as_bytes()[meta.data_offset..meta.data_offset + meta.data_len];
        let out = match meta.dtype {
            WeightDtype::F32 => data.chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect(),
            WeightDtype::F16 => data.chunks_exact(2).map(|b| f16_to_f32(u16::from_le_bytes([b[0], b[1]]))).collect(),
            WeightDtype::BF16 => data.chunks_exact(2).map(|b| bf16_to_f32(u16::from_le_bytes([b[0], b[1]]))).collect(),
            WeightDtype::Fp8E4M3 => data.iter().map(|&b| fp8_e4m3_to_f32(b)).collect(),
            other => bail!("tensor {name} has blocked dtype {}, cannot decode flat without shape", other.label()),
        };
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn f16_bf16_fp8_conversions_match_ieee() {
        for &x in &[0.0f32, -0.0, 1.0, -1.0, 0.5, -3.25, 65504.0, 1e-5, -0.00012207031] {
            let h = f32_to_f16(x);
            let back = f16_to_f32(h);
            assert!((back - x).abs() <= x.abs() * 1e-3 + 1e-5, "f16 roundtrip {x} -> {h:#06x} -> {back}");
        }
        for &x in &[0.0f32, 1.0, -2.5, 123.5, -0.00390625] {
            let b = f32_to_bf16(x);
            let back = bf16_to_f32(b);
            assert!((back - x).abs() <= x.abs() * 1e-2 + 1e-6, "bf16 roundtrip {x} -> {back}");
        }
        // FP8 E4M3FN: 0x38 = exp 7 (bias 7 -> 2^0), mant 0 -> 1.0; 0xB8 -> -1.0; 0x3C -> 1.5
        assert_eq!(fp8_e4m3_to_f32(0x38), 1.0);
        assert_eq!(fp8_e4m3_to_f32(0xB8), -1.0);
        assert_eq!(fp8_e4m3_to_f32(0x3C), 1.5);
        assert!(fp8_e4m3_to_f32(0x7F).is_nan());
    }

    #[test]
    fn safetensors_open_sharded_rejects_parent_traversal_and_absolute_paths() {
        let base = std::env::temp_dir().join(format!("tachibana_shard_test_{}", std::process::id()));
        let sub = base.join("model");
        std::fs::create_dir_all(&sub).unwrap();
        let st_bytes = safetensors::serialize(
            [("w", safetensors::tensor::TensorView::new(Dtype::F32, vec![1], &[0, 0, 0, 0]).unwrap())],
            &None,
        )
        .unwrap();
        std::fs::write(base.join("escape.safetensors"), &st_bytes).unwrap();

        let idx_rel = sub.join("model.safetensors.index.json");
        std::fs::write(&idx_rel, r#"{"weight_map":{"w":"../escape.safetensors"}}"#).unwrap();
        assert!(SafeTensorsArchive::open(&idx_rel).is_err());

        let abs_target = base.join("escape.safetensors");
        let idx_abs = sub.join("abs.safetensors.index.json");
        let abs_json = serde_json::json!({ "weight_map": { "w": abs_target.to_string_lossy() } }).to_string();
        std::fs::write(&idx_abs, abs_json).unwrap();
        assert!(SafeTensorsArchive::open(&idx_abs).is_err());

        let _ = std::fs::remove_dir_all(&base);
    }

    #[test]
    fn row_bytes_and_tensor_constructors_reject_overflow() {
        assert!(WeightDtype::F32.row_bytes(usize::MAX).is_err());
        assert!(WeightDtype::F16.row_bytes(usize::MAX).is_err());
        assert!(WeightDtype::BF16.row_bytes(usize::MAX).is_err());
        let huge_q8_cols = usize::MAX - (usize::MAX % 32);
        assert!(WeightDtype::Q8_0.row_bytes(huge_q8_cols).is_err());

        let empty = TensorStorage::OwnedBytes(Arc::from([]));
        assert!(WeightTensor::from_storage(empty, usize::MAX, 4, WeightDtype::F32).is_err());
        assert!(WeightTensor::from_f32_vec(Vec::new(), usize::MAX, 2).is_err());
        assert!(WeightTensor::from_f32_arc(Arc::new(Vec::new()), usize::MAX, 2).is_err());
    }
}
