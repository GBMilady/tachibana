//! Pure-Rust GGUF (v2 / v3) binary container reader and writer.
//!
//! Reads headers, metadata KV pairs, and tensor descriptors directly from a zero-copy
//! [`MmapRegion`] (or owned byte buffer for `wasm32` / tests) and exposes tensors as
//! [`WeightTensor`] handles with native quantized block storage (`Q8_0`, `Q4_0`, `Q4_K`,
//! `Q6_K`, `TQ1_0`, `TQ2_0`, `F16`, `BF16`, `F32`).

use crate::tensor::{bf16_to_f32, f16_to_f32, MmapRegion, TensorStorage, WeightDtype, WeightTensor};
use anyhow::{anyhow, bail, Result};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::path::Path;
use std::sync::Arc;

const GGUF_MAGIC: &[u8; 4] = b"GGUF";
const DEFAULT_ALIGNMENT: usize = 32;

/// GGML tensor type IDs from the GGUF specification.
///
/// Types with pure-Rust kernels in `tachibana-core` have dedicated variants; other GGML
/// quantizations (such as `Q5_K`, `Q3_K`, `Q2_K`, `IQ*`, `MXFP4`, `NVFP4`) are preserved
/// as [`GgmlType::Other`] so headers and metadata of any GGUF (including Qwen4, DFlash2,
/// and Inkling 2 Mini) can always be inspected cleanly.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GgmlType {
    F32,
    F16,
    Q4_0,
    Q8_0,
    Q4K,
    Q5K,
    Q6K,
    Iq4Nl,
    BF16,
    TQ1_0,
    TQ2_0,
    Mxfp4,
    Other(u32),
}

impl GgmlType {
    /// Strict conversion accepting only tensor types with native pure-Rust kernels.
    pub fn from_u32(v: u32) -> Result<Self> {
        match Self::from_u32_lossy(v) {
            GgmlType::Other(other) => bail!("unsupported GGML tensor type id {other}"),
            known => Ok(known),
        }
    }

    /// Lossless conversion that preserves any valid GGML type ID for header inspection.
    pub const fn from_u32_lossy(v: u32) -> Self {
        match v {
            0 => GgmlType::F32,
            1 => GgmlType::F16,
            2 => GgmlType::Q4_0,
            8 => GgmlType::Q8_0,
            12 => GgmlType::Q4K,
            13 => GgmlType::Q5K,
            14 => GgmlType::Q6K,
            20 => GgmlType::Iq4Nl,
            30 => GgmlType::BF16,
            34 => GgmlType::TQ1_0,
            35 => GgmlType::TQ2_0,
            39 => GgmlType::Mxfp4,
            other => GgmlType::Other(other),
        }
    }

    pub const fn raw_id(self) -> u32 {
        match self {
            GgmlType::F32 => 0,
            GgmlType::F16 => 1,
            GgmlType::Q4_0 => 2,
            GgmlType::Q8_0 => 8,
            GgmlType::Q4K => 12,
            GgmlType::Q5K => 13,
            GgmlType::Q6K => 14,
            GgmlType::Iq4Nl => 20,
            GgmlType::BF16 => 30,
            GgmlType::TQ1_0 => 34,
            GgmlType::TQ2_0 => 35,
            GgmlType::Mxfp4 => 39,
            GgmlType::Other(id) => id,
        }
    }

    pub fn name(self) -> String {
        match self.raw_id() {
            0 => "F32".into(),
            1 => "F16".into(),
            2 => "Q4_0".into(),
            3 => "Q4_1".into(),
            6 => "Q5_0".into(),
            7 => "Q5_1".into(),
            8 => "Q8_0".into(),
            9 => "Q8_1".into(),
            10 => "Q2_K".into(),
            11 => "Q3_K".into(),
            12 => "Q4_K".into(),
            13 => "Q5_K".into(),
            14 => "Q6_K".into(),
            15 => "Q8_K".into(),
            16 => "IQ2_XXS".into(),
            17 => "IQ2_XS".into(),
            18 => "IQ3_XXS".into(),
            19 => "IQ1_S".into(),
            20 => "IQ4_NL".into(),
            21 => "IQ3_S".into(),
            22 => "IQ2_S".into(),
            23 => "IQ4_XS".into(),
            24 => "I8".into(),
            25 => "I16".into(),
            26 => "I32".into(),
            27 => "I64".into(),
            28 => "F64".into(),
            29 => "IQ1_M".into(),
            30 => "BF16".into(),
            34 => "TQ1_0".into(),
            35 => "TQ2_0".into(),
            39 => "MXFP4".into(),
            other => format!("GGML_TYPE_{other}"),
        }
    }

    /// Block `(elements_per_block, bytes_per_block)` for standard GGML types so byte sizes
    /// can be validated even for tensor formats executed by external `llama.cpp` engines.
    pub const fn known_block_layout(self) -> Option<(usize, usize)> {
        match self.raw_id() {
            0 => Some((1, 4)),      // F32
            1 => Some((1, 2)),      // F16
            2 => Some((32, 18)),    // Q4_0
            3 => Some((32, 20)),    // Q4_1
            6 => Some((32, 22)),    // Q5_0
            7 => Some((32, 24)),    // Q5_1
            8 => Some((32, 34)),    // Q8_0
            9 => Some((32, 36)),    // Q8_1
            10 => Some((256, 84)),  // Q2_K
            11 => Some((256, 110)), // Q3_K
            12 => Some((256, 144)), // Q4_K
            13 => Some((256, 176)), // Q5_K
            14 => Some((256, 210)), // Q6_K
            15 => Some((256, 292)), // Q8_K
            16 => Some((256, 66)),  // IQ2_XXS
            17 => Some((256, 74)),  // IQ2_XS
            18 => Some((256, 98)),  // IQ3_XXS
            19 => Some((256, 50)),  // IQ1_S
            20 => Some((32, 18)),   // IQ4_NL
            21 => Some((256, 110)), // IQ3_S
            22 => Some((256, 82)),  // IQ2_S
            23 => Some((256, 136)), // IQ4_XS
            24 => Some((1, 1)),     // I8
            25 => Some((1, 2)),     // I16
            26 => Some((1, 4)),     // I32
            27 => Some((1, 8)),     // I64
            28 => Some((1, 8)),     // F64
            29 => Some((256, 56)),  // IQ1_M
            30 => Some((1, 2)),     // BF16
            34 => Some((256, 54)),  // TQ1_0
            35 => Some((256, 66)),  // TQ2_0
            39 => Some((32, 17)),   // MXFP4
            _ => None,
        }
    }

    pub const fn to_weight_dtype_opt(self) -> Option<WeightDtype> {
        match self {
            GgmlType::F32 => Some(WeightDtype::F32),
            GgmlType::F16 => Some(WeightDtype::F16),
            GgmlType::BF16 => Some(WeightDtype::BF16),
            GgmlType::Q4_0 => Some(WeightDtype::Q4_0),
            GgmlType::Q8_0 => Some(WeightDtype::Q8_0),
            GgmlType::Q4K => Some(WeightDtype::Q4K),
            GgmlType::Q5K => Some(WeightDtype::Q5K),
            GgmlType::Q6K => Some(WeightDtype::Q6K),
            GgmlType::Iq4Nl => Some(WeightDtype::Iq4Nl),
            GgmlType::TQ1_0 => Some(WeightDtype::TQ1_0),
            GgmlType::TQ2_0 => Some(WeightDtype::TQ2_0),
            GgmlType::Mxfp4 => Some(WeightDtype::Mxfp4),
            GgmlType::Other(_) => None,
        }
    }

    pub fn to_weight_dtype(self) -> WeightDtype {
        self.to_weight_dtype_opt()
            .expect("GgmlType::to_weight_dtype called on non-native GGML type; use to_weight_dtype_opt()")
    }
}

/// High-level architecture and deployment summary extracted from a GGUF header.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GgufModelSummary {
    pub version: u32,
    pub architecture: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub size_label: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub context_length: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub block_count: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub effective_layers: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub embedding_length: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub head_count: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub head_count_kv: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub expert_count: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub expert_used_count: Option<usize>,
    pub tensor_count: usize,
    pub tensor_types: BTreeMap<String, usize>,
    pub has_chat_template: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tokenizer_pre: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sampling_temp: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sampling_top_p: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sampling_top_k: Option<usize>,
    pub is_drafter: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dflash_block_size: Option<usize>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub dflash_target_layers: Vec<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dflash_target_feature: Option<String>,
    pub is_hybrid_ssm_qsa: bool,
    pub is_looped_transformer: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub loop_count: Option<usize>,
    pub native_runnable: bool,
    pub recommended_provider: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub recommended_reason: Option<String>,
}

/// Typed metadata value stored in a GGUF header.
#[derive(Debug, Clone, PartialEq)]
pub enum GgufValue {
    U8(u8),
    I8(i8),
    U16(u16),
    I16(i16),
    U32(u32),
    I32(i32),
    F32(f32),
    Bool(bool),
    String(String),
    Array(Vec<GgufValue>),
    U64(u64),
    I64(i64),
    F64(f64),
}

impl GgufValue {
    pub fn as_str(&self) -> Option<&str> {
        match self {
            GgufValue::String(s) => Some(s.as_str()),
            _ => None,
        }
    }
    pub fn as_u64(&self) -> Option<u64> {
        match *self {
            GgufValue::U8(v) => Some(v as u64),
            GgufValue::U16(v) => Some(v as u64),
            GgufValue::U32(v) => Some(v as u64),
            GgufValue::U64(v) => Some(v),
            GgufValue::I32(v) if v >= 0 => Some(v as u64),
            GgufValue::I64(v) if v >= 0 => Some(v as u64),
            _ => None,
        }
    }
    pub fn as_f32(&self) -> Option<f32> {
        match *self {
            GgufValue::F32(v) => Some(v),
            GgufValue::F64(v) => Some(v as f32),
            _ => None,
        }
    }
    pub fn as_array(&self) -> Option<&[GgufValue]> {
        match self {
            GgufValue::Array(v) => Some(v.as_slice()),
            _ => None,
        }
    }
}

/// Metadata entry describing one tensor inside a GGUF file.
#[derive(Debug, Clone)]
pub struct GgufTensorInfo {
    pub name: String,
    /// Shape in GGML order `[ne0, ne1, ...]` where `ne0` is the innermost (contiguous) dimension.
    pub dims: Vec<usize>,
    pub ggml_type: GgmlType,
    /// Byte offset relative to `data_offset`.
    pub rel_offset: usize,
    pub byte_len: usize,
}

enum GgufBacking {
    Mapped(Arc<MmapRegion>),
    Owned(Arc<[u8]>),
}

impl GgufBacking {
    fn as_bytes(&self) -> &[u8] {
        match self {
            GgufBacking::Mapped(r) => r.as_bytes(),
            GgufBacking::Owned(b) => b,
        }
    }

    fn slice_storage(&self, offset: usize, len: usize) -> TensorStorage {
        match self {
            GgufBacking::Mapped(r) => TensorStorage::Mapped { region: r.clone(), offset, len },
            GgufBacking::Owned(b) => TensorStorage::OwnedBytes(Arc::from(&b[offset..offset + len])),
        }
    }
}

struct Cursor<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> Cursor<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self { data, pos: 0 }
    }
    fn take(&mut self, n: usize) -> Result<&'a [u8]> {
        if n > self.data.len().saturating_sub(self.pos) {
            bail!("unexpected EOF in GGUF at byte {} (need {n})", self.pos);
        }
        let s = &self.data[self.pos..self.pos + n];
        self.pos += n;
        Ok(s)
    }
    fn u8(&mut self) -> Result<u8> {
        Ok(self.take(1)?[0])
    }
    fn i8(&mut self) -> Result<i8> {
        Ok(self.u8()? as i8)
    }
    fn u16(&mut self) -> Result<u16> {
        let b = self.take(2)?;
        Ok(u16::from_le_bytes([b[0], b[1]]))
    }
    fn i16(&mut self) -> Result<i16> {
        Ok(self.u16()? as i16)
    }
    fn u32(&mut self) -> Result<u32> {
        let b = self.take(4)?;
        Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }
    fn i32(&mut self) -> Result<i32> {
        Ok(self.u32()? as i32)
    }
    fn u64(&mut self) -> Result<u64> {
        let b = self.take(8)?;
        Ok(u64::from_le_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]]))
    }
    fn i64(&mut self) -> Result<i64> {
        Ok(self.u64()? as i64)
    }
    fn f32(&mut self) -> Result<f32> {
        Ok(f32::from_bits(self.u32()?))
    }
    fn f64(&mut self) -> Result<f64> {
        Ok(f64::from_bits(self.u64()?))
    }
    fn string(&mut self) -> Result<String> {
        let len = usize::try_from(self.u64()?).map_err(|_| anyhow!("GGUF string length overflow"))?;
        let b = self.take(len)?;
        Ok(String::from_utf8_lossy(b).into_owned())
    }
    fn value(&mut self, ty: u32, depth: usize) -> Result<GgufValue> {
        const MAX_ARRAY_DEPTH: usize = 16;
        if depth > MAX_ARRAY_DEPTH {
            bail!("GGUF metadata nesting depth exceeds limit ({MAX_ARRAY_DEPTH})");
        }
        Ok(match ty {
            0 => GgufValue::U8(self.u8()?),
            1 => GgufValue::I8(self.i8()?),
            2 => GgufValue::U16(self.u16()?),
            3 => GgufValue::I16(self.i16()?),
            4 => GgufValue::U32(self.u32()?),
            5 => GgufValue::I32(self.i32()?),
            6 => GgufValue::F32(self.f32()?),
            7 => GgufValue::Bool(self.u8()? != 0),
            8 => GgufValue::String(self.string()?),
            9 => {
                let elem_ty = self.u32()?;
                let count = usize::try_from(self.u64()?).map_err(|_| anyhow!("GGUF array count overflow"))?;
                if count > self.data.len().saturating_sub(self.pos) {
                    bail!("GGUF array count {count} exceeds remaining bytes");
                }
                let mut out = Vec::with_capacity(count.min(1 << 20));
                for _ in 0..count {
                    out.push(self.value(elem_ty, depth + 1)?);
                }
                GgufValue::Array(out)
            }
            10 => GgufValue::U64(self.u64()?),
            11 => GgufValue::I64(self.i64()?),
            12 => GgufValue::F64(self.f64()?),
            other => bail!("unknown GGUF metadata type {other}"),
        })
    }
}

/// Zero-copy parsed GGUF v2/v3 file.
pub struct GgufFile {
    pub version: u32,
    pub alignment: usize,
    pub data_offset: usize,
    pub metadata: BTreeMap<String, GgufValue>,
    pub tensors: BTreeMap<String, GgufTensorInfo>,
    backing: GgufBacking,
}

impl GgufFile {
    /// Opens a GGUF file on disk with zero-copy `mmap` backing on Unix.
    pub fn open(path: &Path) -> Result<Self> {
        let region = MmapRegion::open(path)?;
        Self::parse(GgufBacking::Mapped(region))
    }

    /// Parses a GGUF container from an owned byte buffer (works on `wasm32` and in tests).
    pub fn from_bytes(bytes: Vec<u8>) -> Result<Self> {
        Self::parse(GgufBacking::Owned(Arc::from(bytes)))
    }

    fn parse(backing: GgufBacking) -> Result<Self> {
        let bytes = backing.as_bytes();
        let mut c = Cursor::new(bytes);
        if c.take(4)? != GGUF_MAGIC {
            bail!("not a GGUF file (bad magic)");
        }
        let version = c.u32()?;
        if !(2..=3).contains(&version) {
            bail!("unsupported GGUF version {version} (supported: 2, 3)");
        }
        let n_tensors = c.u64()? as usize;
        let n_kv = c.u64()? as usize;

        let mut metadata = BTreeMap::new();
        for _ in 0..n_kv {
            let key = c.string()?;
            let ty = c.u32()?;
            let val = c.value(ty, 0)?;
            metadata.insert(key, val);
        }

        let alignment = metadata
            .get("general.alignment")
            .and_then(GgufValue::as_u64)
            .map(|v| (v as usize).max(1))
            .unwrap_or(DEFAULT_ALIGNMENT);

        let mut tensors = BTreeMap::new();
        for _ in 0..n_tensors {
            let name = c.string()?;
            let n_dims = c.u32()? as usize;
            if n_dims > 8 {
                bail!("GGUF tensor {name} has unsupported rank {n_dims} (max 8)");
            }
            let mut dims = Vec::with_capacity(n_dims);
            for _ in 0..n_dims {
                dims.push(usize::try_from(c.u64()?).map_err(|_| anyhow!("GGUF tensor {name} dim overflow"))?);
            }
            let ggml_type = GgmlType::from_u32_lossy(c.u32()?);
            let rel_offset = usize::try_from(c.u64()?).map_err(|_| anyhow!("GGUF tensor {name} offset overflow"))?;
            let ne0 = dims.first().copied().unwrap_or(0);
            let mut outer = 1usize;
            for &dim in dims.iter().skip(1) {
                outer = outer.checked_mul(dim).ok_or_else(|| anyhow!("GGUF tensor {name} shape overflow"))?;
            }
            let byte_len = if let Some(dtype) = ggml_type.to_weight_dtype_opt() {
                dtype.row_bytes(ne0)?.checked_mul(outer).ok_or_else(|| anyhow!("GGUF tensor {name} byte size overflow"))?
            } else if let Some((blk_elems, blk_bytes)) = ggml_type.known_block_layout() {
                if ne0 % blk_elems == 0 {
                    (ne0 / blk_elems)
                        .checked_mul(blk_bytes)
                        .and_then(|r| r.checked_mul(outer))
                        .ok_or_else(|| anyhow!("GGUF tensor {name} byte size overflow"))?
                } else {
                    0
                }
            } else {
                0
            };
            tensors.insert(name.clone(), GgufTensorInfo { name, dims, ggml_type, rel_offset, byte_len });
        }

        let rem = c.pos % alignment;
        let data_offset = if rem == 0 {
            c.pos
        } else {
            c.pos.checked_add(alignment - rem).ok_or_else(|| anyhow!("GGUF data offset overflow"))?
        };
        if data_offset > bytes.len() {
            bail!("GGUF data section starts past EOF");
        }
        for info in tensors.values() {
            let end = data_offset
                .checked_add(info.rel_offset)
                .and_then(|v| v.checked_add(info.byte_len))
                .ok_or_else(|| anyhow!("GGUF tensor {} offset/size overflow", info.name))?;
            if end > bytes.len() {
                bail!("GGUF tensor {} extends past EOF ({end} > {})", info.name, bytes.len());
            }
        }

        Ok(Self { version, alignment, data_offset, metadata, tensors, backing })
    }

    pub fn arch(&self) -> Option<&str> {
        self.metadata.get("general.architecture").and_then(GgufValue::as_str)
    }

    pub fn get_str(&self, key: &str) -> Option<&str> {
        self.metadata.get(key).and_then(GgufValue::as_str)
    }

    pub fn get_u64(&self, key: &str) -> Option<u64> {
        self.metadata.get(key).and_then(GgufValue::as_u64)
    }

    pub fn get_f32(&self, key: &str) -> Option<f32> {
        self.metadata.get(key).and_then(GgufValue::as_f32)
    }

    /// Extracts a structured architecture & deployment summary from this GGUF's metadata.
    ///
    /// Recognizes standard transformer families as well as hybrid SSM/QSA/engram models
    /// (`qwen4exp`), block-diffusion speculative drafters (`dflash`), and looped-core MoE
    /// models (`inkling2` / `inkling2_loop`).
    pub fn summary(&self) -> GgufModelSummary {
        let arch = self.arch().unwrap_or("unknown").to_string();
        let arch_l = arch.to_ascii_lowercase();
        let get_arch_u = |suffix: &str| -> Option<usize> {
            self.get_u64(&format!("{arch}.{suffix}")).map(|v| v as usize)
        };
        let block_count = get_arch_u("block_count");
        let is_drafter = arch_l == "dflash" || arch_l.contains("dflash");
        let dflash_block_size = self.get_u64("dflash.block_size").map(|v| v as usize);
        let dflash_target_layers = self
            .metadata
            .get("dflash.target_layers")
            .and_then(GgufValue::as_array)
            .map(|arr| arr.iter().filter_map(GgufValue::as_u64).map(|v| v as usize).collect())
            .unwrap_or_default();
        let dflash_target_feature = self.get_str("dflash.target_feature").map(String::from);

        let is_hybrid_ssm_qsa = arch_l.starts_with("qwen4")
            || self.metadata.contains_key(&format!("{arch}.ssm.state_size"))
            || self.metadata.contains_key(&format!("{arch}.attention.indexer.top_k"))
            || self.metadata.contains_key(&format!("{arch}.hyper_connection.count"))
            || self.metadata.contains_key(&format!("{arch}.ple.layers"));

        let loop_count = get_arch_u("loop_count")
            .or_else(|| get_arch_u("recurrent_depth"))
            .or_else(|| get_arch_u("loop.count"));
        let is_looped_transformer = arch_l.contains("inkling")
            || arch_l.contains("loop")
            || loop_count.map(|c| c > 1).unwrap_or(false)
            || self.metadata.contains_key(&format!("{arch}.loop_start"));
        let effective_layers = if is_looped_transformer {
            if let (Some(n), Some(start), Some(end), Some(reps)) = (
                block_count,
                get_arch_u("loop_start"),
                get_arch_u("loop_end"),
                loop_count,
            ) {
                let core = end.saturating_sub(start);
                Some(n.saturating_sub(core) + core.saturating_mul(reps))
            } else if arch_l.contains("inkling") && block_count == Some(24) {
                // Inkling 2 Mini: 6 prelude + 12 looped core x3 + 6 coda = 48 logical layers.
                Some(48)
            } else {
                block_count
            }
        } else {
            block_count
        };

        let mut tensor_types = BTreeMap::new();
        let mut unsupported_native_types = Vec::new();
        for info in self.tensors.values() {
            let name = info.ggml_type.name();
            *tensor_types.entry(name.clone()).or_insert(0) += 1;
            if info.ggml_type.to_weight_dtype_opt().is_none() && !unsupported_native_types.contains(&name) {
                unsupported_native_types.push(name);
            }
        }

        let standard_arch = matches!(
            arch_l.as_str(),
            "llama" | "qwen2" | "qwen3" | "gemma" | "gemma2" | "gemma3" | "mistral" | "mixtral" | "phi3" | "inkling2" | "inkling2_loop"
        );
        let native_runnable = !is_drafter && !is_hybrid_ssm_qsa && (standard_arch || is_looped_transformer) && unsupported_native_types.is_empty();
        let (recommended_provider, recommended_reason) = if native_runnable {
            ("native".to_string(), None)
        } else if is_drafter {
            (
                "llama_server".to_string(),
                Some("Block-diffusion speculative drafter (pair with target model in llama-server via --model-draft --spec-type draft-dflash)".into()),
            )
        } else if is_hybrid_ssm_qsa {
            (
                "llama_server".to_string(),
                Some(format!("Architecture `{arch}` uses hybrid SSM / sparse QSA / hyper-connection / engram layers; attach via an external llama-server OpenAiHttpProvider")),
            )
        } else if is_looped_transformer {
            (
                "llama_server".to_string(),
                Some(format!("Architecture `{arch}` uses a looped transformer core (e.g. Inkling 2 Mini); attach via an external llama-server (>= b12600) OpenAiHttpProvider")),
            )
        } else if !unsupported_native_types.is_empty() {
            (
                "llama_server".to_string(),
                Some(format!("Contains GGML tensor types without pure-Rust kernels ({}); attach via an external llama-server OpenAiHttpProvider", unsupported_native_types.join(", "))),
            )
        } else {
            (
                "llama_server".to_string(),
                Some(format!("Architecture `{arch}` is not in pure-Rust StandardTransformerArch; attach via an external OpenAiHttpProvider")),
            )
        };

        GgufModelSummary {
            version: self.version,
            architecture: arch.clone(),
            name: self.get_str("general.name").map(String::from),
            size_label: self.get_str("general.size_label").map(String::from),
            context_length: get_arch_u("context_length"),
            block_count,
            effective_layers,
            embedding_length: get_arch_u("embedding_length"),
            head_count: get_arch_u("attention.head_count"),
            head_count_kv: get_arch_u("attention.head_count_kv"),
            expert_count: get_arch_u("expert_count"),
            expert_used_count: get_arch_u("expert_used_count"),
            tensor_count: self.tensors.len(),
            tensor_types,
            has_chat_template: self.metadata.contains_key("tokenizer.chat_template"),
            tokenizer_pre: self.get_str("tokenizer.ggml.pre").map(String::from),
            sampling_temp: self.get_f32("general.sampling.temp"),
            sampling_top_p: self.get_f32("general.sampling.top_p"),
            sampling_top_k: self.get_u64("general.sampling.top_k").map(|v| v as usize),
            is_drafter,
            dflash_block_size,
            dflash_target_layers,
            dflash_target_feature,
            is_hybrid_ssm_qsa,
            is_looped_transformer,
            loop_count,
            native_runnable,
            recommended_provider,
            recommended_reason,
        }
    }

    /// Loads a 2D GGML tensor (`dims = [cols, rows]` in GGML order) as a zero-copy [`WeightTensor`]
    /// in `[rows, cols]` row-major layout.
    pub fn load_weight_2d(&self, name: &str) -> Result<WeightTensor> {
        let info = self.tensors.get(name).ok_or_else(|| anyhow!("missing GGUF tensor {name}"))?;
        let dtype = info.ggml_type.to_weight_dtype_opt().ok_or_else(|| {
            anyhow!(
                "GGUF tensor {name} uses GGML type {} which has no native pure-Rust kernel; run this model through an external llama-server provider",
                info.ggml_type.name()
            )
        })?;
        if info.dims.len() != 2 {
            bail!("GGUF tensor {name} has dims {:?}, expected 2D", info.dims);
        }
        let cols = info.dims[0];
        let rows = info.dims[1];
        let offset = self.data_offset + info.rel_offset;
        let storage = self.backing.slice_storage(offset, info.byte_len);
        WeightTensor::from_storage(storage, rows, cols, dtype)
    }

    /// Loads a 3D stacked GGML MoE tensor (`dims = [cols, rows, n_experts]` in GGML order)
    /// as `n_experts` zero-copy 2D `[rows, cols]` [`WeightTensor`] slices.
    pub fn load_weight_3d_slices(&self, name: &str) -> Result<Vec<WeightTensor>> {
        let info = self.tensors.get(name).ok_or_else(|| anyhow!("missing GGUF tensor {name}"))?;
        let dtype = info.ggml_type.to_weight_dtype_opt().ok_or_else(|| {
            anyhow!(
                "GGUF tensor {name} uses GGML type {} which has no native pure-Rust kernel",
                info.ggml_type.name()
            )
        })?;
        if info.dims.len() != 3 {
            bail!("GGUF tensor {name} has dims {:?}, expected 3D [cols, rows, experts]", info.dims);
        }
        let cols = info.dims[0];
        let rows = info.dims[1];
        let n_experts = info.dims[2];
        let slice_bytes = dtype.row_bytes(cols)?.checked_mul(rows).ok_or_else(|| anyhow!("GGUF 3D slice size overflow"))?;
        let base_off = self.data_offset + info.rel_offset;
        let mut out = Vec::with_capacity(n_experts);
        for e in 0..n_experts {
            let storage = self.backing.slice_storage(base_off + e * slice_bytes, slice_bytes);
            out.push(WeightTensor::from_storage(storage, rows, cols, dtype)?);
        }
        Ok(out)
    }

    /// Loads any 1D or 2D GGUF tensor as a flat `Vec<f32>` (dequantizing on the fly if needed).
    pub fn load_f32_vec(&self, name: &str) -> Result<Vec<f32>> {
        let info = self.tensors.get(name).ok_or_else(|| anyhow!("missing GGUF tensor {name}"))?;
        let dtype = info.ggml_type.to_weight_dtype_opt().ok_or_else(|| {
            anyhow!(
                "GGUF tensor {name} uses GGML type {} which has no native pure-Rust kernel; run this model through an external llama-server provider",
                info.ggml_type.name()
            )
        })?;
        let offset = self.data_offset + info.rel_offset;
        let raw = &self.backing.as_bytes()[offset..offset + info.byte_len];
        match dtype {
            WeightDtype::F32 => Ok(raw.chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect()),
            WeightDtype::F16 => Ok(raw.chunks_exact(2).map(|b| f16_to_f32(u16::from_le_bytes([b[0], b[1]]))).collect()),
            WeightDtype::BF16 => Ok(raw.chunks_exact(2).map(|b| bf16_to_f32(u16::from_le_bytes([b[0], b[1]]))).collect()),
            _ => {
                if info.dims.is_empty() {
                    bail!("GGUF quantized tensor {name} cannot be 0-dimensional");
                }
                let cols = info.dims[0];
                let rows: usize = info.dims.iter().skip(1).product::<usize>().max(1);
                let storage = self.backing.slice_storage(offset, info.byte_len);
                let wt = WeightTensor::from_storage(storage, rows, cols, dtype)?;
                Ok(wt.to_f32_vec())
            }
        }
    }
}

/// Minimal pure-Rust GGUF v3 writer for tests, fixture synthesis, and weight conversion.
#[derive(Default)]
pub struct GgufBuilder {
    metadata: Vec<(String, GgufValue)>,
    tensors: Vec<(String, Vec<usize>, GgmlType, Vec<u8>)>,
}

impl GgufBuilder {
    pub fn new() -> Self {
        Self::default()
    }
    pub fn add_meta(&mut self, key: impl Into<String>, value: GgufValue) -> &mut Self {
        self.metadata.push((key.into(), value));
        self
    }
    pub fn add_tensor(&mut self, name: impl Into<String>, dims: Vec<usize>, ggml_type: GgmlType, data: Vec<u8>) -> &mut Self {
        self.tensors.push((name.into(), dims, ggml_type, data));
        self
    }

    fn push_str(out: &mut Vec<u8>, s: &str) {
        out.extend_from_slice(&(s.len() as u64).to_le_bytes());
        out.extend_from_slice(s.as_bytes());
    }

    fn push_val(out: &mut Vec<u8>, v: &GgufValue) {
        match v {
            GgufValue::U8(x) => out.push(*x),
            GgufValue::I8(x) => out.push(*x as u8),
            GgufValue::U16(x) => out.extend_from_slice(&x.to_le_bytes()),
            GgufValue::I16(x) => out.extend_from_slice(&x.to_le_bytes()),
            GgufValue::U32(x) => out.extend_from_slice(&x.to_le_bytes()),
            GgufValue::I32(x) => out.extend_from_slice(&x.to_le_bytes()),
            GgufValue::F32(x) => out.extend_from_slice(&x.to_le_bytes()),
            GgufValue::Bool(x) => out.push(u8::from(*x)),
            GgufValue::String(s) => Self::push_str(out, s),
            GgufValue::U64(x) => out.extend_from_slice(&x.to_le_bytes()),
            GgufValue::I64(x) => out.extend_from_slice(&x.to_le_bytes()),
            GgufValue::F64(x) => out.extend_from_slice(&x.to_le_bytes()),
            GgufValue::Array(items) => {
                let ty = items.first().map(Self::val_type).unwrap_or(4);
                out.extend_from_slice(&ty.to_le_bytes());
                out.extend_from_slice(&(items.len() as u64).to_le_bytes());
                for item in items {
                    Self::push_val(out, item);
                }
            }
        }
    }

    fn val_type(v: &GgufValue) -> u32 {
        match v {
            GgufValue::U8(_) => 0,
            GgufValue::I8(_) => 1,
            GgufValue::U16(_) => 2,
            GgufValue::I16(_) => 3,
            GgufValue::U32(_) => 4,
            GgufValue::I32(_) => 5,
            GgufValue::F32(_) => 6,
            GgufValue::Bool(_) => 7,
            GgufValue::String(_) => 8,
            GgufValue::Array(_) => 9,
            GgufValue::U64(_) => 10,
            GgufValue::I64(_) => 11,
            GgufValue::F64(_) => 12,
        }
    }

    pub fn build(&self) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(GGUF_MAGIC);
        out.extend_from_slice(&3u32.to_le_bytes());
        out.extend_from_slice(&(self.tensors.len() as u64).to_le_bytes());
        out.extend_from_slice(&(self.metadata.len() as u64).to_le_bytes());
        for (k, v) in &self.metadata {
            Self::push_str(&mut out, k);
            out.extend_from_slice(&Self::val_type(v).to_le_bytes());
            Self::push_val(&mut out, v);
        }
        let mut rel = 0usize;
        let mut offsets = Vec::with_capacity(self.tensors.len());
        for (name, dims, ty, data) in &self.tensors {
            Self::push_str(&mut out, name);
            out.extend_from_slice(&(dims.len() as u32).to_le_bytes());
            for &d in dims {
                out.extend_from_slice(&(d as u64).to_le_bytes());
            }
            out.extend_from_slice(&ty.raw_id().to_le_bytes());
            out.extend_from_slice(&(rel as u64).to_le_bytes());
            offsets.push(rel);
            let pad = (DEFAULT_ALIGNMENT - (data.len() % DEFAULT_ALIGNMENT)) % DEFAULT_ALIGNMENT;
            rel += data.len() + pad;
        }
        let header_pad = (DEFAULT_ALIGNMENT - (out.len() % DEFAULT_ALIGNMENT)) % DEFAULT_ALIGNMENT;
        out.resize(out.len() + header_pad, 0);
        for (_, _, _, data) in &self.tensors {
            out.extend_from_slice(data);
            let pad = (DEFAULT_ALIGNMENT - (data.len() % DEFAULT_ALIGNMENT)) % DEFAULT_ALIGNMENT;
            out.resize(out.len() + pad, 0);
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gguf_v3_roundtrip_metadata_and_f32_tensor() {
        let mut b = GgufBuilder::new();
        b.add_meta("general.architecture", GgufValue::String("llama".into()))
            .add_meta("llama.block_count", GgufValue::U32(4))
            .add_meta("llama.rope.freq_base", GgufValue::F32(500000.0))
            .add_meta(
                "tokenizer.ggml.tokens",
                GgufValue::Array(vec![GgufValue::String("<bos>".into()), GgufValue::String("lain".into())]),
            );
        let weights: Vec<f32> = (0..12).map(|i| i as f32 * 0.25 - 1.0).collect();
        let raw: Vec<u8> = weights.iter().flat_map(|v| v.to_le_bytes()).collect();
        // GGML dims [cols=4, rows=3]
        b.add_tensor("blk.0.attn_q.weight", vec![4, 3], GgmlType::F32, raw);

        let bytes = b.build();
        let f = GgufFile::from_bytes(bytes).unwrap();
        assert_eq!(f.version, 3);
        assert_eq!(f.arch(), Some("llama"));
        assert_eq!(f.get_u64("llama.block_count"), Some(4));
        assert_eq!(f.get_f32("llama.rope.freq_base"), Some(500000.0));
        let wt = f.load_weight_2d("blk.0.attn_q.weight").unwrap();
        assert_eq!((wt.rows, wt.cols, wt.dtype), (3, 4, WeightDtype::F32));
        assert_eq!(wt.to_f32_vec(), weights);
    }

    #[test]
    fn gguf_zero_dim_quantized_tensor_returns_error_not_panic() {
        let mut b = GgufBuilder::new();
        b.add_tensor("scalar_q8", vec![], GgmlType::Q8_0, vec![]);
        let f = GgufFile::from_bytes(b.build()).unwrap();
        let err = f.load_f32_vec("scalar_q8").unwrap_err();
        assert!(err.to_string().contains("0-dimensional"));
    }
}
