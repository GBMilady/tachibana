//! Unified random-access [`ByteSource`] abstraction (network-free, `wasm32`-compatible)
//! for zero-full-load inspection of SafeTensors and GGUF checkpoints over slices, files,
//! memory maps, or pluggable remote HTTP `206 Partial Content` range readers.

use crate::tensor::MmapRegion;
use anyhow::{anyhow, bail, Context, Result};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::fs::File;
use std::io::{self, Read, Seek, SeekFrom};
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

/// Hard safety cap on SafeTensors JSON header size (64 MiB).
pub const MAX_SAFETENSORS_HEADER_BYTES: u64 = 64 * 1024 * 1024;

/// Random-access, thread-safe read-only byte source.
pub trait ByteSource: Send + Sync {
    /// Total byte length of the backing artifact.
    fn len(&self) -> u64;

    fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Reads exactly `buf.len()` bytes starting at `offset`.
    fn read_at(&self, offset: u64, buf: &mut [u8]) -> Result<()>;

    /// Human-readable stable identifier (filename, pinned commit URL, or label).
    fn identity(&self) -> String;

    /// Total bytes fetched so far through this source (defaults to 0 if untracked).
    fn bytes_fetched(&self) -> u64 {
        0
    }
}

/// In-memory byte slice source (tests, `wasm32`, embedded fixtures).
#[derive(Debug, Clone)]
pub struct SliceByteSource {
    bytes: Arc<[u8]>,
    id: String,
    fetched: Arc<AtomicU64>,
}

impl SliceByteSource {
    pub fn new(bytes: impl Into<Arc<[u8]>>, id: impl Into<String>) -> Self {
        Self {
            bytes: bytes.into(),
            id: id.into(),
            fetched: Arc::new(AtomicU64::new(0)),
        }
    }
}

impl ByteSource for SliceByteSource {
    fn len(&self) -> u64 {
        self.bytes.len() as u64
    }

    fn read_at(&self, offset: u64, buf: &mut [u8]) -> Result<()> {
        let start = usize::try_from(offset).map_err(|_| anyhow!("offset overflow: {offset}"))?;
        let end = start
            .checked_add(buf.len())
            .ok_or_else(|| anyhow!("read range overflow at offset {offset}"))?;
        if end > self.bytes.len() {
            bail!(
                "ByteSource::read_at out of bounds: {start}..{end} > {}",
                self.bytes.len()
            );
        }
        buf.copy_from_slice(&self.bytes[start..end]);
        self.fetched.fetch_add(buf.len() as u64, Ordering::Relaxed);
        Ok(())
    }

    fn identity(&self) -> String {
        self.id.clone()
    }

    fn bytes_fetched(&self) -> u64 {
        self.fetched.load(Ordering::Relaxed)
    }
}

/// Local file random-access byte source using explicit seek + `read_exact`.
pub struct FileByteSource {
    file: Mutex<File>,
    len: u64,
    id: String,
    fetched: AtomicU64,
}

impl FileByteSource {
    pub fn open(path: &Path) -> Result<Self> {
        let file = File::open(path).with_context(|| format!("opening {}", path.display()))?;
        let len = file
            .metadata()
            .with_context(|| format!("stating {}", path.display()))?
            .len();
        let id = path
            .file_name()
            .map(|s| s.to_string_lossy().into_owned())
            .unwrap_or_else(|| "file".into());
        Ok(Self {
            file: Mutex::new(file),
            len,
            id,
            fetched: AtomicU64::new(0),
        })
    }
}

impl ByteSource for FileByteSource {
    fn len(&self) -> u64 {
        self.len
    }

    fn read_at(&self, offset: u64, buf: &mut [u8]) -> Result<()> {
        let end = offset
            .checked_add(buf.len() as u64)
            .ok_or_else(|| anyhow!("file read overflow at offset {offset}"))?;
        if end > self.len {
            bail!(
                "FileByteSource read out of bounds: {offset}..{end} > {}",
                self.len
            );
        }
        let mut guard = self.file.lock().unwrap_or_else(|p| p.into_inner());
        guard.seek(SeekFrom::Start(offset))?;
        guard.read_exact(buf)?;
        self.fetched.fetch_add(buf.len() as u64, Ordering::Relaxed);
        Ok(())
    }

    fn identity(&self) -> String {
        self.id.clone()
    }

    fn bytes_fetched(&self) -> u64 {
        self.fetched.load(Ordering::Relaxed)
    }
}

/// Zero-copy [`MmapRegion`] byte source.
pub struct MmapByteSource {
    region: Arc<MmapRegion>,
    id: String,
    fetched: AtomicU64,
}

impl MmapByteSource {
    pub fn new(region: Arc<MmapRegion>, id: impl Into<String>) -> Self {
        Self {
            region,
            id: id.into(),
            fetched: AtomicU64::new(0),
        }
    }
}

impl ByteSource for MmapByteSource {
    fn len(&self) -> u64 {
        self.region.len() as u64
    }

    fn read_at(&self, offset: u64, buf: &mut [u8]) -> Result<()> {
        let bytes = self.region.as_bytes();
        let start = usize::try_from(offset).map_err(|_| anyhow!("offset overflow: {offset}"))?;
        let end = start
            .checked_add(buf.len())
            .ok_or_else(|| anyhow!("mmap read overflow at offset {offset}"))?;
        if end > bytes.len() {
            bail!("MmapByteSource read out of bounds: {start}..{end} > {}", bytes.len());
        }
        buf.copy_from_slice(&bytes[start..end]);
        self.fetched.fetch_add(buf.len() as u64, Ordering::Relaxed);
        Ok(())
    }

    fn identity(&self) -> String {
        self.id.clone()
    }

    fn bytes_fetched(&self) -> u64 {
        self.fetched.load(Ordering::Relaxed)
    }
}

/// `Read + Seek` cursor over any [`ByteSource`] so streaming parsers (like GGUF header
/// scanners) work identically over local files, slices, or remote HTTP Range readers.
pub struct ByteSourceCursor<'a> {
    src: &'a dyn ByteSource,
    pos: u64,
}

impl<'a> ByteSourceCursor<'a> {
    pub fn new(src: &'a dyn ByteSource) -> Self {
        Self { src, pos: 0 }
    }

    pub fn position(&self) -> u64 {
        self.pos
    }
}

impl<'a> Read for ByteSourceCursor<'a> {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        let len = self.src.len();
        if self.pos >= len || buf.is_empty() {
            return Ok(0);
        }
        let avail = (len - self.pos).min(buf.len() as u64) as usize;
        self.src
            .read_at(self.pos, &mut buf[..avail])
            .map_err(|e| io::Error::other(format!("{e:#}")))?;
        self.pos += avail as u64;
        Ok(avail)
    }
}

impl<'a> Seek for ByteSourceCursor<'a> {
    fn seek(&mut self, style: SeekFrom) -> io::Result<u64> {
        let len = self.src.len() as i128;
        let next = match style {
            SeekFrom::Start(n) => n as i128,
            SeekFrom::End(off) => len + off as i128,
            SeekFrom::Current(off) => self.pos as i128 + off as i128,
        };
        if next < 0 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!("seek before start of ByteSource ({next})"),
            ));
        }
        self.pos = next as u64;
        Ok(self.pos)
    }
}

/// One tensor descriptor parsed from a SafeTensors header without reading payload bytes.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SafeTensorEntry {
    pub name: String,
    pub dtype: String,
    pub shape: Vec<usize>,
    /// Absolute byte offset in the SafeTensors file where this tensor's data starts.
    pub file_offset_start: u64,
    /// Absolute byte offset in the SafeTensors file where this tensor's data ends (exclusive).
    pub file_offset_end: u64,
}

impl SafeTensorEntry {
    pub fn n_elems(&self) -> u64 {
        self.shape.iter().fold(1u64, |acc, &d| acc.saturating_mul(d as u64))
    }

    pub fn byte_len(&self) -> u64 {
        self.file_offset_end.saturating_sub(self.file_offset_start)
    }
}

/// Complete SafeTensors header parsed via only 2 small `ByteSource::read_at` calls.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SafeTensorsHeader {
    pub file_bytes: u64,
    pub header_bytes: u64,
    pub data_start: u64,
    pub metadata: BTreeMap<String, String>,
    pub tensors: BTreeMap<String, SafeTensorEntry>,
}

/// Parses a SafeTensors header strictly via [`ByteSource::read_at`] (reads only `8 + header_len` bytes).
pub fn parse_safetensors_header(src: &dyn ByteSource) -> Result<SafeTensorsHeader> {
    let total = src.len();
    if total < 8 {
        bail!("SafeTensors source too short ({total} bytes)");
    }
    let mut len_buf = [0u8; 8];
    src.read_at(0, &mut len_buf)?;
    let header_len = u64::from_le_bytes(len_buf);
    if header_len == 0 || header_len > MAX_SAFETENSORS_HEADER_BYTES {
        bail!(
            "SafeTensors header length {header_len} outside 1..={MAX_SAFETENSORS_HEADER_BYTES}"
        );
    }
    let data_start = 8u64
        .checked_add(header_len)
        .ok_or_else(|| anyhow!("SafeTensors header overflow"))?;
    if data_start > total {
        bail!(
            "SafeTensors header ({data_start} bytes) exceeds source length ({total} bytes)"
        );
    }
    let mut hdr_bytes = vec![0u8; header_len as usize];
    src.read_at(8, &mut hdr_bytes)?;
    let raw: BTreeMap<String, serde_json::Value> =
        serde_json::from_slice(&hdr_bytes).context("parsing SafeTensors JSON header")?;

    let mut metadata = BTreeMap::new();
    let mut tensors = BTreeMap::new();
    for (k, v) in raw {
        if k == "__metadata__" {
            if let Some(obj) = v.as_object() {
                for (mk, mv) in obj {
                    if let Some(s) = mv.as_str() {
                        metadata.insert(mk.clone(), s.to_string());
                    }
                }
            }
            continue;
        }
        let dtype = v
            .get("dtype")
            .and_then(|x| x.as_str())
            .ok_or_else(|| anyhow!("tensor {k:?} missing dtype"))?
            .to_string();
        let shape: Vec<usize> = v
            .get("shape")
            .and_then(|x| x.as_array())
            .ok_or_else(|| anyhow!("tensor {k:?} missing shape"))?
            .iter()
            .map(|d| {
                d.as_u64()
                    .and_then(|n| usize::try_from(n).ok())
                    .ok_or_else(|| anyhow!("invalid dim in tensor {k:?}"))
            })
            .collect::<Result<_>>()?;
        let offsets = v
            .get("data_offsets")
            .and_then(|x| x.as_array())
            .ok_or_else(|| anyhow!("tensor {k:?} missing data_offsets"))?;
        if offsets.len() != 2 {
            bail!("tensor {k:?} data_offsets must have 2 elements");
        }
        let lo = offsets[0]
            .as_u64()
            .ok_or_else(|| anyhow!("tensor {k:?} invalid start offset"))?;
        let hi = offsets[1]
            .as_u64()
            .ok_or_else(|| anyhow!("tensor {k:?} invalid end offset"))?;
        if hi < lo {
            bail!("tensor {k:?} end offset {hi} < start offset {lo}");
        }
        let abs_lo = data_start
            .checked_add(lo)
            .ok_or_else(|| anyhow!("tensor {k:?} start offset overflow"))?;
        let abs_hi = data_start
            .checked_add(hi)
            .ok_or_else(|| anyhow!("tensor {k:?} end offset overflow"))?;
        if abs_hi > total {
            bail!(
                "tensor {k:?} payload end {abs_hi} exceeds source length {total}"
            );
        }
        tensors.insert(
            k.clone(),
            SafeTensorEntry {
                name: k,
                dtype,
                shape,
                file_offset_start: abs_lo,
                file_offset_end: abs_hi,
            },
        );
    }

    Ok(SafeTensorsHeader {
        file_bytes: total,
        header_bytes: header_len,
        data_start,
        metadata,
        tensors,
    })
}

/// Bit width per element for common SafeTensors and GGML dtype names (used for `effective_bpw`).
pub fn dtype_bits_per_weight(dtype: &str) -> Option<f64> {
    match dtype.to_ascii_uppercase().as_str() {
        "F64" | "I64" | "U64" => Some(64.0),
        "F32" | "I32" | "U32" => Some(32.0),
        "F16" | "BF16" | "I16" | "U16" => Some(16.0),
        "F8_E4M3" | "F8_E5M2" | "I8" | "U8" | "FP8_E4M3" => Some(8.0),
        "Q8_0" => Some(8.5),
        "Q8_1" => Some(9.0),
        "Q6_K" => Some(6.5625),
        "Q5_K" => Some(5.5),
        "Q5_0" => Some(5.5),
        "Q5_1" => Some(6.0),
        "Q4_K" => Some(4.5),
        "Q4_0" | "IQ4_NL" => Some(4.5),
        "Q4_1" => Some(5.0),
        "MXFP4" => Some(4.25),
        "Q3_K" => Some(3.4375),
        "Q2_K" => Some(2.625),
        "TQ2_0" => Some(2.0625),
        "TQ1_0" => Some(1.6875),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_safetensors_header_via_slice_bytesource_without_reading_payload() {
        let header_json = br#"{"w":{"dtype":"F32","shape":[2,3],"data_offsets":[0,24]}}"#;
        let mut blob = Vec::new();
        blob.extend_from_slice(&(header_json.len() as u64).to_le_bytes());
        blob.extend_from_slice(header_json);
        blob.extend_from_slice(&[0u8; 24]);

        let src = SliceByteSource::new(blob, "mem.safetensors");
        let hdr = parse_safetensors_header(&src).unwrap();
        assert_eq!(hdr.tensors.len(), 1);
        assert_eq!(hdr.tensors["w"].n_elems(), 6);
        assert_eq!(hdr.tensors["w"].byte_len(), 24);
        // Only the 8-byte length prefix + header JSON were read — payload remained untouched!
        assert_eq!(src.bytes_fetched(), 8 + header_json.len() as u64);
    }
}
