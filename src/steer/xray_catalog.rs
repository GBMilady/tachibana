//! Unified zero-full-load checkpoint catalog & streaming tensor diff engine over [`ByteSource`].
//!
//! Supports:
//! - Single-file and sharded SafeTensors (`.safetensors` + `model.safetensors.index.json`)
//! - GGUF v2/v3 (local or remote HTTP `206` Range via header-only prefix fetch)
//! - Cross-format SafeTensors ↔ GGUF tensor matching via [`super::canonical_tensor_name`]
//! - Calibrated directional edit extraction (`alpha = -⟨u^T Δ, u^T W⟩ / ‖u^T W‖²`, `R²`)
//! - Strict honesty: sampled probes never emit `identity: "identical"` (only `"no_difference_in_sample"`).

use super::xray_remote::{RemoteByteSource, RemotePolicy, DEFAULT_REMOTE_MAX_BYTES};
use anyhow::{anyhow, bail, Result};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use tachibana_core::bytesource::{
    dtype_bits_per_weight, parse_safetensors_header, ByteSource, FileByteSource,
};
use tachibana_core::gguf::GgmlType;
use tachibana_core::tensor::{bf16_to_f32, f16_to_f32, fp8_e4m3_to_f32, TensorStorage, WeightDtype, WeightTensor};

/// Canonical cross-format tensor name normalizer (SafeTensors ↔ GGUF) so `xray_diff` can
/// compare e.g. `model.layers.3.mlp.down_proj.weight` directly against `blk.3.ffn_down.weight`.
pub fn canonical_tensor_name(raw: &str) -> String {
    let s = raw.trim();
    if let Some(rest) = s.strip_prefix("blk.") {
        if let Some((layer, tail)) = rest.split_once('.') {
            let mapped = match tail {
                "attn_q.weight" => "self_attn.q_proj.weight",
                "attn_k.weight" => "self_attn.k_proj.weight",
                "attn_v.weight" => "self_attn.v_proj.weight",
                "attn_output.weight" => "self_attn.o_proj.weight",
                "attn_norm.weight" => "input_layernorm.weight",
                "ffn_gate.weight" => "mlp.gate_proj.weight",
                "ffn_up.weight" => "mlp.up_proj.weight",
                "ffn_down.weight" => "mlp.down_proj.weight",
                "ffn_norm.weight" => "post_attention_layernorm.weight",
                "ffn_gate_inp.weight" => "mlp.gate.weight",
                other => other,
            };
            return format!("layers.{layer}.{mapped}");
        }
    }
    match s {
        "token_embd.weight" | "model.embed_tokens.weight" | "embed_tokens.weight" | "tok_embeddings.weight" => {
            "embed_tokens.weight".to_string()
        }
        "output.weight" | "lm_head.weight" => "lm_head.weight".to_string(),
        "output_norm.weight" | "model.norm.weight" | "norm.weight" => "norm.weight".to_string(),
        _ => s
            .strip_prefix("model.")
            .or_else(|| s.strip_prefix("transformer."))
            .unwrap_or(s)
            .to_string(),
    }
}

pub const SCHEMA_XRAY_PROBE: &str = "tachibana/xray-probe/v1";
pub const SCHEMA_XRAY_DIFF: &str = "tachibana/xray-diff/v1";

#[derive(Debug, Clone, Deserialize)]
#[serde(untagged)]
pub enum XraySourceInput {
    LocalPath(String),
    Structured(XraySourceSpec),
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct XraySourceSpec {
    #[serde(default)]
    pub path: Option<String>,
    #[serde(default)]
    pub repo: Option<String>,
    #[serde(default)]
    pub revision: Option<String>,
    #[serde(default)]
    pub file: Option<String>,
}

#[derive(Debug, Clone, Serialize)]
pub struct ShardDescriptor {
    pub name: String,
    pub bytes: u64,
    pub tensors: usize,
}

#[derive(Debug, Clone)]
pub struct CatalogTensor {
    pub name: String,
    pub canonical_name: String,
    pub dtype: String,
    pub shape: Vec<usize>,
    pub shard_index: usize,
    pub file_offset_start: u64,
    pub file_offset_end: u64,
    pub supported_for_decode: bool,
}

impl CatalogTensor {
    pub fn n_elems(&self) -> u64 {
        self.shape.iter().fold(1u64, |a, &b| a.saturating_mul(b as u64))
    }
    pub fn byte_len(&self) -> u64 {
        self.file_offset_end.saturating_sub(self.file_offset_start)
    }
}

pub struct OpenedCatalog {
    pub format: String,
    pub pinned_commit: Option<String>,
    pub shards: Vec<Arc<dyn ByteSource>>,
    pub shard_infos: Vec<ShardDescriptor>,
    pub tensors: BTreeMap<String, CatalogTensor>,
}

impl OpenedCatalog {
    pub fn bytes_fetched(&self) -> u64 {
        self.shards.iter().map(|s| s.bytes_fetched()).sum()
    }
}

fn dtype_to_weight_dtype(dtype: &str) -> Option<WeightDtype> {
    match dtype.to_ascii_uppercase().as_str() {
        "F32" => Some(WeightDtype::F32),
        "F16" => Some(WeightDtype::F16),
        "BF16" => Some(WeightDtype::BF16),
        "F8_E4M3" | "FP8_E4M3" => Some(WeightDtype::Fp8E4M3),
        "Q8_0" => Some(WeightDtype::Q8_0),
        "Q4_0" => Some(WeightDtype::Q4_0),
        "Q4_K" => Some(WeightDtype::Q4K),
        "Q5_K" => Some(WeightDtype::Q5K),
        "Q6_K" => Some(WeightDtype::Q6K),
        "IQ4_NL" => Some(WeightDtype::Iq4Nl),
        "MXFP4" => Some(WeightDtype::Mxfp4),
        "TQ1_0" => Some(WeightDtype::TQ1_0),
        "TQ2_0" => Some(WeightDtype::TQ2_0),
        _ => None,
    }
}

// ---- Minimal zero-full-load GGUF v2/v3 header parser over ByteSource ------------------------

struct PrefixReader<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> PrefixReader<'a> {
    fn new(buf: &'a [u8]) -> Self {
        Self { buf, pos: 0 }
    }
    fn take(&mut self, n: usize) -> Result<&'a [u8]> {
        let end = self
            .pos
            .checked_add(n)
            .ok_or_else(|| anyhow!("GGUF header cursor overflow"))?;
        if end > self.buf.len() {
            bail!("NEED_MORE_BYTES");
        }
        let s = &self.buf[self.pos..end];
        self.pos = end;
        Ok(s)
    }
    fn u8(&mut self) -> Result<u8> {
        Ok(self.take(1)?[0])
    }
    fn u32(&mut self) -> Result<u32> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }
    fn u64(&mut self) -> Result<u64> {
        Ok(u64::from_le_bytes(self.take(8)?.try_into().unwrap()))
    }
    fn string(&mut self) -> Result<String> {
        let len = usize::try_from(self.u64()?)?;
        if len > 16 * 1024 * 1024 {
            bail!("GGUF string length {len} exceeds 16 MiB cap");
        }
        let bytes = self.take(len)?;
        Ok(String::from_utf8_lossy(bytes).into_owned())
    }
    fn skip_value(&mut self, vtype: u32) -> Result<Option<u64>> {
        match vtype {
            0 | 1 | 7 => {
                let b = self.u8()?;
                Ok(Some(b as u64))
            }
            2 | 3 => {
                let bytes = self.take(2)?;
                Ok(Some(u16::from_le_bytes(bytes.try_into().unwrap()) as u64))
            }
            4 | 5 | 6 => {
                let v = self.u32()?;
                Ok(Some(v as u64))
            }
            8 => {
                let _ = self.string()?;
                Ok(None)
            }
            9 => {
                let elem_type = self.u32()?;
                let count = self.u64()?;
                for _ in 0..count {
                    let _ = self.skip_value(elem_type)?;
                }
                Ok(None)
            }
            10 | 11 | 12 => {
                let v = self.u64()?;
                Ok(Some(v))
            }
            other => bail!("unsupported GGUF metadata value type {other}"),
        }
    }
}

fn ggml_type_byte_len(ggml: GgmlType, n_elems: u64) -> Option<u64> {
    let wt = ggml.to_weight_dtype();
    let be = wt.block_elems() as u64;
    let bb = wt.block_bytes() as u64;
    if be == 0 || n_elems % be != 0 {
        return None;
    }
    Some((n_elems / be).saturating_mul(bb))
}

fn parse_gguf_catalog(src: Arc<dyn ByteSource>, pinned_commit: Option<String>) -> Result<OpenedCatalog> {
    let total = src.len();
    let mut prefix_len = (2u64 * 1024 * 1024).min(total);
    let max_header = (32u64 * 1024 * 1024).min(total);

    loop {
        let mut buf = vec![0u8; prefix_len as usize];
        src.read_at(0, &mut buf)?;
        let mut r = PrefixReader::new(&buf);
        let magic = r.take(4)?;
        if magic != b"GGUF" {
            bail!("not a GGUF file");
        }
        let version = r.u32()?;
        if version != 2 && version != 3 {
            bail!("unsupported GGUF version {version} (expected 2 or 3)");
        }
        let n_tensors = usize::try_from(r.u64()?)?;
        let n_kv = usize::try_from(r.u64()?)?;
        let mut alignment = 32u64;

        let mut parse_body = || -> Result<(BTreeMap<String, CatalogTensor>, u64)> {
            for _ in 0..n_kv {
                let key = r.string()?;
                let vtype = r.u32()?;
                let num = r.skip_value(vtype)?;
                if key == "general.alignment" {
                    if let Some(a) = num.filter(|&a| a >= 1 && a.is_power_of_two()) {
                        alignment = a;
                    }
                }
            }
            let mut raw_entries: Vec<(String, Vec<usize>, String, GgmlType, u64, bool)> =
                Vec::with_capacity(n_tensors);
            for _ in 0..n_tensors {
                let name = r.string()?;
                let n_dims = usize::try_from(r.u32()?)?;
                let mut dims = Vec::with_capacity(n_dims);
                for _ in 0..n_dims {
                    dims.push(usize::try_from(r.u64()?)?);
                }
                // GGUF stores dims reversed relative to PyTorch [out, in]
                dims.reverse();
                let gtype_u32 = r.u32()?;
                let rel_offset = r.u64()?;
                let (dtype_name, ggml_opt) = match GgmlType::from_u32(gtype_u32) {
                    Ok(gt) => (gt.name(), Some(gt)),
                    Err(_) => (format!("GGML_{gtype_u32}"), None),
                };
                let supported = ggml_opt.is_some() && dtype_to_weight_dtype(&dtype_name).is_some();
                let fallback = ggml_opt.unwrap_or(GgmlType::F32);
                raw_entries.push((name, dims, dtype_name, fallback, rel_offset, supported));
            }
            let header_end = r.pos as u64;
            let data_start = header_end.div_ceil(alignment).saturating_mul(alignment);

            let mut map = BTreeMap::new();
            for (name, shape, dtype, ggml, rel_offset, supported) in raw_entries {
                let n_elems: u64 = shape.iter().fold(1u64, |a, &b| a.saturating_mul(b as u64));
                let byte_len = if supported {
                    ggml_type_byte_len(ggml, n_elems).unwrap_or(0)
                } else {
                    0
                };
                let abs_start = data_start.saturating_add(rel_offset);
                let abs_end = abs_start.saturating_add(byte_len).min(total);
                let canon = canonical_tensor_name(&name);
                map.insert(
                    name.clone(),
                    CatalogTensor {
                        name,
                        canonical_name: canon,
                        dtype,
                        shape,
                        shard_index: 0,
                        file_offset_start: abs_start,
                        file_offset_end: abs_end,
                        supported_for_decode: supported,
                    },
                );
            }
            Ok((map, data_start))
        };

        match parse_body() {
            Ok((tensors, _)) => {
                let info = ShardDescriptor {
                    name: src.identity(),
                    bytes: total,
                    tensors: tensors.len(),
                };
                return Ok(OpenedCatalog {
                    format: format!("gguf_v{version}"),
                    pinned_commit,
                    shards: vec![src],
                    shard_infos: vec![info],
                    tensors,
                });
            }
            Err(e) if e.to_string().contains("NEED_MORE_BYTES") && prefix_len < max_header => {
                prefix_len = (prefix_len * 2).min(max_header);
                continue;
            }
            Err(e) => return Err(e),
        }
    }
}

fn open_single_source(src: Arc<dyn ByteSource>, pinned_commit: Option<String>) -> Result<OpenedCatalog> {
    if src.len() < 8 {
        bail!("source {:?} too small ({} bytes)", src.identity(), src.len());
    }
    let mut magic = [0u8; 4];
    src.read_at(0, &mut magic)?;
    if &magic == b"GGUF" {
        return parse_gguf_catalog(src, pinned_commit);
    }
    let hdr = parse_safetensors_header(src.as_ref())?;
    let mut tensors = BTreeMap::new();
    for (name, entry) in hdr.tensors {
        let supported = dtype_to_weight_dtype(&entry.dtype).is_some();
        let canon = canonical_tensor_name(&name);
        tensors.insert(
            name.clone(),
            CatalogTensor {
                name,
                canonical_name: canon,
                dtype: entry.dtype,
                shape: entry.shape,
                shard_index: 0,
                file_offset_start: entry.file_offset_start,
                file_offset_end: entry.file_offset_end,
                supported_for_decode: supported,
            },
        );
    }
    let info = ShardDescriptor {
        name: src.identity(),
        bytes: hdr.file_bytes,
        tensors: tensors.len(),
    };
    Ok(OpenedCatalog {
        format: "safetensors".to_string(),
        pinned_commit,
        shards: vec![src],
        shard_infos: vec![info],
        tensors,
    })
}

fn open_local_dir_or_file(path: &Path) -> Result<OpenedCatalog> {
    if path.is_file() {
        let src: Arc<dyn ByteSource> = Arc::new(FileByteSource::open(path)?);
        return open_single_source(src, None);
    }
    if !path.is_dir() {
        bail!("X-Ray source path does not exist: {}", path.display());
    }
    let single = path.join("model.safetensors");
    if single.is_file() {
        let src: Arc<dyn ByteSource> = Arc::new(FileByteSource::open(&single)?);
        return open_single_source(src, None);
    }
    let idx_path = path.join("model.safetensors.index.json");
    if idx_path.is_file() {
        let raw = std::fs::read_to_string(&idx_path)?;
        let v: serde_json::Value = serde_json::from_str(&raw)?;
        let weight_map = v
            .get("weight_map")
            .and_then(|m| m.as_object())
            .ok_or_else(|| anyhow!("sharded index missing weight_map"))?;
        let mut shard_names: Vec<String> = weight_map
            .values()
            .filter_map(|x| x.as_str().map(str::to_string))
            .collect();
        shard_names.sort();
        shard_names.dedup();

        let mut shards: Vec<Arc<dyn ByteSource>> = Vec::with_capacity(shard_names.len());
        let mut shard_infos = Vec::with_capacity(shard_names.len());
        let mut tensors = BTreeMap::new();
        for (sidx, sname) in shard_names.iter().enumerate() {
            if sname.contains("..") || sname.contains('/') || sname.contains('\\') {
                bail!("refusing unsafe shard filename {sname:?}");
            }
            let spath = path.join(sname);
            let src: Arc<dyn ByteSource> = Arc::new(FileByteSource::open(&spath)?);
            let hdr = parse_safetensors_header(src.as_ref())?;
            let tcount = hdr.tensors.len();
            for (name, entry) in hdr.tensors {
                let supported = dtype_to_weight_dtype(&entry.dtype).is_some();
                let canon = canonical_tensor_name(&name);
                tensors.insert(
                    name.clone(),
                    CatalogTensor {
                        name,
                        canonical_name: canon,
                        dtype: entry.dtype,
                        shape: entry.shape,
                        shard_index: sidx,
                        file_offset_start: entry.file_offset_start,
                        file_offset_end: entry.file_offset_end,
                        supported_for_decode: supported,
                    },
                );
            }
            shard_infos.push(ShardDescriptor {
                name: sname.clone(),
                bytes: hdr.file_bytes,
                tensors: tcount,
            });
            shards.push(src);
        }
        return Ok(OpenedCatalog {
            format: "safetensors_sharded".to_string(),
            pinned_commit: None,
            shards,
            shard_infos,
            tensors,
        });
    }
    // Fall back to first .gguf or .safetensors inside directory
    let mut entries: Vec<PathBuf> = std::fs::read_dir(path)?
        .filter_map(|e| e.ok().map(|x| x.path()))
        .filter(|p| {
            p.is_file()
                && matches!(
                    p.extension().and_then(|s| s.to_str()),
                    Some("gguf" | "safetensors")
                )
        })
        .collect();
    entries.sort();
    if let Some(first) = entries.first() {
        let src: Arc<dyn ByteSource> = Arc::new(FileByteSource::open(first)?);
        return open_single_source(src, None);
    }
    bail!("no SafeTensors or GGUF checkpoint found in {}", path.display())
}

pub fn open_catalog(
    input: &XraySourceInput,
    resolve_model: &dyn Fn(&str) -> Option<PathBuf>,
    check_read_path: &dyn Fn(&Path) -> Result<()>,
    max_bytes: Option<u64>,
    remote_policy: RemotePolicy,
) -> Result<OpenedCatalog> {
    let spec = match input {
        XraySourceInput::LocalPath(p) => XraySourceSpec {
            path: Some(p.clone()),
            repo: None,
            revision: None,
            file: None,
        },
        XraySourceInput::Structured(s) => s.clone(),
    };
    if let Some(raw_path) = spec.path.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
        if spec.repo.is_some() {
            bail!("specify either `path` or `repo`/`file`, not both");
        }
        let resolved = resolve_model(raw_path).unwrap_or_else(|| crate::registry::expand_home(raw_path));
        check_read_path(&resolved)?;
        return open_local_dir_or_file(&resolved);
    }
    let repo = spec
        .repo
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .ok_or_else(|| anyhow!("X-Ray source requires `path` or `repo` + `file`"))?;
    let file = spec
        .file
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .ok_or_else(|| anyhow!("remote X-Ray source requires `file` alongside `repo`"))?;
    let revision = spec.revision.as_deref().unwrap_or("main");
    let budget = max_bytes.unwrap_or(DEFAULT_REMOTE_MAX_BYTES);
    let remote = RemoteByteSource::open_hf(repo, revision, file, budget, remote_policy)?;
    let pinned = remote.pinned_commit().map(str::to_string);
    open_single_source(Arc::new(remote), pinned)
}

/// Summarizes an opened catalog into `tachibana/xray-probe/v1` payload fields.
pub fn summarize_probe(cat: &OpenedCatalog) -> serde_json::Value {
    let mut total_params = 0u64;
    let mut total_weight_bytes = 0u64;
    let mut by_dtype_map: BTreeMap<String, (usize, u64, u64)> = BTreeMap::new();
    let mut unsupported: Vec<String> = Vec::new();

    for t in cat.tensors.values() {
        let elems = t.n_elems();
        let bytes = t.byte_len();
        total_params = total_params.saturating_add(elems);
        total_weight_bytes = total_weight_bytes.saturating_add(bytes);
        let e = by_dtype_map.entry(t.dtype.clone()).or_insert((0, 0, 0));
        e.0 += 1;
        e.1 = e.1.saturating_add(elems);
        e.2 = e.2.saturating_add(bytes);
        if !t.supported_for_decode && !unsupported.contains(&t.dtype) {
            unsupported.push(t.dtype.clone());
        }
    }

    let effective_bpw = if total_params > 0 {
        let exact_bpw = (total_weight_bytes as f64 * 8.0) / (total_params as f64);
        if exact_bpw > 0.0 {
            exact_bpw
        } else {
            let weighted: f64 = by_dtype_map
                .iter()
                .map(|(dt, &(_, elems, _))| dtype_bits_per_weight(dt).unwrap_or(0.0) * elems as f64)
                .sum();
            weighted / total_params as f64
        }
    } else {
        0.0
    };

    let by_dtype: Vec<serde_json::Value> = by_dtype_map
        .into_iter()
        .map(|(dtype, (count, params, bytes))| {
            serde_json::json!({
                "dtype": dtype,
                "tensors": count,
                "params": params,
                "bytes": bytes,
                "supported_for_decode": dtype_to_weight_dtype(&dtype).is_some(),
            })
        })
        .collect();

    serde_json::json!({
        "schema": SCHEMA_XRAY_PROBE,
        "format": cat.format,
        "pinned_commit": cat.pinned_commit,
        "shards": cat.shard_infos,
        "tensors": cat.tensors.len(),
        "params": total_params,
        "weight_bytes": total_weight_bytes,
        "effective_bpw": effective_bpw,
        "by_dtype": by_dtype,
        "unsupported": unsupported,
        "bytes_fetched": cat.bytes_fetched(),
    })
}

/// Decodes a slice of rows `[row_start..row_start+n_rows]` of a 1D/2D tensor into `f32`.
fn decode_tensor_rows(
    cat: &OpenedCatalog,
    t: &CatalogTensor,
    row_start: usize,
    n_rows: usize,
) -> Result<(Vec<f32>, usize)> {
    let wdt = dtype_to_weight_dtype(&t.dtype)
        .ok_or_else(|| anyhow!("unsupported dtype {:?} for {}", t.dtype, t.name))?;
    let (rows, cols) = match t.shape.as_slice() {
        [c] => (1usize, *c),
        [r, c] => (*r, *c),
        other => bail!("xray_diff supports 1D/2D tensors, got {:?} for {}", other, t.name),
    };
    let take_rows = n_rows.min(rows.saturating_sub(row_start));
    if take_rows == 0 || cols == 0 {
        return Ok((Vec::new(), cols));
    }
    let src = &cat.shards[t.shard_index];
    let row_bytes = wdt.row_bytes(cols)?;
    let byte_off = t
        .file_offset_start
        .checked_add((row_start as u64).saturating_mul(row_bytes as u64))
        .ok_or_else(|| anyhow!("row offset overflow for {}", t.name))?;
    let read_bytes = take_rows.saturating_mul(row_bytes);
    let mut raw = vec![0u8; read_bytes];
    src.read_at(byte_off, &mut raw)?;

    // Fast path for flat float dtypes; WeightTensor::dequantize_row for quantized GGML types.
    let mut out = vec![0.0f32; take_rows * cols];
    match wdt {
        WeightDtype::F32 => {
            for (dst, chunk) in out.iter_mut().zip(raw.chunks_exact(4)) {
                *dst = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
            }
        }
        WeightDtype::F16 => {
            for (dst, chunk) in out.iter_mut().zip(raw.chunks_exact(2)) {
                *dst = f16_to_f32(u16::from_le_bytes([chunk[0], chunk[1]]));
            }
        }
        WeightDtype::BF16 => {
            for (dst, chunk) in out.iter_mut().zip(raw.chunks_exact(2)) {
                *dst = bf16_to_f32(u16::from_le_bytes([chunk[0], chunk[1]]));
            }
        }
        WeightDtype::Fp8E4M3 => {
            for (dst, &b) in out.iter_mut().zip(raw.iter()) {
                *dst = fp8_e4m3_to_f32(b);
            }
        }
        other => {
            let wt = WeightTensor::from_storage(
                TensorStorage::OwnedBytes(Arc::from(raw)),
                take_rows,
                cols,
                other,
            )?;
            for r in 0..take_rows {
                wt.dequantize_row(r, &mut out[r * cols..(r + 1) * cols]);
            }
        }
    }
    Ok((out, cols))
}

/// Power iteration for top-1 singular vector `(u, v, sigma1)` of a `[rows x cols]` matrix `d`
/// plus directional projection estimator `alpha = -<u^T Δ, u^T W> / ||u^T W||^2` and `R^2`.
fn top1_directional_edit(delta: &[f64], base: &[f64], rows: usize, cols: usize) -> Option<serde_json::Value> {
    if rows < 2 || cols < 2 {
        return None;
    }
    let mut v = vec![0.0f64; cols];
    for (j, slot) in v.iter_mut().enumerate() {
        *slot = ((j as f64 + 1.0) * 0.61803398875).sin();
    }
    let vn = v.iter().map(|x| x * x).sum::<f64>().sqrt();
    if vn == 0.0 {
        return None;
    }
    for x in &mut v {
        *x /= vn;
    }
    let mut u = vec![0.0f64; rows];
    let mut sigma1 = 0.0f64;
    for _ in 0..16 {
        for r in 0..rows {
            let row = &delta[r * cols..(r + 1) * cols];
            let mut acc = 0.0f64;
            for c in 0..cols {
                acc += row[c] * v[c];
            }
            u[r] = acc;
        }
        let un = u.iter().map(|x| x * x).sum::<f64>().sqrt();
        if un <= 1e-15 {
            return None;
        }
        for x in &mut u {
            *x /= un;
        }
        v.fill(0.0);
        for r in 0..rows {
            let ur = u[r];
            let row = &delta[r * cols..(r + 1) * cols];
            for c in 0..cols {
                v[c] += ur * row[c];
            }
        }
        let vn2 = v.iter().map(|x| x * x).sum::<f64>().sqrt();
        if vn2 <= 1e-15 {
            return None;
        }
        sigma1 = vn2;
        for x in &mut v {
            *x /= vn2;
        }
    }
    // Compute u^T Δ and u^T W_base (length cols), then alpha = -<u^T Δ, u^T W> / ||u^T W||^2.
    let mut ut_d = vec![0.0f64; cols];
    let mut ut_w = vec![0.0f64; cols];
    for r in 0..rows {
        let ur = u[r];
        let drow = &delta[r * cols..(r + 1) * cols];
        let brow = &base[r * cols..(r + 1) * cols];
        for c in 0..cols {
            ut_d[c] += ur * drow[c];
            ut_w[c] += ur * brow[c];
        }
    }
    let denom: f64 = ut_w.iter().map(|x| x * x).sum();
    let d_energy: f64 = ut_d.iter().map(|x| x * x).sum();
    if denom <= 1e-18 || d_energy <= 1e-18 {
        return None;
    }
    let dot: f64 = ut_d.iter().zip(&ut_w).map(|(a, b)| a * b).sum();
    let alpha = -dot / denom;
    let r2 = ((dot * dot) / (denom * d_energy)).clamp(0.0, 1.0);
    let total_delta_e: f64 = delta.iter().map(|x| x * x).sum();
    let top1_share = if total_delta_e > 0.0 {
        ((sigma1 * sigma1) / total_delta_e).clamp(0.0, 1.0)
    } else {
        0.0
    };
    Some(serde_json::json!({
        "sigma1": sigma1,
        "top1_energy_share": top1_share,
        "alpha": alpha,
        "r2": r2,
    }))
}

pub fn diff_catalogs(
    base: &OpenedCatalog,
    target: &OpenedCatalog,
    coverage: &str,
    filter_tensors: Option<&[String]>,
    max_tensors: usize,
) -> Result<serde_json::Value> {
    if !matches!(coverage, "headers" | "sampled" | "full") {
        bail!("xray_diff: coverage must be \"headers\", \"sampled\", or \"full\", got {coverage:?}");
    }
    let base_canon: BTreeMap<String, &CatalogTensor> = base
        .tensors
        .values()
        .map(|t| (t.canonical_name.clone(), t))
        .collect();
    let target_canon: BTreeMap<String, &CatalogTensor> = target
        .tensors
        .values()
        .map(|t| (t.canonical_name.clone(), t))
        .collect();

    let mut only_in_base = Vec::new();
    let mut only_in_target = Vec::new();
    let mut shape_mismatches = Vec::new();
    let mut dtype_changes = Vec::new();
    let mut shared: Vec<(&CatalogTensor, &CatalogTensor)> = Vec::new();

    for (k, bt) in &base_canon {
        match target_canon.get(k) {
            None => only_in_base.push(k.clone()),
            Some(tt) => {
                if bt.shape != tt.shape {
                    shape_mismatches.push(serde_json::json!({"tensor": k, "base_shape": bt.shape, "target_shape": tt.shape}));
                    continue;
                }
                if bt.dtype != tt.dtype {
                    dtype_changes.push(serde_json::json!({"tensor": k, "base_dtype": bt.dtype, "target_dtype": tt.dtype}));
                }
                if let Some(filters) = filter_tensors {
                    if !filters.iter().any(|f| f == k || f == &bt.name || f == &tt.name) {
                        continue;
                    }
                }
                shared.push((*bt, *tt));
            }
        }
    }
    for k in target_canon.keys() {
        if !base_canon.contains_key(k) {
            only_in_target.push(k.clone());
        }
    }

    let mut tensor_reports = Vec::new();
    let mut any_different = false;
    let mut any_low_rank_signal = false;
    let mut any_sampled_only = coverage != "full";
    let mut inspected = 0usize;

    if coverage != "headers" {
        for (bt, tt) in shared.iter().take(max_tensors) {
            if !bt.supported_for_decode || !tt.supported_for_decode {
                tensor_reports.push(serde_json::json!({
                    "tensor": bt.canonical_name,
                    "coverage": "skipped_unsupported_dtype",
                    "base_dtype": bt.dtype,
                    "target_dtype": tt.dtype,
                    "identity": "inconclusive",
                }));
                any_sampled_only = true;
                continue;
            }
            if bt.shape.len() > 2 {
                any_sampled_only = true;
                continue;
            }
            let total_rows = if bt.shape.len() == 2 { bt.shape[0] } else { 1 };
            let (row_limit, actual_cov) = if coverage == "sampled" && total_rows > 64 {
                any_sampled_only = true;
                (64usize, "sampled")
            } else {
                (total_rows, "full")
            };

            let (b_vals, cols) = decode_tensor_rows(base, bt, 0, row_limit)?;
            let (t_vals, _) = decode_tensor_rows(target, tt, 0, row_limit)?;
            let actual_rows = if cols > 0 { b_vals.len() / cols } else { 0 };
            let mut b_f64 = Vec::with_capacity(b_vals.len());
            let mut d_f64 = Vec::with_capacity(b_vals.len());
            let (mut b2, mut t2, mut d2, mut dot, mut changed) = (0.0f64, 0.0f64, 0.0f64, 0.0f64, 0usize);
            for (&bv, &tv) in b_vals.iter().zip(&t_vals) {
                let bf = bv as f64;
                let tf = tv as f64;
                let df = tf - bf;
                b_f64.push(bf);
                d_f64.push(df);
                b2 += bf * bf;
                t2 += tf * tf;
                d2 += df * df;
                dot += bf * tf;
                if df.abs() > 1e-7 {
                    changed += 1;
                }
            }
            let rel_l2 = if b2 > 0.0 { (d2 / b2).sqrt() } else { d2.sqrt() };
            let cosine = if b2 > 0.0 && t2 > 0.0 {
                Some((dot / (b2.sqrt() * t2.sqrt())).clamp(-1.0, 1.0))
            } else {
                None
            };
            // Honesty rule: sampled coverage NEVER claims `identical`!
            let identity = if changed == 0 {
                if actual_cov == "full" {
                    "identical"
                } else {
                    "no_difference_in_sample"
                }
            } else {
                any_different = true;
                "different"
            };
            let edit = if changed > 0 && actual_rows >= 2 && cols >= 2 {
                let ed = top1_directional_edit(&d_f64, &b_f64, actual_rows, cols);
                if let Some(ref e) = ed {
                    if e["top1_energy_share"].as_f64().unwrap_or(0.0) >= 0.55
                        && e["r2"].as_f64().unwrap_or(0.0) >= 0.70
                    {
                        any_low_rank_signal = true;
                    }
                }
                ed
            } else {
                None
            };
            inspected += 1;
            tensor_reports.push(serde_json::json!({
                "tensor": bt.canonical_name,
                "base_name": bt.name,
                "target_name": tt.name,
                "base_dtype": bt.dtype,
                "target_dtype": tt.dtype,
                "shape": bt.shape,
                "coverage": actual_cov,
                "rows_inspected": actual_rows,
                "identity": identity,
                "changed_elements": changed,
                "rel_l2": rel_l2,
                "cosine": cosine,
                "edit": edit,
            }));
        }
    }

    let verdict = if coverage == "headers" {
        if only_in_base.is_empty()
            && only_in_target.is_empty()
            && shape_mismatches.is_empty()
            && dtype_changes.is_empty()
        {
            "headers_match_only"
        } else {
            "catalog_differs"
        }
    } else if !any_different {
        if any_sampled_only || inspected < shared.len() {
            "no_difference_in_sample"
        } else {
            "identical"
        }
    } else if any_low_rank_signal {
        "consistent_with_low_rank_edit"
    } else if !dtype_changes.is_empty() {
        "inconclusive_cross_dtype_diff"
    } else {
        "diffuse_weight_change"
    };

    Ok(serde_json::json!({
        "schema": SCHEMA_XRAY_DIFF,
        "coverage": coverage,
        "verdict": verdict,
        "catalog_diff": {
            "base_format": base.format,
            "target_format": target.format,
            "shared_tensors": shared.len(),
            "inspected_tensors": inspected,
            "only_in_base": only_in_base,
            "only_in_target": only_in_target,
            "shape_mismatches": shape_mismatches,
            "dtype_changes": dtype_changes,
        },
        "tensors": tensor_reports,
        "bytes_fetched": base.bytes_fetched().saturating_add(target.bytes_fetched()),
    }))
}
