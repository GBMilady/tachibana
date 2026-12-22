//! Cart-LoRA (LNLR) adapters: loading, the per-linear delta the engine adds, and the
//! turn-level routing rule. `docs/lora.md` cites the reference, the training export and
//! the cartridge runtime for every rule here.
//!
//! An adapter never touches the base model: `Session::set_adapter` attaches one to a
//! session, any number can be loaded at once, and each session has at most one active.
//! The delta is `(alpha / rank) * scale * B (A x)`, added to the output of the linear it
//! targets, with `x` being exactly what that linear was given.

use crate::blas::gemv;
use crate::config::ModelConfig;
use anyhow::{anyhow, bail, Context, Result};
use safetensors::{Dtype, SafeTensors};
use serde::{Deserialize, Serialize};
use std::path::Path;

/// Target names in LNLR bit order: bit `i` of `target_mask` is `TARGETS[i]`.
pub const TARGETS: [&str; 7] = ["q", "k", "v", "o", "w1", "w2", "w3"];
pub const HEADER_BYTES: usize = 160;
pub const MAX_RANK: usize = 32;
pub const MAX_LAYERS: usize = 32;
/// `LAIN_LORA_SCRATCH_MAX`: the cartridge's shared payload buffer.
pub const SCRATCH_MAX: usize = 262_144;

/// How the adapter's matrices were stored (what the cartridge would decode).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum WeightFmt {
    Fp32,
    Int8,
    Q4_0,
}

impl WeightFmt {
    pub fn label(self) -> &'static str {
        match self {
            WeightFmt::Fp32 => "fp32",
            WeightFmt::Int8 => "int8",
            WeightFmt::Q4_0 => "q4_0",
        }
    }
}

/// `A [rank x in]` and `B [out x rank]`, row-major, dequantized.
#[derive(Debug, Clone)]
struct Pair {
    a: Vec<f32>,
    b: Vec<f32>,
    in_dim: usize,
    out_dim: usize,
}

#[derive(Debug, Clone)]
pub struct Adapter {
    pub name: String,
    pub domain_tag: String,
    /// Comma-separated lowercase routing keywords.
    pub keywords: String,
    pub aff_min: i16,
    pub aff_max: i16,
    pub wired_min: i16,
    pub n_layers: usize,
    pub dim: usize,
    pub kv_dim: usize,
    /// Hidden width of the W1 / W2 / W3 target: the dense main FFN, or the MoE shared expert.
    pub hidden_dim: usize,
    pub rank: usize,
    /// Bit `i` set: target `TARGETS[i]` is present.
    pub target_mask: u8,
    pub alpha: f32,
    pub weight_fmt: WeightFmt,
    mats: Vec<[Option<Pair>; 7]>,
}

/// `(in_dim, out_dim)` of a target for a model geometry.
fn target_dims(target: usize, dim: usize, kv_dim: usize, hidden: usize) -> (usize, usize) {
    match target {
        1 | 2 => (dim, kv_dim),
        4 | 6 => (dim, hidden),
        5 => (hidden, dim),
        _ => (dim, dim),
    }
}

/// The hidden width an adapter's W1 / W2 / W3 must match, as `train_lain.py` exports it.
pub fn model_hidden(cfg: &ModelConfig) -> usize {
    if cfg.is_moe() {
        cfg.shared_hidden_dim
    } else {
        cfg.hidden_dim
    }
}

/// IEEE CRC32 (reflected 0xEDB88320), as `crc32_of` in `lain_lora.c`.
pub fn crc32(data: &[u8]) -> u32 {
    let mut crc = 0xFFFF_FFFFu32;
    for &b in data {
        crc ^= b as u32;
        for _ in 0..8 {
            crc = (crc >> 1) ^ (0xEDB8_8320 & 0u32.wrapping_sub(crc & 1));
        }
    }
    !crc
}

fn be_u16(b: &[u8], at: usize) -> u16 {
    u16::from_be_bytes([b[at], b[at + 1]])
}
fn be_u32(b: &[u8], at: usize) -> u32 {
    u32::from_be_bytes([b[at], b[at + 1], b[at + 2], b[at + 3]])
}
fn be_f32(b: &[u8], at: usize) -> f32 {
    f32::from_bits(be_u32(b, at))
}
fn text(b: &[u8]) -> String {
    let end = b.iter().position(|&c| c == 0).unwrap_or(b.len());
    String::from_utf8_lossy(&b[..end]).into_owned()
}

/// Bytes one `[rows x cols]` matrix takes in a payload.
pub fn matrix_bytes(fmt: WeightFmt, rows: usize, cols: usize) -> usize {
    match fmt {
        WeightFmt::Fp32 => rows * cols * 4,
        WeightFmt::Int8 => rows * 4 + ((rows * cols + 3) & !3),
        WeightFmt::Q4_0 => rows * cols.div_ceil(32) * 20,
    }
}

/// Decodes one payload matrix to f32, as `matvec_add` in `lain_lora.c` reads it.
fn decode_matrix(fmt: WeightFmt, m: &[u8], rows: usize, cols: usize) -> Vec<f32> {
    let mut out = vec![0f32; rows * cols];
    match fmt {
        WeightFmt::Fp32 => {
            for (i, o) in out.iter_mut().enumerate() {
                *o = be_f32(m, 4 * i);
            }
        }
        WeightFmt::Int8 => {
            let w = &m[4 * rows..];
            for r in 0..rows {
                let scale = be_f32(m, 4 * r);
                for c in 0..cols {
                    out[r * cols + c] = scale * (w[r * cols + c] as i8) as f32;
                }
            }
        }
        WeightFmt::Q4_0 => {
            let groups = cols.div_ceil(32);
            for r in 0..rows {
                for g in 0..groups {
                    let at = (r * groups + g) * 20;
                    let scale = be_f32(m, at);
                    for i in 0..32 {
                        let c = g * 32 + i;
                        if c >= cols {
                            break;
                        }
                        let byte = m[at + 4 + i / 2];
                        let nib = if i % 2 == 0 { byte & 15 } else { byte >> 4 };
                        // signed nibble: 0..7, then -8..-1
                        let v = if nib < 8 { nib as f32 } else { nib as f32 - 16.0 };
                        out[r * cols + c] = scale * v;
                    }
                }
            }
        }
    }
    out
}

impl Adapter {
    /// Loads an adapter file: an LNLR v1 image (by magic) or a safetensors state dict.
    pub fn load(path: &Path) -> Result<Self> {
        let bytes = std::fs::read(path).with_context(|| format!("reading {}", path.display()))?;
        let stem = path.file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default();
        if bytes.len() >= 4 && &bytes[..4] == b"LNLR" {
            Self::from_lnlr(&bytes).with_context(|| format!("parsing LNLR {}", path.display()))
        } else {
            Self::from_safetensors(&bytes, &stem, None, None).with_context(|| format!("parsing adapter {}", path.display()))
        }
    }

    /// An LNLR v1 image (`src/lain_lora.h`): 160-byte big-endian header, CRC32 over the
    /// padded payload, FP32 / INT8 / Q4_0 matrices. Rejects what `parse_header` and
    /// `load_bank` reject.
    pub fn from_lnlr(bytes: &[u8]) -> Result<Self> {
        if bytes.len() < HEADER_BYTES {
            bail!("truncated LNLR header");
        }
        if &bytes[..4] != b"LNLR" || be_u32(bytes, 4) != 1 {
            bail!("not an LNLR v1 image");
        }
        let crc = be_u32(bytes, 12);
        let (n_layers, dim, kv_dim, hidden_dim, rank) = (be_u16(bytes, 128) as usize, be_u16(bytes, 130) as usize, be_u16(bytes, 132) as usize, be_u16(bytes, 134) as usize, be_u16(bytes, 136) as usize);
        let mask = be_u16(bytes, 138);
        let fmt = match be_u16(bytes, 140) {
            0 => WeightFmt::Fp32,
            1 => WeightFmt::Int8,
            2 => WeightFmt::Q4_0,
            other => bail!("unknown weight_fmt {other}"),
        };
        let alpha = be_f32(bytes, 144);
        let payload_bytes = be_u32(bytes, 148) as usize;
        if n_layers == 0 || n_layers > MAX_LAYERS || dim == 0 || rank == 0 || rank > MAX_RANK || mask == 0 || mask & !0x7f != 0 || !alpha.is_finite() {
            bail!("LNLR header out of range (layers {n_layers}, dim {dim}, rank {rank}, targets 0x{mask:x})");
        }
        if mask & 0b110 != 0 && kv_dim == 0 {
            bail!("K / V targets with kv_dim 0");
        }
        if mask & 0b111_0000 != 0 && hidden_dim == 0 {
            bail!("W1 / W2 / W3 targets with hidden_dim 0");
        }
        let mut raw = 0usize;
        for _ in 0..n_layers {
            for t in 0..7 {
                if mask & (1 << t) != 0 {
                    let (i, o) = target_dims(t, dim, kv_dim, hidden_dim);
                    raw += matrix_bytes(fmt, rank, i) + matrix_bytes(fmt, o, rank);
                }
            }
        }
        if payload_bytes != (raw + 15) & !15 {
            bail!("payload_bytes {payload_bytes} does not match the header's layout ({} expected)", (raw + 15) & !15);
        }
        if bytes.len() - HEADER_BYTES < payload_bytes {
            bail!("LNLR image truncated: payload needs {payload_bytes} bytes");
        }
        let payload = &bytes[HEADER_BYTES..HEADER_BYTES + payload_bytes];
        if crc32(payload) != crc {
            bail!("LNLR payload CRC mismatch");
        }
        let mut at = 0usize;
        let mut mats = Vec::with_capacity(n_layers);
        for _ in 0..n_layers {
            let mut row: [Option<Pair>; 7] = Default::default();
            for (t, slot) in row.iter_mut().enumerate() {
                if mask & (1 << t) == 0 {
                    continue;
                }
                let (i, o) = target_dims(t, dim, kv_dim, hidden_dim);
                let a = decode_matrix(fmt, &payload[at..], rank, i);
                at += matrix_bytes(fmt, rank, i);
                let b = decode_matrix(fmt, &payload[at..], o, rank);
                at += matrix_bytes(fmt, o, rank);
                *slot = Some(Pair { a, b, in_dim: i, out_dim: o });
            }
            mats.push(row);
        }
        Ok(Self {
            name: text(&bytes[16..40]),
            domain_tag: text(&bytes[40..56]),
            keywords: text(&bytes[56..120]),
            aff_min: be_u16(bytes, 120) as i16,
            aff_max: be_u16(bytes, 122) as i16,
            wired_min: be_u16(bytes, 124) as i16,
            n_layers,
            dim,
            kv_dim,
            hidden_dim,
            rank,
            target_mask: mask as u8,
            alpha,
            weight_fmt: fmt,
            mats,
        })
    }

    /// A safetensors state dict with `layers.{i}.{q,k,v,o,w1,w2,w3}.lora_{A,B}` tensors
    /// (`export_lnlr_state_dict`), or the reference module names
    /// (`layers.{i}.attn.wq.lora_A`, `layers.{i}.ffn.w1.lora_A`, `layers.{i}.moe.shared.w1.lora_A`);
    /// other tensors are ignored. `A` is `[rank, in]`, `B` is `[out, rank]`. The rank comes
    /// from the shapes; `alpha` from the argument, else the file's `alpha` / `lora_alpha`
    /// metadata. Routing fields come from metadata (`name`, `domain_tag`, `keywords`,
    /// `aff_min`, `aff_max`, `wired_min`) when present, else match everything.
    pub fn from_safetensors(bytes: &[u8], default_name: &str, alpha: Option<f32>, n_layers: Option<usize>) -> Result<Self> {
        let (_, meta) = SafeTensors::read_metadata(bytes).map_err(|e| anyhow!("{e}"))?;
        let md = meta.metadata().clone().unwrap_or_default();
        let st = SafeTensors::deserialize(bytes).map_err(|e| anyhow!("{e}"))?;
        let read = |name: &str| -> Result<(Vec<f32>, Vec<usize>)> {
            let t = st.tensor(name).map_err(|e| anyhow!("{name}: {e}"))?;
            if t.dtype() != Dtype::F32 {
                bail!("{name} is not F32");
            }
            Ok((t.data().chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect(), t.shape().to_vec()))
        };
        // (layer, target) -> tensor name of A
        let mut found: Vec<(usize, usize, String)> = Vec::new();
        for name in st.names() {
            let Some(base) = name.strip_suffix(".lora_A") else { continue };
            let Some(rest) = base.strip_prefix("layers.") else { continue };
            let Some((layer, module)) = rest.split_once('.') else { continue };
            let Ok(layer) = layer.parse::<usize>() else { continue };
            let target = match module {
                "q" | "attn.wq" => 0,
                "k" | "attn.wk" => 1,
                "v" | "attn.wv" => 2,
                "o" | "attn.wo" => 3,
                "w1" | "ffn.w1" | "moe.shared.w1" => 4,
                "w2" | "ffn.w2" | "moe.shared.w2" => 5,
                "w3" | "ffn.w3" | "moe.shared.w3" => 6,
                _ => continue,
            };
            found.push((layer, target, base.to_string()));
        }
        if found.is_empty() {
            bail!("no lora_A / lora_B tensors found");
        }
        found.sort();
        let layers = n_layers.or_else(|| md.get("n_layers").and_then(|s| s.parse().ok())).unwrap_or_else(|| found.iter().map(|f| f.0).max().unwrap() + 1);
        if layers == 0 || layers > MAX_LAYERS || found.iter().any(|f| f.0 >= layers) {
            bail!("layer index out of range for {layers} layers");
        }
        let mut mats: Vec<[Option<Pair>; 7]> = (0..layers).map(|_| Default::default()).collect();
        let (mut rank, mut dim, mut kv_dim, mut hidden, mut mask) = (0usize, 0usize, 0usize, 0usize, 0u8);
        for (layer, target, base) in &found {
            let (a, sa) = read(&format!("{base}.lora_A"))?;
            let (b, sb) = read(&format!("{base}.lora_B"))?;
            if sa.len() != 2 || sb.len() != 2 || sb[1] != sa[0] {
                bail!("{base}: lora_A {sa:?} and lora_B {sb:?} are not [rank, in] and [out, rank]");
            }
            if rank != 0 && sa[0] != rank {
                bail!("{base}: rank {} differs from {rank}", sa[0]);
            }
            rank = sa[0];
            let (i, o) = (sa[1], sb[0]);
            // every target fixes part of the geometry; they must agree
            let fix = |slot: &mut usize, v: usize, what: &str| -> Result<()> {
                if *slot != 0 && *slot != v {
                    bail!("{base}: {what} {v} differs from {}", *slot);
                }
                *slot = v;
                Ok(())
            };
            match target {
                0 | 3 => {
                    fix(&mut dim, i, "dim")?;
                    fix(&mut dim, o, "dim")?;
                }
                1 | 2 => {
                    fix(&mut dim, i, "dim")?;
                    fix(&mut kv_dim, o, "kv_dim")?;
                }
                4 | 6 => {
                    fix(&mut dim, i, "dim")?;
                    fix(&mut hidden, o, "hidden_dim")?;
                }
                _ => {
                    fix(&mut hidden, i, "hidden_dim")?;
                    fix(&mut dim, o, "dim")?;
                }
            }
            mask |= 1 << target;
            mats[*layer][*target] = Some(Pair { a, b, in_dim: i, out_dim: o });
        }
        if rank == 0 || rank > MAX_RANK {
            bail!("rank {rank} outside 1..={MAX_RANK}");
        }
        // LNLR has one target mask for every layer
        for (l, row) in mats.iter().enumerate() {
            for t in 0..7 {
                if (mask & (1 << t) != 0) != row[t].is_some() {
                    bail!("layer {l} lacks target {} that other layers have", TARGETS[t]);
                }
            }
        }
        let alpha = alpha.or_else(|| md.get("alpha").or_else(|| md.get("lora_alpha")).and_then(|s| s.parse().ok())).ok_or_else(|| anyhow!("no alpha: pass one or store `alpha` in the file's metadata"))?;
        if !alpha.is_finite() {
            bail!("alpha must be finite");
        }
        let int = |k: &str, d: i16| md.get(k).and_then(|s| s.parse::<i16>().ok()).unwrap_or(d);
        Ok(Self {
            name: md.get("name").cloned().unwrap_or_else(|| default_name.to_string()),
            domain_tag: md.get("domain_tag").cloned().unwrap_or_default(),
            keywords: md.get("keywords").cloned().unwrap_or_default(),
            aff_min: int("aff_min", -100),
            aff_max: int("aff_max", 100),
            wired_min: int("wired_min", 0),
            n_layers: layers,
            dim,
            kv_dim,
            hidden_dim: hidden,
            rank,
            target_mask: mask,
            alpha,
            weight_fmt: WeightFmt::Fp32,
            mats,
        })
    }

    pub fn has_target(&self, target: usize) -> bool {
        target < 7 && self.target_mask & (1 << target) != 0
    }

    /// Names of the targets present, in LNLR order.
    pub fn targets(&self) -> Vec<&'static str> {
        (0..7).filter(|&t| self.has_target(t)).map(|t| TARGETS[t]).collect()
    }

    /// `alpha / rank`.
    pub fn gain(&self) -> f32 {
        self.alpha / self.rank as f32
    }

    /// `lain_lora_bank_compatible` plus the per-matrix shapes: the adapter must have the
    /// model's layer count and `dim`, its K / V targets the model's `kv_dim`, and its
    /// W1 / W2 / W3 targets the hidden width of the dense main FFN or the MoE shared expert.
    pub fn compatible(&self, cfg: &ModelConfig) -> std::result::Result<(), String> {
        if self.n_layers != cfg.n_layers || self.dim != cfg.dim {
            return Err(format!("adapter {:?} is for {} layers x dim {}, the model has {} x {}", self.name, self.n_layers, self.dim, cfg.n_layers, cfg.dim));
        }
        if self.target_mask & 0b110 != 0 && self.kv_dim != cfg.kv_dim() {
            return Err(format!("adapter {:?} has kv_dim {}, the model {}", self.name, self.kv_dim, cfg.kv_dim()));
        }
        let hidden = model_hidden(cfg);
        let anchor_match = !cfg.is_moe() && cfg.shared_hidden_dim > 0 && self.hidden_dim == cfg.shared_hidden_dim;
        if self.target_mask & 0b111_0000 != 0 && self.hidden_dim != hidden && !anchor_match {
            return Err(format!("adapter {:?} has hidden_dim {}, the model's {} is {hidden}", self.name, self.hidden_dim, if cfg.is_moe() { "shared expert" } else { "FFN" }));
        }
        if self.has_target(6) && cfg.ffn_type != "swiglu" {
            return Err(format!("adapter {:?} targets w3, which only a SwiGLU model has", self.name));
        }
        Ok(())
    }

    /// The delta for one linear: `(alpha / rank) * scale * B (A x)`, or `None` when the
    /// adapter lacks this target, the dimensions do not fit, or the effective gain is zero
    /// (as `lain_lora_apply`).
    pub fn delta(&self, layer: usize, target: usize, x: &[f32], out_dim: usize, scale: f32) -> Option<Vec<f32>> {
        let p = self.mats.get(layer)?.get(target)?.as_ref()?;
        if x.len() != p.in_dim || out_dim != p.out_dim {
            return None;
        }
        let gain = self.gain() * scale;
        if gain == 0.0 {
            return None;
        }
        let mut down = vec![0f32; self.rank];
        gemv(&p.a, self.rank, p.in_dim, x, &mut down);
        let mut out = vec![0f32; p.out_dim];
        gemv(&p.b, p.out_dim, self.rank, &down, &mut out);
        for v in out.iter_mut() {
            *v *= gain;
        }
        Some(out)
    }

    /// The `A` and `B` matrices of one target (`[rank x in]`, `[out x rank]`) plus `(rank, in_dim, out_dim)`.
    pub fn layer_matrices_with_dims(&self, layer: usize, target: usize) -> Option<(&[f32], &[f32], usize, usize, usize)> {
        let p = self.mats.get(layer)?.get(target)?.as_ref()?;
        Some((&p.a, &p.b, self.rank, p.in_dim, p.out_dim))
    }

    /// Bytes of the LNLR payload this adapter would take if truncated/exported at `rank` in `fmt`.
    pub fn payload_bytes_for_rank(&self, rank: usize, fmt: WeightFmt) -> usize {
        if rank == 0 {
            return 0;
        }
        let raw: usize = self
            .mats
            .iter()
            .flatten()
            .flatten()
            .map(|p| matrix_bytes(fmt, rank, p.in_dim) + matrix_bytes(fmt, p.out_dim, rank))
            .sum();
        (raw + 15) & !15
    }

    /// The `A` and `B` matrices of one target (`[rank x in]`, `[out x rank]`), dequantized.
    pub fn matrices(&self, layer: usize, target: usize) -> Option<(&[f32], &[f32])> {
        let p = self.mats.get(layer)?.get(target)?.as_ref()?;
        Some((&p.a, &p.b))
    }

    /// Bytes held here (dequantized f32 matrices).
    pub fn resident_bytes(&self) -> usize {
        self.mats.iter().flatten().flatten().map(|p| (p.a.len() + p.b.len()) * 4).sum()
    }

    /// Bytes of the LNLR payload this adapter takes in a given format: what the cartridge
    /// copies into its `SCRATCH_MAX` buffer when the bank is routed.
    pub fn payload_bytes(&self, fmt: WeightFmt) -> usize {
        let raw: usize = self.mats.iter().flatten().flatten().map(|p| matrix_bytes(fmt, self.rank, p.in_dim) + matrix_bytes(fmt, p.out_dim, self.rank)).sum();
        (raw + 15) & !15
    }

    pub fn route_bank(&self, cfg: Option<&ModelConfig>) -> RouteBank {
        RouteBank { keywords: self.keywords.clone(), aff_min: self.aff_min as i32, aff_max: self.aff_max as i32, wired_min: self.wired_min as i32, eligible: cfg.map(|c| self.compatible(c).is_ok()).unwrap_or(true) }
    }
}

// ---- turn-level routing ------------------------------------------------------------------

fn lower(c: u8) -> u8 {
    c.to_ascii_lowercase()
}
fn word_char(c: u8) -> bool {
    c.is_ascii_alphanumeric()
}

/// `prompt_has`: case-insensitive, and a keyword that starts with a letter or digit must
/// start a word ("wire" hits "Wired", "art" does not hit "heart").
pub fn keyword_hit(prompt: &str, keyword: &str) -> bool {
    let (p, k) = (prompt.as_bytes(), keyword.as_bytes());
    if k.is_empty() {
        return false;
    }
    for at in 0..p.len() {
        if at > 0 && word_char(p[at - 1]) && word_char(k[0]) {
            continue;
        }
        if p.len() - at >= k.len() && p[at..at + k.len()].iter().zip(k).all(|(a, b)| lower(*a) == lower(*b)) {
            return true;
        }
    }
    false
}

/// `lain_lora_score`: +10 per keyword found in the prompt, +6 when the affinity is inside
/// `[aff_min, aff_max]`, +5 when `wired_sync >= wired_min`.
pub fn score(keywords: &str, aff_min: i32, aff_max: i32, wired_min: i32, prompt: &str, affinity: i32, wired_sync: i32) -> i32 {
    let mut s = 0;
    for kw in keywords.split(',') {
        let kw = kw.trim_matches(' ');
        if !kw.is_empty() && keyword_hit(prompt, kw) {
            s += 10;
        }
    }
    if aff_min <= affinity && affinity <= aff_max {
        s += 6;
    }
    if wired_sync >= wired_min {
        s += 5;
    }
    s
}

/// What the routing rule needs to know about one bank.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RouteBank {
    pub keywords: String,
    pub aff_min: i32,
    pub aff_max: i32,
    pub wired_min: i32,
    /// False for a bank that does not fit the model (or failed its CRC); AUTO skips it.
    pub eligible: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct Routed {
    pub index: usize,
    pub score: i32,
}

/// `lain_lora_route_turn` in AUTO mode, as a pure function: the highest-scoring eligible
/// bank, the lowest index on ties, and only if its score is positive. Trust and
/// playfulness do not enter the v1 score.
pub fn route(banks: &[RouteBank], prompt: &str, affinity: i32, wired_sync: i32) -> Option<Routed> {
    let mut best: Option<Routed> = None;
    for (index, b) in banks.iter().enumerate() {
        if !b.eligible {
            continue;
        }
        let s = score(&b.keywords, b.aff_min, b.aff_max, b.wired_min, prompt, affinity, wired_sync);
        if s > best.map(|r| r.score).unwrap_or(0) {
            best = Some(Routed { index, score: s });
        }
    }
    best
}

/// One entry of the training repo's `lora_registry.json`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BankMeta {
    #[serde(default)]
    pub slot: usize,
    pub id: String,
    #[serde(default)]
    pub filename: String,
    #[serde(default)]
    pub name: String,
    #[serde(default)]
    pub domain_tag: String,
    #[serde(default)]
    pub keywords: String,
    pub aff_min: i32,
    pub aff_max: i32,
    pub wired_min: i32,
    #[serde(default)]
    pub rank: usize,
    #[serde(default)]
    pub alpha: f32,
    #[serde(default)]
    pub targets: Vec<String>,
    #[serde(default)]
    pub weight_fmt: String,
    #[serde(default)]
    pub role: String,
}

impl BankMeta {
    pub fn route_bank(&self) -> RouteBank {
        RouteBank { keywords: self.keywords.clone(), aff_min: self.aff_min, aff_max: self.aff_max, wired_min: self.wired_min, eligible: true }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Registry {
    #[serde(default)]
    pub schema_version: u32,
    pub banks: Vec<BankMeta>,
}

impl Registry {
    /// Reads a `lora_registry.json` from a path the caller supplies; nothing is embedded.
    pub fn load(path: &Path) -> Result<Self> {
        serde_json::from_str(&std::fs::read_to_string(path).with_context(|| format!("reading {}", path.display()))?).with_context(|| format!("parsing {}", path.display()))
    }

    pub fn route_banks(&self) -> Vec<RouteBank> {
        self.banks.iter().map(BankMeta::route_bank).collect()
    }

    /// The bank the cartridge's AUTO mode would pick for this turn.
    pub fn route(&self, prompt: &str, affinity: i32, wired_sync: i32) -> Option<(&BankMeta, i32)> {
        route(&self.route_banks(), prompt, affinity, wired_sync).map(|r| (&self.banks[r.index], r.score))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn keyword_matching_follows_prompt_has() {
        assert!(keyword_hit("she is Wired again", "wire"));
        assert!(!keyword_hit("my heart", "art"));
        assert!(keyword_hit("my heart", "heart"));
        assert!(keyword_hit("PROTOCOL 7", "protocol"));
        assert!(!keyword_hit("", "x"));
        assert!(!keyword_hit("abc", ""));
    }

    #[test]
    fn scoring_and_routing() {
        // +10 per keyword, +6 bond gate, +5 wired gate
        assert_eq!(score("wired, navi ,knights", -100, 100, 45, "the wired and my navi", 0, 50), 31);
        assert_eq!(score("wired", 50, 100, 60, "nothing here", 0, 0), 0);
        let banks = vec![
            RouteBank { keywords: "tea".into(), aff_min: 101, aff_max: -101, wired_min: 101, eligible: true },
            RouteBank { keywords: "wired".into(), aff_min: -100, aff_max: 100, wired_min: 45, eligible: true },
            RouteBank { keywords: "wired".into(), aff_min: -100, aff_max: 100, wired_min: 45, eligible: true },
            RouteBank { keywords: "wired,navi".into(), aff_min: -100, aff_max: 100, wired_min: 0, eligible: false },
        ];
        // lowest index wins a tie; an ineligible bank is skipped; no positive score, no bank
        assert_eq!(route(&banks, "tell me about the wired", 0, 50), Some(Routed { index: 1, score: 21 }));
        assert_eq!(route(&banks[..1], "tell me about the wired", 0, 50), None);
        assert_eq!(route(&banks, "tea", 0, 0), Some(Routed { index: 0, score: 10 }));
    }

    #[test]
    fn crc_matches_the_ieee_check_value() {
        assert_eq!(crc32(b"123456789"), 0xCBF4_3926);
    }
}
