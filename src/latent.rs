//! Latent space explorer (wave 3, I3): capture activations over a corpus and make the
//! geometry inspectable.
//!
//! * [`capture`]: run documents through a model with a probe and stream the chosen sites to
//!   an on-disk store (`<site>.f32`, `index.jsonl`, `meta.json`), with streamed statistics.
//! * [`stats`]: norms, norm growth along the residual stream, participation ratio, top
//!   eigenvalue share, anisotropy, dead dimensions, the same by token class.
//! * [`project`]: PCA from the stored covariance (cyclic Jacobi, no dependency).
//! * [`neighbors`]: nearest neighbours in embedding space and in a stored residual space.
//! * [`direction`]: arithmetic on directions (`a - b + c`), with neighbours, logit lens and
//!   a steer-vector file.
//!
//! Inputs are token IDs; text is tokenized by the caller. A store is never held in memory:
//! readers stream it in chunks or seek to single rows. Nothing is written without an
//! explicit output directory. `docs/latent.md` describes the formats.

pub mod bookmarks;
pub mod capture;
pub mod direction;
pub mod neighbors;
pub mod project;
pub mod stats;

use crate::model::{AnySite, ExtSite, Ffn, Mixer, Model, QuantPlan, Site};
use crate::trace::site;
use anyhow::{anyhow, bail, Context, Result};
use serde::{Deserialize, Serialize};
use std::fs::File;
use std::io::{BufRead, BufReader, Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};

pub const STORE_SCHEMA: &str = "lain-eval/latent-store/v1";
pub const STEER_VECTOR_SCHEMA: &str = "lain-eval/steer-vector/v1";

/// A document as token IDs.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Doc {
    pub id: String,
    pub tokens: Vec<u32>,
}

impl Doc {
    pub fn new(id: impl Into<String>, tokens: Vec<u32>) -> Self {
        Self { id: id.into(), tokens }
    }
}

// ---- site names --------------------------------------------------------------------------

/// The site strings shared by the interpretability packages: the engine's
/// `AnySite::label` and `AnySite::parse` through `trace::site` (an attention pattern
/// prints as `attn.L.H`; `attn_pattern.L.H` is read too). `probe_sites` lists the grammar.
pub use crate::trace::site::{parse_site, site_name};

/// [`parse_site`] with the error a caller should see.
pub fn resolve(name: &str) -> Result<AnySite> {
    site::resolve(name).map_err(anyhow::Error::msg)
}

/// Width of a site that has the same width at every position and is visited at every
/// position; `Err` for the others (`attn.L.H` grows with the position, `expert_hidden.L.E`
/// and `expert_gained.L.E` exist only where the router picked the expert, `router_topk.L`
/// depends on the live k, `lora_delta.L.T` needs an adapter), which cannot be rows of a
/// store.
pub fn site_dim(model: &Model, site: impl Into<AnySite>) -> Result<usize> {
    let site = match site.into() {
        AnySite::Base(s) => s,
        AnySite::Ext(s) => return ext_site_dim(model, s),
    };
    let cfg = &model.cfg;
    let layer_ok = |l: usize| if l < cfg.n_layers { Ok(()) } else { Err(anyhow!("site {}: the model has {} layers", site_name(site), cfg.n_layers)) };
    match site {
        Site::Embed | Site::FinalNorm => Ok(cfg.dim),
        Site::Logits => Ok(cfg.vocab_size),
        Site::ResidPre(l) | Site::AttnOut(l) | Site::FfnOut(l) | Site::ResidPost(l) => layer_ok(l).map(|_| cfg.dim),
        Site::ResidMid(l) => {
            layer_ok(l)?;
            if cfg.parallel_attn_ffn {
                bail!("site {}: parallel attention + FFN blocks have no mid-stream", site_name(site));
            }
            Ok(cfg.dim)
        }
        Site::Router(l) => {
            layer_ok(l)?;
            if !cfg.is_moe() {
                bail!("site {}: not a MoE model", site_name(site));
            }
            Ok(cfg.n_experts)
        }
        Site::FfnHidden(l) | Site::AnchorHidden(l) => {
            layer_ok(l)?;
            model.hidden_width(site).ok_or_else(|| anyhow!("site {}: this model has no such hidden layer", site_name(site)))
        }
        Site::ExpertHidden(..) | Site::AttnPattern(..) | Site::RouterTopK(..) => {
            bail!("site {}: not present with a fixed width at every position, so it cannot be stored", site_name(site))
        }
    }
}

/// `site_dim` for an extended site. `head_out.L.H`, `ffn_gained.L`, `expert_gates.L` and
/// `sparse_mask.L` have one width and are visited at every position of a model that has
/// them (asked of `ExtSite::all`); `expert_gained.L.E` and `lora_delta.L.T` cannot be rows
/// of a store, and the error says why.
fn ext_site_dim(model: &Model, s: ExtSite) -> Result<usize> {
    let cfg = &model.cfg;
    let name = site_name(s);
    match s {
        ExtSite::ExpertGained(..) => bail!("site {name}: not present with a fixed width at every position (it exists only where the router picked the expert), so it cannot be stored"),
        ExtSite::LoraDelta(..) => bail!("site {}, so it cannot be stored", site::absent(model, s.into()).unwrap_or_else(|| format!("{name} needs a LoRA adapter"))),
        ExtSite::HeadOut(..) | ExtSite::FfnGained(_) | ExtSite::SparseMask(_) | ExtSite::ExpertGates(_) => {}
    }
    if let Some(why) = site::absent(model, s.into()) {
        bail!("site {why}");
    }
    let hidden = |l: usize| model.hidden_width(Site::FfnHidden(l)).ok_or_else(|| anyhow!("site {name}: this model has no such hidden layer"));
    match s {
        ExtSite::HeadOut(..) => Ok(cfg.head_dim()),
        ExtSite::ExpertGates(_) => Ok(cfg.n_experts),
        ExtSite::FfnGained(l) => hidden(l),
        ExtSite::SparseMask(l) => {
            // one entry per hidden block of the main FFN
            let block = match &model.layers[l].mixer {
                Mixer::Dense(Ffn::Relu2(r)) if r.block > 0 => r.block,
                _ => bail!("site {name}: this layer's FFN has no hidden blocks"),
            };
            Ok(hidden(l)? / block)
        }
        ExtSite::ExpertGained(..) | ExtSite::LoraDelta(..) => unreachable!("refused above"),
    }
}

/// Sites whose vector lives in the residual stream, so `Model::unembed` reads it as logits.
pub fn is_stream_site(site: impl Into<AnySite>) -> bool {
    matches!(site.into(), AnySite::Base(Site::Embed | Site::ResidPre(_) | Site::ResidMid(_) | Site::ResidPost(_)))
}

// ---- token classes -----------------------------------------------------------------------

/// Token classes by ID, following the fixed LNKT layout (32 canonical specials, 256 bytes,
/// then merges). No tokenizer is needed.
pub const TOKEN_CLASSES: [&str; 5] = ["control", "card", "action", "byte", "merged"];

/// Index into [`TOKEN_CLASSES`]: turn delimiters and reserved slots (0..=5, 25..=31), the
/// memory card fields (`[U:` `|B:` `|M:` `]` `|E:`: 6..=9, 23), Lain's action tags
/// (10..=22, 24), raw bytes (32..288), merged pieces (288..).
pub fn token_class(token: u32) -> usize {
    match token {
        0..=5 | 25..=31 => 0,
        6..=9 | 23 => 1,
        10..=22 | 24 => 2,
        32..=287 => 3,
        _ => 4,
    }
}

// ---- seeded selection --------------------------------------------------------------------

/// A 64-bit mix of a seed and two indices (splitmix64 finalizer). Selection by smallest
/// key is a uniform sample without replacement that does not depend on visiting order.
pub fn mix_key(seed: u64, a: u64, b: u64) -> u64 {
    let mut z = seed ^ a.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ b.wrapping_mul(0xC2B2_AE3D_27D4_EB4F).rotate_left(31);
    z = z.wrapping_add(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// The `n` items of `0..total` with the smallest seeded keys, in ascending order.
pub fn seeded_sample(total: usize, n: usize, seed: u64) -> Vec<usize> {
    if n >= total {
        return (0..total).collect();
    }
    let mut keyed: Vec<(u64, usize)> = (0..total).map(|i| (mix_key(seed, i as u64, 0), i)).collect();
    keyed.select_nth_unstable(n);
    let mut out: Vec<usize> = keyed[..n].iter().map(|&(_, i)| i).collect();
    out.sort_unstable();
    out
}

// ---- byte estimates ----------------------------------------------------------------------

/// What a capture needs, for the memory governor.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct ByteEstimate {
    /// Rows the position rule selects.
    pub rows: u64,
    /// Bytes written under the output directory.
    pub disk_bytes: u64,
    /// Peak resident bytes of the run (sessions, buffered rows, covariance accumulators),
    /// not counting the model itself.
    pub ram_bytes: u64,
}

// ---- the store ---------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SiteMeta {
    pub site: String,
    pub dim: usize,
    /// File name of the row data inside the store directory.
    pub file: String,
    pub rows: usize,
    /// File name of the `dim x dim` f64 covariance, when it was accumulated.
    pub covariance: Option<String>,
    pub stats: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct StoreMeta {
    pub schema: String,
    pub tool: String,
    pub model_id: String,
    pub model_sha256: Option<String>,
    pub quant: QuantPlan,
    pub quant_label: String,
    /// True only for FP32: a QAT capture can differ from the reference by rounding flips.
    pub exact: bool,
    pub top_k: Option<usize>,
    pub dim: usize,
    pub vocab_size: usize,
    pub rows: usize,
    pub docs: usize,
    pub sites: Vec<SiteMeta>,
    pub spec: capture::CaptureSpec,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct IndexRow {
    /// Document index (line number in `docs.jsonl`).
    pub doc: u32,
    pub pos: u32,
    pub token: u32,
    pub row: u32,
}

/// Streamed statistics of one site, as written next to its rows.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SiteStats {
    pub site: String,
    pub dim: usize,
    pub rows: usize,
    pub mean: Vec<f64>,
    /// Per-dimension sample variance (n - 1).
    pub variance: Vec<f64>,
    pub norm_mean: f64,
    pub norm_min: f64,
    pub norm_max: f64,
    /// Histogram of row norms over half-octave bins: `edges[i] <= norm < edges[i + 1]`.
    pub norm_hist: Histogram,
    pub classes: Vec<ClassStats>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ClassStats {
    pub class: String,
    pub rows: usize,
    pub norm_mean: f64,
    /// Mean vector of the class (empty when it has no rows).
    pub mean: Vec<f64>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Histogram {
    pub edges: Vec<f64>,
    pub counts: Vec<u64>,
}

impl Histogram {
    /// `bins` equal bins over `[lo, hi]`.
    pub fn linear(lo: f64, hi: f64, bins: usize) -> Self {
        let hi = if hi > lo { hi } else { lo + 1.0 };
        Self { edges: (0..=bins).map(|i| lo + (hi - lo) * i as f64 / bins as f64).collect(), counts: vec![0; bins] }
    }
    pub fn add(&mut self, v: f64) {
        let n = self.counts.len();
        if n == 0 || !v.is_finite() {
            return;
        }
        // the last edge is inclusive; values outside clamp to the end bins
        let i = match self.edges.binary_search_by(|e| e.partial_cmp(&v).unwrap()) {
            Ok(i) => i,
            Err(i) => i.saturating_sub(1),
        };
        self.counts[i.min(n - 1)] += 1;
    }
}

/// A capture store on disk. Opening it reads `meta.json` only.
#[derive(Debug, Clone)]
pub struct Store {
    pub dir: PathBuf,
    pub meta: StoreMeta,
}

impl Store {
    pub fn open(dir: &Path) -> Result<Self> {
        let p = dir.join("meta.json");
        let meta: StoreMeta = serde_json::from_str(&std::fs::read_to_string(&p).with_context(|| format!("reading {}", p.display()))?).with_context(|| format!("parsing {}", p.display()))?;
        if meta.schema != STORE_SCHEMA {
            bail!("{}: schema {:?}, expected {STORE_SCHEMA:?}", p.display(), meta.schema);
        }
        Ok(Self { dir: dir.to_path_buf(), meta })
    }

    pub fn site(&self, name: &str) -> Result<&SiteMeta> {
        let canon = site_name(resolve(name)?);
        self.meta.sites.iter().find(|s| s.site == canon).ok_or_else(|| anyhow!("the store has no site {canon:?} (it has: {})", self.meta.sites.iter().map(|s| s.site.as_str()).collect::<Vec<_>>().join(", ")))
    }

    /// A streaming reader over one site's rows.
    pub fn rows(&self, name: &str) -> Result<RowReader> {
        let s = self.site(name)?;
        let path = self.dir.join(&s.file);
        let f = File::open(&path).with_context(|| format!("opening {}", path.display()))?;
        let len = f.metadata()?.len();
        if len != (s.rows * s.dim * 4) as u64 {
            bail!("{}: {} bytes, expected {} rows x {} x 4", path.display(), len, s.rows, s.dim);
        }
        Ok(RowReader { f: BufReader::with_capacity(1 << 20, f), dim: s.dim, rows: s.rows, next: 0, bytes: Vec::new() })
    }

    /// One row, by seeking.
    pub fn row(&self, name: &str, row: usize) -> Result<Vec<f32>> {
        let mut r = self.rows(name)?;
        r.seek(row)?;
        let mut out = vec![0f32; r.dim];
        if r.read_into(&mut out)? != 1 {
            bail!("row {row} is past the end of the store ({} rows)", r.rows);
        }
        Ok(out)
    }

    pub fn stats(&self, name: &str) -> Result<SiteStats> {
        let s = self.site(name)?;
        let p = self.dir.join(&s.stats);
        serde_json::from_str(&std::fs::read_to_string(&p).with_context(|| format!("reading {}", p.display()))?).with_context(|| format!("parsing {}", p.display()))
    }

    /// The `dim x dim` sample covariance (row-major), when the capture accumulated it.
    pub fn covariance(&self, name: &str) -> Result<Vec<f64>> {
        let s = self.site(name)?;
        let file = s.covariance.as_ref().ok_or_else(|| anyhow!("site {} was captured without a covariance (dim {} above the limit, or switched off)", s.site, s.dim))?;
        let p = self.dir.join(file);
        let bytes = std::fs::read(&p).with_context(|| format!("reading {}", p.display()))?;
        if bytes.len() != s.dim * s.dim * 8 {
            bail!("{}: {} bytes, expected {}", p.display(), bytes.len(), s.dim * s.dim * 8);
        }
        Ok(bytes.chunks_exact(8).map(|b| f64::from_le_bytes(b.try_into().unwrap())).collect())
    }

    /// The row index: 12 bytes per row in memory.
    pub fn index(&self) -> Result<Vec<IndexRow>> {
        let p = self.dir.join("index.jsonl");
        let f = BufReader::new(File::open(&p).with_context(|| format!("opening {}", p.display()))?);
        let mut out = Vec::with_capacity(self.meta.rows);
        for (n, line) in f.lines().enumerate() {
            let line = line?;
            if line.is_empty() {
                continue;
            }
            out.push(serde_json::from_str::<IndexRow>(&line).with_context(|| format!("{}:{}", p.display(), n + 1))?);
        }
        if out.len() != self.meta.rows {
            bail!("{}: {} rows, meta.json says {}", p.display(), out.len(), self.meta.rows);
        }
        Ok(out)
    }

    /// Document IDs by document index.
    pub fn doc_ids(&self) -> Result<Vec<String>> {
        let p = self.dir.join("docs.jsonl");
        let f = BufReader::new(File::open(&p).with_context(|| format!("opening {}", p.display()))?);
        f.lines().map(|l| Ok(serde_json::from_str::<String>(&l?)?)).collect()
    }
}

/// Sequential reader over the rows of one site (1 MiB buffer; never the whole file).
pub struct RowReader {
    f: BufReader<File>,
    pub dim: usize,
    pub rows: usize,
    next: usize,
    bytes: Vec<u8>,
}

impl RowReader {
    /// Index of the row the next read returns.
    pub fn position(&self) -> usize {
        self.next
    }

    pub fn seek(&mut self, row: usize) -> Result<()> {
        self.f.seek(SeekFrom::Start((row * self.dim * 4) as u64))?;
        self.next = row;
        Ok(())
    }

    /// Fills `out` (a multiple of `dim` long) with as many whole rows as remain; returns
    /// the number of rows read (0 at the end).
    pub fn read_into(&mut self, out: &mut [f32]) -> Result<usize> {
        let want = (out.len() / self.dim).min(self.rows.saturating_sub(self.next));
        if want == 0 {
            return Ok(0);
        }
        self.bytes.resize(want * self.dim * 4, 0);
        self.f.read_exact(&mut self.bytes)?;
        for (o, b) in out.iter_mut().zip(self.bytes.chunks_exact(4)) {
            *o = f32::from_le_bytes([b[0], b[1], b[2], b[3]]);
        }
        self.next += want;
        Ok(want)
    }
}

/// SHA-256 of a file, as hex (for `model_sha256` in a store or a steer-vector file).
pub fn sha256_file(path: &Path) -> Result<String> {
    crate::hash::sha256_file(path).with_context(|| format!("opening {}", path.display()))
}

/// Writes `bytes` to `path` through a temporary file and a rename.
pub(crate) fn write_atomic(path: &Path, bytes: &[u8]) -> Result<()> {
    let tmp = path.with_extension(format!("{}.tmp", path.extension().map(|e| e.to_string_lossy().into_owned()).unwrap_or_default()));
    std::fs::write(&tmp, bytes).with_context(|| format!("writing {}", tmp.display()))?;
    std::fs::rename(&tmp, path).with_context(|| format!("renaming to {}", path.display()))
}

pub(crate) fn dot64(a: &[f32], b: &[f32]) -> f64 {
    a.iter().zip(b).map(|(x, y)| *x as f64 * *y as f64).sum()
}

pub(crate) fn norm64(a: &[f32]) -> f64 {
    dot64(a, a).sqrt()
}

/// A steering vector on disk, shared with the neuron steerer.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SteerVector {
    pub schema: String,
    pub model_sha256: Option<String>,
    pub site: String,
    pub dim: usize,
    pub vector: Vec<f32>,
    pub norm: f64,
    pub source: serde_json::Value,
}

impl SteerVector {
    pub fn new(model_sha256: Option<String>, site: &str, vector: Vec<f32>, source: serde_json::Value) -> Self {
        let norm = norm64(&vector);
        Self { schema: STEER_VECTOR_SCHEMA.into(), model_sha256, site: site.into(), dim: vector.len(), vector, norm, source }
    }
    pub fn save(&self, path: &Path) -> Result<()> {
        write_atomic(path, serde_json::to_string_pretty(self)?.as_bytes())
    }
    pub fn load(path: &Path) -> Result<Self> {
        let v: SteerVector = serde_json::from_str(&std::fs::read_to_string(path).with_context(|| format!("reading {}", path.display()))?)?;
        if v.schema != STEER_VECTOR_SCHEMA {
            bail!("{}: schema {:?}, expected {STEER_VECTOR_SCHEMA:?}", path.display(), v.schema);
        }
        if v.vector.len() != v.dim {
            bail!("{}: vector has {} values, dim says {}", path.display(), v.vector.len(), v.dim);
        }
        Ok(v)
    }
}
