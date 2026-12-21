//! Opaque per-layer `LayerState`, O(1) Copy-on-Write `PagedKvLayer` with optional `F16`/`Q8_0`
//! KV compression, and single-pass online tiled FlashAttention (`attend_head`).
//!
//! `PagedKvLayer` stores K/V activations in fixed-size [`KV_PAGE_TOKENS`] pages wrapped in
//! `Arc<KvPage>`. Forking a [`crate::model::Session`] clones only the `Vec<Arc<KvPage>>`
//! handles (O(pages) atomic refcount increments, zero KV float copying); mutations copy only
//! the touched page via `Arc::make_mut`.
//!
//! [`RecurrentLayerState`] and [`LayerState::Hybrid`] provide the same O(1) CoW contract for
//! SSM / Gated DeltaNet / Mamba / RWKV / hybrid architectures without changing `Session`.

use crate::backend::ComputeBackend;
use crate::capabilities::ExecutionPolicy;
use crate::tensor::{f16_to_f32, f32_to_f16};
use serde::{Deserialize, Serialize};
use std::sync::{Arc, OnceLock};

/// Stack-buffered 4 KiB chunk writer for safe, zero-allocation serialization of KV/recurrent pages.
struct ChunkFeeder<'a, F: FnMut(&[u8])> {
    buf: [u8; 4096],
    used: usize,
    feed: &'a mut F,
}

impl<'a, F: FnMut(&[u8])> ChunkFeeder<'a, F> {
    #[inline]
    fn new(feed: &'a mut F) -> Self {
        Self {
            buf: [0u8; 4096],
            used: 0,
            feed,
        }
    }

    #[inline]
    fn flush(&mut self) {
        if self.used > 0 {
            (self.feed)(&self.buf[..self.used]);
            self.used = 0;
        }
    }

    #[inline]
    fn push_bytes(&mut self, mut bytes: &[u8]) {
        while !bytes.is_empty() {
            let space = self.buf.len() - self.used;
            if space == 0 {
                self.flush();
                continue;
            }
            let take = space.min(bytes.len());
            self.buf[self.used..self.used + take].copy_from_slice(&bytes[..take]);
            self.used += take;
            bytes = &bytes[take..];
        }
    }

    #[inline]
    fn push_u8(&mut self, b: u8) {
        if self.used == self.buf.len() {
            self.flush();
        }
        self.buf[self.used] = b;
        self.used += 1;
    }

    #[inline]
    fn push_u64(&mut self, v: u64) {
        self.push_bytes(&v.to_le_bytes());
    }

    #[inline]
    fn push_f32_slice(&mut self, mut xs: &[f32]) {
        while !xs.is_empty() {
            let space_elems = (self.buf.len() - self.used) / 4;
            if space_elems == 0 {
                self.flush();
                continue;
            }
            let take = space_elems.min(xs.len());
            let mut off = self.used;
            for &x in &xs[..take] {
                self.buf[off..off + 4].copy_from_slice(&x.to_bits().to_le_bytes());
                off += 4;
            }
            self.used = off;
            xs = &xs[take..];
        }
    }

    #[inline]
    fn push_u16_slice(&mut self, mut xs: &[u16]) {
        while !xs.is_empty() {
            let space_elems = (self.buf.len() - self.used) / 2;
            if space_elems == 0 {
                self.flush();
                continue;
            }
            let take = space_elems.min(xs.len());
            let mut off = self.used;
            for &x in &xs[..take] {
                self.buf[off..off + 2].copy_from_slice(&x.to_le_bytes());
                off += 2;
            }
            self.used = off;
            xs = &xs[take..];
        }
    }

    #[inline]
    fn push_i8_slice(&mut self, mut xs: &[i8]) {
        while !xs.is_empty() {
            let space = self.buf.len() - self.used;
            if space == 0 {
                self.flush();
                continue;
            }
            let take = space.min(xs.len());
            for (dst, &src) in self.buf[self.used..self.used + take].iter_mut().zip(&xs[..take]) {
                *dst = src as u8;
            }
            self.used += take;
            xs = &xs[take..];
        }
    }

    #[inline]
    fn finish(mut self) {
        self.flush();
    }
}

/// Number of token positions stored per copy-on-write KV page.
///
/// 32 tokens per page keeps every head's page L1-cache-resident (`32 * head_dim * 4 B`)
/// while cutting page-dispatch overhead in half vs 16-token pages and preserving fine CoW
/// fork granularity.
pub const KV_PAGE_TOKENS: usize = 32;

/// Storage precision for paged KV cache entries.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum KvDtype {
    /// Full IEEE-754 FP32 (default; required for `ParityStrict`).
    #[default]
    F32,
    /// IEEE-754 FP16 (2x KV RAM reduction for long contexts).
    F16,
    /// Per-token-head symmetric INT8 (`Q8_0`-style scale + `i8`; ~3.8x KV RAM reduction).
    Q8_0,
}

impl KvDtype {
    pub fn parse(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "f32" | "fp32" => Some(Self::F32),
            "f16" | "fp16" | "half" => Some(Self::F16),
            "q8" | "q8_0" | "int8" | "i8" => Some(Self::Q8_0),
            _ => None,
        }
    }

    /// Reads optional `TACHIBANA_KV_DTYPE` (`f32|f16|q8_0`), defaulting to [`KvDtype::F32`].
    pub fn from_env() -> Self {
        std::env::var("TACHIBANA_KV_DTYPE")
            .ok()
            .and_then(|v| Self::parse(&v))
            .unwrap_or(Self::F32)
    }

    pub const fn label(self) -> &'static str {
        match self {
            Self::F32 => "f32",
            Self::F16 => "f16",
            Self::Q8_0 => "q8_0",
        }
    }
}

/// Backing storage inside a [`KvPage`].
#[derive(Debug, Clone)]
pub enum KvPageStorage {
    F32 {
        k: Vec<Vec<f32>>,
        v: Vec<Vec<f32>>,
    },
    F16 {
        k: Vec<Vec<u16>>,
        v: Vec<Vec<u16>>,
    },
    Q8_0 {
        k: Vec<Vec<i8>>,
        k_scales: Vec<Vec<f32>>,
        v: Vec<Vec<i8>>,
        v_scales: Vec<Vec<f32>>,
    },
}

#[inline]
fn sanitize_q8_val(x: f32) -> f32 {
    if x.is_finite() {
        x
    } else if x.is_nan() {
        0.0
    } else if x.is_sign_positive() {
        f32::MAX * 0.5
    } else {
        -f32::MAX * 0.5
    }
}

#[inline]
fn quantize_q8_head(src: &[f32], q_dst: &mut Vec<i8>, scales_dst: &mut Vec<f32>) {
    let amax = src.iter().fold(0f32, |m, &x| m.max(sanitize_q8_val(x).abs()));
    let d = amax / 127.0;
    let inv = if d == 0.0 {
        0.0
    } else {
        let r = 1.0 / d;
        if r.is_finite() { r } else { 0.0 }
    };
    scales_dst.push(d);
    q_dst.extend(src.iter().map(|&x| (sanitize_q8_val(x) * inv).round().clamp(-127.0, 127.0) as i8));
}

#[inline]
fn decode_q8_slice(q_src: &[i8], d: f32, out: &mut [f32]) {
    if d.is_finite() {
        for (o, &q) in out.iter_mut().zip(q_src) {
            *o = (q as f32) * d;
        }
    } else {
        for (o, &q) in out.iter_mut().zip(q_src) {
            *o = if q == 0 {
                0.0
            } else if q > 0 {
                f32::MAX * 0.5
            } else {
                -f32::MAX * 0.5
            };
        }
    }
}

/// One fixed-capacity KV cache page holding up to [`KV_PAGE_TOKENS`] positions across all KV heads.
#[derive(Debug, Clone)]
pub struct KvPage {
    pub storage: KvPageStorage,
    pub len: usize,
}

impl KvPage {
    pub fn new(n_kv_heads: usize, head_dim: usize) -> Self {
        Self::new_with_dtype(n_kv_heads, head_dim, KvDtype::F32)
    }

    pub fn new_with_dtype(n_kv_heads: usize, head_dim: usize, dtype: KvDtype) -> Self {
        let cap = KV_PAGE_TOKENS * head_dim;
        let storage = match dtype {
            KvDtype::F32 => KvPageStorage::F32 {
                k: (0..n_kv_heads).map(|_| Vec::with_capacity(cap)).collect(),
                v: (0..n_kv_heads).map(|_| Vec::with_capacity(cap)).collect(),
            },
            KvDtype::F16 => KvPageStorage::F16 {
                k: (0..n_kv_heads).map(|_| Vec::with_capacity(cap)).collect(),
                v: (0..n_kv_heads).map(|_| Vec::with_capacity(cap)).collect(),
            },
            KvDtype::Q8_0 => KvPageStorage::Q8_0 {
                k: (0..n_kv_heads).map(|_| Vec::with_capacity(cap)).collect(),
                k_scales: (0..n_kv_heads).map(|_| Vec::with_capacity(KV_PAGE_TOKENS)).collect(),
                v: (0..n_kv_heads).map(|_| Vec::with_capacity(cap)).collect(),
                v_scales: (0..n_kv_heads).map(|_| Vec::with_capacity(KV_PAGE_TOKENS)).collect(),
            },
        };
        Self { storage, len: 0 }
    }

    pub fn resident_bytes(&self) -> usize {
        match &self.storage {
            KvPageStorage::F32 { k, v } => k.iter().chain(v.iter()).map(|h| h.capacity() * 4).sum(),
            KvPageStorage::F16 { k, v } => k.iter().chain(v.iter()).map(|h| h.capacity() * 2).sum(),
            KvPageStorage::Q8_0 { k, k_scales, v, v_scales } => {
                let q: usize = k.iter().chain(v.iter()).map(Vec::capacity).sum();
                let s: usize = k_scales.iter().chain(v_scales.iter()).map(|h| h.capacity() * 4).sum();
                q + s
            }
        }
    }

    #[inline]
    fn push_tok(&mut self, k_tok: &[f32], v_tok: &[f32], nkv: usize, hd: usize) {
        match &mut self.storage {
            KvPageStorage::F32 { k, v } => {
                for g in 0..nkv {
                    k[g].extend_from_slice(&k_tok[g * hd..(g + 1) * hd]);
                    v[g].extend_from_slice(&v_tok[g * hd..(g + 1) * hd]);
                }
            }
            KvPageStorage::F16 { k, v } => {
                for g in 0..nkv {
                    k[g].extend(k_tok[g * hd..(g + 1) * hd].iter().map(|&x| f32_to_f16(x)));
                    v[g].extend(v_tok[g * hd..(g + 1) * hd].iter().map(|&x| f32_to_f16(x)));
                }
            }
            KvPageStorage::Q8_0 { k, k_scales, v, v_scales } => {
                for g in 0..nkv {
                    quantize_q8_head(&k_tok[g * hd..(g + 1) * hd], &mut k[g], &mut k_scales[g]);
                    quantize_q8_head(&v_tok[g * hd..(g + 1) * hd], &mut v[g], &mut v_scales[g]);
                }
            }
        }
        self.len += 1;
    }

    #[inline]
    fn truncate_to(&mut self, rem: usize, hd: usize) {
        let keep_elems = rem * hd;
        match &mut self.storage {
            KvPageStorage::F32 { k, v } => {
                for h in k.iter_mut().chain(v.iter_mut()) {
                    h.truncate(keep_elems);
                }
            }
            KvPageStorage::F16 { k, v } => {
                for h in k.iter_mut().chain(v.iter_mut()) {
                    h.truncate(keep_elems);
                }
            }
            KvPageStorage::Q8_0 { k, k_scales, v, v_scales } => {
                for h in k.iter_mut().chain(v.iter_mut()) {
                    h.truncate(keep_elems);
                }
                for h in k_scales.iter_mut().chain(v_scales.iter_mut()) {
                    h.truncate(rem);
                }
            }
        }
        self.len = rem;
    }

    /// Reads one decoded `(k_row, v_row)` at local slot `local` for head `g`.
    #[inline]
    fn decode_kv_slot(&self, g: usize, local: usize, hd: usize, k_out: &mut [f32], v_out: &mut [f32]) {
        let lo = local * hd;
        let hi = lo + hd;
        match &self.storage {
            KvPageStorage::F32 { k, v } => {
                k_out.copy_from_slice(&k[g][lo..hi]);
                v_out.copy_from_slice(&v[g][lo..hi]);
            }
            KvPageStorage::F16 { k, v } => {
                for (o, &b) in k_out.iter_mut().zip(&k[g][lo..hi]) {
                    *o = f16_to_f32(b);
                }
                for (o, &b) in v_out.iter_mut().zip(&v[g][lo..hi]) {
                    *o = f16_to_f32(b);
                }
            }
            KvPageStorage::Q8_0 { k, k_scales, v, v_scales } => {
                decode_q8_slice(&k[g][lo..hi], k_scales[g][local], k_out);
                decode_q8_slice(&v[g][lo..hi], v_scales[g][local], v_out);
            }
        }
    }

    #[inline]
    fn k_scores_range(
        &self,
        kv_head: usize,
        lo: usize,
        take: usize,
        hd: usize,
        q_head: &[f32],
        out: &mut [f32],
        backend: &dyn ComputeBackend,
        policy: ExecutionPolicy,
    ) {
        match &self.storage {
            KvPageStorage::F32 { k, .. } => {
                let k_slice = &k[kv_head][lo * hd..(lo + take) * hd];
                backend.gemv(k_slice, take, hd, q_head, &mut out[..take], policy);
            }
            KvPageStorage::F16 { k, .. } => {
                let kh = &k[kv_head];
                for r in 0..take {
                    let row = &kh[(lo + r) * hd..(lo + r + 1) * hd];
                    let mut acc = 0.0f32;
                    for (&kb, &qv) in row.iter().zip(q_head) {
                        acc += f16_to_f32(kb) * qv;
                    }
                    out[r] = acc;
                }
            }
            KvPageStorage::Q8_0 { k, k_scales, .. } => {
                let kh = &k[kv_head];
                let ks = &k_scales[kv_head];
                for r in 0..take {
                    let row = &kh[(lo + r) * hd..(lo + r + 1) * hd];
                    let d = ks[lo + r];
                    let mut acc = 0.0f32;
                    for (&qb, &qv) in row.iter().zip(q_head) {
                        acc += (qb as f32) * qv;
                    }
                    out[r] = if acc == 0.0 { 0.0 } else { acc * d };
                }
            }
        }
    }

    #[inline]
    fn v_accum_range(
        &self,
        kv_head: usize,
        lo: usize,
        take: usize,
        hd: usize,
        weights: &[f32],
        y_head: &mut [f32],
        first: bool,
        backend: &dyn ComputeBackend,
        policy: ExecutionPolicy,
    ) {
        match &self.storage {
            KvPageStorage::F32 { v, .. } => {
                let v_slice = &v[kv_head][lo * hd..(lo + take) * hd];
                if first {
                    backend.gemv_t(v_slice, take, hd, &weights[..take], y_head, policy);
                } else {
                    backend.gemv_t_accum(v_slice, take, hd, &weights[..take], y_head, policy);
                }
            }
            KvPageStorage::F16 { v, .. } => {
                if first {
                    y_head[..hd].fill(0.0);
                }
                let vh = &v[kv_head];
                for r in 0..take {
                    let w = weights[r];
                    if w == 0.0 {
                        continue;
                    }
                    let row = &vh[(lo + r) * hd..(lo + r + 1) * hd];
                    for (o, &vb) in y_head[..hd].iter_mut().zip(row) {
                        *o += w * f16_to_f32(vb);
                    }
                }
            }
            KvPageStorage::Q8_0 { v, v_scales, .. } => {
                if first {
                    y_head[..hd].fill(0.0);
                }
                let vh = &v[kv_head];
                let vs = &v_scales[kv_head];
                for r in 0..take {
                    let w = weights[r] * vs[lo + r];
                    if w == 0.0 {
                        continue;
                    }
                    let row = &vh[(lo + r) * hd..(lo + r + 1) * hd];
                    for (o, &qb) in y_head[..hd].iter_mut().zip(row) {
                        *o += w * (qb as f32);
                    }
                }
            }
        }
    }
}

/// Paged, copy-on-write KV cache for a single attention layer.
pub struct PagedKvLayer {
    pub n_kv_heads: usize,
    pub head_dim: usize,
    dtype: KvDtype,
    pages: Vec<Arc<KvPage>>,
    len: usize,
    /// Lazily materialized contiguous diagnostic view for legacy `kv_cache()` callers when
    /// more than one page is populated (or quantized KV); untouched (0 bytes) during normal inference.
    diag_flat: OnceLock<Vec<(Vec<f32>, Vec<f32>)>>,
}

impl Clone for PagedKvLayer {
    /// O(pages) Copy-on-Write fork: shares every `Arc<KvPage>` with zero KV float copying.
    fn clone(&self) -> Self {
        Self {
            n_kv_heads: self.n_kv_heads,
            head_dim: self.head_dim,
            dtype: self.dtype,
            pages: self.pages.clone(),
            len: self.len,
            diag_flat: OnceLock::new(),
        }
    }
}

impl PagedKvLayer {
    pub fn new(n_kv_heads: usize, head_dim: usize) -> Self {
        Self::new_with_dtype(n_kv_heads, head_dim, KvDtype::F32)
    }

    pub fn new_with_dtype(n_kv_heads: usize, head_dim: usize, dtype: KvDtype) -> Self {
        Self {
            n_kv_heads,
            head_dim,
            dtype,
            pages: Vec::new(),
            len: 0,
            diag_flat: OnceLock::new(),
        }
    }

    #[inline]
    pub fn dtype(&self) -> KvDtype {
        self.dtype
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.len
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    #[inline]
    pub fn page_count(&self) -> usize {
        self.pages.len()
    }

    /// Number of pages currently shared with at least one other forked session.
    pub fn shared_page_count(&self) -> usize {
        self.pages.iter().filter(|p| Arc::strong_count(p) > 1).count()
    }

    /// Appends one token's `(K, V)` (`[n_kv_heads * head_dim]` each) using CoW on the tail page.
    pub fn push(&mut self, k_tok: &[f32], v_tok: &[f32]) {
        let hd = self.head_dim;
        let nkv = self.n_kv_heads;
        debug_assert_eq!(k_tok.len(), nkv * hd);
        debug_assert_eq!(v_tok.len(), nkv * hd);
        self.diag_flat = OnceLock::new();
        let need_new = self.pages.last().map_or(true, |p| p.len >= KV_PAGE_TOKENS);
        if need_new {
            self.pages.push(Arc::new(KvPage::new_with_dtype(nkv, hd, self.dtype)));
        }
        let page = Arc::make_mut(self.pages.last_mut().unwrap());
        page.push_tok(k_tok, v_tok, nkv, hd);
        self.len += 1;
    }

    /// Drops every position from `n` onward (O(1) for full pages, CoW only on partial tail).
    pub fn truncate(&mut self, n: usize) {
        if n >= self.len {
            return;
        }
        self.diag_flat = OnceLock::new();
        if n == 0 {
            self.pages.clear();
            self.len = 0;
            return;
        }
        let full_pages = n / KV_PAGE_TOKENS;
        let rem = n % KV_PAGE_TOKENS;
        let keep_pages = if rem == 0 { full_pages } else { full_pages + 1 };
        self.pages.truncate(keep_pages);
        if rem > 0 {
            let page = Arc::make_mut(self.pages.last_mut().unwrap());
            page.truncate_to(rem, self.head_dim);
        }
        self.len = n;
    }

    /// StreamingLLM window roll: keeps `[0..keep]`, drops `[keep..keep + drop]`, slides rest down.
    pub fn shift(&mut self, keep: usize, drop: usize) {
        if drop == 0 || keep >= self.len {
            return;
        }
        if keep.saturating_add(drop) >= self.len {
            self.truncate(keep.min(self.len));
            return;
        }
        self.diag_flat = OnceLock::new();
        let hd = self.head_dim;
        let nkv = self.n_kv_heads;
        let new_len = self.len - drop;
        let mut kept_k: Vec<Vec<f32>> = Vec::with_capacity(new_len);
        let mut kept_v: Vec<Vec<f32>> = Vec::with_capacity(new_len);
        let mut pos = 0usize;
        for page in &self.pages {
            for local in 0..page.len {
                if pos < keep || pos >= keep + drop {
                    let mut kt = vec![0f32; nkv * hd];
                    let mut vt = vec![0f32; nkv * hd];
                    for g in 0..nkv {
                        page.decode_kv_slot(g, local, hd, &mut kt[g * hd..(g + 1) * hd], &mut vt[g * hd..(g + 1) * hd]);
                    }
                    kept_k.push(kt);
                    kept_v.push(vt);
                }
                pos += 1;
            }
        }
        self.pages.clear();
        self.len = 0;
        for (kt, vt) in kept_k.iter().zip(&kept_v) {
            self.push(kt, vt);
        }
    }

    pub fn clear(&mut self) {
        self.pages.clear();
        self.len = 0;
        self.diag_flat = OnceLock::new();
    }

    /// Single-pass online tiled FlashAttention over paged KV cache (`O(1)` scratch RAM —
    /// zero `sc[seq_len]` allocation regardless of context length!).
    ///
    /// Computes `y_head = softmax(scale * (K[start..end] @ q_head)) @ V[start..end]`
    /// (with optional Gemma-style `softcap * tanh(s / softcap)`) in one streaming pass across
    /// pages using numerically stable online max/normalizer rescaling.
    #[allow(clippy::too_many_arguments)]
    pub fn attend_head(
        &self,
        kv_head: usize,
        start: usize,
        end: usize,
        q_head: &[f32],
        scale: f32,
        softcap: Option<f32>,
        y_head: &mut [f32],
        backend: &dyn ComputeBackend,
        policy: ExecutionPolicy,
    ) {
        let hd = self.head_dim;
        if start >= end {
            y_head[..hd].fill(0.0);
            return;
        }
        let mut tile_sc = [0.0f32; KV_PAGE_TOKENS];
        let mut p_idx = start / KV_PAGE_TOKENS;
        let mut pos = start;
        let mut m = f32::NEG_INFINITY;
        let mut l = 0.0f32;
        let mut first = true;

        while pos < end {
            let page = &self.pages[p_idx];
            let lo = pos - p_idx * KV_PAGE_TOKENS;
            let take = (page.len - lo).min(end - pos);
            let sc = &mut tile_sc[..take];

            page.k_scores_range(kv_head, lo, take, hd, q_head, sc, backend, policy);
            let mut m_tile = f32::NEG_INFINITY;
            if let Some(cap) = softcap {
                let inv_cap = 1.0 / cap;
                for v in sc.iter_mut() {
                    let s = cap * (*v * scale * inv_cap).tanh();
                    *v = s;
                    if s > m_tile {
                        m_tile = s;
                    }
                }
            } else {
                for v in sc.iter_mut() {
                    let s = *v * scale;
                    *v = s;
                    if s > m_tile {
                        m_tile = s;
                    }
                }
            }

            let m_new = m.max(m_tile);
            if !first {
                if m_new > m {
                    let alpha = (m - m_new).exp();
                    l *= alpha;
                    for yv in y_head[..hd].iter_mut() {
                        *yv *= alpha;
                    }
                }
            }
            for v in sc.iter_mut() {
                *v -= m_new;
            }
            backend.exp_inplace(sc);
            let mut tile_sum = 0.0f32;
            for &w in sc.iter() {
                tile_sum += w;
            }
            l += tile_sum;
            m = m_new;

            page.v_accum_range(kv_head, lo, take, hd, sc, y_head, first, backend, policy);
            first = false;
            pos += take;
            p_idx += 1;
        }

        if l > 0.0 && l.is_finite() {
            let inv_l = 1.0 / l;
            for yv in y_head[..hd].iter_mut() {
                *yv *= inv_l;
            }
        } else {
            y_head[..hd].fill(0.0);
        }
    }

    /// Computes `sc[0..(end - start)] = K[start..end, kv_head] * q_head` across pages.
    pub fn k_scores(
        &self,
        kv_head: usize,
        start: usize,
        end: usize,
        q_head: &[f32],
        sc: &mut [f32],
        backend: &dyn ComputeBackend,
        policy: ExecutionPolicy,
    ) {
        let hd = self.head_dim;
        let mut p_idx = start / KV_PAGE_TOKENS;
        let mut pos = start;
        let mut out_off = 0usize;
        while pos < end {
            let page = &self.pages[p_idx];
            let lo = pos - p_idx * KV_PAGE_TOKENS;
            let take = (page.len - lo).min(end - pos);
            page.k_scores_range(kv_head, lo, take, hd, q_head, &mut sc[out_off..out_off + take], backend, policy);
            pos += take;
            out_off += take;
            p_idx += 1;
        }
    }

    /// Computes `y_head[0..head_dim] = sum_{p in start..end} sc[p - start] * V[p, kv_head]` across pages.
    pub fn v_weighted_sum(
        &self,
        kv_head: usize,
        start: usize,
        end: usize,
        sc: &[f32],
        y_head: &mut [f32],
        backend: &dyn ComputeBackend,
        policy: ExecutionPolicy,
    ) {
        let hd = self.head_dim;
        if start >= end {
            y_head[..hd].fill(0.0);
            return;
        }
        let p_start = start / KV_PAGE_TOKENS;
        let p_end = (end - 1) / KV_PAGE_TOKENS;
        if policy == ExecutionPolicy::ParityStrict && p_start != p_end && self.dtype == KvDtype::F32 {
            // Avoid intermediate f32 rounding across KV page boundaries under ParityStrict.
            let mut acc_stack = [0f64; 256];
            let mut acc_heap = Vec::new();
            let acc: &mut [f64] = if hd <= acc_stack.len() {
                &mut acc_stack[..hd]
            } else {
                acc_heap.resize(hd, 0.0);
                &mut acc_heap[..hd]
            };
            let mut p_idx = p_start;
            let mut pos = start;
            let mut sc_off = 0usize;
            while pos < end {
                let page = &self.pages[p_idx];
                let lo = pos - p_idx * KV_PAGE_TOKENS;
                let take = (page.len - lo).min(end - pos);
                if let KvPageStorage::F32 { v, .. } = &page.storage {
                    let v_slice = &v[kv_head][lo * hd..(lo + take) * hd];
                    for r in 0..take {
                        let w = sc[sc_off + r] as f64;
                        if w != 0.0 {
                            let row = &v_slice[r * hd..(r + 1) * hd];
                            for c in 0..hd {
                                acc[c] += w * (row[c] as f64);
                            }
                        }
                    }
                }
                pos += take;
                sc_off += take;
                p_idx += 1;
            }
            for c in 0..hd {
                y_head[c] = acc[c] as f32;
            }
            return;
        }
        let mut p_idx = p_start;
        let mut pos = start;
        let mut sc_off = 0usize;
        let mut first = true;
        while pos < end {
            let page = &self.pages[p_idx];
            let lo = pos - p_idx * KV_PAGE_TOKENS;
            let take = (page.len - lo).min(end - pos);
            page.v_accum_range(kv_head, lo, take, hd, &sc[sc_off..sc_off + take], y_head, first, backend, policy);
            first = false;
            pos += take;
            sc_off += take;
            p_idx += 1;
        }
    }

    /// Contiguous diagnostic view `(&K, &V)` for `kv_head`. Zero-copy for 0–1 FP32 pages; lazily
    /// cached on demand for multi-page or quantized caches.
    pub fn kv_slice(&self, kv_head: usize) -> (&[f32], &[f32]) {
        if self.pages.is_empty() {
            return (&[], &[]);
        }
        if self.pages.len() == 1 {
            if let KvPageStorage::F32 { k, v } = &self.pages[0].storage {
                return (&k[kv_head], &v[kv_head]);
            }
        }
        let flat = self.diag_flat.get_or_init(|| {
            let hd = self.head_dim;
            let mut heads = Vec::with_capacity(self.n_kv_heads);
            for g in 0..self.n_kv_heads {
                let mut k = Vec::with_capacity(self.len * hd);
                let mut v = Vec::with_capacity(self.len * hd);
                let mut kt = vec![0f32; hd];
                let mut vt = vec![0f32; hd];
                for page in &self.pages {
                    match &page.storage {
                        KvPageStorage::F32 { k: pk, v: pv } => {
                            k.extend_from_slice(&pk[g]);
                            v.extend_from_slice(&pv[g]);
                        }
                        _ => {
                            for local in 0..page.len {
                                page.decode_kv_slot(g, local, hd, &mut kt, &mut vt);
                                k.extend_from_slice(&kt);
                                v.extend_from_slice(&vt);
                            }
                        }
                    }
                }
                heads.push((k, v));
            }
            heads
        });
        (&flat[kv_head].0, &flat[kv_head].1)
    }

    /// Returns `true` if the legacy contiguous `diag_flat` buffer has been materialized.
    #[inline]
    pub fn is_diag_flat_initialized(&self) -> bool {
        self.diag_flat.get().is_some()
    }

    /// Lightweight `(Arc::as_ptr, active_len)` identities for every resident `Arc<KvPage>`.
    ///
    /// Comparing snapshots takes O(pages) time and verifies without touching `diag_flat`
    /// that no shared page was replaced, appended to, or truncated.
    pub fn kv_page_identity(&self) -> Vec<(usize, usize)> {
        self.pages
            .iter()
            .map(|p| (Arc::as_ptr(p) as usize, p.len))
            .collect()
    }

    /// Streams raw little-endian bytes of all resident KV pages in 4 KiB stack-buffered chunks
    /// directly from `Arc<KvPage>` storage WITHOUT ever touching `diag_flat`.
    pub fn visit_raw_pages(&self, mut feed: impl FnMut(&[u8])) {
        let mut w = ChunkFeeder::new(&mut feed);
        w.push_u64(self.n_kv_heads as u64);
        w.push_u64(self.head_dim as u64);
        w.push_u64(self.len as u64);
        let dtype_label = self.dtype.label().as_bytes();
        w.push_u64(dtype_label.len() as u64);
        w.push_bytes(dtype_label);
        w.push_u64(self.pages.len() as u64);

        for page in &self.pages {
            w.push_u64(page.len as u64);
            let active = page.len * self.head_dim;
            match &page.storage {
                KvPageStorage::F32 { k, v } => {
                    w.push_u8(0);
                    for g in 0..self.n_kv_heads {
                        let ks = &k[g][..active.min(k[g].len())];
                        w.push_u64(ks.len() as u64);
                        w.push_f32_slice(ks);
                        let vs = &v[g][..active.min(v[g].len())];
                        w.push_u64(vs.len() as u64);
                        w.push_f32_slice(vs);
                    }
                }
                KvPageStorage::F16 { k, v } => {
                    w.push_u8(1);
                    for g in 0..self.n_kv_heads {
                        let ks = &k[g][..active.min(k[g].len())];
                        w.push_u64(ks.len() as u64);
                        w.push_u16_slice(ks);
                        let vs = &v[g][..active.min(v[g].len())];
                        w.push_u64(vs.len() as u64);
                        w.push_u16_slice(vs);
                    }
                }
                KvPageStorage::Q8_0 { k, k_scales, v, v_scales } => {
                    w.push_u8(2);
                    for g in 0..self.n_kv_heads {
                        let ks = &k[g][..active.min(k[g].len())];
                        w.push_u64(ks.len() as u64);
                        w.push_i8_slice(ks);
                        let ksc = &k_scales[g][..page.len.min(k_scales[g].len())];
                        w.push_u64(ksc.len() as u64);
                        w.push_f32_slice(ksc);
                        let vs = &v[g][..active.min(v[g].len())];
                        w.push_u64(vs.len() as u64);
                        w.push_i8_slice(vs);
                        let vsc = &v_scales[g][..page.len.min(v_scales[g].len())];
                        w.push_u64(vsc.len() as u64);
                        w.push_f32_slice(vsc);
                    }
                }
            }
        }
        w.finish();
    }

    /// Total page capacity bytes referenced by this layer (counting shared pages).
    pub fn resident_bytes(&self) -> usize {
        self.pages.iter().map(|p| p.resident_bytes()).sum()
    }

    /// Bytes owned exclusively by this layer (`Arc::strong_count == 1`).
    pub fn unique_bytes(&self) -> usize {
        self.pages.iter().filter(|p| Arc::strong_count(p) == 1).map(|p| p.resident_bytes()).sum()
    }
}

/// Copy-on-write recurrent / state-space state for Gated DeltaNet, Mamba, RWKV, and hybrid layers.
#[derive(Debug, Clone, Default)]
pub struct RecurrentLayerState {
    pub conv_state: Arc<Vec<f32>>,
    pub ssm_state: Arc<Vec<f32>>,
    pub step: usize,
}

impl RecurrentLayerState {
    pub fn new(conv_elems: usize, ssm_elems: usize) -> Self {
        Self {
            conv_state: Arc::new(vec![0f32; conv_elems]),
            ssm_state: Arc::new(vec![0f32; ssm_elems]),
            step: 0,
        }
    }

    pub fn clear(&mut self) {
        Arc::make_mut(&mut self.conv_state).fill(0.0);
        Arc::make_mut(&mut self.ssm_state).fill(0.0);
        self.step = 0;
    }

    pub fn resident_bytes(&self) -> usize {
        (self.conv_state.capacity() + self.ssm_state.capacity()) * 4
    }

    pub fn unique_bytes(&self) -> usize {
        let c = if Arc::strong_count(&self.conv_state) == 1 { self.conv_state.capacity() * 4 } else { 0 };
        let s = if Arc::strong_count(&self.ssm_state) == 1 { self.ssm_state.capacity() * 4 } else { 0 };
        c + s
    }

    /// Lightweight identity `(conv_ptr, conv_len, ssm_ptr, ssm_len, step)` for O(1) CoW checks.
    pub fn state_identity(&self) -> (usize, usize, usize, usize, usize) {
        (
            Arc::as_ptr(&self.conv_state) as usize,
            self.conv_state.len(),
            Arc::as_ptr(&self.ssm_state) as usize,
            self.ssm_state.len(),
            self.step,
        )
    }

    /// Streams raw little-endian bytes of recurrent buffers in 4 KiB stack-buffered chunks.
    pub fn visit_raw_bytes(&self, mut feed: impl FnMut(&[u8])) {
        let mut w = ChunkFeeder::new(&mut feed);
        w.push_u64(self.step as u64);
        w.push_u64(self.conv_state.len() as u64);
        w.push_f32_slice(&self.conv_state);
        w.push_u64(self.ssm_state.len() as u64);
        w.push_f32_slice(&self.ssm_state);
        w.finish();
    }
}

/// Opaque per-layer mutable state owned by a session, supporting O(1) CoW fork across
/// Transformer KV layers, recurrent SSM/DeltaNet layers, and hybrid blocks.
#[derive(Clone)]
pub enum LayerState {
    Kv(PagedKvLayer),
    Recurrent(RecurrentLayerState),
    Hybrid { kv: PagedKvLayer, recurrent: RecurrentLayerState },
}

impl LayerState {
    pub fn kv(n_kv_heads: usize, head_dim: usize) -> Self {
        LayerState::Kv(PagedKvLayer::new(n_kv_heads, head_dim))
    }

    pub fn kv_with_dtype(n_kv_heads: usize, head_dim: usize, dtype: KvDtype) -> Self {
        LayerState::Kv(PagedKvLayer::new_with_dtype(n_kv_heads, head_dim, dtype))
    }

    pub fn recurrent(conv_elems: usize, ssm_elems: usize) -> Self {
        LayerState::Recurrent(RecurrentLayerState::new(conv_elems, ssm_elems))
    }

    #[inline]
    pub fn as_kv(&self) -> Option<&PagedKvLayer> {
        match self {
            LayerState::Kv(kv) | LayerState::Hybrid { kv, .. } => Some(kv),
            LayerState::Recurrent(_) => None,
        }
    }

    #[inline]
    pub fn as_kv_mut(&mut self) -> Option<&mut PagedKvLayer> {
        match self {
            LayerState::Kv(kv) | LayerState::Hybrid { kv, .. } => Some(kv),
            LayerState::Recurrent(_) => None,
        }
    }

    #[inline]
    pub fn as_recurrent(&self) -> Option<&RecurrentLayerState> {
        match self {
            LayerState::Recurrent(r) | LayerState::Hybrid { recurrent: r, .. } => Some(r),
            LayerState::Kv(_) => None,
        }
    }

    #[inline]
    pub fn as_recurrent_mut(&mut self) -> Option<&mut RecurrentLayerState> {
        match self {
            LayerState::Recurrent(r) | LayerState::Hybrid { recurrent: r, .. } => Some(r),
            LayerState::Kv(_) => None,
        }
    }

    /// Truncates cached state to `n` positions.
    ///
    /// Note: recurrent/SSM state compresses history into fixed-size buffers without per-token
    /// snapshots, so `truncate(0)` clears recurrent state while partial `truncate(n > 0)` leaves
    /// recurrent state unchanged.
    pub fn truncate(&mut self, n: usize) {
        match self {
            LayerState::Kv(kv) => kv.truncate(n),
            LayerState::Recurrent(r) => {
                if n == 0 {
                    r.clear();
                }
            }
            LayerState::Hybrid { kv, recurrent } => {
                kv.truncate(n);
                if n == 0 {
                    recurrent.clear();
                }
            }
        }
    }

    /// StreamingLLM window roll (`[0..keep]` + `[keep + drop..]`).
    ///
    /// Note: recurrent/SSM state cannot selectively excise an interior span without prefix replay,
    /// so `shift` is a no-op on `Recurrent` (and shifts only the KV portion of `Hybrid`).
    pub fn shift(&mut self, keep: usize, drop: usize) {
        match self {
            LayerState::Kv(kv) => kv.shift(keep, drop),
            LayerState::Recurrent(_) => {}
            LayerState::Hybrid { kv, .. } => kv.shift(keep, drop),
        }
    }

    pub fn clear(&mut self) {
        match self {
            LayerState::Kv(kv) => kv.clear(),
            LayerState::Recurrent(r) => r.clear(),
            LayerState::Hybrid { kv, recurrent } => {
                kv.clear();
                recurrent.clear();
            }
        }
    }

    pub fn resident_bytes(&self) -> usize {
        match self {
            LayerState::Kv(kv) => kv.resident_bytes(),
            LayerState::Recurrent(r) => r.resident_bytes(),
            LayerState::Hybrid { kv, recurrent } => kv.resident_bytes() + recurrent.resident_bytes(),
        }
    }

    pub fn unique_bytes(&self) -> usize {
        match self {
            LayerState::Kv(kv) => kv.unique_bytes(),
            LayerState::Recurrent(r) => r.unique_bytes(),
            LayerState::Hybrid { kv, recurrent } => kv.unique_bytes() + recurrent.unique_bytes(),
        }
    }

    pub fn page_counts(&self) -> (usize, usize) {
        match self {
            LayerState::Kv(kv) | LayerState::Hybrid { kv, .. } => (kv.page_count(), kv.shared_page_count()),
            LayerState::Recurrent(_) => (0, 0),
        }
    }

    /// Streams raw layer state bytes in 4 KiB chunks directly from paged/recurrent storage
    /// without ever materializing `PagedKvLayer::diag_flat`.
    pub fn visit_raw_pages(&self, mut feed: impl FnMut(&[u8])) {
        match self {
            LayerState::Kv(kv) => {
                feed(&[0u8]);
                kv.visit_raw_pages(feed);
            }
            LayerState::Recurrent(rec) => {
                feed(&[1u8]);
                rec.visit_raw_bytes(feed);
            }
            LayerState::Hybrid { kv, recurrent } => {
                feed(&[2u8]);
                kv.visit_raw_pages(&mut feed);
                recurrent.visit_raw_bytes(feed);
            }
        }
    }

    /// Lightweight `(Arc::as_ptr, active_len)` KV page identities (empty for pure recurrent layers).
    pub fn kv_page_identity(&self) -> Vec<(usize, usize)> {
        match self {
            LayerState::Kv(kv) | LayerState::Hybrid { kv, .. } => kv.kv_page_identity(),
            LayerState::Recurrent(_) => Vec::new(),
        }
    }

    /// Returns `true` if this layer has materialized the legacy contiguous `diag_flat` buffer.
    pub fn is_diag_flat_initialized(&self) -> bool {
        self.as_kv().is_some_and(PagedKvLayer::is_diag_flat_initialized)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::backend::CpuBackend;

    #[test]
    fn paged_kv_cow_fork_shares_prefix_pages_and_isolates_mutations() {
        let mut parent = PagedKvLayer::new(2, 4);
        let n_init = KV_PAGE_TOKENS + 4;
        for t in 0..n_init {
            let k: Vec<f32> = (0..8).map(|i| (t * 10 + i) as f32).collect();
            let v: Vec<f32> = (0..8).map(|i| -((t * 10 + i) as f32)).collect();
            parent.push(&k, &v);
        }
        assert_eq!(parent.page_count(), 2);
        assert_eq!(parent.shared_page_count(), 0);

        let mut child = parent.clone();
        assert_eq!(parent.shared_page_count(), 2);
        assert_eq!(child.shared_page_count(), 2);
        assert_eq!(child.unique_bytes(), 0);

        // Appending to child clones ONLY page 1 (tail); page 0 stays shared!
        child.push(&[99.0; 8], &[-99.0; 8]);
        assert_eq!(child.len(), n_init + 1);
        assert_eq!(parent.len(), n_init);
        assert_eq!(child.shared_page_count(), 1);
        assert_eq!(parent.shared_page_count(), 1);
        assert!(child.unique_bytes() > 0);
        assert_eq!(parent.kv_slice(0).0.len(), n_init * 4);
        assert_eq!(child.kv_slice(0).0.len(), (n_init + 1) * 4);
        assert_eq!(child.kv_slice(0).0[n_init * 4], 99.0);
    }

    #[test]
    fn paged_kv_truncate_and_shift_preserve_exact_entries() {
        let mut kv = PagedKvLayer::new(1, 2);
        let n_total = 2 * KV_PAGE_TOKENS + 3;
        for t in 0..n_total {
            kv.push(&[t as f32, (t as f32) * 0.5], &[-(t as f32), 1.0]);
        }
        assert_eq!(kv.page_count(), 3);
        let trunc_to = KV_PAGE_TOKENS + 4;
        kv.truncate(trunc_to);
        assert_eq!(kv.len(), trunc_to);
        assert_eq!(kv.page_count(), 2);
        assert_eq!(kv.kv_slice(0).0[(trunc_to - 1) * 2], (trunc_to - 1) as f32);

        // Shift: keep 2 sinks (0, 1), drop 5 (2..7)
        kv.shift(2, 5);
        assert_eq!(kv.len(), trunc_to - 5);
        let (k, _) = kv.kv_slice(0);
        assert_eq!(k[0], 0.0);
        assert_eq!(k[2], 1.0);
        assert_eq!(k[4], 7.0);
        assert_eq!(k[(trunc_to - 6) * 2], (trunc_to - 1) as f32);
    }

    #[test]
    fn online_flash_attention_matches_two_pass_and_quantized_kv_saves_ram() {
        let backend = CpuBackend::native();
        let (nkv, hd, seq_len) = (2usize, 32usize, 100usize);
        let mut kv_f32 = PagedKvLayer::new_with_dtype(nkv, hd, KvDtype::F32);
        let mut kv_f16 = PagedKvLayer::new_with_dtype(nkv, hd, KvDtype::F16);
        let mut kv_q8 = PagedKvLayer::new_with_dtype(nkv, hd, KvDtype::Q8_0);

        for t in 0..seq_len {
            let k: Vec<f32> = (0..nkv * hd).map(|i| (((t * 31 + i * 17) as f32) * 0.03).sin()).collect();
            let v: Vec<f32> = (0..nkv * hd).map(|i| (((t * 19 + i * 13) as f32) * 0.05).cos()).collect();
            kv_f32.push(&k, &v);
            kv_f16.push(&k, &v);
            kv_q8.push(&k, &v);
        }

        // Verify memory savings
        assert_eq!(kv_f16.resident_bytes() * 2, kv_f32.resident_bytes());
        assert!(kv_q8.resident_bytes() * 3 < kv_f32.resident_bytes());

        let q: Vec<f32> = (0..hd).map(|i| (i as f32 * 0.11).sin()).collect();
        let scale = 1.0 / (hd as f32).sqrt();

        for softcap in [None, Some(30.0f32)] {
            // Reference two-pass attention
            let mut sc = vec![0f32; seq_len - 7];
            kv_f32.k_scores(1, 7, seq_len, &q, &mut sc, &backend, ExecutionPolicy::ParityStrict);
            for s in &mut sc {
                *s *= scale;
                if let Some(cap) = softcap {
                    *s = cap * (*s / cap).tanh();
                }
            }
            backend.softmax_inplace(&mut sc);
            let mut y_ref = vec![0f32; hd];
            kv_f32.v_weighted_sum(1, 7, seq_len, &sc, &mut y_ref, &backend, ExecutionPolicy::ParityStrict);

            // Online single-pass FlashAttention on F32, F16, and Q8_0
            let mut y_flash = vec![0f32; hd];
            kv_f32.attend_head(1, 7, seq_len, &q, scale, softcap, &mut y_flash, &backend, ExecutionPolicy::Fast);
            let d_f32 = y_flash.iter().zip(&y_ref).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
            assert!(d_f32 < 1e-5, "FlashAttention F32 drift={d_f32} (softcap={softcap:?})");

            let mut y_f16 = vec![0f32; hd];
            kv_f16.attend_head(1, 7, seq_len, &q, scale, softcap, &mut y_f16, &backend, ExecutionPolicy::Fast);
            let d_f16 = y_f16.iter().zip(&y_ref).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
            assert!(d_f16 < 5e-3, "FlashAttention F16 drift={d_f16}");

            let mut y_q8 = vec![0f32; hd];
            kv_q8.attend_head(1, 7, seq_len, &q, scale, softcap, &mut y_q8, &backend, ExecutionPolicy::Fast);
            let d_q8 = y_q8.iter().zip(&y_ref).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
            assert!(d_q8 < 2e-2, "FlashAttention Q8_0 drift={d_q8}");
        }
    }

    #[test]
    fn q8_0_kv_page_handles_inf_and_nan_without_producing_nan() {
        let mut kv = PagedKvLayer::new_with_dtype(1, 4, KvDtype::Q8_0);
        kv.push(&[f32::INFINITY, 0.0, -f32::INFINITY, 1.0], &[f32::NEG_INFINITY, 0.0, f32::NAN, 2.0]);
        let (k, v) = kv.kv_slice(0);
        assert!(k.iter().all(|x| !x.is_nan()), "Q8_0 K produced NaN: {k:?}");
        assert!(v.iter().all(|x| !x.is_nan()), "Q8_0 V produced NaN: {v:?}");
        assert!(k[0] > 0.0 && k[2] < 0.0 && k[1] == 0.0);
        assert!(v[0] < 0.0 && v[1] == 0.0 && v[2] == 0.0);

        // Even if a pre-built Q8_0 page contains an infinite scale, decode_kv_slot avoids 0 * inf = NaN.
        let mut page = KvPage::new_with_dtype(1, 2, KvDtype::Q8_0);
        if let KvPageStorage::Q8_0 { k, k_scales, v, v_scales } = &mut page.storage {
            k[0].extend_from_slice(&[0, 10]);
            k_scales[0].push(f32::INFINITY);
            v[0].extend_from_slice(&[-5, 0]);
            v_scales[0].push(f32::INFINITY);
        }
        page.len = 1;
        let (mut ko, mut vo) = ([0f32; 2], [0f32; 2]);
        page.decode_kv_slot(0, 0, 2, &mut ko, &mut vo);
        assert!(ko.iter().chain(vo.iter()).all(|x| !x.is_nan()));
        assert_eq!(ko[0], 0.0);
        assert_eq!(vo[1], 0.0);
    }

    #[test]
    fn attend_head_zeros_output_when_normalizer_is_zero_or_non_finite() {
        let backend = CpuBackend::portable_simd();
        let mut kv = PagedKvLayer::new_with_dtype(1, 2, KvDtype::F32);
        kv.push(&[f32::NEG_INFINITY, 0.0], &[3.0, 4.0]);
        let q = [1.0, 0.0];
        let mut y = [99.0f32; 2];
        kv.attend_head(0, 0, 1, &q, 1.0, None, &mut y, &backend, ExecutionPolicy::Fast);
        assert_eq!(y, [0.0, 0.0]);
    }

    #[test]
    fn paged_kv_shift_exact_keep_plus_drop_truncates_and_recurrent_truncate_zero_clears() {
        let mut kv = PagedKvLayer::new(1, 2);
        for t in 0..6usize {
            kv.push(&[t as f32, 0.0], &[t as f32, 1.0]);
        }
        kv.shift(2, 4); // keep + drop == len -> truncates to keep=2
        assert_eq!(kv.len(), 2);
        let (k, _) = kv.kv_slice(0);
        assert_eq!(k, &[0.0, 0.0, 1.0, 0.0]);

        kv.shift(1, 99); // keep + drop > len -> truncates to keep=1
        assert_eq!(kv.len(), 1);
        assert_eq!(kv.kv_slice(0).0, &[0.0, 0.0]);

        let mut rec = LayerState::recurrent(4, 4);
        if let Some(r) = rec.as_recurrent_mut() {
            Arc::make_mut(&mut r.conv_state).fill(2.5);
            Arc::make_mut(&mut r.ssm_state).fill(-1.5);
            r.step = 7;
        }
        rec.truncate(3); // partial truncate leaves recurrent state unchanged without panicking
        assert_eq!(rec.as_recurrent().unwrap().step, 7);
        rec.truncate(0); // truncate(0) clears recurrent buffers & step
        let r = rec.as_recurrent().unwrap();
        assert_eq!(r.step, 0);
        assert!(r.conv_state.iter().all(|&x| x == 0.0));
        assert!(r.ssm_state.iter().all(|&x| x == 0.0));
    }

    #[test]
    fn visit_raw_pages_and_identity_never_initialize_diag_flat() {
        for dtype in [KvDtype::F32, KvDtype::F16, KvDtype::Q8_0] {
            let mut parent = PagedKvLayer::new_with_dtype(2, 4, dtype);
            let n_init = KV_PAGE_TOKENS + 9;
            for t in 0..n_init {
                let k: Vec<f32> = (0..8).map(|i| (t * 7 + i) as f32 * 0.25).collect();
                let v: Vec<f32> = (0..8).map(|i| -((t * 5 + i) as f32 * 0.5)).collect();
                parent.push(&k, &v);
            }
            assert_eq!(parent.page_count(), 2);
            assert!(!parent.is_diag_flat_initialized());

            let parent_id = parent.kv_page_identity();
            assert_eq!(parent_id.len(), 2);
            assert_eq!(parent_id[0].1, KV_PAGE_TOKENS);
            assert_eq!(parent_id[1].1, 9);

            let mut bytes_a = Vec::new();
            parent.visit_raw_pages(|chunk| bytes_a.extend_from_slice(chunk));
            assert!(!bytes_a.is_empty());
            assert!(!parent.is_diag_flat_initialized(), "visit_raw_pages must never touch diag_flat ({dtype:?})");

            let mut child = parent.clone();
            assert_eq!(child.kv_page_identity(), parent_id);
            child.push(&[42.0; 8], &[-42.0; 8]);

            // Page 0 stays shared (same ptr + len); tail page 1 forked to a new Arc address.
            let child_id = child.kv_page_identity();
            assert_eq!(child_id[0], parent_id[0]);
            assert_ne!(child_id[1].0, parent_id[1].0);
            assert_eq!(child_id[1].1, 10);
            assert_eq!(parent.kv_page_identity(), parent_id);

            let mut bytes_b = Vec::new();
            child.visit_raw_pages(|chunk| bytes_b.extend_from_slice(chunk));
            assert_ne!(bytes_a, bytes_b);
            assert!(!parent.is_diag_flat_initialized());
            assert!(!child.is_diag_flat_initialized());
        }

        // LayerState::Hybrid delegates both KV and recurrent bytes without touching diag_flat.
        let mut kv = PagedKvLayer::new(1, 4);
        for t in 0..(KV_PAGE_TOKENS + 2) {
            kv.push(&[t as f32; 4], &[-(t as f32); 4]);
        }
        let hybrid = LayerState::Hybrid {
            kv,
            recurrent: RecurrentLayerState::new(3, 5),
        };
        let mut h_bytes = Vec::new();
        hybrid.visit_raw_pages(|c| h_bytes.extend_from_slice(c));
        assert!(!h_bytes.is_empty());
        assert!(!hybrid.is_diag_flat_initialized());
        assert_eq!(hybrid.kv_page_identity().len(), 2);
    }
}
