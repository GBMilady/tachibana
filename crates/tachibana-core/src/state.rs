//! Opaque per-layer `LayerState` and O(1) Copy-on-Write `PagedKvLayer`.
//!
//! `PagedKvLayer` stores K/V activations in fixed-size [`KV_PAGE_TOKENS`] pages wrapped in
//! `Arc<KvPage>`. Forking a [`crate::model::Session`] clones only the `Vec<Arc<KvPage>>`
//! handles (O(pages) atomic refcount increments, zero KV float copying); mutations copy only
//! the touched page via `Arc::make_mut`.
//!
//! [`RecurrentLayerState`] and [`LayerState::Hybrid`] provide the same O(1) CoW contract for
//! future SSM / Mamba / RWKV / hybrid architectures without changing `Session`.

use crate::backend::ComputeBackend;
use crate::capabilities::ExecutionPolicy;
use std::sync::{Arc, OnceLock};

/// Number of token positions stored per copy-on-write KV page.
pub const KV_PAGE_TOKENS: usize = 16;

/// One fixed-capacity KV cache page holding up to [`KV_PAGE_TOKENS`] positions across all KV heads.
#[derive(Debug, Clone)]
pub struct KvPage {
    pub k: Vec<Vec<f32>>,
    pub v: Vec<Vec<f32>>,
    pub len: usize,
}

impl KvPage {
    pub fn new(n_kv_heads: usize, head_dim: usize) -> Self {
        let cap = KV_PAGE_TOKENS * head_dim;
        Self {
            k: (0..n_kv_heads).map(|_| Vec::with_capacity(cap)).collect(),
            v: (0..n_kv_heads).map(|_| Vec::with_capacity(cap)).collect(),
            len: 0,
        }
    }

    pub fn resident_bytes(&self) -> usize {
        self.k.iter().chain(self.v.iter()).map(|h| h.capacity() * 4).sum()
    }
}

/// Paged, copy-on-write KV cache for a single attention layer.
pub struct PagedKvLayer {
    pub n_kv_heads: usize,
    pub head_dim: usize,
    pages: Vec<Arc<KvPage>>,
    len: usize,
    /// Lazily materialized contiguous diagnostic view for legacy `kv_cache()` callers when
    /// more than one page is populated; untouched (0 bytes) during normal inference.
    diag_flat: OnceLock<Vec<(Vec<f32>, Vec<f32>)>>,
}

impl Clone for PagedKvLayer {
    /// O(pages) Copy-on-Write fork: shares every `Arc<KvPage>` with zero KV float copying.
    fn clone(&self) -> Self {
        Self {
            n_kv_heads: self.n_kv_heads,
            head_dim: self.head_dim,
            pages: self.pages.clone(),
            len: self.len,
            diag_flat: OnceLock::new(),
        }
    }
}

impl PagedKvLayer {
    pub fn new(n_kv_heads: usize, head_dim: usize) -> Self {
        Self {
            n_kv_heads,
            head_dim,
            pages: Vec::new(),
            len: 0,
            diag_flat: OnceLock::new(),
        }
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
            self.pages.push(Arc::new(KvPage::new(nkv, hd)));
        }
        let page = Arc::make_mut(self.pages.last_mut().unwrap());
        for g in 0..nkv {
            page.k[g].extend_from_slice(&k_tok[g * hd..(g + 1) * hd]);
            page.v[g].extend_from_slice(&v_tok[g * hd..(g + 1) * hd]);
        }
        page.len += 1;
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
            let keep_elems = rem * self.head_dim;
            for h in page.k.iter_mut().chain(page.v.iter_mut()) {
                h.truncate(keep_elems);
            }
            page.len = rem;
        }
        self.len = n;
    }

    /// StreamingLLM window roll: keeps `[0..keep]`, drops `[keep..keep + drop]`, slides rest down.
    pub fn shift(&mut self, keep: usize, drop: usize) {
        if drop == 0 || keep + drop >= self.len {
            return;
        }
        self.diag_flat = OnceLock::new();
        let hd = self.head_dim;
        let nkv = self.n_kv_heads;
        let new_len = self.len - drop;
        let mut flat_k: Vec<Vec<f32>> = (0..nkv).map(|_| Vec::with_capacity(new_len * hd)).collect();
        let mut flat_v: Vec<Vec<f32>> = (0..nkv).map(|_| Vec::with_capacity(new_len * hd)).collect();
        let mut pos = 0usize;
        for page in &self.pages {
            for local in 0..page.len {
                if pos < keep || pos >= keep + drop {
                    for g in 0..nkv {
                        flat_k[g].extend_from_slice(&page.k[g][local * hd..(local + 1) * hd]);
                        flat_v[g].extend_from_slice(&page.v[g][local * hd..(local + 1) * hd]);
                    }
                }
                pos += 1;
            }
        }
        self.pages.clear();
        let n_pages = new_len.div_ceil(KV_PAGE_TOKENS);
        for p in 0..n_pages {
            let lo = p * KV_PAGE_TOKENS;
            let hi = (lo + KV_PAGE_TOKENS).min(new_len);
            let mut page = KvPage::new(nkv, hd);
            for g in 0..nkv {
                page.k[g].extend_from_slice(&flat_k[g][lo * hd..hi * hd]);
                page.v[g].extend_from_slice(&flat_v[g][lo * hd..hi * hd]);
            }
            page.len = hi - lo;
            self.pages.push(Arc::new(page));
        }
        self.len = new_len;
    }

    pub fn clear(&mut self) {
        self.pages.clear();
        self.len = 0;
        self.diag_flat = OnceLock::new();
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
            let k_slice = &page.k[kv_head][lo * hd..(lo + take) * hd];
            backend.gemv(k_slice, take, hd, q_head, &mut sc[out_off..out_off + take], policy);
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
        if policy == ExecutionPolicy::ParityStrict && p_start != p_end {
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
                let v_slice = &page.v[kv_head][lo * hd..(lo + take) * hd];
                for r in 0..take {
                    let w = sc[sc_off + r] as f64;
                    if w != 0.0 {
                        let row = &v_slice[r * hd..(r + 1) * hd];
                        for c in 0..hd {
                            acc[c] += w * (row[c] as f64);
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
            let v_slice = &page.v[kv_head][lo * hd..(lo + take) * hd];
            if first {
                backend.gemv_t(v_slice, take, hd, &sc[sc_off..sc_off + take], y_head, policy);
                first = false;
            } else {
                backend.gemv_t_accum(v_slice, take, hd, &sc[sc_off..sc_off + take], y_head, policy);
            }
            pos += take;
            sc_off += take;
            p_idx += 1;
        }
    }

    /// Contiguous diagnostic view `(&K, &V)` for `kv_head`. Zero-copy for 0–1 pages; lazily
    /// cached on demand for multi-page caches.
    pub fn kv_slice(&self, kv_head: usize) -> (&[f32], &[f32]) {
        if self.pages.is_empty() {
            return (&[], &[]);
        }
        if self.pages.len() == 1 {
            return (&self.pages[0].k[kv_head], &self.pages[0].v[kv_head]);
        }
        let flat = self.diag_flat.get_or_init(|| {
            let hd = self.head_dim;
            let mut heads = Vec::with_capacity(self.n_kv_heads);
            for g in 0..self.n_kv_heads {
                let mut k = Vec::with_capacity(self.len * hd);
                let mut v = Vec::with_capacity(self.len * hd);
                for page in &self.pages {
                    k.extend_from_slice(&page.k[g]);
                    v.extend_from_slice(&page.v[g]);
                }
                heads.push((k, v));
            }
            heads
        });
        (&flat[kv_head].0, &flat[kv_head].1)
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

/// Copy-on-write recurrent / state-space state for Mamba, RWKV, and hybrid layers.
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
}

/// Opaque per-layer mutable state owned by a session, supporting O(1) CoW fork across
/// Transformer KV layers, recurrent SSM/RWKV layers, and hybrid blocks.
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

    pub fn truncate(&mut self, n: usize) {
        match self {
            LayerState::Kv(kv) => kv.truncate(n),
            LayerState::Recurrent(_) => {}
            LayerState::Hybrid { kv, .. } => kv.truncate(n),
        }
    }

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
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn paged_kv_cow_fork_shares_prefix_pages_and_isolates_mutations() {
        let mut parent = PagedKvLayer::new(2, 4);
        // Push 20 tokens -> 2 pages (16 + 4)
        for t in 0..20usize {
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
        assert_eq!(child.len(), 21);
        assert_eq!(parent.len(), 20);
        assert_eq!(child.shared_page_count(), 1);
        assert_eq!(parent.shared_page_count(), 1);
        assert!(child.unique_bytes() > 0);
        assert_eq!(parent.kv_slice(0).0.len(), 20 * 4);
        assert_eq!(child.kv_slice(0).0.len(), 21 * 4);
        assert_eq!(child.kv_slice(0).0[20 * 4], 99.0);
    }

    #[test]
    fn paged_kv_truncate_and_shift_preserve_exact_entries() {
        let mut kv = PagedKvLayer::new(1, 2);
        for t in 0..35usize {
            kv.push(&[t as f32, (t as f32) * 0.5], &[-(t as f32), 1.0]);
        }
        assert_eq!(kv.page_count(), 3);
        kv.truncate(20);
        assert_eq!(kv.len(), 20);
        assert_eq!(kv.page_count(), 2);
        assert_eq!(kv.kv_slice(0).0[19 * 2], 19.0);

        // Shift: keep 2 sinks (0, 1), drop 5 (2..7) -> remaining [0, 1, 7..20] (15 tokens)
        kv.shift(2, 5);
        assert_eq!(kv.len(), 15);
        let (k, _) = kv.kv_slice(0);
        assert_eq!(k[0], 0.0);
        assert_eq!(k[2], 1.0);
        assert_eq!(k[4], 7.0);
        assert_eq!(k[14 * 2], 19.0);
    }
}
