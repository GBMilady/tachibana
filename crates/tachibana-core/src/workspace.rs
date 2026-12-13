//! Reusable zero-allocation per-session scratchpad buffers for single-token `step()`
//! and chunked GEMM `prefill()`.

use crate::config::ModelConfig;

/// Reusable scratch buffers for single-token stepping (`Session::step`).
///
/// Allocated once when a session is created (and resized lazily only if context exceeds
/// the initial reservation), eliminating per-token heap churn on the decode hot path.
#[derive(Debug, Clone, Default)]
pub struct Workspace {
    pub x: Vec<f32>,
    pub x0: Vec<f32>,
    pub h: Vec<f32>,
    pub attn_out: Vec<f32>,
    pub ffn_out: Vec<f32>,
    pub q: Vec<f32>,
    pub k: Vec<f32>,
    pub v: Vec<f32>,
    pub v0: Vec<f32>,
    pub y: Vec<f32>,
    pub sc: Vec<f32>,
    pub cos: Vec<f32>,
    pub sin: Vec<f32>,
    pub ffn_a: Vec<f32>,
    pub ffn_b: Vec<f32>,
    pub anchor_h: Vec<f32>,
    pub anchor_out: Vec<f32>,
    pub moe_raw: Vec<f32>,
    pub moe_sel: Vec<f32>,
    pub moe_probs: Vec<f32>,
    pub moe_exp_out: Vec<f32>,
    pub act_q: Vec<f32>,
    pub act_q2: Vec<f32>,
    pub scale_buf: Vec<f32>,
    pub emb_low: Vec<f32>,
    pub enc: Vec<Vec<f32>>,
    /// Lazily allocated chunked prefill staging buffers (empty until `prefill` runs).
    pub chunk: ChunkWorkspace,
}

/// Scratch buffers used during chunked GEMM prefill (`Session::prefill` under `ExecutionPolicy::Fast`).
#[derive(Debug, Clone, Default)]
pub struct ChunkWorkspace {
    pub x: Vec<f32>,
    pub x0: Vec<f32>,
    pub h: Vec<f32>,
    pub hq: Vec<f32>,
    pub q: Vec<f32>,
    pub k: Vec<f32>,
    pub v: Vec<f32>,
    pub v0: Vec<f32>,
    pub y: Vec<f32>,
    pub attn_out: Vec<f32>,
    pub ffn_a: Vec<f32>,
    pub ffn_b: Vec<f32>,
    pub ffn_out: Vec<f32>,
    pub anchor_h: Vec<f32>,
    pub anchor_out: Vec<f32>,
    pub moe_raw: Vec<f32>,
    pub scale_buf: Vec<f32>,
    pub enc: Vec<Vec<f32>>,
}

impl Workspace {
    /// Pre-allocates single-token scratch buffers sized for `cfg`.
    pub fn for_config(cfg: &ModelConfig, cap: usize) -> Self {
        let d = cfg.dim;
        let kvd = cfg.kv_dim();
        let rope_half = cfg.rope_dim() / 2;
        let max_hidden = cfg.hidden_dim.max(cfg.moe_hidden_dim).max(cfg.shared_hidden_dim);
        let emb_d = if cfg.emb_factor_dim > 0 { cfg.emb_factor_dim } else { d };
        let n_skips = cfg.n_unet_skips();
        let enc = (0..n_skips).map(|_| vec![0f32; d]).collect();

        Self {
            x: vec![0f32; d],
            x0: vec![0f32; d],
            h: vec![0f32; d],
            attn_out: vec![0f32; d],
            ffn_out: vec![0f32; d],
            q: vec![0f32; d],
            k: vec![0f32; kvd],
            v: vec![0f32; kvd],
            v0: if cfg.value_residual { vec![0f32; kvd] } else { Vec::new() },
            y: vec![0f32; d],
            sc: Vec::with_capacity(cap.min(cfg.seq_len)),
            cos: vec![0f32; rope_half],
            sin: vec![0f32; rope_half],
            ffn_a: vec![0f32; max_hidden],
            ffn_b: if cfg.ffn_type == "swiglu" { vec![0f32; max_hidden] } else { Vec::new() },
            anchor_h: vec![0f32; cfg.shared_hidden_dim],
            anchor_out: if cfg.shared_hidden_dim > 0 { vec![0f32; d] } else { Vec::new() },
            moe_raw: vec![0f32; cfg.n_experts],
            moe_sel: vec![0f32; cfg.n_experts],
            moe_probs: vec![0f32; cfg.n_experts],
            moe_exp_out: if cfg.is_moe() { vec![0f32; d] } else { Vec::new() },
            act_q: Vec::with_capacity(max_hidden.max(d)),
            act_q2: Vec::with_capacity(max_hidden.max(d)),
            scale_buf: Vec::with_capacity(max_hidden.max(d)),
            emb_low: if cfg.emb_factor_dim > 0 { vec![0f32; emb_d] } else { Vec::new() },
            enc,
            chunk: ChunkWorkspace::default(),
        }
    }

    /// Ensures chunk buffers can hold `chunk_len` tokens simultaneously.
    pub fn ensure_chunk(&mut self, cfg: &ModelConfig, chunk_len: usize) {
        let d = cfg.dim;
        let kvd = cfg.kv_dim();
        let max_hidden = cfg.hidden_dim.max(cfg.moe_hidden_dim).max(cfg.shared_hidden_dim);
        let n_skips = cfg.n_unet_skips();
        let c = &mut self.chunk;
        let resize = |v: &mut Vec<f32>, need: usize| {
            if v.len() < need {
                v.resize(need, 0.0);
            }
        };
        resize(&mut c.x, chunk_len * d);
        resize(&mut c.x0, chunk_len * d);
        resize(&mut c.h, chunk_len * d);
        resize(&mut c.hq, chunk_len * max_hidden.max(d));
        resize(&mut c.q, chunk_len * d);
        resize(&mut c.k, chunk_len * kvd);
        resize(&mut c.v, chunk_len * kvd);
        if cfg.value_residual {
            resize(&mut c.v0, chunk_len * kvd);
        }
        resize(&mut c.y, chunk_len * d);
        resize(&mut c.attn_out, chunk_len * d);
        resize(&mut c.ffn_a, chunk_len * max_hidden);
        if cfg.ffn_type == "swiglu" {
            resize(&mut c.ffn_b, chunk_len * max_hidden);
        }
        resize(&mut c.ffn_out, chunk_len * d);
        if cfg.shared_hidden_dim > 0 {
            resize(&mut c.anchor_h, chunk_len * cfg.shared_hidden_dim);
            resize(&mut c.anchor_out, chunk_len * d);
        }
        if cfg.is_moe() {
            resize(&mut c.moe_raw, chunk_len * cfg.n_experts);
        }
        resize(&mut c.scale_buf, chunk_len * max_hidden.max(d));
        if c.enc.len() < n_skips {
            c.enc.resize_with(n_skips, Vec::new);
        }
        for e in &mut c.enc[..n_skips] {
            resize(e, chunk_len * d);
        }
    }

    /// Approximate heap bytes currently reserved by this workspace (reported to the memory governor).
    pub fn resident_bytes(&self) -> usize {
        let single = (self.x.capacity()
            + self.x0.capacity()
            + self.h.capacity()
            + self.attn_out.capacity()
            + self.ffn_out.capacity()
            + self.q.capacity()
            + self.k.capacity()
            + self.v.capacity()
            + self.v0.capacity()
            + self.y.capacity()
            + self.sc.capacity()
            + self.cos.capacity()
            + self.sin.capacity()
            + self.ffn_a.capacity()
            + self.ffn_b.capacity()
            + self.anchor_h.capacity()
            + self.anchor_out.capacity()
            + self.moe_raw.capacity()
            + self.moe_sel.capacity()
            + self.moe_probs.capacity()
            + self.moe_exp_out.capacity()
            + self.act_q.capacity()
            + self.act_q2.capacity()
            + self.scale_buf.capacity()
            + self.emb_low.capacity()
            + self.enc.iter().map(Vec::capacity).sum::<usize>())
            * 4;
        let c = &self.chunk;
        let chunk = (c.x.capacity()
            + c.x0.capacity()
            + c.h.capacity()
            + c.hq.capacity()
            + c.q.capacity()
            + c.k.capacity()
            + c.v.capacity()
            + c.v0.capacity()
            + c.y.capacity()
            + c.attn_out.capacity()
            + c.ffn_a.capacity()
            + c.ffn_b.capacity()
            + c.ffn_out.capacity()
            + c.anchor_h.capacity()
            + c.anchor_out.capacity()
            + c.moe_raw.capacity()
            + c.scale_buf.capacity()
            + c.enc.iter().map(Vec::capacity).sum::<usize>())
            * 4;
        single + chunk
    }
}
