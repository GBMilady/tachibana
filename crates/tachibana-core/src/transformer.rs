//! `StandardTransformerArch`: configurable pure-Rust Transformer engine supporting
//! HuggingFace SafeTensors (`F32`/`F16`/`BF16`/`FP8`, single or sharded) and native
//! `GGUF` v2/v3 (`F32`/`F16`/`BF16`/`Q8_0`/`Q4_0`/`Q4_K`/`Q6_K`/`TQ1_0`/`TQ2_0`) models
//! across Llama, Mistral/Mixtral, Qwen2/Qwen3, Gemma/Gemma2/Gemma3, Phi-3/Phi-4, and MoE
//! families—with full white-box probes, activation edits, weight geometry, `AdapterStack`,
//! O(1) CoW `PagedKvLayer` fork, and chunked GEMM `prefill`.

use crate::arch::{ArchSession, ArchSummary, Architecture};
use crate::backend::{ComputeBackend, RopeStyle};
use crate::capabilities::{EngineCapabilities, ExecutionPolicy, SiteDescriptor, SiteId, SiteRole};
use crate::gguf::GgufFile;
use crate::model::probe::{ExtSite, Probe, ProbeState, Site, Trace, TraceSink};
use crate::model::{QuantMode, QuantPlan};
use crate::peft::AdapterStack;
use crate::quant_kernels::{matmul_tensor, matvec_tensor};
use crate::state::LayerState;
use crate::tensor::{SafeTensorsArchive, WeightTensor};
use anyhow::{anyhow, bail, Context, Result};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::path::Path;
use std::sync::Arc;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum NormKind {
    RmsNorm,
    /// Gemma / Gemma2 / Gemma3: `x * rsqrt(mean(x^2) + eps) * (1.0 + weight)`.
    RmsNormUnitOffset,
    LayerNorm,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ActivationKind {
    SwiGlu,
    /// Approximate tanh GELU gated MLP (Gemma / Gemma2 / Gemma3).
    GeGlu,
    Relu2,
}

/// Declarative configuration unifying Llama, Qwen2/3, Mistral/Mixtral, Gemma/2/3, Phi-3/4, and MoE.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TransformerConfig {
    pub id: String,
    pub family: String,
    pub dim: usize,
    pub hidden_dim: usize,
    pub n_layers: usize,
    pub n_heads: usize,
    pub n_kv_heads: usize,
    pub head_dim: usize,
    pub vocab_size: usize,
    pub max_seq_len: usize,
    pub rms_eps: f32,
    pub rope_theta: f32,
    pub rope_dim: usize,
    pub rope_style: RopeStyle,
    pub rope_scale: f32,
    pub norm_kind: NormKind,
    pub activation: ActivationKind,
    pub tied_emb: bool,
    pub embed_scale: f32,
    pub attn_scale: f32,
    pub attn_softcap: Option<f32>,
    pub final_softcap: Option<f32>,
    pub sliding_window: usize,
    /// When `true` (Gemma2), even layers use sliding window and odd layers attend globally.
    pub alternating_window: bool,
    pub n_experts: usize,
    pub n_experts_active: usize,
}

impl TransformerConfig {
    pub fn kv_dim(&self) -> usize {
        self.n_kv_heads * self.head_dim
    }
    pub fn q_dim(&self) -> usize {
        self.n_heads * self.head_dim
    }
    pub fn is_moe(&self) -> bool {
        self.n_experts >= 2
    }
    pub fn layer_window(&self, layer: usize) -> usize {
        if self.sliding_window == 0 {
            0
        } else if self.alternating_window && layer % 2 == 1 {
            0
        } else {
            self.sliding_window
        }
    }

    /// Parses a HuggingFace `config.json` into a [`TransformerConfig`].
    pub fn from_hf_json(id: impl Into<String>, v: &Value) -> Result<Self> {
        let model_type = v.get("model_type").and_then(Value::as_str).unwrap_or("llama").to_ascii_lowercase();
        let u = |k: &str| v.get(k).and_then(Value::as_u64).map(|x| x as usize);
        let f = |k: &str| v.get(k).and_then(Value::as_f64).map(|x| x as f32);

        let dim = u("hidden_size").or_else(|| u("n_embd")).ok_or_else(|| anyhow!("HF config missing hidden_size"))?;
        let n_layers = u("num_hidden_layers").or_else(|| u("n_layer")).ok_or_else(|| anyhow!("HF config missing num_hidden_layers"))?;
        let n_heads = u("num_attention_heads").or_else(|| u("n_head")).ok_or_else(|| anyhow!("HF config missing num_attention_heads"))?;
        let n_kv_heads = u("num_key_value_heads").unwrap_or(n_heads);
        let head_dim = u("head_dim").unwrap_or(dim / n_heads.max(1));
        let hidden_dim = u("intermediate_size").or_else(|| u("ffn_dim")).unwrap_or(dim * 4);
        let vocab_size = u("vocab_size").ok_or_else(|| anyhow!("HF config missing vocab_size"))?;
        let max_seq_len = u("max_position_embeddings").unwrap_or(4096);
        let rms_eps = f("rms_norm_eps").or_else(|| f("layer_norm_eps")).unwrap_or(1e-5);
        let rope_params = v.get("rope_parameters");
        let rope_theta = f("rope_theta")
            .or_else(|| rope_params.and_then(|rp| rp.get("rope_theta")).and_then(Value::as_f64).map(|x| x as f32))
            .unwrap_or(10000.0);
        let partial_rotary = f("partial_rotary_factor")
            .or_else(|| rope_params.and_then(|rp| rp.get("partial_rotary_factor")).and_then(Value::as_f64).map(|x| x as f32))
            .unwrap_or(1.0);
        let rope_dim = (((head_dim as f32 * partial_rotary).round() as usize) & !1).clamp(2, head_dim);
        let rope_scale = v
            .get("rope_scaling")
            .and_then(|rs| rs.get("factor"))
            .and_then(Value::as_f64)
            .or_else(|| rope_params.and_then(|rp| rp.get("factor")).and_then(Value::as_f64))
            .map(|x| x as f32)
            .unwrap_or(1.0)
            .max(1e-6);

        let is_gemma = model_type.starts_with("gemma");
        let norm_kind = if is_gemma { NormKind::RmsNormUnitOffset } else { NormKind::RmsNorm };
        let act_str = v.get("hidden_act").or_else(|| v.get("hidden_activation")).and_then(Value::as_str).unwrap_or(if is_gemma { "gelu_pytorch_tanh" } else { "silu" });
        let activation = if act_str.contains("gelu") {
            ActivationKind::GeGlu
        } else if act_str.contains("relu2") {
            ActivationKind::Relu2
        } else {
            ActivationKind::SwiGlu
        };
        let tied_emb = v.get("tie_word_embeddings").and_then(Value::as_bool).unwrap_or(is_gemma);
        let embed_scale = if is_gemma { (dim as f32).sqrt() } else { 1.0 };
        let attn_scale = f("query_pre_attn_scalar").map(|s| 1.0 / s.sqrt()).unwrap_or_else(|| 1.0 / (head_dim as f32).sqrt());
        let attn_softcap = f("attn_logit_softcapping").filter(|&c| c > 0.0);
        let final_softcap = f("final_logit_softcapping").filter(|&c| c > 0.0);
        let sliding_window = u("sliding_window").unwrap_or(0);
        let alternating_window = model_type == "gemma2";
        let n_experts = u("num_local_experts").or_else(|| u("n_routed_experts")).unwrap_or(0);
        let n_experts_active = u("num_experts_per_tok").unwrap_or(if n_experts > 0 { 2 } else { 0 });

        Ok(Self {
            id: id.into(),
            family: model_type,
            dim,
            hidden_dim,
            n_layers,
            n_heads,
            n_kv_heads,
            head_dim,
            vocab_size,
            max_seq_len,
            rms_eps,
            rope_theta,
            rope_dim,
            rope_style: RopeStyle::HalfSplit,
            rope_scale,
            norm_kind,
            activation,
            tied_emb,
            embed_scale,
            attn_scale,
            attn_softcap,
            final_softcap,
            sliding_window,
            alternating_window,
            n_experts,
            n_experts_active,
        })
    }

    /// Parses GGUF header metadata (`general.architecture` + `<arch>.*`) into a [`TransformerConfig`].
    pub fn from_gguf(id: impl Into<String>, g: &GgufFile) -> Result<Self> {
        let arch = g.arch().ok_or_else(|| anyhow!("GGUF missing general.architecture"))?.to_ascii_lowercase();
        let gu = |suffix: &str| g.get_u64(&format!("{arch}.{suffix}")).map(|x| x as usize);
        let gf = |suffix: &str| g.get_f32(&format!("{arch}.{suffix}"));

        let dim = gu("embedding_length").ok_or_else(|| anyhow!("GGUF missing {arch}.embedding_length"))?;
        let n_layers = gu("block_count").ok_or_else(|| anyhow!("GGUF missing {arch}.block_count"))?;
        let n_heads = gu("attention.head_count").ok_or_else(|| anyhow!("GGUF missing {arch}.attention.head_count"))?;
        let n_kv_heads = gu("attention.head_count_kv").unwrap_or(n_heads);
        let head_dim = gu("attention.key_length").unwrap_or(dim / n_heads.max(1));
        let hidden_dim = gu("feed_forward_length").unwrap_or(dim * 4);
        let emb_info = g.tensors.get("token_embd.weight").ok_or_else(|| anyhow!("GGUF missing token_embd.weight"))?;
        let vocab_size = *emb_info.dims.get(1).ok_or_else(|| anyhow!("token_embd.weight not 2D"))?;
        let max_seq_len = gu("context_length").unwrap_or(4096);
        let rms_eps = gf("attention.layer_norm_rms_epsilon").unwrap_or(1e-5);
        let rope_theta = gf("rope.freq_base").unwrap_or(10000.0);
        let rope_dim = gu("rope.dimension_count").unwrap_or(head_dim).min(head_dim);
        let is_gemma = arch.starts_with("gemma");
        let tied_emb = !g.tensors.contains_key("output.weight");
        let n_experts = gu("expert_count").unwrap_or(0);
        let n_experts_active = gu("expert_used_count").unwrap_or(if n_experts > 0 { 2 } else { 0 });

        Ok(Self {
            id: id.into(),
            family: arch.clone(),
            dim,
            hidden_dim,
            n_layers,
            n_heads,
            n_kv_heads,
            head_dim,
            vocab_size,
            max_seq_len,
            rms_eps,
            rope_theta,
            rope_dim,
            rope_style: RopeStyle::HalfSplit,
            rope_scale: 1.0,
            norm_kind: if is_gemma { NormKind::RmsNormUnitOffset } else { NormKind::RmsNorm },
            activation: if is_gemma { ActivationKind::GeGlu } else { ActivationKind::SwiGlu },
            tied_emb,
            embed_scale: if is_gemma { (dim as f32).sqrt() } else { 1.0 },
            attn_scale: 1.0 / (head_dim as f32).sqrt(),
            attn_softcap: gf("attn_logit_softcapping").filter(|&c| c > 0.0),
            final_softcap: gf("final_logit_softcapping").filter(|&c| c > 0.0),
            sliding_window: gu("attention.sliding_window").unwrap_or(0),
            alternating_window: arch == "gemma2",
            n_experts,
            n_experts_active,
        })
    }
}

struct DenseMlp {
    w_gate: WeightTensor,
    w_up: Option<WeightTensor>, // None for ReLU^2, Some for SwiGLU/GeGLU
    w_down: WeightTensor,
}

struct MoeMlp {
    router: WeightTensor,
    shared: Option<DenseMlp>,
    experts: Vec<DenseMlp>,
}

enum BlockMlp {
    Dense(DenseMlp),
    Moe(MoeMlp),
}

struct TransformerLayer {
    attn_norm: Vec<f32>,
    post_attn_norm: Option<Vec<f32>>,
    ffn_norm: Vec<f32>,
    post_ffn_norm: Option<Vec<f32>>,
    wq: WeightTensor,
    wk: WeightTensor,
    wv: WeightTensor,
    wo: WeightTensor,
    bq: Option<Vec<f32>>,
    bk: Option<Vec<f32>>,
    bv: Option<Vec<f32>>,
    bo: Option<Vec<f32>>,
    q_norm: Option<Vec<f32>>,
    k_norm: Option<Vec<f32>>,
    window: usize,
    mlp: BlockMlp,
}

/// Pure-Rust multi-architecture Transformer model (`Llama`, `Qwen2/3`, `Mistral/Mixtral`,
/// `Gemma/2/3`, `Phi-3/4`, MoE) backed by zero-copy `WeightTensor` storage.
pub struct StandardTransformerArch {
    pub cfg: TransformerConfig,
    tok_emb: WeightTensor,
    lm_head: Option<WeightTensor>,
    final_norm: Vec<f32>,
    layers: Vec<TransformerLayer>,
    rope_inv_freq: Vec<f32>,
    n_params: u64,
}

fn split_weight_rows(wt: &WeightTensor, splits: &[usize]) -> Result<Vec<WeightTensor>> {
    let total: usize = splits.iter().sum();
    if total != wt.rows {
        bail!("fused weight rows {} != sum({splits:?})", wt.rows);
    }
    let rb = wt.dtype.row_bytes(wt.cols)?;
    let mut off_rows = 0usize;
    let mut out = Vec::with_capacity(splits.len());
    for &r in splits {
        let storage = match &wt.storage {
            crate::tensor::TensorStorage::Mapped { region, offset, .. } => crate::tensor::TensorStorage::Mapped {
                region: region.clone(),
                offset: offset + off_rows * rb,
                len: r * rb,
            },
            crate::tensor::TensorStorage::OwnedBytes(b) => crate::tensor::TensorStorage::OwnedBytes(Arc::from(&b[off_rows * rb..(off_rows + r) * rb])),
            crate::tensor::TensorStorage::OwnedF32(v) => crate::tensor::TensorStorage::OwnedF32(Arc::new(v[off_rows * wt.cols..(off_rows + r) * wt.cols].to_vec())),
        };
        out.push(WeightTensor::from_storage(storage, r, wt.cols, wt.dtype)?);
        off_rows += r;
    }
    Ok(out)
}

fn count_wt_params(wt: &WeightTensor) -> u64 {
    (wt.rows as u64) * (wt.cols as u64)
}

impl StandardTransformerArch {
    /// Loads a HuggingFace SafeTensors model directory (`config.json` + single or sharded `.safetensors`).
    pub fn load_hf(dir: &Path) -> Result<Arc<Self>> {
        let cfg_path = dir.join("config.json");
        let raw = std::fs::read_to_string(&cfg_path).with_context(|| format!("reading {}", cfg_path.display()))?;
        let val: Value = serde_json::from_str(&raw).with_context(|| format!("parsing {}", cfg_path.display()))?;
        let id = dir.file_name().map(|s| s.to_string_lossy().into_owned()).unwrap_or_else(|| "transformer".into());
        let cfg = TransformerConfig::from_hf_json(id, &val)?;
        let st = SafeTensorsArchive::open(dir)?;

        let tok_emb = st.load_weight_2d("model.embed_tokens.weight")?;
        let lm_head = if cfg.tied_emb || !st.contains("lm_head.weight") {
            None
        } else {
            Some(st.load_weight_2d("lm_head.weight")?)
        };
        let final_norm = st.load_f32_vec("model.norm.weight")?;

        let mut n_params = count_wt_params(&tok_emb) + lm_head.as_ref().map_or(0, count_wt_params) + final_norm.len() as u64;
        let mut layers = Vec::with_capacity(cfg.n_layers);

        for i in 0..cfg.n_layers {
            let p = format!("model.layers.{i}");
            let attn_norm = st.load_f32_vec(&format!("{p}.input_layernorm.weight"))?;
            let (post_attn_norm, ffn_norm, post_ffn_norm) = if st.contains(&format!("{p}.pre_feedforward_layernorm.weight")) {
                // Gemma2 / Gemma3 sandwich norms
                (
                    st.contains(&format!("{p}.post_attention_layernorm.weight")).then(|| st.load_f32_vec(&format!("{p}.post_attention_layernorm.weight"))).transpose()?,
                    st.load_f32_vec(&format!("{p}.pre_feedforward_layernorm.weight"))?,
                    st.contains(&format!("{p}.post_feedforward_layernorm.weight")).then(|| st.load_f32_vec(&format!("{p}.post_feedforward_layernorm.weight"))).transpose()?,
                )
            } else {
                (None, st.load_f32_vec(&format!("{p}.post_attention_layernorm.weight"))?, None)
            };

            let (wq, wk, wv) = if st.contains(&format!("{p}.self_attn.qkv_proj.weight")) {
                let qkv = st.load_weight_2d(&format!("{p}.self_attn.qkv_proj.weight"))?;
                let mut parts = split_weight_rows(&qkv, &[cfg.q_dim(), cfg.kv_dim(), cfg.kv_dim()])?;
                let wv = parts.pop().unwrap();
                let wk = parts.pop().unwrap();
                let wq = parts.pop().unwrap();
                (wq, wk, wv)
            } else {
                (
                    st.load_weight_2d(&format!("{p}.self_attn.q_proj.weight"))?,
                    st.load_weight_2d(&format!("{p}.self_attn.k_proj.weight"))?,
                    st.load_weight_2d(&format!("{p}.self_attn.v_proj.weight"))?,
                )
            };
            let wo = st.load_weight_2d(&format!("{p}.self_attn.o_proj.weight"))?;
            let opt_vec = |name: String| -> Result<Option<Vec<f32>>> {
                if st.contains(&name) {
                    Ok(Some(st.load_f32_vec(&name)?))
                } else {
                    Ok(None)
                }
            };
            let bq = opt_vec(format!("{p}.self_attn.q_proj.bias"))?;
            let bk = opt_vec(format!("{p}.self_attn.k_proj.bias"))?;
            let bv = opt_vec(format!("{p}.self_attn.v_proj.bias"))?;
            let bo = opt_vec(format!("{p}.self_attn.o_proj.bias"))?;
            let q_norm = opt_vec(format!("{p}.self_attn.q_norm.weight"))?;
            let k_norm = opt_vec(format!("{p}.self_attn.k_norm.weight"))?;

            let load_dense = |prefix: &str| -> Result<DenseMlp> {
                let (w_gate, w_up) = if st.contains(&format!("{prefix}.gate_up_proj.weight")) {
                    let gu = st.load_weight_2d(&format!("{prefix}.gate_up_proj.weight"))?;
                    let half = gu.rows / 2;
                    let mut parts = split_weight_rows(&gu, &[half, half])?;
                    let up = parts.pop().unwrap();
                    let gate = parts.pop().unwrap();
                    (gate, Some(up))
                } else {
                    let gate = st.load_weight_2d(&format!("{prefix}.gate_proj.weight"))?;
                    let up = if st.contains(&format!("{prefix}.up_proj.weight")) {
                        Some(st.load_weight_2d(&format!("{prefix}.up_proj.weight"))?)
                    } else {
                        None
                    };
                    (gate, up)
                };
                let w_down = st.load_weight_2d(&format!("{prefix}.down_proj.weight"))?;
                Ok(DenseMlp { w_gate, w_up, w_down })
            };

            let mlp = if cfg.is_moe() {
                let router_key = if st.contains(&format!("{p}.block_sparse_moe.gate.weight")) {
                    format!("{p}.block_sparse_moe.gate.weight")
                } else {
                    format!("{p}.mlp.gate.weight")
                };
                let router = st.load_weight_2d(&router_key)?;
                let base_prefix = if st.contains(&format!("{p}.block_sparse_moe.experts.0.w1.weight")) {
                    format!("{p}.block_sparse_moe.experts")
                } else {
                    format!("{p}.mlp.experts")
                };
                let mut experts = Vec::with_capacity(cfg.n_experts);
                let fused_gu = format!("{p}.mlp.experts.gate_up_proj");
                let fused_down = format!("{p}.mlp.experts.down_proj");
                if st.contains(&fused_gu) && st.contains(&fused_down) {
                    // HuggingFace Transformers v5 fused 3D MoE layout:
                    // gate_up_proj: [n_experts, 2*hidden_dim, dim], down_proj: [n_experts, dim, hidden_dim]
                    let gu_slices = st.load_weight_3d_slices(&fused_gu)?;
                    let down_slices = st.load_weight_3d_slices(&fused_down)?;
                    if gu_slices.len() != cfg.n_experts || down_slices.len() != cfg.n_experts {
                        bail!("layer {i} fused MoE expert count mismatch: got {} / {}, expected {}", gu_slices.len(), down_slices.len(), cfg.n_experts);
                    }
                    for (gu, w_down) in gu_slices.into_iter().zip(down_slices) {
                        let half = gu.rows / 2;
                        let mut parts = split_weight_rows(&gu, &[half, half])?;
                        let w_up = parts.pop().unwrap();
                        let w_gate = parts.pop().unwrap();
                        experts.push(DenseMlp { w_gate, w_up: Some(w_up), w_down });
                    }
                } else {
                    for e in 0..cfg.n_experts {
                        let ep = format!("{base_prefix}.{e}");
                        if st.contains(&format!("{ep}.w1.weight")) {
                            experts.push(DenseMlp {
                                w_gate: st.load_weight_2d(&format!("{ep}.w1.weight"))?,
                                w_up: Some(st.load_weight_2d(&format!("{ep}.w3.weight"))?),
                                w_down: st.load_weight_2d(&format!("{ep}.w2.weight"))?,
                            });
                        } else {
                            experts.push(load_dense(&ep)?);
                        }
                    }
                }
                let shared = if st.contains(&format!("{p}.mlp.shared_expert.gate_proj.weight")) {
                    Some(load_dense(&format!("{p}.mlp.shared_expert"))?)
                } else {
                    None
                };
                BlockMlp::Moe(MoeMlp { router, shared, experts })
            } else {
                BlockMlp::Dense(load_dense(&format!("{p}.mlp"))?)
            };

            n_params += count_wt_params(&wq) + count_wt_params(&wk) + count_wt_params(&wv) + count_wt_params(&wo);
            match &mlp {
                BlockMlp::Dense(m) => {
                    n_params += count_wt_params(&m.w_gate) + m.w_up.as_ref().map_or(0, count_wt_params) + count_wt_params(&m.w_down);
                }
                BlockMlp::Moe(mo) => {
                    n_params += count_wt_params(&mo.router);
                    if let Some(s) = &mo.shared {
                        n_params += count_wt_params(&s.w_gate) + s.w_up.as_ref().map_or(0, count_wt_params) + count_wt_params(&s.w_down);
                    }
                    for ex in &mo.experts {
                        n_params += count_wt_params(&ex.w_gate) + ex.w_up.as_ref().map_or(0, count_wt_params) + count_wt_params(&ex.w_down);
                    }
                }
            }

            layers.push(TransformerLayer {
                attn_norm,
                post_attn_norm,
                ffn_norm,
                post_ffn_norm,
                wq,
                wk,
                wv,
                wo,
                bq,
                bk,
                bv,
                bo,
                q_norm,
                k_norm,
                window: cfg.layer_window(i),
                mlp,
            });
        }

        let rope_inv_freq = build_rope_inv_freq(cfg.rope_dim, cfg.rope_theta, cfg.rope_scale);
        Ok(Arc::new(Self { cfg, tok_emb, lm_head, final_norm, layers, rope_inv_freq, n_params }))
    }

    /// Loads a Transformer directly from a `GGUF` v2/v3 file (zero-copy `mmap`, fused quantized weights).
    pub fn load_gguf(path: &Path) -> Result<Arc<Self>> {
        let g = GgufFile::open(path)?;
        let id = path.file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_else(|| "gguf".into());
        Self::from_gguf(id, &g)
    }

    pub fn from_gguf(id: impl Into<String>, g: &GgufFile) -> Result<Arc<Self>> {
        let cfg = TransformerConfig::from_gguf(id, g)?;
        let tok_emb = g.load_weight_2d("token_embd.weight")?;
        let lm_head = if g.tensors.contains_key("output.weight") {
            Some(g.load_weight_2d("output.weight")?)
        } else {
            None
        };
        let final_norm = g.load_f32_vec("output_norm.weight")?;
        let mut n_params = count_wt_params(&tok_emb) + lm_head.as_ref().map_or(0, count_wt_params) + final_norm.len() as u64;
        let mut layers = Vec::with_capacity(cfg.n_layers);

        for i in 0..cfg.n_layers {
            let p = format!("blk.{i}");
            let attn_norm = g.load_f32_vec(&format!("{p}.attn_norm.weight"))?;
            let ffn_norm = g.load_f32_vec(&format!("{p}.ffn_norm.weight"))?;
            let opt_vec = |name: String| -> Result<Option<Vec<f32>>> {
                if g.tensors.contains_key(&name) {
                    Ok(Some(g.load_f32_vec(&name)?))
                } else {
                    Ok(None)
                }
            };
            let post_attn_norm = opt_vec(format!("{p}.post_attention_norm.weight"))?;
            let post_ffn_norm = opt_vec(format!("{p}.post_ffw_norm.weight"))?;
            let wq = g.load_weight_2d(&format!("{p}.attn_q.weight"))?;
            let wk = g.load_weight_2d(&format!("{p}.attn_k.weight"))?;
            let wv = g.load_weight_2d(&format!("{p}.attn_v.weight"))?;
            let wo = g.load_weight_2d(&format!("{p}.attn_output.weight"))?;
            let bq = opt_vec(format!("{p}.attn_q.bias"))?;
            let bk = opt_vec(format!("{p}.attn_k.bias"))?;
            let bv = opt_vec(format!("{p}.attn_v.bias"))?;
            let bo = opt_vec(format!("{p}.attn_output.bias"))?;
            let q_norm = opt_vec(format!("{p}.attn_q_norm.weight"))?;
            let k_norm = opt_vec(format!("{p}.attn_k_norm.weight"))?;

            let w_gate = g.load_weight_2d(&format!("{p}.ffn_gate.weight"))?;
            let w_up = if g.tensors.contains_key(&format!("{p}.ffn_up.weight")) {
                Some(g.load_weight_2d(&format!("{p}.ffn_up.weight"))?)
            } else {
                None
            };
            let w_down = g.load_weight_2d(&format!("{p}.ffn_down.weight"))?;
            n_params += count_wt_params(&wq) + count_wt_params(&wk) + count_wt_params(&wv) + count_wt_params(&wo);
            n_params += count_wt_params(&w_gate) + w_up.as_ref().map_or(0, count_wt_params) + count_wt_params(&w_down);

            layers.push(TransformerLayer {
                attn_norm,
                post_attn_norm,
                ffn_norm,
                post_ffn_norm,
                wq,
                wk,
                wv,
                wo,
                bq,
                bk,
                bv,
                bo,
                q_norm,
                k_norm,
                window: cfg.layer_window(i),
                mlp: BlockMlp::Dense(DenseMlp { w_gate, w_up, w_down }),
            });
        }

        let rope_inv_freq = build_rope_inv_freq(cfg.rope_dim, cfg.rope_theta, cfg.rope_scale);
        Ok(Arc::new(Self { cfg, tok_emb, lm_head, final_norm, layers, rope_inv_freq, n_params }))
    }

    fn all_weights(&self) -> Vec<&WeightTensor> {
        let mut v = vec![&self.tok_emb];
        if let Some(h) = &self.lm_head {
            v.push(h);
        }
        for l in &self.layers {
            v.extend([&l.wq, &l.wk, &l.wv, &l.wo]);
            match &l.mlp {
                BlockMlp::Dense(m) => {
                    v.push(&m.w_gate);
                    if let Some(u) = &m.w_up {
                        v.push(u);
                    }
                    v.push(&m.w_down);
                }
                BlockMlp::Moe(mo) => {
                    v.push(&mo.router);
                    if let Some(s) = &mo.shared {
                        v.push(&s.w_gate);
                        if let Some(u) = &s.w_up {
                            v.push(u);
                        }
                        v.push(&s.w_down);
                    }
                    for ex in &mo.experts {
                        v.push(&ex.w_gate);
                        if let Some(u) = &ex.w_up {
                            v.push(u);
                        }
                        v.push(&ex.w_down);
                    }
                }
            }
        }
        v
    }

    fn apply_norm(&self, x: &[f32], w: &[f32], out: &mut [f32], backend: &dyn ComputeBackend, policy: ExecutionPolicy) {
        let eps = self.cfg.rms_eps;
        match self.cfg.norm_kind {
            NormKind::RmsNorm => backend.rmsnorm(x, w, eps, out, policy),
            NormKind::RmsNormUnitOffset => {
                let msq = backend.dot(x, x, policy) / x.len().max(1) as f32;
                let inv = 1.0 / (msq + eps).sqrt();
                for ((o, &xv), &gv) in out.iter_mut().zip(x).zip(w) {
                    *o = xv * inv * (1.0 + gv);
                }
            }
            NormKind::LayerNorm => {
                let n = x.len().max(1) as f32;
                let mean = x.iter().sum::<f32>() / n;
                let var = x.iter().map(|&v| (v - mean) * (v - mean)).sum::<f32>() / n;
                let inv = 1.0 / (var + eps).sqrt();
                for ((o, &xv), &gv) in out.iter_mut().zip(x).zip(w) {
                    *o = (xv - mean) * inv * gv;
                }
            }
        }
    }

    fn apply_head_norm(&self, head: &mut [f32], w: &[f32], backend: &dyn ComputeBackend, policy: ExecutionPolicy) {
        let eps = self.cfg.rms_eps;
        let msq = backend.dot(head, head, policy) / head.len().max(1) as f32;
        let inv = 1.0 / (msq + eps).sqrt();
        let offset = if self.cfg.norm_kind == NormKind::RmsNormUnitOffset { 1.0 } else { 0.0 };
        for (e, &g) in head.iter_mut().zip(w) {
            *e = *e * inv * (offset + g);
        }
    }

    fn classify_into(&self, h: &[f32], out: &mut [f32], backend: &dyn ComputeBackend, policy: ExecutionPolicy, sbuf: &mut Vec<f32>) {
        let head = self.lm_head.as_ref().unwrap_or(&self.tok_emb);
        matvec_tensor(backend, head, h, out, policy, sbuf);
        if let Some(cap) = self.cfg.final_softcap {
            for v in out.iter_mut() {
                *v = cap * (*v / cap).tanh();
            }
        }
    }
}

fn build_rope_inv_freq(rope_dim: usize, theta: f32, scale: f32) -> Vec<f32> {
    (0..rope_dim / 2)
        .map(|j| 1.0f32 / (theta.powf((2 * j) as f32 / rope_dim as f32) * scale))
        .collect()
}

#[inline]
fn gelu_tanh(x: f32) -> f32 {
    const K: f32 = 0.7978845608; // sqrt(2 / pi)
    0.5 * x * (1.0 + (K * (x + 0.044715 * x * x * x)).tanh())
}

#[inline]
fn add_bias(y: &mut [f32], bias: Option<&[f32]>) {
    if let Some(b) = bias {
        for (o, &bv) in y.iter_mut().zip(b) {
            *o += bv;
        }
    }
}

fn top_k_idx(scores: &[f32], k: usize) -> Vec<usize> {
    let mut idx: Vec<usize> = (0..scores.len()).collect();
    idx.sort_by(|&a, &b| scores[b].total_cmp(&scores[a]).then(a.cmp(&b)));
    idx.truncate(k);
    idx
}

impl Architecture for StandardTransformerArch {
    fn id(&self) -> &str {
        &self.cfg.id
    }

    fn family(&self) -> &'static str {
        match self.cfg.family.as_str() {
            "llama" => "llama",
            "mistral" => "mistral",
            "mixtral" => "mixtral",
            "qwen2" => "qwen2",
            "qwen3" => "qwen3",
            "gemma" => "gemma",
            "gemma2" => "gemma2",
            "gemma3" | "gemma3_text" => "gemma3",
            "phi3" | "phi" => "phi3",
            _ => "transformer",
        }
    }

    fn summary(&self) -> ArchSummary {
        ArchSummary {
            id: self.cfg.id.clone(),
            family: self.cfg.family.clone(),
            dim: self.cfg.dim,
            n_layers: self.cfg.n_layers,
            n_heads: self.cfg.n_heads,
            n_kv_heads: self.cfg.n_kv_heads,
            vocab_size: self.cfg.vocab_size,
            capacity: self.cfg.max_seq_len,
            n_params: self.n_params,
        }
    }

    fn capabilities(&self) -> EngineCapabilities {
        EngineCapabilities::native_transformer()
    }

    fn describe_sites(&self) -> Vec<SiteDescriptor> {
        let c = &self.cfg;
        let mut out = vec![SiteDescriptor {
            id: SiteId::Base(Site::Embed),
            shape_hint: vec![c.dim],
            editable: true,
            semantic_role: SiteRole::Residual,
        }];
        for l in 0..c.n_layers {
            out.push(SiteDescriptor { id: SiteId::Base(Site::ResidPre(l)), shape_hint: vec![c.dim], editable: true, semantic_role: SiteRole::Residual });
            for h in 0..c.n_heads {
                out.push(SiteDescriptor { id: SiteId::Base(Site::AttnPattern(l, h)), shape_hint: vec![], editable: true, semantic_role: SiteRole::Attention });
                out.push(SiteDescriptor { id: SiteId::Ext(ExtSite::HeadOut(l, h)), shape_hint: vec![c.head_dim], editable: true, semantic_role: SiteRole::Attention });
            }
            out.push(SiteDescriptor { id: SiteId::Base(Site::AttnOut(l)), shape_hint: vec![c.dim], editable: true, semantic_role: SiteRole::Attention });
            out.push(SiteDescriptor { id: SiteId::Base(Site::ResidMid(l)), shape_hint: vec![c.dim], editable: true, semantic_role: SiteRole::Residual });
            if c.is_moe() {
                out.push(SiteDescriptor { id: SiteId::Base(Site::Router(l)), shape_hint: vec![c.n_experts], editable: true, semantic_role: SiteRole::Router });
                out.push(SiteDescriptor { id: SiteId::Base(Site::RouterTopK(l)), shape_hint: vec![2 * c.n_experts_active], editable: false, semantic_role: SiteRole::Router });
                out.push(SiteDescriptor { id: SiteId::Ext(ExtSite::ExpertGates(l)), shape_hint: vec![c.n_experts], editable: false, semantic_role: SiteRole::Router });
            } else {
                out.push(SiteDescriptor { id: SiteId::Base(Site::FfnHidden(l)), shape_hint: vec![c.hidden_dim], editable: true, semantic_role: SiteRole::Ffn });
            }
            out.push(SiteDescriptor { id: SiteId::Base(Site::FfnOut(l)), shape_hint: vec![c.dim], editable: true, semantic_role: SiteRole::Ffn });
            out.push(SiteDescriptor { id: SiteId::Base(Site::ResidPost(l)), shape_hint: vec![c.dim], editable: true, semantic_role: SiteRole::Residual });
        }
        out.push(SiteDescriptor { id: SiteId::Base(Site::FinalNorm), shape_hint: vec![c.dim], editable: true, semantic_role: SiteRole::Residual });
        out.push(SiteDescriptor { id: SiteId::Base(Site::Logits), shape_hint: vec![c.vocab_size], editable: true, semantic_role: SiteRole::Logits });
        out
    }

    fn new_layer_states(&self, _cap: usize) -> Vec<LayerState> {
        (0..self.cfg.n_layers).map(|_| LayerState::kv(self.cfg.n_kv_heads, self.cfg.head_dim)).collect()
    }

    fn resident_bytes(&self) -> usize {
        self.mapped_bytes() + self.private_bytes()
    }

    fn mapped_bytes(&self) -> usize {
        self.all_weights().into_iter().map(WeightTensor::mapped_bytes).sum()
    }

    fn private_bytes(&self) -> usize {
        let w: usize = self.all_weights().into_iter().map(WeightTensor::private_bytes).sum();
        let norms: usize = self.final_norm.len() * 4
            + self.layers.iter().map(|l| {
                (l.attn_norm.len()
                    + l.ffn_norm.len()
                    + l.post_attn_norm.as_ref().map_or(0, Vec::len)
                    + l.post_ffn_norm.as_ref().map_or(0, Vec::len)
                    + l.bq.as_ref().map_or(0, Vec::len)
                    + l.bk.as_ref().map_or(0, Vec::len)
                    + l.bv.as_ref().map_or(0, Vec::len)
                    + l.bo.as_ref().map_or(0, Vec::len)
                    + l.q_norm.as_ref().map_or(0, Vec::len)
                    + l.k_norm.as_ref().map_or(0, Vec::len))
                    * 4
            }).sum::<usize>();
        w + norms + self.rope_inv_freq.len() * 4
    }

    fn open_session(
        self: Arc<Self>,
        _quant: QuantMode,
        cap: usize,
        backend: Arc<dyn ComputeBackend>,
        policy: ExecutionPolicy,
    ) -> Box<dyn ArchSession> {
        Box::new(TransformerSession::new(self, cap, backend, policy))
    }

    fn unembed(&self, _quant: QuantPlan, resid: &[f32]) -> Option<Vec<f32>> {
        let backend = crate::backend::default_backend();
        let mut h = vec![0f32; resid.len()];
        self.apply_norm(resid, &self.final_norm, &mut h, backend.as_ref(), ExecutionPolicy::Fast);
        let mut out = vec![0f32; self.cfg.vocab_size];
        let mut sbuf = Vec::new();
        self.classify_into(&h, &mut out, backend.as_ref(), ExecutionPolicy::Fast, &mut sbuf);
        Some(out)
    }

    fn classify(&self, _quant: QuantPlan, h: &[f32]) -> Option<Vec<f32>> {
        let backend = crate::backend::default_backend();
        let mut out = vec![0f32; self.cfg.vocab_size];
        let mut sbuf = Vec::new();
        self.classify_into(h, &mut out, backend.as_ref(), ExecutionPolicy::Fast, &mut sbuf);
        Some(out)
    }

    fn classifier_row(&self, _quant: QuantPlan, token: u32) -> Option<Vec<f32>> {
        let head = self.lm_head.as_ref().unwrap_or(&self.tok_emb);
        if (token as usize) >= head.rows {
            return None;
        }
        let mut row = vec![0f32; head.cols];
        head.dequantize_row(token as usize, &mut row);
        Some(row)
    }

    fn head_write(&self, _quant: QuantPlan, layer: usize, head: usize, head_out: &[f32]) -> Option<Vec<f32>> {
        let l = self.layers.get(layer)?;
        let hd = self.cfg.head_dim;
        if head >= self.cfg.n_heads || head_out.len() != hd {
            return None;
        }
        let mut row = vec![0f32; l.wo.cols];
        let mut out = vec![0f32; l.wo.rows];
        for r in 0..l.wo.rows {
            l.wo.dequantize_row(r, &mut row);
            out[r] = row[head * hd..(head + 1) * hd].iter().zip(head_out).map(|(a, b)| a * b).sum();
        }
        Some(out)
    }

    fn hidden_unit_direction(&self, _quant: QuantPlan, site: &SiteId, unit: usize) -> Option<Vec<f32>> {
        let w_down = match site {
            SiteId::Base(Site::FfnHidden(l)) | SiteId::Ext(ExtSite::FfnGained(l)) => match &self.layers.get(*l)?.mlp {
                BlockMlp::Dense(m) => &m.w_down,
                BlockMlp::Moe(mo) => &mo.shared.as_ref()?.w_down,
            },
            SiteId::Base(Site::ExpertHidden(l, e)) | SiteId::Ext(ExtSite::ExpertGained(l, e)) => match &self.layers.get(*l)?.mlp {
                BlockMlp::Moe(mo) => &mo.experts.get(*e)?.w_down,
                BlockMlp::Dense(_) => return None,
            },
            _ => return None,
        };
        if unit >= w_down.cols {
            return None;
        }
        let mut row = vec![0f32; w_down.cols];
        let mut col = vec![0f32; w_down.rows];
        for r in 0..w_down.rows {
            w_down.dequantize_row(r, &mut row);
            col[r] = row[unit];
        }
        Some(col)
    }
}

/// Stateful inference session over [`StandardTransformerArch`] with CoW `PagedKvLayer`,
/// `AdapterStack`, white-box `Probe` hooks, and chunked GEMM `prefill`.
pub struct TransformerSession {
    pub model: Arc<StandardTransformerArch>,
    states: Vec<LayerState>,
    logits: Vec<f32>,
    cap: usize,
    pos: usize,
    backend: Arc<dyn ComputeBackend>,
    policy: ExecutionPolicy,
    probe: Option<Box<ProbeState>>,
    adapters: AdapterStack,
}

macro_rules! tap_t {
    ($probe:expr, $site:expr, $pos:expr, $v:expr) => {
        if let Some(p) = $probe.as_deref_mut() {
            p.visit($site, $pos, $v);
        }
    };
}

macro_rules! tap_t_ext {
    ($probe:expr, $site:expr, $pos:expr, $v:expr) => {
        if let Some(p) = $probe.as_deref_mut() {
            p.visit_ext($site, $pos, $v);
        }
    };
}

impl TransformerSession {
    pub fn new(model: Arc<StandardTransformerArch>, cap: usize, backend: Arc<dyn ComputeBackend>, policy: ExecutionPolicy) -> Self {
        let states = model.new_layer_states(cap);
        let logits = vec![0f32; model.cfg.vocab_size];
        Self {
            model,
            states,
            logits,
            cap: cap.max(1),
            pos: 0,
            backend,
            policy,
            probe: None,
            adapters: AdapterStack::new(),
        }
    }

    pub fn adapters(&self) -> &AdapterStack {
        &self.adapters
    }

    pub fn adapters_mut(&mut self) -> &mut AdapterStack {
        &mut self.adapters
    }

    /// Attaches a probe backed by a streaming [`TraceSink`] (`compute -> hand off -> drop`)
    /// so activations are handed off directly as `&[f32]` with zero in-session buffering.
    pub fn set_probe_with_sink(&mut self, probe: Probe, sink: Box<dyn TraceSink>) {
        self.probe = Some(Box::new(ProbeState::with_sink(probe, sink)));
    }

    /// Detaches and returns the streaming [`TraceSink`], if one was attached.
    pub fn take_trace_sink(&mut self) -> Option<Box<dyn TraceSink>> {
        self.probe.as_mut().and_then(|p| p.sink.take())
    }

    pub fn fork(&self) -> Self {
        Self {
            model: self.model.clone(),
            states: self.states.clone(),
            logits: self.logits.clone(),
            cap: self.cap,
            pos: self.pos,
            backend: self.backend.clone(),
            policy: self.policy,
            probe: None,
            adapters: self.adapters.clone(),
        }
    }

    fn apply_mlp_single(
        &self,
        mlp: &DenseMlp,
        layer: usize,
        h: &[f32],
        out: &mut [f32],
        site: Site,
        gained: ExtSite,
        target_prefix: Option<&str>,
        probe: &mut Option<Box<ProbeState>>,
        sbuf: &mut Vec<f32>,
    ) {
        let backend = self.backend.as_ref();
        let policy = self.policy;
        let hid = mlp.w_gate.rows;
        let mut a = vec![0f32; hid];
        matvec_tensor(backend, &mlp.w_gate, h, &mut a, policy, sbuf);
        if !self.adapters.is_empty() {
            let tname = target_prefix.map_or("gate_proj".to_string(), |p| format!("{p}.gate_proj"));
            self.adapters.apply_delta(layer, &tname, h, &mut a);
        }
        match self.model.cfg.activation {
            ActivationKind::SwiGlu => {
                if let Some(w_up) = &mlp.w_up {
                    let mut b = vec![0f32; hid];
                    matvec_tensor(backend, w_up, h, &mut b, policy, sbuf);
                    if !self.adapters.is_empty() {
                        let tname = target_prefix.map_or("up_proj".to_string(), |p| format!("{p}.up_proj"));
                        self.adapters.apply_delta(layer, &tname, h, &mut b);
                    }
                    backend.silu_mul_inplace(&mut a, &b);
                }
            }
            ActivationKind::GeGlu => {
                if let Some(w_up) = &mlp.w_up {
                    let mut b = vec![0f32; hid];
                    matvec_tensor(backend, w_up, h, &mut b, policy, sbuf);
                    if !self.adapters.is_empty() {
                        let tname = target_prefix.map_or("up_proj".to_string(), |p| format!("{p}.up_proj"));
                        self.adapters.apply_delta(layer, &tname, h, &mut b);
                    }
                    for (av, &bv) in a.iter_mut().zip(&b) {
                        *av = gelu_tanh(*av) * bv;
                    }
                }
            }
            ActivationKind::Relu2 => backend.relu2_inplace(&mut a),
        }
        tap_t!(probe, site, self.pos, &mut a);
        tap_t_ext!(probe, gained, self.pos, &mut a);
        matvec_tensor(backend, &mlp.w_down, &a, out, policy, sbuf);
        if !self.adapters.is_empty() {
            let tname = target_prefix.map_or("down_proj".to_string(), |p| format!("{p}.down_proj"));
            self.adapters.apply_delta(layer, &tname, &a, out);
        }
    }

    fn prefill_chunk(&mut self, chunk: &[u32], compute_final_logits: bool) {
        let b = chunk.len();
        let m = self.model.clone();
        let c = &m.cfg;
        let backend = self.backend.as_ref();
        let policy = self.policy;
        let (d, qd, kvd, hd, nh, nkv) = (c.dim, c.q_dim(), c.kv_dim(), c.head_dim, c.n_heads, c.n_kv_heads);
        let kv_mul = nh / nkv;
        let p0 = self.pos;
        let half = m.rope_inv_freq.len();
        let mut sbuf = Vec::new();

        let mut x = vec![0f32; b * d];
        for (t, &tok) in chunk.iter().enumerate() {
            assert!((tok as usize) < c.vocab_size, "token {tok} out of vocabulary");
            let row = &mut x[t * d..(t + 1) * d];
            m.tok_emb.dequantize_row(tok as usize, row);
            if c.embed_scale != 1.0 {
                for v in row.iter_mut() {
                    *v *= c.embed_scale;
                }
            }
        }

        let mut h = vec![0f32; b * d];
        let mut q = vec![0f32; b * qd];
        let mut k = vec![0f32; b * kvd];
        let mut v = vec![0f32; b * kvd];
        let mut y = vec![0f32; b * qd];
        let mut attn_out = vec![0f32; b * d];
        let mut ffn_out = vec![0f32; b * d];
        let mut cos = vec![0f32; half];
        let mut sin = vec![0f32; half];
        let mut sc = Vec::new();

        for (i, layer) in m.layers.iter().enumerate() {
            for t in 0..b {
                m.apply_norm(&x[t * d..(t + 1) * d], &layer.attn_norm, &mut h[t * d..(t + 1) * d], backend, policy);
            }
            matmul_tensor(backend, &layer.wq, &h, b, &mut q, policy, &mut sbuf);
            matmul_tensor(backend, &layer.wk, &h, b, &mut k, policy, &mut sbuf);
            matmul_tensor(backend, &layer.wv, &h, b, &mut v, policy, &mut sbuf);

            for t in 0..b {
                let qr = &mut q[t * qd..(t + 1) * qd];
                let kr = &mut k[t * kvd..(t + 1) * kvd];
                let vr = &mut v[t * kvd..(t + 1) * kvd];
                add_bias(qr, layer.bq.as_deref());
                add_bias(kr, layer.bk.as_deref());
                add_bias(vr, layer.bv.as_deref());
                if let Some(qn) = &layer.q_norm {
                    for qh in qr.chunks_exact_mut(hd) {
                        m.apply_head_norm(qh, qn, backend, policy);
                    }
                }
                if let Some(kn) = &layer.k_norm {
                    for kh in kr.chunks_exact_mut(hd) {
                        m.apply_head_norm(kh, kn, backend, policy);
                    }
                }
                let pos = p0 + t;
                for j in 0..half {
                    let ang = pos as f32 * m.rope_inv_freq[j];
                    cos[j] = ang.cos();
                    sin[j] = ang.sin();
                }
                backend.rope_inplace(qr, hd, &cos, &sin, c.rope_style);
                backend.rope_inplace(kr, hd, &cos, &sin, c.rope_style);
                self.states[i].as_kv_mut().unwrap().push(kr, vr);
            }

            let kv = self.states[i].as_kv().unwrap();
            for t in 0..b {
                let len = p0 + t + 1;
                let start = if layer.window > 0 && len > layer.window { len - layer.window } else { 0 };
                let n = len - start;
                if sc.len() < n {
                    sc.resize(n, 0.0);
                }
                let qr = &q[t * qd..(t + 1) * qd];
                let yr = &mut y[t * qd..(t + 1) * qd];
                for hh in 0..nh {
                    let g = hh / kv_mul;
                    let s = &mut sc[..n];
                    kv.k_scores(g, start, len, &qr[hh * hd..(hh + 1) * hd], s, backend, policy);
                    for sv in s.iter_mut() {
                        *sv *= c.attn_scale;
                        if let Some(cap) = c.attn_softcap {
                            *sv = cap * (*sv / cap).tanh();
                        }
                    }
                    backend.softmax_inplace(s);
                    kv.v_weighted_sum(g, start, len, s, &mut yr[hh * hd..(hh + 1) * hd], backend, policy);
                }
            }
            matmul_tensor(backend, &layer.wo, &y, b, &mut attn_out, policy, &mut sbuf);
            for t in 0..b {
                let ao = &mut attn_out[t * d..(t + 1) * d];
                add_bias(ao, layer.bo.as_deref());
                if let Some(pn) = &layer.post_attn_norm {
                    let mut tmp = vec![0f32; d];
                    m.apply_norm(ao, pn, &mut tmp, backend, policy);
                    ao.copy_from_slice(&tmp);
                }
                for (xv, &a) in x[t * d..(t + 1) * d].iter_mut().zip(ao.iter()) {
                    *xv += a;
                }
                m.apply_norm(&x[t * d..(t + 1) * d], &layer.ffn_norm, &mut h[t * d..(t + 1) * d], backend, policy);
            }

            match &layer.mlp {
                BlockMlp::Dense(mlp) => {
                    let hid = mlp.w_gate.rows;
                    let mut a = vec![0f32; b * hid];
                    matmul_tensor(backend, &mlp.w_gate, &h, b, &mut a, policy, &mut sbuf);
                    match c.activation {
                        ActivationKind::SwiGlu => {
                            if let Some(w_up) = &mlp.w_up {
                                let mut up = vec![0f32; b * hid];
                                matmul_tensor(backend, w_up, &h, b, &mut up, policy, &mut sbuf);
                                backend.silu_mul_inplace(&mut a, &up);
                            }
                        }
                        ActivationKind::GeGlu => {
                            if let Some(w_up) = &mlp.w_up {
                                let mut up = vec![0f32; b * hid];
                                matmul_tensor(backend, w_up, &h, b, &mut up, policy, &mut sbuf);
                                for (av, &bv) in a.iter_mut().zip(&up) {
                                    *av = gelu_tanh(*av) * bv;
                                }
                            }
                        }
                        ActivationKind::Relu2 => backend.relu2_inplace(&mut a),
                    }
                    matmul_tensor(backend, &mlp.w_down, &a, b, &mut ffn_out, policy, &mut sbuf);
                }
                BlockMlp::Moe(mo) => {
                    let ne = mo.experts.len();
                    let k_top = c.n_experts_active.clamp(1, ne);
                    let mut raw = vec![0f32; b * ne];
                    matmul_tensor(backend, &mo.router, &h, b, &mut raw, policy, &mut sbuf);
                    ffn_out.fill(0.0);
                    let mut no_probe = None;
                    let mut exp_buf = vec![0f32; d];
                    for t in 0..b {
                        let hr = &h[t * d..(t + 1) * d];
                        let dst = &mut ffn_out[t * d..(t + 1) * d];
                        if let Some(sh) = &mo.shared {
                            self.apply_mlp_single(sh, i, hr, dst, Site::FfnHidden(i), ExtSite::FfnGained(i), None, &mut no_probe, &mut sbuf);
                        }
                        let mut probs = raw[t * ne..(t + 1) * ne].to_vec();
                        backend.softmax_inplace(&mut probs);
                        let top = top_k_idx(&probs, k_top);
                        let s = top.iter().map(|&e| probs[e]).sum::<f32>().max(1e-9);
                        for e in top {
                            let w = probs[e] / s;
                            self.apply_mlp_single(&mo.experts[e], i, hr, &mut exp_buf, Site::ExpertHidden(i, e), ExtSite::ExpertGained(i, e), None, &mut no_probe, &mut sbuf);
                            for (o, &v) in dst.iter_mut().zip(&exp_buf) {
                                *o += v * w;
                            }
                        }
                    }
                }
            }

            for t in 0..b {
                let fo = &mut ffn_out[t * d..(t + 1) * d];
                if let Some(pn) = &layer.post_ffn_norm {
                    let mut tmp = vec![0f32; d];
                    m.apply_norm(fo, pn, &mut tmp, backend, policy);
                    fo.copy_from_slice(&tmp);
                }
                for (xv, &fv) in x[t * d..(t + 1) * d].iter_mut().zip(fo.iter()) {
                    *xv += fv;
                }
            }
        }

        if compute_final_logits {
            let last_x = &x[(b - 1) * d..b * d];
            let mut fh = vec![0f32; d];
            m.apply_norm(last_x, &m.final_norm, &mut fh, backend, policy);
            m.classify_into(&fh, &mut self.logits, backend, policy, &mut sbuf);
        }
        self.pos += b;
    }

    /// Coalesced continuous-batching decode step across `B` concurrent Transformer sessions
    /// sharing one `StandardTransformerArch`, each at its own independent `pos` and KV cache.
    pub fn step_batch(sessions: &mut [&mut TransformerSession], tokens: &[u32]) {
        assert_eq!(sessions.len(), tokens.len(), "step_batch sessions/tokens length mismatch");
        let b = sessions.len();
        if b == 0 {
            return;
        }
        let can_batch = b >= 2 && {
            let m0 = &sessions[0].model;
            sessions.iter().all(|s| {
                Arc::ptr_eq(&s.model, m0)
                    && s.policy == ExecutionPolicy::Fast
                    && s.probe.is_none()
                    && s.adapters.is_empty()
            })
        };
        if !can_batch {
            for (s, &tok) in sessions.iter_mut().zip(tokens) {
                s.step(tok);
            }
            return;
        }

        let m = sessions[0].model.clone();
        let c = &m.cfg;
        let backend = sessions[0].backend.clone();
        let policy = ExecutionPolicy::Fast;
        let (d, qd, kvd, hd, nh, nkv) = (c.dim, c.q_dim(), c.kv_dim(), c.head_dim, c.n_heads, c.n_kv_heads);
        let kv_mul = nh / nkv;
        let half = m.rope_inv_freq.len();
        let mut sbuf = Vec::new();

        for (s, &tok) in sessions.iter().zip(tokens) {
            assert!(s.pos < s.cap, "context full ({} tokens)", s.cap);
            assert!((tok as usize) < c.vocab_size, "token {tok} out of vocabulary");
        }

        let mut x = vec![0f32; b * d];
        for (bi, &tok) in tokens.iter().enumerate() {
            let row = &mut x[bi * d..(bi + 1) * d];
            m.tok_emb.dequantize_row(tok as usize, row);
            if c.embed_scale != 1.0 {
                for v in row.iter_mut() {
                    *v *= c.embed_scale;
                }
            }
        }

        let mut h = vec![0f32; b * d];
        let mut q = vec![0f32; b * qd];
        let mut k = vec![0f32; b * kvd];
        let mut v = vec![0f32; b * kvd];
        let mut y = vec![0f32; b * qd];
        let mut attn_out = vec![0f32; b * d];
        let mut ffn_out = vec![0f32; b * d];
        let mut cos = vec![0f32; half];
        let mut sin = vec![0f32; half];
        let mut sc = Vec::new();

        for (i, layer) in m.layers.iter().enumerate() {
            for bi in 0..b {
                m.apply_norm(&x[bi * d..(bi + 1) * d], &layer.attn_norm, &mut h[bi * d..(bi + 1) * d], backend.as_ref(), policy);
            }
            matmul_tensor(backend.as_ref(), &layer.wq, &h, b, &mut q, policy, &mut sbuf);
            matmul_tensor(backend.as_ref(), &layer.wk, &h, b, &mut k, policy, &mut sbuf);
            matmul_tensor(backend.as_ref(), &layer.wv, &h, b, &mut v, policy, &mut sbuf);

            for bi in 0..b {
                let qr = &mut q[bi * qd..(bi + 1) * qd];
                let kr = &mut k[bi * kvd..(bi + 1) * kvd];
                let vr = &mut v[bi * kvd..(bi + 1) * kvd];
                add_bias(qr, layer.bq.as_deref());
                add_bias(kr, layer.bk.as_deref());
                add_bias(vr, layer.bv.as_deref());
                if let Some(qn) = &layer.q_norm {
                    for qh in qr.chunks_exact_mut(hd) {
                        m.apply_head_norm(qh, qn, backend.as_ref(), policy);
                    }
                }
                if let Some(kn) = &layer.k_norm {
                    for kh in kr.chunks_exact_mut(hd) {
                        m.apply_head_norm(kh, kn, backend.as_ref(), policy);
                    }
                }
                let pos = sessions[bi].pos;
                for j in 0..half {
                    let ang = pos as f32 * m.rope_inv_freq[j];
                    cos[j] = ang.cos();
                    sin[j] = ang.sin();
                }
                backend.rope_inplace(qr, hd, &cos, &sin, c.rope_style);
                backend.rope_inplace(kr, hd, &cos, &sin, c.rope_style);

                let kv = sessions[bi].states[i].as_kv_mut().unwrap();
                kv.push(kr, vr);

                let len = pos + 1;
                let start = if layer.window > 0 && len > layer.window { len - layer.window } else { 0 };
                let n = len - start;
                if sc.len() < n {
                    sc.resize(n, 0.0);
                }
                let yr = &mut y[bi * qd..(bi + 1) * qd];
                for hh in 0..nh {
                    let g = hh / kv_mul;
                    let s = &mut sc[..n];
                    kv.k_scores(g, start, len, &qr[hh * hd..(hh + 1) * hd], s, backend.as_ref(), policy);
                    for sv in s.iter_mut() {
                        *sv *= c.attn_scale;
                        if let Some(cap) = c.attn_softcap {
                            *sv = cap * (*sv / cap).tanh();
                        }
                    }
                    backend.softmax_inplace(s);
                    kv.v_weighted_sum(g, start, len, s, &mut yr[hh * hd..(hh + 1) * hd], backend.as_ref(), policy);
                }
            }

            matmul_tensor(backend.as_ref(), &layer.wo, &y, b, &mut attn_out, policy, &mut sbuf);
            for bi in 0..b {
                let ao = &mut attn_out[bi * d..(bi + 1) * d];
                add_bias(ao, layer.bo.as_deref());
                if let Some(pn) = &layer.post_attn_norm {
                    let mut tmp = vec![0f32; d];
                    m.apply_norm(ao, pn, &mut tmp, backend.as_ref(), policy);
                    ao.copy_from_slice(&tmp);
                }
                for (xv, &a) in x[bi * d..(bi + 1) * d].iter_mut().zip(ao.iter()) {
                    *xv += a;
                }
                m.apply_norm(&x[bi * d..(bi + 1) * d], &layer.ffn_norm, &mut h[bi * d..(bi + 1) * d], backend.as_ref(), policy);
            }

            match &layer.mlp {
                BlockMlp::Dense(mlp) => {
                    let hid = mlp.w_gate.rows;
                    let mut a = vec![0f32; b * hid];
                    matmul_tensor(backend.as_ref(), &mlp.w_gate, &h, b, &mut a, policy, &mut sbuf);
                    match c.activation {
                        ActivationKind::SwiGlu => {
                            if let Some(w_up) = &mlp.w_up {
                                let mut up = vec![0f32; b * hid];
                                matmul_tensor(backend.as_ref(), w_up, &h, b, &mut up, policy, &mut sbuf);
                                backend.silu_mul_inplace(&mut a, &up);
                            }
                        }
                        ActivationKind::GeGlu => {
                            if let Some(w_up) = &mlp.w_up {
                                let mut up = vec![0f32; b * hid];
                                matmul_tensor(backend.as_ref(), w_up, &h, b, &mut up, policy, &mut sbuf);
                                for (av, &bv) in a.iter_mut().zip(&up) {
                                    *av = gelu_tanh(*av) * bv;
                                }
                            }
                        }
                        ActivationKind::Relu2 => backend.relu2_inplace(&mut a),
                    }
                    matmul_tensor(backend.as_ref(), &mlp.w_down, &a, b, &mut ffn_out, policy, &mut sbuf);
                }
                BlockMlp::Moe(mo) => {
                    let ne = mo.experts.len();
                    let k_top = c.n_experts_active.clamp(1, ne);
                    let mut raw = vec![0f32; b * ne];
                    matmul_tensor(backend.as_ref(), &mo.router, &h, b, &mut raw, policy, &mut sbuf);
                    ffn_out.fill(0.0);
                    let mut no_probe = None;
                    let mut exp_buf = vec![0f32; d];
                    for bi in 0..b {
                        let hr = &h[bi * d..(bi + 1) * d];
                        let dst = &mut ffn_out[bi * d..(bi + 1) * d];
                        if let Some(sh) = &mo.shared {
                            sessions[bi].apply_mlp_single(sh, i, hr, dst, Site::FfnHidden(i), ExtSite::FfnGained(i), None, &mut no_probe, &mut sbuf);
                        }
                        let mut probs = raw[bi * ne..(bi + 1) * ne].to_vec();
                        backend.softmax_inplace(&mut probs);
                        let top = top_k_idx(&probs, k_top);
                        let s = top.iter().map(|&e| probs[e]).sum::<f32>().max(1e-9);
                        for e in top {
                            let w = probs[e] / s;
                            sessions[bi].apply_mlp_single(&mo.experts[e], i, hr, &mut exp_buf, Site::ExpertHidden(i, e), ExtSite::ExpertGained(i, e), None, &mut no_probe, &mut sbuf);
                            for (o, &v) in dst.iter_mut().zip(&exp_buf) {
                                *o += v * w;
                            }
                        }
                    }
                }
            }

            for bi in 0..b {
                let fo = &mut ffn_out[bi * d..(bi + 1) * d];
                if let Some(pn) = &layer.post_ffn_norm {
                    let mut tmp = vec![0f32; d];
                    m.apply_norm(fo, pn, &mut tmp, backend.as_ref(), policy);
                    fo.copy_from_slice(&tmp);
                }
                for (xv, &fv) in x[bi * d..(bi + 1) * d].iter_mut().zip(fo.iter()) {
                    *xv += fv;
                }
            }
        }

        // 3. Final norm + batched classifier across all B sessions.
        for bi in 0..b {
            m.apply_norm(&x[bi * d..(bi + 1) * d], &m.final_norm, &mut h[bi * d..(bi + 1) * d], backend.as_ref(), policy);
        }
        let head = m.lm_head.as_ref().unwrap_or(&m.tok_emb);
        let vocab = c.vocab_size;
        let mut all_logits = vec![0f32; b * vocab];
        matmul_tensor(backend.as_ref(), head, &h, b, &mut all_logits, policy, &mut sbuf);
        if let Some(cap) = c.final_softcap {
            for v in &mut all_logits {
                *v = cap * (*v / cap).tanh();
            }
        }
        for bi in 0..b {
            sessions[bi].logits.copy_from_slice(&all_logits[bi * vocab..(bi + 1) * vocab]);
            sessions[bi].pos += 1;
        }
    }
}

impl ArchSession for TransformerSession {
    fn pos(&self) -> usize {
        self.pos
    }
    fn capacity(&self) -> usize {
        self.cap
    }
    fn logits(&self) -> &[f32] {
        &self.logits
    }

    fn prefill(&mut self, tokens: &[u32]) -> &[f32] {
        if tokens.is_empty() {
            return &self.logits;
        }
        assert!(self.pos + tokens.len() <= self.cap, "context full ({} tokens)", self.cap);
        if self.policy == ExecutionPolicy::ParityStrict || tokens.len() < 2 || self.probe.is_some() || !self.adapters.is_empty() {
            for &t in tokens {
                self.step(t);
            }
            return &self.logits;
        }
        const CHUNK: usize = 64;
        let mut off = 0;
        while off < tokens.len() {
            let end = (off + CHUNK).min(tokens.len());
            self.prefill_chunk(&tokens[off..end], end == tokens.len());
            off = end;
        }
        &self.logits
    }

    fn step(&mut self, tok: u32) -> &[f32] {
        let m = self.model.clone();
        let c = &m.cfg;
        assert!(self.pos < self.cap, "context full ({} tokens)", self.cap);
        assert!((tok as usize) < c.vocab_size, "token {tok} out of vocabulary");
        let backend = self.backend.clone();
        let policy = self.policy;
        let (d, qd, kvd, hd, nh, nkv) = (c.dim, c.q_dim(), c.kv_dim(), c.head_dim, c.n_heads, c.n_kv_heads);
        let kv_mul = nh / nkv;
        let pos = self.pos;

        let mut probe = self.probe.take();
        if let Some(p) = probe.as_deref_mut() {
            p.begin(pos, tok);
        }

        let mut sbuf = Vec::new();
        let mut x = vec![0f32; d];
        m.tok_emb.dequantize_row(tok as usize, &mut x);
        if c.embed_scale != 1.0 {
            for v in &mut x {
                *v *= c.embed_scale;
            }
        }
        tap_t!(probe, Site::Embed, pos, &mut x);

        let mut h = vec![0f32; d];
        let mut q = vec![0f32; qd];
        let mut k = vec![0f32; kvd];
        let mut v = vec![0f32; kvd];
        let mut y = vec![0f32; qd];
        let mut attn_out = vec![0f32; d];
        let mut ffn_out = vec![0f32; d];
        let half = m.rope_inv_freq.len();
        let cos: Vec<f32> = (0..half).map(|j| (pos as f32 * m.rope_inv_freq[j]).cos()).collect();
        let sin: Vec<f32> = (0..half).map(|j| (pos as f32 * m.rope_inv_freq[j]).sin()).collect();

        for (i, layer) in m.layers.iter().enumerate() {
            tap_t!(probe, Site::ResidPre(i), pos, &mut x);
            m.apply_norm(&x, &layer.attn_norm, &mut h, backend.as_ref(), policy);

            matvec_tensor(backend.as_ref(), &layer.wq, &h, &mut q, policy, &mut sbuf);
            matvec_tensor(backend.as_ref(), &layer.wk, &h, &mut k, policy, &mut sbuf);
            matvec_tensor(backend.as_ref(), &layer.wv, &h, &mut v, policy, &mut sbuf);
            add_bias(&mut q, layer.bq.as_deref());
            add_bias(&mut k, layer.bk.as_deref());
            add_bias(&mut v, layer.bv.as_deref());
            if !self.adapters.is_empty() {
                self.adapters.apply_delta(i, "q_proj", &h, &mut q);
                self.adapters.apply_delta(i, "k_proj", &h, &mut k);
                self.adapters.apply_delta(i, "v_proj", &h, &mut v);
            }

            if let Some(qn) = &layer.q_norm {
                for qh in q.chunks_exact_mut(hd) {
                    m.apply_head_norm(qh, qn, backend.as_ref(), policy);
                }
            }
            if let Some(kn) = &layer.k_norm {
                for kh in k.chunks_exact_mut(hd) {
                    m.apply_head_norm(kh, kn, backend.as_ref(), policy);
                }
            }
            backend.rope_inplace(&mut q, hd, &cos, &sin, c.rope_style);
            backend.rope_inplace(&mut k, hd, &cos, &sin, c.rope_style);
            self.states[i].as_kv_mut().unwrap().push(&k, &v);

            let t_len = pos + 1;
            let start = if layer.window > 0 && t_len > layer.window { t_len - layer.window } else { 0 };
            let n = t_len - start;
            let mut sc = vec![0f32; n];
            let kv = self.states[i].as_kv().unwrap();
            for hh in 0..nh {
                let g = hh / kv_mul;
                kv.k_scores(g, start, t_len, &q[hh * hd..(hh + 1) * hd], &mut sc, backend.as_ref(), policy);
                for sv in &mut sc {
                    *sv *= c.attn_scale;
                    if let Some(cap) = c.attn_softcap {
                        *sv = cap * (*sv / cap).tanh();
                    }
                }
                backend.softmax_inplace(&mut sc);
                tap_t!(probe, Site::AttnPattern(i, hh), pos, &mut sc);
                kv.v_weighted_sum(g, start, t_len, &sc, &mut y[hh * hd..(hh + 1) * hd], backend.as_ref(), policy);
                tap_t_ext!(probe, ExtSite::HeadOut(i, hh), pos, &mut y[hh * hd..(hh + 1) * hd]);
            }

            matvec_tensor(backend.as_ref(), &layer.wo, &y, &mut attn_out, policy, &mut sbuf);
            add_bias(&mut attn_out, layer.bo.as_deref());
            if !self.adapters.is_empty() {
                self.adapters.apply_delta(i, "o_proj", &y, &mut attn_out);
            }
            if let Some(pn) = &layer.post_attn_norm {
                let mut tmp = vec![0f32; d];
                m.apply_norm(&attn_out, pn, &mut tmp, backend.as_ref(), policy);
                attn_out.copy_from_slice(&tmp);
            }
            tap_t!(probe, Site::AttnOut(i), pos, &mut attn_out);
            for (xv, &ao) in x.iter_mut().zip(&attn_out) {
                *xv += ao;
            }
            tap_t!(probe, Site::ResidMid(i), pos, &mut x);

            m.apply_norm(&x, &layer.ffn_norm, &mut h, backend.as_ref(), policy);
            match &layer.mlp {
                BlockMlp::Dense(mlp) => {
                    self.apply_mlp_single(mlp, i, &h, &mut ffn_out, Site::FfnHidden(i), ExtSite::FfnGained(i), None, &mut probe, &mut sbuf);
                }
                BlockMlp::Moe(mo) => {
                    let ne = mo.experts.len();
                    let k_top = c.n_experts_active.clamp(1, ne);
                    let mut raw = vec![0f32; ne];
                    matvec_tensor(backend.as_ref(), &mo.router, &h, &mut raw, policy, &mut sbuf);
                    tap_t!(probe, Site::Router(i), pos, &mut raw);
                    let mut probs = raw;
                    backend.softmax_inplace(&mut probs);
                    let top = top_k_idx(&probs, k_top);
                    let s = top.iter().map(|&e| probs[e]).sum::<f32>().max(1e-9);
                    let weights: Vec<f32> = top.iter().map(|&e| probs[e] / s).collect();
                    if let Some(p) = probe.as_deref_mut() {
                        p.record(Site::RouterTopK(i), || top.iter().map(|&e| e as f32).chain(weights.iter().copied()).collect());
                        p.record_ext(ExtSite::ExpertGates(i), || {
                            let mut g = vec![0f32; ne];
                            for (&e, &w) in top.iter().zip(&weights) {
                                g[e] += w;
                            }
                            g
                        });
                    }
                    if let Some(sh) = &mo.shared {
                        self.apply_mlp_single(sh, i, &h, &mut ffn_out, Site::FfnHidden(i), ExtSite::FfnGained(i), None, &mut probe, &mut sbuf);
                    } else {
                        ffn_out.fill(0.0);
                    }
                    let mut exp_buf = vec![0f32; d];
                    for (&e, &w) in top.iter().zip(&weights) {
                        let pfx = format!("experts.{e}");
                        self.apply_mlp_single(&mo.experts[e], i, &h, &mut exp_buf, Site::ExpertHidden(i, e), ExtSite::ExpertGained(i, e), Some(&pfx), &mut probe, &mut sbuf);
                        for (o, &v) in ffn_out.iter_mut().zip(&exp_buf) {
                            *o += v * w;
                        }
                    }
                }
            }
            if let Some(pn) = &layer.post_ffn_norm {
                let mut tmp = vec![0f32; d];
                m.apply_norm(&ffn_out, pn, &mut tmp, backend.as_ref(), policy);
                ffn_out.copy_from_slice(&tmp);
            }
            tap_t!(probe, Site::FfnOut(i), pos, &mut ffn_out);
            for (xv, &fo) in x.iter_mut().zip(&ffn_out) {
                *xv += fo;
            }
            tap_t!(probe, Site::ResidPost(i), pos, &mut x);
        }

        m.apply_norm(&x, &m.final_norm, &mut h, backend.as_ref(), policy);
        tap_t!(probe, Site::FinalNorm, pos, &mut h);
        m.classify_into(&h, &mut self.logits, backend.as_ref(), policy, &mut sbuf);
        tap_t!(probe, Site::Logits, pos, &mut self.logits);
        if let Some(p) = probe.as_deref_mut() {
            p.finish_step();
        }
        self.probe = probe;
        self.pos += 1;
        &self.logits
    }

    fn truncate(&mut self, n: usize) {
        if n >= self.pos {
            return;
        }
        for st in &mut self.states {
            st.truncate(n);
        }
        self.pos = n;
    }

    fn shift(&mut self, keep: usize, drop: usize) {
        if drop == 0 || keep + drop >= self.pos {
            return;
        }
        for st in &mut self.states {
            st.shift(keep, drop);
        }
        self.pos -= drop;
    }

    fn reset(&mut self) {
        self.pos = 0;
        for st in &mut self.states {
            st.clear();
        }
    }

    fn fork_boxed(&self) -> Option<Box<dyn ArchSession>> {
        Some(Box::new(self.fork()))
    }

    fn set_policy(&mut self, policy: ExecutionPolicy) {
        self.policy = policy;
    }

    fn policy(&self) -> ExecutionPolicy {
        self.policy
    }

    fn set_probe(&mut self, probe: Option<Probe>) -> bool {
        self.probe = probe.map(|p| Box::new(ProbeState::new(p)));
        true
    }

    fn take_trace(&mut self) -> Trace {
        self.probe.as_deref_mut().map(|p| std::mem::take(&mut p.trace)).unwrap_or_default()
    }

    fn cow_stats(&self) -> (usize, usize) {
        self.states.iter().fold((0, 0), |(t, s), st| {
            let (p, sh) = st.page_counts();
            (t + p, s + sh)
        })
    }

    fn resident_bytes(&self) -> usize {
        let kv: usize = self.states.iter().map(LayerState::resident_bytes).sum();
        kv + self.logits.capacity() * 4 + self.probe.as_deref().map_or(0, |p| p.trace.bytes())
    }

    fn unique_state_bytes(&self) -> usize {
        self.states.iter().map(LayerState::unique_bytes).sum()
    }
}
