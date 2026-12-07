//! `LainModelConfig` (mirrors the dataclass in `reference/lain_model.py`) and the
//! `models/<id>/config.json` envelope written by `export_to_safetensors.py`.

use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::BTreeMap;

fn d_true() -> bool {
    true
}
fn d_theta() -> f32 {
    10000.0
}
fn d_eps() -> f32 {
    1e-5
}
fn d_swiglu() -> String {
    "swiglu".into()
}
fn d_gqa() -> String {
    "gqa".into()
}
fn d_pareto() -> String {
    "pareto4".into()
}
fn d_four() -> usize {
    4
}
fn d_g32() -> usize {
    32
}
fn d_one() -> f64 {
    1.0
}
fn d_seq() -> usize {
    512
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelConfig {
    #[serde(default)]
    pub name: String,
    #[serde(default = "d_gqa")]
    pub arch_type: String,
    pub dim: usize,
    #[serde(default)]
    pub hidden_dim: usize,
    pub n_layers: usize,
    pub n_heads: usize,
    pub n_kv_heads: usize,
    pub vocab_size: usize,
    #[serde(default = "d_seq")]
    pub seq_len: usize,
    #[serde(default = "d_true")]
    pub tied_emb: bool,
    #[serde(default = "d_theta")]
    pub rope_theta: f32,
    #[serde(default = "d_eps")]
    pub rms_eps: f32,
    #[serde(default)]
    pub dropout: f64,
    #[serde(default)]
    pub n_experts: usize,
    #[serde(default)]
    pub n_experts_active: usize,
    #[serde(default)]
    pub moe_hidden_dim: usize,
    #[serde(default)]
    pub shared_hidden_dim: usize,
    #[serde(default)]
    pub router_bias: bool,
    #[serde(default)]
    pub qat_q4: bool,
    #[serde(default)]
    pub qat_kv_int8: bool,
    #[serde(default = "d_swiglu")]
    pub ffn_type: String,
    #[serde(default = "d_four")]
    pub qat_bits_attn: usize,
    #[serde(default = "d_four")]
    pub qat_bits_ffn: usize,
    #[serde(default = "d_g32")]
    pub qat_group_size: usize,
    #[serde(default = "d_pareto")]
    pub q2_alphabet: String,
    #[serde(default)]
    pub kv_sliding_window: i64,
    #[serde(default = "d_four")]
    pub kv_global_period: usize,
    #[serde(default = "d_one")]
    pub partial_rope_frac: f64,
    #[serde(default)]
    pub value_residual: bool,
    #[serde(default)]
    pub parallel_attn_ffn: bool,
    #[serde(default)]
    pub sparse_block_size: usize,
    #[serde(default)]
    pub sparse_max_active: usize,
    #[serde(default)]
    pub sparse_l1_weight: f64,
    #[serde(default)]
    pub sparse_schedule: String,
    #[serde(default)]
    pub qk_norm: bool,
    #[serde(default)]
    pub qk_norm_scalar: bool,
    #[serde(default)]
    pub unet_skips: bool,
    #[serde(default)]
    pub x0_residual: bool,
    #[serde(default)]
    pub ternary_scalefree: bool,
    #[serde(default)]
    pub router_logit_bias: bool,
    #[serde(default)]
    pub router_qat_q4: bool,
    #[serde(default)]
    pub emb_factor_dim: usize,
    #[serde(default)]
    pub ternary_qk: bool,
    #[serde(default)]
    pub act_bf8_qat: bool,
    #[serde(default)]
    pub stochastic_topk: String,
    #[serde(default)]
    pub hot_vocab_rows: usize,
    /// Fields this build does not know. A truthy one may change the forward pass, so the
    /// loader reports it instead of ignoring it.
    #[serde(flatten)]
    pub extra: BTreeMap<String, Value>,
}

impl ModelConfig {
    pub fn head_dim(&self) -> usize {
        self.dim / self.n_heads
    }
    pub fn kv_dim(&self) -> usize {
        self.n_kv_heads * self.head_dim()
    }
    /// `round(head_dim * partial_rope_frac) & ~1`, clamped to `[2, head_dim]`.
    /// Python's `round` is half-to-even.
    pub fn rope_dim(&self) -> usize {
        let hd = self.head_dim();
        let rd = (hd as f64 * self.partial_rope_frac).round_ties_even() as i64;
        ((rd & !1).min(hd as i64)).max(2) as usize
    }
    pub fn is_moe(&self) -> bool {
        self.arch_type == "rdram-moe"
    }
    /// Layers with `(idx % period) == period - 1` attend globally; so does every layer when
    /// the sliding window is off.
    pub fn layer_window(&self, layer: usize) -> usize {
        let period = self.kv_global_period.max(1);
        if self.kv_sliding_window <= 0 || layer % period == period - 1 {
            0
        } else {
            self.kv_sliding_window as usize
        }
    }
    pub fn n_unet_skips(&self) -> usize {
        if self.unet_skips {
            self.n_layers / 2
        } else {
            0
        }
    }
    /// Unknown config fields carrying a non-default-looking value.
    pub fn unknown_truthy_fields(&self) -> Vec<String> {
        self.extra
            .iter()
            .filter(|(_, v)| match v {
                Value::Null => false,
                Value::Bool(b) => *b,
                Value::Number(n) => n.as_f64().map(|x| x != 0.0).unwrap_or(true),
                Value::String(s) => !s.is_empty(),
                Value::Array(a) => !a.is_empty(),
                Value::Object(o) => !o.is_empty(),
            })
            .map(|(k, _)| k.clone())
            .collect()
    }
}

/// `models/<id>/config.json`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelMeta {
    #[serde(default)]
    pub id: String,
    #[serde(default)]
    pub display_name: Option<String>,
    #[serde(default)]
    pub family: Option<String>,
    #[serde(default)]
    pub stage: Option<String>,
    #[serde(default)]
    pub param_count: Option<u64>,
    #[serde(default)]
    pub trunk_param_count: Option<u64>,
    #[serde(default)]
    pub n64_tps: Option<f64>,
    #[serde(default)]
    pub rdram_mb: Option<f64>,
    #[serde(default)]
    pub val_ce: Option<f64>,
    #[serde(default)]
    pub plain_lain_ce: Option<f64>,
    #[serde(default)]
    pub notes: Option<String>,
    pub model_config: ModelConfig,
    #[serde(default)]
    pub tensor_keys: Vec<String>,
}
