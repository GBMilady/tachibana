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

/// Detected precision and quantization capabilities of a model checkpoint.
///
/// QAT-trained and scale-free ternary checkpoints store STE shadow weights in `model.safetensors`,
/// not a valid full-precision model; full-precision comparisons require a genuine FP32 model
/// (either linked via `fp_counterpart` or selected explicitly alongside the quantized model).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PrecisionCapabilities {
    /// Native runtime precision (`"n64"` for QAT/hardware-quantized models, `"fp32"` for full-precision).
    pub native_quant: String,
    /// Human-readable quantization scheme (e.g. `"T3-SF + BF8 + KV8"`, `"T3-g64 + KV8"`, `"FP32"`).
    pub quant_scheme: String,
    /// Whether the checkpoint was trained with quantization-aware training (STE fake-quant).
    pub is_qat_trained: bool,
    /// Whether the checkpoint uses scale-free ternary weights (`{-1, 0, +1}` with no per-group scale).
    pub is_scalefree_ternary: bool,
    /// Whether native full-precision FP32 inference is valid for this checkpoint.
    pub supports_fp32: bool,
    /// Whether N64-QAT / quantized inference is valid for this checkpoint.
    pub supports_n64: bool,
    /// Valid inference precisions for this checkpoint (`["n64"]` or `["fp32", "n64"]`).
    pub supported_precisions: Vec<String>,
    /// Whether a same-model FP32 vs N64 comparison is scientifically valid on this checkpoint.
    pub can_compare_fp32_same_model: bool,
    /// Optional ID of a paired full-precision model in the same library for honest quant comparison.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fp_counterpart: Option<String>,
    /// Advisory note surfaced in UI/API when full-precision inference is unavailable on this checkpoint.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub note: Option<String>,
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
    /// Detect this checkpoint's native precision, quantization scheme, and valid inference modes.
    pub fn precision_capabilities(&self, fp_counterpart: Option<String>) -> PrecisionCapabilities {
        let is_scalefree_ternary = self.ternary_scalefree;
        let is_qat_trained = self.qat_q4 || is_scalefree_ternary || self.act_bf8_qat || self.router_qat_q4 || self.ternary_qk;
        let mut parts: Vec<String> = Vec::new();
        if is_qat_trained {
            if self.q2_alphabet == "ternary3" && self.qat_bits_ffn == 2 {
                parts.push(if is_scalefree_ternary { "T3-SF".into() } else { format!("T3-g{}", self.qat_group_size) });
            } else if self.qat_q4 {
                parts.push(format!("Q{}-g{}", self.qat_bits_ffn.max(self.qat_bits_attn), self.qat_group_size));
            }
            if self.act_bf8_qat {
                parts.push("BF8".into());
            }
            if self.qat_kv_int8 {
                parts.push("KV8".into());
            }
        }
        let quant_scheme = if parts.is_empty() { "FP32".to_string() } else { parts.join(" + ") };
        if is_qat_trained {
            let note = if is_scalefree_ternary {
                format!(
                    "Scale-free ternary QAT checkpoint ({quant_scheme}). Native inference runs in N64-QAT only — unquantized STE shadow weights are not a full-precision model; pair with a full-precision FP32 model to compare quantization."
                )
            } else {
                format!(
                    "QAT-trained quantized checkpoint ({quant_scheme}). Native inference runs in N64-QAT only; pair with a full-precision FP32 model for quantization comparisons."
                )
            };
            PrecisionCapabilities {
                native_quant: "n64".into(),
                quant_scheme,
                is_qat_trained: true,
                is_scalefree_ternary,
                supports_fp32: false,
                supports_n64: true,
                supported_precisions: vec!["n64".into()],
                can_compare_fp32_same_model: false,
                fp_counterpart,
                note: Some(note),
            }
        } else {
            PrecisionCapabilities {
                native_quant: "fp32".into(),
                quant_scheme,
                is_qat_trained: false,
                is_scalefree_ternary: false,
                supports_fp32: true,
                supports_n64: true,
                supported_precisions: vec!["fp32".into(), "n64".into()],
                can_compare_fp32_same_model: true,
                fp_counterpart,
                note: None,
            }
        }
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
    #[serde(default)]
    pub fp_counterpart: Option<String>,
    pub model_config: ModelConfig,
    #[serde(default)]
    pub tensor_keys: Vec<String>,
}

#[cfg(test)]
mod tests {
    use super::*;

    fn base_cfg() -> ModelConfig {
        serde_json::from_value(serde_json::json!({
            "dim": 320,
            "hidden_dim": 640,
            "n_layers": 8,
            "n_heads": 5,
            "n_kv_heads": 1,
            "vocab_size": 1024
        }))
        .unwrap()
    }

    #[test]
    fn detects_scalefree_qat_vs_standard_qat_vs_fp32_capabilities() {
        let fp = base_cfg().precision_capabilities(None);
        assert_eq!(fp.native_quant, "fp32");
        assert!(fp.supports_fp32);
        assert!(fp.can_compare_fp32_same_model);
        assert_eq!(fp.quant_scheme, "FP32");

        let mut sf = base_cfg();
        sf.qat_q4 = true;
        sf.qat_bits_ffn = 2;
        sf.q2_alphabet = "ternary3".into();
        sf.ternary_scalefree = true;
        sf.act_bf8_qat = true;
        sf.qat_kv_int8 = true;
        let sf_caps = sf.precision_capabilities(Some("fp32-baseline".into()));
        assert_eq!(sf_caps.native_quant, "n64");
        assert!(!sf_caps.supports_fp32);
        assert!(sf_caps.is_scalefree_ternary);
        assert!(!sf_caps.can_compare_fp32_same_model);
        assert_eq!(sf_caps.quant_scheme, "T3-SF + BF8 + KV8");
        assert_eq!(sf_caps.fp_counterpart.as_deref(), Some("fp32-baseline"));
        assert!(sf_caps.note.as_deref().unwrap().contains("Scale-free ternary"));
    }
}
