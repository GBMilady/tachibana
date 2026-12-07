//! The component map: which tensors each `QuantPlan` switch covers, what quantizer they
//! were trained under, bits per weight and N64 bytes. It must match training, and
//! `tests/precision.rs` pins it against the reference.
//!
//! | `QuantPlan` field | What training quantizes | `reference/lain_model.py` |
//! |---|---|---|
//! | `emb` | `tok_emb` on the functional path, plus the `attn`-role modules `emb_proj` and an untied `wcls`, all at the attention bit width | `LainModel.forward` (`emb_w`, `proj_w`), `LainModel.__init__` (`emb_proj`, `wcls`) |
//! | `attn` | `wq wk wv wo` (role `attn`); with `ternary_qk`, `wq` / `wk` are role `attn_qk_t3`, a different quantizer | `set_qat`, `LainAttention.__init__` (`qk_qkw`) |
//! | `ffn` | FFN and routed-expert `w1` / `w2` (`w3`) at the FFN bit width; scale-free ternary is per-row `w1`, per-column `w2` and needs `expert_gain` | `set_qat`, `ReLU2FFN.__init__` |
//! | `anchor_shared` | the dense anchor spine and the MoE shared expert (role `shared`), attention bit width | `ReLU2FFN.__init__` (`akw`), `RdramMoE.__init__`, `set_qat` |
//! | `router` | Q4 on the router matrix, only with `router_qat_q4` | `RdramMoE.forward` |
//! | `act_bf8` | per-32 max-abs fake-quant on the input of every flagged linear; a no-op when the width is not a multiple of 32 | `QatLoraLinear.forward`, `fake_quant_act_g32_ste` |
//! | `kv_int8` | K and V after RoPE, one scale per head position | `LainAttention.forward`, `fake_quant_kv_int8_ste` |
//!
//! `emb`, `attn` and `anchor_shared` all read `cfg.qat_bits_attn` in the reference, so the
//! config alone cannot separate them; the plan can, because it switches weight sets per
//! tensor.
//!
//! The what-if roles (`Model::requantized`) are finer: attention is split into `attn_qk`
//! (`wq`, `wk`) and `attn_vo` (`wv`, `wo`).

use crate::chat::n64_kv_bytes;
use crate::config::ModelConfig;
use crate::model::{Ffn, Mixer, Model, QuantPlan};
use crate::quant::WeightQuant;
use serde::{Deserialize, Serialize};

/// The what-if roles, the granularity of `Requant`.
pub const WHATIF_ROLES: [&str; 6] = ["emb", "attn_qk", "attn_vo", "ffn", "anchor_shared", "router"];

/// The plan component a state-dict key belongs to; `None` for tensors no component covers
/// (norm weights, gains, biases).
pub fn role_of(key: &str) -> Option<&'static str> {
    whatif_role_of(key).map(|r| match r {
        "attn_qk" | "attn_vo" => "attn",
        other => other,
    })
}

/// The what-if role a state-dict key belongs to.
pub fn whatif_role_of(key: &str) -> Option<&'static str> {
    if matches!(key, "tok_emb.weight" | "emb_proj.weight" | "wcls.weight") {
        return Some("emb");
    }
    let rest = key.strip_prefix("layers.")?;
    let (_, tail) = rest.split_once('.')?;
    match tail {
        "attn.wq.weight" | "attn.wk.weight" => Some("attn_qk"),
        "attn.wv.weight" | "attn.wo.weight" => Some("attn_vo"),
        "ffn.w1.weight" | "ffn.w2.weight" | "ffn.w3.weight" => Some("ffn"),
        "ffn.anchor_w1.weight" | "ffn.anchor_w2.weight" => Some("anchor_shared"),
        "moe.router_w" => Some("router"),
        t if t.starts_with("moe.shared.w") && t.ends_with(".weight") => Some("anchor_shared"),
        t if t.starts_with("moe.experts.") && t.ends_with(".weight") && t.contains(".w") => Some("ffn"),
        _ => None,
    }
}

/// One weight matrix of a model.
#[derive(Debug, Clone, PartialEq)]
pub struct TensorInfo {
    /// The reference `state_dict` key.
    pub key: String,
    pub rows: usize,
    pub cols: usize,
    /// The quantizer it was loaded under (the trained one unless the model was requantized).
    pub quant: WeightQuant,
    /// An up projection (`w1`, `w3`) or a down projection (`w2`) of an FFN; `None` elsewhere.
    pub ffn_side: Option<FfnSide>,
    /// The FFN this belongs to has an `expert_gain` (it was trained scale-free).
    pub has_gain: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FfnSide {
    Up,
    Down,
}

/// Every weight matrix a plan component or what-if role covers, in `named_weights` order.
pub fn tensors(model: &Model) -> Vec<TensorInfo> {
    let t = |key: String, rows: usize, cols: usize, quant: WeightQuant| TensorInfo { key, rows, cols, quant, ffn_side: None, has_gain: false };
    let mut out = vec![t("tok_emb.weight".into(), model.cfg.vocab_size, model.embedding_dim(), model.emb_quant)];
    if let Some(p) = &model.emb_proj {
        out.push(t("emb_proj.weight".into(), p.rows, p.cols, p.quant));
    }
    if let Some(p) = &model.wcls {
        out.push(t("wcls.weight".into(), p.rows, p.cols, p.quant));
    }
    fn ffn(prefix: String, f: &Ffn, out: &mut Vec<TensorInfo>) {
        let mut push = |name: &str, l: &crate::model::Lin, side: Option<FfnSide>, gain: bool| out.push(TensorInfo { key: format!("{prefix}.{name}.weight"), rows: l.rows, cols: l.cols, quant: l.quant, ffn_side: side, has_gain: gain });
        match f {
            Ffn::Relu2(r) => {
                let g = r.gain.is_some();
                push("w1", &r.w1, Some(FfnSide::Up), g);
                push("w2", &r.w2, Some(FfnSide::Down), g);
                if let Some((a1, a2)) = &r.anchor {
                    push("anchor_w1", a1, Some(FfnSide::Up), false);
                    push("anchor_w2", a2, Some(FfnSide::Down), false);
                }
            }
            Ffn::Swiglu(s) => {
                push("w1", &s.w1, Some(FfnSide::Up), false);
                push("w2", &s.w2, Some(FfnSide::Down), false);
                push("w3", &s.w3, Some(FfnSide::Up), false);
            }
        }
    }
    for (i, l) in model.layers.iter().enumerate() {
        let p = format!("layers.{i}");
        for (name, lin) in [("wq", &l.wq), ("wk", &l.wk), ("wv", &l.wv), ("wo", &l.wo)] {
            out.push(t(format!("{p}.attn.{name}.weight"), lin.rows, lin.cols, lin.quant));
        }
        match &l.mixer {
            Mixer::Dense(f) => ffn(format!("{p}.ffn"), f, &mut out),
            Mixer::Moe(m) => {
                out.push(t(format!("{p}.moe.router_w"), m.router.rows, m.router.cols, m.router.quant));
                if let Some(s) = &m.shared {
                    ffn(format!("{p}.moe.shared"), s, &mut out);
                }
                for (e, x) in m.experts.iter().enumerate() {
                    ffn(format!("{p}.moe.experts.{e}"), x, &mut out);
                }
            }
        }
    }
    out
}

/// Storage bits per weight of a quantizer on the N64: the level bits plus one 16-bit scale
/// per group. It reproduces training's own figures (`estimate_hot_rdram_mib` in
/// `ablate_codesign.py`: Q4 4.25 at group 64 and 4.50 at group 32, ternary 2.25 at group
/// 64, 2.00 scale-free and for per-head ternary Q/K, whose scales fold away). An
/// unquantized tensor is stored as 16-bit floats (`qat_bits == 0` is "FP16" in the config).
pub fn bits_per_weight(q: WeightQuant) -> f64 {
    match q {
        WeightQuant::None => 16.0,
        WeightQuant::Q4(g) => 4.0 + 16.0 / g.max(1) as f64,
        WeightQuant::Pareto4(g) | WeightQuant::TernaryGroup(g) => 2.0 + 16.0 / g.max(1) as f64,
        WeightQuant::TernaryRow | WeightQuant::TernaryCol | WeightQuant::TernaryHead(_) => 2.0,
    }
}

/// What one plan component is on one model.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RoleInfo {
    pub role: String,
    /// Switching it changes something on this model.
    pub present: bool,
    /// The trained quantizer, or the distinct ones joined with `+`.
    pub quantizer: String,
    /// Set when the component mixes quantizers (attention on a `ternary_qk` model, the
    /// scale-free FFN's row / column pair).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mixed: Option<Vec<String>>,
    pub tensors: usize,
    pub weights: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bits_per_weight: Option<f64>,
    /// N64 bytes at that precision (KV: the INT8 cache at `seq_len`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bytes: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub note: Option<String>,
}

/// The seven plan components of a model, in `QuantPlan::COMPONENTS` order.
pub fn describe(model: &Model) -> Vec<RoleInfo> {
    let all = tensors(model);
    let mut out = Vec::new();
    for role in ["emb", "attn", "ffn", "anchor_shared", "router"] {
        let ts: Vec<&TensorInfo> = all.iter().filter(|t| role_of(&t.key) == Some(role)).collect();
        let mut labels: Vec<String> = Vec::new();
        for t in &ts {
            let l = t.quant.label();
            if !labels.contains(&l) {
                labels.push(l);
            }
        }
        let weights: u64 = ts.iter().map(|t| (t.rows * t.cols) as u64).sum();
        let bits: f64 = ts.iter().map(|t| (t.rows * t.cols) as f64 * bits_per_weight(t.quant)).sum();
        let present = ts.iter().any(|t| t.quant != WeightQuant::None);
        out.push(RoleInfo {
            role: role.to_string(),
            present,
            quantizer: if ts.is_empty() { "—".into() } else { labels.join("+") },
            mixed: (labels.len() > 1).then(|| labels.clone()),
            tensors: ts.len(),
            weights,
            bits_per_weight: (weights > 0).then(|| bits / weights as f64),
            bytes: (weights > 0).then(|| (bits / 8.0).ceil() as u64),
            note: match role {
                "emb" if !ts.is_empty() => Some("the whole table; the N64 keeps only hot_vocab_rows of it in RDRAM".into()),
                "router" if !ts.is_empty() && !present => Some("trained without router_qat_q4: the router stays FP".into()),
                _ => None,
            },
        });
    }
    out.push(RoleInfo {
        role: "act_bf8".into(),
        present: model.act_bf8,
        quantizer: if model.act_bf8 { "BF8-g32".into() } else { "—".into() },
        mixed: None,
        tensors: 0,
        weights: 0,
        bits_per_weight: model.act_bf8.then_some(8.0),
        bytes: None,
        note: (!model.act_bf8).then(|| "trained without act_bf8_qat: activations are not rounded".into()),
    });
    out.push(RoleInfo {
        role: "kv_int8".into(),
        present: true,
        quantizer: "INT8 per head-position".into(),
        mixed: None,
        tensors: 0,
        weights: 0,
        bits_per_weight: Some(8.0),
        bytes: Some(n64_kv_bytes(&model.cfg, model.cfg.seq_len) as u64),
        note: Some("bytes: the INT8 cache at seq_len, sliding layers holding their window".into()),
    });
    debug_assert_eq!(out.iter().map(|r| r.role.as_str()).collect::<Vec<_>>(), QuantPlan::COMPONENTS);
    out
}

/// The components whose switch changes something on this model.
pub fn present(model: &Model) -> QuantPlan {
    let mut p = QuantPlan::FP32;
    for r in describe(model) {
        if r.present {
            p = p.with(&r.role, true).expect("known component");
        }
    }
    p
}

/// The corner the weights were trained at, from the config's QAT fields: every present
/// weight and activation component when `qat_q4`, the KV cache when `qat_kv_int8`.
pub fn trained_plan(model: &Model) -> QuantPlan {
    let p = present(model);
    let w = model.cfg.qat_q4;
    QuantPlan { emb: w && p.emb, attn: w && p.attn, ffn: w && p.ffn, anchor_shared: w && p.anchor_shared, router: w && p.router, act_bf8: w && p.act_bf8, kv_int8: model.cfg.qat_kv_int8 }
}

/// `estimate_hot_rdram_mib` of `ablate_codesign.py`, line for line: the analytical hot
/// RDRAM of a config in MiB (hot vocabulary rows, Q4 / 2-bit / ternary-QK weights at their
/// bits per weight, the INT8 KV cache with 8 % scale overhead, 256 KiB of LoRA).
pub fn hot_rdram_mib(cfg: &ModelConfig) -> f64 {
    let bpw_q4 = if cfg.qat_group_size == 64 { 4.25 } else { 4.50 };
    let bpw_q2 = if cfg.ternary_scalefree { 2.00 } else { 2.25 };
    let (d, kv) = (cfg.dim as f64, cfg.kv_dim() as f64);
    let layers = cfg.n_layers as f64;
    let hot_v = if cfg.hot_vocab_rows > 0 { cfg.hot_vocab_rows } else { cfg.vocab_size } as f64;
    let emb_hot = if cfg.emb_factor_dim > 0 { hot_v * cfg.emb_factor_dim as f64 + cfg.emb_factor_dim as f64 * d } else { hot_v * d };
    let qk_p = layers * (d * d + d * kv);
    let vo_p = layers * (d * kv + d * d);
    let (p_q4_attn, p_t3_qk) = if cfg.ternary_qk { (vo_p, qk_p) } else { (qk_p + vo_p, 0.0) };
    let m = if cfg.ffn_type == "relu2" { 2.0 } else { 3.0 };
    let (p_q4, p_q2);
    if cfg.is_moe() {
        let sh_p = layers * m * d * cfg.shared_hidden_dim as f64;
        let exp_p = layers * cfg.n_experts as f64 * m * d * cfg.moe_hidden_dim as f64;
        let two_bit = cfg.qat_bits_ffn == 2;
        p_q2 = if two_bit { exp_p } else { 0.0 };
        p_q4 = emb_hot + p_q4_attn + sh_p + if two_bit { 0.0 } else { exp_p };
    } else {
        let ffn_p = layers * m * d * cfg.hidden_dim as f64;
        let anc_p = if cfg.shared_hidden_dim > 0 { layers * m * d * cfg.shared_hidden_dim as f64 } else { 0.0 };
        let two_bit = cfg.qat_bits_ffn == 2;
        p_q4 = emb_hot + p_q4_attn + anc_p + if two_bit { 0.0 } else { ffn_p };
        p_q2 = if two_bit { ffn_p } else { 0.0 };
    }
    let kv_toks = if cfg.kv_sliding_window > 0 {
        let period = cfg.kv_global_period;
        let n_glob = (0..cfg.n_layers).filter(|i| period > 0 && i % period == period - 1).count();
        (n_glob * cfg.seq_len) as f64 + ((cfg.n_layers - n_glob) as f64) * cfg.kv_sliding_window as f64
    } else {
        (cfg.n_layers * cfg.seq_len) as f64
    };
    let kv_bytes = kv_toks * 2.0 * kv * 1.08;
    let total = (p_q4 * bpw_q4 + p_q2 * bpw_q2 + p_t3_qk * 2.00) / 8.0 + kv_bytes + 262144.0;
    (total / 1048576.0 * 100.0).round() / 100.0
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn keys_map_to_roles() {
        for (key, plan, whatif) in [
            ("tok_emb.weight", "emb", "emb"),
            ("emb_proj.weight", "emb", "emb"),
            ("wcls.weight", "emb", "emb"),
            ("layers.3.attn.wq.weight", "attn", "attn_qk"),
            ("layers.3.attn.wk.weight", "attn", "attn_qk"),
            ("layers.12.attn.wv.weight", "attn", "attn_vo"),
            ("layers.0.attn.wo.weight", "attn", "attn_vo"),
            ("layers.0.ffn.w1.weight", "ffn", "ffn"),
            ("layers.0.ffn.w3.weight", "ffn", "ffn"),
            ("layers.0.ffn.anchor_w2.weight", "anchor_shared", "anchor_shared"),
            ("layers.9.moe.shared.w1.weight", "anchor_shared", "anchor_shared"),
            ("layers.9.moe.experts.7.w2.weight", "ffn", "ffn"),
            ("layers.9.moe.router_w", "router", "router"),
        ] {
            assert_eq!(role_of(key), Some(plan), "{key}");
            assert_eq!(whatif_role_of(key), Some(whatif), "{key}");
        }
        for key in ["final_norm.weight", "layers.0.attn_norm.weight", "layers.0.ffn.expert_gain", "layers.0.moe.router_b", "layers.1.attn.qk_temp", "x_resid_weights"] {
            assert_eq!(role_of(key), None, "{key}");
        }
    }

    #[test]
    fn bits_per_weight_match_training_figures() {
        assert_eq!(bits_per_weight(WeightQuant::Q4(64)), 4.25);
        assert_eq!(bits_per_weight(WeightQuant::Q4(32)), 4.50);
        assert_eq!(bits_per_weight(WeightQuant::TernaryGroup(64)), 2.25);
        assert_eq!(bits_per_weight(WeightQuant::Pareto4(64)), 2.25);
        assert_eq!(bits_per_weight(WeightQuant::TernaryRow), 2.0);
        assert_eq!(bits_per_weight(WeightQuant::TernaryHead(64)), 2.0);
    }
}
