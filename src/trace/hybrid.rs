//! Hybrid architecture anatomy descriptors (GDN/SSM, SparseAttn/QSA, PLE, multi-stream HC, shared/routed MoE).
//!
//! Provides a unified structural map (`HybridArchitectureMap`) and probe-site grammar
//! (`HybridSite`) for inspecting modern hybrid sequence models that interleave recurrent
//! state-space mixers (GDN / Mamba / DeltaNet) with sparse or dense attention blocks
//! (QSA + Lightning Indexer), per-layer embeddings (PLE), multi-stream Hyper-Connections
//! (`hc_streams`), and shared + routed Mixture-of-Experts FFNs.

use crate::config::ModelConfig;
use anyhow::{bail, Result};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::str::FromStr;

/// Canonical schema version for serialized [`HybridArchitectureMap`] payloads.
pub const SCHEMA: &str = "tachibana/hybrid-anatomy/v1";

/// Hard upper bound on layer count to prevent OOM DoS on malformed GGUF metadata.
pub const MAX_HYBRID_LAYERS: usize = 4096;

/// Hard upper bound on Hyper-Connection parallel residual streams.
pub const MAX_HC_STREAMS: usize = 64;

/// Hard upper bound on routed MoE experts per layer.
pub const MAX_MOE_ROUTED_EXPERTS: usize = 65_536;

/// Conservative upper bound on head/stream/expert site indices when exact per-layer counts are unavailable.
pub const MAX_HYBRID_SITE_INDEX: usize = 65_535;

/// Sequence mixer family for a single transformer / SSM block.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum MixerKind {
    /// Standard full / dense multi-head or grouped-query self-attention.
    DenseAttn,
    /// Query-Sparse Attention (`QSA`) paired with a Lightning Indexer selecting `top_k_blocks`.
    SparseAttn {
        /// Number of KV blocks attended per query via the Lightning Indexer.
        top_k_blocks: usize,
    },
    /// Recurrent state-space / linear-attention mixer (GDN / Mamba / DeltaNet).
    RecurrentSsm {
        /// Recurrent hidden state dimension per head/channel.
        state_size: usize,
        /// Short causal depthwise convolution kernel width.
        conv_kernel: usize,
    },
    /// In-layer hybrid block combining recurrent and attention pathways.
    Hybrid,
}

impl MixerKind {
    /// Short human-readable tag for HUD ribbons and tables.
    pub const fn short_label(&self) -> &'static str {
        match self {
            MixerKind::DenseAttn => "DenseAttn",
            MixerKind::SparseAttn { .. } => "SparseAttn",
            MixerKind::RecurrentSsm { .. } => "GDN/SSM",
            MixerKind::Hybrid => "Hybrid",
        }
    }

    /// Single-character code used when summarizing repeating layer patterns.
    pub const fn pattern_code(&self) -> char {
        match self {
            MixerKind::RecurrentSsm { .. } => 'R',
            MixerKind::SparseAttn { .. } => 'S',
            MixerKind::DenseAttn => 'D',
            MixerKind::Hybrid => 'H',
        }
    }

    pub const fn is_recurrent(&self) -> bool {
        matches!(self, MixerKind::RecurrentSsm { .. })
    }

    pub const fn is_sparse_attn(&self) -> bool {
        matches!(self, MixerKind::SparseAttn { .. })
    }

    pub const fn is_dense_attn(&self) -> bool {
        matches!(self, MixerKind::DenseAttn)
    }

    pub const fn is_hybrid(&self) -> bool {
        matches!(self, MixerKind::Hybrid)
    }
}

const fn default_one() -> usize {
    1
}

/// Structural descriptor for a single layer in a hybrid model.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LayerAnatomy {
    /// Zero-based layer index.
    pub layer: usize,
    /// Sequence mixer executing inside this layer.
    pub mixer: MixerKind,
    /// Whether this layer carries a Per-Layer Embedding (`PLE`) residual projection.
    #[serde(default)]
    pub has_ple: bool,
    /// Number of Hyper-Connection parallel residual streams (`1` standard, `4` for HC).
    #[serde(default = "default_one")]
    pub hc_streams: usize,
    /// Number of routed MoE experts in this layer (`0` for dense FFN).
    #[serde(default)]
    pub moe_routed_experts: usize,
    /// Number of routed experts selected per token (`0` for dense FFN).
    #[serde(default)]
    pub moe_top_k: usize,
    /// Whether this layer includes an always-active shared expert backbone.
    #[serde(default)]
    pub has_shared_expert: bool,
    /// State / KV compression ratio (`1` = uncompressed).
    #[serde(default = "default_one")]
    pub compress_ratio: usize,
}

impl LayerAnatomy {
    /// Enumerate canonical hybrid probe site names valid on this layer.
    pub fn valid_hybrid_sites(&self) -> Vec<String> {
        let mut out = Vec::new();
        let streams = self.hc_streams.max(1);
        for s in 0..streams {
            out.push(HybridSite::HcStream { layer: self.layer, stream: s }.label());
        }
        match self.mixer {
            MixerKind::RecurrentSsm { .. } => {
                out.push(HybridSite::SsmState { layer: self.layer, head: 0 }.label());
                out.push(HybridSite::SsmGate { layer: self.layer }.label());
            }
            MixerKind::SparseAttn { .. } => {
                out.push(HybridSite::QsaIndexer { layer: self.layer }.label());
            }
            MixerKind::Hybrid => {
                out.push(HybridSite::SsmState { layer: self.layer, head: 0 }.label());
                out.push(HybridSite::SsmGate { layer: self.layer }.label());
                out.push(HybridSite::QsaIndexer { layer: self.layer }.label());
            }
            MixerKind::DenseAttn => {}
        }
        if self.has_ple {
            out.push(HybridSite::Ple { layer: self.layer }.label());
        }
        if self.has_shared_expert {
            out.push(HybridSite::SharedFfn { layer: self.layer }.label());
        }
        if self.moe_routed_experts > 0 {
            out.push(HybridSite::RoutedExpert { layer: self.layer, expert: 0 }.label());
        }
        out
    }
}

/// Complete layer-by-layer hybrid architecture anatomy map with rollup summary counts.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct HybridArchitectureMap {
    /// Schema identifier (`"tachibana/hybrid-anatomy/v1"`).
    pub schema: String,
    /// Human-readable model identifier or architecture label.
    #[serde(default)]
    pub model_name: String,
    /// Ordered layer anatomy entries (`0..n_layers`).
    pub layers: Vec<LayerAnatomy>,
    /// Number of layers using a recurrent SSM / GDN mixer.
    pub n_recurrent: usize,
    /// Number of layers using Query-Sparse Attention (`QSA`).
    pub n_sparse_attn: usize,
    /// Number of layers using dense self-attention.
    pub n_dense_attn: usize,
    /// Number of in-layer hybrid blocks combining recurrent and attention pathways.
    #[serde(default)]
    pub n_hybrid: usize,
    /// Number of layers carrying a Per-Layer Embedding (`PLE`).
    pub n_ple: usize,
    /// Peak Hyper-Connection parallel stream width across the stack (`1` for standard residual).
    pub hc_streams: usize,
    /// Minimal repeating mixer pattern across layers (e.g. `"RRRS"` for 3 GDN + 1 QSA).
    pub period_pattern: String,
    /// Total routed MoE expert count summed across all layers (`0` for dense models).
    pub total_routed_experts: usize,
    /// Number of layers that carry an always-active shared expert backbone.
    pub shared_expert_layers: usize,
}

impl HybridArchitectureMap {
    /// Schema constant mirrored on the type for ergonomic access.
    pub const SCHEMA: &'static str = SCHEMA;

    /// Build a [`HybridArchitectureMap`] from an ordered layer list, computing all summary counts.
    pub fn from_layers(model_name: impl Into<String>, layers: Vec<LayerAnatomy>) -> Self {
        let mut n_recurrent = 0;
        let mut n_sparse_attn = 0;
        let mut n_dense_attn = 0;
        let mut n_hybrid = 0;
        let mut n_ple = 0;
        let mut hc_streams = 1;
        let mut total_routed_experts = 0;
        let mut shared_expert_layers = 0;

        for l in &layers {
            match l.mixer {
                MixerKind::RecurrentSsm { .. } => n_recurrent += 1,
                MixerKind::SparseAttn { .. } => n_sparse_attn += 1,
                MixerKind::DenseAttn => n_dense_attn += 1,
                MixerKind::Hybrid => n_hybrid += 1,
            }
            if l.has_ple {
                n_ple += 1;
            }
            if l.hc_streams > hc_streams {
                hc_streams = l.hc_streams;
            }
            total_routed_experts += l.moe_routed_experts;
            if l.has_shared_expert {
                shared_expert_layers += 1;
            }
        }

        let period_pattern = detect_period_pattern(&layers);

        Self {
            schema: SCHEMA.to_string(),
            model_name: model_name.into(),
            layers,
            n_recurrent,
            n_sparse_attn,
            n_dense_attn,
            n_hybrid,
            n_ple,
            hc_streams,
            period_pattern,
            total_routed_experts,
            shared_expert_layers,
        }
    }

    /// Derive a [`HybridArchitectureMap`] from a loaded [`ModelConfig`].
    ///
    /// Standard dense/MoE configs yield `DenseAttn` layers with `hc_streams = 1`, while any
    /// hybrid metadata keys present in `cfg.extra` (`recurrent_layers`, `ssm_layers`,
    /// `linear_attention`, `attention.head_count_kv`, `full_attention_interval`,
    /// `leading_dense_block_count`, `hyper_connection.count`, `ple.layers`, `qsa.top_k_blocks`,
    /// `ssm.state_size`, `ssm.conv_kernel`, `compress_ratio`) are automatically parsed and applied.
    pub fn from_model_config(cfg: &ModelConfig) -> Self {
        let arch = if cfg.arch_type.is_empty() { None } else { Some(cfg.arch_type.as_str()) };
        let meta = &cfg.extra;

        let n_layers = cfg.n_layers.min(MAX_HYBRID_LAYERS);
        let hc_streams = find_usize(meta, arch, &["hyper_connection.count", "hyper_connection_count", "hc_streams", "hc.count"])
            .unwrap_or(1)
            .clamp(1, MAX_HC_STREAMS);
        let state_size = find_usize(meta, arch, &["ssm.state_size", "ssm_state_size", "state_size"]).unwrap_or(128);
        let conv_kernel = find_usize(meta, arch, &["ssm.conv_kernel", "ssm_conv_kernel", "conv_kernel"]).unwrap_or(4);
        let top_k_blocks = find_usize(
            meta,
            arch,
            &["qsa.top_k_blocks", "attention.sparse_top_k_blocks", "lightning_indexer.top_k_blocks", "qsa_top_k_blocks", "top_k_blocks"],
        );
        let compress_ratio = find_usize(meta, arch, &["compress_ratio", "kv_compress_ratio", "ssm.compress_ratio"])
            .unwrap_or(1)
            .max(1);

        let full_attn_interval = find_usize(meta, arch, &["full_attention_interval", "attention_interval"]);
        let raw_recurrent = find_meta(
            meta,
            arch,
            &[
                "recurrent_layers",
                "ssm.layers",
                "ssm_layers",
                "gdn_layers",
                "linear_attention_layers",
                "linear_attention.layers",
            ],
        );
        let raw_linear_attn = find_meta(meta, arch, &["linear_attention"]);
        let raw_kv_heads = find_meta(meta, arch, &["attention.head_count_kv", "head_count_kv"]);
        let explicit_recurrent = merge_recurrent_sets(
            parse_layer_set(raw_recurrent, n_layers),
            raw_linear_attn
                .filter(|v| !v.is_boolean())
                .and_then(|v| parse_layer_set(Some(v), n_layers)),
            parse_zero_kv_layers(raw_kv_heads, n_layers),
        );
        let explicit_sparse = parse_layer_set(find_meta(meta, arch, &["sparse_attention_layers", "qsa_layers", "qsa.layers"]), n_layers);
        let ple_layers = parse_layer_set(find_meta(meta, arch, &["ple.layers", "ple_layers"]), n_layers);
        let layer_types = parse_string_list(find_meta(meta, arch, &["layer_types", "mixer_types"]), n_layers);

        let arch_lower = cfg.arch_type.to_ascii_lowercase();
        let linear_attn_flag = find_bool(meta, arch, &["linear_attention"]).unwrap_or(false);
        let arch_is_ssm = linear_attn_flag
            || arch_lower.contains("ssm")
            || arch_lower.contains("mamba")
            || arch_lower.contains("gdn")
            || arch_lower.contains("deltanet")
            || arch_lower.contains("linear_attention")
            || arch_lower.contains("linear_attn");
        let arch_is_qsa = arch_lower.contains("qsa") || arch_lower.contains("sparse_attn");
        let arch_is_hybrid = arch_lower.contains("hybrid");

        let has_moe = cfg.is_moe() || cfg.n_experts > 0;
        let moe_routed_experts = if has_moe {
            cfg.n_experts.min(MAX_MOE_ROUTED_EXPERTS)
        } else {
            0
        };
        let moe_top_k = if has_moe { cfg.n_experts_active } else { 0 };
        let leading_dense_blocks = find_usize(
            meta,
            arch,
            &["leading_dense_block_count", "first_k_dense_replace", "moe.leading_dense_block_count"],
        )
        .unwrap_or(0);
        let raw_has_shared_expert = cfg.shared_hidden_dim > 0
            || find_bool(meta, arch, &["has_shared_expert", "shared_expert"]).unwrap_or(false)
            || find_usize(meta, arch, &["expert_shared_count", "n_shared_experts"]).unwrap_or(0) > 0;

        let mut layers = Vec::with_capacity(n_layers);
        for l in 0..n_layers {
            let mixer = resolve_layer_mixer(
                l,
                layer_types.as_deref(),
                explicit_recurrent.as_ref(),
                explicit_sparse.as_ref(),
                full_attn_interval,
                top_k_blocks,
                state_size,
                conv_kernel,
                arch_is_ssm,
                arch_is_qsa,
                arch_is_hybrid,
                cfg.kv_global_period,
            );
            let layer_is_moe = moe_routed_experts > 0 && l >= leading_dense_blocks;
            layers.push(LayerAnatomy {
                layer: l,
                mixer,
                has_ple: ple_layers.as_ref().is_some_and(|s| s.contains(&l)),
                hc_streams,
                moe_routed_experts: if layer_is_moe { moe_routed_experts } else { 0 },
                moe_top_k: if layer_is_moe { moe_top_k } else { 0 },
                has_shared_expert: layer_is_moe && raw_has_shared_expert,
                compress_ratio,
            });
        }

        let name = if !cfg.name.is_empty() {
            cfg.name.clone()
        } else if !cfg.arch_type.is_empty() {
            cfg.arch_type.clone()
        } else {
            "model".to_string()
        };

        Self::from_layers(name, layers)
    }

    /// Fallibly auto-detect a [`HybridArchitectureMap`] from GGUF metadata key-value pairs,
    /// rejecting out-of-bounds `block_count` (> [`MAX_HYBRID_LAYERS`]), `hc_streams` (> [`MAX_HC_STREAMS`]),
    /// or `moe_routed_experts` (> [`MAX_MOE_ROUTED_EXPERTS`]) with a clean error before allocating.
    ///
    /// Understands both bare keys and `<arch>.*` prefixed keys for:
    /// `block_count` / `n_layers`, `recurrent_layers`, `ssm_layers`, `linear_attention`,
    /// `attention.head_count_kv` (Jamba-style zero-KV layers), `leading_dense_block_count`
    /// (DeepSeek-style leading dense blocks), `full_attention_interval`, `hyper_connection.count`,
    /// `ple.layers`, `expert_count`, `expert_used_count`, `expert_shared_count`, `ssm.state_size`,
    /// `ssm.conv_kernel`, `qsa.top_k_blocks`, `layer_types`, and `compress_ratio`.
    pub fn try_from_gguf_metadata(meta: &BTreeMap<String, Value>) -> Result<Self> {
        Self::parse_gguf_metadata_inner(meta, true)
    }

    /// Auto-detect a [`HybridArchitectureMap`] from GGUF metadata key-value pairs, clamping
    /// `block_count`, `hc_streams`, and `moe_routed_experts` to safe upper bounds so malformed
    /// metadata can never trigger an OOM abort. Use [`Self::try_from_gguf_metadata`] when
    /// strict error reporting on out-of-bounds metadata is desired.
    pub fn from_gguf_metadata(meta: &BTreeMap<String, Value>) -> Self {
        Self::parse_gguf_metadata_inner(meta, false)
            .expect("clamping GGUF metadata parse is infallible")
    }

    fn parse_gguf_metadata_inner(meta: &BTreeMap<String, Value>, strict: bool) -> Result<Self> {
        let arch = meta
            .get("general.architecture")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty());

        let model_name = meta
            .get("general.name")
            .and_then(Value::as_str)
            .or(arch)
            .unwrap_or("gguf-hybrid")
            .to_string();

        let explicit_layers = find_usize(meta, arch, &["block_count", "n_layers", "num_hidden_layers"]);

        let raw_recurrent = find_meta(
            meta,
            arch,
            &[
                "recurrent_layers",
                "ssm.layers",
                "ssm_layers",
                "gdn_layers",
                "linear_attention_layers",
                "linear_attention.layers",
            ],
        );
        let raw_linear_attn = find_meta(meta, arch, &["linear_attention"]);
        let raw_kv_heads = find_meta(meta, arch, &["attention.head_count_kv", "head_count_kv"]);
        let raw_sparse = find_meta(meta, arch, &["sparse_attention_layers", "qsa_layers", "qsa.layers"]);
        let raw_ple = find_meta(meta, arch, &["ple.layers", "ple_layers"]);
        let raw_layer_types = find_meta(meta, arch, &["layer_types", "mixer_types"]);

        let raw_inferred_layers = explicit_layers.unwrap_or_else(|| {
            let mut n = raw_layer_types
                .and_then(Value::as_array)
                .map_or(0, Vec::len);
            n = n.max(infer_layer_bound(raw_recurrent));
            n = n.max(infer_layer_bound(raw_linear_attn.filter(|v| !v.is_boolean())));
            n = n.max(raw_kv_heads.and_then(Value::as_array).map_or(0, Vec::len));
            n = n.max(infer_layer_bound(raw_sparse));
            n = n.max(infer_layer_bound(raw_ple));
            n
        });

        let inferred_layers = if raw_inferred_layers > MAX_HYBRID_LAYERS {
            if strict {
                bail!(
                    "GGUF hybrid metadata block_count ({raw_inferred_layers}) exceeds MAX_HYBRID_LAYERS ({MAX_HYBRID_LAYERS})"
                );
            }
            MAX_HYBRID_LAYERS
        } else {
            raw_inferred_layers
        };

        let full_attn_interval = find_usize(meta, arch, &["full_attention_interval", "attention_interval"]);
        let raw_hc_streams = find_usize(meta, arch, &["hyper_connection.count", "hyper_connection_count", "hc_streams", "hc.count"])
            .unwrap_or(1);
        let hc_streams = if raw_hc_streams > MAX_HC_STREAMS {
            if strict {
                bail!(
                    "GGUF hybrid metadata hc_streams ({raw_hc_streams}) exceeds MAX_HC_STREAMS ({MAX_HC_STREAMS})"
                );
            }
            MAX_HC_STREAMS
        } else {
            raw_hc_streams.max(1)
        };
        let state_size = find_usize(meta, arch, &["ssm.state_size", "ssm_state_size", "state_size"]).unwrap_or(128);
        let conv_kernel = find_usize(meta, arch, &["ssm.conv_kernel", "ssm_conv_kernel", "conv_kernel"]).unwrap_or(4);
        let top_k_blocks = find_usize(
            meta,
            arch,
            &[
                "qsa.top_k_blocks",
                "attention.sparse_top_k_blocks",
                "attention.top_k_blocks",
                "lightning_indexer.top_k_blocks",
                "qsa_top_k_blocks",
                "top_k_blocks",
            ],
        );
        let sparse_flag = find_bool(meta, arch, &["attention.sparse", "qsa.enabled", "use_qsa", "sparse_attention"]).unwrap_or(false);
        let effective_top_k = if top_k_blocks.is_some() {
            top_k_blocks
        } else if sparse_flag {
            Some(16)
        } else {
            None
        };

        let raw_moe_routed_experts =
            find_usize(meta, arch, &["expert_count", "moe.expert_count", "n_experts"]).unwrap_or(0);
        let moe_routed_experts = if raw_moe_routed_experts > MAX_MOE_ROUTED_EXPERTS {
            if strict {
                bail!(
                    "GGUF hybrid metadata moe_routed_experts ({raw_moe_routed_experts}) exceeds MAX_MOE_ROUTED_EXPERTS ({MAX_MOE_ROUTED_EXPERTS})"
                );
            }
            MAX_MOE_ROUTED_EXPERTS
        } else {
            raw_moe_routed_experts
        };
        let moe_top_k = find_usize(meta, arch, &["expert_used_count", "moe.expert_used_count", "n_experts_active"]).unwrap_or(0);
        let leading_dense_blocks = find_usize(
            meta,
            arch,
            &["leading_dense_block_count", "first_k_dense_replace", "moe.leading_dense_block_count"],
        )
        .unwrap_or(0);
        let raw_has_shared_expert = find_usize(
            meta,
            arch,
            &[
                "expert_shared_count",
                "shared_expert_count",
                "expert_shared_feed_forward_length",
                "shared_hidden_dim",
            ],
        )
        .unwrap_or(0)
            > 0
            || find_bool(meta, arch, &["has_shared_expert", "shared_expert"]).unwrap_or(false);
        let compress_ratio = find_usize(meta, arch, &["compress_ratio", "kv_compress_ratio", "ssm.compress_ratio"])
            .unwrap_or(1)
            .max(1);

        let layer_types = parse_string_list(raw_layer_types, inferred_layers);
        let explicit_recurrent = merge_recurrent_sets(
            parse_layer_set(raw_recurrent, inferred_layers),
            raw_linear_attn
                .filter(|v| !v.is_boolean())
                .and_then(|v| parse_layer_set(Some(v), inferred_layers)),
            parse_zero_kv_layers(raw_kv_heads, inferred_layers),
        );
        let explicit_sparse = parse_layer_set(raw_sparse, inferred_layers);
        let ple_layers = parse_layer_set(raw_ple, inferred_layers);

        let arch_lower = arch.unwrap_or("").to_ascii_lowercase();
        let linear_attn_flag = find_bool(meta, arch, &["linear_attention"]).unwrap_or(false);
        let arch_is_ssm = linear_attn_flag
            || arch_lower.contains("ssm")
            || arch_lower.contains("mamba")
            || arch_lower.contains("gdn")
            || arch_lower.contains("deltanet")
            || arch_lower.contains("linear_attention")
            || arch_lower.contains("linear_attn");
        let arch_is_qsa = arch_lower.contains("qsa") || arch_lower.contains("sparse");
        let arch_is_hybrid = arch_lower.contains("hybrid");

        let mut layers = Vec::with_capacity(inferred_layers);
        for l in 0..inferred_layers {
            let mixer = resolve_layer_mixer(
                l,
                layer_types.as_deref(),
                explicit_recurrent.as_ref(),
                explicit_sparse.as_ref(),
                full_attn_interval,
                effective_top_k,
                state_size,
                conv_kernel,
                arch_is_ssm,
                arch_is_qsa,
                arch_is_hybrid,
                4,
            );
            let layer_is_moe = moe_routed_experts > 0 && l >= leading_dense_blocks;
            layers.push(LayerAnatomy {
                layer: l,
                mixer,
                has_ple: ple_layers.as_ref().is_some_and(|s| s.contains(&l)),
                hc_streams,
                moe_routed_experts: if layer_is_moe { moe_routed_experts } else { 0 },
                moe_top_k: if layer_is_moe { moe_top_k } else { 0 },
                has_shared_expert: layer_is_moe && raw_has_shared_expert,
                compress_ratio,
            });
        }

        Ok(Self::from_layers(model_name, layers))
    }

    /// Reference 40-layer hybrid blueprint: 30 GDN/SSM + 10 SparseAttn/QSA + 1 PLE + 4 HC streams + Shared/Routed MoE.
    pub fn demo_hybrid_40l() -> Self {
        demo_hybrid_40l()
    }
}

/// Canonical 40-layer hybrid blueprint (30 GDN/SSM + 10 QSA + 1 PLE + 4 HC streams + Shared/64-Routed MoE).
pub fn demo_hybrid_40l() -> HybridArchitectureMap {
    let layers = (0..40)
        .map(|layer| {
            let mixer = if (layer + 1) % 4 == 0 {
                MixerKind::SparseAttn { top_k_blocks: 16 }
            } else {
                MixerKind::RecurrentSsm { state_size: 128, conv_kernel: 4 }
            };
            LayerAnatomy {
                layer,
                mixer,
                has_ple: layer == 0,
                hc_streams: 4,
                moe_routed_experts: 64,
                moe_top_k: 8,
                has_shared_expert: true,
                compress_ratio: 4,
            }
        })
        .collect();
    HybridArchitectureMap::from_layers("hybrid-40l-gdn-qsa-hc4-moe", layers)
}

/// Hybrid-architecture probe sites extending Tachibana's dot-delimited site grammar.
///
/// Grammar:
/// - `hc_stream.L.S` — Hyper-Connection parallel stream `S` at layer `L`
/// - `ssm_state.L.H` — Recurrent SSM / GDN state tensor for head `H` at layer `L`
/// - `ssm_gate.L` — Recurrent SSM / GDN decay/forget gate at layer `L`
/// - `qsa_indexer.L` — Query-Sparse Attention Lightning Indexer scores at layer `L`
/// - `ple.L` — Per-Layer Embedding projection at layer `L`
/// - `shared_ffn.L` — Always-active shared MoE expert FFN at layer `L`
/// - `routed_expert.L.E` — Routed MoE expert `E` at layer `L`
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum HybridSite {
    HcStream { layer: usize, stream: usize },
    SsmState { layer: usize, head: usize },
    SsmGate { layer: usize },
    QsaIndexer { layer: usize },
    Ple { layer: usize },
    SharedFfn { layer: usize },
    RoutedExpert { layer: usize, expert: usize },
}

/// Descriptor row for [`HYBRID_GRAMMAR`], mirroring [`crate::trace::site::SiteKind`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct HybridSiteKind {
    pub pattern: &'static str,
    pub vector: &'static str,
    pub visited: &'static str,
}

/// Complete grammar of hybrid probe targets in forward-pass order.
pub const HYBRID_GRAMMAR: [HybridSiteKind; 7] = [
    HybridSiteKind {
        pattern: "hc_stream.L.S",
        vector: "[dim]",
        visited: "Hyper-Connection stream S at layer L",
    },
    HybridSiteKind {
        pattern: "ssm_state.L.H",
        vector: "[state_size, head_dim]",
        visited: "Recurrent SSM / GDN layers only",
    },
    HybridSiteKind {
        pattern: "ssm_gate.L",
        vector: "[n_heads]",
        visited: "Recurrent SSM / GDN layers only",
    },
    HybridSiteKind {
        pattern: "qsa_indexer.L",
        vector: "[n_blocks]",
        visited: "SparseAttn / QSA layers only",
    },
    HybridSiteKind {
        pattern: "ple.L",
        vector: "[dim]",
        visited: "Per-Layer Embedding (PLE) layers only",
    },
    HybridSiteKind {
        pattern: "shared_ffn.L",
        vector: "[shared_hidden]",
        visited: "MoE layers with a shared expert backbone",
    },
    HybridSiteKind {
        pattern: "routed_expert.L.E",
        vector: "[moe_hidden]",
        visited: "MoE layers, when router selects expert E",
    },
];

impl HybridSite {
    /// Parse a dot-delimited hybrid site name (`hc_stream.L.S`, `ssm_state.L.H`, etc.).
    ///
    /// Rejects unknown prefixes, wrong arity, signs (`+1`), whitespace, or non-numeric indices.
    pub fn parse(name: &str) -> Option<Self> {
        let mut parts = name.split('.');
        let head = parts.next()?;
        let site = match head {
            "hc_stream" => {
                let layer = parse_index(parts.next()?)?;
                let stream = parse_index(parts.next()?)?;
                HybridSite::HcStream { layer, stream }
            }
            "ssm_state" => {
                let layer = parse_index(parts.next()?)?;
                let head_idx = parse_index(parts.next()?)?;
                HybridSite::SsmState { layer, head: head_idx }
            }
            "ssm_gate" => {
                let layer = parse_index(parts.next()?)?;
                HybridSite::SsmGate { layer }
            }
            "qsa_indexer" => {
                let layer = parse_index(parts.next()?)?;
                HybridSite::QsaIndexer { layer }
            }
            "ple" => {
                let layer = parse_index(parts.next()?)?;
                HybridSite::Ple { layer }
            }
            "shared_ffn" => {
                let layer = parse_index(parts.next()?)?;
                HybridSite::SharedFfn { layer }
            }
            "routed_expert" => {
                let layer = parse_index(parts.next()?)?;
                let expert = parse_index(parts.next()?)?;
                HybridSite::RoutedExpert { layer, expert }
            }
            _ => return None,
        };
        if parts.next().is_some() {
            return None;
        }
        Some(site)
    }

    /// Format this site in canonical dot-delimited grammar.
    pub fn label(self) -> String {
        match self {
            HybridSite::HcStream { layer, stream } => format!("hc_stream.{layer}.{stream}"),
            HybridSite::SsmState { layer, head } => format!("ssm_state.{layer}.{head}"),
            HybridSite::SsmGate { layer } => format!("ssm_gate.{layer}"),
            HybridSite::QsaIndexer { layer } => format!("qsa_indexer.{layer}"),
            HybridSite::Ple { layer } => format!("ple.{layer}"),
            HybridSite::SharedFfn { layer } => format!("shared_ffn.{layer}"),
            HybridSite::RoutedExpert { layer, expert } => format!("routed_expert.{layer}.{expert}"),
        }
    }

    /// Zero-based layer index targeted by this site.
    pub const fn layer(self) -> usize {
        match self {
            HybridSite::HcStream { layer, .. }
            | HybridSite::SsmState { layer, .. }
            | HybridSite::SsmGate { layer }
            | HybridSite::QsaIndexer { layer }
            | HybridSite::Ple { layer }
            | HybridSite::SharedFfn { layer }
            | HybridSite::RoutedExpert { layer, .. } => layer,
        }
    }

    /// Pattern string matching [`HYBRID_GRAMMAR`].
    pub const fn pattern(self) -> &'static str {
        match self {
            HybridSite::HcStream { .. } => "hc_stream.L.S",
            HybridSite::SsmState { .. } => "ssm_state.L.H",
            HybridSite::SsmGate { .. } => "ssm_gate.L",
            HybridSite::QsaIndexer { .. } => "qsa_indexer.L",
            HybridSite::Ple { .. } => "ple.L",
            HybridSite::SharedFfn { .. } => "shared_ffn.L",
            HybridSite::RoutedExpert { .. } => "routed_expert.L.E",
        }
    }

    /// Validate that this site exists in `map` (bounds + layer mixer/feature compatibility).
    ///
    /// Rejects absurd head/stream/expert indices exceeding [`MAX_HYBRID_SITE_INDEX`] even when
    /// exact per-layer head counts are unavailable.
    pub fn is_valid_for(self, map: &HybridArchitectureMap) -> bool {
        let Some(la) = map.layers.get(self.layer()) else {
            return false;
        };
        match self {
            HybridSite::HcStream { stream, .. } => {
                stream <= MAX_HYBRID_SITE_INDEX && stream < la.hc_streams.max(1)
            }
            HybridSite::SsmState { head, .. } => {
                head <= MAX_HYBRID_SITE_INDEX
                    && matches!(la.mixer, MixerKind::RecurrentSsm { .. } | MixerKind::Hybrid)
            }
            HybridSite::SsmGate { .. } => {
                matches!(la.mixer, MixerKind::RecurrentSsm { .. } | MixerKind::Hybrid)
            }
            HybridSite::QsaIndexer { .. } => {
                matches!(la.mixer, MixerKind::SparseAttn { .. } | MixerKind::Hybrid)
            }
            HybridSite::Ple { .. } => la.has_ple,
            HybridSite::SharedFfn { .. } => la.has_shared_expert,
            HybridSite::RoutedExpert { expert, .. } => {
                expert <= MAX_HYBRID_SITE_INDEX && expert < la.moe_routed_experts
            }
        }
    }
}

impl fmt::Display for HybridSite {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.label())
    }
}

impl FromStr for HybridSite {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        Self::parse(s).ok_or_else(|| {
            let grammar = HYBRID_GRAMMAR.iter().map(|k| k.pattern).collect::<Vec<_>>().join(", ");
            format!("unknown hybrid site {s:?} (hybrid site names: {grammar})")
        })
    }
}

// ---------------------------------------------------------------------------
// Internal metadata parsing & pattern helpers
// ---------------------------------------------------------------------------

fn parse_index(raw: &str) -> Option<usize> {
    if raw.is_empty() || !raw.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    raw.parse::<usize>().ok()
}

fn find_meta<'a>(meta: &'a BTreeMap<String, Value>, arch: Option<&str>, suffixes: &[&str]) -> Option<&'a Value> {
    for &suffix in suffixes {
        if let Some(v) = meta.get(suffix) {
            return Some(v);
        }
        if let Some(a) = arch {
            let prefixed = format!("{a}.{suffix}");
            if let Some(v) = meta.get(&prefixed) {
                return Some(v);
            }
        }
    }
    for &suffix in suffixes {
        let dot_suffix = format!(".{suffix}");
        if let Some((_, v)) = meta.iter().find(|(k, _)| k.ends_with(&dot_suffix)) {
            return Some(v);
        }
    }
    None
}

fn value_as_usize(v: &Value) -> Option<usize> {
    if let Some(u) = v.as_u64() {
        return usize::try_from(u).ok();
    }
    if let Some(i) = v.as_i64() {
        return usize::try_from(i).ok();
    }
    if let Some(s) = v.as_str() {
        return s.trim().parse::<usize>().ok();
    }
    None
}

fn find_usize(meta: &BTreeMap<String, Value>, arch: Option<&str>, suffixes: &[&str]) -> Option<usize> {
    find_meta(meta, arch, suffixes).and_then(value_as_usize)
}

fn find_bool(meta: &BTreeMap<String, Value>, arch: Option<&str>, suffixes: &[&str]) -> Option<bool> {
    let v = find_meta(meta, arch, suffixes)?;
    if let Some(b) = v.as_bool() {
        return Some(b);
    }
    if let Some(u) = v.as_u64() {
        return Some(u != 0);
    }
    if let Some(s) = v.as_str() {
        return match s.trim().to_ascii_lowercase().as_str() {
            "true" | "1" | "yes" => Some(true),
            "false" | "0" | "no" => Some(false),
            _ => None,
        };
    }
    None
}

fn parse_string_list(val: Option<&Value>, max_len: usize) -> Option<Vec<String>> {
    let arr = val?.as_array()?;
    let limit = if max_len > 0 {
        max_len.min(MAX_HYBRID_LAYERS)
    } else {
        MAX_HYBRID_LAYERS
    };
    let take = arr.len().min(limit);
    let mut out = Vec::with_capacity(take);
    for item in arr.iter().take(take) {
        out.push(item.as_str()?.trim().to_ascii_lowercase());
    }
    Some(out)
}

fn parse_zero_kv_layers(val: Option<&Value>, n_layers: usize) -> Option<BTreeSet<usize>> {
    let arr = val?.as_array()?;
    let limit = if n_layers > 0 {
        n_layers.min(MAX_HYBRID_LAYERS)
    } else {
        MAX_HYBRID_LAYERS
    };
    let mut set = BTreeSet::new();
    for (idx, item) in arr.iter().take(limit).enumerate() {
        if value_as_usize(item) == Some(0) {
            set.insert(idx);
        }
    }
    (!set.is_empty()).then_some(set)
}

fn merge_recurrent_sets(
    a: Option<BTreeSet<usize>>,
    b: Option<BTreeSet<usize>>,
    c: Option<BTreeSet<usize>>,
) -> Option<BTreeSet<usize>> {
    if a.is_none() && b.is_none() && c.is_none() {
        return None;
    }
    let mut merged = BTreeSet::new();
    if let Some(s) = a {
        merged.extend(s);
    }
    if let Some(s) = b {
        merged.extend(s);
    }
    if let Some(s) = c {
        merged.extend(s);
    }
    Some(merged)
}

fn parse_layer_set(val: Option<&Value>, n_layers: usize) -> Option<BTreeSet<usize>> {
    let v = val?;
    let max_bound = if n_layers > 0 {
        n_layers.min(MAX_HYBRID_LAYERS)
    } else {
        MAX_HYBRID_LAYERS
    };
    match v {
        Value::Array(arr) => {
            if arr.is_empty() {
                return Some(BTreeSet::new());
            }
            if arr.iter().all(Value::is_boolean) {
                let mut set = BTreeSet::new();
                for (idx, flag) in arr.iter().take(max_bound).enumerate() {
                    if flag.as_bool() == Some(true) {
                        set.insert(idx);
                    }
                }
                return Some(set);
            }
            let mut set = BTreeSet::new();
            for item in arr.iter().take(MAX_HYBRID_LAYERS) {
                if let Some(idx) = value_as_usize(item) {
                    if idx < max_bound {
                        set.insert(idx);
                    }
                }
            }
            Some(set)
        }
        Value::Number(_) => {
            // Integer count `k` means the first `k` layers (e.g., `ple.layers = 1` -> layer 0).
            let count = value_as_usize(v)?;
            let bound = count.min(max_bound);
            Some((0..bound).collect())
        }
        Value::String(s) => {
            let mut set = BTreeSet::new();
            for part in s.split(',').take(MAX_HYBRID_LAYERS) {
                if let Some(idx) = parse_index(part.trim()) {
                    if idx < max_bound {
                        set.insert(idx);
                    }
                }
            }
            Some(set)
        }
        _ => None,
    }
}

fn infer_layer_bound(val: Option<&Value>) -> usize {
    let Some(v) = val else {
        return 0;
    };
    match v {
        Value::Array(arr) => {
            if arr.iter().all(Value::is_boolean) {
                arr.len()
            } else {
                arr.iter()
                    .filter_map(value_as_usize)
                    .max()
                    .map_or(0, |m| m.saturating_add(1))
            }
        }
        Value::Number(_) => value_as_usize(v).unwrap_or(0),
        _ => 0,
    }
}

#[allow(clippy::too_many_arguments)]
fn resolve_layer_mixer(
    layer: usize,
    layer_types: Option<&[String]>,
    explicit_recurrent: Option<&BTreeSet<usize>>,
    explicit_sparse: Option<&BTreeSet<usize>>,
    full_attn_interval: Option<usize>,
    top_k_blocks: Option<usize>,
    state_size: usize,
    conv_kernel: usize,
    arch_is_ssm: bool,
    arch_is_qsa: bool,
    arch_is_hybrid: bool,
    fallback_period: usize,
) -> MixerKind {
    let sparse_mixer = || MixerKind::SparseAttn { top_k_blocks: top_k_blocks.unwrap_or(16) };
    let recurrent_mixer = || MixerKind::RecurrentSsm { state_size, conv_kernel };

    if let Some(types) = layer_types {
        if let Some(kind) = types.get(layer) {
            if kind.contains("gdn")
                || kind.contains("ssm")
                || kind.contains("mamba")
                || kind.contains("delta")
                || kind.contains("recurrent")
                || kind.contains("linear")
            {
                return recurrent_mixer();
            }
            if kind.contains("qsa") || kind.contains("sparse") {
                return sparse_mixer();
            }
            if kind.contains("hybrid") {
                return MixerKind::Hybrid;
            }
            if kind.contains("dense") || kind.contains("full") || kind.contains("attn") || kind.contains("attention") {
                return if top_k_blocks.is_some() && !kind.contains("dense") {
                    sparse_mixer()
                } else {
                    MixerKind::DenseAttn
                };
            }
        }
    }

    if let Some(sparse) = explicit_sparse {
        if sparse.contains(&layer) {
            return sparse_mixer();
        }
    }

    if let Some(rec) = explicit_recurrent {
        if rec.contains(&layer) {
            return recurrent_mixer();
        }
        return if top_k_blocks.is_some() || arch_is_qsa {
            sparse_mixer()
        } else {
            MixerKind::DenseAttn
        };
    }

    if let Some(interval) = full_attn_interval {
        if interval >= 2 {
            let is_attn_layer = (layer + 1) % interval == 0;
            if is_attn_layer {
                return if top_k_blocks.is_some() || arch_is_qsa {
                    sparse_mixer()
                } else {
                    MixerKind::DenseAttn
                };
            }
            return recurrent_mixer();
        }
    }

    if arch_is_hybrid {
        let period = fallback_period.max(2);
        if (layer + 1) % period == 0 {
            return if top_k_blocks.is_some() || arch_is_qsa {
                sparse_mixer()
            } else {
                MixerKind::DenseAttn
            };
        }
        return recurrent_mixer();
    }

    if arch_is_ssm {
        return recurrent_mixer();
    }

    if top_k_blocks.is_some() || arch_is_qsa {
        return sparse_mixer();
    }

    MixerKind::DenseAttn
}

fn detect_period_pattern(layers: &[LayerAnatomy]) -> String {
    if layers.is_empty() {
        return String::new();
    }
    let codes: Vec<char> = layers.iter().map(|l| l.mixer.pattern_code()).collect();
    let n = codes.len();
    for period in 1..=n {
        if (0..n).all(|i| codes[i] == codes[i % period]) {
            return codes[..period].iter().collect();
        }
    }
    codes.into_iter().collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn gguf_metadata_detects_30_gdn_10_qsa_1_ple_4_hc() {
        let mut meta = BTreeMap::new();
        meta.insert("general.architecture".into(), json!("qwen4-hybrid"));
        meta.insert("general.name".into(), json!("Hybrid-40L-Test"));
        meta.insert("qwen4-hybrid.block_count".into(), json!(40));
        meta.insert("qwen4-hybrid.full_attention_interval".into(), json!(4));
        meta.insert("qwen4-hybrid.qsa.top_k_blocks".into(), json!(16));
        meta.insert("qwen4-hybrid.ssm.state_size".into(), json!(128));
        meta.insert("qwen4-hybrid.ssm.conv_kernel".into(), json!(4));
        meta.insert("qwen4-hybrid.hyper_connection.count".into(), json!(4));
        meta.insert("qwen4-hybrid.ple.layers".into(), json!([0]));
        meta.insert("qwen4-hybrid.expert_count".into(), json!(64));
        meta.insert("qwen4-hybrid.expert_used_count".into(), json!(8));
        meta.insert("qwen4-hybrid.expert_shared_count".into(), json!(1));
        meta.insert("qwen4-hybrid.compress_ratio".into(), json!(4));

        let map = HybridArchitectureMap::from_gguf_metadata(&meta);
        assert_eq!(map.schema, SCHEMA);
        assert_eq!(map.model_name, "Hybrid-40L-Test");
        assert_eq!(map.layers.len(), 40);
        assert_eq!(map.n_recurrent, 30);
        assert_eq!(map.n_sparse_attn, 10);
        assert_eq!(map.n_dense_attn, 0);
        assert_eq!(map.n_ple, 1);
        assert_eq!(map.hc_streams, 4);
        assert_eq!(map.period_pattern, "RRRS");
        assert_eq!(map.total_routed_experts, 40 * 64);
        assert_eq!(map.shared_expert_layers, 40);

        assert!(map.layers[0].has_ple);
        assert!(!map.layers[1].has_ple);
        assert_eq!(map.layers[0].mixer, MixerKind::RecurrentSsm { state_size: 128, conv_kernel: 4 });
        assert_eq!(map.layers[3].mixer, MixerKind::SparseAttn { top_k_blocks: 16 });
        assert_eq!(map.layers[3].hc_streams, 4);
        assert_eq!(map.layers[3].moe_routed_experts, 64);
        assert_eq!(map.layers[3].moe_top_k, 8);
        assert!(map.layers[3].has_shared_expert);
        assert_eq!(map.layers[3].compress_ratio, 4);
    }

    #[test]
    fn gguf_metadata_supports_explicit_recurrent_layers_list() {
        let mut meta = BTreeMap::new();
        let recurrent: Vec<usize> = (0..40).filter(|l| (l + 1) % 4 != 0).collect();
        meta.insert("block_count".into(), json!(40));
        meta.insert("recurrent_layers".into(), json!(recurrent));
        meta.insert("qsa.top_k_blocks".into(), json!(32));
        meta.insert("hyper_connection.count".into(), json!(4));
        meta.insert("ple.layers".into(), json!(1));
        meta.insert("expert_count".into(), json!(32));
        meta.insert("expert_used_count".into(), json!(4));

        let map = HybridArchitectureMap::from_gguf_metadata(&meta);
        assert_eq!(map.n_recurrent, 30);
        assert_eq!(map.n_sparse_attn, 10);
        assert_eq!(map.n_ple, 1);
        assert_eq!(map.hc_streams, 4);
        assert_eq!(map.period_pattern, "RRRS");
        assert_eq!(map.layers[3].mixer, MixerKind::SparseAttn { top_k_blocks: 32 });
    }

    #[test]
    fn hybrid_site_parse_format_roundtrips_and_validation() {
        let cases = [
            ("hc_stream.0.0", HybridSite::HcStream { layer: 0, stream: 0 }),
            ("hc_stream.39.3", HybridSite::HcStream { layer: 39, stream: 3 }),
            ("ssm_state.2.7", HybridSite::SsmState { layer: 2, head: 7 }),
            ("ssm_gate.14", HybridSite::SsmGate { layer: 14 }),
            ("qsa_indexer.3", HybridSite::QsaIndexer { layer: 3 }),
            ("ple.0", HybridSite::Ple { layer: 0 }),
            ("shared_ffn.19", HybridSite::SharedFfn { layer: 19 }),
            ("routed_expert.11.63", HybridSite::RoutedExpert { layer: 11, expert: 63 }),
        ];

        let map = demo_hybrid_40l();
        for (raw, expected) in cases {
            let parsed = HybridSite::parse(raw).unwrap_or_else(|| panic!("failed to parse {raw}"));
            assert_eq!(parsed, expected);
            assert_eq!(parsed.label(), raw);
            assert_eq!(parsed.to_string(), raw);
            assert_eq!(HybridSite::from_str(raw).unwrap(), expected);
            assert!(parsed.is_valid_for(&map), "{raw} should be valid for demo_hybrid_40l");
        }

        // Cross-check invalid target constraints against the 40L hybrid map.
        assert!(!HybridSite::HcStream { layer: 0, stream: 4 }.is_valid_for(&map));
        assert!(!HybridSite::QsaIndexer { layer: 0 }.is_valid_for(&map));
        assert!(!HybridSite::SsmGate { layer: 3 }.is_valid_for(&map));
        assert!(!HybridSite::Ple { layer: 1 }.is_valid_for(&map));
        assert!(!HybridSite::RoutedExpert { layer: 0, expert: 64 }.is_valid_for(&map));

        // Malformed site names must fail cleanly.
        for bad in [
            "",
            "hc_stream.0",
            "hc_stream.0.1.2",
            "hc_stream.+0.1",
            "ssm_state.1",
            "ssm_gate",
            "qsa_indexer.x",
            "ple.-1",
            "shared_ffn.0.1",
            "routed_expert.1",
            "unknown.0",
        ] {
            assert_eq!(HybridSite::parse(bad), None, "should reject {bad:?}");
            assert!(HybridSite::from_str(bad).is_err(), "FromStr should reject {bad:?}");
        }
    }

    #[test]
    fn from_model_config_builds_dense_moe_and_hybrid_maps() {
        let mut cfg: ModelConfig = serde_json::from_value(json!({
            "name": "tiny-rdram-moe",
            "arch_type": "rdram-moe",
            "dim": 256,
            "hidden_dim": 512,
            "n_layers": 8,
            "n_heads": 8,
            "n_kv_heads": 2,
            "vocab_size": 4096,
            "n_experts": 16,
            "n_experts_active": 2,
            "shared_hidden_dim": 256
        }))
        .expect("valid ModelConfig");

        let standard = HybridArchitectureMap::from_model_config(&cfg);
        assert_eq!(standard.schema, SCHEMA);
        assert_eq!(standard.model_name, "tiny-rdram-moe");
        assert_eq!(standard.layers.len(), 8);
        assert_eq!(standard.n_dense_attn, 8);
        assert_eq!(standard.n_recurrent, 0);
        assert_eq!(standard.n_sparse_attn, 0);
        assert_eq!(standard.hc_streams, 1);
        assert_eq!(standard.period_pattern, "D");
        assert_eq!(standard.total_routed_experts, 8 * 16);
        assert_eq!(standard.shared_expert_layers, 8);

        // Enrich extra fields with hybrid GDN/QSA/HC/PLE metadata and verify detection.
        cfg.extra.insert("full_attention_interval".into(), json!(4));
        cfg.extra.insert("qsa.top_k_blocks".into(), json!(12));
        cfg.extra.insert("hyper_connection.count".into(), json!(4));
        cfg.extra.insert("ple.layers".into(), json!([0, 4]));
        cfg.extra.insert("compress_ratio".into(), json!(2));

        let hybrid = HybridArchitectureMap::from_model_config(&cfg);
        assert_eq!(hybrid.n_recurrent, 6);
        assert_eq!(hybrid.n_sparse_attn, 2);
        assert_eq!(hybrid.n_dense_attn, 0);
        assert_eq!(hybrid.n_ple, 2);
        assert_eq!(hybrid.hc_streams, 4);
        assert_eq!(hybrid.period_pattern, "RRRS");
        assert!(hybrid.layers[0].has_ple);
        assert!(hybrid.layers[4].has_ple);
        assert_eq!(hybrid.layers[3].mixer, MixerKind::SparseAttn { top_k_blocks: 12 });
        assert_eq!(hybrid.layers[0].compress_ratio, 2);
    }

    #[test]
    fn demo_hybrid_40l_matches_blueprint_and_serializes() {
        let map = demo_hybrid_40l();
        assert_eq!(map.layers.len(), 40);
        assert_eq!(map.n_recurrent, 30);
        assert_eq!(map.n_sparse_attn, 10);
        assert_eq!(map.n_ple, 1);
        assert_eq!(map.hc_streams, 4);
        assert_eq!(map.period_pattern, "RRRS");

        let json_str = serde_json::to_string(&map).expect("serialize HybridArchitectureMap");
        let roundtrip: HybridArchitectureMap = serde_json::from_str(&json_str).expect("deserialize");
        assert_eq!(roundtrip, map);

        let l0_sites = map.layers[0].valid_hybrid_sites();
        assert!(l0_sites.contains(&"hc_stream.0.0".to_string()));
        assert!(l0_sites.contains(&"hc_stream.0.3".to_string()));
        assert!(l0_sites.contains(&"ssm_state.0.0".to_string()));
        assert!(l0_sites.contains(&"ssm_gate.0".to_string()));
        assert!(l0_sites.contains(&"ple.0".to_string()));
        assert!(l0_sites.contains(&"shared_ffn.0".to_string()));
        assert!(l0_sites.contains(&"routed_expert.0.0".to_string()));

        let l3_sites = map.layers[3].valid_hybrid_sites();
        assert!(l3_sites.contains(&"qsa_indexer.3".to_string()));
        assert!(!l3_sites.contains(&"ple.3".to_string()));
    }

    #[test]
    fn gguf_metadata_rejects_oom_dos_caps_and_clamps_infallible_path() {
        let mut huge_layers = BTreeMap::new();
        huge_layers.insert("block_count".into(), json!(u64::MAX));
        assert!(HybridArchitectureMap::try_from_gguf_metadata(&huge_layers).is_err());
        let clamped = HybridArchitectureMap::from_gguf_metadata(&huge_layers);
        assert_eq!(clamped.layers.len(), MAX_HYBRID_LAYERS);

        let mut huge_hc = BTreeMap::new();
        huge_hc.insert("block_count".into(), json!(4));
        huge_hc.insert("hyper_connection.count".into(), json!(MAX_HC_STREAMS + 1));
        assert!(HybridArchitectureMap::try_from_gguf_metadata(&huge_hc).is_err());

        let mut huge_experts = BTreeMap::new();
        huge_experts.insert("block_count".into(), json!(4));
        huge_experts.insert("expert_count".into(), json!(MAX_MOE_ROUTED_EXPERTS + 1));
        assert!(HybridArchitectureMap::try_from_gguf_metadata(&huge_experts).is_err());
    }

    #[test]
    fn gguf_metadata_handles_jamba_zero_kv_deepseek_leading_dense_linear_attn_and_hybrid_counts() {
        // 1. Jamba-style zero-KV layers (`attention.head_count_kv` array with 0 -> RecurrentSsm)
        let mut jamba = BTreeMap::new();
        jamba.insert("general.architecture".into(), json!("jamba"));
        jamba.insert("jamba.block_count".into(), json!(8));
        jamba.insert("jamba.attention.head_count_kv".into(), json!([0, 0, 0, 8, 0, 0, 0, 8]));
        let jmap = HybridArchitectureMap::try_from_gguf_metadata(&jamba).unwrap();
        assert_eq!(jmap.n_recurrent, 6);
        assert_eq!(jmap.n_dense_attn, 2);
        assert_eq!(jmap.period_pattern, "RRRD");

        // 2. DeepSeek-style leading_dense_block_count + dense anchor shared-expert guard
        let mut ds = BTreeMap::new();
        ds.insert("general.architecture".into(), json!("deepseek2"));
        ds.insert("deepseek2.block_count".into(), json!(6));
        ds.insert("deepseek2.leading_dense_block_count".into(), json!(2));
        ds.insert("deepseek2.expert_count".into(), json!(64));
        ds.insert("deepseek2.expert_used_count".into(), json!(6));
        ds.insert("deepseek2.expert_shared_count".into(), json!(2));
        let dsmap = HybridArchitectureMap::try_from_gguf_metadata(&ds).unwrap();
        assert_eq!(dsmap.layers[0].moe_routed_experts, 0);
        assert_eq!(dsmap.layers[1].moe_routed_experts, 0);
        assert!(!dsmap.layers[0].has_shared_expert);
        assert_eq!(dsmap.layers[2].moe_routed_experts, 64);
        assert!(dsmap.layers[2].has_shared_expert);
        assert_eq!(dsmap.total_routed_experts, 4 * 64);
        assert_eq!(dsmap.shared_expert_layers, 4);

        // Dense anchor model (n_experts == 0) must NEVER mark has_shared_expert = true
        let mut dense_anchor = BTreeMap::new();
        dense_anchor.insert("block_count".into(), json!(4));
        dense_anchor.insert("expert_count".into(), json!(0));
        dense_anchor.insert("expert_shared_count".into(), json!(1));
        dense_anchor.insert("shared_hidden_dim".into(), json!(512));
        let dmap = HybridArchitectureMap::try_from_gguf_metadata(&dense_anchor).unwrap();
        assert_eq!(dmap.shared_expert_layers, 0);
        assert!(dmap.layers.iter().all(|l| !l.has_shared_expert));

        // 3. linear_attention & ssm_layers keys + n_hybrid summary count
        let mut lin = BTreeMap::new();
        lin.insert("block_count".into(), json!(4));
        lin.insert("ssm_layers".into(), json!([0, 2]));
        let lmap = HybridArchitectureMap::try_from_gguf_metadata(&lin).unwrap();
        assert_eq!(lmap.n_recurrent, 2);
        assert_eq!(lmap.n_dense_attn, 2);

        let mut hyb = BTreeMap::new();
        hyb.insert("block_count".into(), json!(3));
        hyb.insert("layer_types".into(), json!(["linear_attention", "hybrid", "dense"]));
        let hmap = HybridArchitectureMap::try_from_gguf_metadata(&hyb).unwrap();
        assert_eq!(hmap.n_recurrent, 1);
        assert_eq!(hmap.n_hybrid, 1);
        assert_eq!(hmap.n_dense_attn, 1);

        // 4. Conservative HybridSite bounds reject absurd head/stream/expert indices
        assert!(HybridSite::SsmState { layer: 0, head: 7 }.is_valid_for(&hmap));
        assert!(!HybridSite::SsmState { layer: 0, head: MAX_HYBRID_SITE_INDEX + 1 }.is_valid_for(&hmap));
    }
}
