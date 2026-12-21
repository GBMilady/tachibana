//! Parent -> shard quantization policy matrix and container compatibility engine.
//!
//! Classifies source-to-target quantization conversions across Tachibana's native pure-Rust
//! kernels (`F32`, `F16`, `BF16`, `FP8_E4M3`, `Q8_0`, `Q4_0`, `Q4_K`, `Q5_K`, `Q6_K`,
//! `IQ4_NL`, `TQ1_0`, `TQ2_0`, `MXFP4`, and the `n64-qat` cartridge plan) and external
//! GGUF / Unsloth Dynamic / SafeTensors / ONNX / NPZ quantization schemes.
//!
//! Every `(quant, container)` pair is classified accurately into [`ContainerSupport::Native`],
//! [`ContainerSupport::PackedMetadata`], or [`ContainerSupport::Unsupported`], avoiding the
//! common pitfall of assuming GGUF block-quantized formats are valid direct targets for
//! SafeTensors, ONNX, NPZ, or N64 `LNM2` cartridge binaries.

use anyhow::{anyhow, Result};
use serde::{Deserialize, Serialize};
use std::fmt;
use std::str::FromStr;

/// JSON schema identifier for quantization policy evaluation reports.
pub const SCHEMA_QUANT_POLICY: &str = "tachibana/quant-policy/v1";

/// Sub-3-bit threshold below which a quantized parent suffers severe discrete grid collapse
/// if re-quantized into another quantized format.
const LOW_BIT_PARENT_MAX_BITS: f64 = 3.0;

/// Target binary container format for quantized weight storage.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ContainerFormat {
    /// HuggingFace SafeTensors archive (`.safetensors`).
    SafeTensors,
    /// GGML / llama.cpp GGUF v2/v3 container (`.gguf`).
    Gguf,
    /// LaiN64 N64 cartridge binary weight format (`.lnm2`).
    Lnm2,
    /// Open Neural Network Exchange graph/weights container (`.onnx`).
    Onnx,
    /// Compressed NumPy archive (`.npz`).
    Npz,
}

impl ContainerFormat {
    /// All supported container formats in canonical display order.
    pub const ALL: [ContainerFormat; 5] = [
        ContainerFormat::SafeTensors,
        ContainerFormat::Gguf,
        ContainerFormat::Lnm2,
        ContainerFormat::Onnx,
        ContainerFormat::Npz,
    ];

    /// Canonical lowercase container identifier.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::SafeTensors => "safetensors",
            Self::Gguf => "gguf",
            Self::Lnm2 => "lnm2",
            Self::Onnx => "onnx",
            Self::Npz => "npz",
        }
    }

    /// Parses a container name case-insensitively, accepting common aliases.
    pub fn parse(raw: &str) -> Option<Self> {
        match normalize_key(raw).as_str() {
            "safetensors" | "safe_tensors" | "safetensor" | "safe_tensor" | "st" | "hf" => {
                Some(Self::SafeTensors)
            }
            "gguf" | "ggml" => Some(Self::Gguf),
            "lnm2" | "n64" | "cart" | "cartridge" | "lain64" => Some(Self::Lnm2),
            "onnx" => Some(Self::Onnx),
            "npz" | "numpy" => Some(Self::Npz),
            _ => None,
        }
    }
}

impl fmt::Display for ContainerFormat {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for ContainerFormat {
    type Err = anyhow::Error;

    fn from_str(s: &str) -> Result<Self> {
        Self::parse(s).ok_or_else(|| {
            anyhow!(
                "unknown container format `{s}` (expected one of: safetensors, gguf, lnm2, onnx, npz)"
            )
        })
    }
}

/// Level of support a container provides for storing a given quantization scheme directly.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ContainerSupport {
    /// First-class dtype or block encoding defined natively by the container specification.
    Native,
    /// Stored via packed byte/integer tensors alongside companion scale tensors or metadata.
    PackedMetadata,
    /// Not a valid direct target representation for this container without transcoding.
    Unsupported,
}

impl ContainerSupport {
    /// Returns `true` when the container can store the scheme (natively or via standard packing).
    pub const fn is_supported(self) -> bool {
        !matches!(self, Self::Unsupported)
    }

    /// Canonical lowercase label.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Native => "native",
            Self::PackedMetadata => "packed_metadata",
            Self::Unsupported => "unsupported",
        }
    }
}

impl fmt::Display for ContainerSupport {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Taxonomy family for a weight precision or quantization scheme.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum QuantFamily {
    /// Standard IEEE-754 / bfloat floating-point formats (`fp64`, `fp32`, `fp16`, `bf16`).
    Float,
    /// 8-bit floating-point formats (`fp8_e4m3`, `fp8_e5m2`).
    Fp8,
    /// Uniform integer and legacy GGML uniform block formats (`int8`, `q8_0`, `q4_0`, `int4`, `int2`).
    Int,
    /// GGML K-quant super-block formats (`q2_k`, `q3_k`, `q4_k`, `q5_k`, `q6_k`, `q8_k`).
    Kquant,
    /// GGML importance-weighted / non-linear I-quant formats (`iq1_*`, `iq2_*`, `iq3_*`, `iq4_*`).
    Iquants,
    /// OCP / hardware microscaling floating-point formats (`mxfp4`, `nvfp4`).
    Microscaling,
    /// Ternary (`{-1, 0, +1}`) weight formats (`tq1_0`, `tq2_0`, `ternary`).
    Ternary,
    /// LaiN64 N64 cartridge quantization-aware trained plan (`n64-qat`).
    N64Qat,
}

impl QuantFamily {
    /// Canonical lowercase family identifier.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Float => "float",
            Self::Fp8 => "fp8",
            Self::Int => "int",
            Self::Kquant => "kquant",
            Self::Iquants => "iquants",
            Self::Microscaling => "microscaling",
            Self::Ternary => "ternary",
            Self::N64Qat => "n64_qat",
        }
    }
}

impl fmt::Display for QuantFamily {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Outcome severity of a parent -> target quantization conversion policy check.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PolicySeverity {
    /// Recommended single-stage conversion or lossless pass-through for this container.
    Optimal,
    /// Informational dequantization / upcast fold (e.g. quantized -> `fp16`/`bf16`) that adds
    /// no new quantization noise but cannot recover precision lost in the parent.
    UpcastFoldInfo,
    /// Valid single-stage conversion with notable precision, range, or perplexity loss risk.
    LossyWarning,
    /// Quantized-to-quantized conversion that incurs dequantize-then-requantize stacking noise.
    DoubleQuantWarning,
    /// Re-quantizing an already sub-3-bit parent (`< 3.0` bpw) causes severe grid collapse.
    LowBitParentWarning,
    /// Wasteful upcast (e.g. quantized -> `fp32`/`fp64` or `fp16` -> `fp32`) that bloats memory
    /// and disk footprint without recovering meaningful precision.
    OverkillWarning,
    /// The target quantization is unsupported in the requested container format.
    Unsupported,
}

impl PolicySeverity {
    /// Canonical lowercase severity label.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Optimal => "optimal",
            Self::UpcastFoldInfo => "upcast_fold_info",
            Self::LossyWarning => "lossy_warning",
            Self::DoubleQuantWarning => "double_quant_warning",
            Self::LowBitParentWarning => "low_bit_parent_warning",
            Self::OverkillWarning => "overkill_warning",
            Self::Unsupported => "unsupported",
        }
    }

    /// Returns `true` for warning severities that succeed technically but merit review.
    pub const fn is_warning(self) -> bool {
        matches!(
            self,
            Self::LossyWarning
                | Self::DoubleQuantWarning
                | Self::LowBitParentWarning
                | Self::OverkillWarning
        )
    }
}

impl fmt::Display for PolicySeverity {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Compatibility verdict for storing a single [`QuantSpec`] inside one [`ContainerFormat`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ContainerCompatibility {
    pub container: ContainerFormat,
    pub support: ContainerSupport,
    pub note: String,
}

/// Complete specification of a recognized precision or quantization scheme.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct QuantSpec {
    /// Canonical identifier (e.g. `"fp16"`, `"q4_k"`, `"n64-qat"`, `"ud-iq2_xs"`).
    pub canonical: String,
    /// Display name for UI and tables.
    pub display_name: String,
    /// Quantization taxonomy family.
    pub family: QuantFamily,
    /// Exact average storage bits per weight including block scales where defined.
    pub avg_bits: f64,
    /// `true` when Tachibana ships a native pure-Rust inference kernel for this representation.
    pub tachibana_native_kernel: bool,
    /// Standard GGML tensor type ID when defined in the GGUF specification.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ggml_type_id: Option<u32>,
    /// `true` when resolved from an Unsloth Dynamic (`ud-*`) mixed-precision GGUF prefix.
    #[serde(default)]
    pub unsloth_dynamic: bool,
    /// Recognized normalized aliases that resolve to this scheme.
    pub aliases: Vec<String>,
    /// Preferred target containers for storing this quantization scheme.
    pub recommended_containers: Vec<ContainerFormat>,
    /// Concise technical description of storage layout and scale metadata.
    pub summary: String,
}

impl QuantSpec {
    /// Returns `true` when the scheme is quantized rather than standard full/half float.
    pub const fn is_quantized(&self) -> bool {
        !matches!(self.family, QuantFamily::Float)
    }

    /// Returns `true` when the scheme is an ultra-low-bit quantized format (`< 3.0` bpw).
    pub fn is_low_bit(&self) -> bool {
        self.is_quantized() && self.avg_bits < LOW_BIT_PARENT_MAX_BITS
    }
}

/// Policy decision for converting `source` weights into `target` weights inside `container`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ConversionDecision {
    pub schema: String,
    pub source: QuantSpec,
    pub target: QuantSpec,
    pub container: ContainerFormat,
    pub container_support: ContainerSupport,
    pub severity: PolicySeverity,
    pub supported: bool,
    /// Exact `target.avg_bits / source.avg_bits` footprint ratio.
    pub estimated_size_ratio: f64,
    /// `true` when converting from one quantized scheme to a distinct quantized scheme.
    pub double_quant_risk: bool,
    /// Whether Tachibana can run the target tensor type on its pure-Rust native engine.
    pub target_tachibana_native_kernel: bool,
    /// Explanation of quantization stacking / grid mismatch noise when applicable.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stacking_noise_note: Option<String>,
    /// Explanation of why `target` has the reported [`ContainerSupport`] in `container`.
    pub container_note: String,
    /// Actionable engineering recommendation.
    pub recommendation: String,
}

/// Parent-to-all-targets policy sweep for one source precision and target container.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SourceSweepReport {
    pub schema: String,
    pub source: QuantSpec,
    pub container: ContainerFormat,
    pub entries: Vec<ConversionDecision>,
}

/// Complete `N x N` parent-to-target conversion policy matrix for one container.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PolicyMatrixReport {
    pub schema: String,
    pub container: ContainerFormat,
    pub schemes: Vec<QuantSpec>,
    pub decisions: Vec<ConversionDecision>,
}

/// Schema-wrapped catalog of all recognized quantization schemes and container formats.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SchemeCatalogReport {
    pub schema: String,
    pub schemes: Vec<QuantSpec>,
    pub containers: Vec<ContainerFormat>,
}

struct SchemeDef {
    canonical: &'static str,
    display_name: &'static str,
    family: QuantFamily,
    avg_bits: f64,
    tachibana_native_kernel: bool,
    ggml_type_id: Option<u32>,
    aliases: &'static [&'static str],
    recommended_containers: &'static [ContainerFormat],
    summary: &'static str,
}

const SCHEME_DEFS: &[SchemeDef] = &[
    // ---- Float --------------------------------------------------------------------------
    SchemeDef {
        canonical: "fp64",
        display_name: "FP64",
        family: QuantFamily::Float,
        avg_bits: 64.0,
        tachibana_native_kernel: false,
        ggml_type_id: Some(28),
        aliases: &["f64", "float64", "double"],
        recommended_containers: &[ContainerFormat::SafeTensors, ContainerFormat::Npz, ContainerFormat::Onnx],
        summary: "IEEE-754 binary64 double-precision float (header-only GGML_TYPE_F64 = 28).",
    },
    SchemeDef {
        canonical: "fp32",
        display_name: "FP32",
        family: QuantFamily::Float,
        avg_bits: 32.0,
        tachibana_native_kernel: true,
        ggml_type_id: Some(0),
        aliases: &["f32", "float32", "float", "full"],
        recommended_containers: &[ContainerFormat::SafeTensors, ContainerFormat::Gguf, ContainerFormat::Onnx],
        summary: "IEEE-754 binary32 master float; native pure-Rust kernel (GGML_TYPE_F32 = 0).",
    },
    SchemeDef {
        canonical: "fp16",
        display_name: "FP16",
        family: QuantFamily::Float,
        avg_bits: 16.0,
        tachibana_native_kernel: true,
        ggml_type_id: Some(1),
        aliases: &["f16", "float16", "half"],
        recommended_containers: &[ContainerFormat::SafeTensors, ContainerFormat::Gguf, ContainerFormat::Onnx],
        summary: "IEEE-754 binary16 half-precision float; native pure-Rust kernel (GGML_TYPE_F16 = 1).",
    },
    SchemeDef {
        canonical: "bf16",
        display_name: "BF16",
        family: QuantFamily::Float,
        avg_bits: 16.0,
        tachibana_native_kernel: true,
        ggml_type_id: Some(30),
        aliases: &["bfloat16"],
        recommended_containers: &[ContainerFormat::SafeTensors, ContainerFormat::Gguf, ContainerFormat::Onnx],
        summary: "Brain floating-point 16-bit (8-bit exponent, 7-bit mantissa); native pure-Rust kernel (GGML_TYPE_BF16 = 30).",
    },
    // ---- FP8 ----------------------------------------------------------------------------
    SchemeDef {
        canonical: "fp8_e4m3",
        display_name: "FP8-E4M3",
        family: QuantFamily::Fp8,
        avg_bits: 8.0,
        tachibana_native_kernel: true,
        ggml_type_id: None,
        aliases: &["fp8", "f8_e4m3", "fp8_e4m3fn", "e4m3", "e4m3fn", "fp8e4m3"],
        recommended_containers: &[ContainerFormat::SafeTensors, ContainerFormat::Onnx],
        summary: "OCP FP8 E4M3FN (1 byte/weight, no Inf); native pure-Rust SafeTensors kernel (WeightDtype::Fp8E4M3).",
    },
    SchemeDef {
        canonical: "fp8_e5m2",
        display_name: "FP8-E5M2",
        family: QuantFamily::Fp8,
        avg_bits: 8.0,
        tachibana_native_kernel: false,
        ggml_type_id: None,
        aliases: &["f8_e5m2", "e5m2", "fp8e5m2"],
        recommended_containers: &[ContainerFormat::SafeTensors, ContainerFormat::Onnx],
        summary: "OCP FP8 E5M2 (wide exponent, 2-bit mantissa; primarily intended for gradients rather than weights).",
    },
    // ---- LaiN64 N64-QAT -----------------------------------------------------------------
    SchemeDef {
        canonical: "n64-qat",
        display_name: "N64-QAT",
        family: QuantFamily::N64Qat,
        avg_bits: 4.25,
        tachibana_native_kernel: true,
        ggml_type_id: None,
        aliases: &["n64_qat", "n64qat", "n64", "lain64_qat", "qat_q4"],
        recommended_containers: &[ContainerFormat::Lnm2],
        summary: "LaiN64 N64 cartridge QAT plan (Q4-g64 at 4.25 bpw, optional 2.0-2.25 bpw ternary FFN/QK, INT8 KV); native Tachibana engine.",
    },
    // ---- Integer & Legacy GGML Blocks ---------------------------------------------------
    SchemeDef {
        canonical: "int8",
        display_name: "INT8",
        family: QuantFamily::Int,
        avg_bits: 8.0,
        tachibana_native_kernel: false,
        ggml_type_id: Some(24),
        aliases: &["i8", "s8", "w8", "w8a8", "w8a16"],
        recommended_containers: &[ContainerFormat::SafeTensors, ContainerFormat::Onnx, ContainerFormat::Npz],
        summary: "8-bit signed integer weights with per-channel/group scale metadata (GGML_TYPE_I8 = 24 is unscaled header-only).",
    },
    SchemeDef {
        canonical: "q8_0",
        display_name: "Q8_0",
        family: QuantFamily::Int,
        avg_bits: 8.5, // 34 bytes / 32 elems
        tachibana_native_kernel: true,
        ggml_type_id: Some(8),
        aliases: &["q8"],
        recommended_containers: &[ContainerFormat::Gguf],
        summary: "GGML Q8_0 (32 int8 weights + 1 f16 scale = 34 B/block, 8.5 bpw); native pure-Rust kernel (GGML_TYPE_Q8_0 = 8).",
    },
    SchemeDef {
        canonical: "q5_1",
        display_name: "Q5_1",
        family: QuantFamily::Int,
        avg_bits: 6.0, // 24 bytes / 32 elems
        tachibana_native_kernel: false,
        ggml_type_id: Some(7),
        aliases: &[],
        recommended_containers: &[ContainerFormat::Gguf],
        summary: "GGML Q5_1 asymmetric 5-bit block (24 B / 32 elems, 6.0 bpw; external llama-server provider, GGML_TYPE_Q5_1 = 7).",
    },
    SchemeDef {
        canonical: "q5_0",
        display_name: "Q5_0",
        family: QuantFamily::Int,
        avg_bits: 5.5, // 22 bytes / 32 elems
        tachibana_native_kernel: false,
        ggml_type_id: Some(6),
        aliases: &[],
        recommended_containers: &[ContainerFormat::Gguf],
        summary: "GGML Q5_0 symmetric 5-bit block (22 B / 32 elems, 5.5 bpw; external llama-server provider, GGML_TYPE_Q5_0 = 6).",
    },
    SchemeDef {
        canonical: "q4_1",
        display_name: "Q4_1",
        family: QuantFamily::Int,
        avg_bits: 5.0, // 20 bytes / 32 elems
        tachibana_native_kernel: false,
        ggml_type_id: Some(3),
        aliases: &[],
        recommended_containers: &[ContainerFormat::Gguf],
        summary: "GGML Q4_1 asymmetric 4-bit block (20 B / 32 elems, 5.0 bpw; external llama-server provider, GGML_TYPE_Q4_1 = 3).",
    },
    SchemeDef {
        canonical: "q4_0",
        display_name: "Q4_0",
        family: QuantFamily::Int,
        avg_bits: 4.5, // 18 bytes / 32 elems
        tachibana_native_kernel: true,
        ggml_type_id: Some(2),
        aliases: &["q4"],
        recommended_containers: &[ContainerFormat::Gguf],
        summary: "GGML Q4_0 symmetric 4-bit block (18 B / 32 elems, 4.5 bpw); native pure-Rust kernel (GGML_TYPE_Q4_0 = 2).",
    },
    SchemeDef {
        canonical: "int4",
        display_name: "INT4",
        family: QuantFamily::Int,
        avg_bits: 4.0,
        tachibana_native_kernel: false,
        ggml_type_id: None,
        aliases: &["i4", "w4", "w4a16", "gptq4", "awq4", "nf4"],
        recommended_containers: &[ContainerFormat::SafeTensors, ContainerFormat::Onnx, ContainerFormat::Npz],
        summary: "Packed 4-bit integer weights (GPTQ/AWQ/ONNX INT4) stored with companion scale/zero-point tensors.",
    },
    SchemeDef {
        canonical: "int2",
        display_name: "INT2",
        family: QuantFamily::Int,
        avg_bits: 2.0,
        tachibana_native_kernel: false,
        ggml_type_id: None,
        aliases: &["i2", "w2", "w2a16"],
        recommended_containers: &[ContainerFormat::SafeTensors, ContainerFormat::Onnx, ContainerFormat::Npz],
        summary: "Packed 2-bit integer weights with companion scale tensors; extreme compression with high PTQ loss.",
    },
    // ---- GGML K-Quants ------------------------------------------------------------------
    SchemeDef {
        canonical: "q8_k",
        display_name: "Q8_K",
        family: QuantFamily::Kquant,
        avg_bits: 9.125, // 292 bytes / 256 elems
        tachibana_native_kernel: false,
        ggml_type_id: Some(15),
        aliases: &["q8_k_xl"],
        recommended_containers: &[ContainerFormat::Gguf],
        summary: "GGML Q8_K super-block (292 B / 256 elems, 9.125 bpw; external llama-server provider, GGML_TYPE_Q8_K = 15).",
    },
    SchemeDef {
        canonical: "q6_k",
        display_name: "Q6_K",
        family: QuantFamily::Kquant,
        avg_bits: 6.5625, // 210 bytes / 256 elems
        tachibana_native_kernel: true,
        ggml_type_id: Some(14),
        aliases: &["q6_k_m", "q6_k_s", "q6_k_l", "q6_k_xl"],
        recommended_containers: &[ContainerFormat::Gguf],
        summary: "GGML Q6_K super-block (210 B / 256 elems, 6.5625 bpw); native pure-Rust kernel (GGML_TYPE_Q6_K = 14).",
    },
    SchemeDef {
        canonical: "q5_k",
        display_name: "Q5_K",
        family: QuantFamily::Kquant,
        avg_bits: 5.5, // 176 bytes / 256 elems
        tachibana_native_kernel: true,
        ggml_type_id: Some(13),
        aliases: &["q5_k_m", "q5_k_s", "q5_k_l", "q5_k_xl"],
        recommended_containers: &[ContainerFormat::Gguf],
        summary: "GGML Q5_K super-block (176 B / 256 elems, 5.5 bpw); native pure-Rust kernel (GGML_TYPE_Q5_K = 13).",
    },
    SchemeDef {
        canonical: "q4_k",
        display_name: "Q4_K",
        family: QuantFamily::Kquant,
        avg_bits: 4.5, // 144 bytes / 256 elems
        tachibana_native_kernel: true,
        ggml_type_id: Some(12),
        aliases: &["q4_k_m", "q4_k_s", "q4_k_l", "q4_k_xl"],
        recommended_containers: &[ContainerFormat::Gguf],
        summary: "GGML Q4_K super-block (144 B / 256 elems, 4.5 bpw); native pure-Rust kernel (GGML_TYPE_Q4_K = 12).",
    },
    SchemeDef {
        canonical: "q3_k",
        display_name: "Q3_K",
        family: QuantFamily::Kquant,
        avg_bits: 3.4375, // 110 bytes / 256 elems
        tachibana_native_kernel: false,
        ggml_type_id: Some(11),
        aliases: &["q3_k_s", "q3_k_m", "q3_k_l", "q3_k_xl"],
        recommended_containers: &[ContainerFormat::Gguf],
        summary: "GGML Q3_K super-block (110 B / 256 elems, 3.4375 bpw; external llama-server provider, GGML_TYPE_Q3_K = 11).",
    },
    SchemeDef {
        canonical: "q2_k",
        display_name: "Q2_K",
        family: QuantFamily::Kquant,
        avg_bits: 2.625, // 84 bytes / 256 elems
        tachibana_native_kernel: false,
        ggml_type_id: Some(10),
        aliases: &["q2_k_s", "q2_k_m", "q2_k_l", "q2_k_xl"],
        recommended_containers: &[ContainerFormat::Gguf],
        summary: "GGML Q2_K super-block (84 B / 256 elems, 2.625 bpw; external llama-server provider, GGML_TYPE_Q2_K = 10).",
    },
    // ---- GGML I-Quants ------------------------------------------------------------------
    SchemeDef {
        canonical: "iq4_nl",
        display_name: "IQ4_NL",
        family: QuantFamily::Iquants,
        avg_bits: 4.5, // 18 bytes / 32 elems
        tachibana_native_kernel: true,
        ggml_type_id: Some(20),
        aliases: &[],
        recommended_containers: &[ContainerFormat::Gguf],
        summary: "GGML IQ4_NL non-linear 4-bit LUT block (18 B / 32 elems, 4.5 bpw); native pure-Rust kernel (GGML_TYPE_IQ4_NL = 20).",
    },
    SchemeDef {
        canonical: "iq4_xs",
        display_name: "IQ4_XS",
        family: QuantFamily::Iquants,
        avg_bits: 4.25, // 136 bytes / 256 elems
        tachibana_native_kernel: false,
        ggml_type_id: Some(23),
        aliases: &[],
        recommended_containers: &[ContainerFormat::Gguf],
        summary: "GGML IQ4_XS non-linear 4-bit super-block (136 B / 256 elems, 4.25 bpw; external llama-server provider, GGML_TYPE_IQ4_XS = 23).",
    },
    SchemeDef {
        canonical: "iq3_s",
        display_name: "IQ3_S",
        family: QuantFamily::Iquants,
        avg_bits: 3.4375, // 110 bytes / 256 elems
        tachibana_native_kernel: false,
        ggml_type_id: Some(21),
        aliases: &["iq3_m"],
        recommended_containers: &[ContainerFormat::Gguf],
        summary: "GGML IQ3_S importance-quantized 3-bit super-block (110 B / 256 elems, 3.4375 bpw; GGML_TYPE_IQ3_S = 21).",
    },
    SchemeDef {
        canonical: "iq3_xxs",
        display_name: "IQ3_XXS",
        family: QuantFamily::Iquants,
        avg_bits: 3.0625, // 98 bytes / 256 elems
        tachibana_native_kernel: false,
        ggml_type_id: Some(18),
        aliases: &["iq3_xs"],
        recommended_containers: &[ContainerFormat::Gguf],
        summary: "GGML IQ3_XXS ultra-compact 3-bit super-block (98 B / 256 elems, 3.0625 bpw; GGML_TYPE_IQ3_XXS = 18).",
    },
    SchemeDef {
        canonical: "iq2_s",
        display_name: "IQ2_S",
        family: QuantFamily::Iquants,
        avg_bits: 2.5625, // 82 bytes / 256 elems
        tachibana_native_kernel: false,
        ggml_type_id: Some(22),
        aliases: &["iq2_m"],
        recommended_containers: &[ContainerFormat::Gguf],
        summary: "GGML IQ2_S 2-bit codebook super-block (82 B / 256 elems, 2.5625 bpw; GGML_TYPE_IQ2_S = 22).",
    },
    SchemeDef {
        canonical: "iq2_xs",
        display_name: "IQ2_XS",
        family: QuantFamily::Iquants,
        avg_bits: 2.3125, // 74 bytes / 256 elems
        tachibana_native_kernel: false,
        ggml_type_id: Some(17),
        aliases: &[],
        recommended_containers: &[ContainerFormat::Gguf],
        summary: "GGML IQ2_XS 2-bit codebook super-block (74 B / 256 elems, 2.3125 bpw; GGML_TYPE_IQ2_XS = 17).",
    },
    SchemeDef {
        canonical: "iq2_xxs",
        display_name: "IQ2_XXS",
        family: QuantFamily::Iquants,
        avg_bits: 2.0625, // 66 bytes / 256 elems
        tachibana_native_kernel: false,
        ggml_type_id: Some(16),
        aliases: &[],
        recommended_containers: &[ContainerFormat::Gguf],
        summary: "GGML IQ2_XXS extreme 2-bit codebook super-block (66 B / 256 elems, 2.0625 bpw; GGML_TYPE_IQ2_XXS = 16).",
    },
    SchemeDef {
        canonical: "iq1_m",
        display_name: "IQ1_M",
        family: QuantFamily::Iquants,
        avg_bits: 1.75, // 56 bytes / 256 elems
        tachibana_native_kernel: false,
        ggml_type_id: Some(29),
        aliases: &[],
        recommended_containers: &[ContainerFormat::Gguf],
        summary: "GGML IQ1_M 1.75-bit codebook super-block (56 B / 256 elems, 1.75 bpw; GGML_TYPE_IQ1_M = 29).",
    },
    SchemeDef {
        canonical: "iq1_s",
        display_name: "IQ1_S",
        family: QuantFamily::Iquants,
        avg_bits: 1.5625, // 50 bytes / 256 elems
        tachibana_native_kernel: false,
        ggml_type_id: Some(19),
        aliases: &[],
        recommended_containers: &[ContainerFormat::Gguf],
        summary: "GGML IQ1_S 1.5625-bit codebook super-block (50 B / 256 elems, 1.5625 bpw; GGML_TYPE_IQ1_S = 19).",
    },
    // ---- Microscaling (OCP MXFP4 / NVIDIA NVFP4) ----------------------------------------
    SchemeDef {
        canonical: "mxfp4",
        display_name: "MXFP4",
        family: QuantFamily::Microscaling,
        avg_bits: 4.25, // 17 bytes / 32 elems (16 B FP4 E2M1 + 1 B E8M0 shared exponent)
        tachibana_native_kernel: true,
        ggml_type_id: Some(39),
        aliases: &["mx_fp4", "ocp_mxfp4", "fp4_e2m1_e8m0"],
        recommended_containers: &[ContainerFormat::Gguf, ContainerFormat::SafeTensors],
        summary: "OCP MXFP4 E2M1 + shared E8M0 scale (17 B / 32 elems, 4.25 bpw); native pure-Rust kernel (GGML_TYPE_MXFP4 = 39).",
    },
    SchemeDef {
        canonical: "nvfp4",
        display_name: "NVFP4",
        family: QuantFamily::Microscaling,
        avg_bits: 4.5, // 9 bytes / 16 elems (8 B FP4 E2M1 + 1 B FP8 E4M3 scale)
        tachibana_native_kernel: false,
        ggml_type_id: None,
        aliases: &["nv_fp4", "fp4_e2m1_e4m3", "fp4"],
        recommended_containers: &[ContainerFormat::SafeTensors, ContainerFormat::Onnx],
        summary: "NVIDIA FP4 E2M1 + per-16 FP8 E4M3 scale (9 B / 16 elems, 4.5 bpw); packed SafeTensors/ModelOpt format.",
    },
    // ---- Ternary ------------------------------------------------------------------------
    SchemeDef {
        canonical: "tq2_0",
        display_name: "TQ2_0",
        family: QuantFamily::Ternary,
        avg_bits: 2.0625, // 66 bytes / 256 elems
        tachibana_native_kernel: true,
        ggml_type_id: Some(35),
        aliases: &["tq2"],
        recommended_containers: &[ContainerFormat::Gguf],
        summary: "GGML TQ2_0 2-bit unpacked ternary (66 B / 256 elems, 2.0625 bpw); native pure-Rust kernel (GGML_TYPE_TQ2_0 = 35).",
    },
    SchemeDef {
        canonical: "tq1_0",
        display_name: "TQ1_0",
        family: QuantFamily::Ternary,
        avg_bits: 1.6875, // 54 bytes / 256 elems
        tachibana_native_kernel: true,
        ggml_type_id: Some(34),
        aliases: &["tq1"],
        recommended_containers: &[ContainerFormat::Gguf],
        summary: "GGML TQ1_0 base-3 packed ternary (54 B / 256 elems, 1.6875 bpw); native pure-Rust kernel (GGML_TYPE_TQ1_0 = 34).",
    },
    SchemeDef {
        canonical: "ternary",
        display_name: "Ternary",
        family: QuantFamily::Ternary,
        avg_bits: 2.0,
        tachibana_native_kernel: false,
        ggml_type_id: None,
        aliases: &["bitnet", "bitnet_1_58", "b1_58", "t3", "1.58bit", "i2_s"],
        recommended_containers: &[ContainerFormat::SafeTensors, ContainerFormat::Npz, ContainerFormat::Onnx],
        summary: "Generic 2-bit packed ternary ({-1, 0, +1}) weights with scale metadata (use tq1_0/tq2_0 for GGUF or n64-qat for LNM2).",
    },
];

impl SchemeDef {
    fn to_spec(&self) -> QuantSpec {
        QuantSpec {
            canonical: self.canonical.to_string(),
            display_name: self.display_name.to_string(),
            family: self.family,
            avg_bits: self.avg_bits,
            tachibana_native_kernel: self.tachibana_native_kernel,
            ggml_type_id: self.ggml_type_id,
            unsloth_dynamic: false,
            aliases: self.aliases.iter().map(|s| (*s).to_string()).collect(),
            recommended_containers: self.recommended_containers.to_vec(),
            summary: self.summary.to_string(),
        }
    }
}

fn normalize_key(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    let mut prev_sep = false;
    for ch in raw.trim().chars() {
        let lower = ch.to_ascii_lowercase();
        if matches!(lower, '-' | '_' | ' ') {
            if !prev_sep && !out.is_empty() {
                out.push('_');
                prev_sep = true;
            }
        } else {
            out.push(lower);
            prev_sep = false;
        }
    }
    while out.ends_with('_') {
        out.pop();
    }
    out
}

fn compact_key(norm: &str) -> String {
    norm.chars().filter(|&c| c != '_').collect()
}

fn lookup_base_def(norm: &str) -> Option<&'static SchemeDef> {
    if let Some(found) = SCHEME_DEFS.iter().find(|def| {
        normalize_key(def.canonical) == norm || def.aliases.iter().any(|a| normalize_key(a) == norm)
    }) {
        return Some(found);
    }
    let compact = compact_key(norm);
    SCHEME_DEFS.iter().find(|def| {
        compact_key(&normalize_key(def.canonical)) == compact
            || def
                .aliases
                .iter()
                .any(|a| compact_key(&normalize_key(a)) == compact)
    })
}

/// Returns the deterministic catalog of all canonical quantization schemes.
pub fn list_schemes() -> Vec<QuantSpec> {
    SCHEME_DEFS.iter().map(SchemeDef::to_spec).collect()
}

/// Returns the full schema-wrapped catalog of schemes and container formats.
pub fn scheme_catalog() -> SchemeCatalogReport {
    SchemeCatalogReport {
        schema: SCHEMA_QUANT_POLICY.to_string(),
        schemes: list_schemes(),
        containers: ContainerFormat::ALL.to_vec(),
    }
}

/// Resolves a quantization scheme name or alias (case-, hyphen-, and underscore-insensitive),
/// including Unsloth Dynamic (`ud-*`) mixed-precision GGUF prefixes.
pub fn resolve_scheme(name: &str) -> Option<QuantSpec> {
    let norm = normalize_key(name);
    if norm.is_empty() {
        return None;
    }
    if let Some(def) = lookup_base_def(&norm) {
        return Some(def.to_spec());
    }
    let ud_rest = norm
        .strip_prefix("ud_")
        .or_else(|| norm.strip_prefix("unsloth_dynamic_"))?;
    let base = lookup_base_def(ud_rest)?;
    // Unsloth Dynamic is strictly a GGUF mixed-quantization distribution profile.
    if base.ggml_type_id.is_none()
        || base.family == QuantFamily::Float
        || base.canonical == "int8"
    {
        return None;
    }
    let mut spec = base.to_spec();
    spec.canonical = format!("ud-{}", base.canonical);
    spec.display_name = format!("UD-{}", base.display_name);
    spec.unsloth_dynamic = true;
    spec.aliases = vec![format!("ud_{}", base.canonical)];
    spec.recommended_containers = vec![ContainerFormat::Gguf];
    spec.summary = format!(
        "Unsloth Dynamic mixed-precision GGUF profile anchored on {} (sensitive layers kept higher precision; mixed GGML tensor types may include non-native layers).",
        base.display_name
    );
    Some(spec)
}

/// Evaluates whether a quantization scheme can be stored directly in `container`.
pub fn container_support(spec: &QuantSpec, container: ContainerFormat) -> ContainerCompatibility {
    let (support, note) = match container {
        ContainerFormat::Lnm2 => {
            if spec.family == QuantFamily::N64Qat {
                (
                    ContainerSupport::Native,
                    "LNM2 is LaiN64's native N64 cartridge binary format designed for n64-qat plans.".to_string(),
                )
            } else {
                (
                    ContainerSupport::Unsupported,
                    format!(
                        "LNM2 cartridge binaries only accept `n64-qat` plans; `{}` is not representable in LNM2 (use {} instead).",
                        spec.canonical,
                        join_containers(&spec.recommended_containers)
                    ),
                )
            }
        }
        ContainerFormat::Gguf => {
            if spec.unsloth_dynamic {
                let runtime_note = if spec.tachibana_native_kernel {
                    "base quant has a native pure-Rust kernel, though mixed-precision layers may require an external llama-server provider"
                } else {
                    "header-inspectable in Tachibana; execution requires an external llama-server provider"
                };
                (
                    ContainerSupport::Native,
                    format!(
                        "Native GGUF mixed-precision profile ({runtime_note})."
                    ),
                )
            } else if let Some(type_id) = spec.ggml_type_id {
                if spec.canonical == "int8" {
                    (
                        ContainerSupport::PackedMetadata,
                        format!(
                            "GGML_TYPE_I8 ({type_id}) stores unscaled int8 tensors; quantized weights require companion scale tensors (prefer `q8_0` in GGUF)."
                        ),
                    )
                } else if spec.tachibana_native_kernel {
                    (
                        ContainerSupport::Native,
                        format!(
                            "Native GGUF tensor type (GGML type id {type_id}) with Tachibana pure-Rust inference kernel."
                        ),
                    )
                } else {
                    (
                        ContainerSupport::Native,
                        format!(
                            "Native GGUF tensor type (GGML type id {type_id}; header-inspectable in Tachibana, executed via external llama-server provider)."
                        ),
                    )
                }
            } else {
                (
                    ContainerSupport::Unsupported,
                    format!(
                        "`{}` has no mainline GGML tensor type ID in GGUF (use {} instead, or target a native GGUF quant such as `q4_k`, `q8_0`, or `mxfp4`).",
                        spec.canonical,
                        join_containers(&spec.recommended_containers)
                    ),
                )
            }
        }
        ContainerFormat::SafeTensors => match spec.canonical.as_str() {
            "fp64" | "fp32" | "fp16" | "bf16" | "fp8_e4m3" | "fp8_e5m2" | "int8" => (
                ContainerSupport::Native,
                format!("First-class SafeTensors dtype for `{}`.", spec.display_name),
            ),
            "int4" | "mxfp4" | "nvfp4" | "int2" | "ternary" => (
                ContainerSupport::PackedMetadata,
                format!(
                    "`{}` is stored in SafeTensors as packed byte/int tensors with companion scale tensors and quantization metadata.",
                    spec.display_name
                ),
            ),
            "n64-qat" => (
                ContainerSupport::Unsupported,
                "SafeTensors stores unquantized QAT master weights (`fp32`/`bf16`/`fp16`) rather than packed `n64-qat` blocks; use `lnm2` for the N64 cartridge binary.".to_string(),
            ),
            _ => (
                ContainerSupport::Unsupported,
                format!(
                    "GGUF block-quantized scheme `{}` is not a native SafeTensors dtype; write to `gguf`, or target `mxfp4`/`nvfp4`/`int4`/`fp8_e4m3` for SafeTensors.",
                    spec.canonical
                ),
            ),
        },
        ContainerFormat::Onnx => match spec.canonical.as_str() {
            "fp64" | "fp32" | "fp16" | "bf16" | "fp8_e4m3" | "fp8_e5m2" | "int8" | "int4" => (
                ContainerSupport::Native,
                format!("Native ONNX IR tensor element type for `{}`.", spec.display_name),
            ),
            "mxfp4" | "nvfp4" | "int2" | "ternary" => (
                ContainerSupport::PackedMetadata,
                format!(
                    "`{}` is represented in ONNX via packed uint8/int initializers with QDQ or MatMulNBits scale nodes.",
                    spec.display_name
                ),
            ),
            "n64-qat" => (
                ContainerSupport::Unsupported,
                "`n64-qat` is specific to LaiN64's `lnm2` cartridge format and is not an ONNX runtime dtype.".to_string(),
            ),
            _ => (
                ContainerSupport::Unsupported,
                format!(
                    "GGUF block-quantized scheme `{}` is not supported as an ONNX tensor dtype; use `gguf`, or target `int4`/`int8`/`fp8_e4m3` for ONNX.",
                    spec.canonical
                ),
            ),
        },
        ContainerFormat::Npz => match spec.canonical.as_str() {
            "fp64" | "fp32" | "fp16" | "int8" => (
                ContainerSupport::Native,
                format!("Native NumPy dtype in NPZ for `{}`.", spec.display_name),
            ),
            "bf16" | "fp8_e4m3" | "fp8_e5m2" | "int4" | "mxfp4" | "nvfp4" | "int2" | "ternary" => (
                ContainerSupport::PackedMetadata,
                format!(
                    "`{}` requires raw uint8/uint16/int32 packing plus companion scale or dtype metadata inside NPZ.",
                    spec.display_name
                ),
            ),
            "n64-qat" => (
                ContainerSupport::Unsupported,
                "`n64-qat` targets the `lnm2` N64 cartridge binary rather than NPZ archives.".to_string(),
            ),
            _ => (
                ContainerSupport::Unsupported,
                format!(
                    "GGUF block-quantized scheme `{}` has no native NumPy/NPZ layout; use `gguf` instead.",
                    spec.canonical
                ),
            ),
        },
    };

    ContainerCompatibility { container, support, note }
}

/// Returns the compatibility matrix of a scheme across all [`ContainerFormat::ALL`] containers.
pub fn container_matrix(spec: &QuantSpec) -> Vec<ContainerCompatibility> {
    ContainerFormat::ALL
        .iter()
        .map(|&c| container_support(spec, c))
        .collect()
}

/// Evaluates conversion policy for resolved source and target [`QuantSpec`] values.
pub fn evaluate_specs(
    source: &QuantSpec,
    target: &QuantSpec,
    container: ContainerFormat,
) -> ConversionDecision {
    let compat = container_support(target, container);
    let estimated_size_ratio = if source.avg_bits > 0.0 {
        target.avg_bits / source.avg_bits
    } else {
        1.0
    };
    let same_scheme =
        source.canonical == target.canonical && source.unsloth_dynamic == target.unsloth_dynamic;
    let double_quant_risk = source.is_quantized() && target.is_quantized() && !same_scheme;

    let stacking_noise_note = if double_quant_risk {
        Some(build_stacking_noise_note(source, target))
    } else {
        None
    };

    // 1. Container incompatibility always wins.
    if !compat.support.is_supported() {
        let preferred = join_containers(&target.recommended_containers);
        let recommendation = format!(
            "Target `{}` is unsupported in `{}`: write `{}` to {} instead, or choose a {}-compatible target.",
            target.canonical, container, target.canonical, preferred, container
        );
        return ConversionDecision {
            schema: SCHEMA_QUANT_POLICY.to_string(),
            source: source.clone(),
            target: target.clone(),
            container,
            container_support: compat.support,
            severity: PolicySeverity::Unsupported,
            supported: false,
            estimated_size_ratio,
            double_quant_risk,
            target_tachibana_native_kernel: target.tachibana_native_kernel,
            stacking_noise_note,
            container_note: compat.note,
            recommendation,
        };
    }

    // 2. Identical pass-through / container repack.
    if same_scheme {
        let recommendation = format!(
            "Lossless pass-through (`{}` -> `{}` in `{}`): repack directly without dequantize/requantize.",
            source.canonical, target.canonical, container
        );
        return ConversionDecision {
            schema: SCHEMA_QUANT_POLICY.to_string(),
            source: source.clone(),
            target: target.clone(),
            container,
            container_support: compat.support,
            severity: PolicySeverity::Optimal,
            supported: true,
            estimated_size_ratio: 1.0,
            double_quant_risk: false,
            target_tachibana_native_kernel: target.tachibana_native_kernel,
            stacking_noise_note: None,
            container_note: compat.note,
            recommendation,
        };
    }

    // 3. Classify conversion severity.
    let (severity, recommendation) = match (source.is_quantized(), target.is_quantized()) {
        // Quantized -> Float (dequantize / upcast)
        (true, false) => {
            if target.avg_bits >= 32.0 {
                (
                    PolicySeverity::OverkillWarning,
                    format!(
                        "Dequantizing `{}` ({:.2} bpw) to `{}` inflates size by {:.2}x with zero fidelity recovery; prefer `fp16` or `bf16` for upcast folding, or keep `{}`.",
                        source.canonical, source.avg_bits, target.canonical, estimated_size_ratio, source.canonical
                    ),
                )
            } else {
                (
                    PolicySeverity::UpcastFoldInfo,
                    format!(
                        "Dequantize-fold `{}` -> `{}` ({:.2}x size expansion) adds no new quantization noise, but cannot recover detail already discarded in `{}`; suitable for LoRA merge or backend compatibility.",
                        source.canonical, target.canonical, estimated_size_ratio, source.canonical
                    ),
                )
            }
        }
        // Float -> Float
        (false, false) => {
            if target.avg_bits > source.avg_bits {
                (
                    PolicySeverity::OverkillWarning,
                    format!(
                        "Upcasting `{}` ({:.0}-bit) to `{}` ({:.0}-bit) increases footprint by {:.2}x without creating new precision; keep `{}` unless an operator explicitly requires `{}`.",
                        source.canonical,
                        source.avg_bits,
                        target.canonical,
                        target.avg_bits,
                        estimated_size_ratio,
                        source.canonical,
                        target.canonical
                    ),
                )
            } else if (source.avg_bits - target.avg_bits).abs() < f64::EPSILON {
                // fp16 <-> bf16
                let reason = if target.canonical == "fp16" {
                    "narrower exponent range (max 65504) risks outlier overflow to Inf"
                } else {
                    "mantissa shrinks from 10 bits to 7 bits"
                };
                (
                    PolicySeverity::LossyWarning,
                    format!(
                        "Converting `{}` -> `{}` preserves footprint (1.00x) but {reason}; validate outlier layers before deployment.",
                        source.canonical, target.canonical
                    ),
                )
            } else {
                (
                    PolicySeverity::Optimal,
                    format!(
                        "Standard float downcast `{}` -> `{}` ({:.2}x footprint) in `{}`.",
                        source.canonical, target.canonical, estimated_size_ratio, container
                    ),
                )
            }
        }
        // Float -> Quantized (single-stage quantization from master weights)
        (false, true) => {
            if target.canonical == "fp8_e5m2" {
                (
                    PolicySeverity::LossyWarning,
                    format!(
                        "`fp8_e5m2` only provides 2 mantissa bits for weights (designed for gradients); prefer `fp8_e4m3` for weight quantization in `{}`.",
                        container
                    ),
                )
            } else if target.avg_bits < 4.0 {
                (
                    PolicySeverity::LossyWarning,
                    format!(
                        "Aggressive sub-4-bit single-stage quantization `{}` -> `{}` ({:.2} bpw, {:.2}x size): use an importance matrix (imatrix), QAT, or Unsloth Dynamic layer protection to contain perplexity loss.",
                        source.canonical, target.canonical, target.avg_bits, estimated_size_ratio
                    ),
                )
            } else {
                let kernel_hint = if target.tachibana_native_kernel {
                    "Supported by Tachibana's native pure-Rust kernel."
                } else {
                    "Note: target lacks a pure-Rust Tachibana kernel and will run via an external provider."
                };
                (
                    PolicySeverity::Optimal,
                    format!(
                        "Clean single-stage quantization `{}` -> `{}` ({:.2} bpw, {:.2}x footprint) in `{}`. {kernel_hint}",
                        source.canonical, target.canonical, target.avg_bits, estimated_size_ratio, container
                    ),
                )
            }
        }
        // Quantized -> Quantized (requantization)
        (true, true) => {
            if source.is_low_bit() {
                (
                    PolicySeverity::LowBitParentWarning,
                    format!(
                        "Parent `{}` ({:.2} bpw) is already sub-3-bit; re-quantizing to `{}` compounds discrete grid collapse without restoring lost accuracy. Re-quantize from the original `fp16`/`bf16`/`fp32` master checkpoint instead, or upcast-fold to `fp16`.",
                        source.canonical, source.avg_bits, target.canonical
                    ),
                )
            } else {
                let bloat = if target.avg_bits > source.avg_bits {
                    format!(
                        " Target is wider ({:.2}x size) yet still suffers second-stage rounding error without recovering master precision.",
                        estimated_size_ratio
                    )
                } else {
                    String::new()
                };
                (
                    PolicySeverity::DoubleQuantWarning,
                    format!(
                        "Double quantization (`{}` -> `{}`): dequantizing and re-quantizing stacks rounding error across mismatched block grids.{bloat} Quantize directly from an unquantized `fp16`/`bf16`/`fp32` parent whenever available.",
                        source.canonical, target.canonical
                    ),
                )
            }
        }
    };

    ConversionDecision {
        schema: SCHEMA_QUANT_POLICY.to_string(),
        source: source.clone(),
        target: target.clone(),
        container,
        container_support: compat.support,
        severity,
        supported: true,
        estimated_size_ratio,
        double_quant_risk,
        target_tachibana_native_kernel: target.tachibana_native_kernel,
        stacking_noise_note,
        container_note: compat.note,
        recommendation,
    }
}

/// Evaluates conversion policy from string scheme identifiers and a target [`ContainerFormat`].
pub fn evaluate_conversion(
    source: &str,
    target: &str,
    container: ContainerFormat,
) -> Result<ConversionDecision> {
    let src = resolve_scheme(source)
        .ok_or_else(|| anyhow!("unknown source quantization scheme `{source}`"))?;
    let tgt = resolve_scheme(target)
        .ok_or_else(|| anyhow!("unknown target quantization scheme `{target}`"))?;
    Ok(evaluate_specs(&src, &tgt, container))
}

/// Evaluates converting one `source` scheme to every canonical scheme in `list_schemes()`
/// for the given `container`.
pub fn sweep_from_source(source: &str, container: ContainerFormat) -> Result<SourceSweepReport> {
    let src = resolve_scheme(source)
        .ok_or_else(|| anyhow!("unknown source quantization scheme `{source}`"))?;
    let entries = list_schemes()
        .iter()
        .map(|tgt| evaluate_specs(&src, tgt, container))
        .collect();
    Ok(SourceSweepReport {
        schema: SCHEMA_QUANT_POLICY.to_string(),
        source: src,
        container,
        entries,
    })
}

/// Generates the full deterministic `N x N` parent -> target policy matrix for `container`.
pub fn full_policy_matrix(container: ContainerFormat) -> PolicyMatrixReport {
    let schemes = list_schemes();
    let mut decisions = Vec::with_capacity(schemes.len() * schemes.len());
    for src in &schemes {
        for tgt in &schemes {
            decisions.push(evaluate_specs(src, tgt, container));
        }
    }
    PolicyMatrixReport {
        schema: SCHEMA_QUANT_POLICY.to_string(),
        container,
        schemes,
        decisions,
    }
}

/// Formats a single [`ConversionDecision`] as concise Markdown.
pub fn render_decision_markdown(decision: &ConversionDecision) -> String {
    let mut out = String::new();
    out.push_str(&format!(
        "### Quantization Policy: `{}` -> `{}` (`{}`)\n\n",
        decision.source.canonical, decision.target.canonical, decision.container
    ));
    out.push_str(&format!(
        "- **Severity:** `{}`\n- **Container support:** `{}` ({})\n- **Estimated size ratio:** `{:.3}x` ({:.4} -> {:.4} bpw)\n- **Double-quant risk:** `{}`\n- **Tachibana native kernel (target):** `{}`\n",
        decision.severity,
        decision.container_support,
        decision.container_note,
        decision.estimated_size_ratio,
        decision.source.avg_bits,
        decision.target.avg_bits,
        decision.double_quant_risk,
        decision.target_tachibana_native_kernel,
    ));
    if let Some(noise) = &decision.stacking_noise_note {
        out.push_str(&format!("- **Stacking noise:** {noise}\n"));
    }
    out.push_str(&format!("- **Recommendation:** {}\n", decision.recommendation));
    out
}

/// Formats a [`SourceSweepReport`] as a Markdown summary table.
pub fn render_sweep_markdown(report: &SourceSweepReport) -> String {
    let mut out = format!(
        "### Quantization Sweep from `{}` ({:.2} bpw) -> `{}`\n\n",
        report.source.canonical, report.source.avg_bits, report.container
    );
    out.push_str("| Target | Family | Avg Bits | Ratio | Container | Native Kernel | Severity | Double Quant |\n");
    out.push_str("|---|---|---:|---:|---|---|---|---|\n");
    for d in &report.entries {
        out.push_str(&format!(
            "| `{}` | `{}` | {:.4} | {:.2}x | `{}` | `{}` | `{}` | `{}` |\n",
            d.target.canonical,
            d.target.family,
            d.target.avg_bits,
            d.estimated_size_ratio,
            d.container_support,
            d.target_tachibana_native_kernel,
            d.severity,
            d.double_quant_risk,
        ));
    }
    out
}

fn build_stacking_noise_note(source: &QuantSpec, target: &QuantSpec) -> String {
    if source.is_low_bit() {
        format!(
            "Severe stacking noise: `{}` ({:.2} bpw) has already collapsed weight values onto a sparse 1-2 bit codebook; re-quantizing into `{}` ({:.2} bpw) re-bins distorted residuals and amplifies perplexity loss.",
            source.canonical, source.avg_bits, target.canonical, target.avg_bits
        )
    } else if source.avg_bits >= 8.0 {
        format!(
            "Moderate stacking noise: `{}` ({:.2} bpw) introduces small first-stage quantization error before re-quantizing to `{}` ({:.2} bpw); prefer FP16/BF16 master weights when available.",
            source.canonical, source.avg_bits, target.canonical, target.avg_bits
        )
    } else {
        format!(
            "Compounded block-grid mismatch: dequantizing `{}` ({:.2} bpw) and re-quantizing into `{}` ({:.2} bpw) stacks independent scale/rounding errors across misaligned quantization boundaries.",
            source.canonical, source.avg_bits, target.canonical, target.avg_bits
        )
    }
}

fn join_containers(containers: &[ContainerFormat]) -> String {
    if containers.is_empty() {
        return "a compatible container".to_string();
    }
    containers
        .iter()
        .map(|c| format!("`{c}`"))
        .collect::<Vec<_>>()
        .join(" or ")
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gguf::GgmlType;

    #[test]
    fn evaluates_every_severity_branch() {
        // Optimal: clean single-stage fp16 -> q4_k on gguf
        let opt_gguf = evaluate_conversion("fp16", "q4_k", ContainerFormat::Gguf).unwrap();
        assert_eq!(opt_gguf.severity, PolicySeverity::Optimal);
        assert!(opt_gguf.supported);
        assert!(!opt_gguf.double_quant_risk);
        assert!(opt_gguf.target_tachibana_native_kernel);
        assert!((opt_gguf.estimated_size_ratio - (4.5 / 16.0)).abs() < 1e-12);
        assert_eq!(opt_gguf.schema, SCHEMA_QUANT_POLICY);

        // Optimal: fp32 -> n64-qat on lnm2
        let opt_lnm2 = evaluate_conversion("fp32", "n64-qat", ContainerFormat::Lnm2).unwrap();
        assert_eq!(opt_lnm2.severity, PolicySeverity::Optimal);
        assert_eq!(opt_lnm2.container_support, ContainerSupport::Native);
        assert!(opt_lnm2.supported);
        assert!(opt_lnm2.target_tachibana_native_kernel);
        assert!((opt_lnm2.estimated_size_ratio - (4.25 / 32.0)).abs() < 1e-12);

        // LossyWarning: single-stage aggressive sub-4-bit (fp16 -> iq2_xs on gguf) and bf16 -> fp16
        let lossy_sub4 = evaluate_conversion("fp16", "iq2_xs", ContainerFormat::Gguf).unwrap();
        assert_eq!(lossy_sub4.severity, PolicySeverity::LossyWarning);
        assert!(lossy_sub4.supported);
        assert!(!lossy_sub4.double_quant_risk);
        assert!(!lossy_sub4.target_tachibana_native_kernel);

        let lossy_bf16 = evaluate_conversion("bf16", "fp16", ContainerFormat::SafeTensors).unwrap();
        assert_eq!(lossy_bf16.severity, PolicySeverity::LossyWarning);
        assert!((lossy_bf16.estimated_size_ratio - 1.0).abs() < 1e-12);

        // DoubleQuantWarning: ud-q4_k_m -> q4_0 on gguf
        let dq = evaluate_conversion("ud-q4_k_m", "q4_0", ContainerFormat::Gguf).unwrap();
        assert_eq!(dq.severity, PolicySeverity::DoubleQuantWarning);
        assert!(dq.supported);
        assert!(dq.double_quant_risk);
        assert!(dq.source.unsloth_dynamic);
        assert!(dq.stacking_noise_note.is_some());

        // LowBitParentWarning: ud-iq1_s -> int4 on safetensors
        let low_bit = evaluate_conversion("ud-iq1_s", "int4", ContainerFormat::SafeTensors).unwrap();
        assert_eq!(low_bit.severity, PolicySeverity::LowBitParentWarning);
        assert_eq!(low_bit.container_support, ContainerSupport::PackedMetadata);
        assert!(low_bit.supported);
        assert!(low_bit.double_quant_risk);
        assert!(low_bit.stacking_noise_note.is_some());
        assert!((low_bit.estimated_size_ratio - (4.0 / 1.5625)).abs() < 1e-12);

        // UpcastFoldInfo: ud-iq2_xs -> fp16 on safetensors and gguf
        let upcast = evaluate_conversion("ud-iq2_xs", "fp16", ContainerFormat::SafeTensors).unwrap();
        assert_eq!(upcast.severity, PolicySeverity::UpcastFoldInfo);
        assert_eq!(upcast.container_support, ContainerSupport::Native);
        assert!(upcast.supported);
        assert!(!upcast.double_quant_risk);
        assert!((upcast.estimated_size_ratio - (16.0 / 2.3125)).abs() < 1e-12);

        // OverkillWarning: q4_0 -> fp32 on gguf and fp16 -> fp32 on safetensors
        let overkill_q = evaluate_conversion("q4_0", "fp32", ContainerFormat::Gguf).unwrap();
        assert_eq!(overkill_q.severity, PolicySeverity::OverkillWarning);
        assert!(overkill_q.supported);
        assert!(!overkill_q.double_quant_risk);
        assert!((overkill_q.estimated_size_ratio - (32.0 / 4.5)).abs() < 1e-12);

        let overkill_f = evaluate_conversion("fp16", "fp32", ContainerFormat::SafeTensors).unwrap();
        assert_eq!(overkill_f.severity, PolicySeverity::OverkillWarning);
        assert!((overkill_f.estimated_size_ratio - 2.0).abs() < 1e-12);

        // Unsupported: fp16 -> q4_k on safetensors
        let unsup_st = evaluate_conversion("fp16", "q4_k", ContainerFormat::SafeTensors).unwrap();
        assert_eq!(unsup_st.severity, PolicySeverity::Unsupported);
        assert_eq!(unsup_st.container_support, ContainerSupport::Unsupported);
        assert!(!unsup_st.supported);
        assert!(unsup_st.recommendation.contains("gguf"));

        // Unsupported: non-n64-qat on lnm2
        let unsup_lnm2 = evaluate_conversion("fp32", "q4_k", ContainerFormat::Lnm2).unwrap();
        assert_eq!(unsup_lnm2.severity, PolicySeverity::Unsupported);
        assert!(!unsup_lnm2.supported);
    }

    #[test]
    fn normalization_handles_case_hyphens_underscores_and_aliases() {
        assert_eq!(resolve_scheme("F32").unwrap().canonical, "fp32");
        assert_eq!(resolve_scheme(" fp-16 ").unwrap().canonical, "fp16");
        assert_eq!(resolve_scheme("BFloat16").unwrap().canonical, "bf16");
        assert_eq!(resolve_scheme("FP8").unwrap().canonical, "fp8_e4m3");
        assert_eq!(resolve_scheme("fp8-e5m2").unwrap().canonical, "fp8_e5m2");
        assert_eq!(resolve_scheme("N64_QAT").unwrap().canonical, "n64-qat");
        assert_eq!(resolve_scheme("n64-qat").unwrap().canonical, "n64-qat");
        assert_eq!(resolve_scheme("Q4-K-M").unwrap().canonical, "q4_k");
        assert_eq!(resolve_scheme("q4_k_s").unwrap().canonical, "q4_k");
        assert_eq!(resolve_scheme("Q5_K_M").unwrap().canonical, "q5_k");
        assert_eq!(resolve_scheme("IQ4-NL").unwrap().canonical, "iq4_nl");
        assert_eq!(resolve_scheme("UD_Q4_K_M").unwrap().canonical, "ud-q4_k");
        assert_eq!(resolve_scheme("ud-iq1-s").unwrap().canonical, "ud-iq1_s");
        assert_eq!(resolve_scheme("UD-IQ2_XS").unwrap().canonical, "ud-iq2_xs");
        assert!(resolve_scheme("ud-fp32").is_none());
        assert!(resolve_scheme("ud-n64-qat").is_none());
        assert!(resolve_scheme("nonexistent_quant").is_none());

        assert_eq!(ContainerFormat::parse("SafeTensors"), Some(ContainerFormat::SafeTensors));
        assert_eq!(ContainerFormat::parse("GGUF"), Some(ContainerFormat::Gguf));
        assert_eq!(ContainerFormat::parse("lnm2"), Some(ContainerFormat::Lnm2));
        assert_eq!(ContainerFormat::parse("ONNX"), Some(ContainerFormat::Onnx));
        assert_eq!(ContainerFormat::parse("npz"), Some(ContainerFormat::Npz));
        assert_eq!(ContainerFormat::parse("tarball"), None);
    }

    #[test]
    fn tachibana_native_kernel_matches_ggml_type_and_block_layouts() {
        let schemes = list_schemes();
        for spec in &schemes {
            if let Some(id) = spec.ggml_type_id {
                let ggml = GgmlType::from_u32_lossy(id);
                let expected_native = ggml.to_weight_dtype_opt().is_some();
                assert_eq!(
                    spec.tachibana_native_kernel, expected_native,
                    "native kernel mismatch for {} (ggml id {})",
                    spec.canonical, id
                );
                let (blk_elems, blk_bytes) = ggml
                    .known_block_layout()
                    .unwrap_or_else(|| panic!("missing block layout for {} (id {id})", spec.canonical));
                let expected_bits = (blk_bytes as f64 * 8.0) / blk_elems as f64;
                assert!(
                    (spec.avg_bits - expected_bits).abs() < 1e-12,
                    "avg_bits mismatch for {}: got {}, expected {}",
                    spec.canonical,
                    spec.avg_bits,
                    expected_bits
                );
            }
        }

        // Verify every native GgmlType variant has a canonical entry in list_schemes().
        let native_ggml_variants = [
            GgmlType::F32,
            GgmlType::F16,
            GgmlType::BF16,
            GgmlType::Q8_0,
            GgmlType::Q4_0,
            GgmlType::Q4K,
            GgmlType::Q5K,
            GgmlType::Q6K,
            GgmlType::Iq4Nl,
            GgmlType::TQ1_0,
            GgmlType::TQ2_0,
            GgmlType::Mxfp4,
        ];
        for ggml in native_ggml_variants {
            let id = ggml.raw_id();
            let found = schemes
                .iter()
                .find(|s| s.ggml_type_id == Some(id))
                .unwrap_or_else(|| panic!("missing scheme for native GgmlType {:?} (id {id})", ggml));
            assert!(
                found.tachibana_native_kernel,
                "native GgmlType {:?} must have tachibana_native_kernel = true",
                ggml
            );
        }

        // Verify non-GGUF native kernels (SafeTensors FP8_E4M3 + LNM2 n64-qat).
        assert!(resolve_scheme("fp8_e4m3").unwrap().tachibana_native_kernel);
        assert!(!resolve_scheme("fp8_e5m2").unwrap().tachibana_native_kernel);
        assert!(resolve_scheme("n64-qat").unwrap().tachibana_native_kernel);
    }

    #[test]
    fn container_support_matrix_is_accurate() {
        // SafeTensors: native floats/fp8/int8, packed int4/mxfp4/nvfp4, unsupported GGUF quants
        for native in ["fp64", "fp32", "fp16", "bf16", "fp8_e4m3", "fp8_e5m2", "int8"] {
            let s = resolve_scheme(native).unwrap();
            assert_eq!(
                container_support(&s, ContainerFormat::SafeTensors).support,
                ContainerSupport::Native,
                "{native} on safetensors"
            );
        }
        for packed in ["int4", "mxfp4", "nvfp4", "int2", "ternary"] {
            let s = resolve_scheme(packed).unwrap();
            assert_eq!(
                container_support(&s, ContainerFormat::SafeTensors).support,
                ContainerSupport::PackedMetadata,
                "{packed} on safetensors"
            );
        }
        for unsup in ["q4_k", "q5_k", "q6_k", "q4_0", "q8_0", "iq4_nl", "iq2_xs", "tq1_0", "ud-q4_k_m", "n64-qat"] {
            let s = resolve_scheme(unsup).unwrap();
            assert_eq!(
                container_support(&s, ContainerFormat::SafeTensors).support,
                ContainerSupport::Unsupported,
                "{unsup} on safetensors"
            );
        }

        // LNM2: strictly n64-qat native, everything else unsupported
        for spec in list_schemes() {
            let compat = container_support(&spec, ContainerFormat::Lnm2);
            if spec.canonical == "n64-qat" {
                assert_eq!(compat.support, ContainerSupport::Native);
            } else {
                assert_eq!(compat.support, ContainerSupport::Unsupported, "{} on lnm2", spec.canonical);
            }
        }

        // GGUF: native for all GGML block types and floats, unsupported for fp8/nvfp4/n64-qat/int4
        for gguf_native in ["fp32", "fp16", "bf16", "q8_0", "q4_0", "q4_k", "q5_k", "q6_k", "iq4_nl", "iq1_s", "tq1_0", "tq2_0", "mxfp4", "ud-q4_k_m"] {
            let s = resolve_scheme(gguf_native).unwrap();
            assert_eq!(
                container_support(&s, ContainerFormat::Gguf).support,
                ContainerSupport::Native,
                "{gguf_native} on gguf"
            );
        }
        for gguf_unsup in ["fp8_e4m3", "fp8_e5m2", "nvfp4", "int4", "int2", "ternary", "n64-qat"] {
            let s = resolve_scheme(gguf_unsup).unwrap();
            assert_eq!(
                container_support(&s, ContainerFormat::Gguf).support,
                ContainerSupport::Unsupported,
                "{gguf_unsup} on gguf"
            );
        }
    }

    #[test]
    fn full_matrix_and_sweep_are_deterministic() {
        let m1 = full_policy_matrix(ContainerFormat::Gguf);
        let m2 = full_policy_matrix(ContainerFormat::Gguf);
        assert_eq!(m1, m2);
        assert_eq!(m1.decisions.len(), m1.schemes.len() * m1.schemes.len());

        let j1 = serde_json::to_string(&m1).unwrap();
        let j2 = serde_json::to_string(&m2).unwrap();
        assert_eq!(j1, j2);

        let sweep = sweep_from_source("fp16", ContainerFormat::Gguf).unwrap();
        assert_eq!(sweep.entries.len(), m1.schemes.len());
        let md = render_sweep_markdown(&sweep);
        assert!(md.contains("`q4_k`"));
        assert!(md.contains("`optimal`"));

        let dec = evaluate_conversion("ud-q4_k_m", "q4_0", ContainerFormat::Gguf).unwrap();
        let dec_md = render_decision_markdown(&dec);
        assert!(dec_md.contains("double_quant_warning"));
        assert!(dec_md.contains("Stacking noise"));
    }
}
