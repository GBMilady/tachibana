//! Engine execution policies, advertised backend/model capabilities, and extensible
//! probe site descriptors (`SiteId`, `SiteRole`, `SiteDescriptor`).

use crate::model::probe::{AnySite, ExtSite, Site};
use serde::{Deserialize, Serialize};

/// Numerical contract governing forward-pass reductions, prefill batching, and kernel choice.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ExecutionPolicy {
    /// Enforces PyTorch-matched serial stepped token-by-token prefill (preserving exact
    /// BF8/INT8 activation/KV rounding): Apple Accelerate on macOS, or deterministic
    /// `f64`-accumulated serial reductions on portable CPU (and `f64` across KV page
    /// boundaries). Never uses chunked GEMM prefill, multi-threaded reductions, or GPU
    /// kernels. Required for `verify`, golden checks, and `tests/parity.rs`.
    ParityStrict,
    /// Enables SIMD FMA reductions, chunked GEMM prefill, multi-threaded CPU kernels,
    /// fused quantized matmuls, and GPU backends.
    #[default]
    Fast,
}

impl ExecutionPolicy {
    pub fn label(self) -> &'static str {
        match self {
            ExecutionPolicy::ParityStrict => "parity_strict",
            ExecutionPolicy::Fast => "fast",
        }
    }

    pub fn parse(s: &str) -> Option<Self> {
        match s.to_ascii_lowercase().as_str() {
            "parity_strict" | "parity" | "strict" => Some(ExecutionPolicy::ParityStrict),
            "fast" => Some(ExecutionPolicy::Fast),
            _ => None,
        }
    }
}

/// Granular logit visibility advertised by a backend or inference provider.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum LogitSupport {
    #[default]
    None,
    /// Remote HTTP / API providers exposing only top-K token logprobs per generated token.
    TopK { max_k: usize },
    /// Full vocabulary logit vector `[vocab_size]` per position.
    Full,
}

/// Granular activation capture / edit coverage advertised by a backend or provider.
/// Exact supported site IDs and editability are listed by `Architecture::describe_sites()`
/// (and `ModelDescriptor::sites`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SiteSupport {
    #[default]
    None,
    /// Partial site coverage (e.g. a Python sidecar hooking residual-stream layers only).
    Subset,
    /// Full architecture-advertised site coverage.
    Full,
}

/// Capabilities advertised by a loaded model or inference provider.
///
/// Operations, TUI views, Web panes, and the 3D Observatory query this manifest to enable
/// white-box introspection cleanly or gate unsupported features on external providers.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct EngineCapabilities {
    pub text_generation: bool,
    pub logits: bool,
    #[serde(default)]
    pub logit_support: LogitSupport,
    pub whitebox_probes: bool,
    #[serde(default)]
    pub probe_support: SiteSupport,
    pub activation_edits: bool,
    #[serde(default)]
    pub edit_support: SiteSupport,
    pub weight_introspection: bool,
    pub quant_grid: bool,
    pub adapter_hotswap: bool,
    pub cow_state_fork: bool,
    pub batched_prefill: bool,
    pub batched_decode: bool,
}

impl EngineCapabilities {
    /// Full white-box capabilities of the native pure-Rust `Lain64` engine.
    pub const fn native_lain64() -> Self {
        Self {
            text_generation: true,
            logits: true,
            logit_support: LogitSupport::Full,
            whitebox_probes: true,
            probe_support: SiteSupport::Full,
            activation_edits: true,
            edit_support: SiteSupport::Full,
            weight_introspection: true,
            quant_grid: true,
            adapter_hotswap: true,
            cow_state_fork: true,
            batched_prefill: true,
            batched_decode: true,
        }
    }

    /// Full white-box capabilities of the native pure-Rust `StandardTransformerArch` engine
    /// (Llama / Mistral / Mixtral / Qwen2 / Gemma / Phi via HF SafeTensors or GGUF).
    pub const fn native_transformer() -> Self {
        Self {
            text_generation: true,
            logits: true,
            logit_support: LogitSupport::Full,
            whitebox_probes: true,
            probe_support: SiteSupport::Full,
            activation_edits: true,
            edit_support: SiteSupport::Full,
            weight_introspection: true,
            quant_grid: false,
            adapter_hotswap: true,
            cow_state_fork: true,
            batched_prefill: true,
            batched_decode: true,
        }
    }

    /// Capabilities for an OpenAI-compatible remote HTTP provider (`None` or `TopK` logprobs).
    pub const fn remote_http(supports_top_logprobs: bool, max_k: usize) -> Self {
        Self {
            text_generation: true,
            logits: false,
            logit_support: if supports_top_logprobs { LogitSupport::TopK { max_k } } else { LogitSupport::None },
            whitebox_probes: false,
            probe_support: SiteSupport::None,
            activation_edits: false,
            edit_support: SiteSupport::None,
            weight_introspection: false,
            quant_grid: false,
            adapter_hotswap: false,
            cow_state_fork: false,
            batched_prefill: true,
            batched_decode: true,
        }
    }

    /// Minimal capabilities for a text-only remote / black-box provider.
    pub const fn black_box() -> Self {
        Self::remote_http(false, 0)
    }

    /// Effective logit granularity, reconciling legacy boolean-only JSON manifests.
    pub const fn effective_logit_support(&self) -> LogitSupport {
        match self.logit_support {
            LogitSupport::None if self.logits => LogitSupport::Full,
            other => other,
        }
    }

    /// Effective activation capture coverage, reconciling legacy boolean-only JSON manifests.
    pub const fn effective_probe_support(&self) -> SiteSupport {
        match self.probe_support {
            SiteSupport::None if self.whitebox_probes => SiteSupport::Subset,
            other => other,
        }
    }

    /// Effective activation edit coverage, reconciling legacy boolean-only JSON manifests.
    pub const fn effective_edit_support(&self) -> SiteSupport {
        match self.edit_support {
            SiteSupport::None if self.activation_edits => SiteSupport::Subset,
            other => other,
        }
    }

    pub const fn supports_full_logits(&self) -> bool {
        matches!(self.effective_logit_support(), LogitSupport::Full)
    }

    pub const fn supports_top_k_logprobs(&self) -> bool {
        !matches!(self.effective_logit_support(), LogitSupport::None)
    }
}

/// Semantic role of an advertised probe site, used by tooling and the 3D Observatory to
/// group heterogeneous architecture sites cleanly.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SiteRole {
    Residual,
    Attention,
    Ffn,
    Router,
    RecurrentState,
    Adapter,
    Logits,
    Custom,
}

/// Unified, extensible probe site identifier covering canonical `Site`, `ExtSite`, and
/// future architecture-specific `Custom` sites (e.g. SSM states, conv states, sandwich norms).
#[derive(Debug, Clone, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(untagged)]
pub enum SiteId {
    Base(Site),
    Ext(ExtSite),
    Custom {
        kind: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        layer: Option<usize>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        index: Option<usize>,
    },
}

impl From<Site> for SiteId {
    fn from(s: Site) -> Self {
        SiteId::Base(s)
    }
}

impl From<ExtSite> for SiteId {
    fn from(s: ExtSite) -> Self {
        SiteId::Ext(s)
    }
}

impl From<AnySite> for SiteId {
    fn from(s: AnySite) -> Self {
        match s {
            AnySite::Base(b) => SiteId::Base(b),
            AnySite::Ext(e) => SiteId::Ext(e),
        }
    }
}

impl SiteId {
    pub fn custom(kind: impl Into<String>, layer: Option<usize>, index: Option<usize>) -> Self {
        SiteId::Custom { kind: kind.into(), layer, index }
    }

    pub fn layer(&self) -> Option<usize> {
        match self {
            SiteId::Base(s) => s.layer(),
            SiteId::Ext(s) => Some(s.layer()),
            SiteId::Custom { layer, .. } => *layer,
        }
    }

    pub fn capture_only(&self) -> bool {
        match self {
            SiteId::Base(s) => matches!(s, Site::RouterTopK(_)),
            SiteId::Ext(s) => s.capture_only(),
            SiteId::Custom { .. } => false,
        }
    }

    pub fn label(&self) -> String {
        match self {
            SiteId::Base(s) => s.label(),
            SiteId::Ext(s) => s.label(),
            SiteId::Custom { kind, layer, index } => match (layer, index) {
                (Some(l), Some(i)) => format!("{kind}.{l}.{i}"),
                (Some(l), None) => format!("{kind}.{l}"),
                (None, Some(i)) => format!("{kind}.{i}"),
                (None, None) => kind.clone(),
            },
        }
    }

    /// Parses canonical `Site` / `ExtSite` labels first, falling back to a `Custom`
    /// descriptor for unknown `kind[.layer[.index]]` names.
    pub fn parse(s: &str) -> Option<Self> {
        if let Some(any) = AnySite::parse(s) {
            return Some(any.into());
        }
        let mut parts = s.split('.');
        let kind = parts.next()?.trim();
        if kind.is_empty() || !kind.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_') {
            return None;
        }
        let rest: Vec<&str> = parts.collect();
        match rest.as_slice() {
            [] => Some(SiteId::custom(kind, None, None)),
            [l] => Some(SiteId::custom(kind, Some(l.parse().ok()?), None)),
            [l, i] => Some(SiteId::custom(kind, Some(l.parse().ok()?), Some(i.parse().ok()?))),
            _ => None,
        }
    }
}

/// Self-describing metadata for a probe site advertised by a model.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SiteDescriptor {
    pub id: SiteId,
    pub shape_hint: Vec<usize>,
    pub editable: bool,
    pub semantic_role: SiteRole,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn site_id_roundtrips_canonical_and_custom() {
        let base = SiteId::parse("resid_post.3").unwrap();
        assert_eq!(base, SiteId::Base(Site::ResidPost(3)));
        assert_eq!(base.label(), "resid_post.3");
        assert_eq!(base.layer(), Some(3));

        let ext = SiteId::parse("head_out.2.4").unwrap();
        assert_eq!(ext, SiteId::Ext(ExtSite::HeadOut(2, 4)));
        assert_eq!(ext.label(), "head_out.2.4");

        let custom = SiteId::parse("ssm_state.5.1").unwrap();
        assert_eq!(custom, SiteId::custom("ssm_state", Some(5), Some(1)));
        assert_eq!(custom.label(), "ssm_state.5.1");
        assert_eq!(custom.layer(), Some(5));
    }

    #[test]
    fn execution_policy_parses() {
        assert_eq!(ExecutionPolicy::parse("parity_strict"), Some(ExecutionPolicy::ParityStrict));
        assert_eq!(ExecutionPolicy::parse("STRICT"), Some(ExecutionPolicy::ParityStrict));
        assert_eq!(ExecutionPolicy::parse("fast"), Some(ExecutionPolicy::Fast));
        assert_eq!(ExecutionPolicy::parse("unknown"), None);
    }
}
