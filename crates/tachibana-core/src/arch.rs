//! Composable `Architecture` and `ArchSession` traits enabling heterogeneous model
//! families (Lain64, standard HF/GGUF Transformers, and future SSM/Mamba/RWKV/hybrid
//! architectures) behind one uniform inference and white-box introspection boundary.

use crate::backend::ComputeBackend;
use crate::capabilities::{EngineCapabilities, ExecutionPolicy, SiteDescriptor, SiteId};
use crate::model::{LoadOptions, Model, Probe, QuantMode, QuantPlan, Session, Trace};
use crate::state::LayerState;
use anyhow::Result;
use serde::{Deserialize, Serialize};
use std::path::Path;
use std::sync::Arc;

/// Architecture-agnostic summary metadata exposed by any loaded [`Architecture`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ArchSummary {
    pub id: String,
    pub family: String,
    pub dim: usize,
    pub n_layers: usize,
    pub n_heads: usize,
    pub n_kv_heads: usize,
    pub vocab_size: usize,
    pub capacity: usize,
    pub n_params: u64,
}

/// Polymorphic session contract over any [`Architecture`] implementation.
pub trait ArchSession: Send {
    fn pos(&self) -> usize;
    fn capacity(&self) -> usize;
    fn remaining(&self) -> usize {
        self.capacity().saturating_sub(self.pos())
    }
    fn logits(&self) -> &[f32];
    fn step(&mut self, token: u32) -> &[f32];
    fn prefill(&mut self, tokens: &[u32]) -> &[f32];
    fn truncate(&mut self, n: usize);
    fn shift(&mut self, keep: usize, drop: usize);
    fn reset(&mut self);
    fn fork_boxed(&self) -> Option<Box<dyn ArchSession>>;
    fn set_policy(&mut self, policy: ExecutionPolicy);
    fn policy(&self) -> ExecutionPolicy;
    fn set_probe(&mut self, probe: Option<Probe>) -> bool;
    fn take_trace(&mut self) -> Trace;
    fn cow_stats(&self) -> (usize, usize);
    fn resident_bytes(&self) -> usize;
    fn unique_state_bytes(&self) -> usize;
}

/// Polymorphic loaded-model architecture contract.
///
/// `Lain64Arch` is the first concrete resident; Phase 3 adds `StandardTransformerArch`
/// (Llama, Qwen2/3, Mistral, Gemma2/3, Phi, MoE) and future phases can add SSM/RWKV/hybrid
/// families without changing `Session`, `Workspace`, or the 129-op lab registry.
pub trait Architecture: Send + Sync {
    fn id(&self) -> &str;
    fn family(&self) -> &'static str;
    fn summary(&self) -> ArchSummary;
    fn capabilities(&self) -> EngineCapabilities;
    fn describe_sites(&self) -> Vec<SiteDescriptor>;
    fn new_layer_states(&self, cap: usize) -> Vec<LayerState>;

    fn resident_bytes(&self) -> usize;
    fn private_bytes(&self) -> usize {
        self.resident_bytes()
    }
    fn mapped_bytes(&self) -> usize {
        0
    }

    /// Opens a stateful inference session backed by this architecture.
    fn open_session(
        self: Arc<Self>,
        quant: QuantMode,
        cap: usize,
        backend: Arc<dyn ComputeBackend>,
        policy: ExecutionPolicy,
    ) -> Box<dyn ArchSession>;

    // ---- Optional white-box weight geometry helpers -------------------------------------

    fn unembed(&self, _quant: QuantPlan, _resid: &[f32]) -> Option<Vec<f32>> {
        None
    }
    fn classify(&self, _quant: QuantPlan, _h: &[f32]) -> Option<Vec<f32>> {
        None
    }
    fn classifier_row(&self, _quant: QuantPlan, _token: u32) -> Option<Vec<f32>> {
        None
    }
    fn head_write(&self, _quant: QuantPlan, _layer: usize, _head: usize, _head_out: &[f32]) -> Option<Vec<f32>> {
        None
    }
    fn hidden_unit_direction(&self, _quant: QuantPlan, _site: &SiteId, _unit: usize) -> Option<Vec<f32>> {
        None
    }
}

impl ArchSession for Session {
    fn pos(&self) -> usize {
        Session::pos(self)
    }
    fn capacity(&self) -> usize {
        Session::capacity(self)
    }
    fn logits(&self) -> &[f32] {
        Session::logits(self)
    }
    fn step(&mut self, token: u32) -> &[f32] {
        Session::step(self, token)
    }
    fn prefill(&mut self, tokens: &[u32]) -> &[f32] {
        Session::prefill(self, tokens)
    }
    fn truncate(&mut self, n: usize) {
        Session::truncate(self, n)
    }
    fn shift(&mut self, keep: usize, drop: usize) {
        Session::shift(self, keep, drop)
    }
    fn reset(&mut self) {
        Session::reset(self)
    }
    fn fork_boxed(&self) -> Option<Box<dyn ArchSession>> {
        Some(Box::new(Session::fork(self)))
    }
    fn set_policy(&mut self, policy: ExecutionPolicy) {
        Session::set_policy(self, policy)
    }
    fn policy(&self) -> ExecutionPolicy {
        Session::policy(self)
    }
    fn set_probe(&mut self, probe: Option<Probe>) -> bool {
        Session::set_probe(self, probe);
        true
    }
    fn take_trace(&mut self) -> Trace {
        Session::take_trace(self)
    }
    fn cow_stats(&self) -> (usize, usize) {
        Session::cow_stats(self)
    }
    fn resident_bytes(&self) -> usize {
        Session::resident_bytes(self)
    }
    fn unique_state_bytes(&self) -> usize {
        Session::unique_kv_bytes(self)
    }
}

/// First-class [`Architecture`] adapter for native `Lain64` Dense, GQA, Block-Sparse ReLU2,
/// and RDRAM-MoE models.
#[derive(Clone)]
pub struct Lain64Arch {
    model: Arc<Model>,
}

impl Lain64Arch {
    pub fn new(model: Arc<Model>) -> Self {
        Self { model }
    }

    pub fn load(dir: &Path, opts: LoadOptions) -> Result<Arc<Self>> {
        Ok(Arc::new(Self { model: Arc::new(Model::load_with_options(dir, opts)?) }))
    }

    pub fn inner(&self) -> &Arc<Model> {
        &self.model
    }
}

impl Architecture for Lain64Arch {
    fn id(&self) -> &str {
        &self.model.id
    }

    fn family(&self) -> &'static str {
        "lain64"
    }

    fn summary(&self) -> ArchSummary {
        let c = &self.model.cfg;
        ArchSummary {
            id: self.model.id.clone(),
            family: self.family().into(),
            dim: c.dim,
            n_layers: c.n_layers,
            n_heads: c.n_heads,
            n_kv_heads: c.n_kv_heads,
            vocab_size: c.vocab_size,
            capacity: self.model.capacity(),
            n_params: self.model.n_params,
        }
    }

    fn capabilities(&self) -> EngineCapabilities {
        self.model.capabilities()
    }

    fn describe_sites(&self) -> Vec<SiteDescriptor> {
        self.model.describe_sites()
    }

    fn new_layer_states(&self, _cap: usize) -> Vec<LayerState> {
        let c = &self.model.cfg;
        (0..c.n_layers).map(|_| LayerState::kv(c.n_kv_heads, c.head_dim())).collect()
    }

    fn resident_bytes(&self) -> usize {
        self.model.resident_bytes()
    }

    fn private_bytes(&self) -> usize {
        self.model.private_bytes()
    }

    fn mapped_bytes(&self) -> usize {
        self.model.mapped_bytes()
    }

    fn open_session(
        self: Arc<Self>,
        quant: QuantMode,
        cap: usize,
        backend: Arc<dyn ComputeBackend>,
        policy: ExecutionPolicy,
    ) -> Box<dyn ArchSession> {
        Box::new(Session::with_backend(self.model.clone(), quant, cap, backend, policy))
    }

    fn unembed(&self, quant: QuantPlan, resid: &[f32]) -> Option<Vec<f32>> {
        Some(self.model.unembed(quant, resid))
    }

    fn classify(&self, quant: QuantPlan, h: &[f32]) -> Option<Vec<f32>> {
        Some(self.model.classify(quant, h))
    }

    fn classifier_row(&self, quant: QuantPlan, token: u32) -> Option<Vec<f32>> {
        Some(self.model.classifier_row(quant, token))
    }

    fn head_write(&self, quant: QuantPlan, layer: usize, head: usize, head_out: &[f32]) -> Option<Vec<f32>> {
        self.model.head_write(quant, layer, head, head_out)
    }

    fn hidden_unit_direction(&self, quant: QuantPlan, site: &SiteId, unit: usize) -> Option<Vec<f32>> {
        match site {
            SiteId::Base(s) => self.model.hidden_unit_direction(quant, *s, unit),
            SiteId::Ext(e) => self.model.gained_unit_direction(quant, *e, unit),
            SiteId::Custom { .. } => None,
        }
    }
}

/// Auto-detects and loads any supported model artifact behind [`Architecture`]:
/// - `.gguf` container -> [`crate::transformer::StandardTransformerArch::load_gguf`]
/// - Directory with Lain64 `config.json` (`model_config`) -> [`Lain64Arch::load`]
/// - Directory with HuggingFace `config.json` (`model_type` / `hidden_size`) -> [`crate::transformer::StandardTransformerArch::load_hf`]
pub fn load_architecture(path: &Path, opts: LoadOptions) -> Result<Arc<dyn Architecture>> {
    if path.is_file() && path.extension().and_then(|s| s.to_str()) == Some("gguf") {
        let m = crate::transformer::StandardTransformerArch::load_gguf(path)?;
        return Ok(m);
    }
    let cfg_path = path.join("config.json");
    if cfg_path.is_file() {
        let raw = std::fs::read_to_string(&cfg_path)?;
        let val: serde_json::Value = serde_json::from_str(&raw)?;
        if val.get("model_config").is_some() {
            let m = Lain64Arch::load(path, opts)?;
            return Ok(m);
        }
        if val.get("model_type").is_some() || val.get("hidden_size").is_some() {
            let m = crate::transformer::StandardTransformerArch::load_hf(path)?;
            return Ok(m);
        }
    }
    anyhow::bail!("could not detect a supported model architecture at {}", path.display())
}
