//! `NativeProvider`: wraps `tachibana-core`'s integrated pure-Rust engine (`Lain64Arch` +
//! `StandardTransformerArch` over SafeTensors & GGUF) as the primary white-box provider.

use crate::arch::{load_architecture, Architecture};
use crate::capabilities::{EngineCapabilities, ExecutionPolicy};
use crate::chat_template::{split_reasoning, ChatTemplate};
use crate::gpu::env_backend;
use crate::model::{LoadOptions, Probe, QuantMode, Trace};
use crate::providers::ffi::compiled_ffi_backends;
use crate::providers::{
    GenerateChunk, GenerateRequest, GenerateResponse, InferenceProvider, ModelDescriptor, ProviderHealth, ProviderModel, TokenLogprob,
};
use crate::sample::{Rng, SampleParams, Sampler};
use crate::tokenizer::{load_tokenizer, TextTokenizer};
use anyhow::{anyhow, Result};
use serde_json::{json, Value};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::{Arc, RwLock};
use std::time::Instant;

/// Integrated pure-Rust provider backed by `tachibana-core`.
pub struct NativeProvider {
    id: String,
    models_root: PathBuf,
    extra_paths: RwLock<BTreeMap<String, PathBuf>>,
    cache: RwLock<BTreeMap<String, Arc<NativeProviderModel>>>,
}

impl NativeProvider {
    pub fn new(id: impl Into<String>, models_root: PathBuf) -> Self {
        Self {
            id: id.into(),
            models_root,
            extra_paths: RwLock::new(BTreeMap::new()),
            cache: RwLock::new(BTreeMap::new()),
        }
    }

    /// Registers an arbitrary local model directory (Lain64 or HuggingFace) or `.gguf` file under `model_id`.
    pub fn register_path(&self, model_id: impl Into<String>, path: PathBuf) {
        self.extra_paths.write().unwrap_or_else(|p| p.into_inner()).insert(model_id.into(), path);
    }

    fn resolve_path(&self, model_id: &str) -> Option<PathBuf> {
        if let Some(p) = self.extra_paths.read().unwrap_or_else(|p| p.into_inner()).get(model_id) {
            return Some(p.clone());
        }
        let allowed_root = crate::auth::canonical_or_ancestor(&self.models_root);
        let models_dir = allowed_root.join("models");
        let dir = models_dir.join(model_id);
        if dir.is_dir() || dir.is_file() {
            let canon = crate::auth::canonical_or_ancestor(&dir);
            if canon.starts_with(&models_dir) {
                return Some(canon);
            }
        }
        let gguf = models_dir.join(format!("{model_id}.gguf"));
        if gguf.is_file() {
            let canon = crate::auth::canonical_or_ancestor(&gguf);
            if canon.starts_with(&models_dir) {
                return Some(canon);
            }
        }
        let direct = PathBuf::from(model_id);
        if direct.exists() {
            let canon = crate::auth::canonical_or_ancestor(&direct);
            let in_root = canon.starts_with(&allowed_root);
            let in_extra = self
                .extra_paths
                .read()
                .unwrap_or_else(|p| p.into_inner())
                .values()
                .any(|p| canon.starts_with(crate::auth::canonical_or_ancestor(p)));
            if in_root || in_extra {
                return Some(canon);
            }
        }
        None
    }

    fn find_tokenizer(&self, model_path: &Path) -> Option<Arc<dyn TextTokenizer>> {
        // 1. Model-local tokenizer (.gguf embedded or HF tokenizer.json)
        if let Ok(t) = load_tokenizer(model_path) {
            return Some(Arc::from(t));
        }
        // 2. Models root default LNKT tokenizer
        let tok_dir = self.models_root.join("tokenizers");
        let default_tok = tok_dir.join("lain16k.tok");
        if default_tok.is_file() {
            if let Ok(t) = load_tokenizer(&default_tok) {
                return Some(Arc::from(t));
            }
        }
        None
    }

    fn describe_path(&self, id: String, path: &Path) -> Option<ModelDescriptor> {
        if path.is_file() && path.extension().and_then(|s| s.to_str()) == Some("gguf") {
            let g = crate::gguf::GgufFile::open(path).ok()?;
            let family = g.arch().unwrap_or("gguf").to_string();
            let ctx = g.get_u64(&format!("{family}.context_length")).map(|x| x as usize);
            return Some(ModelDescriptor {
                id: id.clone(),
                provider_id: self.id.clone(),
                display_name: id,
                family,
                format: "gguf".into(),
                capabilities: EngineCapabilities::native_transformer(),
                sites: Vec::new(),
                context_length: ctx,
                params: None,
                location: Some(path.display().to_string()),
                metadata: Value::Null,
            });
        }
        let cfg_path = path.join("config.json");
        if !cfg_path.is_file() {
            return None;
        }
        let raw = std::fs::read_to_string(&cfg_path).ok()?;
        let val: Value = serde_json::from_str(&raw).ok()?;
        if let Some(mc) = val.get("model_config") {
            let family = val.get("family").and_then(Value::as_str).unwrap_or("lain64").to_string();
            let display_name = val.get("display_name").and_then(Value::as_str).unwrap_or(&id).to_string();
            let ctx = mc.get("seq_len").and_then(Value::as_u64).map(|x| x as usize);
            let params = val.get("param_count").and_then(Value::as_u64);
            return Some(ModelDescriptor {
                id,
                provider_id: self.id.clone(),
                display_name,
                family,
                format: "lain64-safetensors".into(),
                capabilities: EngineCapabilities::native_lain64(),
                sites: Vec::new(),
                context_length: ctx,
                params,
                location: Some(path.display().to_string()),
                metadata: Value::Null,
            });
        }
        if val.get("model_type").is_some() || val.get("hidden_size").is_some() {
            let family = val.get("model_type").and_then(Value::as_str).unwrap_or("transformer").to_string();
            let ctx = val.get("max_position_embeddings").and_then(Value::as_u64).map(|x| x as usize);
            return Some(ModelDescriptor {
                id: id.clone(),
                provider_id: self.id.clone(),
                display_name: id,
                family,
                format: "hf-safetensors".into(),
                capabilities: EngineCapabilities::native_transformer(),
                sites: Vec::new(),
                context_length: ctx,
                params: None,
                location: Some(path.display().to_string()),
                metadata: Value::Null,
            });
        }
        None
    }
}

impl InferenceProvider for NativeProvider {
    fn id(&self) -> &str {
        &self.id
    }

    fn kind(&self) -> &'static str {
        "native"
    }

    fn health(&self) -> ProviderHealth {
        ProviderHealth {
            provider_id: self.id.clone(),
            kind: self.kind().into(),
            healthy: true,
            detail: format!("tachibana-core ({})", env_backend().name()),
            compiled_ffi: compiled_ffi_backends().into_iter().map(String::from).collect(),
        }
    }

    fn discover(&self) -> Result<Vec<ModelDescriptor>> {
        let mut out = Vec::new();
        let mut seen = std::collections::BTreeSet::new();
        for (id, p) in self.extra_paths.read().unwrap_or_else(|p| p.into_inner()).iter() {
            if let Some(d) = self.describe_path(id.clone(), p) {
                seen.insert(d.id.clone());
                out.push(d);
            }
        }
        let models_dir = self.models_root.join("models");
        if let Ok(entries) = std::fs::read_dir(&models_dir) {
            let mut items: Vec<_> = entries.flatten().collect();
            items.sort_by_key(|e| e.file_name());
            for e in items {
                let p = e.path();
                let id = if p.is_file() {
                    p.file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default()
                } else {
                    e.file_name().to_string_lossy().into_owned()
                };
                if id.is_empty() || seen.contains(&id) {
                    continue;
                }
                if let Some(d) = self.describe_path(id, &p) {
                    seen.insert(d.id.clone());
                    out.push(d);
                }
            }
        }
        Ok(out)
    }

    fn load(&self, model_id: &str) -> Result<Arc<dyn ProviderModel>> {
        if let Some(cached) = self.cache.read().unwrap_or_else(|p| p.into_inner()).get(model_id) {
            return Ok(cached.clone());
        }
        let path = self.resolve_path(model_id).ok_or_else(|| anyhow!("native model `{model_id}` not found"))?;
        let arch = load_architecture(&path, LoadOptions::default())?;
        let tok = self.find_tokenizer(&path);
        let summary = arch.summary();
        let desc = ModelDescriptor {
            id: model_id.to_string(),
            provider_id: self.id.clone(),
            display_name: summary.id.clone(),
            family: summary.family.clone(),
            format: if path.extension().and_then(|s| s.to_str()) == Some("gguf") {
                "gguf".into()
            } else if arch.family() == "lain64" {
                "lain64-safetensors".into()
            } else {
                "hf-safetensors".into()
            },
            capabilities: arch.capabilities(),
            sites: arch.describe_sites(),
            context_length: Some(summary.capacity),
            params: Some(summary.n_params),
            location: Some(path.display().to_string()),
            metadata: json!({
                "dim": summary.dim,
                "n_layers": summary.n_layers,
                "vocab_size": summary.vocab_size,
                "mapped_bytes": arch.mapped_bytes(),
                "private_bytes": arch.private_bytes(),
            }),
        };
        let loaded = Arc::new(NativeProviderModel { descriptor: desc, arch, tokenizer: tok });
        self.cache.write().unwrap_or_else(|p| p.into_inner()).insert(model_id.to_string(), loaded.clone());
        Ok(loaded)
    }
}

/// Loaded native `tachibana-core` model implementing [`ProviderModel`].
pub struct NativeProviderModel {
    descriptor: ModelDescriptor,
    arch: Arc<dyn Architecture>,
    tokenizer: Option<Arc<dyn TextTokenizer>>,
}

impl ProviderModel for NativeProviderModel {
    fn descriptor(&self) -> &ModelDescriptor {
        &self.descriptor
    }

    fn generate(&self, req: &GenerateRequest, mut on_chunk: Option<&mut dyn FnMut(GenerateChunk)>) -> Result<GenerateResponse> {
        let tok = self
            .tokenizer
            .as_ref()
            .ok_or_else(|| anyhow!("model `{}` has no tokenizer available for text generation", self.descriptor.id))?;
        let t0 = Instant::now();
        let prompt_text = if let Some(p) = &req.prompt {
            p.clone()
        } else {
            ChatTemplate::for_family(&self.descriptor.family).render(&req.messages, true)
        };
        let prompt_ids = tok.encode(&prompt_text, true, false);
        let summary = self.arch.summary();
        let cap = summary.capacity.max(1);
        let mut session = self
            .arch
            .clone()
            .open_session(QuantMode::FP32, cap, env_backend(), ExecutionPolicy::Fast);

        let dropped = prompt_ids.len().saturating_sub(cap.saturating_sub(1));
        let fed = &prompt_ids[dropped..];
        if !fed.is_empty() {
            session.prefill(fed);
        }

        let mut sampler = Sampler::default();
        let mut rng = Rng::new(req.seed.unwrap_or(42));
        let sp = SampleParams { temperature: req.temperature, top_p: req.top_p };
        let eos = tok.eos_id();
        let mut generated_ids = Vec::new();
        let mut assembled = String::new();
        let mut logprobs = Vec::new();
        let mut finish_reason = "length".to_string();

        for _ in 0..req.max_tokens {
            if session.remaining() == 0 {
                finish_reason = "context_full".into();
                break;
            }
            let logits = session.logits();
            if logits.is_empty() {
                return Err(anyhow!("model `{}` returned empty logits", self.descriptor.id));
            }
            let next_id = sampler.sample(logits, sp, &mut rng);
            let piece = tok.decode(&[next_id]);
            let lp_entry = if req.top_logprobs.is_some() {
                let st = sampler.stat(logits, next_id);
                let top_n = req.top_logprobs.unwrap_or(0).min(10);
                let mut alts = Vec::new();
                if top_n > 0 && !logits.is_empty() {
                    let mut idx: Vec<usize> = (0..logits.len()).collect();
                    idx.sort_by(|&a, &b| logits[b].total_cmp(&logits[a]));
                    let m = logits[idx[0]];
                    let z: f32 = logits.iter().map(|&l| (l - m).exp()).sum();
                    let log_z = m + z.ln();
                    for &ti in idx.iter().take(top_n) {
                        alts.push((tok.decode(&[ti as u32]), logits[ti] - log_z));
                    }
                }
                let e = TokenLogprob { token: piece.clone(), logprob: st.logprob, top_alternatives: alts };
                logprobs.push(e.clone());
                Some(e)
            } else {
                None
            };

            if eos == Some(next_id) {
                finish_reason = "stop".into();
                if let Some(cb) = on_chunk.as_deref_mut() {
                    cb(GenerateChunk { text: String::new(), reasoning: None, logprob: lp_entry, finished: true, finish_reason: Some("stop".into()) });
                }
                break;
            }

            generated_ids.push(next_id);
            assembled.push_str(&piece);
            let hit_stop = req.stop.iter().any(|s| !s.is_empty() && assembled.ends_with(s.as_str()));
            if let Some(cb) = on_chunk.as_deref_mut() {
                cb(GenerateChunk {
                    text: piece,
                    reasoning: None,
                    logprob: lp_entry,
                    finished: hit_stop,
                    finish_reason: hit_stop.then(|| "stop".into()),
                });
            }
            if hit_stop {
                finish_reason = "stop".into();
                break;
            }
            session.step(next_id);
        }

        let (reasoning, text) = split_reasoning(&assembled);
        Ok(GenerateResponse {
            text,
            reasoning,
            finish_reason,
            prompt_tokens: Some(fed.len()),
            completion_tokens: Some(generated_ids.len()),
            logprobs,
            timings: None,
            elapsed_ms: t0.elapsed().as_millis() as u64,
        })
    }

    fn tokenize(&self, text: &str, add_special: bool) -> Result<Vec<u32>> {
        let tok = self
            .tokenizer
            .as_ref()
            .ok_or_else(|| anyhow!("model `{}` has no tokenizer loaded", self.descriptor.id))?;
        Ok(tok.encode(text, add_special, false))
    }

    fn detokenize(&self, ids: &[u32]) -> Result<String> {
        let tok = self
            .tokenizer
            .as_ref()
            .ok_or_else(|| anyhow!("model `{}` has no tokenizer loaded", self.descriptor.id))?;
        Ok(tok.decode(ids))
    }

    fn logits_for_tokens(&self, tokens: &[u32]) -> Result<Vec<f32>> {
        validate_tokens(tokens, self.arch.summary().vocab_size)?;
        let cap = self.arch.summary().capacity.max(tokens.len() + 1);
        let mut session = self
            .arch
            .clone()
            .open_session(QuantMode::FP32, cap, env_backend(), ExecutionPolicy::Fast);
        Ok(session.prefill(tokens).to_vec())
    }

    fn probe_step(&self, tokens: &[u32], probe: &Probe) -> Result<(Vec<f32>, Vec<Trace>)> {
        validate_tokens(tokens, self.arch.summary().vocab_size)?;
        let cap = self.arch.summary().capacity.max(tokens.len() + 1);
        let mut session = self
            .arch
            .clone()
            .open_session(QuantMode::FP32, cap, env_backend(), ExecutionPolicy::ParityStrict);
        session.set_probe(Some(probe.clone()));
        let mut traces = Vec::with_capacity(tokens.len());
        for &t in tokens {
            session.step(t);
            traces.push(session.take_trace());
        }
        Ok((session.logits().to_vec(), traces))
    }

    fn as_native_arch(&self) -> Option<Arc<dyn Architecture>> {
        Some(self.arch.clone())
    }
}

fn validate_tokens(tokens: &[u32], vocab_size: usize) -> Result<()> {
    if tokens.is_empty() {
        anyhow::bail!("tokens must not be empty");
    }
    for &t in tokens {
        if (t as usize) >= vocab_size {
            anyhow::bail!("token id {t} out of range for vocab_size {vocab_size}");
        }
    }
    Ok(())
}
