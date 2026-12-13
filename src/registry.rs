//! Model discovery: `<root>/manifest.json` plus a scan of `<root>/models/*/`.
//! The manifest only orders and labels; anything on disk with a `config.json` is listed,
//! so a model exported after the manifest was written still shows up on rescan.

use crate::config::{ModelConfig, ModelMeta};
use crate::model::{check_config, check_tensors, read_header};
use anyhow::{Context, Result};
use serde::Deserialize;
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

/// The directory inside the crate that holds the models root: `manifest.json`, `models/`,
/// `tokenizers/`, `reference/`, `eval_prompts.json`.
pub const LIBRARY_DIR: &str = "library";

/// Where the models root in force comes from, most specific first.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RootSource {
    /// `--root`.
    Flag,
    /// `$LAIN_MODELS_ROOT`.
    Environment,
    /// `paths.models_root` of a settings profile or of the saved settings, for a run that
    /// reads a settings file.
    Settings,
    /// The crate's `library/`, found beside the binary.
    Library,
}

/// `--root`, else `$LAIN_MODELS_ROOT`, else the crate's `library/`: looked for in the working
/// directory, then beside each directory above the running executable (so
/// `target/release/tachibana` finds it from anywhere). When there is none, the answer is
/// `library` relative to the working directory, and the caller reports that it is missing.
pub fn resolve_root(flag: Option<&str>) -> Result<PathBuf> {
    resolve_root_from(flag, None).map(|(root, _)| root)
}

/// As `resolve_root`, with the root the settings name (`settings::Settings::models_root`)
/// between the environment and `library/`: `--root`, else `$LAIN_MODELS_ROOT`, else the
/// settings, else `library/`. Also says which of them it was.
pub fn resolve_root_from(flag: Option<&str>, settings: Option<&str>) -> Result<(PathBuf, RootSource)> {
    let env = std::env::var("LAIN_MODELS_ROOT").ok();
    Ok(match pick_root(flag, env.as_deref(), settings) {
        Some(found) => found,
        None => (library_root(), RootSource::Library),
    })
}

/// The first of the flag, the environment variable and the settings that names a root
/// (an empty one names none); `None` when it is `library/`'s turn.
pub fn pick_root(flag: Option<&str>, env: Option<&str>, settings: Option<&str>) -> Option<(PathBuf, RootSource)> {
    if let Some(r) = flag {
        return Some((expand_home(r), RootSource::Flag));
    }
    if let Some(r) = env.filter(|r| !r.is_empty()) {
        return Some((expand_home(r), RootSource::Environment));
    }
    settings.filter(|r| !r.trim().is_empty()).map(|r| (expand_home(r), RootSource::Settings))
}

fn library_root() -> PathBuf {
    let here = PathBuf::from(LIBRARY_DIR);
    if is_models_root(&here) {
        return here;
    }
    if let Ok(exe) = std::env::current_exe() {
        let exe = exe.canonicalize().unwrap_or(exe);
        if let Some(found) = exe.ancestors().skip(1).map(|d| d.join(LIBRARY_DIR)).find(|d| is_models_root(d)) {
            return found;
        }
    }
    here
}

/// A directory that has a manifest or a `models/` directory.
fn is_models_root(dir: &Path) -> bool {
    dir.join("manifest.json").is_file() || dir.join("models").is_dir()
}

pub fn expand_home(p: &str) -> PathBuf {
    if let Some(rest) = p.strip_prefix("~/") {
        if let Ok(home) = std::env::var("HOME") {
            return Path::new(&home).join(rest);
        }
    }
    PathBuf::from(p)
}

#[derive(Debug, Clone, Deserialize, Default)]
struct ManifestEntry {
    id: String,
    #[serde(default)]
    display_name: Option<String>,
    #[serde(default)]
    family: Option<String>,
    #[serde(default)]
    stage: Option<String>,
    #[serde(default)]
    path: Option<String>,
    #[serde(default)]
    n64_tps: Option<f64>,
    #[serde(default)]
    rdram_mb: Option<f64>,
    #[serde(default)]
    val_ce: Option<f64>,
    #[serde(default)]
    fp_counterpart: Option<String>,
    #[serde(default)]
    target_label: Option<String>,
    #[serde(default)]
    memory_unit: Option<String>,
}

#[derive(Debug, Clone, Deserialize, Default)]
struct Manifest {
    #[serde(default)]
    models: Vec<ManifestEntry>,
}

#[derive(Debug, Clone, PartialEq)]
pub enum Support {
    Ok,
    /// Runs, with something the user should know (shown in the browser).
    Warn(String),
    /// Will not be run: wrong would be worse than absent.
    Unsupported(String),
}

#[derive(Debug, Clone)]
pub struct Entry {
    pub id: String,
    pub dir: PathBuf,
    pub display_name: String,
    pub family: String,
    pub stage: String,
    pub n64_tps: Option<f64>,
    pub rdram_mb: Option<f64>,
    pub val_ce: Option<f64>,
    pub plain_lain_ce: Option<f64>,
    pub notes: String,
    pub params: Option<u64>,
    pub fp_counterpart: Option<String>,
    pub target_label: Option<String>,
    pub memory_unit: Option<String>,
    pub cfg: Option<ModelConfig>,
    pub support: Support,
}

impl Entry {
    pub fn is_moe(&self) -> bool {
        self.cfg.as_ref().map(|c| c.is_moe()).unwrap_or(false)
    }
    pub fn precision(&self) -> Option<crate::config::PrecisionCapabilities> {
        self.cfg.as_ref().map(|c| c.precision_capabilities(self.fp_counterpart.clone()))
    }
    pub fn runnable(&self) -> bool {
        !matches!(self.support, Support::Unsupported(_))
    }
    /// Short architecture tag for the browser.
    pub fn tag(&self) -> &'static str {
        match &self.cfg {
            None => "???",
            Some(c) if c.is_moe() => "MoE",
            Some(c) if c.sparse_block_size > 0 => "Sparse",
            Some(_) => "Dense",
        }
    }
    /// One-line geometry, e.g. `10L d320 5Q/1KV · 10×128 top-4 + 128 shared`.
    pub fn geometry(&self) -> String {
        let Some(c) = &self.cfg else { return String::new() };
        let ffn = if c.is_moe() {
            let shared = if c.shared_hidden_dim > 0 { format!(" + {} shared", c.shared_hidden_dim) } else { String::new() };
            format!("{}×{} top-{}{}", c.n_experts, c.moe_hidden_dim, c.n_experts_active, shared)
        } else {
            let anchor = if c.shared_hidden_dim > 0 && c.ffn_type == "relu2" { format!(" + {} anchor", c.shared_hidden_dim) } else { String::new() };
            let sparse = if c.sparse_block_size > 0 { format!(" blk{} K{}", c.sparse_block_size, c.sparse_max_active) } else { String::new() };
            format!("{} {}{}{}", c.hidden_dim, c.ffn_type, anchor, sparse)
        };
        format!("{}L d{} {}Q/{}KV · {}", c.n_layers, c.dim, c.n_heads, c.n_kv_heads, ffn)
    }
}

fn inspect(dir: &Path, tok_vocab: Option<usize>) -> (Option<ModelMeta>, Support) {
    let cfg_path = dir.join("config.json");
    let st_path = dir.join("model.safetensors");
    if !cfg_path.is_file() {
        return (None, Support::Unsupported("config.json missing".into()));
    }
    let meta: ModelMeta = match std::fs::read_to_string(&cfg_path).map_err(|e| e.to_string()).and_then(|s| serde_json::from_str(&s).map_err(|e| e.to_string())) {
        Ok(m) => m,
        Err(e) => return (None, Support::Unsupported(format!("config.json: {e}"))),
    };
    let cfg = &meta.model_config;
    if let Err(e) = check_config(cfg) {
        return (Some(meta), Support::Unsupported(e));
    }
    if !st_path.is_file() {
        return (Some(meta), Support::Unsupported("model.safetensors missing".into()));
    }
    let header = match read_header(&st_path) {
        Ok(h) => h,
        Err(e) => return (Some(meta), Support::Unsupported(format!("model.safetensors: {e}"))),
    };
    if let Err(e) = check_tensors(cfg, &header) {
        return (Some(meta), Support::Unsupported(e));
    }
    if let Some(v) = tok_vocab {
        if v != cfg.vocab_size {
            return (Some(meta.clone()), Support::Unsupported(format!("vocab_size {} does not match the {v}-token tokenizer", cfg.vocab_size)));
        }
    }
    let unknown = cfg.unknown_truthy_fields();
    if !unknown.is_empty() {
        return (Some(meta.clone()), Support::Warn(format!("unknown config fields set: {}", unknown.join(", "))));
    }
    (Some(meta), Support::Ok)
}

/// An entry for a model directory given directly (a training run's export, say) instead of
/// being found under `<root>/models`. The ID is the one in `config.json`, else the
/// directory name; the same support checks as `scan` apply.
pub fn inspect_dir(dir: &Path, tok_vocab: Option<usize>) -> Entry {
    let (meta, support) = inspect(dir, tok_vocab);
    let m = meta.as_ref();
    let dir_name = dir.file_name().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default();
    let id = m.map(|m| m.id.clone()).filter(|s| !s.is_empty()).unwrap_or(dir_name);
    let cfg = m.map(|m| m.model_config.clone());
    let non_empty = |s: Option<String>| s.filter(|x| !x.is_empty());
    Entry {
        display_name: non_empty(m.and_then(|m| m.display_name.clone())).unwrap_or_else(|| id.clone()),
        family: non_empty(m.and_then(|m| m.family.clone())).unwrap_or_else(|| cfg.as_ref().map(|c| c.arch_type.clone()).unwrap_or_default()),
        stage: non_empty(m.and_then(|m| m.stage.clone())).unwrap_or_default(),
        n64_tps: m.and_then(|m| m.n64_tps),
        rdram_mb: m.and_then(|m| m.rdram_mb),
        val_ce: m.and_then(|m| m.val_ce),
        plain_lain_ce: m.and_then(|m| m.plain_lain_ce),
        notes: m.and_then(|m| m.notes.clone()).unwrap_or_default(),
        params: m.and_then(|m| m.param_count),
        fp_counterpart: non_empty(m.and_then(|m| m.fp_counterpart.clone())),
        target_label: None,
        memory_unit: None,
        cfg,
        support,
        id,
        dir: dir.to_path_buf(),
    }
}

/// Lists every model under `<root>/models`, manifest order first, then the rest by name.
pub fn scan(root: &Path, tok_vocab: Option<usize>) -> Result<Vec<Entry>> {
    let models_dir = root.join("models");
    let manifest: Manifest = match std::fs::read_to_string(root.join("manifest.json")) {
        Ok(s) => serde_json::from_str(&s).context("parsing manifest.json")?,
        Err(_) => Manifest::default(),
    };
    let mut dirs: BTreeMap<String, PathBuf> = BTreeMap::new();
    if let Ok(rd) = std::fs::read_dir(&models_dir) {
        for e in rd.flatten() {
            let p = e.path();
            if p.is_dir() && !e.file_name().to_string_lossy().starts_with('.') {
                dirs.insert(e.file_name().to_string_lossy().into_owned(), p);
            }
        }
    }
    let mut out = Vec::new();
    let mut push = |id: String, dir: PathBuf, me: Option<&ManifestEntry>| {
        let (meta, support) = inspect(&dir, tok_vocab);
        let m = meta.as_ref();
        let pick = |a: Option<String>, b: Option<String>, d: &str| a.or(b).filter(|s| !s.is_empty()).unwrap_or_else(|| d.to_string());
        let cfg = m.map(|m| m.model_config.clone());
        let default_family = cfg.as_ref().map(|c| c.arch_type.clone()).unwrap_or_default();
        out.push(Entry {
            display_name: pick(m.and_then(|m| m.display_name.clone()), me.and_then(|e| e.display_name.clone()), &id),
            family: pick(m.and_then(|m| m.family.clone()), me.and_then(|e| e.family.clone()), &default_family),
            stage: pick(m.and_then(|m| m.stage.clone()), me.and_then(|e| e.stage.clone()), ""),
            n64_tps: m.and_then(|m| m.n64_tps).or(me.and_then(|e| e.n64_tps)),
            rdram_mb: m.and_then(|m| m.rdram_mb).or(me.and_then(|e| e.rdram_mb)),
            val_ce: m.and_then(|m| m.val_ce).or(me.and_then(|e| e.val_ce)),
            plain_lain_ce: m.and_then(|m| m.plain_lain_ce),
            notes: m.and_then(|m| m.notes.clone()).unwrap_or_default(),
            params: m.and_then(|m| m.param_count),
            fp_counterpart: m
                .and_then(|m| m.fp_counterpart.clone())
                .or_else(|| me.and_then(|e| e.fp_counterpart.clone()))
                .filter(|s| !s.is_empty()),
            target_label: me.and_then(|e| e.target_label.clone()).filter(|s| !s.is_empty()),
            memory_unit: me.and_then(|e| e.memory_unit.clone()).filter(|s| !s.is_empty()),
            cfg,
            support,
            id,
            dir,
        });
    };
    for me in &manifest.models {
        let dir = match &me.path {
            Some(p) => root.join(p),
            None => models_dir.join(&me.id),
        };
        let key = dir.file_name().map(|s| s.to_string_lossy().into_owned()).unwrap_or_else(|| me.id.clone());
        dirs.remove(&key);
        push(me.id.clone(), dir, Some(me));
    }
    for (name, dir) in dirs {
        if dir.join("config.json").is_file() || dir.join("model.safetensors").is_file() {
            push(name, dir, None);
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::{expected_tensors, Model, QuantMode, Session};
    use std::sync::Arc;

    /// `--root`, then `LAIN_MODELS_ROOT`, then the settings, then `library/`.
    #[test]
    fn the_root_is_the_flag_then_the_environment_then_the_settings() {
        let p = |s: &str| PathBuf::from(s);
        assert_eq!(pick_root(Some("/flag"), Some("/env"), Some("/settings")), Some((p("/flag"), RootSource::Flag)));
        assert_eq!(pick_root(None, Some("/env"), Some("/settings")), Some((p("/env"), RootSource::Environment)));
        assert_eq!(pick_root(None, Some(""), Some("/settings")), Some((p("/settings"), RootSource::Settings)), "an empty variable names nothing");
        assert_eq!(pick_root(None, None, Some("/settings")), Some((p("/settings"), RootSource::Settings)));
        assert_eq!(pick_root(None, None, Some("  ")), None);
        assert_eq!(pick_root(None, None, None), None, "library/ beside the binary");
    }

    const CFG: &str = r#"{"name":"t","arch_type":"rdram-moe","dim":64,"hidden_dim":0,"n_layers":2,"n_heads":2,"n_kv_heads":1,
        "vocab_size":512,"seq_len":64,"n_experts":4,"n_experts_active":2,"moe_hidden_dim":64,"shared_hidden_dim":64,
        "router_bias":true,"ffn_type":"relu2","qat_bits_attn":4,"qat_bits_ffn":2,"qat_group_size":64,"q2_alphabet":"ternary3",
        "kv_sliding_window":16,"kv_global_period":2,"partial_rope_frac":0.5,"value_residual":true,"qk_norm":true,
        "qk_norm_scalar":true,"unet_skips":true,"x0_residual":true,"router_logit_bias":true,"router_qat_q4":true EXTRA}"#;

    /// Writes a model directory with zero weights for `cfg`, plus / minus some tensors.
    fn write_model(root: &Path, id: &str, extra_cfg: &str, add: &[&str], drop: &[&str]) {
        let dir = root.join("models").join(id);
        std::fs::create_dir_all(&dir).unwrap();
        let cfg_json = CFG.replace("EXTRA", extra_cfg);
        std::fs::write(dir.join("config.json"), format!(r#"{{"id":"{id}","n64_tps":null,"model_config":{cfg_json}}}"#)).unwrap();
        let cfg: ModelConfig = serde_json::from_str(&cfg_json).unwrap();
        let mut tensors = expected_tensors(&cfg);
        tensors.retain(|(n, _)| !drop.contains(&n.as_str()));
        for a in add {
            tensors.push((a.to_string(), vec![4, 64]));
        }
        let mut header = serde_json::Map::new();
        let mut offset = 0usize;
        for (name, shape) in &tensors {
            let bytes = 4 * shape.iter().product::<usize>();
            header.insert(name.clone(), serde_json::json!({"dtype": "F32", "shape": shape, "data_offsets": [offset, offset + bytes]}));
            offset += bytes;
        }
        let mut h = serde_json::to_vec(&header).unwrap();
        while h.len() % 8 != 0 {
            h.push(b' ');
        }
        let mut file = (h.len() as u64).to_le_bytes().to_vec();
        file.extend_from_slice(&h);
        file.resize(file.len() + offset, 0);
        std::fs::write(dir.join("model.safetensors"), file).unwrap();
    }

    #[test]
    fn scan_classifies_models_and_picks_up_new_ones() {
        let root = std::env::temp_dir().join(format!("lain-eval-registry-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        write_model(&root, "good", "", &[], &[]);
        write_model(&root, "lora", "", &["layers.0.attn.wq.lora_A"], &[]);
        write_model(&root, "short", "", &[], &["layers.1.moe.router_b"]);
        write_model(&root, "future", r#","brand_new_flag":true"#, &[], &[]);
        std::fs::create_dir_all(root.join("models").join("empty")).unwrap();
        std::fs::write(root.join("models").join("empty").join("config.json"), "{ not json").unwrap();

        let entries = scan(&root, None).unwrap();
        let get = |id: &str| entries.iter().find(|e| e.id == id).unwrap_or_else(|| panic!("{id} not listed"));
        assert_eq!(get("good").support, Support::Ok);
        assert!(get("good").is_moe() && get("good").n64_tps.is_none());
        assert!(matches!(&get("lora").support, Support::Unsupported(w) if w.contains("unexpected layers.0.attn.wq.lora_A")));
        assert!(matches!(&get("short").support, Support::Unsupported(w) if w.contains("missing layers.1.moe.router_b")));
        assert!(matches!(&get("future").support, Support::Warn(w) if w.contains("brand_new_flag")));
        assert!(matches!(&get("empty").support, Support::Unsupported(_)));
        // a tokenizer of another size makes a model unrunnable here
        let entries = scan(&root, Some(16384)).unwrap();
        assert!(matches!(&entries.iter().find(|e| e.id == "good").unwrap().support, Support::Unsupported(w) if w.contains("vocab_size")));

        // the unsupported layouts are refused by the loader too, not just hidden in the browser
        assert!(Model::load(&root.join("models").join("lora")).is_err());
        assert!(Model::load(&root.join("models").join("short")).is_err());
        let m = Arc::new(Model::load(&root.join("models").join("good")).unwrap());
        let mut s = Session::new(m, QuantMode::N64);
        assert!(s.feed(&[1, 2, 3]).iter().all(|v| v.is_finite()));

        // hot reload: a model exported later appears on the next scan, without a manifest
        write_model(&root, "phase2-new", "", &[], &[]);
        assert!(scan(&root, None).unwrap().iter().any(|e| e.id == "phase2-new" && e.runnable()));
        let _ = std::fs::remove_dir_all(&root);
    }
}
