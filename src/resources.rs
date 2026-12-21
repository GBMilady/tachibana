//! Memory governor: how much can be loaded and run at once before the machine swaps.
//!
//! There is no cap on how many models are loaded or invoked in parallel. What stands in the
//! way is a preflight check: before models are loaded, sessions opened or jobs queued, the
//! caller describes what is about to happen as a [`Plan`] and the [`Governor`] compares the
//! bytes it will need with what the machine can give without swapping. The answer is a
//! [`Verdict`]: `Ok`, `Warn` or `Refuse`, with the numbers, a message for a person or an
//! agent, and the ways to override.
//!
//! The need is predictable: a model's resident size follows from its `config.json` and the
//! safetensors header ([`estimate_model`]), a session's from the model geometry and the
//! context cap ([`estimate_session`]).
//!
//! Policy is [`Policy::Enforce`] by default (an over-budget plan is refused). It can be
//! changed at seven scopes, the most specific one that is set wins:
//!
//! 1. the invocation (`Overrides::invocation`, a field on the request),
//! 2. the batch job (`Overrides::job`, a field on the job spec, for everything the job starts),
//! 3. the session (`Overrides::session`, a [`SessionScope`] handle held for an MCP
//!    connection, a chat session or a TUI run),
//! 4. the process (`Governor::set_process_policy`, until exit),
//! 5. the environment (`TACHIBANA_MEM_GUARD=off|warn|enforce`, read when the governor is
//!    created; `off` disables the guard completely unless a more specific scope turns it
//!    back on),
//! 6. the settings profile selected for the run, and
//! 7. the saved settings, for a run that reads a settings file
//!    (`Governor::apply_settings`: both sit below the environment and above the default,
//!    as do the headroom and the safety factor a profile or the file sets).
//!
//! The governor only counts bytes. CPU oversubscription (more worker threads than cores) is
//! reported as advice and never changes a verdict.
//!
//! Whoever wants to be told when the books change registers a watcher
//! ([`Governor::watch`]): it is called, with no lock of the books held, whenever the bytes
//! reserved or the policy that applies to a call without an override of its own are no
//! longer what the watcher was told last ([`Books`]). The ops layer publishes that on the
//! event stream as `changed` on the topic `resources`.

use crate::config::{ModelConfig, ModelMeta};
use crate::model::{expected_tensors, read_header};
use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock, Weak};
use std::time::{Duration, Instant};

/// `off | warn | enforce`: the process-wide default policy.
pub const ENV_GUARD: &str = "TACHIBANA_MEM_GUARD";
/// Headroom to keep free, in MiB (overrides the default rule).
pub const ENV_HEADROOM_MB: &str = "TACHIBANA_MEM_HEADROOM_MB";
/// Multiplier applied to every estimate (default 1.10).
pub const ENV_SAFETY: &str = "TACHIBANA_MEM_SAFETY";
/// The request / job-spec field front ends use for a policy override.
pub const OVERRIDE_FIELD: &str = "mem_guard";

const KIB: u64 = 1 << 10;
const MIB: u64 = 1 << 20;
const GIB: u64 = 1 << 30;

/// `12.3 GiB`, `640 MiB`, `0 B`.
pub fn human(bytes: u64) -> String {
    if bytes >= GIB {
        format!("{:.1} GiB", bytes as f64 / GIB as f64)
    } else if bytes >= MIB {
        format!("{:.0} MiB", bytes as f64 / MIB as f64)
    } else if bytes >= KIB {
        format!("{:.0} KiB", bytes as f64 / KIB as f64)
    } else {
        format!("{bytes} B")
    }
}

// ---- system probe -----------------------------------------------------------------------

/// What the operating system reports. A value it does not report is `None`, never a guess.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct SystemInfo {
    pub os: String,
    pub total_bytes: Option<u64>,
    /// Memory that can be handed out without compressing or swapping anything.
    pub available_bytes: Option<u64>,
    /// How `available_bytes` was derived.
    pub available_basis: String,
    pub free_bytes: Option<u64>,
    pub inactive_bytes: Option<u64>,
    pub speculative_bytes: Option<u64>,
    pub purgeable_bytes: Option<u64>,
    pub file_backed_bytes: Option<u64>,
    /// Physical memory the compressor occupies (macOS).
    pub compressor_bytes: Option<u64>,
    pub swap_total_bytes: Option<u64>,
    pub swap_used_bytes: Option<u64>,
    /// macOS `kern.memorystatus_vm_pressure_level`: 1 normal, 2 warning, 4 critical.
    pub pressure_level: Option<u32>,
    pub cores: Option<usize>,
    pub performance_cores: Option<usize>,
    pub efficiency_cores: Option<usize>,
}

/// Where the governor gets its system numbers. Injectable, so tests are deterministic.
pub trait Probe: Send + Sync {
    fn sample(&self) -> SystemInfo;
}

/// A probe that returns what it was given.
#[derive(Debug, Default)]
pub struct FixedProbe(pub Mutex<SystemInfo>);

impl FixedProbe {
    pub fn new(info: SystemInfo) -> Self {
        Self(Mutex::new(info))
    }
    /// A machine with `total` RAM of which `available` can be used without swapping.
    pub fn machine(total: u64, available: u64, cores: usize) -> Self {
        Self::new(SystemInfo {
            os: "fixed".into(),
            total_bytes: Some(total),
            available_bytes: Some(available),
            available_basis: "fixed".into(),
            swap_used_bytes: Some(0),
            cores: Some(cores),
            ..Default::default()
        })
    }
    pub fn set(&self, info: SystemInfo) {
        *self.0.lock().unwrap_or_else(|p| p.into_inner()) = info;
    }
    pub fn update(&self, f: impl FnOnce(&mut SystemInfo)) {
        f(&mut self.0.lock().unwrap_or_else(|p| p.into_inner()));
    }
}

impl Probe for FixedProbe {
    fn sample(&self) -> SystemInfo {
        self.0.lock().unwrap_or_else(|p| p.into_inner()).clone()
    }
}

/// The real machine: `sysctl` + `vm_stat` on macOS, `/proc/meminfo` on Linux.
#[derive(Debug, Default, Clone, Copy)]
pub struct SystemProbe;

fn run(cmd: &str, args: &[&str]) -> Option<String> {
    let out = std::process::Command::new(cmd).args(args).stderr(std::process::Stdio::null()).output().ok()?;
    // sysctl exits non-zero when one of several names is unknown but still prints the rest
    let s = String::from_utf8_lossy(&out.stdout).into_owned();
    (!s.trim().is_empty()).then_some(s)
}

/// Page counts from `vm_stat`, in bytes.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct VmStat {
    pub page_size: Option<u64>,
    pub free: Option<u64>,
    pub inactive: Option<u64>,
    pub speculative: Option<u64>,
    pub purgeable: Option<u64>,
    pub file_backed: Option<u64>,
    pub compressor: Option<u64>,
}

/// Parses `vm_stat` output. Lines it does not know are ignored; missing ones stay `None`.
pub fn parse_vm_stat(text: &str) -> VmStat {
    let mut v = VmStat::default();
    let mut pages: BTreeMap<String, u64> = BTreeMap::new();
    for line in text.lines() {
        if let Some(i) = line.find("page size of ") {
            let rest = &line[i + "page size of ".len()..];
            let digits: String = rest.chars().take_while(|c| c.is_ascii_digit()).collect();
            v.page_size = digits.parse().ok();
            continue;
        }
        let Some((name, value)) = line.split_once(':') else { continue };
        let digits: String = value.trim().trim_end_matches('.').chars().filter(|c| c.is_ascii_digit()).collect();
        if let Ok(n) = digits.parse::<u64>() {
            pages.insert(name.trim().trim_matches('"').to_string(), n);
        }
    }
    let Some(ps) = v.page_size else { return v };
    let get = |k: &str| pages.get(k).map(|n| n * ps);
    v.free = get("Pages free");
    v.inactive = get("Pages inactive");
    v.speculative = get("Pages speculative");
    v.purgeable = get("Pages purgeable");
    v.file_backed = get("File-backed pages");
    v.compressor = get("Pages occupied by compressor");
    v
}

/// macOS: memory that can be reused without compressing or swapping.
///
/// `free + purgeable + file-backed pages on the inactive and speculative lists`. Free and
/// purgeable pages cost nothing to take. Inactive and speculative pages that are file-backed
/// can be dropped and re-read. The rest of the inactive list is anonymous memory: reusing it
/// means compressing or swapping it, which is the thrashing this guard exists to avoid, so
/// it is not counted. `vm_stat` gives the file-backed total, not its split by list, so the
/// file-backed share is taken as `min(file-backed, inactive + speculative)`. Without that
/// line the whole inactive list is counted and the basis string says so.
pub fn macos_available(v: &VmStat) -> (Option<u64>, String) {
    let (Some(free), Some(inactive)) = (v.free, v.inactive) else {
        return (None, "vm_stat did not report free / inactive pages".into());
    };
    let spec = v.speculative.unwrap_or(0);
    let purge = v.purgeable.unwrap_or(0);
    match v.file_backed {
        Some(fb) => (Some(free + purge + fb.min(inactive + spec)), "vm_stat: free + purgeable + min(file-backed, inactive + speculative)".into()),
        None => (Some(free + purge + inactive + spec), "vm_stat: free + purgeable + inactive + speculative (no file-backed split reported)".into()),
    }
}

/// `total = 9216.00M  used = 7830.56M  free = 1385.44M  (encrypted)` -> (total, used) bytes.
pub fn parse_swapusage(text: &str) -> (Option<u64>, Option<u64>) {
    let field = |name: &str| -> Option<u64> {
        let i = text.find(name)?;
        let rest = text[i + name.len()..].trim_start().strip_prefix('=')?.trim_start();
        let num: String = rest.chars().take_while(|c| c.is_ascii_digit() || *c == '.').collect();
        let unit = rest[num.len()..].chars().next().unwrap_or('M');
        let mul = match unit {
            'K' => KIB,
            'G' => GIB,
            'T' => GIB * 1024,
            _ => MIB,
        } as f64;
        Some((num.parse::<f64>().ok()? * mul) as u64)
    };
    (field("total"), field("used"))
}

/// Linux `/proc/meminfo` -> the fields the governor uses.
pub fn parse_meminfo(text: &str) -> SystemInfo {
    let mut kb: BTreeMap<&str, u64> = BTreeMap::new();
    for line in text.lines() {
        if let Some((k, v)) = line.split_once(':') {
            if let Some(n) = v.split_whitespace().next().and_then(|n| n.parse::<u64>().ok()) {
                kb.insert(k.trim(), n);
            }
        }
    }
    let get = |k: &str| kb.get(k).map(|n| n * KIB);
    let swap_total = get("SwapTotal");
    SystemInfo {
        os: "linux".into(),
        total_bytes: get("MemTotal"),
        available_bytes: get("MemAvailable"),
        available_basis: if kb.contains_key("MemAvailable") { "/proc/meminfo MemAvailable".into() } else { "/proc/meminfo has no MemAvailable".into() },
        free_bytes: get("MemFree"),
        inactive_bytes: get("Inactive"),
        swap_total_bytes: swap_total,
        swap_used_bytes: match (swap_total, get("SwapFree")) {
            (Some(t), Some(f)) => Some(t.saturating_sub(f)),
            _ => None,
        },
        ..Default::default()
    }
}

fn sysctl_map(names: &[&str]) -> BTreeMap<String, String> {
    let mut m = BTreeMap::new();
    if let Some(out) = run("sysctl", names) {
        for line in out.lines() {
            if let Some((k, v)) = line.split_once(':') {
                m.insert(k.trim().to_string(), v.trim().to_string());
            }
        }
    }
    m
}

impl Probe for SystemProbe {
    fn sample(&self) -> SystemInfo {
        let std_cores = std::thread::available_parallelism().ok().map(|n| n.get());
        if cfg!(target_os = "macos") {
            let s = sysctl_map(&["hw.memsize", "hw.ncpu", "hw.perflevel0.physicalcpu", "hw.perflevel1.physicalcpu", "vm.swapusage", "kern.memorystatus_vm_pressure_level"]);
            let num = |k: &str| s.get(k).and_then(|v| v.parse::<u64>().ok());
            let v = run("vm_stat", &[]).map(|t| parse_vm_stat(&t)).unwrap_or_default();
            let (available, basis) = macos_available(&v);
            let (swap_total, swap_used) = s.get("vm.swapusage").map(|t| parse_swapusage(t)).unwrap_or((None, None));
            SystemInfo {
                os: "macos".into(),
                total_bytes: num("hw.memsize"),
                available_bytes: available,
                available_basis: basis,
                free_bytes: v.free,
                inactive_bytes: v.inactive,
                speculative_bytes: v.speculative,
                purgeable_bytes: v.purgeable,
                file_backed_bytes: v.file_backed,
                compressor_bytes: v.compressor,
                swap_total_bytes: swap_total,
                swap_used_bytes: swap_used,
                pressure_level: num("kern.memorystatus_vm_pressure_level").map(|n| n as u32),
                cores: num("hw.ncpu").map(|n| n as usize).or(std_cores),
                performance_cores: num("hw.perflevel0.physicalcpu").map(|n| n as usize),
                efficiency_cores: num("hw.perflevel1.physicalcpu").map(|n| n as usize),
            }
        } else if let Ok(text) = std::fs::read_to_string("/proc/meminfo") {
            let mut info = parse_meminfo(&text);
            info.cores = std_cores;
            info
        } else {
            SystemInfo { os: std::env::consts::OS.into(), available_basis: "no memory probe for this OS".into(), cores: std_cores, ..Default::default() }
        }
    }
}

/// Resident set size of this process (`ps -o rss=`), when the OS can tell.
pub fn process_rss_bytes() -> Option<u64> {
    let pid = std::process::id().to_string();
    let out = run("ps", &["-o", "rss=", "-p", &pid])?;
    out.trim().parse::<u64>().ok().map(|kb| kb * KIB)
}

// ---- estimates --------------------------------------------------------------------------

/// What a model will occupy once loaded, from `config.json` and the safetensors header.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ModelEstimate {
    pub id: String,
    /// Identity for accounting (the model directory): one model is counted once however
    /// many callers share it.
    pub key: String,
    pub file_bytes: u64,
    pub tensors: usize,
    /// The FP32 weight set.
    pub fp32_bytes: u64,
    /// The second, dequantized N64-QAT copy of every tensor that gets one.
    pub qat_bytes: u64,
    /// `fp32_bytes + qat_bytes`: what stays resident.
    pub resident_bytes: u64,
    /// While loading, the file is also held in memory: `resident_bytes + file_bytes`.
    pub peak_load_bytes: u64,
}

/// Whether the loader builds a separate QAT copy of this tensor (`model.rs`: a `Lin` shares
/// its FP32 buffer when its `WeightQuant` is `None`; `quant.rs`: bit widths 4 and 2 quantize,
/// anything else is FP).
fn has_qat_copy(cfg: &ModelConfig, name: &str) -> bool {
    let q = |bits: usize| bits == 4 || bits == 2;
    let (attn, ffn) = (q(cfg.qat_bits_attn), q(cfg.qat_bits_ffn));
    if matches!(name, "tok_emb.weight" | "emb_proj.weight" | "wcls.weight") {
        return attn;
    }
    if name.ends_with(".attn.wq.weight") || name.ends_with(".attn.wk.weight") {
        return cfg.ternary_qk || attn;
    }
    if name.ends_with(".attn.wv.weight") || name.ends_with(".attn.wo.weight") {
        return attn;
    }
    if name.ends_with(".moe.router_w") {
        return cfg.router_qat_q4;
    }
    if !name.ends_with(".weight") {
        return false; // norms, gains, scalars, biases
    }
    if name.contains(".anchor_w") || name.contains(".moe.shared.") {
        return attn; // the Q4 spine and the shared expert quantize at the attention width
    }
    if name.contains(".ffn.w") || name.contains(".moe.experts.") {
        return ffn;
    }
    false
}

/// `(fp32_bytes, qat_bytes)` for a config and a safetensors header (name -> (dtype, shape)).
pub fn estimate_weights(cfg: &ModelConfig, header: &BTreeMap<String, (String, Vec<usize>)>) -> (u64, u64) {
    let (mut fp, mut qat) = (0u64, 0u64);
    for (name, (_, shape)) in header {
        // the loader converts every tensor to f32
        let bytes = 4 * shape.iter().map(|&d| d as u64).product::<u64>();
        fp += bytes;
        if has_qat_copy(cfg, name) {
            qat += bytes;
        }
    }
    (fp, qat)
}

/// `(fp32_bytes, qat_bytes)` from a config alone, using the reference tensor inventory
/// (`model::expected_tensors`): for a model that has not been exported yet.
pub fn estimate_config(cfg: &ModelConfig) -> (u64, u64) {
    let (mut fp, mut qat) = (0u64, 0u64);
    for (name, shape) in expected_tensors(cfg) {
        let bytes = 4 * shape.iter().map(|&d| d as u64).product::<u64>();
        fp += bytes;
        if has_qat_copy(cfg, &name) {
            qat += bytes;
        }
    }
    (fp, qat)
}

/// Estimates a model directory (`config.json` + `model.safetensors`) without loading it.
pub fn estimate_model(dir: &Path) -> Result<ModelEstimate> {
    let cfg_path = dir.join("config.json");
    let meta: ModelMeta = serde_json::from_str(&std::fs::read_to_string(&cfg_path).with_context(|| format!("reading {}", cfg_path.display()))?)
        .with_context(|| format!("parsing {}", cfg_path.display()))?;
    let weights = dir.join("model.safetensors");
    let header = read_header(&weights)?;
    let file_bytes = std::fs::metadata(&weights).with_context(|| format!("reading {}", weights.display()))?.len();
    let (fp32_bytes, qat_bytes) = estimate_weights(&meta.model_config, &header);
    let id = if meta.id.is_empty() { dir.file_name().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default() } else { meta.id };
    let key = std::fs::canonicalize(dir).unwrap_or_else(|_| dir.to_path_buf()).to_string_lossy().into_owned();
    Ok(ModelEstimate { id, key, file_bytes, tensors: header.len(), fp32_bytes, qat_bytes, resident_bytes: fp32_bytes + qat_bytes, peak_load_bytes: fp32_bytes + qat_bytes + file_bytes })
}

/// What one inference session occupies at a context cap.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SessionEstimate {
    pub ctx_cap: usize,
    /// K and V, FP32, every layer and KV head, for the positions the cache will allocate.
    pub kv_bytes: u64,
    pub logits_bytes: u64,
    /// The sampler's probability and index buffers over the vocabulary.
    pub sampler_bytes: u64,
    /// Per-step temporaries.
    pub scratch_bytes: u64,
    pub total_bytes: u64,
}

/// Positions the KV vectors end up allocating for a cap: the session reserves up to
/// `seq_len` positions and grows by doubling beyond it.
fn kv_alloc_positions(cfg: &ModelConfig, ctx_cap: usize) -> usize {
    if ctx_cap <= cfg.seq_len {
        return ctx_cap;
    }
    let mut n = cfg.seq_len.max(1);
    while n < ctx_cap {
        match n.checked_mul(2) {
            Some(next) => n = next,
            None => return ctx_cap,
        }
    }
    n
}

/// A session of `cfg` with its KV cache filled to `ctx_cap` positions. The engine keeps
/// every position on every layer in FP32 (the sliding window limits what is attended to,
/// not what is stored), so this is larger than the N64's INT8 hybrid cache.
pub fn estimate_session(cfg: &ModelConfig, ctx_cap: usize) -> SessionEstimate {
    let kv_dim = (cfg.n_kv_heads as u64).saturating_mul(cfg.head_dim() as u64);
    let kv_bytes = (cfg.n_layers as u64)
        .saturating_mul(kv_dim)
        .saturating_mul(kv_alloc_positions(cfg, ctx_cap) as u64)
        .saturating_mul(8);
    let vocab = cfg.vocab_size as u64;
    let hidden = cfg.hidden_dim.max(cfg.moe_hidden_dim).max(cfg.shared_hidden_dim) as u64;
    let logits_bytes = vocab.saturating_mul(4);
    let sampler_bytes = vocab.saturating_mul(8);
    let scratch_bytes = 4u64
        .saturating_mul(
            16u64
                .saturating_mul(cfg.dim as u64)
                .saturating_add(4u64.saturating_mul(hidden))
                .saturating_add(ctx_cap as u64),
        )
        .saturating_add(64 * KIB);
    let total_bytes = kv_bytes
        .saturating_add(logits_bytes)
        .saturating_add(sampler_bytes)
        .saturating_add(scratch_bytes);
    SessionEstimate { ctx_cap, kv_bytes, logits_bytes, sampler_bytes, scratch_bytes, total_bytes }
}

// ---- policy -----------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Policy {
    /// An over-budget plan is refused.
    Enforce,
    /// An over-budget plan goes ahead with a warning.
    Warn,
    /// No check.
    Off,
}

impl Policy {
    pub fn label(self) -> &'static str {
        match self {
            Policy::Enforce => "enforce",
            Policy::Warn => "warn",
            Policy::Off => "off",
        }
    }
    /// `enforce | warn | off` and the usual synonyms, case-insensitive.
    pub fn parse(s: &str) -> Option<Policy> {
        match s.trim().to_ascii_lowercase().as_str() {
            "enforce" | "on" | "1" | "true" | "strict" => Some(Policy::Enforce),
            "warn" | "warning" => Some(Policy::Warn),
            "off" | "0" | "false" | "disabled" | "disable" | "none" => Some(Policy::Off),
            _ => None,
        }
    }
}

/// Where the policy that decided a verdict came from.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Scope {
    Invocation,
    Job,
    Session,
    Process,
    Environment,
    /// The settings profile selected for the run.
    Profile,
    /// The saved settings, for a run that reads a settings file.
    Settings,
    Default,
}

impl Scope {
    pub fn label(self) -> &'static str {
        match self {
            Scope::Invocation => "this invocation",
            Scope::Job => "the batch job",
            Scope::Session => "the session",
            Scope::Process => "the process setting",
            Scope::Environment => "TACHIBANA_MEM_GUARD",
            Scope::Profile => "the settings profile",
            Scope::Settings => "the saved settings",
            Scope::Default => "the default",
        }
    }
}

struct ScopeInner {
    id: u64,
    label: String,
    policy: Mutex<Option<Policy>>,
}

/// A session-level override: held by whoever owns an MCP connection, a chat session or a
/// TUI run, and passed in `Overrides::session` for everything done on its behalf.
#[derive(Clone)]
pub struct SessionScope {
    inner: Arc<ScopeInner>,
}

impl SessionScope {
    pub fn id(&self) -> u64 {
        self.inner.id
    }
    pub fn label(&self) -> &str {
        &self.inner.label
    }
    pub fn policy(&self) -> Option<Policy> {
        *self.inner.policy.lock().unwrap_or_else(|p| p.into_inner())
    }
    /// `None` clears the session override.
    pub fn set_policy(&self, policy: Option<Policy>) {
        *self.inner.policy.lock().unwrap_or_else(|p| p.into_inner()) = policy;
    }
}

impl std::fmt::Debug for SessionScope {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "SessionScope({} {:?} {:?})", self.inner.id, self.inner.label, self.policy())
    }
}

/// Policy overrides for one preflight, most specific first.
#[derive(Debug, Clone, Default)]
pub struct Overrides {
    pub invocation: Option<Policy>,
    pub job: Option<Policy>,
    pub session: Option<SessionScope>,
}

impl Overrides {
    pub fn none() -> Self {
        Self::default()
    }
    pub fn invocation(policy: Policy) -> Self {
        Self { invocation: Some(policy), ..Default::default() }
    }
    pub fn job(policy: Policy) -> Self {
        Self { job: Some(policy), ..Default::default() }
    }
    pub fn session(scope: &SessionScope) -> Self {
        Self { session: Some(scope.clone()), ..Default::default() }
    }
    pub fn with_invocation(mut self, policy: Option<Policy>) -> Self {
        self.invocation = policy;
        self
    }
    pub fn with_job(mut self, policy: Option<Policy>) -> Self {
        self.job = policy;
        self
    }
    pub fn with_session(mut self, scope: Option<&SessionScope>) -> Self {
        self.session = scope.cloned();
        self
    }
}

// ---- plans and verdicts -----------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Kind {
    /// A loaded model (both weight sets). Keyed by its directory in the model cache, so a
    /// shared model counts once; not keyed for a copy that is loaded outside the cache
    /// (`model_diff`, the checkpoint watcher), which is in memory beside the cached one.
    Model,
    Session,
    Job,
    Worker,
    /// Buffers: the file while a model loads, a weight file kept as read.
    Other,
    /// Activation captures held by a probe run (traces kept per position).
    Capture,
    /// A second QAT weight set built by what-if requantization.
    WhatIf,
    /// A loaded LNLR adapter.
    Adapter,
}

impl Kind {
    pub fn label(self) -> &'static str {
        match self {
            Kind::Model => "model",
            Kind::Session => "session",
            Kind::Job => "job",
            Kind::Worker => "worker",
            Kind::Other => "other",
            Kind::Capture => "capture",
            Kind::WhatIf => "what_if",
            Kind::Adapter => "adapter",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PlanItem {
    pub kind: Kind,
    pub label: String,
    pub bytes: u64,
    /// Items with the same kind and key are one thing (a model shared by several jobs):
    /// counted once, kept until the last holder lets go.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub key: Option<String>,
}

/// What is about to be loaded, opened or queued.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct Plan {
    pub label: String,
    pub items: Vec<PlanItem>,
    /// Worker threads the plan will run. Each adds the configured per-worker overhead to
    /// the need and counts toward the CPU advice.
    #[serde(default)]
    pub threads: usize,
}

impl Plan {
    pub fn new(label: impl Into<String>) -> Self {
        Self { label: label.into(), items: Vec::new(), threads: 0 }
    }
    pub fn item(mut self, kind: Kind, label: impl Into<String>, bytes: u64) -> Self {
        self.items.push(PlanItem { kind, label: label.into(), bytes, key: None });
        self
    }
    pub fn keyed(mut self, kind: Kind, label: impl Into<String>, bytes: u64, key: impl Into<String>) -> Self {
        self.items.push(PlanItem { kind, label: label.into(), bytes, key: Some(key.into()) });
        self
    }
    /// A model to load, keyed by its directory.
    pub fn model(self, est: &ModelEstimate) -> Self {
        self.keyed(Kind::Model, est.id.clone(), est.resident_bytes, est.key.clone())
    }
    /// The transient cost of loading `est`: while a model loads, its file is also held in
    /// memory. Unkeyed, so each concurrent load counts; drop its reservation once loaded.
    pub fn load_buffer(self, est: &ModelEstimate) -> Self {
        self.item(Kind::Other, format!("{} load buffer", est.id), est.file_bytes)
    }
    /// `count` sessions of one size.
    pub fn sessions(mut self, label: impl Into<String>, est: &SessionEstimate, count: usize) -> Self {
        let label = label.into();
        for i in 0..count {
            self.items.push(PlanItem { kind: Kind::Session, label: if count > 1 { format!("{label} #{}", i + 1) } else { label.clone() }, bytes: est.total_bytes, key: None });
        }
        self
    }
    pub fn threads(mut self, n: usize) -> Self {
        self.threads = n;
        self
    }
}

/// The numbers behind a verdict, in bytes.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Assessment {
    pub plan: String,
    pub items: usize,
    /// New bytes the plan needs, safety factor applied; things already reserved under the
    /// same key are not counted again.
    pub needed_bytes: u64,
    /// Reserved by others and not yet allocated (queued jobs, models still loading): the
    /// OS does not show this as used yet.
    pub reserved_pending_bytes: u64,
    /// Reserved and already allocated: the OS number already reflects it.
    pub reserved_resident_bytes: u64,
    pub available_bytes: Option<u64>,
    /// Bytes this process freed a moment ago that `available_bytes` may not show yet
    /// (`Governor::credit_released`); they count as available for this check.
    #[serde(default, skip_serializing_if = "is_zero")]
    pub released_credit_bytes: u64,
    pub available_basis: String,
    pub headroom_bytes: u64,
    pub total_bytes: Option<u64>,
    pub swap_used_bytes: Option<u64>,
    /// `needed + pending + headroom - (available + released credit)`, when that is positive.
    pub shortfall_bytes: Option<u64>,
    pub safety_factor: f64,
    pub threads: usize,
    pub threads_active: usize,
    pub cores: Option<usize>,
    pub policy: Policy,
    pub policy_scope: Scope,
    /// One paragraph for a person or an agent.
    pub message: String,
    /// Non-blocking notes (CPU oversubscription, swap already in use, memory pressure).
    pub advice: Vec<String>,
    /// The exact ways to change the outcome.
    pub overrides: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "verdict", rename_all = "snake_case")]
pub enum Verdict {
    Ok { report: Assessment },
    /// Goes ahead; the report says why it is risky or unknowable.
    Warn { report: Assessment },
    /// Must not go ahead unless overridden.
    Refuse { report: Assessment },
}

impl Verdict {
    pub fn report(&self) -> &Assessment {
        match self {
            Verdict::Ok { report } | Verdict::Warn { report } | Verdict::Refuse { report } => report,
        }
    }
    pub fn allowed(&self) -> bool {
        !matches!(self, Verdict::Refuse { .. })
    }
    pub fn is_ok(&self) -> bool {
        matches!(self, Verdict::Ok { .. })
    }
    pub fn is_warn(&self) -> bool {
        matches!(self, Verdict::Warn { .. })
    }
    pub fn is_refuse(&self) -> bool {
        matches!(self, Verdict::Refuse { .. })
    }
    pub fn label(&self) -> &'static str {
        match self {
            Verdict::Ok { .. } => "ok",
            Verdict::Warn { .. } => "warn",
            Verdict::Refuse { .. } => "refuse",
        }
    }
    pub fn message(&self) -> &str {
        &self.report().message
    }
}

/// The ways to override, as shown in every warning and refusal.
pub fn override_hints() -> Vec<String> {
    vec![
        format!("this call only: set `{OVERRIDE_FIELD}` to \"warn\" or \"off\" on the request (CLI: --mem-guard warn|off)"),
        format!("this batch job: set `{OVERRIDE_FIELD}` in the job spec; it applies to everything the job starts"),
        "this session: set the session's memory-guard policy (MCP connection, chat session or TUI run)".to_string(),
        "until the process exits: set the process memory-guard policy".to_string(),
        format!("always: start with {ENV_GUARD}=warn or {ENV_GUARD}=off"),
    ]
}

// ---- governor ---------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GovernorConfig {
    /// Fixed headroom; `None` uses `max(headroom_floor_bytes, headroom_fraction * total RAM)`.
    pub headroom_bytes: Option<u64>,
    pub headroom_floor_bytes: u64,
    pub headroom_fraction: f64,
    /// Multiplier on every estimate before it is compared with what is available.
    pub safety_factor: f64,
    /// Added per worker thread of a plan (stack + per-thread temporaries).
    pub worker_overhead_bytes: u64,
    /// How long a system sample is reused.
    pub probe_ttl_ms: u64,
    /// How long bytes credited by `Governor::credit_released` stay usable when neither the
    /// OS number nor a new resident reservation has absorbed them first. 0 disables credit.
    #[serde(default = "d_credit_ttl_ms")]
    pub credit_ttl_ms: u64,
}

fn d_credit_ttl_ms() -> u64 {
    5000
}

impl Default for GovernorConfig {
    fn default() -> Self {
        Self { headroom_bytes: None, headroom_floor_bytes: 2 * GIB, headroom_fraction: 0.10, safety_factor: 1.10, worker_overhead_bytes: 4 * MIB, probe_ttl_ms: 250, credit_ttl_ms: d_credit_ttl_ms() }
    }
}

impl GovernorConfig {
    /// The default with `TACHIBANA_MEM_HEADROOM_MB` and `TACHIBANA_MEM_SAFETY` applied.
    pub fn from_env() -> Self {
        Self::from_env_lookup(&|name| std::env::var(name).ok()).0
    }

    /// As `from_env`, from a lookup, and which of the two variables were set and readable
    /// (headroom, safety): those outrank what the settings say (`Governor::apply_settings`).
    pub fn from_env_lookup(env: &dyn Fn(&str) -> Option<String>) -> (Self, (bool, bool)) {
        let mut c = Self::default();
        let mut set = (false, false);
        if let Some(mb) = env(ENV_HEADROOM_MB).and_then(|v| v.trim().parse::<u64>().ok()) {
            c.headroom_bytes = Some(mb * MIB);
            set.0 = true;
        }
        if let Some(f) = env(ENV_SAFETY).and_then(|v| v.trim().parse::<f64>().ok()).filter(|f| f.is_finite() && *f > 0.0) {
            c.safety_factor = f;
            set.1 = true;
        }
        (c, set)
    }
    /// The larger of 2 GiB and 10 % of RAM unless fixed; the floor when RAM is unknown.
    pub fn headroom(&self, total: Option<u64>) -> u64 {
        if let Some(h) = self.headroom_bytes {
            return h;
        }
        let frac = total.map(|t| (t as f64 * self.headroom_fraction) as u64).unwrap_or(0);
        self.headroom_floor_bytes.max(frac)
    }
}

fn is_zero(n: &u64) -> bool {
    *n == 0
}

/// The OS "available" number as the governor last saw it, taken before memory is freed
/// (`Governor::mark_release`) and handed back with the freed bytes
/// (`Governor::credit_released`).
#[derive(Debug, Clone, Copy)]
pub struct ReleaseMark {
    available: Option<u64>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ReservationInfo {
    pub id: u64,
    pub kind: Kind,
    pub label: String,
    pub bytes: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub key: Option<String>,
    /// Holders sharing this reservation.
    pub holders: usize,
    /// Already allocated (the OS number reflects it).
    pub resident: bool,
    pub threads: usize,
}

struct Entry {
    info: ReservationInfo,
    /// Admitted by a check that said it fits (not booked unasked, and not let through by
    /// `warn` or `off` although it did not fit).
    fitted: bool,
}

#[derive(Default)]
struct State {
    entries: BTreeMap<u64, Entry>,
    by_key: BTreeMap<(Kind, String), u64>,
    /// Bytes this process freed that the OS "available" number may not show yet
    /// (`Governor::credit_released`).
    credit: u64,
    /// The OS "available" number the credit is measured against: its level when the bytes
    /// were freed, lowered when the number falls.
    credit_baseline: u64,
    credit_at: Option<Instant>,
}

impl State {
    fn pending(&self) -> u64 {
        self.entries.values().filter(|e| !e.info.resident).map(|e| e.info.bytes).sum()
    }
    fn resident(&self) -> u64 {
        self.entries.values().filter(|e| e.info.resident).map(|e| e.info.bytes).sum()
    }
    fn threads(&self) -> usize {
        self.entries.values().map(|e| e.info.threads).sum()
    }
    /// Brings the release credit up to date with an OS sample and the clock: what the OS
    /// number has risen by since the release is no longer credit (the OS caught up), and
    /// nothing is left after `ttl`.
    fn settle_credit(&mut self, available: Option<u64>, ttl: Duration) {
        if self.credit == 0 {
            return;
        }
        if self.credit_at.map(|t| t.elapsed() >= ttl).unwrap_or(true) {
            self.credit = 0;
            return;
        }
        if let Some(a) = available {
            self.credit = self.credit.saturating_sub(a.saturating_sub(self.credit_baseline));
            self.credit_baseline = a;
        }
    }
}

/// The books in brief, as a watcher is told them ([`Governor::watch`]) and as the event
/// `changed` on the topic `resources` carries them.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Books {
    /// Everything reserved, allocated or not.
    pub reserved_bytes: u64,
    /// The OS "available" number as the governor sampled it last (`None`: not sampled
    /// yet, or the OS does not say). Telling a watcher never takes a new sample.
    pub available_bytes: Option<u64>,
    /// What applies to a call that brings no override of its own (a session's own policy
    /// is that session's: `resources` answers for the caller).
    pub effective_policy: Policy,
    pub effective_scope: Scope,
}

type Tell = Arc<dyn Fn(&Books) -> bool + Send + Sync>;

struct Watcher {
    key: usize,
    /// What it was told last, or what the books were when it began to watch.
    last: (u64, Policy, Scope),
    tell: Tell,
}

struct Inner {
    probe: Arc<dyn Probe>,
    cfg: Mutex<GovernorConfig>,
    env_policy: Option<Policy>,
    /// Whether the environment fixed the headroom and the safety factor: the settings
    /// then do not.
    env_cfg: (bool, bool),
    /// What a settings profile or the saved settings set (`apply_settings`).
    settings: Mutex<SettingsLayer>,
    process_policy: Mutex<Option<Policy>>,
    state: Mutex<State>,
    scopes: Mutex<Vec<Weak<ScopeInner>>>,
    next_id: AtomicU64,
    sample: Mutex<Option<(Instant, SystemInfo)>>,
    watchers: Mutex<Vec<Watcher>>,
}

impl Inner {
    fn release(&self, id: u64) {
        let gone = {
            let mut st = self.state.lock().unwrap_or_else(|p| p.into_inner());
            let gone = match st.entries.get_mut(&id) {
                Some(e) => {
                    e.info.holders = e.info.holders.saturating_sub(1);
                    e.info.holders == 0
                }
                None => false,
            };
            if gone {
                if let Some(e) = st.entries.remove(&id) {
                    if let Some(k) = e.info.key {
                        st.by_key.remove(&(e.info.kind, k));
                    }
                }
            }
            gone
        };
        if gone {
            self.changed();
        }
    }

    /// The policy for a call without an override of its own, and where it comes from.
    fn base_policy(&self) -> (Policy, Scope) {
        if let Some(p) = *self.process_policy.lock().unwrap_or_else(|p| p.into_inner()) {
            return (p, Scope::Process);
        }
        if let Some(p) = self.env_policy {
            return (p, Scope::Environment);
        }
        if let Some((p, scope)) = self.settings.lock().unwrap_or_else(|p| p.into_inner()).policy {
            return (p, scope);
        }
        (Policy::Enforce, Scope::Default)
    }

    /// The books in brief. No probe is run: the available number is the last sample's.
    fn books(&self) -> Books {
        let reserved_bytes = {
            let st = self.state.lock().unwrap_or_else(|p| p.into_inner());
            st.pending() + st.resident()
        };
        let available_bytes = self
            .sample
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .as_ref()
            .and_then(|(_, info)| info.available_bytes);
        let (effective_policy, effective_scope) = self.base_policy();
        Books { reserved_bytes, available_bytes, effective_policy, effective_scope }
    }

    /// Tells every watcher whose last word is no longer true. Clones matching callbacks out
    /// while holding `watchers`, drops the lock, then invokes them so re-entrant calls into
    /// the governor cannot deadlock.
    fn changed(&self) {
        let (now, calls): (Books, Vec<(usize, Tell)>) = {
            let mut watchers = self.watchers.lock().unwrap_or_else(|p| p.into_inner());
            if watchers.is_empty() {
                return;
            }
            let now = self.books();
            let key = (now.reserved_bytes, now.effective_policy, now.effective_scope);
            let mut calls = Vec::new();
            for w in watchers.iter_mut() {
                if w.last != key {
                    w.last = key;
                    calls.push((w.key, w.tell.clone()));
                }
            }
            (now, calls)
        };
        if calls.is_empty() {
            return;
        }
        let mut drop_keys = Vec::new();
        for (wkey, tell) in calls {
            if !tell(&now) {
                drop_keys.push(wkey);
            }
        }
        if !drop_keys.is_empty() {
            let mut watchers = self.watchers.lock().unwrap_or_else(|p| p.into_inner());
            watchers.retain(|w| !drop_keys.contains(&w.key));
        }
    }
}

/// Bytes held on the governor's books until dropped. Sharing a key shares the entry.
pub struct Reservation {
    inner: Arc<Inner>,
    id: u64,
}

impl Reservation {
    pub fn id(&self) -> u64 {
        self.id
    }
    pub fn info(&self) -> Option<ReservationInfo> {
        self.inner.state.lock().unwrap_or_else(|p| p.into_inner()).entries.get(&self.id).map(|e| e.info.clone())
    }
    pub fn bytes(&self) -> u64 {
        self.info().map(|i| i.bytes).unwrap_or(0)
    }
    /// The memory is now really allocated (model loaded, cache filled): from here on the OS
    /// "available" number already accounts for it, so it stops counting as pending.
    pub fn mark_resident(&self) {
        let mut st = self.inner.state.lock().unwrap_or_else(|p| p.into_inner());
        let newly = match st.entries.get_mut(&self.id) {
            Some(e) if !e.info.resident => {
                e.info.resident = true;
                e.info.bytes
            }
            _ => 0,
        };
        // a new allocation the OS number may not show yet takes the place of bytes that
        // were freed and not shown yet: the release credit is spent by it
        st.credit = st.credit.saturating_sub(newly);
    }
    /// Whether these bytes were admitted by a check that said they fit. Bytes that were
    /// booked without asking, or let through by `warn` / `off` although they did not fit,
    /// may live in swap: freeing them is not credited (`Governor::credit_released`).
    pub fn fitted(&self) -> bool {
        self.inner.state.lock().unwrap_or_else(|p| p.into_inner()).entries.get(&self.id).map(|e| e.fitted).unwrap_or(false)
    }
    /// Marks the entry as not known to fit (it grew past a check that said no).
    pub fn clear_fitted(&self) {
        if let Some(e) = self.inner.state.lock().unwrap_or_else(|p| p.into_inner()).entries.get_mut(&self.id) {
            e.fitted = false;
        }
    }
    /// Corrects the size once the real number is known.
    pub fn set_bytes(&self, bytes: u64) {
        if let Some(e) = self.inner.state.lock().unwrap_or_else(|p| p.into_inner()).entries.get_mut(&self.id) {
            e.info.bytes = bytes;
        }
        self.inner.changed();
    }
}

impl Drop for Reservation {
    fn drop(&mut self) {
        self.inner.release(self.id);
    }
}

impl std::fmt::Debug for Reservation {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Reservation({})", self.id)
    }
}

/// A preflight that also took the reservations when it was allowed.
#[derive(Debug)]
pub struct Admission {
    pub verdict: Verdict,
    /// One per plan item (plus one for the workers), empty when refused. Hold them for as
    /// long as the memory is in use.
    pub reservations: Vec<Reservation>,
}

impl Admission {
    pub fn admitted(&self) -> bool {
        self.verdict.allowed()
    }
    /// `Ok((verdict, reservations))` when allowed, `Err(verdict)` when refused.
    pub fn into_result(self) -> std::result::Result<(Verdict, Vec<Reservation>), Verdict> {
        if self.verdict.allowed() {
            Ok((self.verdict, self.reservations))
        } else {
            Err(self.verdict)
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct KindTotals {
    pub count: usize,
    pub bytes: u64,
    pub pending_bytes: u64,
    pub resident_bytes: u64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SessionPolicy {
    pub id: u64,
    pub label: String,
    pub policy: Option<Policy>,
}

/// What the settings layer hands the governor (`settings::Settings::governor_layer`): the
/// policy a profile (`Scope::Profile`) or the saved settings (`Scope::Settings`) set, a
/// fixed headroom in MiB and a safety factor. Each sits below the matching environment
/// variable and above the built-in default.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct SettingsLayer {
    pub policy: Option<(Policy, Scope)>,
    pub headroom_mb: Option<u64>,
    pub safety: Option<f64>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PolicyStatus {
    pub default: Policy,
    /// The policy of the settings profile selected for the run, when it sets one.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub profile: Option<Policy>,
    /// The policy of the saved settings, for a run that reads a settings file that sets one.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub settings: Option<Policy>,
    pub environment: Option<Policy>,
    pub process: Option<Policy>,
    pub sessions: Vec<SessionPolicy>,
    /// What applies to a call that brings no override of its own.
    pub effective: Policy,
    pub effective_scope: Scope,
}

/// A snapshot for `status` calls and the TUI.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Status {
    pub system: SystemInfo,
    pub process_rss_bytes: Option<u64>,
    pub headroom_bytes: u64,
    pub config: GovernorConfig,
    pub reserved_bytes: u64,
    pub reserved_pending_bytes: u64,
    pub reserved_resident_bytes: u64,
    /// Bytes just freed by this process and still credited to what is available
    /// (`Governor::credit_released`).
    #[serde(default)]
    pub released_credit_bytes: u64,
    pub threads_active: usize,
    pub by_kind: BTreeMap<String, KindTotals>,
    pub reservations: Vec<ReservationInfo>,
    pub policy: PolicyStatus,
}

/// Process-wide accounting and the preflight check. Cheap to clone (shared state).
#[derive(Clone)]
pub struct Governor {
    inner: Arc<Inner>,
}

static GLOBAL: OnceLock<Governor> = OnceLock::new();

/// The process governor: the real machine, configured from the environment.
pub fn global() -> &'static Governor {
    GLOBAL.get_or_init(Governor::from_env)
}

impl Governor {
    /// The real machine; `TACHIBANA_MEM_GUARD`, `TACHIBANA_MEM_HEADROOM_MB` and
    /// `TACHIBANA_MEM_SAFETY` are read now.
    pub fn from_env() -> Self {
        Self::from_env_with(Arc::new(SystemProbe))
    }

    /// As `from_env`, with another probe.
    pub fn from_env_with(probe: Arc<dyn Probe>) -> Self {
        Self::from_env_lookup(probe, &|name| std::env::var(name).ok())
    }

    /// As `from_env_with`, with the environment as a lookup (a test passes its own).
    pub fn from_env_lookup(probe: Arc<dyn Probe>, env: &dyn Fn(&str) -> Option<String>) -> Self {
        let policy = env(ENV_GUARD).and_then(|v| Policy::parse(&v));
        let (cfg, env_cfg) = GovernorConfig::from_env_lookup(env);
        Self::build(probe, cfg, policy, env_cfg)
    }

    /// Everything explicit: no environment is read.
    pub fn new(probe: Arc<dyn Probe>, cfg: GovernorConfig, env_policy: Option<Policy>) -> Self {
        Self::build(probe, cfg, env_policy, (false, false))
    }

    fn build(probe: Arc<dyn Probe>, cfg: GovernorConfig, env_policy: Option<Policy>, env_cfg: (bool, bool)) -> Self {
        Self {
            inner: Arc::new(Inner {
                probe,
                cfg: Mutex::new(cfg),
                env_policy,
                env_cfg,
                settings: Mutex::new(SettingsLayer::default()),
                process_policy: Mutex::new(None),
                state: Mutex::new(State::default()),
                scopes: Mutex::new(Vec::new()),
                next_id: AtomicU64::new(1),
                sample: Mutex::new(None),
                watchers: Mutex::new(Vec::new()),
            }),
        }
    }

    /// The configuration in force: the one the governor was made with (or `set_config`
    /// gave it), with the headroom and the safety factor of the settings layer laid over
    /// it wherever the environment did not fix them.
    pub fn config(&self) -> GovernorConfig {
        let mut c = self.inner.cfg.lock().unwrap_or_else(|p| p.into_inner()).clone();
        let s = self.inner.settings.lock().unwrap_or_else(|p| p.into_inner());
        if let (false, Some(mb)) = (self.inner.env_cfg.0, s.headroom_mb) {
            c.headroom_bytes = Some(mb.saturating_mul(MIB));
        }
        if let (false, Some(f)) = (self.inner.env_cfg.1, s.safety.filter(|f| f.is_finite() && *f > 0.0)) {
            c.safety_factor = f;
        }
        c
    }

    /// Sets what a settings profile or the saved settings say about the memory guard
    /// (replacing what was set before; the default layer clears it). The policy applies
    /// below the environment's; the headroom and the safety factor apply unless
    /// `TACHIBANA_MEM_HEADROOM_MB` / `TACHIBANA_MEM_SAFETY` fixed them.
    pub fn apply_settings(&self, layer: SettingsLayer) {
        *self.inner.settings.lock().unwrap_or_else(|p| p.into_inner()) = layer;
        self.inner.changed();
    }

    /// The settings layer as last applied.
    pub fn settings_layer(&self) -> SettingsLayer {
        self.inner.settings.lock().unwrap_or_else(|p| p.into_inner()).clone()
    }

    /// Whether the environment fixed the headroom and the safety factor
    /// (`TACHIBANA_MEM_HEADROOM_MB`, `TACHIBANA_MEM_SAFETY`), in that order.
    pub fn env_fixed(&self) -> (bool, bool) {
        self.inner.env_cfg
    }

    pub fn set_config(&self, cfg: GovernorConfig) {
        *self.inner.cfg.lock().unwrap_or_else(|p| p.into_inner()) = cfg;
    }

    /// The policy from now until the process exits (`None` clears it).
    pub fn set_process_policy(&self, policy: Option<Policy>) {
        *self.inner.process_policy.lock().unwrap_or_else(|p| p.into_inner()) = policy;
        self.inner.changed();
    }

    /// Registers a watcher of the books under `key` (one per key: a second call with the
    /// same key changes nothing). `tell` is called whenever the bytes reserved, or the
    /// policy that applies to a call without an override of its own, differ from what this
    /// watcher was told last; what the books are when it begins to watch is taken as
    /// told. It is called on the thread that changed the books, with no lock of the books
    /// held, one change at a time; it must not call back into the governor in a way that
    /// changes the books. A watcher that returns `false` is removed.
    pub fn watch(&self, key: usize, tell: impl Fn(&Books) -> bool + Send + Sync + 'static) {
        let mut watchers = self.inner.watchers.lock().unwrap_or_else(|p| p.into_inner());
        if watchers.iter().any(|w| w.key == key) {
            return;
        }
        let now = self.inner.books();
        watchers.push(Watcher {
            key,
            last: (now.reserved_bytes, now.effective_policy, now.effective_scope),
            tell: Arc::new(tell),
        });
    }

    /// Whether a watcher is registered under `key`.
    pub fn watched(&self, key: usize) -> bool {
        self.inner.watchers.lock().unwrap_or_else(|p| p.into_inner()).iter().any(|w| w.key == key)
    }

    /// The books in brief, as a watcher is told them. Takes no new sample of the machine.
    pub fn books(&self) -> Books {
        self.inner.books()
    }

    pub fn process_policy(&self) -> Option<Policy> {
        *self.inner.process_policy.lock().unwrap_or_else(|p| p.into_inner())
    }

    pub fn env_policy(&self) -> Option<Policy> {
        self.inner.env_policy
    }

    /// A new session-level override handle, with no policy set.
    pub fn session(&self, label: impl Into<String>) -> SessionScope {
        let inner = Arc::new(ScopeInner { id: self.inner.next_id.fetch_add(1, Ordering::Relaxed), label: label.into(), policy: Mutex::new(None) });
        let mut scopes = self.inner.scopes.lock().unwrap_or_else(|p| p.into_inner());
        scopes.retain(|w| w.strong_count() > 0);
        scopes.push(Arc::downgrade(&inner));
        SessionScope { inner }
    }

    /// The policy that applies and the scope it came from: invocation, then job, then
    /// session, then process, then environment, then the settings profile, then the saved
    /// settings, then the default (`Enforce`).
    pub fn effective_policy(&self, ov: &Overrides) -> (Policy, Scope) {
        if let Some(p) = ov.invocation {
            return (p, Scope::Invocation);
        }
        if let Some(p) = ov.job {
            return (p, Scope::Job);
        }
        if let Some(p) = ov.session.as_ref().and_then(|s| s.policy()) {
            return (p, Scope::Session);
        }
        if let Some(p) = self.process_policy() {
            return (p, Scope::Process);
        }
        if let Some(p) = self.inner.env_policy {
            return (p, Scope::Environment);
        }
        if let Some((p, scope)) = self.inner.settings.lock().unwrap_or_else(|p| p.into_inner()).policy {
            return (p, scope);
        }
        (Policy::Enforce, Scope::Default)
    }

    /// A system sample, reused for `probe_ttl_ms`.
    pub fn system(&self) -> SystemInfo {
        let ttl = Duration::from_millis(self.inner.cfg.lock().unwrap_or_else(|p| p.into_inner()).probe_ttl_ms);
        let mut slot = self.inner.sample.lock().unwrap_or_else(|p| p.into_inner());
        if let Some((at, info)) = slot.as_ref() {
            if at.elapsed() < ttl {
                return info.clone();
            }
        }
        let info = self.inner.probe.sample();
        *slot = Some((Instant::now(), info.clone()));
        info
    }

    /// Books bytes without asking. For memory that is already in use, or to hold a place.
    pub fn reserve(&self, kind: Kind, label: impl Into<String>, bytes: u64) -> Reservation {
        let r = {
            let mut st = self.inner.state.lock().unwrap_or_else(|p| p.into_inner());
            self.insert(&mut st, kind, label.into(), bytes, None, 0, false)
        };
        self.inner.changed();
        r
    }

    /// As `reserve`, sharing the entry with every other holder of the same kind and key.
    pub fn reserve_keyed(&self, kind: Kind, label: impl Into<String>, bytes: u64, key: impl Into<String>) -> Reservation {
        let r = {
            let mut st = self.inner.state.lock().unwrap_or_else(|p| p.into_inner());
            self.insert(&mut st, kind, label.into(), bytes, Some(key.into()), 0, false)
        };
        self.inner.changed();
        r
    }

    fn insert(&self, st: &mut State, kind: Kind, label: String, bytes: u64, key: Option<String>, threads: usize, fitted: bool) -> Reservation {
        if let Some(k) = &key {
            if let Some(&id) = st.by_key.get(&(kind, k.clone())) {
                if let Some(e) = st.entries.get_mut(&id) {
                    e.info.holders += 1;
                    return Reservation { inner: self.inner.clone(), id };
                }
            }
        }
        let id = self.inner.next_id.fetch_add(1, Ordering::Relaxed);
        if let Some(k) = &key {
            st.by_key.insert((kind, k.clone()), id);
        }
        st.entries.insert(id, Entry { info: ReservationInfo { id, kind, label, bytes, key, holders: 1, resident: false, threads }, fitted });
        Reservation { inner: self.inner.clone(), id }
    }

    fn assess(&self, st: &State, plan: &Plan, ov: &Overrides, sys: &SystemInfo) -> Verdict {
        let cfg = self.config();
        let (policy, scope) = self.effective_policy(ov);
        // new bytes: keyed items already on the books, or repeated inside the plan, count once
        let mut seen: Vec<(Kind, &str)> = Vec::new();
        let mut raw = 0u64;
        for it in &plan.items {
            if let Some(k) = &it.key {
                if st.by_key.contains_key(&(it.kind, k.clone())) || seen.contains(&(it.kind, k.as_str())) {
                    continue;
                }
                seen.push((it.kind, k.as_str()));
            }
            raw += it.bytes;
        }
        raw += plan.threads as u64 * cfg.worker_overhead_bytes;
        let needed = (raw as f64 * cfg.safety_factor).ceil() as u64;
        let pending = st.pending();
        let resident = st.resident();
        let headroom = cfg.headroom(sys.total_bytes);
        let threads_active = st.threads();
        // bytes freed a moment ago that the OS number does not show yet count as available
        let credit = if sys.available_bytes.is_some() { st.credit } else { 0 };
        let shortfall = sys.available_bytes.and_then(|a| (needed + pending + headroom).checked_sub(a.saturating_add(credit))).filter(|s| *s > 0);

        let mut advice = Vec::new();
        if let Some(cores) = sys.cores {
            let total_threads = threads_active + plan.threads;
            if plan.threads > 0 && total_threads > cores {
                let perf = sys.performance_cores.map(|p| format!(" ({p} performance)")).unwrap_or_default();
                advice.push(format!("{total_threads} worker threads would be active on {cores} cores{perf}: jobs will be slower and benchmark timings noisier. This is advice only."));
            }
        }
        if let Some(sw) = sys.swap_used_bytes.filter(|s| *s >= GIB) {
            advice.push(format!("{} of swap is already in use: the machine is under memory pressure before this starts.", human(sw)));
        }
        if let Some(level) = sys.pressure_level.filter(|l| *l >= 2) {
            advice.push(format!("The OS reports memory pressure level {level} ({}).", if level >= 4 { "critical" } else { "warning" }));
        }

        let what = format!("\"{}\" ({} item{}{})", plan.label, plan.items.len(), if plan.items.len() == 1 { "" } else { "s" }, if plan.threads > 0 { format!(", {} threads", plan.threads) } else { String::new() });
        let books = if pending + resident > 0 { format!(" on top of {} already reserved ({} not yet allocated)", human(pending + resident), human(pending)) } else { String::new() };
        let freed = if credit > 0 { format!(" plus {} this process has just released", human(credit)) } else { String::new() };
        let machine = match (sys.total_bytes, sys.swap_used_bytes) {
            (Some(t), Some(sw)) => format!("{} RAM, {} kept as headroom, {} swap in use", human(t), human(headroom), human(sw)),
            (Some(t), None) => format!("{} RAM, {} kept as headroom", human(t), human(headroom)),
            _ => format!("{} kept as headroom", human(headroom)),
        };
        let (kind, message): (u8, String) = match (policy, sys.available_bytes, shortfall) {
            (Policy::Off, _, _) => (0, format!("Memory guard is off ({}): {what} needs {} new{books}; not checked.", scope.label(), human(needed))),
            (_, None, _) => (
                1,
                format!(
                    "Memory guard cannot tell how much memory is available ({}), so it cannot say whether {what}, which needs {} new{books}, fits. Going ahead unchecked; watch for swapping.",
                    if sys.available_basis.is_empty() { "the OS did not report it" } else { sys.available_basis.as_str() },
                    human(needed)
                ),
            ),
            (_, Some(avail), None) => (0, format!("Memory guard: {what} needs {} new{books}; {} is available without swapping{freed} ({machine}). It fits.", human(needed), human(avail))),
            (p, Some(avail), Some(short)) => {
                let risk = format!(
                    "Memory guard: {what} needs {} new{books}, but only {} is available without swapping{freed} ({machine}): short by {}. Running it risks thrashing to swap or an out-of-memory kill.",
                    human(needed),
                    human(avail),
                    human(short)
                );
                if p == Policy::Enforce {
                    (2, format!("{risk} Refused under policy \"enforce\" (from {}); override it to run anyway.", scope.label()))
                } else {
                    (1, format!("{risk} Going ahead because the policy is \"warn\" (from {}).", scope.label()))
                }
            }
        };
        let report = Assessment {
            plan: plan.label.clone(),
            items: plan.items.len(),
            needed_bytes: needed,
            reserved_pending_bytes: pending,
            reserved_resident_bytes: resident,
            available_bytes: sys.available_bytes,
            released_credit_bytes: credit,
            available_basis: sys.available_basis.clone(),
            headroom_bytes: headroom,
            total_bytes: sys.total_bytes,
            swap_used_bytes: sys.swap_used_bytes,
            shortfall_bytes: shortfall,
            safety_factor: cfg.safety_factor,
            threads: plan.threads,
            threads_active,
            cores: sys.cores,
            policy,
            policy_scope: scope,
            message,
            advice,
            overrides: if kind == 0 { Vec::new() } else { override_hints() },
        };
        match kind {
            0 => Verdict::Ok { report },
            1 => Verdict::Warn { report },
            _ => Verdict::Refuse { report },
        }
    }

    /// Checks a plan against the machine and the books. Takes nothing.
    pub fn preflight(&self, plan: &Plan, ov: &Overrides) -> Verdict {
        let sys = self.system();
        let ttl = Duration::from_millis(self.config().credit_ttl_ms);
        let mut st = self.inner.state.lock().unwrap_or_else(|p| p.into_inner());
        st.settle_credit(sys.available_bytes, ttl);
        self.assess(&st, plan, ov, &sys)
    }

    /// Checks a plan and, when it is allowed, books every item in the same step, so two
    /// callers cannot both be told the same memory is free.
    pub fn admit(&self, plan: &Plan, ov: &Overrides) -> Admission {
        let sys = self.system();
        let cfg = self.config();
        let mut st = self.inner.state.lock().unwrap_or_else(|p| p.into_inner());
        st.settle_credit(sys.available_bytes, Duration::from_millis(cfg.credit_ttl_ms));
        let verdict = self.assess(&st, plan, ov, &sys);
        let mut reservations = Vec::new();
        if verdict.allowed() {
            let fitted = verdict.report().available_bytes.is_some() && verdict.report().shortfall_bytes.is_none();
            for it in &plan.items {
                reservations.push(self.insert(&mut st, it.kind, it.label.clone(), it.bytes, it.key.clone(), 0, fitted));
            }
            if plan.threads > 0 {
                reservations.push(self.insert(&mut st, Kind::Worker, format!("{} workers", plan.label), plan.threads as u64 * cfg.worker_overhead_bytes, None, plan.threads, fitted));
            }
        }
        drop(st);
        if !reservations.is_empty() {
            self.inner.changed();
        }
        Admission { verdict, reservations }
    }

    /// The OS "available" number as last sampled. Call it before freeing memory that
    /// `credit_released` will be told about, so the number cannot already include it.
    pub fn mark_release(&self) -> ReleaseMark {
        ReleaseMark { available: self.system().available_bytes }
    }

    /// Says that `bytes` of really allocated memory were just freed by this process (an
    /// evicted model's weights, a closed session's KV cache). The OS "available" number
    /// shows freed memory only at its next sample, so until then the bytes are credited to
    /// what is available. The credit ends, whichever comes first, when the OS number has
    /// risen by that much above `mark`, when that many bytes of new reservations have become
    /// resident (`Reservation::mark_resident`), or `credit_ttl_ms` after the last release;
    /// so the same bytes are never counted both as credit and in the OS number, and a model
    /// loaded on the credit uses it up. Nothing is credited while the OS number is unknown.
    /// Callers credit only bytes whose reservation was admitted as fitting
    /// (`Reservation::fitted`): memory forced past the guard may sit in swap.
    pub fn credit_released(&self, mark: ReleaseMark, bytes: u64) {
        let ttl = Duration::from_millis(self.config().credit_ttl_ms);
        let Some(available) = mark.available else { return };
        if bytes == 0 || ttl.is_zero() {
            return;
        }
        let mut st = self.inner.state.lock().unwrap_or_else(|p| p.into_inner());
        if st.credit > 0 {
            st.settle_credit(Some(available), ttl);
        }
        // measured from the lower of the two levels: a rise is then never missed
        st.credit_baseline = if st.credit > 0 { st.credit_baseline.min(available) } else { available };
        st.credit += bytes;
        st.credit_at = Some(Instant::now());
    }

    /// Release credit still usable now (see `credit_released`).
    pub fn released_credit_bytes(&self) -> u64 {
        let sys = self.system();
        let ttl = Duration::from_millis(self.config().credit_ttl_ms);
        let mut st = self.inner.state.lock().unwrap_or_else(|p| p.into_inner());
        st.settle_credit(sys.available_bytes, ttl);
        if sys.available_bytes.is_some() {
            st.credit
        } else {
            0
        }
    }

    /// Bytes currently on the books (pending + resident).
    pub fn reserved_bytes(&self) -> u64 {
        let st = self.inner.state.lock().unwrap_or_else(|p| p.into_inner());
        st.pending() + st.resident()
    }

    pub fn status(&self) -> Status {
        let system = self.system();
        let cfg = self.config();
        let mut st = self.inner.state.lock().unwrap_or_else(|p| p.into_inner());
        st.settle_credit(system.available_bytes, Duration::from_millis(cfg.credit_ttl_ms));
        let mut by_kind: BTreeMap<String, KindTotals> = BTreeMap::new();
        for e in st.entries.values() {
            let t = by_kind.entry(e.info.kind.label().to_string()).or_insert(KindTotals { count: 0, bytes: 0, pending_bytes: 0, resident_bytes: 0 });
            t.count += 1;
            t.bytes += e.info.bytes;
            if e.info.resident {
                t.resident_bytes += e.info.bytes;
            } else {
                t.pending_bytes += e.info.bytes;
            }
        }
        let sessions: Vec<SessionPolicy> = self
            .inner
            .scopes
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .iter()
            .filter_map(|w| w.upgrade())
            .map(|s| SessionPolicy {
                id: s.id,
                label: s.label.clone(),
                policy: *s.policy.lock().unwrap_or_else(|p| p.into_inner()),
            })
            .collect();
        let (effective, effective_scope) = self.effective_policy(&Overrides::none());
        let layer = self.settings_layer();
        Status {
            process_rss_bytes: process_rss_bytes(),
            headroom_bytes: cfg.headroom(system.total_bytes),
            reserved_bytes: st.pending() + st.resident(),
            reserved_pending_bytes: st.pending(),
            reserved_resident_bytes: st.resident(),
            released_credit_bytes: if system.available_bytes.is_some() { st.credit } else { 0 },
            threads_active: st.threads(),
            by_kind,
            reservations: st.entries.values().map(|e| e.info.clone()).collect(),
            policy: PolicyStatus {
                default: Policy::Enforce,
                profile: layer.policy.filter(|(_, s)| *s == Scope::Profile).map(|(p, _)| p),
                settings: layer.policy.filter(|(_, s)| *s != Scope::Profile).map(|(p, _)| p),
                environment: self.inner.env_policy,
                process: self.process_policy(),
                sessions,
                effective,
                effective_scope,
            },
            system,
            config: cfg,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn vm_stat_parses_and_counts_only_reclaimable_pages() {
        let text = "Mach Virtual Memory Statistics: (page size of 16384 bytes)\nPages free:                               46843.\nPages active:                            886428.\nPages inactive:                          868876.\nPages speculative:                        14417.\nPages wired down:                        346204.\nPages purgeable:                          81416.\n\"Translation faults\":               71623397158.\nFile-backed pages:                       305366.\nAnonymous pages:                        1464355.\nPages occupied by compressor:            152895.\n";
        let v = parse_vm_stat(text);
        assert_eq!(v.page_size, Some(16384));
        assert_eq!(v.free, Some(46843 * 16384));
        assert_eq!(v.file_backed, Some(305366 * 16384));
        let (avail, basis) = macos_available(&v);
        // free + purgeable + file-backed (smaller than inactive + speculative here)
        assert_eq!(avail, Some((46843 + 81416 + 305366) * 16384));
        assert!(basis.contains("file-backed"));
        // without the file-backed line the whole inactive list is counted, and it says so
        let v2 = parse_vm_stat(&text.replace("File-backed pages:                       305366.\n", ""));
        let (avail2, basis2) = macos_available(&v2);
        assert_eq!(avail2, Some((46843 + 81416 + 868876 + 14417) * 16384));
        assert!(basis2.contains("no file-backed split"));
        assert_eq!(macos_available(&VmStat::default()).0, None);
    }

    #[test]
    fn swapusage_and_meminfo_parse() {
        let (total, used) = parse_swapusage("total = 9216.00M  used = 7830.56M  free = 1385.44M  (encrypted)");
        assert_eq!(total, Some(9216 * MIB));
        assert_eq!(used, Some((7830.56 * MIB as f64) as u64));
        let m = parse_meminfo("MemTotal:       32000000 kB\nMemFree:         1000000 kB\nMemAvailable:   20000000 kB\nSwapTotal:       8000000 kB\nSwapFree:        6000000 kB\n");
        assert_eq!(m.total_bytes, Some(32_000_000 * KIB));
        assert_eq!(m.available_bytes, Some(20_000_000 * KIB));
        assert_eq!(m.swap_used_bytes, Some(2_000_000 * KIB));
        assert_eq!(parse_meminfo("MemTotal: 1 kB\n").available_bytes, None);
    }

    #[test]
    fn policy_words() {
        for (s, p) in [("off", Policy::Off), ("OFF", Policy::Off), ("0", Policy::Off), ("warn", Policy::Warn), ("enforce", Policy::Enforce), (" on ", Policy::Enforce)] {
            assert_eq!(Policy::parse(s), Some(p), "{s}");
        }
        assert_eq!(Policy::parse("maybe"), None);
        assert_eq!(serde_json::to_string(&Policy::Enforce).unwrap(), "\"enforce\"");
    }

    #[test]
    fn headroom_rule() {
        let c = GovernorConfig::default();
        assert_eq!(c.headroom(Some(36 * GIB)), (36.0 * GIB as f64 * 0.10) as u64);
        assert_eq!(c.headroom(Some(8 * GIB)), 2 * GIB);
        assert_eq!(c.headroom(None), 2 * GIB);
        assert_eq!(GovernorConfig { headroom_bytes: Some(GIB), ..c }.headroom(Some(64 * GIB)), GIB);
    }

    /// The whole chain, one link taken away at a time: invocation, job, session, process,
    /// environment, settings profile, saved settings, the default.
    #[test]
    fn the_policy_chain_ends_in_profile_then_saved_settings_then_enforce() {
        let probe = Arc::new(FixedProbe::machine(8 * GIB, 4 * GIB, 4));
        let g = Governor::new(probe.clone(), GovernorConfig::default(), Some(Policy::Warn));
        let scope = g.session("test");
        scope.set_policy(Some(Policy::Off));
        g.set_process_policy(Some(Policy::Warn));
        g.apply_settings(SettingsLayer { policy: Some((Policy::Off, Scope::Profile)), ..Default::default() });
        let mut ov = Overrides { invocation: Some(Policy::Enforce), job: Some(Policy::Warn), session: Some(scope.clone()) };
        assert_eq!(g.effective_policy(&ov), (Policy::Enforce, Scope::Invocation));
        ov.invocation = None;
        assert_eq!(g.effective_policy(&ov), (Policy::Warn, Scope::Job));
        ov.job = None;
        assert_eq!(g.effective_policy(&ov), (Policy::Off, Scope::Session));
        scope.set_policy(None);
        assert_eq!(g.effective_policy(&ov), (Policy::Warn, Scope::Process));
        g.set_process_policy(None);
        assert_eq!(g.effective_policy(&ov), (Policy::Warn, Scope::Environment));
        // without the environment: the profile, then the saved settings, then the default
        let g = Governor::new(probe, GovernorConfig::default(), None);
        g.apply_settings(SettingsLayer { policy: Some((Policy::Off, Scope::Profile)), ..Default::default() });
        assert_eq!(g.effective_policy(&Overrides::none()), (Policy::Off, Scope::Profile));
        assert_eq!((g.status().policy.profile, g.status().policy.settings), (Some(Policy::Off), None));
        g.apply_settings(SettingsLayer { policy: Some((Policy::Warn, Scope::Settings)), ..Default::default() });
        assert_eq!(g.effective_policy(&Overrides::none()), (Policy::Warn, Scope::Settings));
        assert_eq!(serde_json::to_value(g.preflight(&Plan::new("p"), &Overrides::none()).report()).unwrap()["policy_scope"], "settings");
        g.apply_settings(SettingsLayer::default());
        assert_eq!(g.effective_policy(&Overrides::none()), (Policy::Enforce, Scope::Default));
        // a governor nobody handed settings reports as before: no new member
        let v = serde_json::to_value(g.status().policy).unwrap();
        assert!(v.get("profile").is_none() && v.get("settings").is_none(), "{v}");
        assert_eq!(serde_json::to_string(&Scope::Profile).unwrap(), "\"profile\"");
    }

    /// Headroom and safety factor: the environment, then the settings, then the built-in rule.
    #[test]
    fn headroom_and_safety_come_from_the_environment_then_the_settings() {
        let probe = || Arc::new(FixedProbe::machine(64 * GIB, 32 * GIB, 8));
        let layer = SettingsLayer { policy: None, headroom_mb: Some(512), safety: Some(1.5) };
        // nothing in the environment: the settings apply, and clearing them restores the rule
        let g = Governor::from_env_lookup(probe(), &|_| None);
        assert_eq!((g.config().headroom_bytes, g.config().safety_factor, g.env_fixed()), (None, 1.10, (false, false)));
        g.apply_settings(layer.clone());
        assert_eq!((g.config().headroom_bytes, g.config().safety_factor), (Some(512 * MIB), 1.5));
        assert_eq!(g.status().headroom_bytes, 512 * MIB);
        g.apply_settings(SettingsLayer::default());
        assert_eq!((g.config().headroom_bytes, g.config().safety_factor), (None, 1.10));
        // both variables set: the settings change neither
        let g = Governor::from_env_lookup(probe(), &|name| match name {
            ENV_HEADROOM_MB => Some("100".into()),
            ENV_SAFETY => Some("1.25".into()),
            _ => None,
        });
        g.apply_settings(layer.clone());
        assert_eq!((g.config().headroom_bytes, g.config().safety_factor, g.env_fixed()), (Some(100 * MIB), 1.25, (true, true)));
        // one set, and one that does not parse: only the readable one outranks
        let g = Governor::from_env_lookup(probe(), &|name| match name {
            ENV_HEADROOM_MB => Some("lots".into()),
            ENV_SAFETY => Some("1.25".into()),
            ENV_GUARD => Some("warn".into()),
            _ => None,
        });
        g.apply_settings(layer);
        assert_eq!((g.config().headroom_bytes, g.config().safety_factor, g.env_policy()), (Some(512 * MIB), 1.25, Some(Policy::Warn)));
    }

    #[test]
    fn human_sizes() {
        assert_eq!(human(0), "0 B");
        assert_eq!(human(640 * MIB), "640 MiB");
        assert_eq!(human(3 * GIB + GIB / 2), "3.5 GiB");
    }

    /// A watcher hears of every change of the bytes reserved and of the policy for a call
    /// without an override, once each, and of nothing else; what the books are when it
    /// begins to watch is not news.
    #[test]
    fn a_watcher_is_told_each_change_of_the_books_once() {
        let gov = Governor::new(Arc::new(FixedProbe::machine(64 * GIB, 32 * GIB, 8)), GovernorConfig::default(), None);
        let early = gov.reserve(Kind::Other, "early", 10);
        let told: Arc<Mutex<Vec<Books>>> = Arc::new(Mutex::new(Vec::new()));
        let seen = told.clone();
        gov.watch(1, move |b| {
            seen.lock().unwrap().push(b.clone());
            true
        });
        gov.watch(1, |_| panic!("one watcher per key: the second is not registered"));
        assert!(gov.watched(1) && !gov.watched(2));
        let take = || std::mem::take(&mut *told.lock().unwrap());
        let brief = |b: &Books| (b.reserved_bytes, b.effective_policy, b.effective_scope);
        assert!(take().is_empty(), "what was on the books before is where it starts");
        // one reservation, one word; no sample of the machine is taken to say it
        let a = gov.reserve(Kind::Other, "a", 100);
        let first = take();
        assert_eq!(first.iter().map(brief).collect::<Vec<_>>(), [(110, Policy::Enforce, Scope::Default)]);
        assert_eq!(first[0].available_bytes, None, "telling a watcher never samples the machine");
        // a plan admitted is one change, however many items it has
        let adm = gov.admit(&Plan::new("p").item(Kind::Session, "s", 50).item(Kind::Session, "t", 50).threads(1), &Overrides::none());
        let said = take();
        assert_eq!(said.iter().map(brief).collect::<Vec<_>>(), [(210 + 4 * MIB, Policy::Enforce, Scope::Default)]);
        assert_eq!(said[0].available_bytes, Some(32 * GIB), "the admission sampled it; the word carries that sample");
        // a refusal reserves nothing and says nothing
        assert!(!gov.admit(&Plan::new("too much").item(Kind::Other, "x", 64 * GIB), &Overrides::none()).admitted());
        assert!(take().is_empty());
        // the policy for everybody: said when it changes, not when it is set to what it is
        gov.set_process_policy(Some(Policy::Warn));
        gov.set_process_policy(Some(Policy::Warn));
        assert_eq!(take().iter().map(brief).collect::<Vec<_>>(), [(210 + 4 * MIB, Policy::Warn, Scope::Process)]);
        // a settings layer below the process policy changes nothing that holds; cleared, it shows
        gov.apply_settings(SettingsLayer { policy: Some((Policy::Off, Scope::Profile)), ..Default::default() });
        assert!(take().is_empty());
        gov.set_process_policy(None);
        assert_eq!(take().iter().map(brief).collect::<Vec<_>>(), [(210 + 4 * MIB, Policy::Off, Scope::Profile)]);
        gov.apply_settings(SettingsLayer::default());
        take();
        // a session's own policy is that session's: the books say nothing
        let scope = gov.session("someone");
        scope.set_policy(Some(Policy::Off));
        assert!(take().is_empty());
        // sizes: only a real change; residency moves bytes between two columns, not the sum
        a.set_bytes(100);
        a.mark_resident();
        assert!(take().is_empty());
        a.set_bytes(40);
        assert_eq!(take().iter().map(|b| b.reserved_bytes).collect::<Vec<_>>(), [150 + 4 * MIB]);
        // giving back: one word per entry that leaves the books; a shared entry leaves once
        let (k1, k2) = (gov.reserve_keyed(Kind::Model, "m", 1000, "key"), gov.reserve_keyed(Kind::Model, "m", 1000, "key"));
        assert_eq!(take().len(), 1, "the second holder shares the entry");
        drop(k1);
        assert!(take().is_empty());
        drop(k2);
        drop(a);
        drop(adm);
        drop(early);
        let down: Vec<u64> = take().iter().map(|b| b.reserved_bytes).collect();
        assert_eq!(down.last(), Some(&0));
        assert!(down.windows(2).all(|w| w[0] > w[1]), "{down:?}");
        assert_eq!(gov.books(), Books { reserved_bytes: 0, available_bytes: Some(32 * GIB), effective_policy: Policy::Enforce, effective_scope: Scope::Default });
        // a watcher that says it is gone is not told again
        gov.watch(2, |_| false);
        let _again = gov.reserve(Kind::Other, "again", 1);
        assert!(gov.watched(1) && !gov.watched(2));
        assert_eq!(take().len(), 1);
    }

    #[test]
    fn kv_alloc_positions_and_estimate_session_terminate_without_overflow_on_huge_ctx_cap() {
        let cfg: ModelConfig = serde_json::from_str(
            r#"{"dim":64,"hidden_dim":128,"n_layers":2,"n_heads":4,"n_kv_heads":2,"vocab_size":256,"seq_len":512}"#,
        )
        .expect("parse test model config");

        // Normal doubling behavior preserved.
        assert_eq!(kv_alloc_positions(&cfg, 256), 256);
        assert_eq!(kv_alloc_positions(&cfg, 512), 512);
        assert_eq!(kv_alloc_positions(&cfg, 513), 1024);
        assert_eq!(kv_alloc_positions(&cfg, 1024), 1024);

        // Values just above 2^63 (and u64::MAX / usize::MAX) must terminate immediately
        // instead of overflowing or looping forever in release builds.
        let just_over_half = (usize::MAX / 2) + 2;
        assert_eq!(kv_alloc_positions(&cfg, just_over_half), just_over_half);
        assert_eq!(kv_alloc_positions(&cfg, usize::MAX), usize::MAX);
        if usize::BITS == 64 {
            let over_2_63 = ((1u64 << 63) + 1) as usize;
            assert_eq!(kv_alloc_positions(&cfg, over_2_63), over_2_63);
            let max_u64 = u64::MAX as usize;
            assert_eq!(kv_alloc_positions(&cfg, max_u64), max_u64);
            let est = estimate_session(&cfg, over_2_63);
            assert_eq!(est.ctx_cap, over_2_63);
            assert!(est.total_bytes >= est.kv_bytes);
        }
        let est_max = estimate_session(&cfg, usize::MAX);
        assert_eq!(est_max.ctx_cap, usize::MAX);
        assert!(est_max.total_bytes >= est_max.kv_bytes);
    }
}
