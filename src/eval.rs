//! Eval suite: exact teacher-forced cross-entropy / perplexity over `eval_prompts.json`
//! and custom `.txt` / `.jsonl` files, ReLU^2 active-neuron sparsity, MoE expert load, and
//! a Markdown + JSON comparison report.
//!
//! Scoring rule. Each prompt is encoded with a leading `<|bos|>`. A prompt longer than the
//! model's context (`seq_len`) is cut into consecutive `seq_len`-token windows, each scored
//! from an empty KV cache; the first token of a window is context only. CE is the mean
//! negative log-likelihood (nats) of every other token given the tokens before it in its
//! window, computed in f64 from the f32 logits; PPL = exp(CE). The model total is
//! token-weighted across prompts.
//!
//! The items in this file are the v1 suite (a handful of prompts, one thread). Suite v2
//! lives in the submodules: `data` (JSONL `messages`, token shards, pre-tokenised
//! documents), `score` (Lain-turn mask, buckets), `stats` (bootstrap intervals), `suite`
//! (models x variants x datasets on several threads, QAT delta, paired model deltas) and
//! `compare` (run-to-run regression verdict).

pub mod bundle;
pub mod compare;
pub mod data;
pub mod merge;
pub mod prefix_splice;
pub mod provenance;
pub mod score;
pub mod stats;
pub mod suite;

use crate::model::{Model, QuantMode, Session, Stats};
use crate::registry::Entry;
use crate::sample::Sampler;
use crate::tok::Tokenizer;
use anyhow::{anyhow, bail, Context, Result};
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::{Instant, SystemTime, UNIX_EPOCH};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EvalPrompt {
    pub id: String,
    #[serde(default)]
    pub category: String,
    #[serde(default)]
    pub mode: String,
    pub text: String,
    #[serde(default)]
    pub source: String,
}

#[derive(Deserialize)]
struct PromptFile {
    prompts: Vec<EvalPrompt>,
}

/// `<root>/eval_prompts.json`.
pub fn load_builtin(root: &Path) -> Result<Vec<EvalPrompt>> {
    let p = root.join("eval_prompts.json");
    let f: PromptFile = serde_json::from_str(&std::fs::read_to_string(&p).with_context(|| format!("reading {}", p.display()))?)
        .with_context(|| format!("parsing {}", p.display()))?;
    Ok(f.prompts.into_iter().map(|mut x| {
        x.source = "eval_prompts.json".into();
        x
    }).collect())
}

/// A custom eval file: `.txt` is one document; `.jsonl` is one prompt per line, either a
/// JSON string or an object with `text` (or `prompt`) and optional `id` / `category` /
/// `mode`; `.json` uses the `eval_prompts.json` layout.
pub fn load_custom(path: &Path) -> Result<Vec<EvalPrompt>> {
    let name = path.file_name().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default();
    let stem = path.file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_else(|| "custom".into());
    let raw = std::fs::read_to_string(path).with_context(|| format!("reading {}", path.display()))?;
    let ext = path.extension().map(|e| e.to_string_lossy().to_lowercase()).unwrap_or_default();
    let mut out = Vec::new();
    match ext.as_str() {
        "jsonl" => {
            for (i, line) in raw.lines().enumerate() {
                if line.trim().is_empty() {
                    continue;
                }
                let v: serde_json::Value = serde_json::from_str(line).with_context(|| format!("{name}:{}: not JSON", i + 1))?;
                let get = |k: &str| v.get(k).and_then(|x| x.as_str()).map(str::to_string);
                let text = match &v {
                    serde_json::Value::String(s) => s.clone(),
                    _ => get("text").or_else(|| get("prompt")).ok_or_else(|| anyhow!("{name}:{}: no \"text\" field", i + 1))?,
                };
                out.push(EvalPrompt {
                    id: get("id").unwrap_or_else(|| format!("{stem}:{}", i + 1)),
                    category: get("category").unwrap_or_else(|| "Custom".into()),
                    mode: get("mode").unwrap_or_else(|| "complete".into()),
                    text,
                    source: name.clone(),
                });
            }
        }
        "json" => {
            let f: PromptFile = serde_json::from_str(&raw).with_context(|| format!("parsing {name}"))?;
            out.extend(f.prompts.into_iter().map(|mut x| {
                x.source = name.clone();
                x
            }));
        }
        "txt" | "md" | "" => out.push(EvalPrompt { id: stem, category: "Custom".into(), mode: "complete".into(), text: raw, source: name.clone() }),
        other => bail!("{name}: unsupported eval file type .{other} (use .txt, .jsonl or .json)"),
    }
    out.retain(|p| !p.text.is_empty());
    if out.is_empty() {
        bail!("{name}: no prompts");
    }
    Ok(out)
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Variant {
    pub quant: QuantMode,
    pub top_k: Option<usize>,
}

impl Variant {
    pub fn label(&self) -> String {
        match self.top_k {
            Some(k) => format!("{} k={k}", self.quant.label()),
            None => self.quant.label().to_string(),
        }
    }
}

/// Valid default precision variants for a model based on its detected architecture/QAT capabilities.
///
/// Full-precision models (`!is_qat_trained`) evaluate in both FP32 and N64 (PTQ); QAT-trained
/// quantized checkpoints (including scale-free ternary) evaluate natively in N64-QAT only so
/// bogus unquantized STE shadow-weight comparisons are never generated automatically. For MoE
/// models with at least four experts, N64 at k=2 and k=4 (whichever is not native) are included.
pub fn default_variants(model: &Model) -> Vec<Variant> {
    let caps = model.cfg.precision_capabilities(None);
    let mut v = Vec::new();
    if caps.supports_fp32 {
        v.push(Variant { quant: QuantMode::FP32, top_k: None });
    }
    if caps.supports_n64 {
        v.push(Variant { quant: QuantMode::N64, top_k: None });
    }
    if v.is_empty() {
        v.push(Variant { quant: QuantMode::N64, top_k: None });
    }
    if model.cfg.is_moe() && model.cfg.n_experts >= 4 {
        let base_q = if caps.supports_n64 { QuantMode::N64 } else { QuantMode::FP32 };
        for k in [2usize, 4] {
            if k != model.native_top_k() {
                v.push(Variant { quant: base_q, top_k: Some(k) });
            }
        }
    }
    v
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PromptScore {
    pub id: String,
    pub tokens_scored: usize,
    pub windows: usize,
    pub ce: f64,
    pub ppl: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VariantResult {
    pub model_id: String,
    pub display_name: String,
    pub family: String,
    pub variant: String,
    pub quant: String,
    /// MoE experts active per token in this run (`null` for dense models).
    pub top_k: Option<usize>,
    pub n64_tps: Option<f64>,
    pub rdram_mb: Option<f64>,
    pub val_ce: Option<f64>,
    pub params: u64,
    pub tokens_scored: usize,
    pub ce: f64,
    pub ppl: f64,
    /// Percent of ternary / main ReLU^2 hidden units with activation > 0, averaged over
    /// every scored token and layer (Q4 anchor and MoE shared expert excluded; for a MoE,
    /// over the hidden units of the experts the router selected).
    pub relu2_active_pct: Option<f64>,
    pub relu2_active_pct_by_layer: Vec<Option<f64>>,
    /// Block-sparse models: percent of blocks left active after the top-K cap.
    pub block_active_pct: Option<f64>,
    /// MoE: selections per expert, summed over layers.
    pub expert_load: Option<Vec<u64>>,
    pub expert_load_by_layer: Option<Vec<Vec<u64>>>,
    /// MoE: smallest / largest per-layer share of selections any expert received.
    pub expert_share_min: Option<f64>,
    pub expert_share_max: Option<f64>,
    pub mac_tps: f64,
    pub seconds: f64,
    pub prompts: Vec<PromptScore>,
}

/// Scores one model variant over the prompts. Returns `None` when cancelled.
pub fn eval_variant(model: &Arc<Model>, entry: Option<&Entry>, tok: &Tokenizer, prompts: &[EvalPrompt], variant: Variant, cancel: &AtomicBool, mut progress: impl FnMut(usize)) -> Option<VariantResult> {
    let mut s = Session::new(model.clone(), variant.quant);
    if let Some(k) = variant.top_k {
        s.set_top_k(k);
    }
    let cap = model.capacity();
    let mut sampler = Sampler::default();
    let mut stats = Stats::default();
    let mut scores = Vec::with_capacity(prompts.len());
    let (mut total_nll, mut total_n, mut steps) = (0f64, 0usize, 0usize);
    let t0 = Instant::now();
    for p in prompts {
        let ids = tok.encode(&p.text, true, false);
        let (mut nll, mut n, mut windows) = (0f64, 0usize, 0usize);
        for win in ids.chunks(cap) {
            if win.len() < 2 {
                continue;
            }
            windows += 1;
            s.reset();
            for t in 0..win.len() - 1 {
                if cancel.load(Ordering::Relaxed) {
                    return None;
                }
                let logits = s.step(win[t]);
                nll += sampler.nll(logits, win[t + 1]);
                n += 1;
                steps += 1;
                if steps % 16 == 0 {
                    progress(steps);
                }
            }
            stats.merge(&s.stats);
        }
        let ce = if n > 0 { nll / n as f64 } else { f64::NAN };
        scores.push(PromptScore { id: p.id.clone(), tokens_scored: n, windows, ce, ppl: ce.exp() });
        total_nll += nll;
        total_n += n;
    }
    progress(steps);
    let seconds = t0.elapsed().as_secs_f64();
    let ce = if total_n > 0 { total_nll / total_n as f64 } else { f64::NAN };
    let moe = model.cfg.is_moe();
    let (mut share_min, mut share_max) = (None, None);
    if moe {
        let (mut lo, mut hi) = (f64::INFINITY, 0f64);
        for layer in &stats.expert_counts {
            let tot: u64 = layer.iter().sum();
            if tot == 0 {
                continue;
            }
            for &c in layer {
                let sh = c as f64 / tot as f64;
                lo = lo.min(sh);
                hi = hi.max(sh);
            }
        }
        if lo.is_finite() {
            share_min = Some(lo);
            share_max = Some(hi);
        }
    }
    Some(VariantResult {
        model_id: model.id.clone(),
        display_name: entry.map(|e| e.display_name.clone()).unwrap_or_else(|| model.id.clone()),
        family: entry.map(|e| e.family.clone()).unwrap_or_default(),
        variant: variant.label(),
        quant: variant.quant.label().to_string(),
        top_k: moe.then(|| s.top_k()),
        n64_tps: entry.and_then(|e| e.n64_tps),
        rdram_mb: entry.and_then(|e| e.rdram_mb),
        val_ce: entry.and_then(|e| e.val_ce),
        params: model.n_params,
        tokens_scored: total_n,
        ce,
        ppl: ce.exp(),
        relu2_active_pct: stats.relu_active_frac().map(|f| f * 100.0),
        relu2_active_pct_by_layer: (0..model.cfg.n_layers).map(|i| stats.relu_active_frac_layer(i).map(|f| f * 100.0)).collect(),
        block_active_pct: stats.block_active_frac().map(|f| f * 100.0),
        expert_load: stats.expert_load(),
        expert_load_by_layer: moe.then(|| stats.expert_counts.clone()),
        expert_share_min: share_min,
        expert_share_max: share_max,
        mac_tps: if seconds > 0.0 { steps as f64 / seconds } else { 0.0 },
        seconds,
        prompts: scores,
    })
}

#[derive(Debug, Clone, Serialize)]
pub struct PromptInfo {
    pub id: String,
    pub category: String,
    pub mode: String,
    pub source: String,
    pub tokens: usize,
}

#[derive(Debug, Clone, Serialize)]
pub struct Report {
    pub generated_utc: String,
    pub tool: String,
    pub prompts: Vec<PromptInfo>,
    pub results: Vec<VariantResult>,
    pub method: Vec<String>,
}

pub fn utc_now() -> (String, String) {
    let secs = SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0) as i64;
    let (days, rem) = (secs.div_euclid(86400), secs.rem_euclid(86400));
    // civil-from-days (Howard Hinnant)
    let z = days + 719468;
    let era = z.div_euclid(146097);
    let doe = z.rem_euclid(146097);
    let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let y = yoe + era * 400 + if m <= 2 { 1 } else { 0 };
    let (hh, mm, ss) = (rem / 3600, rem % 3600 / 60, rem % 60);
    (format!("{y:04}-{m:02}-{d:02}T{hh:02}:{mm:02}:{ss:02}Z"), format!("{y:04}{m:02}{d:02}-{hh:02}{mm:02}{ss:02}"))
}

impl Report {
    pub fn new(tok: &Tokenizer, prompts: &[EvalPrompt], results: Vec<VariantResult>) -> Self {
        Self {
            generated_utc: utc_now().0,
            tool: format!("tachibana {}", env!("CARGO_PKG_VERSION")),
            prompts: prompts
                .iter()
                .map(|p| PromptInfo { id: p.id.clone(), category: p.category.clone(), mode: p.mode.clone(), source: p.source.clone(), tokens: tok.encode(&p.text, true, false).len() })
                .collect(),
            results,
            method: vec![
                "CE: mean negative log-likelihood in nats of each token given the tokens before it (teacher-forced, leading <|bos|>), f64 over f32 logits; PPL = exp(CE); model totals are token-weighted over prompts.".into(),
                "Prompts longer than the model context are cut into consecutive seq_len-token windows, each scored from an empty KV cache; the first token of a window is context only.".into(),
                "ReLU² active %: share of ternary / main hidden units with activation > 0 over every scored token and layer; the Q4 anchor spine and the MoE shared expert are excluded, and for a MoE only the experts the router selected count.".into(),
                "Expert load: how often the router selected each expert, summed over layers and scored tokens; share min / max are the extremes over layers.".into(),
                "N64-QAT: fake-quantized weights (and BF8 activations where the model trains with them) plus INT8 KV cache, as reference/lain_model.py set_qat(q4=True, kv_int8=True). N64 tok/s and RDRAM are the model's own metadata, not measured here.".into(),
                "Mac tok/s is the teacher-forced scoring rate on this machine (forward step plus log-softmax), single-threaded.".into(),
            ],
        }
    }

    pub fn to_json(&self) -> String {
        serde_json::to_string_pretty(self).unwrap_or_else(|_| "{}".into())
    }

    pub fn to_markdown(&self) -> String {
        let f = |x: Option<f64>, d: usize| x.map(|v| format!("{v:.d$}")).unwrap_or_else(|| "—".into());
        let mut s = String::new();
        s.push_str("# Lain64 eval report\n\n");
        s.push_str(&format!("Generated {} by {}. {} prompts, {} model variants.\n\n", self.generated_utc, self.tool, self.prompts.len(), self.results.len()));
        s.push_str("## Summary\n\n");
        s.push_str("| Model | Variant | CE (nats) | PPL | ReLU² active % | N64 tok/s | RDRAM MB | Train val CE | Mac tok/s |\n");
        s.push_str("|---|---|---:|---:|---:|---:|---:|---:|---:|\n");
        for r in &self.results {
            s.push_str(&format!(
                "| {} | {} | {:.4} | {:.2} | {} | {} | {} | {} | {:.0} |\n",
                r.model_id,
                r.variant,
                r.ce,
                r.ppl,
                f(r.relu2_active_pct, 2),
                f(r.n64_tps, 1),
                f(r.rdram_mb, 2),
                f(r.val_ce, 4),
                r.mac_tps
            ));
        }
        s.push_str("\n## Cross-entropy by prompt (nats)\n\n| Model | Variant |");
        for p in &self.prompts {
            s.push_str(&format!(" {} |", p.id));
        }
        s.push_str("\n|---|---|");
        for _ in &self.prompts {
            s.push_str("---:|");
        }
        s.push('\n');
        for r in &self.results {
            s.push_str(&format!("| {} | {} |", r.model_id, r.variant));
            for p in &r.prompts {
                s.push_str(&format!(" {:.4} |", p.ce));
            }
            s.push('\n');
        }
        s.push_str("\n## Prompts\n\n| ID | Category | Mode | Source | Tokens |\n|---|---|---|---|---:|\n");
        for p in &self.prompts {
            s.push_str(&format!("| {} | {} | {} | {} | {} |\n", p.id, p.category, p.mode, p.source, p.tokens));
        }
        if self.results.iter().any(|r| r.relu2_active_pct.is_some()) {
            s.push_str("\n## ReLU² active neurons by layer (%)\n\n");
            let n = self.results.iter().map(|r| r.relu2_active_pct_by_layer.len()).max().unwrap_or(0);
            s.push_str("| Model | Variant |");
            for i in 0..n {
                s.push_str(&format!(" L{i} |"));
            }
            s.push_str("\n|---|---|");
            for _ in 0..n {
                s.push_str("---:|");
            }
            s.push('\n');
            for r in self.results.iter().filter(|r| r.relu2_active_pct.is_some()) {
                s.push_str(&format!("| {} | {} |", r.model_id, r.variant));
                for i in 0..n {
                    s.push_str(&format!(" {} |", f(r.relu2_active_pct_by_layer.get(i).copied().flatten(), 1)));
                }
                s.push('\n');
            }
        }
        if self.results.iter().any(|r| r.block_active_pct.is_some()) {
            s.push_str("\n## Block-sparse active blocks\n\n| Model | Variant | Active blocks % |\n|---|---|---:|\n");
            for r in self.results.iter().filter(|r| r.block_active_pct.is_some()) {
                s.push_str(&format!("| {} | {} | {} |\n", r.model_id, r.variant, f(r.block_active_pct, 2)));
            }
        }
        for r in self.results.iter().filter(|r| r.expert_load.is_some()) {
            let load = r.expert_load.as_ref().unwrap();
            let total: u64 = load.iter().sum();
            let max = load.iter().copied().max().unwrap_or(1).max(1);
            s.push_str(&format!("\n## MoE expert load: {} ({})\n\n", r.model_id, r.variant));
            s.push_str(&format!(
                "top-k {} · {} selections · per-layer share min {} % / max {} % (uniform would be {:.1} %)\n\n```\n",
                r.top_k.unwrap_or(0),
                total,
                f(r.expert_share_min.map(|x| x * 100.0), 1),
                f(r.expert_share_max.map(|x| x * 100.0), 1),
                100.0 / load.len() as f64
            ));
            for (e, &c) in load.iter().enumerate() {
                let bar = "█".repeat(((c as f64 / max as f64) * 40.0).round() as usize);
                s.push_str(&format!("expert {e:>2} {bar:<40} {:>5.1} %  ({c})\n", 100.0 * c as f64 / total.max(1) as f64));
            }
            s.push_str("```\n");
        }
        s.push_str("\n## Method\n\n");
        for m in &self.method {
            s.push_str(&format!("- {m}\n"));
        }
        s
    }

    /// Writes `eval-<stamp>.md` and `.json` into `dir`.
    pub fn write(&self, dir: &Path) -> Result<(PathBuf, PathBuf)> {
        std::fs::create_dir_all(dir).with_context(|| format!("creating {}", dir.display()))?;
        let stamp = utc_now().1;
        let md = dir.join(format!("eval-{stamp}.md"));
        let json = dir.join(format!("eval-{stamp}.json"));
        std::fs::write(&md, self.to_markdown()).with_context(|| format!("writing {}", md.display()))?;
        std::fs::write(&json, self.to_json()).with_context(|| format!("writing {}", json.display()))?;
        Ok((md, json))
    }
}

/// Tokens a full run will step, for progress reporting.
pub fn planned_steps(tok: &Tokenizer, prompts: &[EvalPrompt], cap: usize) -> usize {
    prompts.iter().map(|p| tok.encode(&p.text, true, false).chunks(cap).map(|w| w.len().saturating_sub(1)).sum::<usize>()).sum()
}
