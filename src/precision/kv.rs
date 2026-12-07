//! What the INT8 KV cache costs: the four corners of weights x KV, with CE by context
//! position.
//!
//! KV is its own table because training can run QAT without it (`--no-kv-int8-qat` in
//! `train_lain.py`) while the ablation harness always turns it on. The corners are
//! `QuantMode`'s: FP32, KV-INT8 (FP32 weights, INT8 cache), QAT-W (quantized weights and
//! activations, float cache) and N64-QAT. The cost of the cache is reported twice, on FP32
//! weights and on quantized weights, overall and per position bucket: a target at window
//! offset `j` is predicted from `j + 1` cached positions, so the buckets 0-63, 64-255 and
//! 256+ show whether the rounding error accumulates with context. Sliding-window layers
//! only ever read their last `kv_sliding_window` positions.
//!
//! Only INT8 exists in the engine; other KV precisions need a KV quantizer in `model.rs`.

use super::{notes_markdown, paired, strip_timing, threads_for, Delta, PrecisionProgress, RefCheck, RefNote};
use crate::chat::n64_kv_bytes;
use crate::eval::data::{Dataset, Doc, LongDocs};
use crate::eval::score::{lain_weights, scored_targets, windows_of, Mask};
use crate::eval::stats::{bootstrap_ratio, BootstrapSpec};
use crate::eval::suite;
use crate::eval::utc_now;
use crate::model::{Model, QuantMode, QuantPlan, Session};
use crate::registry::Entry;
use crate::sample::Sampler;
use anyhow::{bail, Result};
use serde::{Deserialize, Serialize};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{mpsc, Arc};
use std::time::Instant;

pub const SCHEMA: &str = "lain-eval/precision-kv/v1";
/// Position buckets: `[0, 64)`, `[64, 256)`, `[256, ..)`.
pub const EDGES: [usize; 2] = [64, 256];
pub const RANGES: [&str; 3] = ["0-63", "64-255", "256+"];
/// The corners in report order.
pub const CORNERS: [QuantMode; 4] = [QuantMode::FP32, QuantMode { weights: false, kv_int8: true }, QuantMode { weights: true, kv_int8: false }, QuantMode::N64];

fn d_one() -> f64 {
    1.0
}
fn d_mask() -> Mask {
    Mask::All
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct KvSpec {
    #[serde(default = "d_mask")]
    pub mask: Mask,
    #[serde(default = "d_one")]
    pub action_weight: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub top_k: Option<usize>,
    #[serde(default)]
    pub threads: usize,
    #[serde(default)]
    pub bootstrap: BootstrapSpec,
}

impl Default for KvSpec {
    fn default() -> Self {
        Self { mask: Mask::All, action_weight: 1.0, top_k: None, threads: 0, bootstrap: BootstrapSpec::default() }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PositionBucket {
    pub range: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ce: Option<f64>,
    pub tokens: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Corner {
    /// `QuantMode::label`.
    pub label: String,
    pub weights: bool,
    pub kv_int8: bool,
    pub ce: f64,
    pub ci95: [f64; 2],
    pub by_position: Vec<PositionBucket>,
    /// What the tests compare with the PyTorch reference for this corner's plan.
    #[serde(default)]
    pub reference: RefCheck,
}

/// `CE(INT8 cache) - CE(float cache)`, paired, with the weights held fixed.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct KvCost {
    /// `all` or a position range.
    pub range: String,
    /// On FP32 weights: KV-INT8 - FP32.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fp32_weights: Option<Delta>,
    /// On quantized weights: N64-QAT - QAT-W.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub qat_weights: Option<Delta>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct KvCell {
    pub model_id: String,
    pub dataset: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub top_k: Option<usize>,
    pub tokens: u64,
    pub docs: usize,
    /// Layers that attend only to their last `window` positions.
    pub sliding_layers: Vec<usize>,
    pub global_layers: Vec<usize>,
    pub window: usize,
    /// N64 INT8 KV bytes with `seq_len` positions cached.
    pub kv_bytes_at_seq_len: u64,
    pub corners: Vec<Corner>,
    /// Overall first, then per position range.
    pub kv_cost: Vec<KvCost>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct KvReport {
    pub schema: String,
    pub tool: String,
    pub generated_utc: String,
    pub spec: KvSpec,
    pub cells: Vec<KvCell>,
    pub method: Vec<String>,
    /// What stands behind the numbers: which were compared with the PyTorch reference in
    /// the tests and which are self-consistency only. Each corner also carries its own
    /// `reference`.
    #[serde(default)]
    pub reference_notes: Vec<RefNote>,
    pub threads: usize,
    pub seconds: f64,
}

/// `reference_notes` of a KV report.
pub fn reference_notes() -> Vec<RefNote> {
    vec![
        RefNote::legend("cells[].corners[].reference", "KV-INT8 is the plan with only kv_int8 on and QAT-W the plan without it."),
        RefNote::new("cells[].corners[].by_position", RefNote::SELF_CONSISTENCY, "The split by window offset is computed here and tested only for consistency (the ranges' targets add up to the cell's, tests/precision.rs kv_table_on_a_tiny_model). The reference logits behind KV-INT8 and QAT-W cover 12 positions, so nothing from offset 64 up was compared for them; FP32 and N64-QAT are compared at later positions on 281-token prompts of the real exports (tests/parity.rs long_prompt_fixtures_real_models)."),
        RefNote::deltas("cells[].kv_cost", "tests/precision.rs kv_table_on_a_tiny_model: each cost is the difference of its two corners"),
        RefNote::new("cells[].kv_bytes_at_seq_len", RefNote::SELF_CONSISTENCY, "chat::n64_kv_bytes: one byte per value and an FP32 scale per head-position, a formula from the cartridge memory design. It is tested against its own arithmetic only (tests/chat.rs n64_kv_ram_estimate) and is not training's estimate, which adds 8 % for scales."),
    ]
}

/// Per document and position range: `(numerator, denominator)` of the masked CE and the
/// number of targets that counted.
#[derive(Debug, Clone, Copy, Default)]
struct DocPos {
    sums: [(f64, f64); 3],
    n: [u64; 3],
}

fn bucket_of(j: usize) -> usize {
    EDGES.iter().filter(|&&e| j >= e).count()
}

fn score_doc_positions(session: &mut Session, sampler: &mut Sampler, doc: &Doc, long: LongDocs, mask: Mask, action_weight: f64, cancel: &AtomicBool) -> Option<DocPos> {
    let cap = session.capacity();
    let toks = &doc.tokens;
    let seen = match long {
        LongDocs::Truncate => &toks[..toks.len().min(cap + 1)],
        LongDocs::Windows => &toks[..],
    };
    let weights = lain_weights(seen, action_weight);
    let mut out = DocPos::default();
    for (start, n) in windows_of(toks.len(), cap, long) {
        session.reset();
        for j in 0..n - 1 {
            if cancel.load(Ordering::Relaxed) {
                return None;
            }
            let i = start + j;
            let nll = sampler.nll(session.step(toks[i]), toks[i + 1]);
            let w = match mask {
                Mask::All => 1.0,
                Mask::LainTurns => weights[i],
            };
            if w > 0.0 {
                let b = bucket_of(j);
                out.sums[b].0 += w * nll;
                out.sums[b].1 += w;
                out.n[b] += 1;
            }
        }
    }
    Some(out)
}

fn ratio(x: impl Iterator<Item = (f64, f64)>) -> Option<f64> {
    let (n, d) = x.fold((0.0, 0.0), |(n, d), v| (n + v.0, d + v.1));
    (d > 0.0).then(|| n / d)
}

/// Runs the KV table for every model over every dataset. `Ok(None)` when cancelled.
pub fn run(models: &[(Entry, Arc<Model>)], datasets: &[Dataset], spec: &KvSpec, cancel: &AtomicBool, progress: &mut dyn FnMut(PrecisionProgress)) -> Result<Option<KvReport>> {
    suite::check(models, datasets)?;
    let t0 = Instant::now();
    for (_, model) in models {
        if let Some(k) = spec.top_k {
            if model.cfg.is_moe() && (k == 0 || k > model.cfg.n_experts) {
                bail!("{}: top_k {k} is outside 1..={}", model.id, model.cfg.n_experts);
            }
        }
    }
    // units: (model, dataset, corner, doc), in report order
    struct Job<'a> {
        model: &'a Arc<Model>,
        dataset: &'a Dataset,
        corner: QuantMode,
        top_k: Option<usize>,
    }
    let mut jobs: Vec<Job> = Vec::new();
    for (_, model) in models {
        for ds in datasets {
            for corner in CORNERS {
                jobs.push(Job { model, dataset: ds, corner, top_k: spec.top_k.filter(|_| model.cfg.is_moe()) });
            }
        }
    }
    let units: Vec<(usize, usize)> = jobs.iter().enumerate().flat_map(|(j, job)| (0..job.dataset.docs.len()).map(move |d| (j, d))).collect();
    let tokens_total: usize = jobs.iter().map(|j| j.dataset.docs.iter().map(|d| scored_targets(d.tokens.len(), j.model.capacity(), j.dataset.long_docs)).sum::<usize>()).sum();
    let n = units.len();
    let mut out: Vec<Vec<Option<DocPos>>> = jobs.iter().map(|j| vec![None; j.dataset.docs.len()]).collect();
    let next = AtomicUsize::new(0);
    let workers = threads_for(spec.threads).clamp(1, n.max(1));
    let (tx, rx) = mpsc::channel::<(usize, Option<DocPos>)>();
    let mut tokens_done = 0usize;
    std::thread::scope(|scope| {
        for _ in 0..workers {
            let tx = tx.clone();
            let (next, units, jobs) = (&next, &units, &jobs);
            scope.spawn(move || {
                let mut current: Option<(usize, Session)> = None;
                let mut sampler = Sampler::default();
                loop {
                    let u = next.fetch_add(1, Ordering::Relaxed);
                    if u >= n || cancel.load(Ordering::Relaxed) {
                        break;
                    }
                    let (j, d) = units[u];
                    let job = &jobs[j];
                    if current.as_ref().map(|c| c.0) != Some(j) {
                        let mut s = Session::with_plan(job.model.clone(), QuantPlan::from(job.corner), job.model.capacity());
                        if let Some(k) = job.top_k {
                            s.set_top_k(k);
                        }
                        current = Some((j, s));
                    }
                    let r = score_doc_positions(&mut current.as_mut().unwrap().1, &mut sampler, &job.dataset.docs[d], job.dataset.long_docs, spec.mask, spec.action_weight, cancel);
                    let stop = r.is_none();
                    if tx.send((u, r)).is_err() || stop {
                        break;
                    }
                }
            });
        }
        drop(tx);
        for (u, r) in rx {
            if let Some(score) = r {
                let (j, d) = units[u];
                let job = &jobs[j];
                tokens_done += scored_targets(job.dataset.docs[d].tokens.len(), job.model.capacity(), job.dataset.long_docs);
                progress(PrecisionProgress { stage: "kv".into(), model_id: job.model.id.clone(), label: job.corner.label().to_string(), tokens_done, tokens_total });
                out[j][d] = Some(score);
            }
        }
    });
    if cancel.load(Ordering::Relaxed) || out.iter().any(|j| j.iter().any(|o| o.is_none())) {
        return Ok(None);
    }
    let out: Vec<Vec<DocPos>> = out.into_iter().map(|j| j.into_iter().map(|o| o.unwrap()).collect()).collect();

    let mut cells = Vec::new();
    for (ci, chunk) in out.chunks(CORNERS.len()).enumerate() {
        let job = &jobs[ci * CORNERS.len()];
        let model = job.model;
        // per corner, per document: the whole-document pair and the per-range pairs
        let whole = |docs: &Vec<DocPos>| -> Vec<(f64, f64)> { docs.iter().map(|d| d.sums.iter().fold((0.0, 0.0), |(n, w), v| (n + v.0, w + v.1))).collect() };
        let range = |docs: &Vec<DocPos>, b: usize| -> Vec<(f64, f64)> { docs.iter().map(|d| d.sums[b]).collect() };
        let mut corners = Vec::new();
        for (k, docs) in chunk.iter().enumerate() {
            let w = whole(docs);
            corners.push(Corner {
                label: CORNERS[k].label().to_string(),
                weights: CORNERS[k].weights,
                kv_int8: CORNERS[k].kv_int8,
                ce: ratio(w.iter().copied()).unwrap_or(f64::NAN),
                ci95: bootstrap_ratio(&w, &spec.bootstrap),
                by_position: (0..3).map(|b| PositionBucket { range: RANGES[b].into(), ce: ratio(docs.iter().map(|d| d.sums[b])), tokens: docs.iter().map(|d| d.n[b]).sum() }).collect(),
                reference: RefCheck::of_plan(model, QuantPlan::from(CORNERS[k]), job.top_k),
            });
        }
        let mut kv_cost = vec![KvCost { range: "all".into(), fp32_weights: paired(&whole(&chunk[0]), &whole(&chunk[1]), &spec.bootstrap), qat_weights: paired(&whole(&chunk[2]), &whole(&chunk[3]), &spec.bootstrap) }];
        for b in 0..3 {
            // documents that never reach this range carry (0, 0) on both sides and drop out
            let has = chunk[0].iter().any(|d| d.sums[b].1 > 0.0);
            kv_cost.push(KvCost { range: RANGES[b].into(), fp32_weights: has.then(|| paired(&range(&chunk[0], b), &range(&chunk[1], b), &spec.bootstrap)).flatten(), qat_weights: has.then(|| paired(&range(&chunk[2], b), &range(&chunk[3], b), &spec.bootstrap)).flatten() });
        }
        let cfg = &model.cfg;
        let (sliding, global): (Vec<usize>, Vec<usize>) = (0..cfg.n_layers).partition(|&l| cfg.layer_window(l) != 0);
        cells.push(KvCell {
            model_id: model.id.clone(),
            dataset: job.dataset.name.clone(),
            top_k: cfg.is_moe().then(|| job.top_k.unwrap_or(model.native_top_k())),
            tokens: chunk[0].iter().map(|d| d.n.iter().sum::<u64>()).sum(),
            docs: chunk[0].len(),
            sliding_layers: sliding,
            global_layers: global,
            window: cfg.kv_sliding_window.max(0) as usize,
            kv_bytes_at_seq_len: n64_kv_bytes(cfg, cfg.seq_len) as u64,
            corners,
            kv_cost,
        });
    }
    Ok(Some(KvReport {
        schema: SCHEMA.into(),
        tool: format!("lain-eval-tui {}", env!("CARGO_PKG_VERSION")),
        generated_utc: utc_now().0,
        spec: spec.clone(),
        cells,
        method: vec![
            "Corners: FP32, KV-INT8 (FP32 weights, INT8 cache), QAT-W (quantized weights and activations, float cache), N64-QAT. kv_cost = CE(INT8 cache) - CE(float cache) with the weights held fixed, paired over documents, signed.".into(),
            "by_position: a target at window offset j is predicted from j + 1 cached positions; ranges 0-63, 64-255, 256+. Documents shorter than a range do not contribute to it.".into(),
            "INT8 KV is one scale per head-position on K and V after RoPE (fake_quant_kv_int8_ste). Sliding layers read only their last `window` positions; global layers read all of them. kv_bytes_at_seq_len is the N64 cache with seq_len positions.".into(),
            "Only INT8 is available: other KV precisions need a KV quantizer in the engine.".into(),
        ],
        reference_notes: reference_notes(),
        threads: threads_for(spec.threads),
        seconds: t0.elapsed().as_secs_f64(),
    }))
}

impl KvReport {
    pub fn to_json(&self) -> String {
        serde_json::to_string_pretty(self).unwrap_or_else(|_| "{}".into())
    }

    pub fn without_timing(&self) -> serde_json::Value {
        strip_timing(serde_json::to_value(self).unwrap_or_default())
    }

    pub fn to_markdown(&self) -> String {
        let d = |x: &Option<Delta>| match x {
            Some(d) => format!("{:+.4} [{:+.4}, {:+.4}]", d.nats, d.ci95[0], d.ci95[1]),
            None => "—".into(),
        };
        let mut s = String::from("## INT8 KV cache\n\n");
        for c in &self.cells {
            s.push_str(&format!("### {} on `{}`\n\nsliding layers {:?} (window {}), global layers {:?}; N64 KV at seq_len {} bytes\n\n| Corner | CE | 0-63 | 64-255 | 256+ |\n|---|---:|---:|---:|---:|\n", c.model_id, c.dataset, c.sliding_layers, c.window, c.global_layers, c.kv_bytes_at_seq_len));
            for k in &c.corners {
                s.push_str(&format!("| {} | {:.4} | {} | {} | {} |\n", k.label, k.ce, super::fnum(k.by_position[0].ce, 4), super::fnum(k.by_position[1].ce, 4), super::fnum(k.by_position[2].ce, 4)));
            }
            s.push_str("\n| KV cost (nats) | on FP32 weights | on quantized weights |\n|---|---|---|\n");
            for k in &c.kv_cost {
                s.push_str(&format!("| {} | {} | {} |\n", k.range, d(&k.fp32_weights), d(&k.qat_weights)));
            }
            s.push('\n');
        }
        for m in &self.method {
            s.push_str(&format!("- {m}\n"));
        }
        s.push_str(&notes_markdown(&self.reference_notes));
        s
    }
}
