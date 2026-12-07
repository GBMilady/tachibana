//! Activation capture: documents x sites x a position rule, streamed to an on-disk store.
//!
//! Workers each own a `Session`; the calling thread is the only writer and takes documents
//! strictly in order, so the store (rows, index and statistics, whose float sums depend on
//! order) is byte-identical for 1 thread and N.

use super::{mix_key, resolve, site_dim, site_name, token_class, write_atomic, ByteEstimate, ClassStats, Doc, Histogram, IndexRow, SiteMeta, SiteStats, StoreMeta, STORE_SCHEMA, TOKEN_CLASSES};
use crate::model::{AnySite, Model, Probe, QuantPlan, Session};
use crate::trace::site::capture_probe;
use anyhow::{bail, Context, Result};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{mpsc, Arc, Condvar, Mutex};
use std::time::Instant;

pub const CAPTURE_SCHEMA: &str = "lain-eval/latent-capture/v1";

/// Which positions of each document become rows.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PositionRule {
    /// Every token.
    All,
    /// The last token of each document.
    Last,
    /// Every `n`-th token: positions `n - 1, 2n - 1, …`.
    Stride { n: usize },
    /// A uniform sample of `rows` positions over the whole corpus, chosen by seeded key
    /// before anything runs, so it does not depend on threads or timing.
    Reservoir { rows: usize },
}

/// What to do with a document longer than the context cap.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LongDocs {
    /// Consecutive windows of the cap, each from an empty KV cache (the eval suite's rule).
    #[default]
    Windows,
    /// Keep the first `cap` tokens.
    Truncate,
}

fn d_true() -> bool {
    true
}
fn d_cov_max() -> usize {
    2048
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CaptureSpec {
    /// Site names (`embed`, `resid_post.3`, `ffn_hidden.0`, `final_norm`, `head_out.2.1`,
    /// `expert_gates.0`, …): any site `site_dim` gives a width for.
    pub sites: Vec<String>,
    pub positions: PositionRule,
    /// Seed of the reservoir.
    #[serde(default)]
    pub seed: u64,
    /// Quantization plan (default FP32, the only exact one).
    #[serde(default = "fp32_plan")]
    pub quant: QuantPlan,
    /// MoE top-k override.
    #[serde(default)]
    pub top_k: Option<usize>,
    /// Context cap; `None` is the model's trained `seq_len`.
    #[serde(default)]
    pub ctx_cap: Option<usize>,
    #[serde(default)]
    pub long_docs: LongDocs,
    /// Worker threads; 0 = one per available core.
    #[serde(default)]
    pub threads: usize,
    /// Accumulate the `d x d` covariance of each site.
    #[serde(default = "d_true")]
    pub covariance: bool,
    /// Sites wider than this get no covariance (`logits` at 16k would need 2 GiB).
    #[serde(default = "d_cov_max")]
    pub covariance_max_dim: usize,
}

fn fp32_plan() -> QuantPlan {
    QuantPlan::FP32
}

impl CaptureSpec {
    pub fn new(sites: &[&str], positions: PositionRule) -> Self {
        Self { sites: sites.iter().map(|s| s.to_string()).collect(), positions, seed: 0, quant: QuantPlan::FP32, top_k: None, ctx_cap: None, long_docs: LongDocs::Windows, threads: 0, covariance: true, covariance_max_dim: d_cov_max() }
    }

    fn cap(&self, model: &Model) -> usize {
        self.ctx_cap.unwrap_or(model.capacity()).max(1)
    }

    fn workers(&self, docs: usize) -> usize {
        let t = if self.threads > 0 { self.threads } else { std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1) };
        t.clamp(1, docs.max(1))
    }

    fn resolved_sites(&self, model: &Model) -> Result<Vec<(AnySite, usize)>> {
        if self.sites.is_empty() {
            bail!("no sites to capture");
        }
        let mut out: Vec<(AnySite, usize)> = Vec::new();
        for name in &self.sites {
            let site = resolve(name)?;
            if out.iter().any(|(s, _)| *s == site) {
                bail!("site {name:?} is listed twice");
            }
            out.push((site, site_dim(model, site)?));
        }
        Ok(out)
    }

    /// The positions of each document that become rows, ascending.
    pub fn select(&self, model: &Model, docs: &[Doc]) -> Result<Vec<Vec<usize>>> {
        let cap = self.cap(model);
        let usable = |d: &Doc| match self.long_docs {
            LongDocs::Windows => d.tokens.len(),
            LongDocs::Truncate => d.tokens.len().min(cap),
        };
        Ok(match self.positions {
            PositionRule::All => docs.iter().map(|d| (0..usable(d)).collect()).collect(),
            PositionRule::Last => docs.iter().map(|d| usable(d).checked_sub(1).into_iter().collect()).collect(),
            PositionRule::Stride { n } => {
                if n == 0 {
                    bail!("stride must be at least 1");
                }
                docs.iter().map(|d| (0..usable(d)).filter(|p| (p + 1) % n == 0).collect()).collect()
            }
            PositionRule::Reservoir { rows } => {
                let mut keyed: Vec<(u64, u32, u32)> = Vec::new();
                for (i, d) in docs.iter().enumerate() {
                    for p in 0..usable(d) {
                        keyed.push((mix_key(self.seed, i as u64, p as u64), i as u32, p as u32));
                    }
                }
                if rows < keyed.len() {
                    keyed.select_nth_unstable(rows);
                    keyed.truncate(rows);
                }
                let mut out = vec![Vec::new(); docs.len()];
                for (_, i, p) in keyed {
                    out[i as usize].push(p as usize);
                }
                for v in &mut out {
                    v.sort_unstable();
                }
                out
            }
        })
    }

    /// Disk and RAM the run needs, before anything is loaded or written.
    pub fn estimate_bytes(&self, model: &Model, docs: &[Doc]) -> Result<ByteEstimate> {
        let sites = self.resolved_sites(model)?;
        let sel = self.select(model, docs)?;
        let rows: u64 = sel.iter().map(|v| v.len() as u64).sum();
        let row_bytes: u64 = sites.iter().map(|(_, d)| *d as u64 * 4).sum();
        let cov: u64 = sites.iter().filter(|(_, d)| self.wants_cov(*d)).map(|(_, d)| (*d * *d * 8) as u64).sum();
        let stats: u64 = sites.iter().map(|(_, d)| (*d as u64) * 24 * (2 + TOKEN_CLASSES.len() as u64) + 4096).sum();
        let index = rows * 56 + docs.iter().map(|d| d.id.len() as u64 + 4).sum::<u64>();
        let workers = self.workers(docs.len()) as u64;
        let max_doc_rows = sel.iter().map(|v| v.len() as u64).max().unwrap_or(0);
        let buffered = (WINDOW_PER_WORKER as u64 * workers + workers) * max_doc_rows * row_bytes;
        let sessions = workers * Session::estimate_bytes(&model.cfg, self.cap(model)) as u64;
        Ok(ByteEstimate { rows, disk_bytes: rows * row_bytes + cov + stats + index + 4096, ram_bytes: sessions + buffered + cov + (1 << 20) * sites.len() as u64 })
    }

    fn wants_cov(&self, dim: usize) -> bool {
        self.covariance && dim <= self.covariance_max_dim
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct CaptureProgress {
    pub docs_done: usize,
    pub docs_total: usize,
    pub rows: usize,
    pub rows_total: usize,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CaptureSite {
    pub site: String,
    pub dim: usize,
    pub rows: usize,
    pub file: String,
    pub bytes: u64,
    pub covariance: bool,
    pub norm_mean: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CaptureReport {
    pub schema: String,
    pub tool: String,
    pub model_id: String,
    pub model_sha256: Option<String>,
    pub quant: String,
    pub exact: bool,
    pub out_dir: String,
    pub sites: Vec<CaptureSite>,
    pub rows: usize,
    pub docs: usize,
    /// Tokens stepped through the model (more than `rows` unless every position is kept).
    pub tokens_stepped: usize,
    pub threads: usize,
    pub seconds: f64,
    pub estimate: ByteEstimate,
}

/// Documents a worker may run ahead of the writer, per worker.
const WINDOW_PER_WORKER: usize = 4;

struct DocRows {
    doc: usize,
    /// `(pos, token)` of each row.
    rows: Vec<(u32, u32)>,
    /// One buffer per site, rows concatenated.
    data: Vec<Vec<f32>>,
    stepped: usize,
}

/// Streaming statistics of one site, fed in row order.
struct Acc {
    dim: usize,
    n: u64,
    sum: Vec<f64>,
    sumsq: Vec<f64>,
    /// Upper triangle of the sum of outer products, when wanted.
    outer: Option<Vec<f64>>,
    norm_sum: f64,
    norm_min: f64,
    norm_max: f64,
    hist: Histogram,
    class_n: Vec<u64>,
    class_sum: Vec<Vec<f64>>,
    class_norm: Vec<f64>,
    row64: Vec<f64>,
}

/// Half-octave bins from 2^-10 to 2^20.
fn norm_edges() -> Histogram {
    let edges: Vec<f64> = (-20..=40).map(|k| 2f64.powf(k as f64 / 2.0)).collect();
    let n = edges.len() - 1;
    Histogram { edges, counts: vec![0; n] }
}

impl Acc {
    fn new(dim: usize, cov: bool) -> Self {
        Self {
            dim,
            n: 0,
            sum: vec![0.0; dim],
            sumsq: vec![0.0; dim],
            outer: cov.then(|| vec![0.0; dim * dim]),
            norm_sum: 0.0,
            norm_min: f64::INFINITY,
            norm_max: 0.0,
            hist: norm_edges(),
            class_n: vec![0; TOKEN_CLASSES.len()],
            class_sum: vec![vec![0.0; dim]; TOKEN_CLASSES.len()],
            class_norm: vec![0.0; TOKEN_CLASSES.len()],
            row64: vec![0.0; dim],
        }
    }

    fn add(&mut self, row: &[f32], token: u32) {
        let d = self.dim;
        let mut nn = 0f64;
        for (i, &v) in row.iter().enumerate() {
            let v = v as f64;
            self.row64[i] = v;
            self.sum[i] += v;
            self.sumsq[i] += v * v;
            nn += v * v;
        }
        if let Some(o) = &mut self.outer {
            for i in 0..d {
                let vi = self.row64[i];
                if vi == 0.0 {
                    continue;
                }
                let dst = &mut o[i * d + i..(i + 1) * d];
                for (x, &vj) in dst.iter_mut().zip(&self.row64[i..]) {
                    *x += vi * vj;
                }
            }
        }
        let norm = nn.sqrt();
        self.n += 1;
        self.norm_sum += norm;
        self.norm_min = self.norm_min.min(norm);
        self.norm_max = self.norm_max.max(norm);
        self.hist.add(norm);
        let c = token_class(token);
        self.class_n[c] += 1;
        self.class_norm[c] += norm;
        for (s, &v) in self.class_sum[c].iter_mut().zip(&self.row64) {
            *s += v;
        }
    }

    fn mean(&self) -> Vec<f64> {
        let n = self.n.max(1) as f64;
        self.sum.iter().map(|s| s / n).collect()
    }

    /// Sample variance per dimension (n - 1; zero with fewer than two rows).
    fn variance(&self) -> Vec<f64> {
        if self.n < 2 {
            return vec![0.0; self.dim];
        }
        let n = self.n as f64;
        self.sum.iter().zip(&self.sumsq).map(|(s, q)| ((q - s * s / n) / (n - 1.0)).max(0.0)).collect()
    }

    /// The `d x d` sample covariance (n - 1), row-major, symmetric.
    fn covariance(&self) -> Option<Vec<f64>> {
        let o = self.outer.as_ref()?;
        let d = self.dim;
        let n = self.n as f64;
        let denom = if self.n > 1 { n - 1.0 } else { 1.0 };
        let mut c = vec![0f64; d * d];
        for i in 0..d {
            for j in i..d {
                let v = (o[i * d + j] - self.sum[i] * self.sum[j] / n.max(1.0)) / denom;
                c[i * d + j] = v;
                c[j * d + i] = v;
            }
        }
        Some(c)
    }

    fn stats(&self, site: &str) -> SiteStats {
        SiteStats {
            site: site.to_string(),
            dim: self.dim,
            rows: self.n as usize,
            mean: self.mean(),
            variance: self.variance(),
            norm_mean: if self.n > 0 { self.norm_sum / self.n as f64 } else { 0.0 },
            norm_min: if self.n > 0 { self.norm_min } else { 0.0 },
            norm_max: self.norm_max,
            norm_hist: self.hist.clone(),
            classes: TOKEN_CLASSES
                .iter()
                .enumerate()
                .map(|(c, name)| {
                    let n = self.class_n[c];
                    ClassStats { class: name.to_string(), rows: n as usize, norm_mean: if n > 0 { self.class_norm[c] / n as f64 } else { 0.0 }, mean: if n > 0 { self.class_sum[c].iter().map(|s| s / n as f64).collect() } else { Vec::new() } }
                })
                .collect(),
        }
    }
}

/// Runs one document on a worker's session and returns its selected rows.
fn run_doc(s: &mut Session, probe: &Probe, every: bool, doc: usize, tokens: &[u32], positions: &[usize], cap: usize, n_sites: usize, sites: &[(AnySite, usize)], cancel: &AtomicBool) -> Option<DocRows> {
    let mut out = DocRows { doc, rows: Vec::with_capacity(positions.len()), data: sites.iter().map(|(_, d)| Vec::with_capacity(positions.len() * d)).collect(), stepped: 0 };
    let Some(&last) = positions.last() else { return Some(out) };
    let mut next = 0usize;
    for (p, &tok) in tokens.iter().enumerate().take(last + 1) {
        if p % cap == 0 {
            if cancel.load(Ordering::Relaxed) {
                return None;
            }
            // windows that hold no selected position are skipped entirely
            let window_end = (p + cap).min(last + 1);
            if positions[next] >= window_end {
                continue;
            }
            s.reset();
        } else if positions[next] / cap != p / cap {
            continue;
        }
        let wanted = positions[next] == p;
        if wanted && !every {
            s.set_probe(Some(probe.clone()));
        }
        s.step(tok);
        out.stepped += 1;
        if wanted {
            let trace = s.take_trace();
            if !every {
                s.set_probe(None);
            }
            for (i, (site, dim)) in sites.iter().enumerate().take(n_sites) {
                match trace.get_any(*site) {
                    Some(v) if v.len() == *dim => out.data[i].extend_from_slice(v),
                    // a fixed-width site must be there; a zero row keeps the store aligned
                    _ => out.data[i].extend(std::iter::repeat(0f32).take(*dim)),
                }
            }
            out.rows.push((p as u32, tok));
            next += 1;
            if next == positions.len() {
                break;
            }
        } else if every {
            let _ = s.take_trace();
        }
    }
    Some(out)
}

/// A row the engine does not deliver is written as zeros (`run_doc`), so an extended site
/// is checked before anything is written: one token is stepped under the run's plan and
/// every extended site must come back with the width `site_dim` promised.
fn check_ext_sites(model: &Arc<Model>, spec: &CaptureSpec, sites: &[(AnySite, usize)], probe: &Probe, docs: &[Doc]) -> Result<()> {
    if probe.capture_ext.is_empty() {
        return Ok(());
    }
    let Some(&token) = docs.iter().find_map(|d| d.tokens.first()) else { return Ok(()) };
    let mut s = Session::with_plan(model.clone(), spec.quant, 1);
    if let Some(k) = spec.top_k {
        s.set_top_k(k);
    }
    s.set_probe(Some(probe.clone()));
    s.step(token);
    let trace = s.take_trace();
    for (site, dim) in sites.iter().filter(|(s, _)| matches!(s, AnySite::Ext(_))) {
        match trace.get_any(*site) {
            Some(v) if v.len() == *dim => {}
            Some(v) => bail!("site {}: the engine gives {} values, {dim} were expected", site_name(*site), v.len()),
            None => bail!("site {}: the engine did not visit it on this model", site_name(*site)),
        }
    }
    Ok(())
}

/// Captures `spec.sites` over `docs` into `out_dir` (created if needed; an existing store
/// there is replaced). Returns `Ok(None)` when cancelled, leaving no `meta.json`.
pub fn run(model: &Arc<Model>, model_sha256: Option<&str>, docs: &[Doc], spec: &CaptureSpec, out_dir: &Path, cancel: &AtomicBool, progress: &mut dyn FnMut(CaptureProgress)) -> Result<Option<CaptureReport>> {
    let sites = spec.resolved_sites(model)?;
    for d in docs {
        if let Some(&t) = d.tokens.iter().find(|&&t| t as usize >= model.cfg.vocab_size) {
            bail!("document {:?}: token {t} is outside the model's vocabulary of {}", d.id, model.cfg.vocab_size);
        }
    }
    let selection = Arc::new(spec.select(model, docs)?);
    let rows_total: usize = selection.iter().map(|v| v.len()).sum();
    let estimate = spec.estimate_bytes(model, docs)?;
    let cap = spec.cap(model);
    let workers = spec.workers(docs.len());
    let every = spec.positions == PositionRule::All;
    let probe = capture_probe(sites.iter().map(|(s, _)| *s));
    check_ext_sites(model, spec, &sites, &probe, docs)?;
    std::fs::create_dir_all(out_dir).with_context(|| format!("creating {}", out_dir.display()))?;
    // a stale meta.json must not describe half-written rows
    let _ = std::fs::remove_file(out_dir.join("meta.json"));

    let names: Vec<String> = sites.iter().map(|(s, _)| site_name(*s)).collect();
    let mut files: Vec<BufWriter<File>> = Vec::new();
    for n in &names {
        let p = out_dir.join(format!("{n}.f32.tmp"));
        files.push(BufWriter::with_capacity(1 << 20, File::create(&p).with_context(|| format!("creating {}", p.display()))?));
    }
    let mut index = BufWriter::new(File::create(out_dir.join("index.jsonl.tmp"))?);
    let mut accs: Vec<Acc> = sites.iter().map(|(_, d)| Acc::new(*d, spec.wants_cov(*d))).collect();

    let t0 = Instant::now();
    let next_doc = AtomicUsize::new(0);
    let written = Mutex::new(0usize);
    let turn = Condvar::new();
    let window = WINDOW_PER_WORKER * workers;
    let stop = AtomicBool::new(false);
    let (tx, rx) = mpsc::channel::<Option<DocRows>>();
    let mut stepped = 0usize;
    let mut row = 0usize;
    let mut cancelled = false;
    let mut io_error: Option<anyhow::Error> = None;

    std::thread::scope(|scope| {
        for _ in 0..workers {
            let tx = tx.clone();
            let (selection, sites, probe) = (selection.clone(), &sites, &probe);
            let (next_doc, written, turn, stop) = (&next_doc, &written, &turn, &stop);
            scope.spawn(move || {
                let mut s = Session::with_plan(model.clone(), spec.quant, cap);
                if let Some(k) = spec.top_k {
                    s.set_top_k(k);
                }
                if every {
                    s.set_probe(Some(probe.clone()));
                }
                loop {
                    let i = next_doc.fetch_add(1, Ordering::Relaxed);
                    if i >= docs.len() {
                        break;
                    }
                    // do not run further ahead of the writer than the window
                    let mut w = written.lock().unwrap();
                    while i >= *w + window && !stop.load(Ordering::Relaxed) {
                        w = turn.wait(w).unwrap();
                    }
                    drop(w);
                    if stop.load(Ordering::Relaxed) || cancel.load(Ordering::Relaxed) {
                        let _ = tx.send(None);
                        break;
                    }
                    let r = run_doc(&mut s, probe, every, i, &docs[i].tokens, &selection[i], cap, sites.len(), sites, cancel);
                    let end = r.is_none();
                    if tx.send(r).is_err() || end {
                        break;
                    }
                }
            });
        }
        drop(tx);

        let mut pending: BTreeMap<usize, DocRows> = BTreeMap::new();
        let mut want = 0usize;
        while want < docs.len() {
            match rx.recv() {
                Ok(Some(d)) => {
                    pending.insert(d.doc, d);
                }
                Ok(None) => {
                    cancelled = true;
                    break;
                }
                Err(_) => break,
            }
            while let Some(d) = pending.remove(&want) {
                stepped += d.stepped;
                for (r, &(pos, token)) in d.rows.iter().enumerate() {
                    let line = IndexRow { doc: d.doc as u32, pos, token, row: row as u32 };
                    let res = (|| -> Result<()> {
                        for (i, (_, dim)) in sites.iter().enumerate() {
                            let v = &d.data[i][r * dim..(r + 1) * dim];
                            accs[i].add(v, token);
                            let f = &mut files[i];
                            for x in v {
                                f.write_all(&x.to_le_bytes())?;
                            }
                        }
                        serde_json::to_writer(&mut index, &line)?;
                        index.write_all(b"\n")?;
                        Ok(())
                    })();
                    if let Err(e) = res {
                        io_error = Some(e);
                        break;
                    }
                    row += 1;
                }
                want += 1;
                *written.lock().unwrap() = want;
                turn.notify_all();
                progress(CaptureProgress { docs_done: want, docs_total: docs.len(), rows: row, rows_total });
                if io_error.is_some() {
                    break;
                }
            }
            if io_error.is_some() {
                break;
            }
        }
        // release any worker still waiting for its turn
        stop.store(true, Ordering::Relaxed);
        turn.notify_all();
        while rx.recv().is_ok() {}
    });

    let cleanup = |names: &[String]| {
        for n in names {
            let _ = std::fs::remove_file(out_dir.join(format!("{n}.f32.tmp")));
        }
        let _ = std::fs::remove_file(out_dir.join("index.jsonl.tmp"));
    };
    if let Some(e) = io_error {
        cleanup(&names);
        return Err(e.context(format!("writing the store in {}", out_dir.display())));
    }
    if cancelled || cancel.load(Ordering::Relaxed) {
        drop(files);
        drop(index);
        cleanup(&names);
        return Ok(None);
    }

    for f in &mut files {
        f.flush()?;
    }
    index.flush()?;
    drop(files);
    drop(index);
    let mut site_meta = Vec::new();
    let mut report_sites = Vec::new();
    for (i, n) in names.iter().enumerate() {
        let dim = sites[i].1;
        let file = format!("{n}.f32");
        std::fs::rename(out_dir.join(format!("{n}.f32.tmp")), out_dir.join(&file))?;
        let stats_file = format!("{n}.stats.json");
        let st = accs[i].stats(n);
        write_atomic(&out_dir.join(&stats_file), serde_json::to_string(&st)?.as_bytes())?;
        let cov_file = match accs[i].covariance() {
            Some(c) => {
                let name = format!("{n}.cov.f64");
                let mut bytes = Vec::with_capacity(c.len() * 8);
                for v in &c {
                    bytes.extend_from_slice(&v.to_le_bytes());
                }
                write_atomic(&out_dir.join(&name), &bytes)?;
                Some(name)
            }
            None => None,
        };
        report_sites.push(CaptureSite { site: n.clone(), dim, rows: row, file: file.clone(), bytes: (row * dim * 4) as u64, covariance: cov_file.is_some(), norm_mean: st.norm_mean });
        site_meta.push(SiteMeta { site: n.clone(), dim, file, rows: row, covariance: cov_file, stats: stats_file });
    }
    std::fs::rename(out_dir.join("index.jsonl.tmp"), out_dir.join("index.jsonl"))?;
    let mut ids = Vec::new();
    for d in docs {
        serde_json::to_writer(&mut ids, &d.id)?;
        ids.push(b'\n');
    }
    write_atomic(&out_dir.join("docs.jsonl"), &ids)?;
    let tool = format!("lain-eval-tui {}", env!("CARGO_PKG_VERSION"));
    let exact = spec.quant == QuantPlan::FP32;
    // the thread count is not part of what the store holds
    let mut stored_spec = spec.clone();
    stored_spec.threads = 0;
    let meta = StoreMeta {
        schema: STORE_SCHEMA.into(),
        tool: tool.clone(),
        model_id: model.id.clone(),
        model_sha256: model_sha256.map(str::to_string),
        quant: spec.quant,
        quant_label: spec.quant.label(),
        exact,
        top_k: spec.top_k,
        dim: model.cfg.dim,
        vocab_size: model.cfg.vocab_size,
        rows: row,
        docs: docs.len(),
        sites: site_meta,
        spec: stored_spec,
    };
    // meta.json last: its presence means the store is complete
    write_atomic(&out_dir.join("meta.json"), serde_json::to_string_pretty(&meta)?.as_bytes())?;
    Ok(Some(CaptureReport {
        schema: CAPTURE_SCHEMA.into(),
        tool,
        model_id: model.id.clone(),
        model_sha256: model_sha256.map(str::to_string),
        quant: spec.quant.label(),
        exact,
        out_dir: out_dir.display().to_string(),
        sites: report_sites,
        rows: row,
        docs: docs.len(),
        tokens_stepped: stepped,
        threads: workers,
        seconds: t0.elapsed().as_secs_f64(),
        estimate,
    }))
}

/// Builds a store from rows already in memory: `data[i]` holds the rows of `sites[i]`
/// concatenated, `index[r]` describes row `r`. Statistics and covariances are computed
/// exactly as a capture computes them. For importing activations produced elsewhere and for
/// tests on constructed data.
pub fn write_store(out_dir: &Path, model_id: &str, vocab_size: usize, stream_dim: usize, sites: &[(String, usize)], index: &[IndexRow], data: &[Vec<f32>], doc_ids: &[String], quant: QuantPlan) -> Result<StoreMeta> {
    if sites.len() != data.len() {
        bail!("{} sites but {} row buffers", sites.len(), data.len());
    }
    let rows = index.len();
    std::fs::create_dir_all(out_dir).with_context(|| format!("creating {}", out_dir.display()))?;
    let _ = std::fs::remove_file(out_dir.join("meta.json"));
    let mut site_meta = Vec::new();
    for ((name, dim), buf) in sites.iter().zip(data) {
        let name = site_name(resolve(name)?);
        if buf.len() != rows * dim {
            bail!("site {name}: {} values for {rows} rows x {dim}", buf.len());
        }
        let mut acc = Acc::new(*dim, true);
        let mut bytes = Vec::with_capacity(buf.len() * 4);
        for (r, row) in buf.chunks_exact(*dim).enumerate() {
            acc.add(row, index[r].token);
            for x in row {
                bytes.extend_from_slice(&x.to_le_bytes());
            }
        }
        let file = format!("{name}.f32");
        write_atomic(&out_dir.join(&file), &bytes)?;
        let stats_file = format!("{name}.stats.json");
        write_atomic(&out_dir.join(&stats_file), serde_json::to_string(&acc.stats(&name))?.as_bytes())?;
        let cov_name = format!("{name}.cov.f64");
        let cov = acc.covariance().unwrap_or_default();
        let mut cb = Vec::with_capacity(cov.len() * 8);
        for v in &cov {
            cb.extend_from_slice(&v.to_le_bytes());
        }
        write_atomic(&out_dir.join(&cov_name), &cb)?;
        site_meta.push(SiteMeta { site: name, dim: *dim, file, rows, covariance: Some(cov_name), stats: stats_file });
    }
    let mut ix = Vec::new();
    for line in index {
        serde_json::to_writer(&mut ix, line)?;
        ix.push(b'\n');
    }
    write_atomic(&out_dir.join("index.jsonl"), &ix)?;
    let mut ids = Vec::new();
    for d in doc_ids {
        serde_json::to_writer(&mut ids, d)?;
        ids.push(b'\n');
    }
    write_atomic(&out_dir.join("docs.jsonl"), &ids)?;
    let meta = StoreMeta {
        schema: STORE_SCHEMA.into(),
        tool: format!("lain-eval-tui {}", env!("CARGO_PKG_VERSION")),
        model_id: model_id.to_string(),
        model_sha256: None,
        quant,
        quant_label: quant.label(),
        exact: quant == QuantPlan::FP32,
        top_k: None,
        dim: stream_dim,
        vocab_size,
        rows,
        docs: doc_ids.len(),
        sites: site_meta,
        spec: CaptureSpec::new(&sites.iter().map(|(n, _)| n.as_str()).collect::<Vec<_>>(), PositionRule::All),
    };
    write_atomic(&out_dir.join("meta.json"), serde_json::to_string_pretty(&meta)?.as_bytes())?;
    Ok(meta)
}
