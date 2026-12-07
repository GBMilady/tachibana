//! Latent space explorer (`tachibana::latent`).
//!
//! Hermetic: the models are the tiny fixtures in `tests/fixtures/tiny`, the reference
//! values in `tests/fixtures/latent` come from PyTorch (`tools/gen_latent_fixtures.py`:
//! hooked activations, `torch.cov` + `torch.linalg.eigh`, top-k index lists). Everything
//! is written under the system temp directory. One test also runs on a real model from the
//! models root (`$LAIN_MODELS_ROOT`, else the crate's `library/`); without it that test prints a
//! `SKIP(models-root)` line, or fails under `TACHIBANA_REQUIRE_ROOT=1`.

mod common;

use tachibana::latent::capture::{self, CaptureSpec, LongDocs, PositionRule};
use tachibana::latent::direction::{self, DirectionSpec, Term};
use tachibana::latent::neighbors::{self, embedding_matrix, Metric, NeighborSpec, Query, Space};
use tachibana::latent::project::{self, jacobi_eigh, ProjectSpec};
use tachibana::latent::stats::{self, StatsSpec};
use tachibana::latent::{self, parse_site, site_dim, site_name, token_class, Doc, IndexRow, SteerVector, Store, STEER_VECTOR_SCHEMA};
use tachibana::model::{AnySite, ExtSite, Model, Probe, QuantMode, QuantPlan, Session, Site};
use safetensors::{Dtype, SafeTensors};
use std::path::{Path, PathBuf};
use std::sync::atomic::AtomicBool;
use std::sync::Arc;

const MODELS: [&str; 3] = ["tiny-l1", "tiny-qknorm-embfactor-sf", "tiny-moe-nobias"];

fn crate_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
}

fn tiny(name: &str) -> Arc<Model> {
    Arc::new(Model::load(&crate_dir().join("tests/fixtures/tiny").join(name)).unwrap_or_else(|e| panic!("{name}: {e:#}")))
}

fn tmp(tag: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("lain-eval-latent-{}-{tag}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    d
}

struct Fx {
    bytes: Vec<u8>,
}

impl Fx {
    fn load(name: &str) -> Self {
        let p = crate_dir().join("tests/fixtures/latent").join(format!("{name}.safetensors"));
        Self { bytes: std::fs::read(&p).unwrap_or_else(|e| panic!("{}: {e} (run tools/gen_latent_fixtures.py <models root>)", p.display())) }
    }
    fn st(&self) -> SafeTensors<'_> {
        SafeTensors::deserialize(&self.bytes).unwrap()
    }
    fn has(&self, n: &str) -> bool {
        self.st().tensor(n).is_ok()
    }
    fn i64s(&self, n: &str) -> Vec<i64> {
        let st = self.st();
        let t = st.tensor(n).unwrap_or_else(|_| panic!("fixture has no {n}"));
        assert_eq!(t.dtype(), Dtype::I64);
        t.data().chunks_exact(8).map(|b| i64::from_le_bytes(b.try_into().unwrap())).collect()
    }
    fn f32s(&self, n: &str) -> (Vec<f32>, Vec<usize>) {
        let st = self.st();
        let t = st.tensor(n).unwrap_or_else(|_| panic!("fixture has no {n}"));
        assert_eq!(t.dtype(), Dtype::F32);
        (t.data().chunks_exact(4).map(|b| f32::from_le_bytes(b.try_into().unwrap())).collect(), t.shape().to_vec())
    }
    fn f64s(&self, n: &str) -> (Vec<f64>, Vec<usize>) {
        let st = self.st();
        let t = st.tensor(n).unwrap_or_else(|_| panic!("fixture has no {n}"));
        assert_eq!(t.dtype(), Dtype::F64);
        (t.data().chunks_exact(8).map(|b| f64::from_le_bytes(b.try_into().unwrap())).collect(), t.shape().to_vec())
    }
    fn docs(&self) -> Vec<Doc> {
        let lens = self.i64s("doc_lens");
        let toks = self.i64s("tokens");
        let mut at = 0;
        lens.iter()
            .enumerate()
            .map(|(i, &n)| {
                let d = Doc::new(format!("doc{i}"), toks[at..at + n as usize].iter().map(|&t| t as u32).collect());
                at += n as usize;
                d
            })
            .collect()
    }
}

fn stream_sites(model: &Model) -> Vec<String> {
    let mut v: Vec<String> = Site::residual_stream(&model.cfg).into_iter().map(site_name).collect();
    v.push("final_norm".into());
    v
}

fn capture_all(model: &Arc<Model>, docs: &[Doc], sites: &[String], dir: &Path, threads: usize) -> capture::CaptureReport {
    let mut spec = CaptureSpec::new(&sites.iter().map(String::as_str).collect::<Vec<_>>(), PositionRule::All);
    spec.threads = threads;
    capture::run(model, Some("feedc0de"), docs, &spec, dir, &AtomicBool::new(false), &mut |_| {}).unwrap().expect("not cancelled")
}

fn read_all(store: &Store, site: &str) -> Vec<f32> {
    let mut r = store.rows(site).unwrap();
    let mut out = vec![0f32; r.rows * r.dim];
    assert_eq!(r.read_into(&mut out).unwrap(), r.rows);
    out
}

fn dir_files(dir: &Path) -> Vec<(String, Vec<u8>)> {
    let mut v: Vec<(String, Vec<u8>)> = std::fs::read_dir(dir).unwrap().flatten().map(|e| (e.file_name().to_string_lossy().into_owned(), std::fs::read(e.path()).unwrap())).collect();
    v.sort();
    v
}

#[test]
fn site_names_parse_and_storable_sites_have_a_width() {
    for name in MODELS.iter().chain(["tiny-untied-parallel-t3qk", "tiny-blocksparse-anchor"].iter()) {
        let m = tiny(name);
        for s in Site::all(&m.cfg) {
            assert_eq!(parse_site(&site_name(s)).unwrap(), AnySite::Base(s), "{name}: {}", site_name(s));
            match s {
                Site::AttnPattern(..) | Site::ExpertHidden(..) | Site::RouterTopK(..) => assert!(site_dim(&m, s).is_err(), "{} must not be storable", site_name(s)),
                _ => assert!(site_dim(&m, s).unwrap() > 0, "{name}: {}", site_name(s)),
            }
        }
    }
    // the shared names: `attn.L.H`, and the engine's own label as an alias
    assert_eq!(site_name(Site::AttnPattern(2, 1)), "attn.2.1");
    assert_eq!(parse_site("attn.2.1").unwrap(), AnySite::Base(Site::AttnPattern(2, 1)));
    assert_eq!(parse_site("attn_pattern.2.1").unwrap(), AnySite::Base(Site::AttnPattern(2, 1)));
    assert_eq!(parse_site("resid_post.3").unwrap(), AnySite::Base(Site::ResidPost(3)));
    assert_eq!(parse_site("expert_hidden.1.4").unwrap(), AnySite::Base(Site::ExpertHidden(1, 4)));
    for bad in ["resid_post", "embed.1", "resid_post.x", "nope.1", "attn.1"] {
        assert!(parse_site(bad).is_none(), "{bad}");
        let err = latent::resolve(bad).unwrap_err().to_string();
        assert!(err.contains("unknown site") && err.contains("resid_post.L"), "{bad}: {err}");
    }
    let m = tiny("tiny-untied-parallel-t3qk");
    assert!(site_dim(&m, Site::ResidMid(0)).is_err(), "parallel blocks have no mid-stream");
    assert!(site_dim(&tiny("tiny-l1"), Site::Router(0)).is_err());
    assert!(site_dim(&tiny("tiny-l1"), Site::ResidPost(99)).is_err());
    assert_eq!((token_class(0), token_class(6), token_class(20), token_class(23), token_class(24), token_class(31), token_class(40), token_class(300)), (0, 1, 2, 1, 2, 0, 3, 4));
}

/// Capture against PyTorch forward hooks: the layer-0 input, every block output and the
/// final norm, every position of every document. This also pins the site names.
#[test]
fn capture_matches_pytorch_hooks() {
    let mut worst = 0f64;
    for name in MODELS {
        let model = tiny(name);
        let fx = Fx::load(name);
        let docs = fx.docs();
        let sites = stream_sites(&model);
        let dir = tmp(&format!("hooks-{name}"));
        let rep = capture_all(&model, &docs, &sites, &dir, 4);
        let total: usize = docs.iter().map(|d| d.tokens.len()).sum();
        assert_eq!((rep.rows, rep.docs, rep.tokens_stepped), (total, docs.len(), total));
        assert!(rep.exact && rep.schema == "lain-eval/latent-capture/v1");
        let store = Store::open(&dir).unwrap();
        assert_eq!(store.meta.model_sha256.as_deref(), Some("feedc0de"));
        assert_eq!(store.meta.sites.len(), sites.len());
        for site in &sites {
            let (want, shape) = fx.f32s(&format!("rows.{site}"));
            let got = read_all(&store, site);
            assert_eq!(shape, vec![total, model.cfg.dim], "{name} {site}");
            assert_eq!(got.len(), want.len());
            let rms = (want.iter().map(|x| (*x as f64).powi(2)).sum::<f64>() / want.len() as f64).sqrt();
            let max = got.iter().zip(&want).map(|(a, b)| (*a as f64 - *b as f64).abs()).fold(0f64, f64::max);
            worst = worst.max(max / rms);
            assert!(max <= 1e-5 * rms.max(1.0), "{name} {site}: max error {max:.3e} (rms {rms:.3})");
        }
        // the index names every row
        let index = store.index().unwrap();
        let mut r = 0;
        for (d, doc) in docs.iter().enumerate() {
            for (p, &t) in doc.tokens.iter().enumerate() {
                assert_eq!(index[r], IndexRow { doc: d as u32, pos: p as u32, token: t, row: r as u32 });
                r += 1;
            }
        }
        assert_eq!(store.doc_ids().unwrap(), docs.iter().map(|d| d.id.clone()).collect::<Vec<_>>());
        let _ = std::fs::remove_dir_all(&dir);
    }
    println!("capture vs PyTorch hooks: worst max error {worst:.2e} of the site's rms");
}

#[test]
fn store_is_byte_identical_for_one_and_many_threads() {
    let model = tiny("tiny-qknorm-embfactor-sf");
    let docs = Fx::load("tiny-qknorm-embfactor-sf").docs();
    let mut sites = stream_sites(&model);
    sites.push("ffn_hidden.1".into());
    sites.push("anchor_hidden.2".into());
    sites.push("attn_out.0".into());
    let (a, b) = (tmp("threads-1"), tmp("threads-8"));
    let r1 = capture_all(&model, &docs, &sites, &a, 1);
    let r8 = capture_all(&model, &docs, &sites, &b, 8);
    assert_eq!((r1.threads, r8.threads.min(8)), (1, r8.threads));
    assert!(r8.threads > 1);
    let (fa, fb) = (dir_files(&a), dir_files(&b));
    assert_eq!(fa.iter().map(|f| &f.0).collect::<Vec<_>>(), fb.iter().map(|f| &f.0).collect::<Vec<_>>());
    for ((name, x), (_, y)) in fa.iter().zip(&fb) {
        assert!(x == y, "{name} differs between 1 and 8 threads");
        assert!(!name.ends_with(".tmp"), "{name} left behind");
    }
    // and in a QAT plan too (not exact against the reference, but still deterministic)
    let mut spec = CaptureSpec::new(&["resid_post.2", "final_norm"], PositionRule::Stride { n: 3 });
    spec.quant = QuantMode::N64.into();
    let (c, d) = (tmp("qat-1"), tmp("qat-6"));
    spec.threads = 1;
    let rc = capture::run(&model, None, &docs, &spec, &c, &AtomicBool::new(false), &mut |_| {}).unwrap().unwrap();
    spec.threads = 6;
    capture::run(&model, None, &docs, &spec, &d, &AtomicBool::new(false), &mut |_| {}).unwrap().unwrap();
    assert!(!rc.exact && !Store::open(&c).unwrap().meta.exact);
    assert_eq!(dir_files(&c), dir_files(&d));
    for p in [a, b, c, d] {
        let _ = std::fs::remove_dir_all(p);
    }
}

#[test]
fn position_rules_and_long_documents() {
    let model = tiny("tiny-l1");
    let docs = Fx::load("tiny-l1").docs();
    let site = "resid_post.3";
    let full_dir = tmp("rules-all");
    capture_all(&model, &docs, &[site.to_string()], &full_dir, 2);
    let full = Store::open(&full_dir).unwrap();
    let full_index = full.index().unwrap();
    let full_rows = read_all(&full, site);
    let d = model.cfg.dim;
    let lookup = |doc: u32, pos: u32| {
        let r = full_index.iter().position(|ix| ix.doc == doc && ix.pos == pos).unwrap();
        full_rows[r * d..(r + 1) * d].to_vec()
    };
    let run = |rule: PositionRule, seed: u64, tag: &str| {
        let dir = tmp(tag);
        let mut spec = CaptureSpec::new(&[site], rule);
        spec.seed = seed;
        spec.threads = 3;
        let rep = capture::run(&model, None, &docs, &spec, &dir, &AtomicBool::new(false), &mut |_| {}).unwrap().unwrap();
        let store = Store::open(&dir).unwrap();
        let ix = store.index().unwrap();
        let rows = read_all(&store, site);
        let _ = std::fs::remove_dir_all(&dir);
        (rep, ix, rows)
    };
    // last token of each document
    let (rep, ix, rows) = run(PositionRule::Last, 0, "rules-last");
    assert_eq!(rep.rows, docs.len());
    for (i, x) in ix.iter().enumerate() {
        assert_eq!((x.doc as usize, x.pos as usize), (i, docs[i].tokens.len() - 1));
        assert_eq!(&rows[i * d..(i + 1) * d], &lookup(x.doc, x.pos)[..], "a sampled row is the same row an all-positions capture stores");
    }
    assert_eq!(rep.tokens_stepped, docs.iter().map(|d| d.tokens.len()).sum::<usize>());
    // stride
    let (rep, ix, rows) = run(PositionRule::Stride { n: 8 }, 0, "rules-stride");
    assert_eq!(rep.rows, docs.iter().map(|d| d.tokens.len() / 8).sum::<usize>());
    assert!(ix.iter().all(|x| (x.pos + 1) % 8 == 0));
    for (i, x) in ix.iter().enumerate() {
        assert_eq!(&rows[i * d..(i + 1) * d], &lookup(x.doc, x.pos)[..]);
    }
    // seeded reservoir: exact size, same seed same rows, another seed other rows
    let (rep, ix_a, rows_a) = run(PositionRule::Reservoir { rows: 50 }, 7, "rules-res-a");
    let (_, ix_b, rows_b) = run(PositionRule::Reservoir { rows: 50 }, 7, "rules-res-b");
    let (_, ix_c, _) = run(PositionRule::Reservoir { rows: 50 }, 8, "rules-res-c");
    assert_eq!(rep.rows, 50);
    assert!(rep.tokens_stepped < 312, "a sparse sample does not step past the last sampled position of a document");
    assert_eq!((&ix_a, &rows_a), (&ix_b, &rows_b));
    assert_ne!(ix_a.iter().map(|x| (x.doc, x.pos)).collect::<Vec<_>>(), ix_c.iter().map(|x| (x.doc, x.pos)).collect::<Vec<_>>());
    assert!(ix_a.windows(2).all(|w| (w[0].doc, w[0].pos) < (w[1].doc, w[1].pos)), "rows are in document order");
    for (i, x) in ix_a.iter().enumerate() {
        assert_eq!(&rows_a[i * d..(i + 1) * d], &lookup(x.doc, x.pos)[..]);
    }
    let (rep, _, _) = run(PositionRule::Reservoir { rows: 10_000 }, 1, "rules-res-all");
    assert_eq!(rep.rows, 312, "a reservoir larger than the corpus keeps everything");

    // long documents: windows of the cap, each from an empty cache
    let long = vec![docs[3].clone()]; // 100 tokens
    let win_dir = tmp("rules-windows");
    let mut spec = CaptureSpec::new(&[site], PositionRule::All);
    spec.ctx_cap = Some(32);
    let rep = capture::run(&model, None, &long, &spec, &win_dir, &AtomicBool::new(false), &mut |_| {}).unwrap().unwrap();
    assert_eq!(rep.rows, 100);
    let win_rows = read_all(&Store::open(&win_dir).unwrap(), site);
    let piece = vec![Doc::new("piece", long[0].tokens[64..96].to_vec())];
    let piece_dir = tmp("rules-piece");
    capture::run(&model, None, &piece, &spec, &piece_dir, &AtomicBool::new(false), &mut |_| {}).unwrap().unwrap();
    assert_eq!(&win_rows[64 * d..96 * d], &read_all(&Store::open(&piece_dir).unwrap(), site)[..], "window 2 is the third 32-token piece run alone");
    spec.long_docs = LongDocs::Truncate;
    let rep = capture::run(&model, None, &long, &spec, &win_dir, &AtomicBool::new(false), &mut |_| {}).unwrap().unwrap();
    assert_eq!(rep.rows, 32);
    for p in [full_dir, win_dir, piece_dir] {
        let _ = std::fs::remove_dir_all(p);
    }
}

#[test]
fn estimate_covers_what_is_written() {
    let model = tiny("tiny-qknorm-embfactor-sf");
    let docs = Fx::load("tiny-qknorm-embfactor-sf").docs();
    let mut spec = CaptureSpec::new(&["embed", "resid_post.4", "ffn_hidden.0", "logits"], PositionRule::Stride { n: 2 });
    spec.threads = 2;
    spec.covariance_max_dim = 300;
    let est = spec.estimate_bytes(&model, &docs).unwrap();
    let dir = tmp("estimate");
    let rep = capture::run(&model, None, &docs, &spec, &dir, &AtomicBool::new(false), &mut |_| {}).unwrap().unwrap();
    assert_eq!(est.rows as usize, rep.rows);
    assert_eq!(rep.estimate, est);
    let written: u64 = std::fs::read_dir(&dir).unwrap().flatten().map(|e| e.metadata().unwrap().len()).sum();
    assert!(est.disk_bytes >= written, "estimate {} < written {written}", est.disk_bytes);
    assert!(est.disk_bytes < written * 2, "estimate {} is more than twice the {written} written", est.disk_bytes);
    assert!(est.ram_bytes > 0);
    // the wide sites got no covariance, the narrow ones did
    let store = Store::open(&dir).unwrap();
    assert!(store.site("embed").unwrap().covariance.is_some() && store.site("resid_post.4").unwrap().covariance.is_some());
    assert!(store.site("logits").unwrap().covariance.is_none() && store.covariance("logits").is_err());
    assert_eq!(store.site("logits").unwrap().dim, model.cfg.vocab_size);
    // one million rows of a 320-wide site is 1.28 GB: the number the governor needs
    let big = (1_000_000u64 * 320 * 4) as f64 / 1e9;
    assert!((big - 1.28).abs() < 1e-9);
    let _ = std::fs::remove_dir_all(dir);
}

#[test]
fn cancel_and_bad_input() {
    let model = tiny("tiny-l1");
    let docs = Fx::load("tiny-l1").docs();
    let dir = tmp("cancel");
    let spec = CaptureSpec::new(&["resid_post.0"], PositionRule::All);
    let cancelled = AtomicBool::new(true);
    assert!(capture::run(&model, None, &docs, &spec, &dir, &cancelled, &mut |_| {}).unwrap().is_none());
    assert!(!dir.join("meta.json").exists(), "a cancelled capture leaves no meta.json");
    assert!(std::fs::read_dir(&dir).unwrap().flatten().all(|e| !e.file_name().to_string_lossy().ends_with(".tmp")));
    assert!(Store::open(&dir).is_err());
    let go = AtomicBool::new(false);
    let bad_tok = vec![Doc::new("bad", vec![1, 2, 100_000])];
    assert!(capture::run(&model, None, &bad_tok, &spec, &dir, &go, &mut |_| {}).is_err());
    for sites in [vec!["nope.1"], vec![], vec!["resid_post.0", "resid_post.0"], vec!["attn.0.0"], vec!["router.0"], vec!["resid_post.9"]] {
        let s = CaptureSpec::new(&sites, PositionRule::All);
        assert!(capture::run(&model, None, &docs, &s, &dir, &go, &mut |_| {}).is_err(), "{sites:?}");
    }
    assert!(capture::run(&model, None, &docs, &CaptureSpec::new(&["embed"], PositionRule::Stride { n: 0 }), &dir, &go, &mut |_| {}).is_err());
    // progress reaches the totals
    let mut last = None;
    capture::run(&model, None, &docs, &spec, &dir, &go, &mut |p| last = Some(p)).unwrap().unwrap();
    let p = last.unwrap();
    assert_eq!((p.docs_done, p.docs_total, p.rows, p.rows_total), (6, 6, 312, 312));
    let store = Store::open(&dir).unwrap();
    assert!(store.site("resid_post.1").is_err() && store.rows("embed").is_err());
    assert!(store.row("resid_post.0", 312).is_err());
    let _ = std::fs::remove_dir_all(dir);
}

#[test]
fn jacobi_eigensolver_on_constructed_matrices() {
    let go = AtomicBool::new(false);
    let (vals, vecs) = jacobi_eigh(&[2.0, 1.0, 1.0, 2.0], 2, &go).unwrap();
    assert!((vals[0] - 3.0).abs() < 1e-12 && (vals[1] - 1.0).abs() < 1e-12);
    let h = 0.5f64.sqrt();
    assert!((vecs[0][0] - h).abs() < 1e-12 && (vecs[0][1] - h).abs() < 1e-12);
    // a diagonal matrix comes back sorted
    let (vals, vecs) = jacobi_eigh(&[1.0, 0.0, 0.0, 0.0, 5.0, 0.0, 0.0, 0.0, 3.0], 3, &go).unwrap();
    assert_eq!(vals, vec![5.0, 3.0, 1.0]);
    assert_eq!(vecs[0], vec![0.0, 1.0, 0.0]);
    // a random symmetric 40 x 40: A v = lambda v, orthonormal, trace preserved
    let n = 40;
    let mut state = 0x1234_5678_9abc_def0u64;
    let mut next = || {
        state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((state >> 11) as f64 / (1u64 << 53) as f64) - 0.5
    };
    let mut a = vec![0f64; n * n];
    for i in 0..n {
        for j in i..n {
            let v = next();
            a[i * n + j] = v;
            a[j * n + i] = v;
        }
    }
    let (vals, vecs) = jacobi_eigh(&a, n, &go).unwrap();
    assert!(vals.windows(2).all(|w| w[0] >= w[1]));
    let trace: f64 = (0..n).map(|i| a[i * n + i]).sum();
    assert!((vals.iter().sum::<f64>() - trace).abs() < 1e-10);
    for (l, v) in vals.iter().zip(&vecs) {
        for i in 0..n {
            let av: f64 = (0..n).map(|j| a[i * n + j] * v[j]).sum();
            assert!((av - l * v[i]).abs() < 1e-10, "A v != lambda v");
        }
        assert!((v.iter().map(|x| x * x).sum::<f64>() - 1.0).abs() < 1e-12);
        let big = v.iter().cloned().fold(0f64, |m, x| if x.abs() > m.abs() { x } else { m });
        assert!(big > 0.0, "sign convention");
    }
    for i in 0..n {
        for j in i + 1..n {
            let dot: f64 = vecs[i].iter().zip(&vecs[j]).map(|(x, y)| x * y).sum();
            assert!(dot.abs() < 1e-10);
        }
    }
    assert!(jacobi_eigh(&a, n, &AtomicBool::new(true)).is_none(), "cancellable");
}

/// PCA against `torch.cov` + `torch.linalg.eigh` on the last block output.
#[test]
fn pca_matches_torch_eigh() {
    for name in MODELS {
        let model = tiny(name);
        let fx = Fx::load(name);
        let docs = fx.docs();
        let site = format!("resid_post.{}", model.cfg.n_layers - 1);
        let dir = tmp(&format!("pca-{name}"));
        capture_all(&model, &docs, &[site.clone()], &dir, 4);
        let store = Store::open(&dir).unwrap();
        let d = model.cfg.dim;
        let cov = store.covariance(&site).unwrap();
        let (want_cov, shape) = fx.f64s("cov");
        assert_eq!(shape, vec![d, d]);
        let scale = want_cov.iter().fold(0f64, |m, x| m.max(x.abs()));
        let cov_err = cov.iter().zip(&want_cov).map(|(a, b)| (a - b).abs()).fold(0f64, f64::max);
        assert!(cov_err < 1e-4 * scale, "{name}: covariance differs by {cov_err:.3e} (scale {scale:.3})");
        let mut spec = ProjectSpec::new(&site);
        spec.components = d;
        spec.points = 100;
        let rep = project::run(&store, &spec, &AtomicBool::new(false), &mut |_, _| {}).unwrap().unwrap();
        assert_eq!(rep.schema, "lain-eval/latent-pca/v1");
        let (want_vals, _) = fx.f64s("eigvals");
        let (want_vecs, _) = fx.f64s("eigvecs");
        let top = want_vals[0];
        let (mut checked, mut worst_val, mut worst_cos) = (0, 0f64, 1f64);
        for i in 0..d {
            if want_vals[i] < 1e-6 * top {
                continue;
            }
            let rel = (rep.eigenvalues[i] - want_vals[i]).abs() / want_vals[i];
            worst_val = worst_val.max(rel);
            assert!(rel < 1e-4, "{name}: eigenvalue {i} {} vs {}", rep.eigenvalues[i], want_vals[i]);
            // a component is only defined up to sign, and only when its eigenvalue is isolated
            let gap_ok = |a: f64, b: f64| (a - b).abs() > 0.01 * a.max(b);
            let isolated = (i == 0 || gap_ok(want_vals[i - 1], want_vals[i])) && (i + 1 == d || gap_ok(want_vals[i], want_vals[i + 1]));
            if isolated {
                let cos: f64 = rep.components[i].iter().zip(&want_vecs[i * d..(i + 1) * d]).map(|(a, b)| a * b).sum();
                worst_cos = worst_cos.min(cos.abs());
                assert!(cos.abs() > 0.999, "{name}: component {i} |cos| {}", cos.abs());
                checked += 1;
            }
        }
        assert!(checked >= 8, "{name}: only {checked} isolated components");
        assert!((rep.explained.iter().sum::<f64>() - 1.0).abs() < 1e-9);
        assert!((rep.total_variance - want_vals.iter().sum::<f64>()).abs() < 1e-4 * rep.total_variance);
        // the points are the sampled rows, centred and projected on the first two components
        assert_eq!(rep.points.len(), 100);
        let stats = store.stats(&site).unwrap();
        let p = &rep.points[17];
        let row = store.row(&site, p.row).unwrap();
        let x: f64 = row.iter().zip(&stats.mean).zip(&rep.components[0]).map(|((v, m), c)| (*v as f64 - m) * c).sum();
        let y: f64 = row.iter().zip(&stats.mean).zip(&rep.components[1]).map(|((v, m), c)| (*v as f64 - m) * c).sum();
        assert!((p.x - x).abs() < 1e-9 && (p.y - y).abs() < 1e-9);
        let ix = store.index().unwrap()[p.row];
        assert_eq!((p.token, p.doc, p.pos), (ix.token, ix.doc, ix.pos));
        // the variance of the projected store along component 0 is its eigenvalue
        let all = read_all(&store, &site);
        let proj: Vec<f64> = all.chunks_exact(d).map(|r| r.iter().zip(&stats.mean).zip(&rep.components[0]).map(|((v, m), c)| (*v as f64 - m) * c).sum()).collect();
        let var = proj.iter().map(|p| p * p).sum::<f64>() / (proj.len() - 1) as f64;
        assert!((var - rep.eigenvalues[0]).abs() < 1e-6 * rep.eigenvalues[0]);
        println!("{name}: PCA vs torch.linalg.eigh: {checked} isolated components, worst eigenvalue error {worst_val:.1e}, worst |cos| {worst_cos:.6}");
        let _ = std::fs::remove_dir_all(dir);
    }
}

fn want_lists(fx: &Fx, name: &str, k: usize) -> Vec<Vec<usize>> {
    fx.i64s(name).chunks_exact(k).map(|c| c.iter().map(|&i| i as usize).collect()).collect()
}

/// Neighbour index lists against a stable descending sort in torch (ties to the lower index).
#[test]
fn neighbours_match_torch_topk() {
    let go = AtomicBool::new(false);
    let mut lists = 0;
    for name in MODELS {
        let model = tiny(name);
        let fx = Fx::load(name);
        let tokens: Vec<u32> = fx.i64s("query_tokens").iter().map(|&t| t as u32).collect();
        for (space, projected) in [("emb", false), ("proj", true)] {
            if !fx.has(&format!("nn.{space}.cos")) {
                assert!(model.emb_proj.is_none());
                continue;
            }
            for (metric, tag) in [(Metric::Cosine, "cos"), (Metric::Dot, "dot")] {
                let want = want_lists(&fx, &format!("nn.{space}.{tag}"), 8);
                for (q, &t) in tokens.iter().enumerate() {
                    let spec = NeighborSpec { space: Space::Embedding { projected }, query: Query::Token { token: t }, metric, k: 8, quant: QuantPlan::FP32, exclude_query: false };
                    let rep = neighbors::run(Some(&model), None, &spec, &go, &mut |_, _| {}).unwrap().unwrap();
                    let got: Vec<usize> = rep.neighbors.iter().map(|n| n.index).collect();
                    assert_eq!(got, want[q], "{name} {space} {tag} token {t}");
                    assert_eq!(rep.dim, if projected { model.cfg.dim } else { model.embedding_dim() });
                    if metric == Metric::Cosine {
                        assert_eq!(got[0], t as usize);
                        assert!((rep.neighbors[0].score - 1.0).abs() < 1e-12);
                    }
                    lists += 1;
                }
            }
        }
        // residual space: scan of the store
        let docs = fx.docs();
        let site = format!("resid_post.{}", model.cfg.n_layers - 1);
        let dir = tmp(&format!("nn-{name}"));
        capture_all(&model, &docs, &[site.clone()], &dir, 4);
        let store = Store::open(&dir).unwrap();
        let rows: Vec<usize> = fx.i64s("query_rows").iter().map(|&r| r as usize).collect();
        for (metric, tag) in [(Metric::Cosine, "cos"), (Metric::Dot, "dot")] {
            let want = want_lists(&fx, &format!("nn.resid.{tag}"), 8);
            for (q, &r) in rows.iter().enumerate() {
                let spec = NeighborSpec { space: Space::Store { site: site.clone() }, query: Query::Row { row: r }, metric, k: 8, quant: QuantPlan::FP32, exclude_query: false };
                let rep = neighbors::run(None, Some(&store), &spec, &go, &mut |_, _| {}).unwrap().unwrap();
                assert_eq!(rep.neighbors.iter().map(|n| n.index).collect::<Vec<_>>(), want[q], "{name} resid {tag} row {r}");
                assert_eq!(rep.candidates, 312);
                lists += 1;
            }
        }
        // excluding the query drops it and shifts the rest up
        let spec = NeighborSpec { space: Space::Store { site: site.clone() }, query: Query::Row { row: rows[1] }, metric: Metric::Cosine, k: 7, quant: QuantPlan::FP32, exclude_query: true };
        let rep = neighbors::run(None, Some(&store), &spec, &go, &mut |_, _| {}).unwrap().unwrap();
        assert_eq!(rep.neighbors.iter().map(|n| n.index).collect::<Vec<_>>(), want_lists(&fx, "nn.resid.cos", 8)[1][1..].to_vec());
        // a fresh prompt's activation at the same site finds the row it reproduces
        let ix = store.index().unwrap();
        let target = ix.iter().find(|x| x.doc == 2 && x.pos == 19).unwrap();
        let spec = NeighborSpec { space: Space::Store { site: site.clone() }, query: Query::Prompt { tokens: docs[2].tokens[..20].to_vec(), pos: None }, metric: Metric::Cosine, k: 3, quant: QuantPlan::FP32, exclude_query: false };
        let rep = neighbors::run(Some(&model), Some(&store), &spec, &go, &mut |_, _| {}).unwrap().unwrap();
        assert_eq!(rep.neighbors[0].index, target.row as usize);
        assert!((rep.neighbors[0].score - 1.0).abs() < 1e-9);
        assert_eq!((rep.neighbors[0].doc, rep.neighbors[0].pos, rep.neighbors[0].token), (Some(2), Some(19), Some(docs[2].tokens[19])));
        // wrong query kinds and widths are refused
        let bad = NeighborSpec { space: Space::Store { site: site.clone() }, query: Query::Token { token: 1 }, metric: Metric::Cosine, k: 3, quant: QuantPlan::FP32, exclude_query: false };
        assert!(neighbors::run(Some(&model), Some(&store), &bad, &go, &mut |_, _| {}).is_err());
        let bad = NeighborSpec { space: Space::Embedding { projected: false }, query: Query::Vector { vector: vec![0.0; 3] }, metric: Metric::Cosine, k: 3, quant: QuantPlan::FP32, exclude_query: false };
        assert!(neighbors::run(Some(&model), None, &bad, &go, &mut |_, _| {}).is_err());
        let _ = std::fs::remove_dir_all(dir);
    }
    println!("neighbours: {lists} index lists equal to torch");
    // ties go to the lower index
    let m = [1.0f32, 0.0, 1.0, 0.0, 0.0, 1.0, 1.0, 0.0, 2.0, 0.0];
    let got = tachibana::latent::neighbors::scan_matrix(&m, 2, &[1.0, 0.0], Metric::Cosine, 3, None);
    assert_eq!(got.iter().map(|x| x.1).collect::<Vec<_>>(), vec![0, 1, 3]);
    // the QAT weight set is a different table
    let model = tiny("tiny-qknorm-embfactor-sf");
    let (fp, d0) = embedding_matrix(&model, QuantPlan::FP32, true);
    let (q, d1) = embedding_matrix(&model, QuantMode::N64.into(), true);
    assert_eq!((d0, d1), (model.cfg.dim, model.cfg.dim));
    assert_ne!(fp, q);
    // spec JSON
    let spec: NeighborSpec = serde_json::from_str(r#"{"space":"embedding","projected":true,"query":"token","token":5,"k":4}"#).unwrap();
    assert_eq!((spec.space.clone(), spec.query.clone(), spec.k, spec.metric), (Space::Embedding { projected: true }, Query::Token { token: 5 }, 4, Metric::Cosine));
    let back: NeighborSpec = serde_json::from_str(&serde_json::to_string(&spec).unwrap()).unwrap();
    assert_eq!(back, spec);
}

/// Statistics on data whose answers are known by construction.
#[test]
fn statistics_on_constructed_data() {
    let go = AtomicBool::new(false);
    let dir = tmp("stats");
    // 400 rows in 6 dimensions: dims 0 and 1 vary (variances 4 : 1), dim 2 is constant,
    // dim 3 is exactly zero, dim 4 barely moves, dim 5 varies as dim 1
    let n = 400usize;
    let d = 6usize;
    let mut a = Vec::with_capacity(n * d);
    let mut b = Vec::with_capacity(n * d);
    let mut index = Vec::new();
    for r in 0..n {
        let s0 = if r % 2 == 0 { 2.0f32 } else { -2.0 };
        let s1 = if (r / 2) % 2 == 0 { 1.0f32 } else { -1.0 };
        let s5 = if (r / 4) % 2 == 0 { 1.0f32 } else { -1.0 };
        let tiny = if (r / 8) % 2 == 0 { 1e-4f32 } else { -1e-4 };
        a.extend_from_slice(&[s0, s1, 3.0, 0.0, tiny, s5]);
        // a second stream site with twice the norm
        b.extend_from_slice(&[2.0 * s0, 2.0 * s1, 6.0, 0.0, 2.0 * tiny, 2.0 * s5]);
        // tokens: 96 control (id 3), 112 action (id 20), 192 merged (id 400); the class
        // boundaries are multiples of 16 so every varying dimension averages out per class
        let token = if r < 96 { 3 } else if r < 208 { 20 } else { 400 };
        index.push(IndexRow { doc: (r / 50) as u32, pos: (r % 50) as u32, token, row: r as u32 });
    }
    let ids: Vec<String> = (0..8).map(|i| format!("d{i}")).collect();
    capture::write_store(&dir, "constructed", 512, d, &[("embed".into(), d), ("resid_post.0".into(), d)], &index, &[a.clone(), b], &ids, QuantPlan::FP32).unwrap();
    let store = Store::open(&dir).unwrap();
    let rep = stats::run(&store, &StatsSpec { cosine_sample: 400, ..Default::default() }, &go, &mut |_, _| {}).unwrap().unwrap();
    assert_eq!(rep.schema, "lain-eval/latent-stats/v1");
    let s = &rep.sites[0];
    assert_eq!((s.site.as_str(), s.rows, s.dim), ("embed", n, d));
    // sample variances: 4, 1, 0, 0, 1e-8, 1 (each times n / (n - 1))
    let f = n as f64 / (n - 1) as f64;
    let st = store.stats("embed").unwrap();
    for (got, want) in st.variance.iter().zip([4.0 * f, f, 0.0, 0.0, 1e-8 * f, f]) {
        assert!((got - want).abs() < 1e-6 * want.max(1e-6), "{got} vs {want}");
    }
    assert_eq!(st.mean.iter().map(|m| (m * 1e6).round() / 1e6).collect::<Vec<_>>(), vec![0.0, 0.0, 3.0, 0.0, 0.0, 0.0]);
    assert_eq!(s.dead_dims, vec![2, 3], "zero-variance dimensions");
    assert_eq!(s.near_constant_dims, vec![4]);
    // eigenvalues 4f, f, f, ~0, 0, 0: PR = (6f)^2 / (18 f^2) = 2, top share 4/6
    assert!((s.participation_ratio.unwrap() - 2.0).abs() < 1e-6, "{:?}", s.participation_ratio);
    assert!((s.top_eigenvalue_share.unwrap() - 4.0 / 6.0).abs() < 1e-6);
    assert!((s.top_eigenvalues[0] - 4.0 * f).abs() < 1e-9);
    assert!((s.total_variance - 6.0 * f).abs() < 1e-6);
    // every row has norm sqrt(4 + 1 + 9 + 1) = sqrt(15); the constant 3 makes the cloud anisotropic:
    // mean pairwise cosine = 9 / 15 (the varying parts cancel over all pairs, up to the pair count)
    let norm = 15f64.sqrt();
    assert!((s.norm_mean - norm).abs() < 1e-6 && (s.norm_min - norm).abs() < 1e-6 && (s.norm_max - norm).abs() < 1e-6);
    assert_eq!(s.cosine_pairs, n * (n - 1) / 2);
    let cos = s.mean_pairwise_cosine.unwrap();
    assert!((cos - 9.0 / 15.0).abs() < 0.01, "mean pairwise cosine {cos}");
    assert!((s.mean_norm - 3.0).abs() < 1e-6);
    assert_eq!(s.norm_hist.counts.iter().sum::<u64>(), n as u64);
    let bin = s.norm_hist.counts.iter().position(|&c| c == n as u64).expect("all norms in one bin");
    assert!(s.norm_hist.edges[bin] <= norm && norm < s.norm_hist.edges[bin + 1]);
    // by token class
    let by: Vec<(&str, usize)> = s.classes.iter().map(|c| (c.class.as_str(), c.rows)).collect();
    assert_eq!(by, vec![("control", 96), ("card", 0), ("action", 112), ("byte", 0), ("merged", 192)]);
    assert!(s.classes[1].cosine_to_mean.is_none());
    assert!((s.classes[0].cosine_to_mean.unwrap() - 1.0).abs() < 1e-9, "every class mean is (0, 0, 3, 0, 0, 0)");
    assert!(s.classes[4].offset_norm.unwrap() < 1e-6);
    // norm growth along the stream: the second site doubles
    assert_eq!(rep.norm_growth.iter().map(|g| g.site.as_str()).collect::<Vec<_>>(), vec!["embed", "resid_post.0"]);
    assert!(rep.norm_growth[0].growth.is_none());
    assert!((rep.norm_growth[1].growth.unwrap() - 2.0).abs() < 1e-6);
    // one site only
    let one = stats::run(&store, &StatsSpec { sites: vec!["resid_post.0".into()], ..Default::default() }, &go, &mut |_, _| {}).unwrap().unwrap();
    assert_eq!(one.sites.len(), 1);
    assert!(stats::run(&store, &StatsSpec { sites: vec!["resid_post.5".into()], ..Default::default() }, &go, &mut |_, _| {}).is_err());
    assert!(stats::run(&store, &StatsSpec::default(), &AtomicBool::new(true), &mut |_, _| {}).unwrap().is_none());

    // class-mean arithmetic on a store whose classes differ
    let dir2 = tmp("stats-classes");
    let mut rows = Vec::new();
    for r in 0..n {
        let c = if r < 96 { [1.0f32, 0.0, 0.0] } else if r < 208 { [0.0, 1.0, 0.0] } else { [0.0, 0.0, 1.0] };
        rows.extend_from_slice(&c);
    }
    capture::write_store(&dir2, "constructed", 512, 3, &[("resid_post.0".into(), 3)], &index, &[rows], &ids, QuantPlan::FP32).unwrap();
    let store2 = Store::open(&dir2).unwrap();
    let spec = DirectionSpec {
        space: Space::Store { site: "resid_post.0".into() },
        terms: vec![Term::ClassMean { class: "action".into(), weight: 1.0 }, Term::ClassMean { class: "control".into(), weight: -1.0 }],
        metric: Metric::Cosine,
        k: 2,
        lens_top: 4,
        hist_bins: 4,
        quant: QuantPlan::FP32,
        write_vector: None,
        label: None,
    };
    let rep = direction::run(None, Some(&store2), &spec, &go, &mut |_, _| {}).unwrap().unwrap();
    assert_eq!(rep.vector, vec![-1.0, 1.0, 0.0]);
    assert!((rep.norm - 2f64.sqrt()).abs() < 1e-9);
    assert_eq!(rep.neighbors[0].index, 96, "the first action row, ties to the lower index");
    assert_eq!(rep.neighbors[0].token, Some(20));
    // projections: -1/sqrt2 for control, +1/sqrt2 for action, 0 for merged
    let h = rep.projection_hist.unwrap();
    assert_eq!(h.counts, vec![96, 0, 192, 112]);
    assert!((rep.projection_mean.unwrap() - 16.0 * 0.5f64.sqrt() / 400.0).abs() < 1e-12);
    assert!(rep.unembed_top.is_none(), "no model, no logit lens");
    assert!(rep.vector_file.is_none());
    let bad = DirectionSpec { terms: vec![Term::ClassMean { class: "card".into(), weight: 1.0 }], ..spec.clone() };
    assert!(direction::run(None, Some(&store2), &bad, &go, &mut |_, _| {}).is_err(), "an empty class has no mean");
    for p in [dir, dir2] {
        let _ = std::fs::remove_dir_all(p);
    }
}

#[test]
fn direction_arithmetic_lens_and_steer_vector_file() {
    let go = AtomicBool::new(false);
    let model = tiny("tiny-l1"); // not factorized: embedding rows are residual-width
    let (emb, d) = embedding_matrix(&model, QuantPlan::FP32, false);
    let row = |t: usize| &emb[t * d..(t + 1) * d];
    let out = tmp("direction");
    std::fs::create_dir_all(&out).unwrap();
    let file = out.join("a-b+c.json");
    let spec = DirectionSpec {
        space: Space::Embedding { projected: false },
        terms: vec![Term::Token { token: 40, weight: 1.0 }, Term::Token { token: 41, weight: -1.0 }, Term::Token { token: 300, weight: 1.0 }],
        metric: Metric::Cosine,
        k: 5,
        lens_top: 6,
        hist_bins: 8,
        quant: QuantPlan::FP32,
        write_vector: Some(file.clone()),
        label: Some("a - b + c".into()),
    };
    let rep = direction::run(Some(&model), None, &spec, &go, &mut |_, _| {}).unwrap().unwrap();
    assert_eq!(rep.schema, "lain-eval/latent-direction/v1");
    let want: Vec<f32> = (0..d).map(|i| (row(40)[i] as f64 - row(41)[i] as f64 + row(300)[i] as f64) as f32).collect();
    assert_eq!(rep.vector, want);
    assert_eq!((rep.dim, rep.site.as_deref(), rep.space.as_str()), (d, Some("embed"), "embedding"));
    // its neighbours are what a vector query returns
    let nn = neighbors::run(Some(&model), None, &NeighborSpec { space: Space::Embedding { projected: false }, query: Query::Vector { vector: want.clone() }, metric: Metric::Cosine, k: 5, quant: QuantPlan::FP32, exclude_query: false }, &go, &mut |_, _| {}).unwrap().unwrap();
    assert_eq!(rep.neighbors, nn.neighbors);
    // logit lens: the model's own unembed of the vector
    let logits = model.unembed(QuantPlan::FP32, &want);
    let mut order: Vec<u32> = (0..logits.len() as u32).collect();
    order.sort_by(|&a, &b| logits[b as usize].total_cmp(&logits[a as usize]).then(a.cmp(&b)));
    let top = rep.unembed_top.as_ref().unwrap();
    assert_eq!(top.iter().map(|t| t.token).collect::<Vec<_>>(), order[..6].to_vec());
    assert_eq!(top[0].logit, logits[order[0] as usize]);
    assert_eq!(rep.unembed_bottom.as_ref().unwrap()[0].token, *order.last().unwrap());
    assert!(rep.projection_hist.is_none(), "no store, no projection histogram");
    // the steer-vector file, as the neuron steerer reads it
    assert_eq!(rep.vector_file.as_deref(), Some(file.to_str().unwrap()));
    let v = SteerVector::load(&file).unwrap();
    assert_eq!((v.schema.as_str(), v.site.as_str(), v.dim), (STEER_VECTOR_SCHEMA, "embed", d));
    assert_eq!(v.vector, want);
    assert!((v.norm - rep.norm).abs() < 1e-12);
    let raw: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(&file).unwrap()).unwrap();
    for key in ["schema", "model_sha256", "site", "dim", "vector", "norm", "source"] {
        assert!(raw.get(key).is_some(), "steer-vector file lacks {key}");
    }
    assert_eq!(raw["source"]["label"], "a - b + c");
    assert_eq!(raw["source"]["terms"].as_array().unwrap().len(), 3);
    // nothing is written unless asked
    let quiet = DirectionSpec { write_vector: None, ..spec.clone() };
    let before = std::fs::read_dir(&out).unwrap().count();
    direction::run(Some(&model), None, &quiet, &go, &mut |_, _| {}).unwrap().unwrap();
    assert_eq!(std::fs::read_dir(&out).unwrap().count(), before);

    // factorized model: factor space is not a probe site, the projected space is `embed`
    let fm = tiny("tiny-qknorm-embfactor-sf");
    let factor = DirectionSpec { write_vector: Some(out.join("factor.json")), ..spec.clone() };
    let err = direction::run(Some(&fm), None, &factor, &go, &mut |_, _| {}).unwrap_err();
    assert!(err.to_string().contains("steer vector"), "{err}");
    assert!(!out.join("factor.json").exists());
    let no_write = DirectionSpec { write_vector: None, ..spec.clone() };
    let rep = direction::run(Some(&fm), None, &no_write, &go, &mut |_, _| {}).unwrap().unwrap();
    assert_eq!((rep.dim, rep.site.clone()), (fm.embedding_dim(), None));
    assert!(rep.unembed_top.is_none());
    let projected = DirectionSpec { space: Space::Embedding { projected: true }, write_vector: Some(out.join("proj.json")), ..spec.clone() };
    let rep = direction::run(Some(&fm), None, &projected, &go, &mut |_, _| {}).unwrap().unwrap();
    assert_eq!((rep.dim, rep.site.as_deref(), rep.space.as_str()), (fm.cfg.dim, Some("embed"), "embedding.projected"));
    assert!(rep.unembed_top.is_some() && out.join("proj.json").exists());

    // over a captured store: a stored row minus the mean, read through the final norm
    let docs = Fx::load("tiny-l1").docs();
    let sdir = tmp("direction-store");
    capture_all(&model, &docs, &["resid_post.3".to_string(), "final_norm".to_string()], &sdir, 2);
    let store = Store::open(&sdir).unwrap();
    let spec = DirectionSpec { space: Space::Store { site: "resid_post.3".into() }, terms: vec![Term::Row { row: 10, weight: 1.0 }, Term::Mean { weight: -1.0 }], write_vector: Some(out.join("store.json")), ..spec };
    let rep = direction::run(Some(&model), Some(&store), &spec, &go, &mut |_, _| {}).unwrap().unwrap();
    let mean = store.stats("resid_post.3").unwrap().mean;
    let r10 = store.row("resid_post.3", 10).unwrap();
    let want: Vec<f32> = r10.iter().zip(&mean).map(|(x, m)| (*x as f64 - m) as f32).collect();
    assert_eq!(rep.vector, want);
    assert_eq!(rep.site.as_deref(), Some("resid_post.3"));
    assert_eq!(rep.neighbors[0].index, 10, "the row itself is the nearest to (row - mean)");
    assert_eq!(rep.projection_hist.as_ref().unwrap().counts.iter().sum::<u64>(), 312);
    assert!(rep.unembed_top.is_some());
    assert_eq!(SteerVector::load(&out.join("store.json")).unwrap().model_sha256.as_deref(), Some("feedc0de"));
    for p in [out, sdir] {
        let _ = std::fs::remove_dir_all(p);
    }
}

#[test]
fn seeded_sampling_is_uniform_enough_and_order_free() {
    let a = latent::seeded_sample(1000, 100, 42);
    assert_eq!(a.len(), 100);
    assert!(a.windows(2).all(|w| w[0] < w[1]));
    assert_eq!(a, latent::seeded_sample(1000, 100, 42));
    assert_ne!(a, latent::seeded_sample(1000, 100, 43));
    assert_eq!(latent::seeded_sample(5, 100, 1), vec![0, 1, 2, 3, 4]);
    // each tenth of the range gets about a tenth of the sample
    let mut buckets = [0usize; 10];
    for i in latent::seeded_sample(100_000, 10_000, 9) {
        buckets[i / 10_000] += 1;
    }
    assert!(buckets.iter().all(|&b| (850..=1150).contains(&b)), "{buckets:?}");
}

/// On a real model when the default models root is there: a QAT capture is deterministic
/// across thread counts, and the numbers the lab would look at come out.
#[test]
fn real_model_capture_when_available() {
    let Some(root) = common::or_skip_root(tachibana::registry::resolve_root(None).map_err(|e| format!("no models root: {e:#}"))) else { return };
    let mut dirs: Vec<PathBuf> = match std::fs::read_dir(root.join("models")) {
        Ok(rd) => rd.flatten().map(|e| e.path()).filter(|p| p.join("model.safetensors").is_file()).collect(),
        Err(e) => {
            common::skip_root(format!("no models directory at {}: {e}", root.join("models").display()));
            return;
        }
    };
    dirs.sort();
    let Some(mdir) = dirs.first() else {
        common::skip_root(format!("no model under {}", root.join("models").display()));
        return;
    };
    let model = Arc::new(Model::load(mdir).unwrap());
    let sha = latent::sha256_file(&mdir.join("model.safetensors")).unwrap();
    assert_eq!(sha.len(), 64);
    // pseudo-documents of token IDs (no tokenizer needed)
    let docs: Vec<Doc> = (0..24u32).map(|i| Doc::new(format!("d{i}"), (0..96u32).map(|p| 288 + (i * 131 + p * 17 + p * p) % (model.cfg.vocab_size as u32 - 288)).collect())).collect();
    let sites: Vec<String> = Site::residual_stream(&model.cfg).into_iter().map(site_name).collect();
    let mut spec = CaptureSpec::new(&sites.iter().map(String::as_str).collect::<Vec<_>>(), PositionRule::Stride { n: 4 });
    spec.quant = QuantMode::N64.into();
    let (a, b) = (tmp("real-1"), tmp("real-n"));
    spec.threads = 1;
    let t0 = std::time::Instant::now();
    let r1 = capture::run(&model, Some(&sha), &docs, &spec, &a, &AtomicBool::new(false), &mut |_| {}).unwrap().unwrap();
    let one = t0.elapsed().as_secs_f64();
    spec.threads = 0;
    let t0 = std::time::Instant::now();
    let rn = capture::run(&model, Some(&sha), &docs, &spec, &b, &AtomicBool::new(false), &mut |_| {}).unwrap().unwrap();
    let many = t0.elapsed().as_secs_f64();
    assert_eq!(dir_files(&a), dir_files(&b));
    let store = Store::open(&b).unwrap();
    assert!(!store.meta.exact);
    let go = AtomicBool::new(false);
    let st = stats::run(&store, &StatsSpec::default(), &go, &mut |_, _| {}).unwrap().unwrap();
    let last = st.sites.last().unwrap();
    println!(
        "{}: {} rows x {} sites, {} tokens stepped; 1 thread {:.2}s, {} threads {:.2}s; last layer: mean norm {:.2}, participation ratio {:.1} of {}, top eigenvalue share {:.3}, mean pairwise cosine {:.3}",
        model.id,
        rn.rows,
        sites.len(),
        r1.tokens_stepped,
        one,
        rn.threads,
        many,
        last.norm_mean,
        last.participation_ratio.unwrap_or(0.0),
        last.dim,
        last.top_eigenvalue_share.unwrap_or(0.0),
        last.mean_pairwise_cosine.unwrap_or(0.0)
    );
    println!("  norm growth: {}", st.norm_growth.iter().map(|g| format!("{} {:.2}", g.site, g.norm_mean)).collect::<Vec<_>>().join(" → "));
    let t0 = std::time::Instant::now();
    let pca = project::run(&store, &ProjectSpec::new(&sites[sites.len() - 1]), &go, &mut |_, _| {}).unwrap().unwrap();
    println!("  PCA of {} (d = {}): {:.2}s, first two components explain {:.1}%", pca.site, pca.dim, t0.elapsed().as_secs_f64(), 100.0 * (pca.explained[0] + pca.explained[1]));
    for p in [a, b] {
        let _ = std::fs::remove_dir_all(p);
    }
}

// ---- one site surface: stored files and the extended sites -----------------------------------

/// The documents `tests/fixtures/latent/store-v1` and `tests/fixtures/steer/vectors-v1`
/// were made from.
fn stored_docs() -> Vec<Doc> {
    [vec![1u32, 40, 41, 300, 77], vec![1, 50, 51, 52], vec![1, 90, 91, 92, 93, 94]].into_iter().enumerate().map(|(i, d)| Doc::new(format!("doc{i}"), d)).collect()
}

/// A store written before the tools shared the engine's site parser (on `tiny-l1`: `embed`,
/// `resid_post.1`, `ffn_hidden.0`, last positions) opens and reads through every accessor,
/// and the same capture today writes the same files.
#[test]
fn a_store_written_before_the_site_change_still_loads() {
    let dir = crate_dir().join("tests/fixtures/latent/store-v1");
    let store = Store::open(&dir).unwrap();
    assert_eq!((store.meta.schema.as_str(), store.meta.model_id.as_str(), store.meta.rows, store.meta.docs), ("lain-eval/latent-store/v1", "tiny-l1", 3, 3));
    assert_eq!(store.meta.sites.iter().map(|s| s.site.as_str()).collect::<Vec<_>>(), ["embed", "resid_post.1", "ffn_hidden.0"]);
    let model = tiny("tiny-l1");
    for meta in &store.meta.sites {
        // the stored name is a name of the one grammar, and names itself
        let site = parse_site(&meta.site).unwrap();
        assert_eq!(site_name(site), meta.site);
        assert_eq!(site_dim(&model, site).unwrap(), meta.dim);
        assert_eq!(store.site(&meta.site).unwrap(), meta);
        assert_eq!(read_all(&store, &meta.site).len(), meta.rows * meta.dim);
        assert_eq!(store.row(&meta.site, 2).unwrap().len(), meta.dim);
        let st = store.stats(&meta.site).unwrap();
        assert_eq!((st.site.as_str(), st.rows, st.mean.len()), (meta.site.as_str(), 3, meta.dim));
    }
    assert_eq!(store.index().unwrap(), vec![IndexRow { doc: 0, pos: 4, token: 77, row: 0 }, IndexRow { doc: 1, pos: 3, token: 52, row: 1 }, IndexRow { doc: 2, pos: 5, token: 94, row: 2 }]);
    assert_eq!(store.doc_ids().unwrap(), ["doc0", "doc1", "doc2"]);
    assert_eq!(store.covariance("embed").unwrap().len(), 64 * 64);
    assert!(store.covariance("ffn_hidden.0").unwrap_err().to_string().contains("without a covariance"));
    assert!(store.site("head_out.0.0").unwrap_err().to_string().contains("the store has no site"));
    assert!(store.site("nope").unwrap_err().to_string().contains("unknown site"));
    // the tools that read a store take it
    let go = AtomicBool::new(false);
    let st = stats::run(&store, &StatsSpec { sites: Vec::new(), cosine_sample: 3, seed: 0, near_constant_rel: 1e-6 }, &go, &mut |_, _| {}).unwrap().unwrap();
    assert_eq!(st.sites.len(), 3);
    assert_eq!(st.norm_growth.iter().map(|n| n.site.as_str()).collect::<Vec<_>>(), ["embed", "resid_post.1"]);
    let near = neighbors::run(Some(&model), Some(&store), &NeighborSpec { space: Space::Store { site: "resid_post.1".into() }, query: Query::Prompt { tokens: vec![1, 40, 41, 300, 77], pos: None }, metric: Metric::Cosine, k: 1, quant: QuantPlan::FP32, exclude_query: false }, &go, &mut |_, _| {}).unwrap().unwrap();
    assert_eq!(near.neighbors[0].index, 0, "the first document's last position is its own nearest row");

    // the same capture today: the same files, the index, the document list and the meta
    // equal as written (meta.json apart from the tool version), the float payloads to 1e-5
    // of the file's largest value (on the machine that wrote the store they are bit for bit
    // the same; another platform's libm may move a last bit)
    let floats = |name: &str, bytes: &[u8]| -> Vec<f64> {
        if name.ends_with(".f32") {
            bytes.chunks_exact(4).map(|b| f32::from_le_bytes(b.try_into().unwrap()) as f64).collect()
        } else if name.ends_with(".f64") {
            bytes.chunks_exact(8).map(|b| f64::from_le_bytes(b.try_into().unwrap())).collect()
        } else {
            let st: latent::SiteStats = serde_json::from_slice(bytes).unwrap();
            let mut v = st.mean.clone();
            v.extend(&st.variance);
            v.extend([st.norm_mean, st.norm_min, st.norm_max]);
            v.extend(st.norm_hist.counts.iter().map(|c| *c as f64));
            v
        }
    };
    let out = tmp("store-v1-again");
    let mut spec = CaptureSpec::new(&["embed", "resid_post.1", "ffn_hidden.0"], PositionRule::Last);
    spec.threads = 1;
    spec.covariance_max_dim = 64;
    capture::run(&model, Some("feedc0de"), &stored_docs(), &spec, &out, &go, &mut |_| {}).unwrap().unwrap();
    let (old, new) = (dir_files(&dir), dir_files(&out));
    assert_eq!(old.iter().map(|f| &f.0).collect::<Vec<_>>(), new.iter().map(|f| &f.0).collect::<Vec<_>>());
    for ((name, a), (_, b)) in old.iter().zip(&new) {
        if name == "meta.json" {
            let mut again = Store::open(&out).unwrap().meta;
            again.tool = store.meta.tool.clone();
            assert_eq!(again, store.meta);
        } else if name.ends_with(".jsonl") {
            assert!(a == b, "{name} differs from the store written before the change");
        } else {
            let (x, y) = (floats(name, a), floats(name, b));
            let scale = x.iter().fold(0f64, |m, v| m.max(v.abs()));
            assert!(x.len() == y.len() && x.iter().zip(&y).all(|(p, q)| (p - q).abs() <= 1e-5 * scale), "{name} differs from the store written before the change");
        }
    }
    let _ = std::fs::remove_dir_all(out);

    // the steer-vector files `latent_direction` wrote then
    for (file, site, sha) in [("direction-store.json", "resid_post.1", Some("feedc0de")), ("direction-embedding.json", "embed", None)] {
        let v = SteerVector::load(&crate_dir().join("tests/fixtures/steer/vectors-v1").join(file)).unwrap();
        assert_eq!((v.schema.as_str(), v.site.as_str(), v.dim, v.model_sha256.as_deref()), (STEER_VECTOR_SCHEMA, site, 64, sha), "{file}");
        assert!(parse_site(&v.site).is_some());
    }
}

/// The extended sites with one width at every position are captured as rows, and each row
/// is what a probe sees there; the others are refused with the reason.
#[test]
fn extended_sites_are_stored_as_the_probe_sees_them() {
    let go = AtomicBool::new(false);
    let mut stored = Vec::new();
    for name in ["tiny-l1", "tiny-moe-nobias", "tiny-blocksparse-anchor", "tiny-qknorm-embfactor-sf", "tiny-p2-siliconmax"] {
        let model = tiny(name);
        let cfg = &model.cfg;
        // every extended site the model has is storable, except a routed expert's
        let mut sites: Vec<ExtSite> = Vec::new();
        for s in ExtSite::all(cfg) {
            match s {
                ExtSite::ExpertGained(..) => assert!(site_dim(&model, s).unwrap_err().to_string().contains("router picked the expert"), "{name}: {}", s.label()),
                _ => {
                    assert!(site_dim(&model, s).unwrap() > 0, "{name}: {}", s.label());
                    // one of each kind per layer is enough to store
                    if !sites.iter().any(|o| o.layer() == s.layer() && std::mem::discriminant(o) == std::mem::discriminant(&s)) && s.layer() < 2 {
                        sites.push(s);
                    }
                }
            }
        }
        let names: Vec<String> = sites.iter().map(|s| s.label()).chain(["resid_post.0".to_string()]).collect();
        let docs: Vec<Doc> = stored_docs();
        let dir = tmp(&format!("ext-{name}"));
        let rep = capture_all(&model, &docs, &names, &dir, 2);
        assert_eq!(rep.sites.iter().map(|s| s.site.clone()).collect::<Vec<_>>(), names);
        let store = Store::open(&dir).unwrap();
        let index = store.index().unwrap();
        for s in &sites {
            let dim = site_dim(&model, *s).unwrap();
            let rows = read_all(&store, &s.label());
            assert_eq!(rows.len(), index.len() * dim);
            let mut nonzero = false;
            for (d, doc) in docs.iter().enumerate() {
                let mut sess = Session::new(model.clone(), QuantMode::FP32);
                sess.set_probe(Some(Probe::capture_ext([*s])));
                let traces = sess.trace_tokens(&doc.tokens);
                for ix in index.iter().filter(|ix| ix.doc as usize == d) {
                    let want = traces[ix.pos as usize].get_ext(*s).unwrap_or_else(|| panic!("{name}: {} not visited at {}", s.label(), ix.pos));
                    assert_eq!(want.len(), dim, "{name}: {}", s.label());
                    let got = &rows[ix.row as usize * dim..(ix.row as usize + 1) * dim];
                    assert!(got.iter().zip(want).all(|(a, b)| a.to_bits() == b.to_bits()), "{name}: {} row {} is not the probe's capture", s.label(), ix.row);
                    nonzero |= got.iter().any(|v| *v != 0.0);
                }
            }
            assert!(nonzero, "{name}: {} stored only zeros", s.label());
            if !stored.contains(&tachibana::trace::site::pattern_of((*s).into())) {
                stored.push(tachibana::trace::site::pattern_of((*s).into()));
            }
        }
        // a prompt is looked up in a store of an extended site as in any other
        let head = sites.iter().find(|s| matches!(s, ExtSite::HeadOut(..))).unwrap().label();
        let near = neighbors::run(Some(&model), Some(&store), &NeighborSpec { space: Space::Store { site: head.clone() }, query: Query::Prompt { tokens: docs[1].tokens.clone(), pos: Some(2) }, metric: Metric::Cosine, k: 1, quant: QuantPlan::FP32, exclude_query: false }, &go, &mut |_, _| {}).unwrap().unwrap();
        let hit = index[near.neighbors[0].index];
        assert_eq!((hit.doc, hit.pos), (1, 2), "{name}: {head}");
        // a head-output direction is written as a steer vector at that site
        let file = dir.join("head.json");
        let spec = DirectionSpec { space: Space::Store { site: head.clone() }, terms: vec![Term::Row { row: 0, weight: 1.0 }, Term::Mean { weight: -1.0 }], metric: Metric::Cosine, k: 1, lens_top: 1, hist_bins: 4, quant: QuantPlan::FP32, write_vector: Some(file.clone()), label: None };
        let rep = direction::run(Some(&model), Some(&store), &spec, &go, &mut |_, _| {}).unwrap().unwrap();
        assert!(rep.site.is_none() && rep.unembed_top.is_none(), "a head output is not read by the logit lens");
        let v = SteerVector::load(&file).unwrap();
        assert_eq!((v.site.as_str(), v.dim), (head.as_str(), cfg.head_dim()));
        let _ = std::fs::remove_dir_all(dir);
    }
    stored.sort_unstable();
    assert_eq!(stored, ["expert_gates.L", "ffn_gained.L", "head_out.L.H", "sparse_mask.L"], "the fixture models store every storable extended kind");

    // refusals, by reason
    let dense = tiny("tiny-l1");
    let moe = tiny("tiny-moe-logitbias-sf-bf8"); // a MoE without a shared expert
    for (m, site, reason) in [
        (&moe, "expert_gained.0.1", "router picked the expert"),
        (&dense, "lora_delta.0.q", "LoRA adapter"),
        (&dense, "expert_gates.0", "MoE only"),
        (&dense, "sparse_mask.0", "block-sparse"),
        (&moe, "ffn_gained.0", "does not visit"),
        (&dense, "head_out.0.99", "query heads"),
        (&dense, "head_out.99.0", "layers"),
        (&dense, "attn.0.0", "cannot be stored"),
        (&dense, "nope.1", "unknown site \"nope.1\""),
    ] {
        let spec = CaptureSpec::new(&[site], PositionRule::Last);
        let dir = tmp("ext-refused");
        let err = capture::run(m, None, &stored_docs(), &spec, &dir, &go, &mut |_| {}).unwrap_err().to_string();
        assert!(err.contains(reason), "{site}: {err}");
        assert!(!dir.exists(), "{site}: a refused capture writes nothing");
    }
}
