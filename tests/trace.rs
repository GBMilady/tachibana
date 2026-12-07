//! Residual stream tracing (`tachibana::trace`) against the PyTorch reference.
//!
//! `tools/gen_trace_fixtures.py <reference dir> tests/fixtures/trace` writes, for three
//! tiny fixture models in FP32, what forward hooks on `reference/lain_model.py` see: lens
//! log-probs, DLA component logits, attention weights and the metric after each activation
//! patch. The tiny models need no tokenizer and no models root. One test also runs on a
//! real model when the default root is present (`$LAIN_MODELS_ROOT`, else
//! the crate's `library/`); without it that test prints a `SKIP(models-root)` line, or fails
//! under `TACHIBANA_REQUIRE_ROOT=1`.

mod common;

use tachibana::model::{AnySite, Edit, EditOp, ExtSite, Model, Probe, QuantMode, QuantPlan, Session, Site, When};
use tachibana::registry::resolve_root;
use tachibana::trace::attn::{self, AttnSpec};
use tachibana::trace::dla::{self, DlaSpec};
use tachibana::trace::lens::{self, LensSpec};
use tachibana::trace::patch::{self, Metric, PatchSpec};
use tachibana::trace::site::{self, UncheckedEdit};
use tachibana::trace::{parse_site, Progress, TraceError};
use safetensors::{Dtype, SafeTensors};
use serde_json::Value;
use std::path::{Path, PathBuf};
use std::sync::atomic::AtomicBool;
use std::sync::Arc;

const TINY: [&str; 3] = ["tiny-p2-siliconmax", "tiny-untied-parallel-t3qk", "tiny-qknorm-embfactor-sf"];

fn fixtures() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures")
}

fn tiny(name: &str) -> Arc<Model> {
    Arc::new(Model::load(&fixtures().join("tiny").join(name)).unwrap_or_else(|e| panic!("{name}: {e:#}")))
}

struct Fx {
    bytes: Vec<u8>,
    meta: Value,
}

impl Fx {
    fn load(name: &str) -> Self {
        let dir = fixtures().join("trace");
        let bytes = std::fs::read(dir.join(format!("{name}.safetensors"))).unwrap_or_else(|e| panic!("{name}: {e} (run tools/gen_trace_fixtures.py)"));
        let meta = serde_json::from_str(&std::fs::read_to_string(dir.join(format!("{name}.json"))).unwrap()).unwrap();
        Self { bytes, meta }
    }
    fn f32s(&self, key: &str) -> (Vec<f32>, Vec<usize>) {
        let st = SafeTensors::deserialize(&self.bytes).unwrap();
        let t = st.tensor(key).unwrap_or_else(|_| panic!("fixture has no {key}"));
        assert_eq!(t.dtype(), Dtype::F32, "{key}");
        (t.data().chunks_exact(4).map(|b| f32::from_le_bytes(b.try_into().unwrap())).collect(), t.shape().to_vec())
    }
    fn ids(&self, key: &str) -> Vec<u32> {
        let st = SafeTensors::deserialize(&self.bytes).unwrap();
        let t = st.tensor(key).unwrap_or_else(|_| panic!("fixture has no {key}"));
        assert_eq!(t.dtype(), Dtype::I64, "{key}");
        t.data().chunks_exact(8).map(|b| i64::from_le_bytes(b.try_into().unwrap()) as u32).collect()
    }
}

fn no_cancel() -> AtomicBool {
    AtomicBool::new(false)
}

fn quiet() -> impl FnMut(Progress) {
    |_| {}
}

fn strings(v: &Value) -> Vec<String> {
    v.as_array().unwrap().iter().map(|x| x.as_str().unwrap().to_string()).collect()
}

#[test]
fn lens_matches_reference_hooks() {
    for name in TINY {
        let model = tiny(name);
        let fx = Fx::load(name);
        let tokens = fx.ids("tokens");
        let r = lens::run(&model, &LensSpec::new(tokens.clone()), &no_cancel(), &mut quiet()).unwrap();
        assert_eq!(r.header.schema, "lain-eval/trace-lens/v1");
        assert!(r.header.exact);
        assert_eq!(r.depth, strings(&fx.meta["lens_depth"]), "{name}: depths");
        assert_eq!(r.header.sites, r.depth);
        assert_eq!(r.targets, fx.ids("lens_targets"), "{name}: targets");
        let (want, shape) = fx.f32s("lens_target_logprob");
        let top1 = fx.ids("lens_top1");
        let t = tokens.len();
        assert_eq!(shape, vec![r.depth.len(), t]);
        let mut worst = 0f32;
        for (d, row) in r.cells.iter().enumerate() {
            assert_eq!(row.len(), t);
            for (p, cell) in row.iter().enumerate() {
                let w = want[d * t + p];
                worst = worst.max((cell.target_logprob - w).abs());
                // the reference's top token is ours, or tied with it to float precision
                let ref_top = top1[d * t + p];
                assert!(cell.top[0].id == ref_top || cell.top.iter().any(|x| x.id == ref_top && (x.logprob - cell.top[0].logprob).abs() < 1e-4), "{name} {} pos {p}: top {} vs reference {ref_top}", r.depth[d], cell.top[0].id);
                assert!(cell.entropy >= 0.0 && cell.kl_to_final >= 0.0 && cell.top.len() == 5);
                assert!(cell.top.windows(2).all(|w| w[0].logprob >= w[1].logprob));
            }
        }
        assert!(worst < 1e-4, "{name}: lens target log-prob off by {worst}");
        // A4: the last depth is the model's own distribution
        let last = r.cells.last().unwrap();
        assert!(last.iter().all(|c| c.kl_to_final == 0.0), "{name}: resid_post of the last layer must equal the final logits");
        assert_eq!(last[t - 1].target_rank, 0, "the last position is scored against the model's own top token");
        assert!(r.summary.first_layer_top1.iter().all(|&l| l < model.cfg.n_layers));
        println!("lens {name}: {} depths x {t} positions, worst |Δ target logprob| {worst:.1e}", r.depth.len());
    }
}

#[test]
fn lens_depths_and_positions() {
    let model = tiny("tiny-untied-parallel-t3qk");
    let fx = Fx::load("tiny-untied-parallel-t3qk");
    // a parallel block has no stream between attention and FFN, asked for or not
    let r = lens::run(&model, &LensSpec::new(fx.ids("tokens")), &no_cancel(), &mut quiet()).unwrap();
    assert!(r.depth.iter().all(|d| !d.starts_with("resid_mid")));
    let model = tiny("tiny-p2-siliconmax");
    let fx = Fx::load("tiny-p2-siliconmax");
    let mut spec = LensSpec::new(fx.ids("tokens"));
    spec.positions = Some(vec![27, 3]);
    spec.include_mid = false;
    spec.k = 2;
    let r = lens::run(&model, &spec, &no_cancel(), &mut quiet()).unwrap();
    assert_eq!(r.positions, vec![27, 3]);
    assert_eq!(r.depth.len(), 1 + model.cfg.n_layers);
    assert!(r.cells.iter().all(|row| row.len() == 2 && row.iter().all(|c| c.top.len() == 2)));
    assert_eq!(r.targets[1], spec.tokens[4]);
}

#[test]
fn dla_matches_reference_hooks() {
    for name in TINY {
        let model = tiny(name);
        let fx = Fx::load(name);
        let tokens = fx.ids("tokens");
        for (ci, case) in fx.meta["dla"].as_array().unwrap().iter().enumerate() {
            let mut spec = DlaSpec::new(tokens.clone());
            spec.position = Some(case["position"].as_u64().unwrap() as usize);
            spec.target = Some(case["target"].as_u64().unwrap() as u32);
            spec.baseline = case["baseline"].as_u64().map(|b| b as u32);
            let r = dla::run(&model, &spec, &no_cancel(), &mut quiet()).unwrap();
            let names: Vec<String> = r.components.iter().map(|c| c.name.clone()).collect();
            assert_eq!(names, strings(&case["names"]), "{name} case {ci}: components");
            let (want, _) = fx.f32s(&format!("dla{ci}_logits"));
            let mut worst = 0f32;
            for (c, w) in r.components.iter().zip(&want) {
                worst = worst.max((c.logit - w).abs());
            }
            assert!(worst < 1e-4, "{name} case {ci}: component logit off by {worst}");
            assert!((r.logit as f64 - case["logit"].as_f64().unwrap()).abs() < 1e-4);
            assert!(r.residual_error.abs() < 1e-4, "{name} case {ci}: components sum to {} but the logit is {}", r.sum, r.logit);
            let scale = case["frozen_norm_scale"].as_f64().unwrap();
            assert!((r.frozen_norm_scale as f64 - scale).abs() < 1e-5 * scale);
            let shares: f32 = r.components.iter().map(|c| c.share.abs()).sum();
            assert!((shares - 1.0).abs() < 1e-4);
            if model.cfg.is_moe() {
                let experts: Vec<_> = r.components.iter().filter(|c| c.kind == "expert").collect();
                assert_eq!(experts.len(), model.cfg.n_layers * model.cfg.n_experts_active);
                for l in 0..model.cfg.n_layers {
                    let g: f32 = experts.iter().filter(|c| c.layer == Some(l)).map(|c| c.gate.unwrap()).sum();
                    assert!((g - 1.0).abs() < 1e-5, "gates of layer {l} sum to {g}");
                }
            }
            println!("dla {name} case {ci}: {} components, worst |Δ logit| {worst:.1e}, residual error {:.1e}", names.len(), r.residual_error);
        }
    }
}

/// The completeness identity on every tiny fixture, no torch needed: the components sum to
/// the logit, in FP32 and with every N64 quantization on (the residual stream itself is
/// never rounded, and the expert split keeps its rounding remainder as a component).
#[test]
fn dla_components_sum_to_the_logit_on_every_tiny_model() {
    let mut dirs: Vec<PathBuf> = std::fs::read_dir(fixtures().join("tiny")).unwrap().flatten().map(|e| e.path()).filter(|p| p.is_dir()).collect();
    dirs.sort();
    assert!(dirs.len() >= 12);
    let mut worst = 0f32;
    for dir in dirs {
        let model = Arc::new(Model::load(&dir).unwrap());
        let v = model.cfg.vocab_size as u32;
        let tokens: Vec<u32> = (0..20u32).map(|i| (i * 37 + 11) % v).collect();
        for plan in [QuantPlan::FP32, QuantPlan::N64] {
            for (position, split) in [(19usize, true), (7, true), (19, false)] {
                let mut spec = DlaSpec::new(tokens.clone());
                spec.common.quant = plan;
                spec.position = Some(position);
                spec.split_experts = split;
                spec.baseline = Some(3);
                let r = dla::run(&model, &spec, &no_cancel(), &mut quiet()).unwrap();
                assert!(r.components.iter().all(|c| c.logit.is_finite()));
                assert!(r.residual_error.abs() < 1e-4, "{} {} pos {position} split {split}: sum {} vs logit {}", model.id, plan.label(), r.sum, r.logit);
                assert_eq!(r.header.exact, plan == QuantPlan::FP32);
                if plan == QuantPlan::FP32 {
                    assert!(r.components.iter().all(|c| c.kind != "remainder"), "{}: an FP32 split leaves no remainder", model.id);
                }
                worst = worst.max(r.residual_error.abs());
            }
        }
    }
    println!("dla completeness: worst |sum - logit| {worst:.1e} over 12 tiny models, FP32 and N64");
}

fn check_patterns(name: &str, key: &str, model: &Arc<Model>, tokens: Vec<u32>, fx: &Fx) {
    let (want, shape) = fx.f32s(key);
    let t = tokens.len();
    let (nl, nh) = (model.cfg.n_layers, model.cfg.n_heads);
    assert_eq!(shape, vec![nl, nh, t, t], "{name} {key}");
    let r = attn::run(model, &AttnSpec::new(tokens), &no_cancel(), &mut quiet()).unwrap();
    assert_eq!(r.header.schema, "lain-eval/trace-attn/v1");
    assert_eq!((r.layers.len(), r.head_ids.len()), (nl, nh));
    let mut worst = 0f32;
    let mut windowed = 0;
    for l in 0..nl {
        assert_eq!(r.window[l], model.cfg.layer_window(l));
        for h in 0..nh {
            for q in 0..t {
                let row = &r.patterns[l][h][q];
                assert_eq!(row.len(), q + 1);
                let total: f32 = row.iter().sum();
                assert!((total - 1.0).abs() < 1e-4, "{name} layer {l} head {h} query {q}: weights sum to {total}");
                for key_pos in 0..t {
                    let w = want[((l * nh + h) * t + q) * t + key_pos];
                    let got = if key_pos <= q { row[key_pos] } else { 0.0 };
                    worst = worst.max((got - w).abs());
                }
                // outside a sliding window there is no weight at all
                if r.window[l] > 0 && q + 1 > r.window[l] {
                    windowed += 1;
                    assert!(row[..q + 1 - r.window[l]].iter().all(|&x| x == 0.0));
                }
            }
        }
    }
    assert!(worst < 1e-5, "{name} {key}: attention weights off by {worst}");
    let kv_mul = nh / model.cfg.n_kv_heads;
    for s in &r.heads {
        assert_eq!(s.kv_head, s.head / kv_mul);
        assert_eq!(s.max_key.len(), t);
        assert!(s.max_key.iter().enumerate().all(|(q, &k)| k <= q));
        assert!((0.0..=1.0001).contains(&s.self_score) && (0.0..=1.0001).contains(&s.prev_token_score) && s.entropy_mean >= 0.0);
        let sliding = model.cfg.layer_window(s.layer) > 0 && t > model.cfg.layer_window(s.layer);
        assert!(s.bos_score.is_some(), "position 0 is in the window of the first queries");
        if !sliding {
            assert!(s.bos_score.unwrap() >= 1.0 / t as f32 - 1e-6, "query 0 puts all its weight on position 0");
        }
    }
    println!("attn {name} {key}: {nl}x{nh} heads, {t} tokens, worst |Δ| {worst:.1e}, {windowed} windowed rows");
}

#[test]
fn attention_patterns_match_reference() {
    for name in TINY {
        let model = tiny(name);
        let fx = Fx::load(name);
        check_patterns(name, "attn", &model, fx.ids("tokens"), &fx);
        // 44 tokens: the 32-token sliding window is engaged on the sliding layers
        assert!(model.cfg.kv_sliding_window == 32);
        check_patterns(name, "attn_long", &model, fx.ids("attn_long_tokens"), &fx);
    }
}

/// The assumptions the tools lean on, checked on the engine directly: `unembed` on the last
/// layer's stream is the step's logits bit for bit (tied, factorized and untied heads, FP32
/// and N64), and the main FFN plus the Q4 anchor rebuild a dense layer's FFN output.
#[test]
fn engine_contracts_the_tools_rely_on() {
    use tachibana::model::{Probe, Session};
    for name in TINY {
        let model = tiny(name);
        let fx = Fx::load(name);
        let tokens = fx.ids("tokens");
        let last = Site::ResidPost(model.cfg.n_layers - 1);
        for plan in [QuantPlan::FP32, QuantPlan::N64] {
            let mut s = Session::with_plan(model.clone(), plan, tokens.len().max(model.capacity()));
            s.set_probe(Some(Probe::capture([last, Site::Logits])));
            for trace in s.trace_tokens(&tokens) {
                let lens = model.unembed(plan, trace.get(last).unwrap());
                let logits = trace.get(Site::Logits).unwrap();
                assert!(lens.iter().zip(logits).all(|(a, b)| a.to_bits() == b.to_bits()), "{name} {}: unembed(resid_post.last) != logits at {}", plan.label(), trace.pos);
            }
        }
    }
    // dense anchor split
    let model = tiny("tiny-qknorm-embfactor-sf");
    let tokens = Fx::load("tiny-qknorm-embfactor-sf").ids("tokens");
    let mut spec = DlaSpec::new(tokens);
    let whole = dla::run(&model, &spec, &no_cancel(), &mut quiet()).unwrap();
    spec.split_anchor = true;
    let parts = dla::run(&model, &spec, &no_cancel(), &mut quiet()).unwrap();
    assert!(parts.residual_error.abs() < 1e-4);
    for l in 0..model.cfg.n_layers {
        let get = |r: &dla::DlaReport, n: String| r.components.iter().find(|c| c.name == n).unwrap_or_else(|| panic!("no component {n}")).logit;
        let sum = get(&parts, format!("ffn_main.{l}")) + get(&parts, format!("anchor.{l}"));
        assert!((sum - get(&whole, format!("ffn_out.{l}"))).abs() < 1e-4, "layer {l}: main + anchor != ffn_out");
    }
    // asking for the anchor split on a model without an anchor changes nothing
    let model = tiny("tiny-untied-parallel-t3qk");
    let mut spec = DlaSpec::new(Fx::load("tiny-untied-parallel-t3qk").ids("tokens"));
    spec.split_anchor = true;
    let r = dla::run(&model, &spec, &no_cancel(), &mut quiet()).unwrap();
    assert!(r.components.iter().all(|c| c.kind != "anchor" && c.kind != "main"));
}

#[test]
fn attention_selection_rules() {
    let model = tiny("tiny-qknorm-embfactor-sf");
    let v = model.cfg.vocab_size as u32;
    let long: Vec<u32> = (0..(attn::MAX_UNSELECTED_TOKENS as u32 + 1)).map(|i| (i * 13 + 5) % v).collect();
    let err = attn::run(&model, &AttnSpec::new(long.clone()), &no_cancel(), &mut quiet()).unwrap_err();
    assert!(matches!(&err, TraceError::Invalid(m) if m.contains("select layers")), "{err}");
    let mut spec = AttnSpec::new(long.clone());
    spec.layers = Some(vec![2]);
    spec.heads = Some(vec![3, 1, 3]);
    let r = attn::run(&model, &spec, &no_cancel(), &mut quiet()).unwrap();
    assert_eq!((r.layers.clone(), r.head_ids.clone()), (vec![2], vec![1, 3]));
    assert_eq!(r.patterns.len(), 1);
    assert_eq!(r.patterns[0].len(), 2);
    assert_eq!(r.patterns[0][0].len(), long.len());
    assert_eq!(r.header.sites, vec!["attn.2.1", "attn.2.3"]);
    // summaries only: allowed at any length
    let mut spec = AttnSpec::new(long);
    spec.include_patterns = false;
    let r = attn::run(&model, &spec, &no_cancel(), &mut quiet()).unwrap();
    assert!(r.patterns.is_empty());
    assert_eq!(r.heads.len(), model.cfg.n_layers * model.cfg.n_heads);
    let mut spec = AttnSpec::new(vec![1, 2, 3]);
    spec.layers = Some(vec![99]);
    assert!(attn::run(&model, &spec, &no_cancel(), &mut quiet()).is_err());
}

/// Activation patching against a hook that overwrites one site at one position of the
/// corrupt run on the reference's full-sequence forward. A patch at an early position only
/// reaches the last position's logits through the K/V that position wrote, so this is also
/// the proof that an edit lands before the cache write.
#[test]
fn patching_matches_reference_hooks() {
    for name in TINY {
        let model = tiny(name);
        let fx = Fx::load(name);
        let meta = &fx.meta["patch"];
        let sites = strings(&meta["sites"]);
        let metric = Metric::LogitDiff { a: meta["a"].as_u64().unwrap() as u32, b: meta["b"].as_u64().unwrap() as u32 };
        let mut spec = PatchSpec::new(fx.ids("tokens"), fx.ids("corrupt_tokens"), metric);
        spec.sites = Some(sites.clone());
        spec.threads = 4;
        let r = patch::run(&model, &spec, &no_cancel(), &mut quiet()).unwrap();
        assert_eq!(r.header.schema, "lain-eval/trace-patch/v1");
        assert_eq!(r.patched, sites);
        let t = spec.clean.len();
        assert!((r.clean as f64 - meta["clean"].as_f64().unwrap()).abs() < 1e-4);
        assert!((r.corrupt as f64 - meta["corrupt"].as_f64().unwrap()).abs() < 1e-4);
        let (want, shape) = fx.f32s("patch_metric");
        assert_eq!(shape, vec![sites.len(), t]);
        let (mut worst, mut worst_at) = (0f32, String::new());
        let mut early = 0f32;
        for (si, row) in r.patched_metric.iter().enumerate() {
            for (p, &m) in row.iter().enumerate() {
                let d = (m - want[si * t + p]).abs();
                if d > worst {
                    worst = d;
                    worst_at = format!("{} @ {p}", sites[si]);
                }
                if p + 1 < t {
                    early = early.max((m - r.corrupt).abs());
                }
            }
        }
        assert!(worst < 1e-4, "{name}: patched metric off by {worst} at {worst_at}");
        assert!(early > 1e-3, "{name}: patches before the last position must move the metric (through the KV cache)");
        // normalized effect and ranking
        let gap = r.clean - r.corrupt;
        assert!(!r.degenerate);
        for (si, row) in r.effect.iter().enumerate() {
            for (p, &e) in row.iter().enumerate() {
                assert!((e - (r.patched_metric[si][p] - r.corrupt) / gap).abs() < 1e-3);
            }
        }
        assert_eq!(r.top.len(), 10);
        assert!(r.top.windows(2).all(|w| w[0].effect.abs() >= w[1].effect.abs()));
        // patching the whole stream at the last position restores the clean run there
        let last_layer = format!("resid_post.{}", model.cfg.n_layers - 1);
        let si = sites.iter().position(|s| *s == last_layer).unwrap();
        assert!((r.effect[si][t - 1] - 1.0).abs() < 1e-3, "{name}: {last_layer} at the last position gives effect {}", r.effect[si][t - 1]);
        assert_eq!(r.steps, sites.len() * (0..t).map(|p| t - p).sum::<usize>());

        // the result does not depend on how the work is spread over threads
        spec.threads = 1;
        let single = patch::run(&model, &spec, &no_cancel(), &mut quiet()).unwrap();
        assert_eq!(single.patched_metric, r.patched_metric, "{name}: 1 thread vs 4");
        println!("patch {name}: {} sites x {t} positions, worst |Δ metric| {worst:.1e} ({worst_at}), clean {:.4} corrupt {:.4}", sites.len(), r.clean, r.corrupt);
    }
}

#[test]
fn patch_spec_rules() {
    let model = tiny("tiny-untied-parallel-t3qk");
    let fx = Fx::load("tiny-untied-parallel-t3qk");
    let (clean, corrupt) = (fx.ids("tokens"), fx.ids("corrupt_tokens"));
    let metric = Metric::TargetLogprob { token: 5 };
    let run = |f: &dyn Fn(&mut PatchSpec)| {
        let mut spec = PatchSpec::new(clean.clone(), corrupt.clone(), metric);
        f(&mut spec);
        patch::run(&model, &spec, &no_cancel(), &mut quiet())
    };
    // defaults: resid_pre, attn_out, ffn_out for every layer; positions filter
    let r = run(&|s| s.positions = Some(vec![20, 27])).unwrap();
    assert_eq!(r.patched.len(), 3 * model.cfg.n_layers);
    assert_eq!(r.positions, vec![20, 27]);
    assert!(r.patched_metric.iter().flatten().all(|m| m.is_finite() && *m <= 0.0), "log-probabilities");
    // a parallel block has no resid_mid
    let err = run(&|s| s.sites = Some(vec!["resid_mid.1".into()])).unwrap_err();
    assert!(matches!(&err, TraceError::Invalid(m) if m.contains("parallel")), "{err}");
    assert!(run(&|s| s.sites = Some(vec!["ffn_hidden.0".into()])).is_err());
    assert!(run(&|s| s.sites = Some(vec!["resid_pre.9".into()])).is_err());
    assert!(run(&|s| s.sites = Some(vec!["bogus".into()])).is_err());
    assert!(run(&|s| s.corrupt.pop().map(|_| ()).unwrap()).is_err(), "unequal lengths");
    assert!(run(&|s| s.positions = Some(vec![99])).is_err());
    assert!(run(&|s| s.metric = Metric::TargetLogprob { token: 9999 }).is_err());
    assert!(run(&|s| s.common.top_k = Some(2)).is_err(), "top_k on a dense model");
    // identical prompts: nothing to recover
    let mut spec = PatchSpec::new(clean.clone(), clean.clone(), metric);
    spec.positions = Some(vec![27]);
    let r = patch::run(&model, &spec, &no_cancel(), &mut quiet()).unwrap();
    assert!(r.degenerate && r.effect.iter().flatten().all(|&e| e == 0.0));
}

#[test]
fn cancel_progress_and_serde() {
    let model = tiny("tiny-p2-siliconmax");
    let fx = Fx::load("tiny-p2-siliconmax");
    let tokens = fx.ids("tokens");
    let stop = AtomicBool::new(true);
    assert_eq!(lens::run(&model, &LensSpec::new(tokens.clone()), &stop, &mut quiet()).unwrap_err(), TraceError::Cancelled);
    assert_eq!(dla::run(&model, &DlaSpec::new(tokens.clone()), &stop, &mut quiet()).unwrap_err(), TraceError::Cancelled);
    assert_eq!(attn::run(&model, &AttnSpec::new(tokens.clone()), &stop, &mut quiet()).unwrap_err(), TraceError::Cancelled);
    let pspec = PatchSpec::new(tokens.clone(), fx.ids("corrupt_tokens"), Metric::TargetLogprob { token: 1 });
    assert_eq!(patch::run(&model, &pspec, &stop, &mut quiet()).unwrap_err(), TraceError::Cancelled);

    // progress is monotonic and ends at the total
    let mut seen: Vec<(usize, usize)> = Vec::new();
    patch::run(&model, &pspec, &no_cancel(), &mut |p: Progress| seen.push((p.done, p.total))).unwrap();
    assert!(seen.windows(2).all(|w| w[0].0 <= w[1].0 && w[0].1 == w[1].1));
    assert_eq!(seen.last().map(|p| p.0), seen.last().map(|p| p.1));

    // specs read from minimal JSON; reports are JSON objects with their schema
    let spec: LensSpec = serde_json::from_str(r#"{"tokens":[1,2,3]}"#).unwrap();
    assert_eq!((spec.k, spec.include_mid, spec.common.quant), (5, true, QuantPlan::FP32));
    let spec: DlaSpec = serde_json::from_str(r#"{"tokens":[1,2,3],"quant":{"ffn":true},"top_k":2,"baseline":7}"#).unwrap();
    assert!(spec.common.quant.ffn && !spec.common.quant.attn && spec.common.top_k == Some(2) && spec.split_experts);
    let spec: PatchSpec = serde_json::from_str(r#"{"clean":[1,2],"corrupt":[1,3],"metric":{"kind":"logit_diff","a":4,"b":5}}"#).unwrap();
    assert_eq!(spec.metric, Metric::LogitDiff { a: 4, b: 5 });
    let r = dla::run(&model, &DlaSpec::new(tokens.clone()), &no_cancel(), &mut quiet()).unwrap();
    let v: Value = serde_json::to_value(&r).unwrap();
    assert_eq!(v["schema"], "lain-eval/trace-dla/v1");
    assert_eq!(v["model_id"], "tiny-p2-siliconmax");
    assert_eq!(v["exact"], true);
    assert_eq!(v["top_k"], 2);
    assert!(v["sites"].as_array().unwrap().iter().all(|s| parse_site(s.as_str().unwrap()).is_some()));
    assert!(v["components"][0]["name"] == "embed");
    let back: dla::DlaReport = serde_json::from_value(v).unwrap();
    assert_eq!(back, r);

    // bad inputs
    assert!(lens::run(&model, &LensSpec::new(vec![]), &no_cancel(), &mut quiet()).is_err());
    assert!(lens::run(&model, &LensSpec::new(vec![99999]), &no_cancel(), &mut quiet()).is_err());
    let mut spec = DlaSpec::new(tokens);
    spec.common.top_k = Some(99);
    assert!(dla::run(&model, &spec, &no_cancel(), &mut quiet()).is_err());
}

/// With the N64 quantization on, the reports say `exact: false`, every number is finite,
/// and the quantities that do not depend on a rounding boundary hold exactly: attention rows
/// still sum to 1, the last lens depth is still the model's own distribution, and the DLA
/// components still sum to the logit.
#[test]
fn n64_results_are_marked_inexact_and_stay_consistent() {
    let mut gaps = Vec::new();
    for name in TINY {
        let model = tiny(name);
        let fx = Fx::load(name);
        let tokens = fx.ids("tokens");
        let mut spec = LensSpec::new(tokens.clone());
        let fp = lens::run(&model, &spec, &no_cancel(), &mut quiet()).unwrap();
        spec.common.quant = QuantPlan::N64;
        let q = lens::run(&model, &spec, &no_cancel(), &mut quiet()).unwrap();
        assert!(!q.header.exact && q.header.quant_label != fp.header.quant_label);
        assert!(q.cells.iter().flatten().all(|c| c.target_logprob.is_finite() && c.entropy.is_finite() && c.kl_to_final.is_finite()));
        assert!(q.cells.last().unwrap().iter().all(|c| c.kl_to_final == 0.0));
        let n = (q.cells.len() * tokens.len()) as f32;
        let mean_gap: f32 = q.cells.iter().flatten().zip(fp.cells.iter().flatten()).map(|(a, b)| (a.target_logprob - b.target_logprob).abs()).sum::<f32>() / n;
        gaps.push(format!("{name} {mean_gap:.3}"));

        let mut aspec = AttnSpec::new(tokens.clone());
        aspec.common.quant = QuantPlan::N64;
        let a = attn::run(&model, &aspec, &no_cancel(), &mut quiet()).unwrap();
        assert!(!a.header.exact);
        assert!(a.patterns.iter().flatten().flatten().all(|row| (row.iter().sum::<f32>() - 1.0).abs() < 1e-4));

        let mut pspec = PatchSpec::new(tokens.clone(), fx.ids("corrupt_tokens"), Metric::TargetLogprob { token: tokens[5] });
        pspec.common.quant = QuantPlan::N64;
        pspec.positions = Some(vec![20, 27]);
        let p = patch::run(&model, &pspec, &no_cancel(), &mut quiet()).unwrap();
        assert!(!p.header.exact && p.patched_metric.iter().flatten().all(|m| m.is_finite()));
    }
    println!("mean |lens target log-prob, N64 - FP32| on random-init tiny models: {}", gaps.join(", "));
}

/// The four tools on a real export, when the default models root is present.
#[test]
fn real_model_smoke() {
    let Some(root) = common::or_skip_root(resolve_root(None).map_err(|e| format!("no models root: {e:#}"))) else { return };
    let mut dirs: Vec<PathBuf> = match std::fs::read_dir(root.join("models")) {
        Ok(rd) => rd.flatten().map(|e| e.path()).filter(|p| p.join("model.safetensors").is_file()).collect(),
        Err(e) => {
            common::skip_root(format!("no models directory at {}: {e}", root.join("models").display()));
            return;
        }
    };
    dirs.sort();
    let Some(dir) = dirs.first() else {
        common::skip_root(format!("no model under {}", root.join("models").display()));
        return;
    };
    let model = Arc::new(Model::load(dir).unwrap());
    let v = model.cfg.vocab_size as u32;
    let tokens: Vec<u32> = std::iter::once(0).chain((1..24u32).map(|i| 300 + (i * 977) % (v - 300))).collect();
    for plan in [QuantPlan::FP32, QuantPlan::N64] {
        let mut spec = DlaSpec::new(tokens.clone());
        spec.common.quant = plan;
        let r = dla::run(&model, &spec, &no_cancel(), &mut quiet()).unwrap();
        assert!(r.residual_error.abs() < 2e-3, "{} {}: sum {} vs logit {}", model.id, plan.label(), r.sum, r.logit);
        println!("real dla {} {}: {} components, logit {:.4}, residual error {:.1e}", model.id, plan.label(), r.components.len(), r.logit, r.residual_error);
    }
    let r = lens::run(&model, &LensSpec::new(tokens.clone()), &no_cancel(), &mut quiet()).unwrap();
    assert!(r.cells.last().unwrap().iter().all(|c| c.kl_to_final == 0.0));
    // past the sliding window, with a selection
    let long: Vec<u32> = (0..150u32).map(|i| 300 + (i * 977) % (v - 300)).collect();
    let mut spec = AttnSpec::new(long);
    spec.layers = Some(vec![0, model.cfg.n_layers - 1]);
    spec.heads = Some(vec![0]);
    let a = attn::run(&model, &spec, &no_cancel(), &mut quiet()).unwrap();
    assert_eq!(a.window, vec![model.cfg.layer_window(0), model.cfg.layer_window(model.cfg.n_layers - 1)]);
    assert!(a.patterns.iter().flatten().flatten().all(|row| (row.iter().sum::<f32>() - 1.0).abs() < 1e-4));
    let mut corrupt = tokens.clone();
    corrupt[5] = (corrupt[5] + 17) % v;
    let mut spec = PatchSpec::new(tokens.clone(), corrupt, Metric::TargetLogprob { token: tokens[10] });
    spec.sites = Some(vec![format!("resid_pre.{}", model.cfg.n_layers / 2), "attn_out.0".into()]);
    spec.positions = Some(vec![5, 23]);
    let p = patch::run(&model, &spec, &no_cancel(), &mut quiet()).unwrap();
    assert!(p.patched_metric.iter().flatten().all(|m| m.is_finite()));
    let _ = Site::Embed;
}

// ---- one site surface: the engine's grammar, the extended sites, the reference field --------

fn tiny_models() -> Vec<String> {
    let mut v: Vec<String> = std::fs::read_dir(fixtures().join("tiny")).unwrap().flatten().map(|e| e.file_name().to_string_lossy().into_owned()).filter(|n| !n.starts_with('.')).collect();
    v.sort();
    assert!(v.len() >= 12, "{v:?}");
    v
}

/// Every label of every site of every tiny model, first-pass and extended, goes through the
/// one parser and prints back; the names the three tools print are the same function; and
/// the grammar has a row for each kind and no row that no site shows.
#[test]
fn every_site_label_round_trips_through_the_one_parser() {
    let mut patterns: Vec<&str> = Vec::new();
    let mut n = 0;
    for name in tiny_models() {
        let model = tiny(&name);
        let cfg = &model.cfg;
        let lora = (0..7).map(|t| AnySite::Ext(ExtSite::LoraDelta(cfg.n_layers - 1, t)));
        let all: Vec<AnySite> = Site::all(cfg).into_iter().map(AnySite::Base).chain(ExtSite::all(cfg).into_iter().map(AnySite::Ext)).chain(lora).collect();
        for s in all {
            // the engine's label and the tools' name both parse back to the site
            assert_eq!(AnySite::parse(&s.label()), Some(s), "{name}: {}", s.label());
            let printed = site::site_name(s);
            assert_eq!(parse_site(&printed), Some(s), "{name}: {printed}");
            assert_eq!(site::resolve(&printed), Ok(s));
            // one function behind the three tools
            assert_eq!(tachibana::steer::site_name(s), printed);
            assert_eq!(tachibana::latent::site_name(s), printed);
            assert_eq!(tachibana::steer::parse_site(&printed), Some(s));
            assert_eq!(tachibana::latent::parse_site(&printed), Some(s));
            // only the attention pattern is printed under another name than the engine's label
            assert_eq!(printed == s.label(), !matches!(s, AnySite::Base(Site::AttnPattern(..))), "{printed}");
            let pattern = site::pattern_of(s);
            assert!(site::GRAMMAR.iter().any(|k| k.pattern == pattern), "{pattern} has no grammar row");
            if !patterns.contains(&pattern) {
                patterns.push(pattern);
            }
            n += 1;
        }
    }
    let mut want: Vec<&str> = site::GRAMMAR.iter().map(|k| k.pattern).collect();
    patterns.sort_unstable();
    want.sort_unstable();
    assert_eq!(patterns, want, "the grammar and the sites the fixture models have");
    assert_eq!(site::GRAMMAR.iter().filter(|k| k.extended).count(), 6);
    println!("{n} site labels over {} models, {} grammar rows", tiny_models().len(), want.len());
}

/// `probe_sites` over the op layer: the grammar is the full one, every listed name parses,
/// and each tool's list is what that tool accepts.
#[test]
fn probe_sites_lists_the_full_grammar() {
    use tachibana::ops::{self, Ctx, JobCtl};
    use tachibana::resources::{FixedProbe, Governor, GovernorConfig};
    let root = PathBuf::from(format!("{}/tests/fixtures/root_tiny", env!("CARGO_MANIFEST_DIR")));
    let probe = Arc::new(FixedProbe::machine(64 << 30, 32 << 30, 8));
    let cfg = GovernorConfig { headroom_bytes: Some(0), safety_factor: 1.0, worker_overhead_bytes: 0, probe_ttl_ms: 0, ..Default::default() };
    let ctx = Ctx::open_with(root, Governor::new(probe, cfg, None)).unwrap();
    for id in ["tiny-dense", "tiny-moe"] {
        let (_, model) = ctx.model(id).unwrap();
        let v = ops::run_op(&ctx, "probe_sites", serde_json::json!({"model": id}), &JobCtl::new("t")).unwrap();
        // the string and the structured grammar name the same twenty kinds
        let listed: Vec<&str> = v["site_grammar"].as_str().unwrap().split(", ").collect();
        assert_eq!(listed, site::GRAMMAR.iter().map(|k| k.pattern).collect::<Vec<_>>());
        for want in ["anchor_hidden.L", "router_topk.L", "head_out.L.H", "lora_delta.L.T", "ffn_gained.L", "expert_gained.L.E", "sparse_mask.L", "expert_gates.L", "attn.L.H"] {
            assert!(listed.contains(&want), "{id}: site_grammar lacks {want}");
        }
        let rows = v["grammar"].as_array().unwrap();
        assert_eq!(rows.len(), listed.len());
        for (row, k) in rows.iter().zip(&site::GRAMMAR) {
            assert_eq!((row["pattern"].as_str(), row["extended"].as_bool(), row["capture_only"].as_bool()), (Some(k.pattern), Some(k.extended), Some(k.capture_only)));
            assert_eq!(row["edits_reference"], site::edit_standing(site::example(k)).label());
        }
        let never: Vec<&str> = rows.iter().filter(|r| r["edits_reference"] == "never").map(|r| r["pattern"].as_str().unwrap()).collect();
        assert_eq!(never, ["embed", "attn.L.H", "lora_delta.L.T", "resid_mid.L", "router.L", "ffn_out.L", "logits"]);
        // every site of the model is in the grammar, and every listed name parses
        for s in Site::all(&model.cfg).into_iter().map(AnySite::Base).chain(ExtSite::all(&model.cfg).into_iter().map(AnySite::Ext)) {
            assert!(listed.contains(&site::pattern_of(s)), "{}", s.label());
        }
        for key in ["lens_sites", "dla_sites", "patch_sites", "hidden_sites", "ext_sites", "patchable_sites", "steer_vector_sites", "latent_sites"] {
            let names = strings(&v[key]);
            assert!(!names.is_empty(), "{id}: {key}");
            assert!(names.iter().all(|n| AnySite::parse(n).is_some()), "{id}: {key} has a name the parser does not read");
        }
        assert_eq!(strings(&v["ext_sites"]), ExtSite::all(&model.cfg).iter().map(|s| s.label()).collect::<Vec<_>>());
        // each tool's list is what the tool takes
        for n in strings(&v["patchable_sites"]) {
            assert!(patch::patchable(&model, AnySite::parse(&n).unwrap()).is_ok(), "{n}");
        }
        assert!(strings(&v["patchable_sites"]).contains(&"head_out.0.0".to_string()) && strings(&v["steer_vector_sites"]).contains(&"head_out.0.0".to_string()));
        let latent = strings(&v["latent_sites"]);
        assert!(latent.contains(&"head_out.0.0".to_string()) && !latent.iter().any(|n| n.starts_with("attn.") || n.starts_with("expert_gained.")));
        assert_eq!(latent.contains(&"expert_gates.0".to_string()), model.cfg.is_moe());
    }
}

/// Head patching: `head_out.L.H` is patched as any other site, and the patched metric is
/// what the engine gives when the clean head output is put there directly.
#[test]
fn a_head_output_is_patched_like_any_other_site() {
    for name in TINY {
        let model = tiny(name);
        let fx = Fx::load(name);
        let (clean, corrupt) = (fx.ids("tokens"), fx.ids("corrupt_tokens"));
        let meta = &fx.meta["patch"];
        let (a, b) = (meta["a"].as_u64().unwrap() as u32, meta["b"].as_u64().unwrap() as u32);
        let t = clean.len();
        let positions = vec![t / 2, t - 1];
        let heads = [ExtSite::HeadOut(0, 0), ExtSite::HeadOut(model.cfg.n_layers - 1, model.cfg.n_heads - 1)];
        let mut spec = PatchSpec::new(clean.clone(), corrupt.clone(), Metric::LogitDiff { a, b });
        spec.sites = Some(heads.iter().map(|h| h.label()).chain(["attn_out.0".to_string()]).collect());
        spec.positions = Some(positions.clone());
        let r = patch::run(&model, &spec, &no_cancel(), &mut quiet()).unwrap();
        assert_eq!(r.patched, spec.sites.clone().unwrap());
        assert_eq!(r.header.sites, r.patched);
        assert!(r.reference.edits_reference_checked, "{name}: {:?}", r.reference.unchecked_edits);
        let mut moved = 0f32;
        for (si, head) in heads.iter().enumerate() {
            let mut s = Session::new(model.clone(), QuantMode::FP32);
            s.set_probe(Some(Probe::capture_ext([*head])));
            let clean_head: Vec<Vec<f32>> = s.trace_tokens(&clean).iter().map(|tr| tr.get_ext(*head).unwrap().to_vec()).collect();
            for (pi, &p) in positions.iter().enumerate() {
                let mut s = Session::new(model.clone(), QuantMode::FP32);
                s.set_probe(Some(Probe::edits([Edit::ext(*head, EditOp::replace(clean_head[p].clone())).when(When::At(p))])));
                let logits = s.feed(&corrupt).to_vec();
                let want = logits[a as usize] - logits[b as usize];
                let got = r.patched_metric[si][pi];
                assert!((got - want).abs() < 1e-4, "{name}: {} @ {p}: {got} vs a direct replace {want}", head.label());
                moved = moved.max((got - r.corrupt).abs());
            }
        }
        assert!(moved > 1e-4, "{name}: a head patch must move the metric");
        println!("head patch {name}: {} and {} at {positions:?}, largest move {moved:.3}", heads[0].label(), heads[1].label());
    }
}

/// The extended sites a patch cannot use are refused with the reason, by name.
#[test]
fn patch_names_why_a_site_is_refused() {
    let model = tiny("tiny-p2-siliconmax");
    let fx = Fx::load("tiny-p2-siliconmax");
    let why = |name: &str| {
        let mut spec = PatchSpec::new(fx.ids("tokens"), fx.ids("corrupt_tokens"), Metric::TargetLogprob { token: 5 });
        spec.sites = Some(vec![name.to_string()]);
        match patch::run(&model, &spec, &no_cancel(), &mut quiet()).unwrap_err() {
            TraceError::Invalid(m) => m,
            other => panic!("{name}: {other}"),
        }
    };
    for (name, reason) in [
        ("lora_delta.0.q", "LoRA adapter"),
        ("expert_gained.0.1", "router picked the expert"),
        ("expert_gates.0", "capture only"),
        ("sparse_mask.0", "capture only"),
        ("router_topk.0", "capture only"),
        ("ffn_gained.0", "hidden activation"),
        ("head_out.0.99", "query heads"),
        ("head_out.99.0", "layers"),
        ("ffn_hidden.0", "cannot be patched"),
        ("attn.0.0", "cannot be patched"),
        ("resid_pre.9", "past the last layer"),
        ("bogus.1", "unknown site \"bogus.1\""),
        ("resid_post.+1", "unknown site"),
    ] {
        let m = why(name);
        assert!(m.starts_with("patch: ") && m.contains(reason), "{name}: {m}");
    }
    assert!(why("bogus.1").contains("head_out.L.H"), "the error lists the grammar");
}

/// A patch report says which of its edits sit at a site whose edits the reference never
/// checked, in the plan the run used.
#[test]
fn patch_report_names_the_edits_the_reference_never_checked() {
    let model = tiny("tiny-qknorm-embfactor-sf");
    let fx = Fx::load("tiny-qknorm-embfactor-sf");
    let t = fx.ids("tokens").len();
    let run = |sites: Option<Vec<&str>>, plan: QuantPlan| {
        let mut spec = PatchSpec::new(fx.ids("tokens"), fx.ids("corrupt_tokens"), Metric::TargetLogprob { token: 5 });
        spec.sites = sites.map(|v| v.into_iter().map(str::to_string).collect());
        spec.positions = Some(vec![t - 1]);
        spec.common.quant = plan;
        patch::run(&model, &spec, &no_cancel(), &mut quiet()).unwrap()
    };
    let unchecked = |r: &patch::PatchReport| r.reference.unchecked_edits.iter().map(|u| u.site.clone()).collect::<Vec<_>>();
    // the default grid in FP32 is what tests/trace.rs compares with torch hooks
    let r = run(None, QuantPlan::FP32);
    assert!(r.reference.edits_reference_checked && r.reference.unchecked_edits.is_empty());
    // embed and resid_mid are patched, and no reference ever checked an edit there
    let r = run(Some(vec!["embed", "resid_pre.0", "resid_mid.0", "ffn_out.0", "resid_mid.0"]), QuantPlan::FP32);
    assert!(!r.reference.edits_reference_checked);
    assert_eq!(unchecked(&r), ["embed", "resid_mid.0"]);
    let u: &UncheckedEdit = &r.reference.unchecked_edits[0];
    assert_eq!(u.quant, QuantPlan::FP32.label());
    assert!(u.reason.contains("PyTorch reference"), "{}", u.reason);
    // the field is in the result itself, beside the header
    let v: Value = serde_json::to_value(&r).unwrap();
    assert_eq!(v["edits_reference_checked"], false);
    assert_eq!(v["unchecked_edits"][1]["site"], "resid_mid.0");
    assert!(v["unchecked_edits"][1]["reason"].as_str().unwrap().len() > 20);
    let back: patch::PatchReport = serde_json::from_value(v.clone()).unwrap();
    assert_eq!(back, r);
    // a report saved before the field existed still reads; it claims nothing
    let mut old = v;
    old.as_object_mut().unwrap().remove("edits_reference_checked");
    old.as_object_mut().unwrap().remove("unchecked_edits");
    let old: patch::PatchReport = serde_json::from_value(old).unwrap();
    assert!(!old.reference.edits_reference_checked && old.reference.unchecked_edits.is_empty());
    // under the full N64 plan the patch fixtures do not apply: ffn_out is unchecked again
    let r = run(None, QuantPlan::N64);
    let n = model.cfg.n_layers;
    assert_eq!(unchecked(&r), (0..n).map(|l| format!("ffn_out.{l}")).collect::<Vec<_>>());
    assert!(r.reference.unchecked_edits.iter().all(|u| u.quant == QuantPlan::N64.label()));
    // a partial plan was never compared with edits on
    let r = run(None, QuantPlan { ffn: true, ..QuantPlan::FP32 });
    assert_eq!(r.reference.unchecked_edits.len(), 3 * n);
    // the numbers are the same with or without the field: nothing but the label was added
    let a = run(Some(vec!["resid_pre.1"]), QuantPlan::FP32);
    let b = run(Some(vec!["resid_pre.1", "embed"]), QuantPlan::FP32);
    assert_eq!(a.patched_metric[0], b.patched_metric[0]);
}
