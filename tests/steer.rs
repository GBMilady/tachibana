//! The neuron steerer (`tachibana::steer`).
//!
//! Interventions and `find` statistics are compared with PyTorch in FP32 on the tiny fixture
//! models (`tools/gen_steer_fixtures.py`). Everything else is checked for self-consistency;
//! the real-model test needs the models root (`$LAIN_MODELS_ROOT`, else the crate's `library/`)
//! and is skipped without it, with a `SKIP(models-root)` line, or fails under
//! `TACHIBANA_REQUIRE_ROOT=1`.

mod common;

use tachibana::model::{AnySite, Edit, EditOp, ExtSite, Model, Probe, QuantMode, Session, Site, When};
use tachibana::registry::resolve_root;
use tachibana::steer::edit::{self, EditSpec, Intervention};
use tachibana::steer::find::{self, FindSpec, Selector};
use tachibana::steer::router::{self, RouterSpec};
use tachibana::steer::vector::{self, ApplySpec, FitSpec, Positions, SteerVector, SweepSpec};
use tachibana::steer::{site_name, ClassOn, GenSpec, Progress, Quant, Target, TokenClass};
use safetensors::{Dtype, SafeTensors};
use serde_json::Value;
use std::path::{Path, PathBuf};
use std::sync::atomic::AtomicBool;
use std::sync::Arc;

const MAE_TOL: f64 = 1e-4;
const MAX_TOL: f64 = 1e-3;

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
        let dir = fixtures().join("steer");
        let bytes = std::fs::read(dir.join(format!("{name}.safetensors"))).unwrap_or_else(|e| panic!("{name}: {e} (run tools/gen_steer_fixtures.py)"));
        let meta = serde_json::from_str(&std::fs::read_to_string(dir.join(format!("{name}.json"))).unwrap()).unwrap();
        Self { bytes, meta }
    }
    fn st(&self) -> SafeTensors<'_> {
        SafeTensors::deserialize(&self.bytes).unwrap()
    }
    fn has(&self, name: &str) -> bool {
        self.st().tensor(name).is_ok()
    }
    fn f(&self, name: &str) -> Vec<f32> {
        let st = self.st();
        let t = st.tensor(name).unwrap_or_else(|_| panic!("fixture has no {name}"));
        assert_eq!(t.dtype(), Dtype::F32, "{name}");
        t.data().chunks_exact(4).map(|b| f32::from_le_bytes(b.try_into().unwrap())).collect()
    }
    fn i(&self, name: &str) -> Vec<i64> {
        let st = self.st();
        let t = st.tensor(name).unwrap_or_else(|_| panic!("fixture has no {name}"));
        assert_eq!(t.dtype(), Dtype::I64, "{name}");
        t.data().chunks_exact(8).map(|b| i64::from_le_bytes(b.try_into().unwrap())).collect()
    }
    fn tokens(&self, name: &str) -> Vec<u32> {
        self.i(name).into_iter().map(|t| t as u32).collect()
    }
}

fn fixture_models() -> Vec<String> {
    let mut v: Vec<String> = std::fs::read_dir(fixtures().join("steer"))
        .expect("tests/fixtures/steer (run tools/gen_steer_fixtures.py)")
        .flatten()
        .filter_map(|e| e.file_name().to_string_lossy().strip_suffix(".json").map(str::to_string))
        .collect();
    v.sort();
    assert!(v.len() >= 6, "expected the dense and MoE fixture models, found {v:?}");
    v
}

/// Logits at every position, FP32, under a probe.
fn all_logits(model: &Arc<Model>, tokens: &[u32], probe: Option<Probe>) -> Vec<f32> {
    let mut s = Session::new(model.clone(), QuantMode::FP32);
    s.set_probe(probe);
    let mut out = Vec::new();
    for &t in tokens {
        out.extend_from_slice(s.step(t));
    }
    out
}

fn errors(got: &[f32], want: &[f32]) -> (f64, f64) {
    assert_eq!(got.len(), want.len());
    let mut sum = 0f64;
    let mut max = 0f64;
    for (g, w) in got.iter().zip(want) {
        let e = (*g as f64 - *w as f64).abs();
        sum += e;
        max = max.max(e);
    }
    (sum / got.len() as f64, max)
}

fn no_progress() -> impl FnMut(Progress) {
    |_| {}
}

/// Ablate / boost / clamp on FFN, anchor, shared-expert and routed-expert units, forced and
/// banned experts in all three router modes, and a residual add: logits at every position
/// against torch hooks on the reference.
#[test]
fn interventions_match_pytorch() {
    let mut n_cases = 0;
    let (mut worst_mae, mut worst_max) = (0f64, 0f64);
    println!("interventions vs PyTorch (FP32, every position):");
    for name in fixture_models() {
        let model = tiny(&name);
        let fx = Fx::load(&name);
        let tokens = fx.tokens("tokens");
        assert!(tokens.len() < 32, "fixtures stay under 32 tokens (reference MoE per-expert path)");
        let (mae, max) = errors(&all_logits(&model, &tokens, None), &fx.f("base"));
        assert!(mae < MAE_TOL && max < MAX_TOL, "{name} base: MAE {mae:.2e} max {max:.2e}");
        for case in fx.meta["cases"].as_array().unwrap() {
            let cname = case["name"].as_str().unwrap();
            let ivs: Vec<Intervention> = serde_json::from_value(case["interventions"].clone()).unwrap_or_else(|e| panic!("{name}/{cname}: {e}"));
            let (mut edits, _) = edit::to_edits(&model, &ivs, model.native_top_k()).unwrap_or_else(|e| panic!("{name}/{cname}: {e:#}"));
            if let Some(r) = case.get("resid") {
                let layer = r["layer"].as_u64().unwrap() as usize;
                edits.push(Edit::add(Site::ResidPost(layer), fx.f(&format!("vector.{cname}")), r["scale"].as_f64().unwrap() as f32));
            }
            let want = fx.f(&format!("logits.{cname}"));
            let got = all_logits(&model, &tokens, Some(Probe::edits(edits)));
            let (mae, max) = errors(&got, &want);
            // the intervention must also have done something, or the comparison is empty
            let (moved, _) = errors(&want, &fx.f("base"));
            println!("  {name:<28} {cname:<10} MAE {mae:.2e}  max {max:.2e}  (moves the logits by {moved:.2e})");
            assert!(mae < MAE_TOL && max < MAX_TOL, "{name}/{cname}: MAE {mae:.3e} max {max:.3e}");
            assert!(moved > 1e-4, "{name}/{cname}: the reference intervention did not change the logits");
            worst_mae = worst_mae.max(mae);
            worst_max = worst_max.max(max);
            n_cases += 1;
        }
    }
    println!("  {n_cases} cases, worst MAE {worst_mae:.2e}, worst max {worst_max:.2e}");
    assert!(n_cases >= 40);
}

/// Per-unit mean and firing frequency of every hidden site over a document set, against
/// pre-hooks on the reference's `w2` modules (the value multiplied into W2).
#[test]
fn find_statistics_match_pytorch() {
    let close = |got: f64, want: f32, what: &str| {
        let tol = 1e-5 * (want.abs() as f64).max(1.0);
        assert!((got - want as f64).abs() <= tol, "{what}: {got} vs {want}");
    };
    let cancel = AtomicBool::new(false);
    let mut sites_checked = 0;
    for name in fixture_models() {
        let model = tiny(&name);
        let fx = Fx::load(&name);
        let flat = fx.tokens("find.docs");
        let docs: Vec<Vec<u32>> = flat.chunks(flat.len() / 3).map(|c| c.to_vec()).collect();
        let spec = FindSpec::default();
        let c = find::collect(&model, &docs, None, &spec, &cancel, &mut no_progress()).unwrap().unwrap();
        for st in &c.sites {
            let label = site_name(st.site);
            if !fx.has(&format!("find.mean.{label}")) {
                assert_eq!(st.n[0], 0, "{name} {label}: the reference never reached this site");
                continue;
            }
            assert_eq!(st.n[0] as i64, fx.i(&format!("find.n.{label}"))[0], "{name} {label}: positions visited");
            let (mean, freq) = (fx.f(&format!("find.mean.{label}")), fx.f(&format!("find.freq.{label}")));
            assert_eq!(mean.len(), st.width());
            for u in 0..st.width() {
                close(st.mean(u, 0).unwrap(), mean[u], &format!("{name} {label} unit {u} mean"));
                close(st.freq(u, 0).unwrap(), freq[u], &format!("{name} {label} unit {u} freq"));
            }
            sites_checked += 1;
        }
        // class selector on the current token: specials in, the rest out
        let spec = FindSpec { selector: Selector::Class { class: TokenClass::Special, on: ClassOn::Current }, ..FindSpec::default() };
        let c = find::collect(&model, &docs, None, &spec, &cancel, &mut no_progress()).unwrap().unwrap();
        for st in &c.sites {
            let label = site_name(st.site);
            if !fx.has(&format!("find.special.mean_in.{label}")) {
                continue;
            }
            let n = fx.i(&format!("find.special.n.{label}"));
            assert_eq!([st.n[0] as i64, st.n[1] as i64], [n[0], n[1]], "{name} {label}: group sizes");
            let (mi, mo, fi) = (fx.f(&format!("find.special.mean_in.{label}")), fx.f(&format!("find.special.mean_out.{label}")), fx.f(&format!("find.special.freq_in.{label}")));
            for u in 0..st.width() {
                close(st.mean(u, 0).unwrap(), mi[u], &format!("{name} {label} unit {u} mean_in"));
                close(st.mean(u, 1).unwrap(), mo[u], &format!("{name} {label} unit {u} mean_out"));
                close(st.freq(u, 0).unwrap(), fi[u], &format!("{name} {label} unit {u} freq_in"));
            }
        }
    }
    println!("find: {sites_checked} hidden sites match PyTorch per unit (mean and frequency, 1e-5)");
    assert!(sites_checked >= 40);
}

#[test]
fn find_report_ranks_and_describes() {
    let cancel = AtomicBool::new(false);
    let model = tiny("tiny-p2-siliconmax");
    let fx = Fx::load("tiny-p2-siliconmax");
    let flat = fx.tokens("find.docs");
    let docs: Vec<Vec<u32>> = flat.chunks(flat.len() / 3).map(|c| c.to_vec()).collect();
    let spec = FindSpec { selector: Selector::Class { class: TokenClass::Special, on: ClassOn::Next }, top_units: 10, ..FindSpec::default() };
    let r = find::run(&model, &docs, None, &spec, &cancel, &mut no_progress()).unwrap().unwrap();
    assert_eq!(r.schema, "lain-eval/steer-find/v1");
    assert!(r.exact && r.quant == "fp32");
    assert_eq!(r.positions_in + r.positions_out, 60);
    assert!(r.positions_in > 0 && r.positions_in < 60);
    assert_eq!(r.units.len(), 10);
    let sel: Vec<f64> = r.units.iter().map(|u| u.selectivity.unwrap().abs()).collect();
    assert!(sel.windows(2).all(|w| w[0] >= w[1]), "ranked by |selectivity|: {sel:?}");
    assert!(r.units.iter().all(|u| u.site.starts_with("expert_hidden.") == u.expert.is_some()));
    assert!(r.units.iter().any(|u| !u.top_examples.is_empty()));
    // every layer's routed shares sum to 1 in each group
    for l in 0..model.cfg.n_layers {
        let s_in: f64 = r.experts.iter().filter(|e| e.layer == l).map(|e| e.share_in.unwrap()).sum();
        assert!((s_in - 1.0).abs() < 1e-9, "layer {l}: {s_in}");
    }
    assert_eq!(r.dead.len(), model.cfg.n_layers);
    let json = serde_json::to_value(&r).unwrap();
    assert!(json["units"][0]["top_examples"].is_array() && json["sites"].as_array().unwrap().len() > 4);

    // a contrast set: documents in, contrast out
    let spec = FindSpec::default();
    let r = find::run(&model, &docs[..2], Some(&docs[2..]), &spec, &cancel, &mut no_progress()).unwrap().unwrap();
    assert_eq!((r.positions_in, r.positions_out, r.contrast), (40, 20, true));
    // a class selector and a contrast set together are refused
    let bad = FindSpec { selector: Selector::Class { class: TokenClass::Action, on: ClassOn::Current }, ..FindSpec::default() };
    assert!(find::run(&model, &docs[..2], Some(&docs[2..]), &bad, &cancel, &mut no_progress()).is_err());

    // block-sparse: every unit reports its block and a survival rate
    let model = tiny("tiny-l3");
    let fx = Fx::load("tiny-l3");
    let flat = fx.tokens("find.docs");
    let docs: Vec<Vec<u32>> = flat.chunks(flat.len() / 3).map(|c| c.to_vec()).collect();
    let r = find::run(&model, &docs, None, &FindSpec::default(), &cancel, &mut no_progress()).unwrap().unwrap();
    assert!(r.units.iter().all(|u| u.block == Some(u.index / model.cfg.sparse_block_size) && (0.0..=1.0).contains(&u.block_survival.unwrap())));
    assert!(r.units.iter().all(|u| u.selectivity.is_none()) && r.ranked_by == "mean_in");
}

#[test]
fn intervention_argument_errors() {
    let dense = tiny("tiny-qknorm-embfactor-sf");
    let moe = tiny("tiny-moe-nobias");
    let k = moe.native_top_k();
    let ne = moe.cfg.n_experts;
    let err = |m: &Model, iv: Intervention, k: usize| edit::to_edits(m, &[iv], k).unwrap_err().to_string();
    assert!(err(&dense, Intervention::Ablate { layer: 99, expert: None, target: Target::Ffn, indices: vec![0] }, 0).contains("out of range"));
    assert!(err(&dense, Intervention::Ablate { layer: 0, expert: None, target: Target::Ffn, indices: vec![100_000] }, 0).contains("out of range"));
    assert!(err(&dense, Intervention::Ablate { layer: 0, expert: None, target: Target::Ffn, indices: vec![] }, 0).contains("no unit"));
    assert!(err(&dense, Intervention::Ablate { layer: 0, expert: Some(1), target: Target::Ffn, indices: vec![0] }, 0).contains("dense"));
    assert!(err(&dense, Intervention::ForceExperts { layer: 0, experts: vec![0] }, 0).contains("MoE"));
    assert!(err(&moe, Intervention::Ablate { layer: 0, expert: None, target: Target::Ffn, indices: vec![0] }, k).contains("expert"));
    assert!(err(&moe, Intervention::Boost { layer: 0, expert: Some(ne), target: Target::Ffn, indices: vec![0], factor: 2.0 }, k).contains("out of range"));
    assert!(err(&moe, Intervention::ForceExperts { layer: 0, experts: vec![0, 0] }, k).contains("twice"));
    assert!(err(&moe, Intervention::ForceExperts { layer: 0, experts: vec![ne] }, k).contains("out of range"));
    // a ban that leaves fewer than top_k experts is an argument error
    let too_many: Vec<usize> = (0..ne - k + 1).collect();
    let e = err(&moe, Intervention::BanExperts { layer: 1, experts: too_many }, k);
    assert!(e.contains("fewer than top_k"), "{e}");
    let ok: Vec<usize> = (0..ne - k).collect();
    assert!(edit::to_edits(&moe, &[Intervention::BanExperts { layer: 1, experts: ok.clone() }], k).is_ok());
    // split over two interventions, the bans still add up
    let split = [Intervention::BanExperts { layer: 1, experts: ok }, Intervention::BanExperts { layer: 1, experts: vec![ne - 1] }];
    assert!(edit::to_edits(&moe, &split, k).is_err());
    let both = [Intervention::ForceExperts { layer: 0, experts: vec![0, 1] }, Intervention::BanExperts { layer: 0, experts: vec![2] }];
    assert!(edit::to_edits(&moe, &both, k).unwrap_err().to_string().contains("both forced and banned"));
    // the serde form the fixtures and the MCP layer use
    let iv: Intervention = serde_json::from_str(r#"{"kind":"clamp","layer":1,"target":"anchor","indices":[3],"value":0.5}"#).unwrap();
    assert_eq!(iv, Intervention::Clamp { layer: 1, expert: None, target: Target::Anchor, indices: vec![3], value: 0.5 });
    let iv: Intervention = serde_json::from_str(r#"{"kind":"ban_experts","layer":0,"experts":[1]}"#).unwrap();
    assert_eq!(iv, Intervention::BanExperts { layer: 0, experts: vec![1] });
}

fn docs_of(fx: &Fx) -> Vec<Vec<u32>> {
    let flat = fx.tokens("find.docs");
    flat.chunks(flat.len() / 3).map(|c| c.to_vec()).collect()
}

#[test]
fn edit_report_measures_ce_logits_and_generation_in_both_modes() {
    let cancel = AtomicBool::new(false);
    let model = tiny("tiny-qknorm-embfactor-sf");
    let fx = Fx::load("tiny-qknorm-embfactor-sf");
    let docs = docs_of(&fx);
    let prompt = fx.tokens("tokens");
    let base_spec = EditSpec {
        interventions: Vec::new(),
        quants: Quant::BOTH.to_vec(),
        top_k: None,
        docs: docs.clone(),
        bootstrap: Default::default(),
        prompts: vec![prompt.clone(), docs[0].clone()],
        targets: vec![40, 41],
        generate: Some(GenSpec { max_tokens: 12, stop: Vec::new(), ..GenSpec::default() }),
    };
    // no intervention: nothing moves, in either mode
    let r = edit::run(&model, &base_spec, &cancel, &mut no_progress()).unwrap().unwrap();
    assert_eq!(r.schema, "lain-eval/steer-edit/v1");
    assert_eq!(r.modes.iter().map(|m| (m.quant.as_str(), m.exact)).collect::<Vec<_>>(), vec![("fp32", true), ("n64", false)]);
    for m in &r.modes {
        let ce = m.ce.as_ref().unwrap();
        assert_eq!((ce.delta, ce.ci95, ce.significant), (0.0, [0.0, 0.0], false), "{}", m.quant);
        assert_eq!(ce.docs, 3);
        assert_eq!(ce.tokens, 57);
        assert!(m.logits.iter().all(|l| l.kl == 0.0 && l.targets.iter().all(|t| t.base_logit == t.edited_logit)));
        assert!(m.generations.iter().all(|g| g.first_divergence.is_none() && g.same_tokens == 12 && g.base.len() == 12));
        assert!(m.experts_after.is_none());
    }
    // ablate the units that fire most in every layer: CE rises, the distribution moves
    let c = find::collect(&model, &docs, None, &FindSpec::default(), &cancel, &mut no_progress()).unwrap().unwrap();
    let mut ivs = Vec::new();
    for st in c.sites.iter().filter(|s| matches!(s.site, Site::FfnHidden(_))) {
        let mut order: Vec<usize> = (0..st.width()).collect();
        order.sort_by(|&a, &b| st.mean(b, 0).unwrap().total_cmp(&st.mean(a, 0).unwrap()));
        ivs.push(Intervention::Ablate { layer: st.site.layer().unwrap(), expert: None, target: Target::Ffn, indices: order[..st.width() / 2].to_vec() });
    }
    let spec = EditSpec { interventions: ivs, ..base_spec.clone() };
    let r = edit::run(&model, &spec, &cancel, &mut no_progress()).unwrap().unwrap();
    assert_eq!(r.sites.len(), model.cfg.n_layers);
    for m in &r.modes {
        let ce = m.ce.as_ref().unwrap();
        assert!(ce.delta.abs() > 1e-3 && (ce.edited - ce.base - ce.delta).abs() < 1e-12, "{}: {ce:?}", m.quant);
        assert!(ce.ci95[0] <= ce.delta && ce.delta <= ce.ci95[1]);
        assert!(m.logits.iter().all(|l| l.kl > 0.0));
        assert_eq!(m.logits[0].targets.len(), 2);
        assert_eq!(m.generations.len(), 2);
    }
    // the two modes are different measurements
    assert_ne!(r.modes[0].ce.as_ref().unwrap().edited, r.modes[1].ce.as_ref().unwrap().edited);
    let json = serde_json::to_value(&r).unwrap();
    assert_eq!(json["interventions"][0]["kind"], "ablate");
    assert!(json["modes"][1]["generations"][0]["base"].is_array());

    // a cancelled run returns nothing
    cancel.store(true, std::sync::atomic::Ordering::Relaxed);
    assert!(edit::run(&model, &spec, &cancel, &mut no_progress()).unwrap().is_none());
}

#[test]
fn forced_and_banned_experts_change_the_routing() {
    let cancel = AtomicBool::new(false);
    for name in ["tiny-moe-logitbias-sf-bf8", "tiny-smoke-moe", "tiny-moe-nobias"] {
        let model = tiny(name);
        let fx = Fx::load(name);
        let ne = model.cfg.n_experts;
        let k = model.native_top_k();
        let forced: Vec<usize> = (ne - k..ne).collect();
        let spec = EditSpec {
            interventions: vec![Intervention::ForceExperts { layer: 0, experts: forced.clone() }, Intervention::BanExperts { layer: 1, experts: vec![0] }],
            quants: vec![Quant::Fp32],
            top_k: None,
            docs: docs_of(&fx),
            bootstrap: Default::default(),
            prompts: Vec::new(),
            targets: Vec::new(),
            generate: None,
        };
        let r = edit::run(&model, &spec, &cancel, &mut no_progress()).unwrap().unwrap();
        let after = r.modes[0].experts_after.as_ref().expect("MoE reports routing");
        // layer 0 went only to the forced experts, each on every token
        for e in 0..ne {
            let want = if forced.contains(&e) { 1.0 / k as f64 } else { 0.0 };
            assert!((after[0].edited[e] - want).abs() < 1e-12, "{name} layer 0 expert {e}: {}", after[0].edited[e]);
        }
        assert_eq!(after[1].edited[0], 0.0, "{name}: the banned expert was never selected");
        assert!(after[1].base.iter().chain(&after[1].edited).all(|s| (0.0..=1.0).contains(s)));
        assert!((after[1].edited.iter().sum::<f64>() - 1.0).abs() < 1e-9);
        assert_eq!(r.top_k, Some(k));
        assert!(r.sites.contains(&"router.0".to_string()) && r.sites.contains(&"router.1".to_string()));
    }
}

#[test]
fn steering_vector_fit_apply_and_sweep() {
    let cancel = AtomicBool::new(false);
    let model = tiny("tiny-qknorm-embfactor-sf");
    let fx = Fx::load("tiny-qknorm-embfactor-sf");
    let docs = docs_of(&fx);
    let (pos, neg) = (docs[..2].to_vec(), docs[2..].to_vec());
    let site = Site::ResidPost(2);
    let spec = FitSpec { site: site_name(site), quant: Quant::Fp32, positions: Positions::Last, top_k: None, model_sha256: Some("abc".into()) };
    let v = vector::fit(&model, &pos, &neg, &spec, &cancel).unwrap().unwrap();
    assert_eq!((v.schema.as_str(), v.site.as_str(), v.dim, v.model_sha256.as_str()), ("lain-eval/steer-vector/v1", "resid_post.2", model.cfg.dim, "abc"));
    assert_eq!((v.source.pos_positions, v.source.neg_positions), (2, 1));

    // the definition, computed directly from captures
    let last_resid = |doc: &[u32]| {
        let mut s = Session::new(model.clone(), QuantMode::FP32);
        s.set_probe(Some(Probe::capture([site])));
        s.trace_tokens(doc).pop().unwrap().get(site).unwrap().to_vec()
    };
    let (a, b, c) = (last_resid(&docs[0]), last_resid(&docs[1]), last_resid(&docs[2]));
    for i in 0..v.dim {
        let want = (a[i] as f64 + b[i] as f64) / 2.0 - c[i] as f64;
        assert!((v.vector[i] as f64 - want).abs() < 1e-5, "component {i}: {} vs {want}", v.vector[i]);
    }
    let norm = |x: &[f32]| x.iter().map(|&y| (y as f64).powi(2)).sum::<f64>().sqrt();
    assert!((v.norm - norm(&v.vector)).abs() < 1e-9);
    assert!((v.source.mean_resid_norm - (norm(&a) + norm(&b) + norm(&c)) / 3.0).abs() < 1e-4);
    assert!((v.norm_matched_scale() * v.norm - v.source.mean_resid_norm).abs() < 1e-9);

    // the file round-trips, and a wrong schema or a wrong model is refused
    let dir = std::env::temp_dir().join(format!("lain-steer-test-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("v.json");
    v.save(&path).unwrap();
    assert_eq!(SteerVector::load(&path).unwrap(), v);
    let mut bad = v.clone();
    bad.schema = "something/else".into();
    bad.save(&path).unwrap();
    assert!(SteerVector::load(&path).is_err());
    let _ = std::fs::remove_dir_all(&dir);
    assert!(v.check(&model).unwrap(), "fitted on these weights");
    let other = tiny("tiny-l1");
    assert!(v.check(&other).is_err() || !v.check(&other).unwrap());
    // all positions and class positions select more
    let all = vector::fit(&model, &pos, &neg, &FitSpec { positions: Positions::All, ..spec.clone() }, &cancel).unwrap().unwrap();
    assert_eq!((all.source.pos_positions, all.source.neg_positions), (40, 20));
    let cls = FitSpec { positions: Positions::Class { class: TokenClass::Special, on: ClassOn::Current }, ..spec.clone() };
    let cls = vector::fit(&model, &docs, &docs[..1].to_vec(), &cls, &cancel).unwrap().unwrap();
    assert!(cls.source.pos_positions >= 3 && cls.source.pos_positions < 60);
    assert!(vector::fit(&model, &pos, &neg, &FitSpec { site: "ffn_hidden.1".into(), ..spec.clone() }, &cancel).is_err());
    assert!(vector::fit(&model, &pos, &neg, &FitSpec { site: "resid_post.99".into(), ..spec.clone() }, &cancel).is_err());

    // apply: scale 0 changes nothing; a norm-matched push does
    let prompt = fx.tokens("tokens");
    let gen = GenSpec { max_tokens: 16, stop: Vec::new(), ..GenSpec::default() };
    let ap = ApplySpec { scale: 0.0, norm_matched: true, quants: Quant::BOTH.to_vec(), prompts: vec![prompt.clone()], include_prompt: false, generate: gen.clone(), top_k: None };
    let r = vector::apply(&model, &v, &ap, &cancel).unwrap().unwrap();
    assert_eq!(r.schema, "lain-eval/steer-apply/v1");
    assert!(r.same_weights);
    assert!(r.modes.iter().all(|m| m.generations[0].first_divergence.is_none() && m.generations[0].base.len() == 16));
    assert_eq!(r.modes.iter().map(|m| m.cross_mode).collect::<Vec<_>>(), vec![false, true], "fitted in fp32, applied in n64 is flagged");
    let r = vector::apply(&model, &v, &ApplySpec { scale: 8.0, ..ap.clone() }, &cancel).unwrap().unwrap();
    assert!((r.effective_scale as f64 - 8.0 * v.norm_matched_scale()).abs() < 1e-3);
    assert!(r.modes.iter().any(|m| m.generations[0].first_divergence.is_some()), "a push eight residual norms long changes the text");
    // steering only the generated steps leaves the first generated token alone; steering
    // the prompt too is a different run
    let gen_only = vector::apply(&model, &v, &ApplySpec { scale: 8.0, quants: vec![Quant::Fp32], ..ap.clone() }, &cancel).unwrap().unwrap();
    assert_ne!(gen_only.modes[0].generations[0].first_divergence, Some(0), "the first token comes from an unsteered prompt");
    let with_prompt = vector::apply(&model, &v, &ApplySpec { scale: 8.0, quants: vec![Quant::Fp32], include_prompt: true, ..ap.clone() }, &cancel).unwrap().unwrap();
    assert_ne!(with_prompt.modes[0].generations[0].edited, gen_only.modes[0].generations[0].edited);

    // sweep: scales x modes
    let sw = SweepSpec { scales: vec![-4.0, 0.0, 1.0, 4.0], norm_matched: true, quants: Quant::BOTH.to_vec(), prompts: vec![prompt.clone(), docs[0].clone()], targets: vec![40, 41, 42], pos_docs: pos.clone(), neg_docs: neg.clone(), generate: gen, top_k: None };
    let r = vector::sweep(&model, &v, &sw, &cancel).unwrap().unwrap();
    assert_eq!(r.schema, "lain-eval/steer-sweep/v1");
    assert_eq!(r.rows.len(), 8);
    assert_eq!(r.fit_quant, "fp32");
    for row in &r.rows {
        assert_eq!(row.cross_mode, row.quant == "n64");
        assert_eq!(row.exact, row.quant == "fp32");
        assert!(row.ce_pos.unwrap().is_finite() && row.ce_neg.unwrap().is_finite());
        assert_eq!(row.sample.len(), 16);
        if row.scale == 0.0 {
            assert_eq!(row.kl_to_base, 0.0);
            assert_eq!(row.target_logprob_shift, Some(0.0));
        } else {
            assert!(row.kl_to_base > 0.0, "{row:?}");
        }
    }
    let kl_at = |q: &str, s: f32| r.rows.iter().find(|x| x.quant == q && x.scale == s).unwrap().kl_to_base;
    assert!(kl_at("fp32", 4.0) > kl_at("fp32", 1.0), "a longer push moves the distribution further");
    assert!(vector::sweep(&model, &v, &SweepSpec { prompts: Vec::new(), ..sw.clone() }, &cancel).is_err());
}

#[test]
fn router_analytics() {
    let cancel = AtomicBool::new(false);
    for name in ["tiny-moe-logitbias-sf-bf8", "tiny-smoke-moe", "tiny-moe-nobias", "tiny-p2-siliconmax"] {
        let model = tiny(name);
        let fx = Fx::load(name);
        let docs = docs_of(&fx);
        let ne = model.cfg.n_experts;
        let k = model.native_top_k();
        let gears = (ne >= 4).then_some([2usize, 4]);
        let r = router::run(&model, &docs, &RouterSpec { quant: Quant::Fp32, top_k: None, gears }, &cancel, &mut no_progress()).unwrap().unwrap();
        assert_eq!((r.schema.as_str(), r.top_k, r.n_experts, r.positions), ("lain-eval/moe-router/v1", k, ne, 60));
        assert_eq!(r.layers.len(), model.cfg.n_layers);
        for l in &r.layers {
            assert!((l.share.iter().sum::<f64>() - 1.0).abs() < 1e-9);
            assert!(l.selection_entropy >= 0.0 && l.entropy_ratio <= 1.0 + 1e-9);
            // an expert is co-selected with itself whenever it is selected: diagonal = share * k
            for e in 0..ne {
                assert!((l.coselection[e][e] - l.share[e] * k as f64).abs() < 1e-9);
                for f in 0..ne {
                    assert_eq!(l.coselection[e][f], l.coselection[f][e]);
                }
            }
            // each position selects k experts: every row of the matrix sums to k * diagonal
            let total: f64 = l.coselection.iter().flatten().sum();
            assert!((total - (k * k) as f64).abs() < 1e-9, "{name} layer {}: {total}", l.layer);
            assert!(l.topk_margin.unwrap() >= 0.0 && (0.0..=1.0).contains(&l.near_tie_rate.unwrap()));
            for (e, g) in l.mean_gate.iter().enumerate() {
                assert_eq!(g.is_some(), l.share[e] > 0.0);
                assert!(g.map(|g| g > 0.0 && g <= 1.0 + 1e-6).unwrap_or(true));
            }
        }
        let (lo, hi) = r.layers.iter().flat_map(|l| l.share.iter().copied()).fold((f64::INFINITY, 0f64), |(a, b), s| (a.min(s), b.max(s)));
        assert_eq!((r.health.min_share, r.health.max_share), (lo, hi));
        assert_eq!(r.health.healthy, lo >= 0.03 && hi <= 0.30);
        assert_eq!(r.health.verdict, if r.health.healthy { "OK" } else { "COLLAPSE" });
        match (&r.gear_agreement, gears) {
            (Some(g), Some(_)) => {
                assert_eq!((g.k_low, g.k_high), (2, 4));
                assert!((0.0..=1.0).contains(&g.subset_rate) && (0.0..=1.0).contains(&g.top1_same_rate));
                // in the first layer both gears see the same input, so the top-2 are the top
                // of the top-4 and the first choice is the same
                assert_eq!(g.per_layer_subset_rate[0], 1.0, "{name}");
                assert_eq!(g.per_layer_subset_rate.len(), model.cfg.n_layers);
                // the gear signal: every position but each document's last is scored
                let sig = g.signal.as_ref().unwrap_or_else(|| panic!("{name}: no gear signal"));
                assert_eq!(sig.positions, 60 - docs.len() as u64, "{name}");
                assert!(sig.ce_low.is_finite() && sig.ce_high.is_finite() && sig.ce_low > 0.0 && sig.ce_high > 0.0);
                assert!((sig.ce_low - sig.ce_high - sig.mean_gain).abs() < 1e-9);
                assert!((0.0..=1.0).contains(&sig.gain_rate));
                assert_eq!(sig.per_layer_rank_corr.len(), model.cfg.n_layers);
                for c in sig.per_layer_rank_corr.iter().chain([&sig.pooled_rank_corr]).flatten() {
                    assert!((-1.0..=1.0).contains(c), "{name}: rank correlation {c}");
                }
                assert_eq!(sig.upshift.len(), router::UPSHIFT_SHARES.len());
                for (row, want) in sig.upshift.iter().zip(router::UPSHIFT_SHARES) {
                    assert!((row.share - want).abs() <= 0.5 / sig.positions as f64 + 1e-12, "{name}: share {} for {want}", row.share);
                    // no choice of positions beats choosing by the gain itself
                    assert!(row.oracle_ce <= row.ce + 1e-9 && row.oracle_ce <= row.random_ce + 1e-9, "{name}: {row:?}");
                    assert_eq!(row.threshold.is_some(), row.share > 0.0);
                }
                // thresholds rise with the share: more positions, wider margins let in
                let th: Vec<f64> = sig.upshift.iter().filter_map(|r| r.threshold).collect();
                assert!(th.windows(2).all(|w| w[0] <= w[1]), "{name}: thresholds {th:?}");
            }
            (None, None) => {}
            other => panic!("{name}: gear agreement {other:?}"),
        }
        println!("  {name}: shares {:.3}..{:.3} {}  gears {:?}", lo, hi, r.health.verdict, r.gear_agreement.as_ref().map(|g| (g.subset_rate, g.top1_same_rate, g.signal.as_ref().map(|s| (s.mean_gain, s.pooled_rank_corr)))));
    }
    // a dense model has no router
    let dense = tiny("tiny-l1");
    let fx = Fx::load("tiny-qknorm-embfactor-sf");
    assert!(router::run(&dense, &docs_of(&fx), &RouterSpec::default(), &cancel, &mut no_progress()).unwrap_err().to_string().contains("not a MoE"));
    let moe = tiny("tiny-moe-nobias");
    let fx = Fx::load("tiny-moe-nobias");
    assert!(router::run(&moe, &docs_of(&fx), &RouterSpec { quant: Quant::Fp32, top_k: Some(99), gears: None }, &cancel, &mut no_progress()).is_err());
    assert!(router::run(&moe, &docs_of(&fx), &RouterSpec { quant: Quant::Fp32, top_k: None, gears: Some([4, 2]) }, &cancel, &mut no_progress()).is_err());
}

/// The same tools on a real export: nothing is asserted about what the model has learnt,
/// only that the measurements are well formed in both modes.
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
    let Some(moe_dir) = dirs.iter().find(|d| d.file_name().unwrap().to_string_lossy().contains("MoE")).or(dirs.first()) else {
        common::skip_root(format!("no model under {}", root.join("models").display()));
        return;
    };
    let cancel = AtomicBool::new(false);
    let model = Arc::new(Model::load(moe_dir).unwrap());
    // token-id documents without a tokenizer: a deterministic walk over the vocabulary with
    // some role and action specials in it
    let v = model.cfg.vocab_size as u32;
    let docs: Vec<Vec<u32>> = (0..4u32)
        .map(|d| (0..96u32).map(|i| if i % 17 == 5 { 20 } else if i % 23 == 7 { 4 } else { 32 + (d * 7919 + i * 104_729) % (v - 32) }).collect())
        .collect();
    let spec = FindSpec { quant: Quant::N64, selector: Selector::Class { class: TokenClass::Action, on: ClassOn::Next }, top_units: 5, ..FindSpec::default() };
    let r = find::run(&model, &docs, None, &spec, &cancel, &mut no_progress()).unwrap().unwrap();
    assert!(!r.exact && r.units.len() == 5 && r.positions_in > 0);
    println!("real {}: most selective unit for next-token action: {} #{} (selectivity {:.2})", model.id, r.units[0].site, r.units[0].index, r.units[0].selectivity.unwrap());
    let top = &r.units[0];
    let iv = Intervention::Ablate { layer: top.layer, expert: top.expert, target: top.target, indices: vec![top.index] };
    let es = EditSpec { interventions: vec![iv], quants: Quant::BOTH.to_vec(), top_k: None, docs: docs.clone(), bootstrap: Default::default(), prompts: vec![docs[0][..24].to_vec()], targets: vec![20], generate: Some(GenSpec { max_tokens: 8, ..GenSpec::default() }) };
    let er = edit::run(&model, &es, &cancel, &mut no_progress()).unwrap().unwrap();
    assert_eq!(er.modes.len(), 2);
    for m in &er.modes {
        let ce = m.ce.as_ref().unwrap();
        println!("  ablate it, {}: CE {:.4} -> {:.4} (delta {:+.5}, 95% [{:+.5}, {:+.5}]), KL {:.2e}", m.quant, ce.base, ce.edited, ce.delta, ce.ci95[0], ce.ci95[1], m.logits[0].kl);
        assert!(ce.base.is_finite() && ce.edited.is_finite());
    }
    if model.cfg.is_moe() {
        let rr = router::run(&model, &docs, &RouterSpec::default(), &cancel, &mut no_progress()).unwrap().unwrap();
        println!("  router: min share {:.3}, max share {:.3}, {} (on synthetic token walks, not a real corpus); k2 in k4 {:.3}", rr.health.min_share, rr.health.max_share, rr.health.verdict, rr.gear_agreement.as_ref().map(|g| g.subset_rate).unwrap_or(f64::NAN));
        assert_eq!(rr.layers.len(), model.cfg.n_layers);
    }
    let fit = FitSpec { site: format!("resid_post.{}", model.cfg.n_layers / 2), quant: Quant::N64, positions: Positions::Last, top_k: None, model_sha256: None };
    let vec = vector::fit(&model, &docs[..2].to_vec(), &docs[2..].to_vec(), &fit, &cancel).unwrap().unwrap();
    let sw = SweepSpec { scales: vec![0.0, 2.0], norm_matched: true, quants: Quant::BOTH.to_vec(), prompts: vec![docs[0][..24].to_vec()], targets: vec![20], pos_docs: Vec::new(), neg_docs: Vec::new(), generate: GenSpec { max_tokens: 8, ..GenSpec::default() }, top_k: None };
    let sr = vector::sweep(&model, &vec, &sw, &cancel).unwrap().unwrap();
    assert_eq!(sr.rows.len(), 4);
    for row in &sr.rows {
        println!("  steer {} scale {} ({}{}): KL to base {:.3e}", vec.site, row.scale, row.quant, if row.cross_mode { ", cross-mode" } else { "" }, row.kl_to_base);
        assert_eq!(row.cross_mode, row.quant == "fp32", "fitted in n64");
    }
}

// ---- one site surface: stored vectors, the extended sites, the reference field ---------------

/// The documents `tests/fixtures/steer/vectors-v1` was fitted on.
fn stored_docs() -> Vec<Vec<u32>> {
    vec![vec![1, 40, 41, 300, 77], vec![1, 50, 51, 52], vec![1, 90, 91, 92, 93, 94]]
}

/// Steer-vector files written before the tools shared the engine's site parser (by
/// `steer_fit` and by `latent_direction`, on `tiny-l1`) load, name the same site, fit the
/// model and apply; and the same fit today writes the same bytes.
#[test]
fn steer_vectors_written_before_the_site_change_still_load() {
    let cancel = AtomicBool::new(false);
    let dir = fixtures().join("steer").join("vectors-v1");
    let model = tiny("tiny-l1");
    for (file, site, fitted) in [("fit-resid_post.1.json", "resid_post.1", true), ("fit-ffn_out.0.json", "ffn_out.0", true), ("direction-store.json", "resid_post.1", false), ("direction-embedding.json", "embed", false)] {
        let v = SteerVector::load(&dir.join(file)).unwrap_or_else(|e| panic!("{file}: {e:#}"));
        assert_eq!((v.schema.as_str(), v.site.as_str(), v.dim), ("lain-eval/steer-vector/v1", site, model.cfg.dim), "{file}");
        assert_eq!(v.site().unwrap(), AnySite::parse(site).unwrap(), "{file}");
        assert_eq!(v.check(&model).unwrap(), fitted, "{file}: fitted on these weights");
        assert_eq!(v.has_resid_norm(), fitted, "{file}");
        let ap = ApplySpec { scale: 2.0, norm_matched: false, quants: vec![Quant::Fp32], prompts: vec![vec![1, 40, 41]], include_prompt: true, generate: GenSpec { max_tokens: 4, stop: Vec::new(), ..GenSpec::default() }, top_k: None };
        let r = vector::apply(&model, &v, &ap, &cancel).unwrap().unwrap();
        assert_eq!((r.site.as_str(), r.modes[0].generations[0].edited.len()), (site, 4), "{file}");
    }
    for site in ["resid_post.1", "ffn_out.0"] {
        let spec = FitSpec { site: site.into(), quant: Quant::Fp32, positions: Positions::Last, top_k: None, model_sha256: Some("feedc0de".into()) };
        let docs = stored_docs();
        let v = vector::fit(&model, &docs[..2], &docs[2..], &spec, &cancel).unwrap().unwrap();
        // everything but the floats is equal as written; the floats to 1e-5 of the vector's
        // largest entry (on the machine that wrote the files they are bit for bit the same,
        // another platform's libm may move a last bit)
        let old = SteerVector::load(&dir.join(format!("fit-{site}.json"))).unwrap();
        let scale = old.vector.iter().fold(0f32, |m, x| m.max(x.abs())) as f64;
        assert_eq!(v.vector.len(), old.vector.len());
        assert!(v.vector.iter().zip(&old.vector).all(|(a, b)| ((a - b).abs() as f64) <= 1e-5 * scale), "{site}: a fit today differs from the file written before the change");
        assert!((v.norm - old.norm).abs() <= 1e-5 * old.norm && (v.source.mean_resid_norm - old.source.mean_resid_norm).abs() <= 1e-5 * old.source.mean_resid_norm, "{site}");
        let strip = |mut x: SteerVector| {
            x.vector.clear();
            x.norm = 0.0;
            x.source.mean_resid_norm = 0.0;
            x
        };
        assert_eq!(strip(v), strip(old), "{site}: the file's fields other than the floats");
    }
}

/// A steering vector can sit at one head's output (`head_out.L.H`, `head_dim` wide); every
/// other extended site is refused with its reason.
#[test]
fn a_vector_at_a_head_output_and_the_sites_that_cannot_carry_one() {
    let cancel = AtomicBool::new(false);
    let model = tiny("tiny-l1");
    let docs = stored_docs();
    let head = ExtSite::HeadOut(1, 1);
    let spec = FitSpec { site: head.label(), quant: Quant::Fp32, positions: Positions::Last, top_k: None, model_sha256: None };
    let v = vector::fit(&model, &docs[..2], &docs[2..], &spec, &cancel).unwrap().unwrap();
    assert_eq!((v.site.as_str(), v.dim), ("head_out.1.1", model.cfg.head_dim()));
    assert_eq!(vector::vector_width(&model, head.into()).unwrap(), model.cfg.head_dim());
    // the definition, from direct captures of the extended site
    let last = |doc: &[u32]| {
        let mut s = Session::new(model.clone(), QuantMode::FP32);
        s.set_probe(Some(Probe::capture_ext([head])));
        s.trace_tokens(doc).pop().unwrap().get_ext(head).unwrap().to_vec()
    };
    let (a, b, c) = (last(&docs[0]), last(&docs[1]), last(&docs[2]));
    for i in 0..v.dim {
        let want = (a[i] as f64 + b[i] as f64) / 2.0 - c[i] as f64;
        assert!((v.vector[i] as f64 - want).abs() < 1e-5, "component {i}: {} vs {want}", v.vector[i]);
    }
    assert!(v.check(&model).unwrap());
    assert_eq!(v.to_edit(2.0, false, When::From(3)).unwrap(), Edit::ext(head, EditOp::add(v.vector.clone(), 2.0)).when(When::From(3)));
    // it steers: scale 0 is the unsteered model, a long push is not
    let sw = SweepSpec { scales: vec![0.0, 8.0], norm_matched: true, quants: Quant::BOTH.to_vec(), prompts: vec![docs[0].clone()], targets: Vec::new(), pos_docs: Vec::new(), neg_docs: Vec::new(), generate: GenSpec { max_tokens: 4, stop: Vec::new(), ..GenSpec::default() }, top_k: None };
    let r = vector::sweep(&model, &v, &sw, &cancel).unwrap().unwrap();
    assert_eq!(r.site, "head_out.1.1");
    for row in &r.rows {
        assert_eq!(row.kl_to_base > 0.0, row.scale != 0.0, "{row:?}");
    }
    // a head output is one of the sites the reference checks edits at, in both modes
    assert!(r.reference.edits_reference_checked && r.reference.unchecked_edits.is_empty());
    // a vector of the wrong width is refused
    let mut wide = v.clone();
    wide.vector.push(0.0);
    wide.dim += 1;
    assert!(wide.check(&model).unwrap_err().to_string().contains("head_out.1.1 is"));

    let moe = tiny("tiny-moe-nobias");
    for (m, site, reason) in [
        (&model, "ffn_gained.0", "hidden activation"),
        (&moe, "expert_gained.0.1", "hidden activation"),
        (&moe, "expert_gates.0", "capture only"),
        (&model, "sparse_mask.0", "capture only"),
        (&model, "lora_delta.0.q", "LoRA adapter"),
        (&model, "head_out.0.99", "query heads"),
        (&model, "head_out.99.0", "layers"),
        (&model, "ffn_hidden.1", "not a residual-width site"),
        (&model, "attn_pattern.0.0", "not a residual-width site"),
        (&model, "nope.3", "unknown site \"nope.3\""),
    ] {
        let err = vector::fit(m, &docs[..2], &docs[2..], &FitSpec { site: site.into(), ..spec.clone() }, &cancel).unwrap_err().to_string();
        assert!(err.contains(reason), "{site}: {err}");
        // a vector file naming the site is refused the same way
        let mut named = v.clone();
        named.site = site.into();
        let err = named.check(m).unwrap_err().to_string();
        assert!(err.contains(reason), "{site}: {err}");
    }
}

/// Every report that edits the forward pass says which of its edits sit at a site whose
/// edits the reference never checked, per mode, and reads that from the edits themselves.
#[test]
fn reports_name_the_edits_the_reference_never_checked() {
    let cancel = AtomicBool::new(false);
    let prompts = vec![vec![1u32, 40, 41, 42]];
    let edit_report = |model: &Arc<Model>, ivs: Vec<Intervention>, quants: Vec<Quant>| {
        let spec = EditSpec { interventions: ivs, quants, top_k: None, docs: Vec::new(), bootstrap: Default::default(), prompts: prompts.clone(), targets: Vec::new(), generate: None };
        edit::run(model, &spec, &cancel, &mut no_progress()).unwrap().unwrap()
    };
    let pairs = |r: &tachibana::trace::site::EditReference| r.unchecked_edits.iter().map(|u| (u.site.clone(), u.quant.clone())).collect::<Vec<_>>();
    let both = Quant::BOTH.to_vec();

    // forced experts list router.L under `sites`, but they are a routing rule, not an edit
    // of the router logits (which no reference ever checked). The rule is compared with
    // the reference in FP32: nothing is unchecked there, and n64 says FP32 only
    let moe = tiny("tiny-moe-nobias");
    let r = edit_report(&moe, vec![Intervention::ForceExperts { layer: 0, experts: vec![0, 1] }], vec![Quant::Fp32]);
    assert!(r.sites.contains(&"router.0".to_string()));
    assert!(r.reference.edits_reference_checked && r.reference.unchecked_edits.is_empty(), "{:?}", r.reference);
    let r = edit_report(&moe, vec![Intervention::ForceExperts { layer: 0, experts: vec![0, 1] }, Intervention::BanExperts { layer: 1, experts: vec![2] }], both.clone());
    assert_eq!(pairs(&r.reference), [("router.0".to_string(), "n64".to_string()), ("router.1".to_string(), "n64".to_string())]);
    assert!(r.reference.unchecked_edits.iter().all(|u| u.reason.contains("forced and banned experts") && u.reason.contains("FP32 only")));
    // a routed expert's units were compared with the reference in FP32 only
    let r = edit_report(&moe, vec![Intervention::Ablate { layer: 1, expert: Some(3), target: Target::Ffn, indices: vec![0] }], both.clone());
    assert!(!r.reference.edits_reference_checked);
    assert_eq!(pairs(&r.reference), [("expert_hidden.1.3".to_string(), "n64".to_string())]);
    let r = edit_report(&moe, vec![Intervention::Ablate { layer: 1, expert: Some(3), target: Target::Ffn, indices: vec![0] }], vec![Quant::Fp32]);
    assert!(r.reference.edits_reference_checked);
    // the main FFN in both modes is checked; the anchor only in FP32
    let dense = tiny("tiny-qknorm-embfactor-sf");
    let r = edit_report(&dense, vec![Intervention::Boost { layer: 1, expert: None, target: Target::Ffn, indices: vec![3], factor: 2.0 }], both.clone());
    assert!(r.reference.edits_reference_checked);
    let r = edit_report(&dense, vec![Intervention::Clamp { layer: 1, expert: None, target: Target::Anchor, indices: vec![3], value: 0.5 }, Intervention::Ablate { layer: 0, expert: None, target: Target::Ffn, indices: vec![1] }], both.clone());
    assert_eq!(pairs(&r.reference), [("anchor_hidden.1".to_string(), "n64".to_string())]);
    // the field is in the result itself
    let v = serde_json::to_value(&r).unwrap();
    assert_eq!(v["edits_reference_checked"], false);
    assert_eq!(v["unchecked_edits"][0]["site"], "anchor_hidden.1");
    assert!(v["unchecked_edits"][0]["reason"].as_str().unwrap().contains("FP32 only"));

    // steering vectors: resid_post is a checked site, embed / resid_mid / ffn_out are not
    let docs = stored_docs();
    let gen = GenSpec { max_tokens: 3, stop: Vec::new(), ..GenSpec::default() };
    for (site, checked) in [("resid_post.1", true), ("resid_pre.2", true), ("attn_out.0", true), ("ffn_out.0", false), ("embed", false), ("resid_mid.1", false)] {
        let fit = FitSpec { site: site.into(), quant: Quant::Fp32, positions: Positions::Last, top_k: None, model_sha256: None };
        let v = vector::fit(&dense, &docs[..2], &docs[2..], &fit, &cancel).unwrap().unwrap();
        let ap = ApplySpec { scale: 1.0, norm_matched: false, quants: both.clone(), prompts: prompts.clone(), include_prompt: true, generate: gen.clone(), top_k: None };
        let a = vector::apply(&dense, &v, &ap, &cancel).unwrap().unwrap();
        let sw = SweepSpec { scales: vec![1.0], norm_matched: false, quants: both.clone(), prompts: prompts.clone(), targets: Vec::new(), pos_docs: Vec::new(), neg_docs: Vec::new(), generate: gen.clone(), top_k: None };
        let s = vector::sweep(&dense, &v, &sw, &cancel).unwrap().unwrap();
        for r in [&a.reference, &s.reference] {
            assert_eq!(r.edits_reference_checked, checked, "{site}");
            let want: Vec<(String, String)> = if checked { Vec::new() } else { vec![(site.to_string(), "fp32".to_string()), (site.to_string(), "n64".to_string())] };
            assert_eq!(pairs(r), want, "{site}");
        }
        let v = serde_json::to_value(&s).unwrap();
        assert_eq!(v["edits_reference_checked"], checked, "{site}");
        assert_eq!(v["unchecked_edits"].as_array().unwrap().len(), if checked { 0 } else { 2 });
    }
}
