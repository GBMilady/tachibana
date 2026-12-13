//! Engine probes against the PyTorch reference (`tools/gen_probe_fixtures.py`): every probe
//! site, the steering edits, and per-component quantization plans.
//!
//! Tiny fixtures are self-contained. The real-model fixture needs the models root
//! (`$LAIN_MODELS_ROOT`, else the crate's `library/`) and is skipped without it, with a
//! `SKIP(models-root)` line per test, or fails the test under `TACHIBANA_REQUIRE_ROOT=1`.

mod common;

use tachibana::model::{AnySite, Edit, EditOp, ExtSite, KvQuant, LayerQuant, Model, Probe, QuantGrid, QuantMode, QuantPlan, Requant, Session, Site, Trace, When};
use tachibana::quant::WeightQuant;
use tachibana::registry::resolve_root;
use safetensors::{Dtype, SafeTensors};
use std::path::{Path, PathBuf};
use std::sync::Arc;

struct Fx {
    bytes: Vec<u8>,
}

impl Fx {
    fn st(&self) -> SafeTensors<'_> {
        SafeTensors::deserialize(&self.bytes).unwrap()
    }
    fn has(&self, name: &str) -> bool {
        self.st().tensor(name).is_ok()
    }
    /// (values, shape)
    fn f(&self, name: &str) -> (Vec<f32>, Vec<usize>) {
        let st = self.st();
        let t = st.tensor(name).unwrap_or_else(|_| panic!("fixture has no {name}"));
        assert_eq!(t.dtype(), Dtype::F32, "{name}");
        (t.data().chunks_exact(4).map(|b| f32::from_le_bytes(b.try_into().unwrap())).collect(), t.shape().to_vec())
    }
    fn i(&self, name: &str) -> Vec<usize> {
        let st = self.st();
        let t = st.tensor(name).unwrap_or_else(|_| panic!("fixture has no {name}"));
        assert_eq!(t.dtype(), Dtype::I64, "{name}");
        t.data().chunks_exact(8).map(|b| i64::from_le_bytes(b.try_into().unwrap()) as usize).collect()
    }
}

struct Case {
    name: String,
    model: Arc<Model>,
    fx: Fx,
    tokens: Vec<u32>,
    logit_pos: Vec<usize>,
}

fn fixtures() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures")
}

/// Every fixture whose model is available.
fn cases() -> Vec<Case> {
    let dir = fixtures().join("probe");
    let mut files: Vec<PathBuf> = match std::fs::read_dir(&dir) {
        Ok(rd) => rd.flatten().map(|e| e.path()).filter(|p| p.extension().map(|e| e == "safetensors").unwrap_or(false)).collect(),
        Err(_) => {
            common::skip_fixture("no tests/fixtures/probe (run tools/gen_probe_fixtures.py <models root>)");
            Vec::new()
        }
    };
    files.sort();
    let mut out = Vec::new();
    for f in files {
        let stem = f.file_stem().unwrap().to_string_lossy().into_owned();
        let (kind, name) = stem.split_once("__").expect("fixture name is <kind>__<model>");
        let mdir = match kind {
            "tiny" => fixtures().join("tiny").join(name),
            _ => match resolve_root(None) {
                Ok(root) if root.join("models").join(name).join("model.safetensors").is_file() => root.join("models").join(name),
                _ => {
                    common::skip_root(format!("fixture {stem}: no model {name} under the models root {}", common::root_text()));
                    continue;
                }
            },
        };
        let model = Arc::new(Model::load(&mdir).unwrap_or_else(|e| panic!("{stem}: {e:#}")));
        let fx = Fx { bytes: std::fs::read(&f).unwrap() };
        let tokens = fx.i("tokens").into_iter().map(|t| t as u32).collect();
        let logit_pos = fx.i("logit_pos");
        out.push(Case { name: stem, model, fx, tokens, logit_pos });
    }
    out
}

/// Mean and max absolute error, with the tolerance scaled by the reference's magnitude.
fn close(got: &[f32], want: &[f32], what: &str, worst: &mut f64) {
    assert_eq!(got.len(), want.len(), "{what}: length");
    let n = want.len().max(1) as f64;
    let rms = (want.iter().map(|v| (*v as f64).powi(2)).sum::<f64>() / n).sqrt().max(1.0);
    let (mut sum, mut max) = (0f64, 0f64);
    for (g, w) in got.iter().zip(want) {
        let e = (*g as f64 - *w as f64).abs();
        sum += e;
        max = max.max(e);
    }
    let mae = sum / n;
    *worst = worst.max(mae / rms);
    assert!(mae <= 1e-4 * rms && max <= 1e-3 * rms, "{what}: MAE {mae:.3e}, max {max:.3e} (reference rms {rms:.2})");
}

fn run_logits(c: &Case, plan: QuantPlan, probe: Option<Probe>, tokens: &[u32]) -> Vec<Vec<f32>> {
    let mut s = Session::with_plan(c.model.clone(), plan, c.model.capacity());
    s.set_probe(probe);
    tokens.iter().map(|&t| s.step(t).to_vec()).collect()
}

fn compare_logits(c: &Case, name: &str, got: &[Vec<f32>], positions: &[usize], worst: &mut f64) {
    let (want, shape) = c.fx.f(name);
    let v = shape[1];
    assert_eq!(shape[0], positions.len(), "{}: {name} rows", c.name);
    for (row, &p) in positions.iter().enumerate() {
        close(&got[p], &want[row * v..(row + 1) * v], &format!("{} {name} @{p}", c.name), worst);
    }
}

fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}

#[test]
fn every_site_matches_the_reference() {
    let cases = cases();
    assert!(!cases.is_empty(), "no probe fixtures (run tools/gen_probe_fixtures.py <models root>)");
    for c in &cases {
        let cfg = &c.model.cfg;
        let (nl, d, t) = (cfg.n_layers, cfg.dim, c.tokens.len());
        let mut s = Session::new(c.model.clone(), QuantMode::FP32);
        s.set_probe(Some(Probe::capture_all(cfg)));
        let mut traces: Vec<Trace> = Vec::new();
        let mut logits: Vec<Vec<f32>> = Vec::new();
        for &tok in &c.tokens {
            logits.push(s.step(tok).to_vec());
            traces.push(s.take_trace());
        }
        // a capture-only probe changes nothing
        let plain = run_logits(c, QuantPlan::FP32, None, &c.tokens);
        assert!(logits.iter().zip(&plain).all(|(a, b)| bits(a) == bits(b)), "{}: capturing changed the logits", c.name);

        let mut worst = 0f64;
        let mut n_sites = 0usize;
        compare_logits(c, "logits", &logits, &c.logit_pos, &mut worst);
        // [T, D] and [L, T, D] dumps
        let per_pos = |name: &str, site: Site, worst: &mut f64| {
            let (want, shape) = c.fx.f(name);
            assert_eq!(shape, vec![t, d], "{name}");
            for p in 0..t {
                close(traces[p].get(site).unwrap_or_else(|| panic!("{}: no {site:?}", c.name)), &want[p * d..(p + 1) * d], &format!("{} {name} @{p}", c.name), worst);
            }
        };
        per_pos("embed", Site::Embed, &mut worst);
        per_pos("final_norm", Site::FinalNorm, &mut worst);
        n_sites += 2;
        type Mk = fn(usize) -> Site;
        let layered: [(&str, Mk); 5] = [("resid_pre", Site::ResidPre), ("resid_post", Site::ResidPost), ("attn_out", Site::AttnOut), ("ffn_out", Site::FfnOut), ("resid_mid", Site::ResidMid)];
        for (name, mk) in layered {
            if !c.fx.has(name) {
                assert!(traces[0].get(mk(0)).is_none(), "{}: engine visits {name} but the reference has none", c.name);
                continue;
            }
            let (want, shape) = c.fx.f(name);
            assert_eq!(shape, vec![nl, t, d], "{name}");
            for l in 0..nl {
                for p in 0..t {
                    let off = (l * t + p) * d;
                    close(traces[p].get(mk(l)).unwrap_or_else(|| panic!("{}: no {name}.{l}", c.name)), &want[off..off + d], &format!("{} {name}.{l} @{p}", c.name), &mut worst);
                }
                n_sites += 1;
            }
        }
        // hidden activations
        let hidden: [(&str, Mk); 2] = [("ffn_hidden", Site::FfnHidden), ("anchor_hidden", Site::AnchorHidden)];
        for (name, mk) in hidden {
            if !c.fx.has(name) {
                assert!(traces[0].get(mk(0)).is_none(), "{}: engine visits {name} but the reference has none", c.name);
                continue;
            }
            let (want, shape) = c.fx.f(name);
            let hsz = shape[2];
            assert_eq!(c.model.hidden_width(mk(0)), Some(hsz), "{}: hidden_width {name}", c.name);
            for l in 0..nl {
                for p in 0..t {
                    let off = (l * t + p) * hsz;
                    close(traces[p].get(mk(l)).unwrap(), &want[off..off + hsz], &format!("{} {name}.{l} @{p}", c.name), &mut worst);
                }
                n_sites += 1;
            }
        }
        // attention patterns: the engine's vector covers the attended window only
        {
            let (want, shape) = c.fx.f("attn_pattern");
            let nh = cfg.n_heads;
            assert_eq!(shape, vec![nl, nh, t, t]);
            for l in 0..nl {
                for hh in 0..nh {
                    for p in 0..t {
                        let got = traces[p].get(Site::AttnPattern(l, hh)).unwrap();
                        let row = &want[((l * nh + hh) * t + p) * t..((l * nh + hh) * t + p + 1) * t];
                        let start = p + 1 - got.len();
                        let w = cfg.layer_window(l);
                        assert_eq!(got.len(), if w > 0 { (p + 1).min(w) } else { p + 1 }, "{} attended positions L{l}", c.name);
                        close(got, &row[start..=p], &format!("{} attn_pattern.{l}.{hh} @{p}", c.name), &mut worst);
                        assert!(row[..start].iter().chain(&row[p + 1..]).all(|v| *v == 0.0), "reference attends outside the window");
                    }
                    n_sites += 1;
                }
            }
        }
        // router and routed experts
        if c.fx.has("router_logits") {
            let (raw, shape) = c.fx.f("router_logits");
            let ne = shape[2];
            let top = c.fx.i("router_top");
            let (wts, wshape) = c.fx.f("router_wts");
            let k = wshape[2];
            let (eh, ehs) = c.fx.f("expert_hidden");
            let hsz = ehs[3];
            for l in 0..nl {
                for p in 0..t {
                    close(traces[p].get(Site::Router(l)).unwrap(), &raw[(l * t + p) * ne..(l * t + p + 1) * ne], &format!("{} router.{l} @{p}", c.name), &mut worst);
                    let sel = traces[p].get(Site::RouterTopK(l)).unwrap();
                    assert_eq!(sel.len(), 2 * k);
                    let want_top = &top[(l * t + p) * k..(l * t + p + 1) * k];
                    let want_w = &wts[(l * t + p) * k..(l * t + p + 1) * k];
                    for (j, &e) in want_top.iter().enumerate() {
                        let at = sel[..k].iter().position(|&x| x as usize == e).unwrap_or_else(|| panic!("{}: L{l} @{p} expert {e} not selected ({:?})", c.name, &sel[..k]));
                        assert!((sel[k + at] - want_w[j]).abs() < 1e-4, "{}: gate weight L{l} @{p} expert {e}", c.name);
                        let got = traces[p].get(Site::ExpertHidden(l, e)).unwrap_or_else(|| panic!("{}: no expert_hidden.{l}.{e} @{p}", c.name));
                        let off = ((l * t + p) * ne + e) * hsz;
                        close(got, &eh[off..off + hsz], &format!("{} expert_hidden.{l}.{e} @{p}", c.name), &mut worst);
                    }
                    // experts that did not run are not visited
                    let visited = traces[p].sites.iter().filter(|(s, _)| matches!(s, Site::ExpertHidden(ll, _) if *ll == l)).count();
                    assert_eq!(visited, k, "{}: experts visited L{l} @{p}", c.name);
                }
                n_sites += 2 + ne;
            }
        }
        // the logit lens on the last residual is the step's logits, bit for bit
        for p in [0, t - 1] {
            let last = traces[p].get(Site::ResidPost(nl - 1)).unwrap();
            assert_eq!(bits(&c.model.unembed(QuantMode::FP32, last)), bits(&logits[p]), "{}: unembed(resid_post.last) @{p}", c.name);
            assert_eq!(bits(&c.model.classify(QuantMode::FP32, traces[p].get(Site::FinalNorm).unwrap())), bits(&logits[p]), "{}: classify(final_norm) @{p}", c.name);
            assert_eq!(bits(traces[p].get(Site::Logits).unwrap()), bits(&logits[p]));
        }
        // every site the model declares was visited (routed experts only when they ran)
        for site in Site::all(cfg) {
            if !matches!(site, Site::ExpertHidden(..)) {
                assert!(traces[t - 1].get(site).is_some(), "{}: {site:?} declared but never visited", c.name);
            }
        }
        println!("  {:<40} {n_sites:>3} sites x {t} positions match the reference, worst MAE/rms {worst:.1e}", c.name);
    }
}

#[test]
fn steering_edits_match_the_reference() {
    for c in &cases() {
        let all: Vec<usize> = (0..c.tokens.len()).collect();
        let pos = &c.logit_pos;
        let mut worst = 0f64;
        let mut done = Vec::new();
        // a vector added to the residual stream after a block
        let e = c.fx.i("edit_resid");
        let (vec, _) = c.fx.f("edit_resid_vec");
        let got = run_logits(c, QuantPlan::FP32, Some(Probe::edits([Edit::add(Site::ResidPost(e[0]), vec.clone(), 1.0)])), &c.tokens);
        compare_logits(c, "logits_edit_resid", &got, pos, &mut worst);
        let got = run_logits(c, QuantPlan::FP32, Some(Probe::edits([Edit::add(Site::ResidPost(e[0]), vec.clone(), 1.0).when(When::At(e[1]))])), &c.tokens);
        compare_logits(c, "logits_edit_resid_at", &got, pos, &mut worst);
        // an edit at one position leaves every earlier position untouched
        let clean = run_logits(c, QuantPlan::FP32, None, &c.tokens);
        assert!((0..e[1]).all(|p| bits(&got[p]) == bits(&clean[p])), "{}: At({}) changed an earlier position", c.name, e[1]);
        assert!(bits(&got[e[1]]) != bits(&clean[e[1]]), "{}: At({}) had no effect", c.name, e[1]);
        done.push("resid add");
        if c.fx.has("edit_zero") {
            let e = c.fx.i("edit_zero");
            let got = run_logits(c, QuantPlan::FP32, Some(Probe::edits([Edit::zero(Site::FfnHidden(e[0]), vec![e[1]])])), &c.tokens);
            compare_logits(c, "logits_edit_zero", &got, pos, &mut worst);
            done.push("ffn unit zero");
        }
        if c.fx.has("edit_anchor_zero") {
            let e = c.fx.i("edit_anchor_zero");
            let got = run_logits(c, QuantPlan::FP32, Some(Probe::edits([Edit::zero(Site::AnchorHidden(e[0]), vec![e[1]])])), &c.tokens);
            compare_logits(c, "logits_edit_anchor_zero", &got, pos, &mut worst);
            done.push("anchor unit zero");
        }
        if c.fx.has("edit_expert_zero") {
            let e = c.fx.i("edit_expert_zero");
            let t2 = e[3];
            let got = run_logits(c, QuantPlan::FP32, Some(Probe::edits([Edit::zero(Site::ExpertHidden(e[0], e[1]), vec![e[2]])])), &c.tokens[..t2]);
            let positions: Vec<usize> = if t2 == c.tokens.len() { pos.clone() } else { all[..t2].to_vec() };
            compare_logits(c, "logits_edit_expert_zero", &got, &positions, &mut worst);
            done.push("expert unit zero");
            // the same unit set where the expert's w2 reads it (after expert_gain)
            let got = run_logits(c, QuantPlan::FP32, Some(Probe::edits([Edit::ext(ExtSite::ExpertGained(e[0], e[1]), EditOp::set(e[2], 0.8))])), &c.tokens[..t2]);
            compare_logits(c, "logits_edit_expert_set_gained", &got, &positions, &mut worst);
            done.push("expert unit set after gain");
        }
        if c.fx.has("edit_force") {
            let e = c.fx.i("edit_force");
            let got = run_logits(c, QuantPlan::FP32, Some(Probe::edits([Edit::force_experts(e[0], e[1..].to_vec())])), &c.tokens);
            compare_logits(c, "logits_edit_force", &got, pos, &mut worst);
            let e = c.fx.i("edit_ban");
            let got = run_logits(c, QuantPlan::FP32, Some(Probe::edits([Edit::ban_experts(e[0], e[1..].to_vec())])), &c.tokens);
            compare_logits(c, "logits_edit_ban", &got, pos, &mut worst);
            done.push("force / ban experts");
        }
        println!("  {:<40} {}: worst MAE/rms {worst:.1e}", c.name, done.join(", "));
    }
}

#[test]
fn edits_that_change_nothing_are_exact_and_scale_set_work() {
    for c in &cases() {
        let cfg = &c.model.cfg;
        let toks = &c.tokens[..c.tokens.len().min(12)];
        let clean = run_logits(c, QuantPlan::N64, None, toks);
        let l = cfg.n_layers / 2;
        let hid = if cfg.is_moe() && cfg.shared_hidden_dim == 0 { Site::ResidPost(l) } else { Site::FfnHidden(l) };
        let noop = Probe::edits([Edit::scale(hid, 0, 1.0), Edit::add(Site::ResidPost(l), vec![1.0; cfg.dim], 0.0), Edit::zero(Site::ResidMid(l), vec![]), Edit::ban_experts(l, vec![])]);
        let got = run_logits(c, QuantPlan::N64, Some(noop), toks);
        assert!(got.iter().zip(&clean).all(|(a, b)| bits(a) == bits(b)), "{}: no-op edits changed the logits", c.name);
        // Set to 0 is Zero; Scale by 0 is Zero
        let zero = run_logits(c, QuantPlan::FP32, Some(Probe::edits([Edit::zero(Site::ResidPost(l), vec![3])])), toks);
        let set = run_logits(c, QuantPlan::FP32, Some(Probe::edits([Edit::set(Site::ResidPost(l), 3, 0.0)])), toks);
        let scale = run_logits(c, QuantPlan::FP32, Some(Probe::edits([Edit::scale(Site::ResidPost(l), 3, 0.0)])), toks);
        assert!(zero.iter().zip(&set).all(|(a, b)| bits(a) == bits(b)) && zero.iter().zip(&scale).all(|(a, b)| bits(a) == bits(b)), "{}", c.name);
        let fp = run_logits(c, QuantPlan::FP32, None, toks);
        assert!(bits(&zero[0]) != bits(&fp[0]), "{}: zeroing a residual dim had no effect", c.name);
        // From(p) acts on p and later only
        let p = toks.len() / 2;
        let from = run_logits(c, QuantPlan::FP32, Some(Probe::edits([Edit::zero(Site::ResidPost(l), vec![3]).when(When::From(p))])), toks);
        assert!((0..p).all(|i| bits(&from[i]) == bits(&fp[i])), "{}: From({p}) changed an earlier position", c.name);
        assert!(bits(&from[p]) != bits(&fp[p]), "{}: From({p}) had no effect at {p}", c.name);
        // a probe attached mid-sequence acts on top of the unedited prefix
        let mut s = Session::new(c.model.clone(), QuantMode::FP32);
        s.feed(&toks[..p]);
        s.set_probe(Some(Probe::edits([Edit::zero(Site::ResidPost(l), vec![3])])));
        let mid: Vec<Vec<f32>> = toks[p..].iter().map(|&t| s.step(t).to_vec()).collect();
        assert!(mid.iter().zip(&from[p..]).all(|(a, b)| bits(a) == bits(b)), "{}: mid-sequence probe differs from When::From", c.name);
        // serde round trip of a probe
        let pr = Probe::capture([Site::AttnPattern(0, 1), Site::Logits]).with_edit(Edit::force_experts(1, vec![0, 2]).when(When::At(4)));
        let back: Probe = serde_json::from_str(&serde_json::to_string(&pr).unwrap()).unwrap();
        assert_eq!(back, pr);
    }
}

/// One quantization component at a time, against the reference with the matching switch set.
/// Weight components are deterministic, so they are held to the FP32 tolerance everywhere.
/// `act_bf8` and `kv_int8` round activations, where a 1-ulp difference can flip a level
/// (see tests/parity.rs): the first position must be strict, later ones only sane.
#[test]
fn single_component_plans_match_the_reference() {
    for c in &cases() {
        let fp = run_logits(c, QuantPlan::FP32, None, &c.tokens);
        let mut line = Vec::new();
        for comp in QuantPlan::COMPONENTS {
            let plan = QuantPlan::only(comp).unwrap();
            let got = run_logits(c, plan, None, &c.tokens);
            let name = format!("logits_plan_{comp}");
            let (want, shape) = c.fx.f(&name);
            let v = shape[1];
            let differs = c.logit_pos.iter().any(|&p| bits(&got[p]) != bits(&fp[p]));
            let ref_differs = {
                let (base, _) = c.fx.f("logits");
                base != want
            };
            assert_eq!(differs, ref_differs, "{}: {comp} changes the logits here but not in the reference (or the reverse)", c.name);
            let mut worst = 0f64;
            if matches!(comp, "act_bf8" | "kv_int8") {
                let p0 = c.logit_pos[0];
                close(&got[p0], &want[..v], &format!("{} plan {comp} @{p0}", c.name), &mut worst);
                for (row, &p) in c.logit_pos.iter().enumerate() {
                    let mae = got[p].iter().zip(&want[row * v..(row + 1) * v]).map(|(a, b)| (a - b).abs() as f64).sum::<f64>() / v as f64;
                    assert!(mae < 0.1, "{}: plan {comp} @{p} MAE {mae:.3e}", c.name);
                }
            } else {
                compare_logits(c, &name, &got, &c.logit_pos, &mut worst);
            }
            line.push(format!("{comp}{}", if differs { "" } else { "(=fp32)" }));
        }
        println!("  {:<40} {}", c.name, line.join(" "));
    }
}

#[test]
fn plans_modes_requantization_and_byte_counts() {
    for c in &cases() {
        let toks = &c.tokens[..c.tokens.len().min(10)];
        let cap = c.model.capacity();
        // QuantMode and QuantPlan agree bit for bit
        for (mode, plan) in [(QuantMode::FP32, QuantPlan::FP32), (QuantMode::N64, QuantPlan::N64)] {
            assert_eq!(QuantPlan::from(mode), plan);
            assert_eq!(plan.mode(), mode);
            let mut a = Session::with_capacity(c.model.clone(), mode, cap);
            let mut b = Session::with_plan(c.model.clone(), plan, cap);
            for &t in toks {
                assert_eq!(bits(a.step(t)), bits(b.step(t)), "{}: {mode:?} vs plan", c.name);
            }
            assert_eq!(b.quant(), mode);
        }
        assert_eq!(QuantPlan::N64.label(), "N64-QAT");
        assert_eq!(QuantPlan::only("kv_int8").unwrap().label(), "kv_int8");
        assert_eq!(QuantPlan::without("ffn").unwrap().with("ffn", true), Some(QuantPlan::N64));
        assert!(QuantPlan::only("nope").is_none());

        // requantizing with every role in FP32 leaves only activation and KV rounding
        let none = Some(WeightQuant::None);
        let all_fp = c.model.requantized(&Requant { emb: none, attn_qk: none, attn_vo: none, ffn_up: none, ffn_down: none, anchor_shared: none, router: none }).unwrap();
        let all_fp = Arc::new(all_fp);
        let mut a = Session::with_plan(all_fp.clone(), QuantPlan::N64, cap);
        let mut b = Session::with_plan(c.model.clone(), QuantPlan { act_bf8: true, kv_int8: true, ..QuantPlan::FP32 }, cap);
        for &t in toks {
            assert_eq!(bits(a.step(t)), bits(b.step(t)), "{}: requantized-to-FP32 vs act+kv plan", c.name);
        }
        // an empty spec is the same model; a what-if changes the QAT logits and nothing in FP32
        let same = Arc::new(c.model.requantized(&Requant::default()).unwrap());
        let what_if = Arc::new(c.model.requantized(&Requant { ffn_up: Some(WeightQuant::Q4(32)), ffn_down: Some(WeightQuant::Q4(32)), ..Default::default() }).unwrap());
        let logits = |m: &Arc<Model>, q: QuantMode| {
            let mut s = Session::new(m.clone(), q);
            s.feed(toks).to_vec()
        };
        assert_eq!(bits(&logits(&same, QuantMode::N64)), bits(&logits(&c.model, QuantMode::N64)));
        assert_eq!(bits(&logits(&what_if, QuantMode::FP32)), bits(&logits(&c.model, QuantMode::FP32)));
        let trained_ffn_is_q4_32 = c.model.cfg.qat_bits_ffn == 4 && c.model.cfg.qat_group_size == 32;
        if !trained_ffn_is_q4_32 {
            assert_ne!(bits(&logits(&what_if, QuantMode::N64)), bits(&logits(&c.model, QuantMode::N64)), "{}: Q4-g32 FFN what-if changed nothing", c.name);
        }

        // byte counts
        let m = c.model.resident_bytes();
        assert!(m >= c.model.n_params as usize * 4, "{}: holds at least the FP32 set", c.name);
        assert!(m <= c.model.n_params as usize * 8, "{}: at most two full sets", c.name);
        assert!(all_fp.resident_bytes() < m || c.model.cfg.qat_bits_attn == 0, "{}: an all-FP32 QAT set shares the FP32 tensors", c.name);
        let mut s = Session::new(c.model.clone(), QuantMode::FP32);
        let empty = s.resident_bytes();
        s.feed(toks);
        assert!(s.resident_bytes() >= empty);
        let est = Session::estimate_bytes(&c.model.cfg, cap);
        assert!(est >= c.model.cfg.vocab_size * 4 && est >= empty, "{}: estimate {est} vs allocated {empty}", c.name);
    }
}

/// `hidden_unit_direction` is what a unit writes per unit of activation: summed over the
/// hidden activations (and gate weights) it rebuilds the FFN output.
#[test]
fn hidden_unit_directions_rebuild_the_ffn_output() {
    for c in &cases() {
        let cfg = &c.model.cfg;
        let mut s = Session::new(c.model.clone(), QuantMode::FP32);
        s.set_probe(Some(Probe::capture_all(cfg)));
        let traces = s.trace_tokens(&c.tokens[..6]);
        let (l, tr) = (cfg.n_layers - 1, &traces[5]);
        let mut rebuilt = vec![0f64; cfg.dim];
        let mut add = |site: Site, gate: f32| {
            let Some(a) = tr.get(site) else { return };
            for (u, &act) in a.iter().enumerate() {
                if act != 0.0 {
                    let dir = c.model.hidden_unit_direction(QuantMode::FP32, site, u).unwrap();
                    for (r, dv) in rebuilt.iter_mut().zip(&dir) {
                        *r += (act * gate * dv) as f64;
                    }
                }
            }
        };
        add(Site::FfnHidden(l), 1.0);
        add(Site::AnchorHidden(l), 1.0);
        if let Some(sel) = tr.get(Site::RouterTopK(l)) {
            let k = sel.len() / 2;
            for j in 0..k {
                add(Site::ExpertHidden(l, sel[j] as usize), sel[k + j]);
            }
        }
        let want = tr.get(Site::FfnOut(l)).unwrap();
        let got: Vec<f32> = rebuilt.iter().map(|v| *v as f32).collect();
        let mut worst = 0f64;
        close(&got, want, &format!("{} ffn_out.{l} from unit directions", c.name), &mut worst);
        assert!(c.model.hidden_unit_direction(QuantMode::FP32, Site::ResidPost(l), 0).is_none());
        // classifier_row . final_norm is the token's logit
        let h = tr.get(Site::FinalNorm).unwrap();
        let logits = tr.get(Site::Logits).unwrap();
        for tok in [0u32, 7, (cfg.vocab_size - 1) as u32] {
            let row = c.model.classifier_row(QuantMode::FP32, tok);
            let dot: f64 = row.iter().zip(h).map(|(a, b)| (*a as f64) * (*b as f64)).sum();
            assert!((dot - logits[tok as usize] as f64).abs() < 1e-3, "{}: classifier_row({tok})", c.name);
        }
        assert_eq!(c.model.embedding(QuantMode::FP32, 3).len(), c.model.embedding_dim());
    }
}

// ---- engine pass 2 ---------------------------------------------------------------------------

/// Logits under activation / KV rounding: the first dumped position is strict, later ones are
/// bounded (a 1-ulp difference can flip a rounding level; see tests/parity.rs).
fn compare_rounded(c: &Case, name: &str, got: &[Vec<f32>], worst: &mut f64) {
    let (want, shape) = c.fx.f(name);
    let v = shape[1];
    let p0 = c.logit_pos[0];
    close(&got[p0], &want[..v], &format!("{} {name} @{p0}", c.name), worst);
    for (row, &p) in c.logit_pos.iter().enumerate() {
        let mae = got[p].iter().zip(&want[row * v..(row + 1) * v]).map(|(a, b)| (a - b).abs() as f64).sum::<f64>() / v as f64;
        assert!(mae < 0.1, "{}: {name} @{p} MAE {mae:.3e}", c.name);
    }
}

/// The pass-2 edits of one fixture, by the name the generator dumps them under.
fn edits2(c: &Case) -> Vec<(&'static str, Edit)> {
    let e = c.fx.i("edit2");
    let (la, lz, j, p0, hsel, uh) = (e[0], e[1], e[2], e[3], e[4], e[5]);
    let (vals, _) = c.fx.f("edit2_vals");
    let (fct, val) = (vals[0], vals[1]);
    let (vec2, _) = c.fx.f("edit2_vec");
    let hd = c.model.cfg.head_dim();
    vec![
        ("scale_resid", Edit::scale(Site::ResidPost(la), j, fct)),
        ("set_attn", Edit::set(Site::AttnOut(la), j, val)),
        ("replace_pre", Edit::replace(Site::ResidPre(la), vec2).when(When::At(p0))),
        ("head_zero", Edit::ext(ExtSite::HeadOut(la, hsel), EditOp::zero((0..hd).collect()))),
        ("set_final", Edit::set(Site::FinalNorm, j, val)),
        ("scale_hidden", Edit::scale(Site::FfnHidden(lz), uh, fct)),
        ("set_hidden", Edit::set(Site::FfnHidden(lz), uh, val)),
        ("zero_hidden", Edit::zero(Site::FfnHidden(lz), vec![uh])),
        // after expert_gain: the value is what w2 reads, whatever the unit's gain
        ("set_gained", Edit::ext(ExtSite::FfnGained(lz), EditOp::set(uh, val))),
    ]
}

/// `Scale`, `Set`, `Replace` and a zeroed head, in FP32, against the reference with a hook at
/// the same place.
#[test]
fn scale_set_replace_and_head_edits_match_the_reference() {
    for c in &cases() {
        let clean = run_logits(c, QuantPlan::FP32, None, &c.tokens);
        let mut worst = 0f64;
        let mut done = Vec::new();
        for (name, edit) in edits2(c) {
            let fx = format!("logits_edit2_{name}");
            if !c.fx.has(&fx) {
                continue;
            }
            let got = run_logits(c, QuantPlan::FP32, Some(Probe::edits([edit])), &c.tokens);
            compare_logits(c, &fx, &got, &c.logit_pos, &mut worst);
            assert!(c.logit_pos.iter().any(|&p| bits(&got[p]) != bits(&clean[p])), "{}: {name} changed nothing", c.name);
            done.push(name);
        }
        assert!(done.len() >= 5, "{}: only {done:?}", c.name);
        println!("  {:<40} {}: worst MAE/rms {worst:.1e}", c.name, done.join(", "));
    }
}

/// The same edits with the full N64 plan on. Each site sits where the reference hook sits
/// relative to the rounding: an edit at a hidden activation or a head output lands before
/// the BF8 rounding of the next linear's input, an edit to the residual stream lands before
/// the next layer computes (and rounds) its K and V.
#[test]
fn edits_under_qat_match_the_reference() {
    for c in &cases() {
        let mut worst = 0f64;
        let clean = run_logits(c, QuantPlan::N64, None, &c.tokens);
        compare_rounded(c, "logits_qat", &clean, &mut worst);
        let e = c.fx.i("edit_resid");
        let e2 = c.fx.i("edit2");
        let (mut landed, mut n_landed) = (0f64, 0usize);
        let (ref_clean, _) = c.fx.f("logits_qat");
        let (vec, _) = c.fx.f("edit_resid_vec");
        let mut all = edits2(c);
        all.push(("resid", Edit::add(Site::ResidPost(e[0]), vec, 1.0)));
        let mut done = Vec::new();
        for (name, edit) in all {
            let fx = format!("logits_qat_edit_{name}");
            if !c.fx.has(&fx) {
                continue;
            }
            let got = run_logits(c, QuantPlan::N64, Some(Probe::edits([edit])), &c.tokens);
            compare_rounded(c, &fx, &got, &mut worst);
            // the edit landed: at the dumped position where the reference's edit moves the
            // logits most, the engine's edited logits sit far closer to the reference's edited
            // logits than its unedited ones do
            let from = if name == "replace_pre" { e2[3] } else { 0 };
            let (want, shape) = c.fx.f(&fx);
            let v = shape[1];
            let d = |a: &[f32], b: &[f32]| a.iter().zip(b).map(|(x, y)| (x - y).abs() as f64).sum::<f64>() / v as f64;
            let effect = |row: usize| d(&ref_clean[row * v..(row + 1) * v], &want[row * v..(row + 1) * v]);
            let row = (0..c.logit_pos.len()).filter(|&r| c.logit_pos[r] >= from).max_by(|&a, &b| effect(a).total_cmp(&effect(b))).unwrap();
            let p = c.logit_pos[row];
            if effect(row) > 1e-3 {
                let (hit, miss) = (d(&got[p], &want[row * v..(row + 1) * v]), d(&clean[p], &want[row * v..(row + 1) * v]));
                // Strict 0.2x on Apple Accelerate (the reference BLAS); off Accelerate, later positions under
                // BF8/INT8 rounding can flip a single tie (first position is still checked strictly above).
                let force_portable = std::env::var("TACHIBANA_PORTABLE_CPU")
                    .ok()
                    .map(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "true" | "yes"))
                    .unwrap_or(false);
                let ratio = if cfg!(target_os = "macos") && !force_portable { 0.2 } else { 0.5 };
                assert!(hit < ratio * miss, "{}: QAT {name} @{p}: {hit:.2e} from the edited reference, the unedited run is {miss:.2e} from it", c.name);
                landed = landed.max(hit / miss);
                n_landed += 1;
            }
            done.push(name);
        }
        assert!(done.len() >= 6 && n_landed >= 6, "{}: only {done:?}, {n_landed} with a visible effect", c.name);
        println!("  {:<40} QAT {}: first-position worst MAE/rms {worst:.1e}; {n_landed} edits with a visible effect, worst error / effect {landed:.1e}", c.name, done.join(", "));
    }
}

/// The per-head attention output before `wo`: against the reference, and written through
/// `Model::head_write` the heads sum to the attention output.
#[test]
fn head_outputs_match_and_rebuild_the_attention_output() {
    for c in &cases() {
        let cfg = &c.model.cfg;
        let (nl, nh, hd, d, t) = (cfg.n_layers, cfg.n_heads, cfg.head_dim(), cfg.dim, c.tokens.len());
        let heads = ExtSite::heads(cfg);
        assert_eq!(heads.len(), nl * nh);
        assert_eq!(ExtSite::HeadOut(1, 2).label(), "head_out.1.2");
        let mut s = Session::new(c.model.clone(), QuantMode::FP32);
        let mut probe = Probe::capture((0..nl).map(Site::AttnOut));
        probe.capture_ext = heads;
        s.set_probe(Some(probe));
        let traces = s.trace_tokens(&c.tokens);
        let (want, shape) = c.fx.f("head_out");
        assert_eq!(shape, vec![nl, t, nh * hd]);
        let mut worst = 0f64;
        for l in 0..nl {
            for p in 0..t {
                let mut sum = vec![0f64; d];
                for h in 0..nh {
                    let got = traces[p].get_ext(ExtSite::HeadOut(l, h)).unwrap_or_else(|| panic!("{}: no head_out.{l}.{h}", c.name));
                    let off = (l * t + p) * nh * hd + h * hd;
                    close(got, &want[off..off + hd], &format!("{} head_out.{l}.{h} @{p}", c.name), &mut worst);
                    let w = c.model.head_write(QuantMode::FP32, l, h, got).unwrap();
                    for (a, b) in sum.iter_mut().zip(&w) {
                        *a += *b as f64;
                    }
                }
                let sum: Vec<f32> = sum.iter().map(|v| *v as f32).collect();
                close(&sum, traces[p].get(Site::AttnOut(l)).unwrap(), &format!("{} attn_out.{l} from heads @{p}", c.name), &mut worst);
            }
        }
        assert!(c.model.head_write(QuantMode::FP32, nl, 0, &vec![0.0; hd]).is_none() && c.model.head_write(QuantMode::FP32, 0, nh, &vec![0.0; hd]).is_none());
        println!("  {:<40} {} heads x {t} positions, worst MAE/rms {worst:.1e}", c.name, nl * nh);
    }
}

/// Activation patching in one pass: `Edit::patch_run` puts another run's activations at a
/// site, position by position.
#[test]
fn patching_a_run_needs_no_restep() {
    for c in &cases() {
        let cfg = &c.model.cfg;
        let nl = cfg.n_layers;
        let n = c.tokens.len().min(16);
        let a_toks = &c.tokens[..n];
        let b_toks: Vec<u32> = a_toks.iter().rev().copied().collect();
        for plan in [QuantPlan::FP32, QuantPlan::N64] {
            let mut s = Session::with_plan(c.model.clone(), plan, c.model.capacity());
            s.set_probe(Some(Probe::capture([Site::ResidPost(nl - 1), Site::ResidPre(nl / 2)])));
            let mut a_logits = Vec::new();
            let mut last = Vec::new();
            let mut mid = Vec::new();
            for &tok in a_toks {
                a_logits.push(s.step(tok).to_vec());
                let tr = s.take_trace();
                last.push(tr.get(Site::ResidPost(nl - 1)).unwrap().to_vec());
                mid.push(tr.get(Site::ResidPre(nl / 2)).unwrap().to_vec());
            }
            // the last residual of run A patched into run B gives run A's logits exactly
            let patch = Edit::patch_run(Site::ResidPost(nl - 1), 0, last.clone());
            assert_eq!(patch.len(), n);
            assert_eq!(patch[3], Edit::replace(Site::ResidPost(nl - 1), last[3].clone()).when(When::At(3)));
            let got = run_logits(c, plan, Some(Probe::edits(patch)), &b_toks);
            assert!(got.iter().zip(&a_logits).all(|(x, y)| bits(x) == bits(y)), "{}: patched last residual ({})", c.name, plan.label());
            // a run patched with its own activations is unchanged
            let got = run_logits(c, plan, Some(Probe::edits(Edit::patch_run(Site::ResidPre(nl / 2), 0, mid.clone()))), a_toks);
            assert!(got.iter().zip(&a_logits).all(|(x, y)| bits(x) == bits(y)), "{}: self-patch ({})", c.name, plan.label());
            // patching from position p on leaves the positions before it alone
            let p = n / 2;
            let b_clean = run_logits(c, plan, None, &b_toks);
            let got = run_logits(c, plan, Some(Probe::edits(Edit::patch_run(Site::ResidPre(nl / 2), p, mid[p..].to_vec()))), &b_toks);
            assert!((0..p).all(|i| bits(&got[i]) == bits(&b_clean[i])), "{}: patch from {p} changed an earlier position", c.name);
            assert!(bits(&got[p]) != bits(&b_clean[p]), "{}: patch from {p} had no effect", c.name);
        }
    }
}

fn cache(s: &Session, layer: usize) -> Vec<(Vec<u32>, Vec<u32>)> {
    (0..s.model.cfg.n_kv_heads).map(|g| { let (k, v) = s.kv_cache(layer, g); (bits(k), bits(v)) }).collect()
}

/// A1: an edit at a site reaches the K and V written to the cache at that position, and
/// nothing cached before it. Under the INT8 cache the edited K / V are rounded like any
/// other.
#[test]
fn an_edit_reaches_the_kv_written_at_its_position() {
    for c in &cases() {
        let cfg = &c.model.cfg;
        let (nl, hd, d) = (cfg.n_layers, cfg.head_dim(), cfg.dim);
        let n = c.tokens.len().min(12);
        let (l, p) = (nl / 2, n / 2);
        let vec: Vec<f32> = (0..d).map(|i| ((i * 37 % 19) as f32 - 9.0) * 0.21).collect();
        for plan in [QuantPlan::FP32, QuantPlan::N64] {
            let mut clean = Session::with_plan(c.model.clone(), plan, c.model.capacity());
            clean.feed(&c.tokens[..n]);
            let mut ed = Session::with_plan(c.model.clone(), plan, c.model.capacity());
            ed.set_probe(Some(Probe::edits([Edit::add(Site::ResidPre(l), vec.clone(), 1.0).when(When::At(p))])));
            ed.feed(&c.tokens[..n]);
            for layer in 0..nl {
                for (g, ((ck, cv), (ek, ev))) in cache(&clean, layer).into_iter().zip(cache(&ed, layer)).enumerate() {
                    assert_eq!(ck.len(), n * hd);
                    let what = format!("{} {} L{layer} kv head {g}", c.name, plan.label());
                    // nothing cached before the edited position moves
                    assert_eq!(&ck[..p * hd], &ek[..p * hd], "{what}: K before {p}");
                    assert_eq!(&cv[..p * hd], &ev[..p * hd], "{what}: V before {p}");
                    let at = p * hd..(p + 1) * hd;
                    if layer < l {
                        assert!(ck == ek && cv == ev, "{what}: a layer below the edit changed");
                    } else {
                        // the edited layer and every layer above it cache the edited K and V
                        assert_ne!(&ck[at.clone()], &ek[at.clone()], "{what}: K at {p} did not see the edit");
                        // (a value-residual layer whose blend weight saturates at 1 caches layer 0's V
                        // whatever its own input is)
                        if !c.model.layers[layer].v_res_alpha.map(|a| a >= 1.0).unwrap_or(false) {
                            assert_ne!(&cv[at.clone()], &ev[at.clone()], "{what}: V at {p} did not see the edit");
                        }
                    }
                    if layer == l {
                        // the edited layer's own input at later positions is untouched
                        assert_eq!(&ck[(p + 1) * hd..], &ek[(p + 1) * hd..], "{what}: K after {p}");
                    }
                }
            }
            if plan.kv_int8 {
                // what was cached at the edited position is on the INT8 grid of its head
                let (k, v) = ed.kv_cache(l, 0);
                for x in [&k[p * hd..(p + 1) * hd], &v[p * hd..(p + 1) * hd]] {
                    let m = x.iter().fold(0f32, |a, b| a.max(b.abs()));
                    assert!(m > 0.0 && x.iter().all(|e| { let q = e / (m / 127.0); (q - q.round()).abs() < 1e-3 }), "{}: edited K/V not on the INT8 grid", c.name);
                }
            }
        }
    }
}

/// A2: replacing the probe between steps and truncating re-steps bit for bit, K/V included.
#[test]
fn swapping_the_probe_and_truncating_resteps_bit_identically() {
    for c in &cases() {
        let cfg = &c.model.cfg;
        let (nl, d) = (cfg.n_layers, cfg.dim);
        let n = c.tokens.len().min(14);
        let k = n / 2;
        let toks = &c.tokens[..n];
        let pa = Probe::edits([Edit::scale(Site::ResidPost(nl / 2), 1, -2.0)]);
        let pb = Probe::edits([Edit::add(Site::ResidMid(0), vec![0.3; d], 1.0), Edit::add(Site::ResidPre(nl - 1), vec![-0.2; d], 1.0)]).with_capture(Site::Logits);
        // extended sites follow the same rule
        let pa = pa.with_edit(Edit::ext(ExtSite::HeadOut(0, 0), EditOp::scale(0, 0.5)));
        let pb = pb.with_edit(Edit::ext(ExtSite::HeadOut(nl - 1, 0), EditOp::set(0, 0.25))).with_edit(Edit::ext(ExtSite::FfnGained(0), EditOp::scale(1, 1.5))).with_capture_ext(ExtSite::FfnGained(0));
        for plan in [QuantPlan::FP32, QuantPlan::N64] {
            let cap = c.model.capacity();
            // the straight run: probe A for [0, k), probe B from k on
            let mut want = Session::with_plan(c.model.clone(), plan, cap);
            want.set_probe(Some(pa.clone()));
            let mut want_logits: Vec<Vec<f32>> = toks[..k].iter().map(|&t| want.step(t).to_vec()).collect();
            want.set_probe(Some(pb.clone()));
            want_logits.extend(toks[k..].iter().map(|&t| want.step(t).to_vec()));
            // the same after a detour: all of it under A, back to k, B, re-step
            let mut s = Session::with_plan(c.model.clone(), plan, cap);
            s.set_probe(Some(pa.clone()));
            let first: Vec<Vec<f32>> = toks.iter().map(|&t| s.step(t).to_vec()).collect();
            assert!(first[..k].iter().zip(&want_logits).all(|(a, b)| bits(a) == bits(b)));
            s.truncate(k);
            assert_eq!(s.pos(), k);
            assert_eq!(s.kv_cache(0, 0).0.len(), k * cfg.head_dim());
            s.set_probe(Some(pb.clone()));
            let again: Vec<Vec<f32>> = toks[k..].iter().map(|&t| s.step(t).to_vec()).collect();
            assert!(again.iter().zip(&want_logits[k..]).all(|(a, b)| bits(a) == bits(b)), "{}: re-step after probe swap + truncate ({})", c.name, plan.label());
            for layer in 0..nl {
                assert!(cache(&s, layer) == cache(&want, layer), "{}: K/V L{layer} after the re-step ({})", c.name, plan.label());
            }
            // and twice over: same probe, truncate, re-step
            s.truncate(k);
            let third: Vec<Vec<f32>> = toks[k..].iter().map(|&t| s.step(t).to_vec()).collect();
            assert!(third.iter().zip(&again).all(|(a, b)| bits(a) == bits(b)), "{}: second re-step", c.name);
            // removing the probe and truncating to 0 is a clean run
            s.set_probe(None);
            s.truncate(0);
            let plain: Vec<Vec<f32>> = toks.iter().map(|&t| s.step(t).to_vec()).collect();
            let fresh = run_logits(c, plan, None, toks);
            assert!(plain.iter().zip(&fresh).all(|(a, b)| bits(a) == bits(b)), "{}: probe removed", c.name);
        }
    }
}

/// A uniform grid is the plan, bit for bit; the attention halves and single layer cells
/// match the reference with the same switches set.
#[test]
fn per_layer_plans_match_the_reference() {
    for c in &cases() {
        let cfg = &c.model.cfg;
        let nl = cfg.n_layers;
        let cap = c.model.capacity();
        let run_grid = |g: &QuantGrid, toks: &[u32]| -> Vec<Vec<f32>> {
            let mut s = Session::with_grid(c.model.clone(), g.clone(), cap).unwrap();
            assert_eq!(&s.grid(), g);
            toks.iter().map(|&t| s.step(t).to_vec()).collect()
        };
        // uniform == plan
        let short = &c.tokens[..c.tokens.len().min(10)];
        let mut plans = vec![QuantPlan::FP32, QuantPlan::N64];
        plans.extend(QuantPlan::COMPONENTS.iter().map(|comp| QuantPlan::only(comp).unwrap()));
        for plan in plans {
            let g = QuantGrid::uniform(plan, nl);
            assert_eq!(g.as_plan(), Some(plan));
            assert_eq!(g.summary(), plan);
            assert_eq!(g.label(), plan.label());
            let (a, b) = (run_grid(&g, short), run_logits(c, plan, None, short));
            assert!(a.iter().zip(&b).all(|(x, y)| bits(x) == bits(y)), "{}: uniform grid vs plan {}", c.name, plan.label());
        }
        let fp = QuantGrid::uniform(QuantPlan::FP32, nl);
        let e = c.fx.i("edit2");
        let (la, lz) = (e[0], e[1]);
        let mut worst = 0f64;
        // the attention halves
        let mut qk = fp.clone();
        assert!(qk.set("attn_qk", None, true));
        assert_eq!((qk.get("attn_qk", None), qk.get("attn_vo", None), qk.get("attn", None)), (Some(true), Some(false), Some(false)));
        assert_eq!(qk.as_plan(), None);
        assert!(qk.summary().attn);
        compare_logits(c, "logits_plan_attn_qk", &run_grid(&qk, &c.tokens), &c.logit_pos, &mut worst);
        let mut vo = fp.clone();
        assert!(vo.set("attn_vo", None, true));
        compare_logits(c, "logits_plan_attn_vo", &run_grid(&vo, &c.tokens), &c.logit_pos, &mut worst);
        let mut both = qk.clone();
        both.set("attn_vo", None, true);
        assert_eq!(both, QuantGrid::uniform(QuantPlan::only("attn").unwrap(), nl));
        // one role in one layer
        let mut g = fp.clone();
        assert!(g.set("attn", Some(la), true));
        assert_eq!(g.layers[la], LayerQuant { attn_qk: true, attn_vo: true, ..Default::default() });
        assert_eq!(g.get("attn", Some(la)), Some(true));
        assert_eq!(g.get("attn", None), Some(nl == 1));
        compare_logits(c, "logits_grid_attn_layer", &run_grid(&g, &c.tokens), &c.logit_pos, &mut worst);
        let mut g = fp.clone();
        assert!(g.set("ffn", Some(lz), true));
        compare_logits(c, "logits_grid_ffn_layer", &run_grid(&g, &c.tokens), &c.logit_pos, &mut worst);
        let mut g = fp.clone();
        assert!(g.set("kv_int8", Some(la), true));
        assert_eq!(g.layers[la].kv, KvQuant::Int8);
        let got = run_grid(&g, &c.tokens);
        compare_rounded(c, "logits_grid_kv_layer", &got, &mut worst);
        if nl > 1 {
            assert!(g.label().starts_with("grid("), "{}", g.label());
        }
        // bad cells
        assert!(!g.set("attn", Some(nl), true) && !g.set("nope", None, true) && !g.set_kv(Some(nl), KvQuant::Q4));
        assert!(Session::with_grid(c.model.clone(), QuantGrid::uniform(QuantPlan::FP32, nl + 1), cap).is_err());
        // serde round trip
        let back: QuantGrid = serde_json::from_str(&serde_json::to_string(&g).unwrap()).unwrap();
        assert_eq!(back, g);
        println!("  {:<40} attn_qk, attn_vo, attn@L{la}, ffn@L{lz}, kv_int8@L{la}: worst MAE/rms {worst:.1e}", c.name);
    }
}

/// The KV precision what-if. Only INT8 has a reference (the plan test above); Q4 is checked
/// for what can be checked without one: it runs, differs from both, and is the coarser of
/// the two roundings on the cache it writes.
#[test]
fn kv_precision_what_if() {
    assert_eq!(KvQuant::parse("q4"), Some(KvQuant::Q4));
    assert_eq!(KvQuant::parse("int8").map(KvQuant::label), Some("int8"));
    assert_eq!(KvQuant::parse("int4"), None);
    assert!(KvQuant::Q4.n64_bytes_per_value() < KvQuant::Int8.n64_bytes_per_value());
    for c in &cases() {
        let cfg = &c.model.cfg;
        let (nl, hd) = (cfg.n_layers, cfg.head_dim());
        let cap = c.model.capacity();
        let toks = &c.tokens[..c.tokens.len().min(12)];
        let run = |kv: KvQuant| {
            let mut g = QuantGrid::uniform(QuantPlan::FP32, nl);
            assert!(g.set_kv(None, kv));
            let mut s = Session::with_grid(c.model.clone(), g, cap).unwrap();
            let logits: Vec<Vec<f32>> = toks.iter().map(|&t| s.step(t).to_vec()).collect();
            let (k, v) = s.kv_cache(0, 0);
            (logits, k.to_vec(), v.to_vec())
        };
        let (fp, fk, fv) = run(KvQuant::Fp32);
        let (i8l, ik, iv) = run(KvQuant::Int8);
        let (q4l, qk, qv) = run(KvQuant::Q4);
        let plan_i8 = run_logits(c, QuantPlan::only("kv_int8").unwrap(), None, toks);
        assert!(i8l.iter().zip(&plan_i8).all(|(a, b)| bits(a) == bits(b)), "{}: set_kv(Int8) vs the kv_int8 plan", c.name);
        assert!(q4l.iter().flatten().all(|v| v.is_finite()));
        let last = toks.len() - 1;
        assert!(bits(&q4l[last]) != bits(&fp[last]) && bits(&q4l[last]) != bits(&i8l[last]), "{}: Q4 KV changed nothing", c.name);
        // layer 0's cache is the same K / V rounded three ways: Q4 has at most 16 levels per
        // head-position and a larger error than INT8
        let err = |a: &[f32], b: &[f32]| a.iter().zip(b).map(|(x, y)| (x - y).abs() as f64).sum::<f64>();
        assert!(err(&qk, &fk) > err(&ik, &fk) && err(&qv, &fv) > err(&iv, &fv), "{}: Q4 is not coarser than INT8", c.name);
        for x in qk.chunks_exact(hd).chain(qv.chunks_exact(hd)) {
            let mut levels: Vec<u32> = bits(x);
            levels.sort_unstable();
            levels.dedup();
            assert!(levels.len() <= 16, "{}: {} levels in a Q4 head-position", c.name, levels.len());
        }
        // a session keeps its cache when the same grid is set again and resets on a change
        let mut s = Session::with_plan(c.model.clone(), QuantPlan::N64, cap);
        s.feed(toks);
        let same = s.grid();
        assert_eq!(same, QuantGrid::uniform(QuantPlan::N64, nl));
        s.set_grid(same.clone()).unwrap();
        assert_eq!(s.pos(), toks.len());
        let mut other = same;
        other.set_kv(Some(0), KvQuant::Q4);
        s.set_grid(other.clone()).unwrap();
        assert_eq!(s.pos(), 0);
        assert_eq!(s.grid(), other);
        assert!(s.plan().kv_int8, "the summary plan of a grid");
        s.set_plan(QuantPlan::FP32);
        assert_eq!(s.grid(), QuantGrid::uniform(QuantPlan::FP32, nl));
    }
}

/// The logit lens in both modes (risk 3): on the last residual it is the step's logits bit
/// for bit under the N64 plan too, factorized and untied heads included.
#[test]
fn the_logit_lens_is_exact_in_qat_too() {
    for c in &cases() {
        let nl = c.model.cfg.n_layers;
        for plan in [QuantPlan::FP32, QuantPlan::N64, QuantPlan::only("emb").unwrap(), QuantPlan::without("emb").unwrap()] {
            let mut s = Session::with_plan(c.model.clone(), plan, c.model.capacity());
            s.set_probe(Some(Probe::capture([Site::ResidPost(nl - 1), Site::FinalNorm])));
            for &tok in &c.tokens[..c.tokens.len().min(8)] {
                let logits = s.step(tok).to_vec();
                let tr = s.take_trace();
                assert_eq!(bits(&c.model.unembed(plan, tr.get(Site::ResidPost(nl - 1)).unwrap())), bits(&logits), "{}: unembed under {}", c.name, plan.label());
                assert_eq!(bits(&c.model.classify(plan, tr.get(Site::FinalNorm).unwrap())), bits(&logits), "{}: classify under {}", c.name, plan.label());
            }
        }
    }
}

// ---- extended sites, labels ------------------------------------------------------------------

/// The sites added after the first pass, against the reference: what the down projection is
/// given (after `expert_gain`), the block-sparse top-K mask, and the dense per-expert gates.
#[test]
fn extended_sites_match_the_reference() {
    let (mut with_gain, mut masked, mut gated) = (0usize, 0usize, 0usize);
    for c in &cases() {
        let cfg = &c.model.cfg;
        let (nl, t) = (cfg.n_layers, c.tokens.len());
        let ext = ExtSite::all(cfg);
        let mut probe = Probe::capture_all(cfg);
        probe.capture_ext = ext.clone();
        let mut s = Session::new(c.model.clone(), QuantMode::FP32);
        s.set_probe(Some(probe));
        let mut logits = Vec::new();
        let mut traces: Vec<Trace> = Vec::new();
        for &tok in &c.tokens {
            logits.push(s.step(tok).to_vec());
            traces.push(s.take_trace());
        }
        let plain = run_logits(c, QuantPlan::FP32, None, &c.tokens);
        assert!(logits.iter().zip(&plain).all(|(a, b)| bits(a) == bits(b)), "{}: capturing extended sites changed the logits", c.name);
        // a probe that captures no extended site records none
        let mut s = Session::new(c.model.clone(), QuantMode::FP32);
        s.set_probe(Some(Probe::capture_all(cfg)));
        s.step(c.tokens[0]);
        let first = s.take_trace();
        assert!(first.ext.is_empty() && first.sites == traces[0].sites, "{}: Site captures are what they were", c.name);

        let mut worst = 0f64;
        let mut seen = Vec::new();
        if c.fx.has("ffn_gained") {
            let (want, shape) = c.fx.f("ffn_gained");
            let h = shape[2];
            assert_eq!(shape[..2], [nl, t]);
            let mut differs = false;
            for l in 0..nl {
                for (p, tr) in traces.iter().enumerate() {
                    let got = tr.get_ext(ExtSite::FfnGained(l)).unwrap_or_else(|| panic!("{}: no ffn_gained.{l} @{p}", c.name));
                    close(got, &want[(l * t + p) * h..(l * t + p + 1) * h], &format!("{} ffn_gained.{l} @{p}", c.name), &mut worst);
                    // it is FfnHidden times the gain: the same bits where there is no gain
                    let hidden = tr.get(Site::FfnHidden(l)).unwrap();
                    differs |= bits(got) != bits(hidden);
                }
            }
            with_gain += usize::from(differs);
            seen.push(if differs { "ffn_gained (gain)" } else { "ffn_gained" });
        }
        if c.fx.has("expert_gained") {
            let (want, shape) = c.fx.f("expert_gained");
            let (ne, h) = (shape[2], shape[3]);
            let top = c.fx.i("router_top");
            let k = top.len() / (nl * t);
            let (gates, gshape) = c.fx.f("expert_gates");
            assert_eq!(gshape, vec![nl, t, ne]);
            for l in 0..nl {
                for (p, tr) in traces.iter().enumerate() {
                    for &e in &top[(l * t + p) * k..(l * t + p + 1) * k] {
                        let got = tr.get_ext(ExtSite::ExpertGained(l, e)).unwrap_or_else(|| panic!("{}: no expert_gained.{l}.{e} @{p}", c.name));
                        let off = ((l * t + p) * ne + e) * h;
                        close(got, &want[off..off + h], &format!("{} expert_gained.{l}.{e} @{p}", c.name), &mut worst);
                    }
                    let ran = tr.ext.iter().filter(|(s, _)| matches!(s, ExtSite::ExpertGained(ll, _) if *ll == l)).count();
                    assert_eq!(ran, k, "{}: experts visited L{l} @{p}", c.name);
                    // the dense gate vector: the same experts are non-zero, with the same weights
                    let g = tr.get_ext(ExtSite::ExpertGates(l)).unwrap_or_else(|| panic!("{}: no expert_gates.{l} @{p}", c.name));
                    let want_g = &gates[(l * t + p) * ne..(l * t + p + 1) * ne];
                    assert_eq!(g.len(), ne);
                    for e in 0..ne {
                        assert_eq!(g[e] == 0.0, want_g[e] == 0.0, "{}: expert_gates.{l} @{p}: expert {e} ran in one and not the other", c.name);
                        assert!((g[e] - want_g[e]).abs() < 1e-4, "{}: expert_gates.{l} @{p} expert {e}: {} vs {}", c.name, g[e], want_g[e]);
                    }
                    assert!((g.iter().sum::<f32>() - 1.0).abs() < 1e-5);
                    // and it is RouterTopK laid out by expert
                    let sel = tr.get(Site::RouterTopK(l)).unwrap();
                    for j in 0..k {
                        assert_eq!(g[sel[j] as usize].to_bits(), sel[k + j].to_bits());
                    }
                }
            }
            gated += 1;
            seen.push("expert_gained, expert_gates");
        }
        if c.fx.has("sparse_mask") {
            let (want, shape) = c.fx.f("sparse_mask");
            let nb = shape[2];
            assert_eq!((shape[0], shape[1], nb), (nl, t, cfg.hidden_dim / cfg.sparse_block_size));
            for l in 0..nl {
                for (p, tr) in traces.iter().enumerate() {
                    let got = tr.get_ext(ExtSite::SparseMask(l)).unwrap_or_else(|| panic!("{}: no sparse_mask.{l} @{p}", c.name));
                    assert_eq!(bits(got), bits(&want[(l * t + p) * nb..(l * t + p + 1) * nb]), "{}: sparse_mask.{l} @{p}", c.name);
                    // a dropped block is all zeros in the hidden activation
                    let hidden = tr.get(Site::FfnHidden(l)).unwrap();
                    for (b, blk) in hidden.chunks_exact(cfg.sparse_block_size).enumerate() {
                        assert!(got[b] == 1.0 || blk.iter().all(|v| *v == 0.0));
                    }
                }
            }
            assert!(want.iter().any(|v| *v == 0.0), "{}: the fixture's cap drops nothing", c.name);
            masked += 1;
            seen.push("sparse_mask");
        }
        // a gained unit's direction is its w2 column: over the units it rebuilds what the main
        // FFN writes (a dense FFN without an anchor has nothing else in FfnOut)
        if !cfg.is_moe() && cfg.shared_hidden_dim == 0 {
            let tr = &traces[t / 2];
            let act = tr.get_ext(ExtSite::FfnGained(0)).unwrap();
            let mut sum = vec![0f64; cfg.dim];
            for (u, a) in act.iter().enumerate().filter(|(_, a)| **a != 0.0) {
                let dir = c.model.gained_unit_direction(QuantMode::FP32, ExtSite::FfnGained(0), u).unwrap();
                for (acc, v) in sum.iter_mut().zip(&dir) {
                    *acc += (*a as f64) * (*v as f64);
                }
            }
            let sum: Vec<f32> = sum.iter().map(|v| *v as f32).collect();
            close(&sum, tr.get(Site::FfnOut(0)).unwrap(), &format!("{} ffn_out.0 from gained unit directions", c.name), &mut worst);
            assert!(c.model.gained_unit_direction(QuantMode::FP32, ExtSite::FfnGained(0), act.len()).is_none());
            assert!(c.model.gained_unit_direction(QuantMode::FP32, ExtSite::HeadOut(0, 0), 0).is_none());
            seen.push("gained directions");
        }
        // every extended site the model declares was visited (routed experts only when they ran)
        for site in &ext {
            assert!(!matches!(site, ExtSite::LoraDelta(..)));
            if !matches!(site, ExtSite::ExpertGained(..)) {
                assert!(traces[t - 1].get_ext(*site).is_some(), "{}: {} declared but never visited", c.name, site.label());
                assert_eq!(traces[t - 1].get_any(*site).map(bits), traces[t - 1].get_ext(*site).map(bits));
            }
        }
        // a capture-only site ignores an edit
        if let Some(site) = ext.iter().copied().find(|s| s.capture_only()) {
            let got = run_logits(c, QuantPlan::FP32, Some(Probe::edits([Edit::ext(site, EditOp::zero((0..64).collect()))])), &c.tokens[..4]);
            assert!(got.iter().zip(&plain).all(|(a, b)| bits(a) == bits(b)), "{}: an edit at {} did something", c.name, site.label());
        }
        println!("  {:<40} {}: worst MAE/rms {worst:.1e}", c.name, seen.join(", "));
    }
    assert!(with_gain >= 1 && masked >= 1 && gated >= 2, "fixtures cover a gained FFN ({with_gain}), a block cap ({masked}) and MoE gates ({gated})");
}

/// `Site::parse` / `ExtSite::parse` / `AnySite::parse` read every label, and the strings
/// the tools print for a site.
#[test]
fn site_labels_parse() {
    for c in &cases() {
        let cfg = &c.model.cfg;
        for site in Site::all(cfg) {
            assert_eq!(Site::parse(&site.label()), Some(site), "{}", site.label());
            assert_eq!(AnySite::parse(&site.label()), Some(AnySite::Base(site)));
            assert_eq!(AnySite::from(site).label(), site.label());
            // the names the tools built on the first pass use
            for name in [tachibana::trace::site_name(site), tachibana::steer::site_name(site), tachibana::latent::site_name(site)] {
                assert_eq!(Site::parse(&name), Some(site), "{name}");
            }
            assert_eq!(ExtSite::parse(&site.label()), None);
        }
        let lora = (0..7).map(|t| ExtSite::LoraDelta(cfg.n_layers - 1, t));
        for site in ExtSite::all(cfg).into_iter().chain(lora) {
            assert_eq!(ExtSite::parse(&site.label()), Some(site), "{}", site.label());
            assert_eq!(AnySite::parse(&site.label()), Some(AnySite::Ext(site)));
            assert_eq!(Site::parse(&site.label()), None);
            assert_eq!(AnySite::from(site).layer(), Some(site.layer()));
        }
    }
    assert_eq!(Site::parse("attn.1.4"), Some(Site::AttnPattern(1, 4)));
    assert_eq!(Site::parse("attn_pattern.1.4"), Some(Site::AttnPattern(1, 4)));
    assert_eq!(Site::AttnPattern(1, 4).label(), "attn_pattern.1.4");
    assert_eq!(ExtSite::parse("lora_delta.3.w2"), Some(ExtSite::LoraDelta(3, 5)));
    for bad in ["", "embed.0", "resid_post", "resid_post.x", "resid_post.2.1", "resid_post.+2", "resid_post.-1", "resid_post. 2", "expert_hidden.2", "attn.1", "nope.1", "Embed", "logits.", ".logits"] {
        assert_eq!(Site::parse(bad), None, "{bad:?}");
    }
    for bad in ["head_out.1", "head_out.1.2.3", "lora_delta.0.zz", "lora_delta.0.5", "ffn_gained", "sparse_mask.a", "expert_gates.1.2"] {
        assert_eq!(ExtSite::parse(bad), None, "{bad:?}");
        assert_eq!(AnySite::parse(bad), None, "{bad:?}");
    }
    assert!(AnySite::Base(Site::RouterTopK(0)).capture_only() && AnySite::Ext(ExtSite::ExpertGates(0)).capture_only() && !AnySite::Ext(ExtSite::HeadOut(0, 0)).capture_only());
}

/// A probe or trace that uses no extended site serializes exactly as it did before they
/// existed, and the old form still loads.
#[test]
fn first_pass_probes_and_traces_serialize_as_before() {
    let old = Probe::capture([Site::Embed, Site::ResidPost(1)]).with_edit(Edit::zero(Site::FfnHidden(0), vec![3]));
    let json = serde_json::to_string(&old).unwrap();
    assert_eq!(json, r#"{"capture":["embed",{"resid_post":1}],"edits":[{"zero":{"site":{"ffn_hidden":0},"indices":[3],"when":"always"}}]}"#);
    assert_eq!(serde_json::from_str::<Probe>(&json).unwrap(), old);
    let trace = Trace { pos: 2, token: 7, sites: vec![(Site::Logits, vec![1.0])], ..Trace::default() };
    let json = serde_json::to_string(&trace).unwrap();
    assert_eq!(json, r#"{"pos":2,"token":7,"sites":[["logits",[1.0]]]}"#);
    assert_eq!(serde_json::from_str::<Trace>(&json).unwrap(), trace);
    // with extended sites: a round trip
    let new = old.with_capture_ext(ExtSite::HeadOut(1, 2)).with_edit(Edit::ext(ExtSite::FfnGained(0), EditOp::set(3, 0.5)).when(When::At(4)));
    let back: Probe = serde_json::from_str(&serde_json::to_string(&new).unwrap()).unwrap();
    assert_eq!(back, new);
    let any = [AnySite::Base(Site::Embed), AnySite::Base(Site::AttnPattern(1, 2)), AnySite::Ext(ExtSite::LoraDelta(0, 3)), AnySite::Ext(ExtSite::SparseMask(2))];
    let back: Vec<AnySite> = serde_json::from_str(&serde_json::to_string(&any).unwrap()).unwrap();
    assert_eq!(back, any);
    assert_eq!(Edit::patch_run_ext(ExtSite::HeadOut(0, 1), 5, [vec![1.0], vec![2.0]]), vec![Edit::ext(ExtSite::HeadOut(0, 1), EditOp::replace(vec![1.0])).when(When::At(5)), Edit::ext(ExtSite::HeadOut(0, 1), EditOp::replace(vec![2.0])).when(When::At(6))]);
}
