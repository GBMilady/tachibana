//! LNLR adapter inference against the PyTorch reference (`tools/gen_lora_fixtures.py`:
//! `attach_lora` with random non-zero adapters, FP32 and full QAT) and against the cartridge
//! decoder (`tools/gen_lora_c_fixture.sh`: the real `lain_lora.c` applied to the LNLR images
//! the real `export-lnlr.py` wrote).
//!
//! Tiny fixtures are self-contained. Real-model fixtures need the models root
//! (`$LAIN_MODELS_ROOT`, else the crate's `library/`) and are skipped without it, with a
//! `SKIP(models-root)` line per test, or fail the test under `TACHIBANA_REQUIRE_ROOT=1`. The
//! registry test also reads the training repo's `lora_registry.json` when
//! `$LAIN_LORA_REGISTRY` names it.

mod common;

use tachibana::lora::{self, Adapter, Registry, RouteBank, Routed, WeightFmt};
use tachibana::model::{Edit, EditOp, ExtSite, Model, Probe, QuantPlan, Session, LORA_TARGETS};
use tachibana::registry::resolve_root;
use safetensors::tensor::TensorView;
use safetensors::{Dtype, SafeTensors};
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;

/// The engine's tolerances, as in tests/parity.rs.
const MAE_TOL: f64 = 1e-4;
const MAX_TOL: f64 = 1e-3;

fn dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/lora")
}

struct Fx {
    bytes: Vec<u8>,
}

impl Fx {
    fn st(&self) -> SafeTensors<'_> {
        SafeTensors::deserialize(&self.bytes).unwrap()
    }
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
    tiny: bool,
    model: Arc<Model>,
    adapter: Arc<Adapter>,
    adapter_bytes: Vec<u8>,
    fx: Fx,
    tokens: Vec<u32>,
    logit_pos: Vec<usize>,
}

/// Every fixture whose model is available. A real-model fixture without its model is a
/// skip of the calling test (`tests/common/mod.rs`).
fn cases() -> Vec<Case> {
    load_cases(true)
}

/// For a test that uses only the tiny cases: a real model that is missing is nothing it
/// skips, so it is passed over without a skip line. (The real cases still load when they
/// can, as before; the caller filters on `tiny`.)
fn cases_for_tiny() -> Vec<Case> {
    load_cases(false)
}

fn load_cases(uses_real: bool) -> Vec<Case> {
    let mut files: Vec<PathBuf> = match std::fs::read_dir(dir()) {
        Ok(rd) => rd.flatten().map(|e| e.path()).filter(|p| p.to_string_lossy().ends_with(".expect.safetensors")).collect(),
        Err(_) => Vec::new(),
    };
    files.sort();
    let mut out = Vec::new();
    for f in files {
        let stem = f.file_name().unwrap().to_string_lossy().trim_end_matches(".expect.safetensors").to_string();
        let (kind, name) = stem.split_once("__").expect("fixture name is <kind>__<model>");
        let mdir = match kind {
            "tiny" => Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/tiny").join(name),
            _ => match resolve_root(None) {
                Ok(root) if root.join("models").join(name).join("model.safetensors").is_file() => root.join("models").join(name),
                _ => {
                    if uses_real {
                        common::skip_root(format!("fixture {stem}: no model {name} under the models root {}", common::root_text()));
                    }
                    continue;
                }
            },
        };
        let model = Arc::new(Model::load(&mdir).unwrap_or_else(|e| panic!("{stem}: {e:#}")));
        let apath = dir().join(format!("{stem}.adapter.safetensors"));
        let adapter = Arc::new(Adapter::load(&apath).unwrap_or_else(|e| panic!("{stem}: {e:#}")));
        let fx = Fx { bytes: std::fs::read(&f).unwrap() };
        let tokens = fx.i("tokens").into_iter().map(|t| t as u32).collect();
        let logit_pos = fx.i("logit_pos");
        let tiny = kind == "tiny";
        out.push(Case { name: stem, tiny, model, adapter, adapter_bytes: std::fs::read(&apath).unwrap(), fx, tokens, logit_pos });
    }
    assert!(!out.is_empty(), "no LoRA fixtures (run tools/gen_lora_fixtures.py <models root>)");
    out
}

/// Mean and max absolute error against the reference's magnitude (`floor` keeps a tiny
/// reference from making the tolerance vanish).
fn close(got: &[f32], want: &[f32], floor: f64, what: &str, worst: &mut f64) {
    assert_eq!(got.len(), want.len(), "{what}: length");
    let n = want.len().max(1) as f64;
    let rms = (want.iter().map(|v| (*v as f64).powi(2)).sum::<f64>() / n).sqrt().max(floor);
    let (mut sum, mut max) = (0f64, 0f64);
    for (g, w) in got.iter().zip(want) {
        let e = (*g as f64 - *w as f64).abs();
        sum += e;
        max = max.max(e);
    }
    let mae = sum / n;
    *worst = worst.max(mae / rms);
    assert!(mae <= 1e-4 * rms && max <= 1e-3 * rms, "{what}: MAE {mae:.3e}, max {max:.3e} (reference rms {rms:.3})");
}

fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}

fn same(a: &[Vec<f32>], b: &[Vec<f32>]) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(x, y)| bits(x) == bits(y))
}

fn run(model: &Arc<Model>, plan: QuantPlan, adapter: Option<&Arc<Adapter>>, tokens: &[u32]) -> Vec<Vec<f32>> {
    let mut s = Session::with_plan(model.clone(), plan, model.capacity());
    s.set_adapter(adapter.cloned()).unwrap();
    tokens.iter().map(|&t| s.step(t).to_vec()).collect()
}

/// `(MAE, max error)` over a full logit vector, in logit units.
fn abs_err(got: &[f32], want: &[f32]) -> (f64, f64) {
    let (mut sum, mut max) = (0f64, 0f64);
    for (g, w) in got.iter().zip(want) {
        let e = (*g as f64 - *w as f64).abs();
        sum += e;
        max = max.max(e);
    }
    (sum / want.len().max(1) as f64, max)
}

/// The engine's FP32 tolerances (tests/parity.rs): MAE < 1e-4 and max error < 1e-3 in logit
/// units, at every dumped position; `close` also holds them relative to the reference.
fn strict(c: &Case, name: &str, got: &[Vec<f32>], worst: &mut f64) {
    let (want, shape) = c.fx.f(name);
    let v = shape[1];
    assert_eq!(shape[0], c.logit_pos.len());
    for (row, &p) in c.logit_pos.iter().enumerate() {
        let want = &want[row * v..(row + 1) * v];
        close(&got[p], want, 1.0, &format!("{} {name} @{p}", c.name), worst);
        let (mae, max) = abs_err(&got[p], want);
        assert!(mae < MAE_TOL && max < MAX_TOL, "{} {name} @{p}: MAE {mae:.3e}, max {max:.3e}", c.name);
    }
}

/// QAT rounds activations and K/V, where a 1-ulp difference can flip a level
/// (tests/parity.rs): the first position is strict, later ones bounded. Returns the worst
/// later MAE and how many leading dumped positions met the strict tolerances.
fn prefix_exact(c: &Case, name: &str, got: &[Vec<f32>], worst: &mut f64) -> (f64, usize) {
    let (want, shape) = c.fx.f(name);
    let v = shape[1];
    let p0 = c.logit_pos[0];
    close(&got[p0], &want[..v], 1.0, &format!("{} {name} @{p0}", c.name), worst);
    let (mae0, max0) = abs_err(&got[p0], &want[..v]);
    assert!(mae0 < MAE_TOL && max0 < MAX_TOL, "{} {name} @{p0}: MAE {mae0:.3e}, max {max0:.3e}", c.name);
    let (mut worst_mae, mut leading, mut still) = (0f64, 0usize, true);
    for (row, &p) in c.logit_pos.iter().enumerate() {
        let (mae, max) = abs_err(&got[p], &want[row * v..(row + 1) * v]);
        assert!(mae < 0.1, "{}: {name} @{p} MAE {mae:.3e}", c.name);
        worst_mae = worst_mae.max(mae);
        still &= mae < MAE_TOL && max < MAX_TOL;
        leading += usize::from(still);
    }
    (worst_mae, leading)
}

/// Reads every tensor of a safetensors adapter, lets `edit` change it, and writes it back
/// with the same metadata.
fn rewrite(bytes: &[u8], edit: impl Fn(&str, &mut Vec<f32>, &mut Vec<usize>) -> bool) -> Vec<u8> {
    let (_, meta) = SafeTensors::read_metadata(bytes).unwrap();
    let md: Option<HashMap<String, String>> = meta.metadata().clone();
    let st = SafeTensors::deserialize(bytes).unwrap();
    let mut owned: Vec<(String, Vec<usize>, Vec<u8>)> = Vec::new();
    for name in st.names() {
        let t = st.tensor(name).unwrap();
        let mut vals: Vec<f32> = t.data().chunks_exact(4).map(|b| f32::from_le_bytes(b.try_into().unwrap())).collect();
        let mut shape = t.shape().to_vec();
        if edit(name, &mut vals, &mut shape) {
            owned.push((name.to_string(), shape, vals.iter().flat_map(|v| v.to_le_bytes()).collect()));
        }
    }
    owned.sort();
    let views: Vec<(String, TensorView<'_>)> = owned.iter().map(|(n, s, d)| (n.clone(), TensorView::new(Dtype::F32, s.clone(), d).unwrap())).collect();
    safetensors::serialize(views, &md).unwrap()
}

#[test]
fn adapters_match_the_reference_in_fp32_and_qat() {
    for c in &cases() {
        let cfg = &c.model.cfg;
        let a = &c.adapter;
        a.compatible(cfg).unwrap_or_else(|e| panic!("{}: {e}", c.name));
        assert_eq!((a.rank, a.alpha, a.n_layers, a.dim), (4, 8.0, cfg.n_layers, cfg.dim), "{}", c.name);
        assert_eq!(a.gain(), 2.0);
        assert_eq!(a.hidden_dim, lora::model_hidden(cfg), "{}: W1/W2 go to the dense FFN or the MoE shared expert", c.name);
        let targets = c.fx.i("targets");
        assert_eq!(a.targets(), targets.iter().map(|&t| LORA_TARGETS[t]).collect::<Vec<_>>(), "{}", c.name);
        assert_eq!(lora::TARGETS, LORA_TARGETS);

        let mut worst = 0f64;
        // the base model, to anchor the comparison
        let base = run(&c.model, QuantPlan::FP32, None, &c.tokens);
        strict(c, "base_fp32", &base, &mut worst);
        // FP32 with the adapter, capturing every adapted linear's delta in layer 0
        let mut s = Session::with_plan(c.model.clone(), QuantPlan::FP32, c.model.capacity());
        s.set_adapter(Some(a.clone())).unwrap();
        s.set_probe(Some(Probe::capture_ext(targets.iter().map(|&t| ExtSite::LoraDelta(0, t)))));
        let mut got = Vec::new();
        let mut traces = Vec::new();
        for &tok in &c.tokens {
            got.push(s.step(tok).to_vec());
            traces.push(s.take_trace());
        }
        strict(c, "lora_fp32", &got, &mut worst);
        assert!(c.logit_pos.iter().all(|&p| bits(&got[p]) != bits(&base[p])), "{}: the adapter changed nothing", c.name);
        // capturing the delta does not change the run
        assert!(same(&got, &run(&c.model, QuantPlan::FP32, Some(a), &c.tokens)), "{}: capturing lora_delta changed the logits", c.name);
        let mut worst_delta = 0f64;
        for &t in &targets {
            let name = format!("delta0_{}", LORA_TARGETS[t]);
            let (want, shape) = c.fx.f(&name);
            let (rows, w) = (shape[0], shape[1]);
            assert_eq!(rows, c.tokens.len(), "{name}");
            assert_eq!(ExtSite::LoraDelta(0, t).label(), format!("lora_delta.0.{}", LORA_TARGETS[t]));
            assert_eq!(ExtSite::parse(&ExtSite::LoraDelta(0, t).label()), Some(ExtSite::LoraDelta(0, t)));
            for p in 0..rows {
                let d = traces[p].get_ext(ExtSite::LoraDelta(0, t)).unwrap_or_else(|| panic!("{}: no {name} @{p}", c.name));
                close(d, &want[p * w..(p + 1) * w], 1e-3, &format!("{} {name} @{p}", c.name), &mut worst_delta);
            }
        }
        // full QAT: Q4 / Q2 base weights, BF8 inputs (the delta reads the rounded input too),
        // INT8 KV; the adapter's own matrices stay FP32
        let base_q = run(&c.model, QuantPlan::N64, None, &c.tokens);
        let mut worst_q = 0f64;
        let (mae_base, lead_base) = prefix_exact(c, "base_qat", &base_q, &mut worst_q);
        let got_q = run(&c.model, QuantPlan::N64, Some(a), &c.tokens);
        let (mae_lora, lead_lora) = prefix_exact(c, "lora_qat", &got_q, &mut worst_q);
        println!("  {:<34} targets {:<16} FP32 worst MAE/rms {worst:.1e}, delta {worst_delta:.1e}; QAT first position {worst_q:.1e}, strict prefix base {lead_base} / adapter {lead_lora} of {}, later MAE base {mae_base:.1e} / adapter {mae_lora:.1e}", c.name, a.targets().join(","), c.logit_pos.len());
    }
}

/// A delta of zero must not perturb a single bit: zero `B`, zero runtime scale, and no
/// adapter are the same run.
#[test]
fn a_zero_adapter_is_bit_identical_to_no_adapter() {
    for c in &cases() {
        let toks = &c.tokens[..c.tokens.len().min(12)];
        let zero_b = rewrite(&c.adapter_bytes, |name, vals, _| {
            if name.ends_with(".lora_B") {
                vals.fill(0.0);
            }
            true
        });
        let zero = Arc::new(Adapter::from_safetensors(&zero_b, "zero", None, None).unwrap());
        assert_eq!(zero.target_mask, c.adapter.target_mask);
        for plan in [QuantPlan::FP32, QuantPlan::N64] {
            let base = run(&c.model, plan, None, toks);
            assert!(same(&run(&c.model, plan, Some(&zero), toks), &base), "{}: zero-B adapter ({})", c.name, plan.label());
            let mut s = Session::with_plan(c.model.clone(), plan, c.model.capacity());
            s.set_adapter(Some(c.adapter.clone())).unwrap();
            s.set_adapter_scale(0.0);
            let off: Vec<Vec<f32>> = toks.iter().map(|&t| s.step(t).to_vec()).collect();
            assert!(same(&off, &base), "{}: scale 0 ({})", c.name, plan.label());
            // a zero delta is still visible at its site
            let mut s = Session::with_plan(c.model.clone(), plan, c.model.capacity());
            s.set_adapter(Some(zero.clone())).unwrap();
            let t0 = (0..7).find(|&t| zero.has_target(t)).unwrap();
            s.set_probe(Some(Probe::capture_ext([ExtSite::LoraDelta(0, t0)])));
            s.step(toks[0]);
            let tr = s.take_trace();
            assert!(tr.get_ext(ExtSite::LoraDelta(0, t0)).unwrap().iter().all(|v| *v == 0.0));
        }
    }
}

/// One line of a `.delta.txt`: `key=value` fields.
fn field<'a>(line: &'a str, key: &str) -> &'a str {
    let at = line.find(&format!("{key}=")).unwrap_or_else(|| panic!("no {key} in {line}")) + key.len() + 1;
    line[at..].split(' ').next().unwrap()
}

/// Every LNLR image the real exporter wrote, read here and by the cartridge's own decoder.
#[test]
fn lnlr_images_decode_as_the_cartridge_does() {
    let mut files: Vec<PathBuf> = std::fs::read_dir(dir()).unwrap().flatten().map(|e| e.path()).filter(|p| p.extension().map(|e| e == "lnlr").unwrap_or(false)).collect();
    files.sort();
    assert!(files.len() >= 12, "LNLR fixtures missing (run tools/gen_lora_fixtures.py with --training-repo)");
    let mut by_fmt = [0usize; 3];
    for f in &files {
        let name = f.file_name().unwrap().to_string_lossy().into_owned();
        let bytes = std::fs::read(f).unwrap();
        let a = Adapter::load(f).unwrap_or_else(|e| panic!("{name}: {e:#}"));
        let fmt = name.rsplit('.').nth(1).unwrap();
        assert_eq!(a.weight_fmt.label(), fmt, "{name}");
        by_fmt[a.weight_fmt as usize] += 1;
        assert_eq!(lora::HEADER_BYTES + a.payload_bytes(a.weight_fmt), bytes.len(), "{name}: payload size");
        assert!(a.payload_bytes(a.weight_fmt) <= lora::SCRATCH_MAX, "{name}: the exporter refuses a bank over the scratch size");
        assert!(a.rank <= lora::MAX_RANK && a.n_layers <= lora::MAX_LAYERS);

        let txt = std::fs::read_to_string(dir().join(format!("{name}.delta.txt"))).unwrap_or_else(|_| panic!("{name}: no .delta.txt (run tools/gen_lora_c_fixture.sh)"));
        let mut lines = txt.lines();
        let bank = lines.next().unwrap();
        assert!(bank.starts_with("bank "));
        assert_eq!(field(bank, "name"), a.name, "{name}");
        assert_eq!(field(bank, "domain"), a.domain_tag);
        assert_eq!(field(bank, "keywords"), a.keywords);
        assert_eq!(field(bank, "aff"), format!("{}..{}", a.aff_min, a.aff_max));
        assert_eq!(field(bank, "wired_min"), a.wired_min.to_string());
        assert_eq!(field(bank, "layers"), a.n_layers.to_string());
        assert_eq!(field(bank, "dim"), a.dim.to_string());
        assert_eq!(field(bank, "kv"), a.kv_dim.to_string());
        assert_eq!(field(bank, "hidden"), a.hidden_dim.to_string());
        assert_eq!(field(bank, "rank"), a.rank.to_string());
        assert_eq!(field(bank, "mask"), a.target_mask.to_string());
        assert_eq!(field(bank, "fmt"), (a.weight_fmt as usize).to_string());
        assert_eq!(field(bank, "alpha").parse::<f32>().unwrap(), a.alpha);
        // the cartridge accepted and activated it
        assert_eq!(lines.next().unwrap(), "active 0 active", "{name}");
        // lain_lora_score on three turns
        let want: Vec<i32> = lines.next().unwrap().strip_prefix("score ").unwrap().split(' ').map(|v| v.parse().unwrap()).collect();
        let sc = |prompt: &str, aff: i32, wired: i32| lora::score(&a.keywords, a.aff_min as i32, a.aff_max as i32, a.wired_min as i32, prompt, aff, wired);
        assert_eq!(vec![sc("tell me about the Wired and my navi", 0, 50), sc("heartwired", 500, 0), sc("", -100, 40)], want, "{name}: score");
        // lain_lora_apply for every layer and target
        let (mut n, mut worst) = (0usize, 0f64);
        for line in lines {
            let mut it = line.split(' ');
            assert_eq!(it.next(), Some("d"));
            let layer: usize = it.next().unwrap().parse().unwrap();
            let target: usize = it.next().unwrap().parse().unwrap();
            let want: Vec<f32> = it.map(|v| v.parse().unwrap()).collect();
            let in_dim = if target == 5 { a.hidden_dim } else { a.dim };
            let out_dim = match target {
                1 | 2 => a.kv_dim,
                4 | 6 => a.hidden_dim,
                _ => a.dim,
            };
            let x: Vec<f32> = (0..in_dim).map(|i| ((i * 37 + layer * 11 + target * 5) % 101) as f32 / 50.0 - 1.0).collect();
            let got = a.delta(layer, target, &x, out_dim, 1.0).unwrap_or_else(|| panic!("{name}: no delta L{layer} target {target}"));
            close(&got, &want, 1e-3, &format!("{name} L{layer} {}", LORA_TARGETS[target]), &mut worst);
            // the wrong width is refused, as lain_lora_apply refuses it
            assert!(a.delta(layer, target, &x[1..], out_dim, 1.0).is_none() && a.delta(layer, target, &x, out_dim + 1, 1.0).is_none());
            n += 1;
        }
        assert_eq!(n, a.n_layers * a.target_mask.count_ones() as usize, "{name}: one delta per layer and target");

        // against the state dict it was exported from: FP32 is the same numbers, INT8 and
        // Q4_0 are that rounded
        let stem = name.split('.').next().unwrap();
        let src = Adapter::load(&dir().join(format!("{stem}.adapter.safetensors"))).unwrap();
        assert_eq!((src.n_layers, src.dim, src.kv_dim, src.hidden_dim, src.rank, src.target_mask, src.alpha), (a.n_layers, a.dim, a.kv_dim, a.hidden_dim, a.rank, a.target_mask, a.alpha), "{name}");
        assert_eq!((src.keywords.as_str(), src.aff_min, src.aff_max, src.wired_min), (a.keywords.as_str(), a.aff_min, a.aff_max, a.wired_min));
        assert_eq!(src.payload_bytes(a.weight_fmt), a.payload_bytes(a.weight_fmt));
        let (mut err, mut mag) = (0f64, 0f64);
        for layer in 0..a.n_layers {
            for t in (0..7).filter(|&t| a.has_target(t)) {
                let ((sa, sb), (la, lb)) = (src.matrices(layer, t).unwrap(), a.matrices(layer, t).unwrap());
                if a.weight_fmt == WeightFmt::Fp32 {
                    assert!(bits(sa) == bits(la) && bits(sb) == bits(lb), "{name}: FP32 matrices L{layer} target {t}");
                }
                for (x, y) in sa.iter().zip(la).chain(sb.iter().zip(lb)) {
                    err += (x - y).abs() as f64;
                    mag += x.abs() as f64;
                }
            }
        }
        let rel = err / mag;
        let bound = match a.weight_fmt {
            WeightFmt::Fp32 => 0.0,
            WeightFmt::Int8 => 0.01,
            WeightFmt::Q4_0 => 0.12,
        };
        assert!(rel <= bound, "{name}: mean rounding error {rel:.4} of the mean magnitude");
        println!("  {name:<44} {n:>3} deltas match lain_lora_apply (worst MAE/rms {worst:.1e}); vs the state dict {rel:.4}");
    }
    assert!(by_fmt.iter().all(|&n| n > 0), "fp32, int8 and q4_0 images: {by_fmt:?}");
}

/// The FP32 LNLR image and the state dict are one adapter: the same logits, bit for bit.
/// The rounded images give nearby logits.
#[test]
fn lnlr_and_state_dict_adapters_give_the_same_logits() {
    for c in cases_for_tiny().iter().filter(|c| c.tiny) {
        let toks = &c.tokens[..c.tokens.len().min(16)];
        let want = run(&c.model, QuantPlan::FP32, Some(&c.adapter), toks);
        let base = run(&c.model, QuantPlan::FP32, None, toks);
        let dist = |a: &[Vec<f32>], b: &[Vec<f32>]| a.iter().flatten().zip(b.iter().flatten()).map(|(x, y)| (x - y).abs() as f64).sum::<f64>() / (a.len() * a[0].len()) as f64;
        let effect = dist(&want, &base);
        let mut line = Vec::new();
        for fmt in ["fp32", "int8", "q4_0"] {
            let a = Arc::new(Adapter::load(&dir().join(format!("{}.{fmt}.lnlr", c.name))).unwrap());
            a.compatible(&c.model.cfg).unwrap();
            let got = run(&c.model, QuantPlan::FP32, Some(&a), toks);
            if fmt == "fp32" {
                assert!(same(&got, &want), "{}: FP32 LNLR vs state dict", c.name);
            } else {
                let off = dist(&got, &want);
                assert!(off > 0.0 && off < 0.5 * effect, "{}: {fmt} image is {off:.3e} from the FP32 adapter, whose whole effect is {effect:.3e}", c.name);
                line.push(format!("{fmt} {:.1}% of the adapter's effect", 100.0 * off / effect));
            }
        }
        println!("  {:<34} {}", c.name, line.join(", "));
    }
}

#[test]
fn the_loader_refuses_what_does_not_fit() {
    let cases = cases_for_tiny();
    let tiny: Vec<&Case> = cases.iter().filter(|c| c.tiny).collect();
    let c = tiny[0];
    let img = std::fs::read(dir().join(format!("{}.fp32.lnlr", c.name))).unwrap();
    Adapter::from_lnlr(&img).unwrap();
    let err = |b: &[u8]| format!("{:#}", Adapter::from_lnlr(b).err().expect("should be refused"));
    // header
    assert!(err(&img[..100]).contains("truncated"));
    let mut b = img.clone();
    b[0] = b'X';
    assert!(err(&b).contains("not an LNLR"));
    let mut b = img.clone();
    b[7] = 2; // version
    assert!(err(&b).contains("not an LNLR"));
    // payload: a flipped bit fails the CRC, a short file fails the size check
    let mut b = img.clone();
    let last = b.len() - 1;
    b[last] ^= 1;
    assert!(err(&b).to_lowercase().contains("crc"), "{}", err(&b));
    assert!(Adapter::from_lnlr(&img[..img.len() - 16]).is_err());
    // a header that disagrees with its payload (rank raised, CRC untouched)
    let mut b = img.clone();
    b[137] = 5;
    assert!(Adapter::from_lnlr(&b).is_err());
    for (off, val) in [(137usize, 0u8), (137, 33), (129, 0), (129, 33), (141, 3), (139, 0)] {
        let mut b = img.clone();
        b[off] = val;
        assert!(Adapter::from_lnlr(&b).is_err(), "header byte {off} = {val} accepted");
    }

    // an adapter for another model: every pair of different tiny models is refused, by the
    // loader's own shape check or by the session, and the session is left as it was
    for a in &tiny {
        for m in &tiny {
            let fits = a.adapter.compatible(&m.model.cfg);
            let mut s = Session::with_plan(m.model.clone(), QuantPlan::FP32, m.model.capacity());
            s.feed(&m.tokens[..4]);
            let before = bits(s.logits());
            if a.name == m.name {
                assert!(fits.is_ok());
                continue;
            }
            let (ac, mc) = (&a.model.cfg, &m.model.cfg);
            let same_shape = ac.n_layers == mc.n_layers && ac.dim == mc.dim && ac.kv_dim() == mc.kv_dim() && lora::model_hidden(ac) == lora::model_hidden(mc) && (ac.ffn_type == "swiglu") == (mc.ffn_type == "swiglu");
            assert_eq!(fits.is_ok(), same_shape, "{} on {}: {fits:?}", a.name, m.name);
            if !same_shape {
                let e = s.set_adapter(Some(a.adapter.clone())).unwrap_err();
                assert!(e.contains(&a.adapter.name), "{e}");
                assert!(s.set_adapter_keep_cache(Some(a.adapter.clone())).is_err());
                assert!(s.adapter().is_none() && s.pos() == 4 && bits(s.logits()) == before, "{} on {}: a refused adapter changed the session", a.name, m.name);
                assert!(!a.adapter.route_bank(Some(mc)).eligible);
            }
        }
    }

    // state dicts with shapes that do not hold together
    let bad = |edit: &dyn Fn(&str, &mut Vec<f32>, &mut Vec<usize>) -> bool| Adapter::from_safetensors(&rewrite(&c.adapter_bytes, edit), "bad", None, None);
    // B's rank differs from A's
    assert!(bad(&|n, v, s| {
        if n == "layers.0.q.lora_B" {
            s[1] -= 1;
            v.truncate(s[0] * s[1]);
        }
        true
    })
    .is_err());
    // A without its B
    assert!(bad(&|n, _, _| n != "layers.1.o.lora_B").is_err());
    // one layer with a different input width
    assert!(bad(&|n, v, s| {
        if n == "layers.1.q.lora_A" {
            s[1] -= 2;
            v.truncate(s[0] * s[1]);
        }
        true
    })
    .is_err());
    // a target present in one layer only
    assert!(bad(&|n, _, _| !(n.starts_with("layers.0.v."))).is_err());
    // no LoRA tensors at all
    assert!(bad(&|_, _, _| false).is_err());
    // the layer count the caller expects
    assert!(Adapter::from_safetensors(&c.adapter_bytes, "x", None, Some(c.model.cfg.n_layers)).is_ok());
    assert!(Adapter::from_safetensors(&c.adapter_bytes, "x", None, Some(c.model.cfg.n_layers + 1)).is_err());
    // alpha: the argument wins over the metadata
    let half = Adapter::from_safetensors(&c.adapter_bytes, "x", Some(4.0), None).unwrap();
    assert_eq!((half.alpha, half.gain()), (4.0, 1.0));
    // not an adapter at all
    assert!(Adapter::from_safetensors(b"hello", "x", None, None).is_err());
    assert!(Adapter::load(&dir().join("no-such-file.lnlr")).is_err());
}

/// Any number of adapters can be loaded; a session has one active and can switch between
/// turns. The base weights are shared and untouched.
#[test]
fn adapters_attach_per_session_and_switch_between_turns() {
    for c in cases_for_tiny().iter().filter(|c| c.tiny) {
        let cfg = &c.model.cfg;
        let toks = &c.tokens[..c.tokens.len().min(12)];
        let k = toks.len() / 2;
        let a = c.adapter.clone();
        // a second adapter: the same matrices at half the strength
        let b = Arc::new(Adapter::from_safetensors(&c.adapter_bytes, "half", Some(4.0), None).unwrap());
        let base = run(&c.model, QuantPlan::FP32, None, toks);
        let with_a = run(&c.model, QuantPlan::FP32, Some(&a), toks);
        let with_b = run(&c.model, QuantPlan::FP32, Some(&b), toks);
        assert!(!same(&with_a, &base) && !same(&with_b, &base) && !same(&with_a, &with_b));
        let model_bytes = c.model.resident_bytes();

        // two sessions of one model, each with its own adapter, interleaved
        let mut sa = Session::with_plan(c.model.clone(), QuantPlan::FP32, c.model.capacity());
        let mut sb = Session::with_plan(c.model.clone(), QuantPlan::FP32, c.model.capacity());
        let mut s0 = Session::with_plan(c.model.clone(), QuantPlan::FP32, c.model.capacity());
        sa.set_adapter(Some(a.clone())).unwrap();
        sb.set_adapter(Some(b.clone())).unwrap();
        assert_eq!(sa.adapter().map(|x| x.name.as_str()), Some(c.name.as_str()));
        for (i, &t) in toks.iter().enumerate() {
            assert_eq!(bits(sa.step(t)), bits(&with_a[i]), "{}", c.name);
            assert_eq!(bits(sb.step(t)), bits(&with_b[i]), "{}", c.name);
            assert_eq!(bits(s0.step(t)), bits(&base[i]), "{}: the base model moved", c.name);
        }
        assert_eq!(c.model.resident_bytes(), model_bytes);
        assert!(a.resident_bytes() > 0 && a.resident_bytes() < model_bytes);

        // setting the same adapter again keeps the turn; another one starts over
        sa.set_adapter(Some(a.clone())).unwrap();
        assert_eq!(sa.pos(), toks.len());
        sa.set_adapter(Some(b.clone())).unwrap();
        assert_eq!(sa.pos(), 0);
        let again: Vec<Vec<f32>> = toks.iter().map(|&t| sa.step(t).to_vec()).collect();
        assert!(same(&again, &with_b), "{}: switched to the second adapter", c.name);
        sa.set_adapter(None).unwrap();
        assert!(sa.pos() == 0 && sa.adapter().is_none());
        let again: Vec<Vec<f32>> = toks.iter().map(|&t| sa.step(t).to_vec()).collect();
        assert!(same(&again, &base), "{}: adapter removed", c.name);

        // the runtime scale: 0.5 of the full adapter is the half-alpha adapter; out of range clamps
        let mut s = Session::with_plan(c.model.clone(), QuantPlan::FP32, c.model.capacity());
        assert_eq!(s.adapter_scale(), 1.0);
        s.set_adapter_scale(0.5); // no adapter: nothing to scale
        assert_eq!(s.adapter_scale(), 1.0);
        s.set_adapter(Some(a.clone())).unwrap();
        s.set_adapter_scale(0.5);
        let scaled: Vec<Vec<f32>> = toks.iter().map(|&t| s.step(t).to_vec()).collect();
        assert!(same(&scaled, &with_b), "{}: scale 0.5 vs alpha / 2", c.name);
        s.set_adapter_scale(7.0);
        assert_eq!(s.adapter_scale(), 2.0);
        s.set_adapter_scale(-1.0);
        assert_eq!(s.adapter_scale(), 0.0);
        s.set_adapter_scale(1.0);
        s.set_adapter_scale(f32::NAN); // lain_lora_set_scale: not >= 0 is 0
        assert_eq!(s.adapter_scale(), 0.0);
        s.set_adapter_scale(f32::INFINITY);
        assert_eq!(s.adapter_scale(), 2.0);
        assert_eq!(s.pos(), toks.len(), "the scale leaves the cache alone");
        // the first adapted linear of layer 0 reads the same input whatever the scale
        let t0 = (0..7).find(|&t| a.has_target(t)).unwrap();
        let delta_at = |scale: f32| {
            let mut s = Session::with_plan(c.model.clone(), QuantPlan::FP32, c.model.capacity());
            s.set_adapter(Some(a.clone())).unwrap();
            s.set_adapter_scale(scale);
            s.set_probe(Some(Probe::capture_ext([ExtSite::LoraDelta(0, t0)])));
            s.step(toks[0]);
            s.take_trace().get_ext(ExtSite::LoraDelta(0, t0)).unwrap().to_vec()
        };
        let (one, two) = (delta_at(1.0), delta_at(2.0));
        assert!(one.iter().zip(&two).all(|(x, y)| (2.0 * x).to_bits() == y.to_bits()), "{}: delta at scale 2", c.name);

        // attaching mid-turn without clearing the cache: the prefix stays the base model's
        let mut s = Session::with_plan(c.model.clone(), QuantPlan::FP32, c.model.capacity());
        s.feed(&toks[..k]);
        s.set_adapter_keep_cache(Some(a.clone())).unwrap();
        assert_eq!(s.pos(), k);
        let tail: Vec<Vec<f32>> = toks[k..].iter().map(|&t| s.step(t).to_vec()).collect();
        assert!(bits(&tail[0]) != bits(&base[k]) && bits(&tail[0]) != bits(&with_a[k]), "{}: mid-turn attach", c.name);
        let hd = cfg.head_dim();
        let (kc, _) = s.kv_cache(0, 0);
        let (k0, _) = s0.kv_cache(0, 0);
        assert_eq!(bits(&kc[..k * hd]), bits(&k0[..k * hd]), "{}: cached prefix", c.name);
        if a.has_target(1) {
            assert_ne!(bits(&kc[k * hd..]), bits(&k0[k * hd..]), "{}: K after the attach", c.name);
        }
        // an edit at the delta site steers the adapter: zeroing every delta is the base model
        let mut s = Session::with_plan(c.model.clone(), QuantPlan::FP32, c.model.capacity());
        s.set_adapter(Some(a.clone())).unwrap();
        let width = cfg.dim.max(lora::model_hidden(cfg));
        let kill = (0..cfg.n_layers).flat_map(|l| (0..7).map(move |t| Edit::ext(ExtSite::LoraDelta(l, t), EditOp::zero((0..width).collect()))));
        s.set_probe(Some(Probe::edits(kill)));
        let dead: Vec<Vec<f32>> = toks.iter().map(|&t| s.step(t).to_vec()).collect();
        assert!(same(&dead, &base), "{}: every delta zeroed at its site", c.name);
    }
}

#[test]
fn routing_is_the_cartridge_rule() {
    // the bond gate and the keywords, exactly as lain_lora_score counts them
    let bank = |kw: &str, lo: i32, hi: i32, wired: i32| RouteBank { keywords: kw.into(), aff_min: lo, aff_max: hi, wired_min: wired, eligible: true };
    let banks = vec![bank("wired,protocol,layer", -100, 10, 60), bank("tea,bear,home", 20, 100, 101), bank("knights,lisp", -100, -20, 101)];
    // no keyword, bond 50: only the second bank's bond gate opens
    assert_eq!(lora::route(&banks, "hello", 50, 0), Some(Routed { index: 1, score: 6 }));
    // a keyword outweighs a gate
    assert_eq!(lora::route(&banks, "tell me about the Knights", 50, 0), Some(Routed { index: 2, score: 10 }));
    // keyword + bond gate + wired gate
    assert_eq!(lora::route(&banks, "which layer of the Wired?", 0, 70), Some(Routed { index: 0, score: 31 }));
    // a tie goes to the lower slot
    let two = vec![bank("navi", 0, 0, 101), bank("navi", 0, 0, 101)];
    assert_eq!(lora::route(&two, "my NAVI", 0, 0).map(|r| r.index), Some(0));
    // nothing scores: the base model
    assert_eq!(lora::route(&[bank("x", 1, 0, 101)], "hello", 0, 0), None);
    assert_eq!(lora::route(&[], "hello", 0, 0), None);
    // keywords start words, case folded, spaces around commas ignored
    assert!(lora::keyword_hit("the Wired", "wire") && !lora::keyword_hit("rewired", "wire") && lora::keyword_hit("re-wired", "wire"));
    assert_eq!(lora::score(" navi , wired ,,", 1, 0, 101, "NAVI wired", 0, 0), 20);

    // a registry file, read from a path
    let tmp = std::env::temp_dir().join(format!("lain-eval-lora-registry-{}.json", std::process::id()));
    std::fs::write(
        &tmp,
        r#"{"schema_version": 2, "scratch_max_bytes": 262144, "banks": [
            {"slot": 1, "id": "a", "filename": "a.bin", "name": "A", "domain_tag": "wired", "keywords": "wired,protocol", "aff_min": -100, "aff_max": 100, "wired_min": 60, "rank": 4, "alpha": 8.0, "targets": ["q", "v"], "weight_fmt": "int8", "role": "persona"},
            {"slot": 2, "id": "b", "keywords": "tea", "aff_min": 20, "aff_max": 100, "wired_min": 101}
        ]}"#,
    )
    .unwrap();
    let reg = Registry::load(&tmp).unwrap();
    std::fs::remove_file(&tmp).ok();
    assert_eq!((reg.schema_version, reg.banks.len()), (2, 2));
    assert_eq!(reg.banks[0].targets, vec!["q", "v"]);
    assert_eq!(reg.route("the wired protocol", 0, 0).map(|(b, s)| (b.id.as_str(), s)), Some(("a", 26)));
    assert_eq!(reg.route("tea?", 50, 0).map(|(b, s)| (b.id.as_str(), s)), Some(("b", 16)));
    assert_eq!(reg.route("nothing", 0, 0).map(|(b, s)| (b.id.as_str(), s)), Some(("a", 6)));
    assert_eq!(reg.route("nothing", -120, 0).map(|(b, _)| b.id.as_str()), None);
    assert!(Registry::load(&tmp).is_err());

    // the training repo's registry, when the caller names it
    match std::env::var_os("LAIN_LORA_REGISTRY") {
        Some(p) => {
            let reg = Registry::load(Path::new(&p)).unwrap();
            assert!(!reg.banks.is_empty());
            let banks = reg.route_banks();
            assert_eq!(banks.len(), reg.banks.len());
            for (i, b) in reg.banks.iter().enumerate() {
                // each bank wins a turn made of its own first keyword at a bond inside its gate
                let kw = b.keywords.split(',').next().unwrap().trim();
                if kw.is_empty() || b.aff_min > b.aff_max {
                    continue;
                }
                let r = lora::route(&banks, kw, b.aff_min, 0).unwrap();
                assert!(r.score >= 16 && r.index <= i, "{}: routed to slot index {} with {}", b.id, r.index, r.score);
            }
            println!("  {} banks in the registry; e.g. \"the wired\" at bond 0, sync 80 -> {:?}", reg.banks.len(), reg.route("the wired", 0, 80).map(|(b, s)| (b.id.clone(), s)));
        }
        None => common::skip_input("the training repo's registry: $LAIN_LORA_REGISTRY not set"),
    }
}
