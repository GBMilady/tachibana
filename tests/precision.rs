//! Precision / quant suite (`tachibana::precision`).
//!
//! The reference checks need only the crate's fixtures: the tiny random-init models and
//! `tests/fixtures/precision/` (`tools/gen_precision_fixtures.py <models root>
//! --train-tools <Lain-Language-Model/tools/train>`). The real-model table runs when the
//! models root exists (`cargo test --test precision real -- --ignored --nocapture`); without
//! it those tests print a `SKIP(models-root)` line, or fail under `TACHIBANA_REQUIRE_ROOT=1`.
//! Nothing is written anywhere.

mod common;

use tachibana::eval::data::{self, Dataset, DatasetSpec, LongDocs};
use tachibana::eval::score::Mask;
use tachibana::eval::stats::BootstrapSpec;
use tachibana::config::ModelConfig;
use tachibana::model::{Model, QuantMode, QuantPlan, Session, QAT};
use tachibana::precision::kv::{self, KvSpec, RANGES};
use tachibana::precision::matrix::{self, MatrixSpec};
use tachibana::precision::report::{self, PrecisionSpec};
use tachibana::precision::roles;
use tachibana::precision::whatif::{self, WhatIfSpec};
use tachibana::registry::{self, Entry, Support};
use tachibana::tok::Tokenizer;
use safetensors::SafeTensors;
use serde_json::Value;
use sha2::{Digest, Sha256};
use std::path::{Path, PathBuf};
use std::sync::atomic::AtomicBool;
use std::sync::Arc;

fn fixtures() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures")
}

fn read_json(p: &Path) -> Value {
    serde_json::from_str(&std::fs::read_to_string(p).unwrap_or_else(|e| panic!("{}: {e}", p.display()))).unwrap()
}

fn tiny_names() -> Vec<String> {
    let mut v: Vec<String> = std::fs::read_dir(fixtures().join("precision")).unwrap().flatten().filter_map(|e| e.file_name().to_string_lossy().strip_suffix(".json").map(str::to_string)).filter(|n| n != "hot_rdram").collect();
    v.sort();
    assert!(v.len() >= 10, "tests/fixtures/precision is incomplete: run tools/gen_precision_fixtures.py");
    v
}

fn tiny(name: &str) -> (Entry, Arc<Model>) {
    let dir = fixtures().join("tiny").join(name);
    let model = Arc::new(Model::load(&dir).unwrap_or_else(|e| panic!("{name}: {e:#}")));
    let entry = Entry { id: name.to_string(), dir, display_name: name.to_string(), family: "tiny".into(), stage: String::new(), n64_tps: None, rdram_mb: None, val_ce: None, plain_lain_ce: None, notes: String::new(), params: None, fp_counterpart: None, target_label: None, memory_unit: None, cfg: Some(model.cfg.clone()), support: Support::Ok };
    (entry, model)
}

/// Token documents with role and action specials, IDs below the tiny models' 512 vocab.
fn docs() -> Dataset {
    data::load(&DatasetSpec::Tokens { path: "docs.json".into(), name: Some("lain".into()), long_docs: LongDocs::Truncate }, Some(&fixtures().join("eval")), None).unwrap()
}

fn sha(w: &[f32]) -> String {
    let mut h = Sha256::new();
    for v in w {
        h.update(v.to_le_bytes());
    }
    h.finalize().iter().map(|b| format!("{b:02x}")).collect()
}

fn no_cancel() -> AtomicBool {
    AtomicBool::new(false)
}

/// Which tensors each component covers and the values they are quantized to, against the
/// reference's own module roles and `fake_quant_weight_ste`.
#[test]
fn role_map_matches_the_reference() {
    let mut tensors = 0;
    for name in tiny_names() {
        let want = read_json(&fixtures().join("precision").join(format!("{name}.json")));
        let want = want["roles"].as_object().unwrap();
        let (_, model) = tiny(&name);
        let weights = model.named_weights(QAT);
        let infos = roles::tensors(&model);
        assert_eq!(weights.len(), want.len(), "{name}: tensor count");
        assert_eq!(infos.len(), want.len(), "{name}: roles::tensors count");
        for ((key, w), info) in weights.iter().zip(&infos) {
            let r = want.get(key).unwrap_or_else(|| panic!("{name}: the reference has no {key}"));
            assert_eq!(&info.key, key, "{name}: roles::tensors order");
            assert_eq!(roles::role_of(key), r["plan_role"].as_str(), "{name}: plan component of {key}");
            assert_eq!(roles::whatif_role_of(key), r["whatif_role"].as_str(), "{name}: what-if role of {key}");
            assert_eq!(info.quant.label(), r["quantizer"].as_str().unwrap(), "{name}: trained quantizer of {key}");
            assert_eq!(sha(w), r["sha256"].as_str().unwrap(), "{name}: {key} is not bit-identical to the reference's fake-quant");
            tensors += 1;
        }
        // a component is present exactly when the reference quantizes one of its tensors
        for info in roles::describe(&model).iter().filter(|i| !matches!(i.role.as_str(), "act_bf8" | "kv_int8")) {
            let any = want.values().any(|r| r["plan_role"] == info.role.as_str() && r["quantizer"] != "FP");
            assert_eq!(info.present, any, "{name}: presence of {}", info.role);
        }
        // the reference's torch roles: emb_proj and wcls are attn-role modules filed under emb
        for (key, r) in want {
            let expect = match r["torch_role"].as_str().unwrap() {
                "functional" => "emb",
                "attn" if matches!(key.as_str(), "emb_proj.weight" | "wcls.weight") => "emb",
                "attn" | "attn_qk_t3" => "attn",
                "ffn" | "expert" => "ffn",
                "shared" => "anchor_shared",
                "router" => "router",
                other => panic!("{name}: unknown torch role {other}"),
            };
            assert_eq!(r["plan_role"], expect, "{name}: {key}");
        }
    }
    println!("role map: {tensors} tensors over {} tiny models bit-identical, roles and quantizers as the reference", tiny_names().len());
}

fn logits_of(model: &Arc<Model>, plan: QuantPlan, tokens: &[u32]) -> Vec<Vec<f32>> {
    let mut s = Session::with_plan(model.clone(), plan, model.capacity());
    tokens.iter().map(|&t| s.step(t).to_vec()).collect()
}

fn fx_logits(st: &SafeTensors, name: &str) -> Vec<f32> {
    st.tensor(name).unwrap_or_else(|_| panic!("fixture has no {name}")).data().chunks_exact(4).map(|b| f32::from_le_bytes(b.try_into().unwrap())).collect()
}

/// (worst MAE, worst max) over positions, and the same at position 0 only.
fn errs(got: &[Vec<f32>], want: &[f32]) -> (f64, f64, f64, f64) {
    let v = got[0].len();
    let (mut mae, mut max, mut mae0, mut max0) = (0f64, 0f64, 0f64, 0f64);
    for (t, row) in got.iter().enumerate() {
        let w = &want[t * v..(t + 1) * v];
        let e: Vec<f64> = row.iter().zip(w).map(|(a, b)| (*a as f64 - *b as f64).abs()).collect();
        let (m, x) = (e.iter().sum::<f64>() / v as f64, e.iter().cloned().fold(0.0, f64::max));
        if t == 0 {
            (mae0, max0) = (m, x);
        }
        mae = mae.max(m);
        max = max.max(x);
    }
    (mae, max, mae0, max0)
}

/// Logits with one role isolated, against the reference with its own switches set to match.
/// Plans without activation or KV rounding are exact (1e-4); the others are held to the QAT
/// tolerance of `tests/parity.rs`: strict at the first position, bounded after it.
#[test]
fn isolated_roles_match_the_reference_logits() {
    let mut checked = 0;
    for name in tiny_names() {
        let path = fixtures().join("precision").join(format!("{name}.safetensors"));
        if !path.is_file() {
            continue;
        }
        let bytes = std::fs::read(&path).unwrap();
        let st = SafeTensors::deserialize(&bytes).unwrap();
        let tokens: Vec<u32> = st.tensor("tokens").unwrap().data().chunks_exact(8).map(|b| i64::from_le_bytes(b.try_into().unwrap()) as u32).collect();
        let (_, model) = tiny(&name);
        let weight_roles = ["emb", "attn", "ffn", "anchor_shared", "router"];
        let weights_on = weight_roles.iter().fold(QuantPlan::FP32, |p, r| p.with(r, true).unwrap());
        let mut cases: Vec<(String, QuantPlan, bool)> = vec![("all_off".into(), QuantPlan::FP32, true), ("all_on".into(), QuantPlan::N64, false)];
        for c in QuantPlan::COMPONENTS {
            let exact = weight_roles.contains(&c);
            cases.push((format!("only_{c}"), QuantPlan::only(c).unwrap(), exact));
            cases.push((format!("without_{c}"), QuantPlan::without(c).unwrap(), false));
            if exact {
                cases.push((format!("weights_without_{c}"), weights_on.with(c, false).unwrap(), true));
            }
        }
        for (key, plan, exact) in cases {
            let got = logits_of(&model, plan, &tokens);
            let (mae, max, mae0, max0) = errs(&got, &fx_logits(&st, &key));
            if exact {
                assert!(mae < 1e-4 && max < 1e-3, "{name} {key}: MAE {mae:.3e} max {max:.3e}");
            } else {
                assert!(mae0 < 1e-4 && max0 < 1e-3, "{name} {key}: first position MAE {mae0:.3e} max {max0:.3e}");
                assert!(mae < 0.1, "{name} {key}: post-flip MAE {mae:.3e}");
            }
            checked += 1;
        }
        // identities: the all-off and all-on plans are the two QuantModes exactly
        let mut a = Session::new(model.clone(), QuantMode::FP32);
        let mut b = Session::new(model.clone(), QuantMode::N64);
        for (t, &tok) in tokens.iter().enumerate() {
            let (fa, fb) = (a.step(tok).to_vec(), b.step(tok).to_vec());
            assert!(logits_of(&model, QuantPlan::FP32, &tokens[..=t])[t].iter().zip(&fa).all(|(x, y)| x.to_bits() == y.to_bits()), "{name}: all-off is not QuantMode::FP32");
            assert!(logits_of(&model, QuantPlan::N64, &tokens[..=t])[t].iter().zip(&fb).all(|(x, y)| x.to_bits() == y.to_bits()), "{name}: all-on is not QuantMode::N64");
        }
    }
    assert!(checked > 100, "only {checked} plan cases checked");
    println!("isolated roles: {checked} (model, plan) logit sets match the reference");
}

/// Every admissible what-if quantizer gives weights bit-identical to
/// `fake_quant_weight_ste` with the same arguments; inadmissible ones are skipped with the
/// reference's reason.
#[test]
fn whatif_weights_match_the_reference() {
    let (mut admitted, mut skipped) = (0, 0);
    for name in tiny_names() {
        let want = read_json(&fixtures().join("precision").join(format!("{name}.json")));
        let want = want["whatif"].as_object().unwrap();
        let (_, model) = tiny(&name);
        let cands = whatif::candidates(&model);
        let mut roles_got: Vec<&str> = cands.iter().map(|c| c.role).collect();
        roles_got.sort();
        roles_got.dedup();
        assert_eq!(roles_got, want.keys().map(String::as_str).collect::<Vec<_>>(), "{name}: what-if roles");
        for c in &cands {
            let w = &want[c.role][&c.quantizer];
            assert!(!w.is_null(), "{name}: the reference table has no {} {}", c.role, c.quantizer);
            if let Some(reason) = w.get("skipped").and_then(|x| x.as_str()) {
                assert_eq!(c.skipped, Some(reason), "{name}: {} {} should be skipped", c.role, c.quantizer);
                skipped += 1;
                continue;
            }
            assert_eq!(c.skipped, None, "{name}: {} {} is admissible in the reference", c.role, c.quantizer);
            let m = model.requantized(&c.requant).unwrap_or_else(|e| panic!("{name}: {} {}: {e:#}", c.role, c.quantizer));
            let mut n = 0;
            for (key, weights) in m.named_weights(QAT) {
                if roles::whatif_role_of(&key) != Some(c.role) {
                    continue;
                }
                assert_eq!(sha(weights), w[&key].as_str().unwrap_or_else(|| panic!("{name}: no reference hash for {key}")), "{name}: {} as {}: {key} differs from fake_quant_weight_ste", c.role, c.quantizer);
                n += 1;
            }
            assert_eq!(n, w.as_object().unwrap().len(), "{name}: {} {} tensor count", c.role, c.quantizer);
            // the trained flag is exactly "this is what the role already is"
            let same = model.named_weights(QAT).iter().zip(m.named_weights(QAT)).all(|((_, a), (_, b))| a.len() == b.len() && a.iter().zip(b.iter()).all(|(x, y)| x.to_bits() == y.to_bits()));
            if c.trained {
                assert!(same, "{name}: {} {} is marked trained but changes the weights", c.role, c.quantizer);
            }
            admitted += 1;
        }
        for (role, table) in want {
            for q in table.as_object().unwrap().keys() {
                assert!(cands.iter().any(|c| c.role == role && &c.quantizer == q), "{name}: candidate {role} {q} is missing");
            }
        }
    }
    assert!(admitted > 150 && skipped > 0, "admitted {admitted}, skipped {skipped}");
    println!("what-if: {admitted} (model, role, quantizer) weight sets bit-identical; {skipped} skipped with the reference's reason");
}

#[test]
fn hot_rdram_matches_training() {
    let table = read_json(&fixtures().join("precision/hot_rdram.json"));
    let table = table.as_object().unwrap();
    assert!(table.len() >= 12);
    for (name, row) in table {
        let cfg: ModelConfig = serde_json::from_value(row["config"].clone()).unwrap();
        let want = row["hot_rdram_mib"].as_f64().unwrap();
        let got = roles::hot_rdram_mib(&cfg);
        assert!((got - want).abs() < 0.0051, "{name}: {got} vs estimate_hot_rdram_mib {want}");
    }
    println!("hot RDRAM: {} configs equal training's estimate_hot_rdram_mib", table.len());
}

fn matrix_spec(threads: usize) -> MatrixSpec {
    MatrixSpec { threads, bootstrap: BootstrapSpec { resamples: 300, ..Default::default() }, ..Default::default() }
}

/// The matrix's arithmetic: deltas are differences of the scored plans, the interaction is
/// what is left, absent components are not scored, a plan against itself is exactly zero.
#[test]
fn matrix_identities() {
    let models = [tiny("tiny-p2-siliconmax"), tiny("tiny-qknorm-embfactor-sf"), tiny("tiny-fp16attn-global")];
    let ds = [docs()];
    let spec = matrix_spec(4);
    let rep = matrix::run(&models, &ds, &spec, &no_cancel(), &mut |_| {}).unwrap().unwrap();
    assert_eq!(rep.schema, "lain-eval/precision-matrix/v1");
    assert_eq!(rep.cells.len(), 3);
    for (cell, (_, model)) in rep.cells.iter().zip(&models) {
        let ce = |plan: QuantPlan| cell.plans.iter().find(|p| p.plan == plan).map(|p| p.ce);
        let present = roles::present(model);
        let n_present = QuantPlan::COMPONENTS.iter().filter(|c| present.get(c) == Some(true)).count();
        assert_eq!(cell.plans.len(), 2 + 2 * n_present, "{}: scorings", cell.model_id);
        assert_eq!(cell.fp32_ce, ce(QuantPlan::FP32).unwrap());
        assert_eq!(cell.n64_ce, ce(QuantPlan::N64).unwrap());
        assert!((cell.total.nats - (cell.n64_ce - cell.fp32_ce)).abs() < 1e-12);
        let mut sum_in = 0.0;
        for k in &cell.components {
            if !k.info.present {
                assert!(k.cost_in.is_none() && k.cost_out.is_none(), "{}: absent {} was scored", cell.model_id, k.info.role);
                continue;
            }
            let (cin, cout) = (k.cost_in.unwrap(), k.cost_out.unwrap());
            assert!((cin.nats - (ce(QuantPlan::only(&k.info.role).unwrap()).unwrap() - cell.fp32_ce)).abs() < 1e-12, "{} cost_in", k.info.role);
            assert!((cout.nats - (cell.n64_ce - ce(QuantPlan::without(&k.info.role).unwrap()).unwrap())).abs() < 1e-12, "{} cost_out", k.info.role);
            assert!(cin.ci95[0] <= cin.nats + 1e-9 && cin.nats <= cin.ci95[1] + 1e-9);
            assert!(k.info.bits_per_weight.is_some());
            sum_in += cin.nats;
        }
        assert!((cell.interaction.unwrap() - (cell.total.nats - sum_in)).abs() < 1e-12, "{}: interaction", cell.model_id);
        assert_eq!(cell.trained_plan, roles::trained_plan(model));
        // gate arithmetic
        let g = &cell.gate_qat;
        assert!((g.ppl_delta_pct - 100.0 * (g.ppl_n64 - g.ppl_fp32) / g.ppl_fp32).abs() < 1e-9);
        assert_eq!(g.basis, "lain_turns");
        assert!(g.as_training);
        assert!(g.ci95_pct[0] <= g.ppl_delta_pct + 1e-9 && g.ppl_delta_pct <= g.ci95_pct[1] + 1e-9);
        if cell.model_id == "tiny-p2-siliconmax" {
            assert!(cell.plans.iter().all(|p| p.moe_health.is_some()), "MoE health under each plan");
            assert_eq!(cell.top_k, Some(model.native_top_k()));
        }
    }
    // fp16 attention: emb and attn stay FP, so those components are absent
    let fp16 = &rep.cells[2];
    assert!(!fp16.components.iter().find(|c| c.info.role == "attn").unwrap().info.present);
    assert!(!fp16.components.iter().find(|c| c.info.role == "emb").unwrap().info.present);

    // the gate verdict follows the interval, never the point estimate alone
    let g = &rep.cells[0].gate_qat;
    for (threshold, want) in [(g.ci95_pct[1] + 1.0, "pass"), (g.ci95_pct[0] - 1.0, "fail")] {
        let r = matrix::run(&models[..1], &ds, &MatrixSpec { qat_ppl_delta_pct: threshold, leave_one_in: false, leave_one_out: false, ..matrix_spec(4) }, &no_cancel(), &mut |_| {}).unwrap().unwrap();
        assert_eq!(r.cells[0].gate_qat.verdict, want);
        assert_eq!(r.cells[0].plans.len(), 2);
    }
    if g.ci95_pct[1] > g.ci95_pct[0] {
        let mid = (g.ci95_pct[0] + g.ci95_pct[1]) / 2.0;
        let r = matrix::run(&models[..1], &ds, &MatrixSpec { qat_ppl_delta_pct: mid, leave_one_in: false, leave_one_out: false, ..matrix_spec(4) }, &no_cancel(), &mut |_| {}).unwrap().unwrap();
        assert_eq!(r.cells[0].gate_qat.verdict, "inconclusive", "an interval that straddles the threshold supports no verdict");
    }

    // a plan against itself: 0 and [0, 0]
    let same = matrix::compare(&models[0].1, &ds, QuantPlan::N64, QuantPlan::N64, &spec, &no_cancel()).unwrap().unwrap();
    assert_eq!((same[0].delta.nats, same[0].delta.ci95, same[0].delta.significant), (0.0, [0.0, 0.0], false));
    let diff = matrix::compare(&models[0].1, &ds, QuantPlan::FP32, QuantPlan::N64, &spec, &no_cancel()).unwrap().unwrap();
    assert_eq!(diff[0].delta.nats, rep.cells[0].total.nats);

    // top-k crossing on a MoE, ignored by dense models
    let r = matrix::run(&models[..2], &ds, &MatrixSpec { top_k: vec![1, 2], leave_one_in: false, leave_one_out: false, ..matrix_spec(4) }, &no_cancel(), &mut |_| {}).unwrap().unwrap();
    assert_eq!(r.cells.iter().map(|c| c.top_k).collect::<Vec<_>>(), vec![Some(1), Some(2), None]);
    assert!(matrix::run(&models[..1], &ds, &MatrixSpec { top_k: vec![99], ..matrix_spec(1) }, &no_cancel(), &mut |_| {}).is_err());
    assert!(rep.to_markdown().contains("cost_out"));
}

/// Mask and gate basis: on a dataset without Lain turns the gate says it is not training's.
#[test]
fn gate_basis_follows_the_data() {
    let models = [tiny("tiny-l1")];
    let plain = Dataset::from_tokens("plain", LongDocs::Truncate, (0..6).map(|i| (format!("d{i}"), (0..60).map(|j| 40 + ((i * 31 + j * 7) % 400) as u32).collect())).collect());
    let rep = matrix::run(&models, &[plain], &MatrixSpec { leave_one_in: false, leave_one_out: false, ..matrix_spec(2) }, &no_cancel(), &mut |_| {}).unwrap().unwrap();
    let g = &rep.cells[0].gate_qat;
    assert_eq!((g.basis.as_str(), g.as_training), ("all_tokens", false));
    assert!(g.note.as_ref().unwrap().contains("not training's gate"));
    // Lain-turn headline mask
    let rep = matrix::run(&models, &[docs()], &MatrixSpec { mask: Mask::LainTurns, ..matrix_spec(2) }, &no_cancel(), &mut |_| {}).unwrap().unwrap();
    let c = &rep.cells[0];
    let fp = c.plans.iter().find(|p| p.plan == QuantPlan::FP32).unwrap();
    assert_eq!(Some(fp.ce), fp.lain_ce);
    assert_ne!(fp.ce, fp.all_ce);
    // an action weight other than 1.0 is not training's gate either
    let rep = matrix::run(&models, &[docs()], &MatrixSpec { action_weight: 1.5, leave_one_in: false, leave_one_out: false, ..matrix_spec(2) }, &no_cancel(), &mut |_| {}).unwrap().unwrap();
    assert!(!rep.cells[0].gate_qat.as_training);
}

#[test]
fn whatif_table_on_a_tiny_model() {
    let models = [tiny("tiny-p2-siliconmax")];
    let ds = [docs()];
    let spec = WhatIfSpec { roles: Some(vec!["ffn".into(), "router".into(), "attn_qk".into()]), threads: 4, bootstrap: BootstrapSpec { resamples: 200, ..Default::default() }, ..Default::default() };
    let rep = whatif::run(&models, &ds, &spec, &no_cancel(), &mut |_| {}).unwrap().unwrap();
    assert_eq!(rep.schema, "lain-eval/precision-whatif/v1");
    assert_eq!(rep.baselines.len(), 1);
    let rows = |role: &str| rep.rows.iter().filter(|r| r.role == role).collect::<Vec<_>>();
    assert_eq!(rows("ffn").len(), 6);
    assert_eq!(rows("attn_qk").len(), 6);
    assert!(rows("emb").is_empty());
    for r in &rep.rows {
        assert_eq!(r.ptq, !r.trained, "every row but the trained one is labelled PTQ");
        if r.trained {
            assert_eq!((r.delta_nats, r.ci95), (Some(0.0), Some([0.0, 0.0])));
        } else if r.skipped.is_none() {
            let (d, ci) = (r.delta_nats.unwrap(), r.ci95.unwrap());
            assert!((d - (r.ce.unwrap() - rep.baselines[0].ce)).abs() < 1e-12);
            assert!(ci[0] <= d + 1e-9 && d <= ci[1] + 1e-9);
        }
        assert!(r.bits_per_weight >= 2.0 && r.bytes > 0);
    }
    // exactly one trained row per role; the scale-free experts were trained as T3-row/col
    for role in ["ffn", "router", "attn_qk"] {
        assert_eq!(rows(role).iter().filter(|r| r.trained).count(), 1, "{role}");
    }
    assert_eq!(rows("ffn").iter().find(|r| r.trained).unwrap().quantizer, "T3-row/col");
    // an FFN trained without a gain cannot be made scale-free
    let dense = [tiny("tiny-l1")];
    let rep2 = whatif::run(&dense, &ds, &WhatIfSpec { roles: Some(vec!["ffn".into()]), quantizers: Some(vec!["T3-row/col".into(), "Q4-g32".into()]), threads: 2, bootstrap: BootstrapSpec { resamples: 0, ..Default::default() }, ..Default::default() }, &no_cancel(), &mut |_| {}).unwrap().unwrap();
    let sf = rep2.rows.iter().find(|r| r.quantizer == "T3-row/col").unwrap();
    assert_eq!(sf.skipped.as_deref(), Some(whatif::SKIP_GAIN));
    assert!(sf.delta_nats.is_none());
    assert!(rep2.rows.iter().any(|r| r.quantizer == "Q4-g32" && r.delta_nats.is_some()));
    assert!(whatif::run(&dense, &ds, &WhatIfSpec { roles: Some(vec!["nope".into()]), ..Default::default() }, &no_cancel(), &mut |_| {}).is_err());
    assert!(rep.to_markdown().contains("PTQ"));
    assert!(whatif::extra_bytes(&models[0].1) > 0);
}

#[test]
fn kv_table_on_a_tiny_model() {
    let models = [tiny("tiny-l1"), tiny("tiny-fp16attn-global")];
    let ds = [docs()];
    let spec = KvSpec { threads: 4, bootstrap: BootstrapSpec { resamples: 200, ..Default::default() }, ..Default::default() };
    let rep = kv::run(&models, &ds, &spec, &no_cancel(), &mut |_| {}).unwrap().unwrap();
    assert_eq!(rep.cells.len(), 2);
    for (c, (_, model)) in rep.cells.iter().zip(&models) {
        assert_eq!(c.corners.iter().map(|k| k.label.as_str()).collect::<Vec<_>>(), vec!["FP32", "KV-INT8", "QAT-W", "N64-QAT"]);
        let all = &c.kv_cost[0];
        assert_eq!(all.range, "all");
        assert!((all.fp32_weights.unwrap().nats - (c.corners[1].ce - c.corners[0].ce)).abs() < 1e-12);
        assert!((all.qat_weights.unwrap().nats - (c.corners[3].ce - c.corners[2].ce)).abs() < 1e-12);
        for k in &c.corners {
            assert_eq!(k.by_position.iter().map(|b| b.tokens).sum::<u64>(), c.tokens);
            assert_eq!(k.by_position.iter().map(|b| b.range.as_str()).collect::<Vec<_>>(), RANGES);
        }
        // the tiny models have a 128-token context: nothing reaches 256+
        assert!(c.corners[0].by_position[2].ce.is_none() && c.kv_cost[3].fp32_weights.is_none());
        assert!(c.corners[0].by_position[1].tokens > 0);
        let sliding: Vec<usize> = (0..model.cfg.n_layers).filter(|&l| model.cfg.layer_window(l) != 0).collect();
        assert_eq!(c.sliding_layers, sliding);
        assert_eq!(c.sliding_layers.len() + c.global_layers.len(), model.cfg.n_layers);
        assert_eq!(c.kv_bytes_at_seq_len, tachibana::chat::n64_kv_bytes(&model.cfg, model.cfg.seq_len) as u64);
    }
    assert!(rep.cells[0].sliding_layers.len() > 0 && rep.cells[1].sliding_layers.is_empty());
    // the four corners are the matrix's plans: FP32 and N64-QAT agree with it exactly
    let m = matrix::run(&models[..1], &ds, &MatrixSpec { leave_one_in: false, leave_one_out: false, ..matrix_spec(4) }, &no_cancel(), &mut |_| {}).unwrap().unwrap();
    assert!((m.cells[0].fp32_ce - rep.cells[0].corners[0].ce).abs() < 1e-12);
    assert!((m.cells[0].n64_ce - rep.cells[0].corners[3].ce).abs() < 1e-12);
}

/// The same report from 1 thread and 8, apart from timing fields; a cancelled run returns
/// nothing; the joined report carries gates and training-keyed rows.
#[test]
fn reports_do_not_depend_on_the_thread_count() {
    let models = [tiny("tiny-p2-siliconmax"), tiny("tiny-l3")];
    let ds = [docs()];
    let spec = |threads| {
        let mut s = PrecisionSpec::uniform(Mask::All, 1.0, threads, BootstrapSpec { resamples: 100, ..Default::default() });
        s.whatif.as_mut().unwrap().roles = Some(vec!["attn_vo".into(), "router".into()]);
        s
    };
    let mut seen = 0usize;
    let one = report::run(&models, &ds, &spec(1), &no_cancel(), &mut |p| {
        assert!(p.tokens_done <= p.tokens_total, "{p:?}");
        seen += 1;
    })
    .unwrap()
    .unwrap();
    let eight = report::run(&models, &ds, &spec(8), &no_cancel(), &mut |_| {}).unwrap().unwrap();
    assert!(seen > 0);
    assert_eq!(serde_json::to_string(&one.without_timing()).unwrap(), serde_json::to_string(&eight.without_timing()).unwrap(), "1 and 8 threads disagree");
    assert_eq!(one.matrix.as_ref().unwrap().without_timing(), eight.matrix.as_ref().unwrap().without_timing());
    assert_eq!(one.whatif.as_ref().unwrap().without_timing(), eight.whatif.as_ref().unwrap().without_timing());
    assert_eq!(one.kv.as_ref().unwrap().without_timing(), eight.kv.as_ref().unwrap().without_timing());

    assert_eq!(one.schema, "lain-eval/precision/v1");
    assert_eq!(one.gates.len(), 2);
    assert_eq!(one.models.len(), 2);
    assert!(one.models.iter().all(|m| m.roles.len() == 7 && m.hot_rdram_mib > 0.0 && m.params > 0));
    // one training-keyed row per scored plan
    let rows = one.training_rows();
    assert_eq!(rows.len(), one.matrix.as_ref().unwrap().cells.iter().map(|c| c.plans.len()).sum::<usize>());
    for k in ["ablation", "label", "total_params", "hot_rdram_mib", "val_ce", "val_ppl", "lain_val_ce", "lain_buckets", "moe_health"] {
        assert!(rows[0].get(k).is_some(), "training row lacks {k}");
    }
    assert_eq!(rows[0]["ablation"], "FP32");
    assert!(rows[0]["moe_health"].get("healthy").is_some());
    let md = one.to_markdown();
    for needle in ["G-QAT gate", "Component ablation matrix", "INT8 KV cache", "What-if requantization", "PTQ"] {
        assert!(md.contains(needle), "markdown lacks {needle}");
    }
    // round trip
    // the report reads back whole: same keys, strings, flags and lengths, numbers to the last
    // digit serde_json promises (it does not promise the last bit of an f64)
    let back: report::PrecisionReport = serde_json::from_str(&one.to_json()).unwrap();
    let (x, y) = (serde_json::to_value(back.without_timing()).unwrap(), serde_json::to_value(one.without_timing()).unwrap());
    same_json(&x, &y, "report");

    let cancelled = AtomicBool::new(true);
    assert!(report::run(&models, &ds, &spec(4), &cancelled, &mut |_| {}).unwrap().is_none());
    // a token outside a model's vocabulary is an error, not a panic
    let bad = Dataset::from_tokens("bad", LongDocs::Truncate, vec![("x".into(), vec![1, 2, 9999])]);
    assert!(report::run(&models, &[bad], &spec(1), &no_cancel(), &mut |_| {}).is_err());
}

// ---- real models -----------------------------------------------------------------------

struct Real {
    models: Vec<(Entry, Arc<Model>)>,
    tok: Tokenizer,
}

/// The real models and tokenizer, or `None` after the skip line that names what the models
/// root lacks (`tests/common/mod.rs`).
fn real() -> Option<Real> {
    common::or_skip_root((|| {
        let root = registry::resolve_root(None).map_err(|e| format!("no models root: {e:#}"))?;
        let tok = Tokenizer::load(&root.join("tokenizers/lain16k.tok")).map_err(|e| format!("no tokenizer: {e:#}"))?;
        let entries = registry::scan(&root, Some(tok.vocab_size())).map_err(|e| format!("the models root {} does not scan: {e:#}", root.display()))?;
        let models: Vec<(Entry, Arc<Model>)> = entries.into_iter().filter(|e| e.runnable()).filter_map(|e| Model::load(&e.dir).ok().map(|m| (e, Arc::new(m)))).collect();
        if models.is_empty() {
            return Err(format!("no runnable model that loads under {}", root.display()));
        }
        Ok(Real { models, tok })
    })())
}

/// English prose the crate always has: its own documentation, cut into windows.
fn prose(tok: &Tokenizer, windows: usize, window_tokens: usize) -> Dataset {
    let root = Path::new(env!("CARGO_MANIFEST_DIR"));
    let mut text = std::fs::read_to_string(root.join("README.md")).unwrap_or_default();
    let mut docs: Vec<PathBuf> = std::fs::read_dir(root.join("docs")).map(|rd| rd.flatten().map(|e| e.path()).collect()).unwrap_or_default();
    docs.sort();
    for d in docs {
        text.push_str(&std::fs::read_to_string(d).unwrap_or_default());
    }
    let ids = tok.encode(&text, false, false);
    Dataset::from_tokens("crate-docs", LongDocs::Truncate, ids.chunks(window_tokens).filter(|c| c.len() == window_tokens).take(windows).enumerate().map(|(i, c)| (format!("w{i}"), c.to_vec())).collect())
}

/// The component ablation matrix for every real model, printed.
///   cargo test --test precision real_models_ablation_table -- --ignored --nocapture
#[test]
#[ignore]
fn real_models_ablation_table() {
    let Some(r) = real() else { return };
    let ds = prose(&r.tok, 24, 257);
    let targets: usize = ds.docs.iter().map(|d| d.tokens.len() - 1).sum();
    let spec = MatrixSpec { threads: 8, bootstrap: BootstrapSpec { resamples: 1000, ..Default::default() }, ..Default::default() };
    let t0 = std::time::Instant::now();
    let rep = matrix::run(&r.models, &[ds], &spec, &no_cancel(), &mut |_| {}).unwrap().unwrap();
    println!("{} targets x {} models, {:.0} s on 8 threads", targets, r.models.len(), t0.elapsed().as_secs_f64());
    for c in &rep.cells {
        println!("{}: FP32 {:.4}  N64-QAT {:.4}  total {:+.4} [{:+.4}, {:+.4}]  interaction {:+.4}  G-QAT {:+.1}% {} ({})", c.model_id, c.fp32_ce, c.n64_ce, c.total.nats, c.total.ci95[0], c.total.ci95[1], c.interaction.unwrap_or(f64::NAN), c.gate_qat.ppl_delta_pct, c.gate_qat.verdict, c.gate_qat.basis);
        for k in c.components.iter().filter(|k| k.info.present) {
            let (o, i) = (k.cost_out.unwrap(), k.cost_in.unwrap());
            println!("   {:<14} {:<22} out {:+.4} [{:+.4}, {:+.4}]   in {:+.4} [{:+.4}, {:+.4}]", k.info.role, k.info.quantizer, o.nats, o.ci95[0], o.ci95[1], i.nats, i.ci95[0], i.ci95[1]);
        }
    }
}

/// The what-if and KV tables on one real model, printed.
///   cargo test --test precision real_model_whatif_and_kv -- --ignored --nocapture
#[test]
#[ignore]
fn real_model_whatif_and_kv() {
    let Some(r) = real() else { return };
    let ds = [prose(&r.tok, 12, 513)];
    let one = &r.models[..1];
    let b = BootstrapSpec { resamples: 500, ..Default::default() };
    let w = whatif::run(one, &ds, &WhatIfSpec { threads: 8, bootstrap: b, ..Default::default() }, &no_cancel(), &mut |_| {}).unwrap().unwrap();
    println!("{}", w.to_markdown());
    let k = kv::run(one, &ds, &KvSpec { threads: 8, bootstrap: b, ..Default::default() }, &no_cancel(), &mut |_| {}).unwrap().unwrap();
    println!("{}", k.to_markdown());
}

/// Two JSON values agree: exactly on structure, to 1e-12 relative on numbers.
fn same_json(a: &serde_json::Value, b: &serde_json::Value, at: &str) {
    use serde_json::Value::*;
    match (a, b) {
        (Number(x), Number(y)) => {
            let (x, y) = (x.as_f64().unwrap(), y.as_f64().unwrap());
            assert!((x - y).abs() <= 1e-12 * x.abs().max(y.abs()).max(1.0), "{at}: {x} vs {y}");
        }
        (Array(x), Array(y)) => {
            assert_eq!(x.len(), y.len(), "{at}: length");
            for (i, (x, y)) in x.iter().zip(y).enumerate() {
                same_json(x, y, &format!("{at}[{i}]"));
            }
        }
        (Object(x), Object(y)) => {
            assert_eq!(x.keys().collect::<Vec<_>>(), y.keys().collect::<Vec<_>>(), "{at}: keys");
            for (k, v) in x {
                same_json(v, &y[k], &format!("{at}.{k}"));
            }
        }
        _ => assert_eq!(a, b, "{at}"),
    }
}

// ---- what the reference checked ---------------------------------------------------------
//
// Every scored row says in `reference` what the tests compare with PyTorch for the kind of
// path it ran on, and every report lists under `reference_notes` the numbers that are
// self-consistency only. These tests pin the labels to the fixtures they are derived from.

use tachibana::precision::{RefCheck, RefNote};

fn ref_words(r: &RefCheck) -> (&str, &str, &str, &str) {
    (r.weights.as_str(), r.logits.as_str(), r.logits_on.as_str(), r.scores.as_str())
}

/// Every `reference` object anywhere in a report, with its path.
fn references_in(v: &Value, at: &str, out: &mut Vec<(String, Value)>) {
    match v {
        Value::Object(m) => {
            for (k, x) in m {
                let here = format!("{at}.{k}");
                if k == "reference" {
                    out.push((here.clone(), x.clone()));
                }
                references_in(x, &here, out);
            }
        }
        Value::Array(a) => a.iter().enumerate().for_each(|(i, x)| references_in(x, &format!("{at}[{i}]"), out)),
        _ => {}
    }
}

fn note<'a>(notes: &'a [RefNote], fields_has: &str) -> &'a RefNote {
    notes.iter().find(|n| n.fields.contains(fields_has)).unwrap_or_else(|| panic!("no reference note about {fields_has}"))
}

/// What-if rows: the requantized weights are bit-checked against the reference quantizers
/// and the scores are not, and the row says so. The trained row is the N64-QAT plan; a
/// skipped row computed nothing.
#[test]
fn whatif_rows_say_what_the_reference_checked() {
    let moe = [tiny("tiny-p2-siliconmax")];
    let ds = [docs()];
    let b = BootstrapSpec { resamples: 0, ..Default::default() };
    let rep = whatif::run(&moe, &ds, &WhatIfSpec { roles: Some(vec!["ffn".into(), "router".into()]), threads: 4, bootstrap: b, ..Default::default() }, &no_cancel(), &mut |_| {}).unwrap().unwrap();
    let (mut ptq, mut trained) = (0, 0);
    for r in &rep.rows {
        match (r.trained, r.skipped.is_some()) {
            (true, _) => {
                assert_eq!(ref_words(&r.reference), ("bit_identical", "prefix_exact", "tiny_and_real", "none"), "{} {}: the trained row is the N64-QAT plan", r.role, r.quantizer);
                trained += 1;
            }
            (false, false) => {
                assert!(r.ptq && r.ce.is_some());
                assert_eq!(r.reference, RefCheck::requantized());
                assert_eq!(ref_words(&r.reference), ("bit_identical", "none", "none", "none"), "{} {}: weights bit-checked, scores not", r.role, r.quantizer);
                ptq += 1;
            }
            (false, true) => assert_eq!(r.reference, RefCheck::not_run()),
        }
    }
    assert!(ptq >= 8 && trained == 2, "{ptq} PTQ rows, {trained} trained rows");
    assert_eq!(rep.baselines[0].reference, RefCheck::of_plan(&moe[0].1, QuantPlan::N64, None));
    // the label is in the JSON a consumer reads, on every row
    let json: Value = serde_json::from_str(&rep.to_json()).unwrap();
    for r in json["rows"].as_array().unwrap() {
        assert!(r["reference"]["weights"].is_string() && r["reference"]["logits"].is_string() && r["reference"]["scores"].is_string(), "{r}");
        if r["ptq"] == true && r.get("skipped").is_none() {
            assert_eq!((&r["reference"]["weights"], &r["reference"]["scores"]), (&Value::from("bit_identical"), &Value::from("none")));
        }
    }
    // and in the report's notes and its markdown
    let n = note(&rep.reference_notes, "ptq: true");
    assert_eq!(n.check, RefNote::PARTIAL);
    assert!(n.note.contains("bit-identical") && n.note.contains("never compared with PyTorch"), "{}", n.note);
    assert_eq!(note(&rep.reference_notes, "rows[].reference").check, RefNote::PER_ROW);
    assert_eq!(note(&rep.reference_notes, "bytes").check, RefNote::SELF_CONSISTENCY);
    let md = rep.to_markdown();
    assert!(md.contains("weights bit_identical · logits none · scores none") && md.contains("Reference checks"), "{md}");

    // a skipped candidate computed nothing and says so
    let dense = [tiny("tiny-l1")];
    let rep2 = whatif::run(&dense, &ds, &WhatIfSpec { roles: Some(vec!["ffn".into()]), quantizers: Some(vec!["T3-row/col".into()]), threads: 2, bootstrap: b, ..Default::default() }, &no_cancel(), &mut |_| {}).unwrap().unwrap();
    let sf = rep2.rows.iter().find(|r| r.skipped.is_some()).unwrap();
    assert_eq!(ref_words(&sf.reference), ("not_run", "not_run", "not_run", "not_run"));
    assert!(rep2.to_markdown().contains("weights not_run"));

    // a top-k the fixtures do not cover: the trained plan has no reference logits there
    let rep3 = whatif::run(&moe, &ds, &WhatIfSpec { roles: Some(vec!["router".into()]), quantizers: Some(vec!["FP".into()]), top_k: Some(3), threads: 4, bootstrap: b, ..Default::default() }, &no_cancel(), &mut |_| {}).unwrap().unwrap();
    assert_eq!(ref_words(&rep3.baselines[0].reference), ("bit_identical", "none", "none", "none"));
    assert_eq!(rep3.rows.iter().find(|r| !r.trained).unwrap().reference, RefCheck::requantized());

    // a report written before the field existed reads back as "not stated", never as checked
    let mut old = json.clone();
    old.as_object_mut().unwrap().remove("reference_notes");
    for list in ["rows", "baselines"] {
        for r in old[list].as_array_mut().unwrap() {
            r.as_object_mut().unwrap().remove("reference");
        }
    }
    let old: whatif::WhatIfReport = serde_json::from_value(old).unwrap();
    assert!(old.reference_notes.is_empty());
    assert!(old.rows.iter().all(|r| ref_words(&r.reference) == ("not_stated", "not_stated", "not_stated", "not_stated")));
}

/// Matrix plans: a plan is labelled as compared exactly when the reference fixture holds its
/// logits, and as strict exactly where `isolated_roles_match_the_reference_logits` is.
#[test]
fn matrix_rows_say_what_the_reference_checked() {
    let models = [tiny("tiny-p2-siliconmax")];
    let model = &models[0].1;
    let ds = [docs()];
    let rep = matrix::run(&models, &ds, &matrix_spec(4), &no_cancel(), &mut |_| {}).unwrap().unwrap();
    let bytes = std::fs::read(fixtures().join("precision/tiny-p2-siliconmax.safetensors")).unwrap();
    let st = SafeTensors::deserialize(&bytes).unwrap();
    let weight_roles = ["emb", "attn", "ffn", "anchor_shared", "router"];
    assert_eq!(rep.cells[0].plans.len(), 16, "the model has all seven components");
    for p in &rep.cells[0].plans {
        assert_eq!(p.reference, RefCheck::of_plan(model, p.plan, None), "{}", p.label);
        // the fixture key of this plan, and whether the reference test holds it exactly
        let (key, exact) = if p.plan == QuantPlan::FP32 {
            ("all_off".to_string(), true)
        } else if p.plan == QuantPlan::N64 {
            ("all_on".to_string(), false)
        } else {
            let c = QuantPlan::COMPONENTS.iter().find(|c| QuantPlan::only(c) == Some(p.plan) || QuantPlan::without(c) == Some(p.plan)).unwrap_or_else(|| panic!("{}: not a matrix plan", p.label));
            if QuantPlan::only(c) == Some(p.plan) {
                (format!("only_{c}"), weight_roles.contains(c))
            } else {
                (format!("without_{c}"), false)
            }
        };
        assert!(st.tensor(&key).is_ok(), "{}: labelled as compared, but the fixture has no {key}", p.label);
        let corner = p.plan == QuantPlan::FP32 || p.plan == QuantPlan::N64;
        assert_eq!(p.reference.logits, if exact { "strict" } else { "prefix_exact" }, "{}", p.label);
        assert_eq!(p.reference.logits_on, if corner { "tiny_and_real" } else { "tiny" }, "{}", p.label);
        let quantized = weight_roles.iter().any(|r| p.plan.get(r) == Some(true));
        assert_eq!(p.reference.weights, if quantized { "bit_identical" } else { "not_quantized" }, "{}", p.label);
        // only FP32 scores were ever compared with the training code
        assert_eq!(p.reference.scores, if p.plan == QuantPlan::FP32 { "training_metrics_on_tiny" } else { "none" }, "{}", p.label);
    }
    // every weight role but one is in the fixture too, although the matrix does not score it
    let all_w = weight_roles.iter().fold(QuantPlan::FP32, |p, r| p.with(r, true).unwrap());
    for c in weight_roles {
        assert!(st.tensor(&format!("weights_without_{c}")).is_ok());
        assert_eq!(ref_words(&RefCheck::of_plan(model, all_w.with(c, false).unwrap(), None)), ("bit_identical", "strict", "tiny", "none"));
    }
    // a plan no fixture holds: no reference logits, through `compare` as well
    let odd = QuantPlan::FP32.with("emb", true).unwrap().with("attn", true).unwrap();
    assert!(!rep.cells[0].plans.iter().any(|p| p.plan == odd));
    let d = matrix::compare(model, &ds, QuantPlan::FP32, odd, &matrix_spec(4), &no_cancel()).unwrap().unwrap();
    assert_eq!(ref_words(&d[0].a.reference), ("not_quantized", "strict", "tiny_and_real", "training_metrics_on_tiny"));
    assert_eq!(ref_words(&d[0].b.reference), ("bit_identical", "none", "none", "none"));

    // MoE top-k: the fixtures hold FP32 and N64-QAT at k = 1, 2, 4 and nothing else
    let fx = std::fs::read(fixtures().join("tiny/tiny-p2-siliconmax/expect.safetensors")).unwrap();
    let fx = SafeTensors::deserialize(&fx).unwrap();
    assert_eq!(model.native_top_k(), 2);
    for k in [1usize, 3, 4] {
        let held = fx.tensor(&format!("logits_fp32_k{k}")).is_ok() && fx.tensor(&format!("logits_qat_k{k}")).is_ok();
        assert_eq!(held, k != 3, "tests/fixtures/tiny holds k{k}");
        let r = matrix::run(&models, &ds, &MatrixSpec { top_k: vec![k], leave_one_out: false, ..matrix_spec(4) }, &no_cancel(), &mut |_| {}).unwrap().unwrap();
        for p in &r.cells[0].plans {
            let corner = p.plan == QuantPlan::FP32 || p.plan == QuantPlan::N64;
            assert_eq!(p.reference.logits != "none", corner && held, "top-k {k}, {}", p.label);
            assert_eq!(p.reference.scores, "none", "top-k {k}, {}: no score at another top-k was compared", p.label);
        }
    }
    // a dense model ignores top-k, and so does its label
    let dense = tiny("tiny-l1").1;
    assert_eq!(RefCheck::of_plan(&dense, QuantPlan::N64, Some(3)), RefCheck::of_plan(&dense, QuantPlan::N64, None));

    // the numbers that are not one scored path are listed with what stands behind them
    assert_eq!(note(&rep.reference_notes, "plans[].reference").check, RefNote::PER_ROW);
    let deltas = note(&rep.reference_notes, "cost_out");
    assert!(deltas.check == RefNote::SELF_CONSISTENCY && deltas.fields.contains("total") && deltas.fields.contains("interaction") && deltas.fields.contains("cost_in"));
    let gate = note(&rep.reference_notes, "gate_qat");
    assert!(gate.check == RefNote::PARTIAL && gate.note.contains("ppl_n64") && gate.note.contains("no training counterpart"));
    assert_eq!(note(&rep.reference_notes, "moe_health").check, RefNote::PARTIAL);
    assert_eq!(note(&rep.reference_notes, "quantizer").check, RefNote::REFERENCE);
    assert_eq!(note(&rep.reference_notes, "bits_per_weight").check, RefNote::SELF_CONSISTENCY);
    assert!(rep.to_markdown().contains("Reference checks"));
    let json: Value = serde_json::from_str(&rep.to_json()).unwrap();
    assert_eq!(json["cells"][0]["plans"][0]["reference"]["logits"], "strict");
    assert!(json["reference_notes"].as_array().unwrap().len() >= 6);
}

/// The KV corners are four of the matrix's plans and carry the same labels; the split by
/// position, the costs and the byte count are self-consistency only.
#[test]
fn kv_corners_say_what_the_reference_checked() {
    let models = [tiny("tiny-p2-siliconmax")];
    let ds = [docs()];
    let spec = KvSpec { threads: 4, bootstrap: BootstrapSpec { resamples: 0, ..Default::default() }, ..Default::default() };
    let rep = kv::run(&models, &ds, &spec, &no_cancel(), &mut |_| {}).unwrap().unwrap();
    let c = &rep.cells[0];
    let got: Vec<(&str, (&str, &str, &str, &str))> = c.corners.iter().map(|k| (k.label.as_str(), ref_words(&k.reference))).collect();
    assert_eq!(
        got,
        vec![
            ("FP32", ("not_quantized", "strict", "tiny_and_real", "training_metrics_on_tiny")),
            ("KV-INT8", ("not_quantized", "prefix_exact", "tiny", "none")),
            ("QAT-W", ("bit_identical", "prefix_exact", "tiny", "none")),
            ("N64-QAT", ("bit_identical", "prefix_exact", "tiny_and_real", "none")),
        ]
    );
    // KV-INT8 and QAT-W are the plans the reference fixture calls only_kv_int8 / without_kv_int8
    assert_eq!(QuantPlan::from(kv::CORNERS[1]), QuantPlan::only("kv_int8").unwrap());
    assert_eq!(QuantPlan::from(kv::CORNERS[2]), QuantPlan::without("kv_int8").unwrap());
    // at a top-k the fixtures do not hold, no corner has reference logits
    let r3 = kv::run(&models, &ds, &KvSpec { top_k: Some(3), ..spec.clone() }, &no_cancel(), &mut |_| {}).unwrap().unwrap();
    assert!(r3.cells[0].corners.iter().all(|k| k.reference.logits == "none" && k.reference.scores == "none"));

    assert_eq!(note(&rep.reference_notes, "corners[].reference").check, RefNote::PER_ROW);
    for fields in ["by_position", "kv_cost", "kv_bytes_at_seq_len"] {
        assert_eq!(note(&rep.reference_notes, fields).check, RefNote::SELF_CONSISTENCY, "{fields}");
    }
    assert!(rep.to_markdown().contains("Reference checks"));
    let json: Value = serde_json::from_str(&rep.to_json()).unwrap();
    assert_eq!(json["cells"][0]["corners"][1]["reference"]["logits_on"], "tiny");
}

/// The joined report: every `reference` in it is stated, the report's own level has notes,
/// and the rows with training's key names carry the label of their plan.
#[test]
fn joined_report_says_what_the_reference_checked() {
    let models = [tiny("tiny-p2-siliconmax"), tiny("tiny-l1")];
    let ds = [docs()];
    let mut spec = PrecisionSpec::uniform(Mask::All, 1.0, 4, BootstrapSpec { resamples: 0, ..Default::default() });
    spec.whatif.as_mut().unwrap().roles = Some(vec!["ffn".into()]);
    let rep = report::run(&models, &ds, &spec, &no_cancel(), &mut |_| {}).unwrap().unwrap();
    let json: Value = serde_json::from_str(&rep.to_json()).unwrap();
    let mut refs = Vec::new();
    references_in(&json, "report", &mut refs);
    let rows = |part: &str| refs.iter().filter(|(at, _)| at.starts_with(&format!("report.{part}"))).count();
    let m = rep.matrix.as_ref().unwrap();
    let (w, k) = (rep.whatif.as_ref().unwrap(), rep.kv.as_ref().unwrap());
    assert_eq!(rows("matrix"), m.cells.iter().map(|c| c.plans.len()).sum::<usize>());
    assert_eq!(rows("whatif"), w.rows.len() + w.baselines.len());
    assert_eq!(rows("kv"), 4 * k.cells.len());
    for (at, r) in &refs {
        for f in ["weights", "logits", "logits_on", "scores"] {
            let v = r[f].as_str().unwrap_or_else(|| panic!("{at}.{f} is missing"));
            assert_ne!(v, "not_stated", "{at}.{f}");
        }
    }
    // a scored what-if row in the joined report says the same thing
    assert!(w.rows.iter().any(|r| r.ptq && r.skipped.is_none() && r.reference == RefCheck::requantized()));
    assert!(w.rows.iter().any(|r| r.skipped.is_some() && r.reference == RefCheck::not_run()));

    for part in [&m.reference_notes, &w.reference_notes, &k.reference_notes, &rep.reference_notes] {
        assert!(!part.is_empty());
        assert!(part.iter().all(|n| [RefNote::REFERENCE, RefNote::PARTIAL, RefNote::SELF_CONSISTENCY, RefNote::PER_ROW].contains(&n.check.as_str()) && !n.note.is_empty()), "{part:?}");
    }
    assert_eq!(note(&rep.reference_notes, "hot_rdram_mib").check, RefNote::REFERENCE);
    assert_eq!(note(&rep.reference_notes, "gates[]").check, RefNote::PARTIAL);
    assert_eq!(note(&rep.reference_notes, "roles[]: bits_per_weight").check, RefNote::SELF_CONSISTENCY);
    assert_eq!(note(&rep.reference_notes, "training_rows").check, RefNote::PER_ROW);
    // training's key names, this engine's numbers: each row carries its plan's label
    let rows = rep.training_rows();
    let plans: Vec<&tachibana::precision::PlanRow> = m.cells.iter().flat_map(|c| c.plans.iter()).collect();
    assert_eq!(rows.len(), plans.len());
    for (row, p) in rows.iter().zip(&plans) {
        assert_eq!(row["reference"], serde_json::to_value(&p.reference).unwrap(), "{}", p.label);
    }
    assert_eq!(rows[0]["reference"]["scores"], "training_metrics_on_tiny");
    assert_eq!(rows[1]["reference"]["scores"], "none");
    assert_eq!(rep.to_markdown().matches("Reference checks").count(), 4);
    // the labels survive a round trip and do not depend on timing
    let back: report::PrecisionReport = serde_json::from_str(&rep.to_json()).unwrap();
    assert_eq!(back.reference_notes, rep.reference_notes);
    assert_eq!(back.whatif.unwrap().rows[1].reference, w.rows[1].reference);
    assert!(rep.without_timing()["reference_notes"].is_array());
}

/// The one score with a counterpart: FP32 metrics against the training code's own numbers
/// (`tools/gen_eval_fixtures.py`, generated in FP32). This is what `scores:
/// training_metrics_on_tiny` on an FP32 row and the gate note's `ppl_fp32` stand on. Nothing
/// under a quantized plan is compared: the fixture has no QAT numbers.
#[test]
fn fp32_scores_match_the_training_code() {
    const TOL: f64 = 1e-4;
    let want = read_json(&fixtures().join("eval/expected.json"));
    assert!(want["precision"].as_str().unwrap().starts_with("fp32"), "the training-code fixture is FP32 only");
    let models = [tiny(want["model"].as_str().unwrap())];
    let ds = [docs()];
    let f = |k: &str| want[k].as_f64().unwrap();
    let rep = matrix::run(&models, &ds, &MatrixSpec { leave_one_in: false, leave_one_out: false, ..matrix_spec(2) }, &no_cancel(), &mut |_| {}).unwrap().unwrap();
    let cell = &rep.cells[0];
    let fp = cell.plans.iter().find(|p| p.plan == QuantPlan::FP32).unwrap();
    assert_eq!(fp.reference.scores, "training_metrics_on_tiny");
    // eval_lain_val_ce: all-token CE and the special / post_special / plain buckets
    assert!((fp.all_ce - f("all_ce")).abs() < TOL, "all-token CE {} vs {}", fp.all_ce, f("all_ce"));
    for (i, name) in ["special", "post_special", "plain"].iter().enumerate() {
        let w = want["buckets"][*name].as_f64().unwrap();
        assert!((fp.buckets[i].unwrap() - w).abs() < TOL, "bucket {name}: {:?} vs {w}", fp.buckets[i]);
    }
    // compute_eval_ppl over build_sft_examples(action_weight=1.0): the gate's FP32 side
    assert!((fp.lain_ce.unwrap() - f("lain_ce")).abs() < TOL, "Lain CE {:?} vs {}", fp.lain_ce, f("lain_ce"));
    let g = &cell.gate_qat;
    assert!(g.as_training && g.basis == "lain_turns");
    assert!((g.ppl_fp32.ln() - f("lain_ce")).abs() < TOL, "gate ppl_fp32 {} vs exp({})", g.ppl_fp32, f("lain_ce"));
    // the Lain-turn headline with action tokens weighted 1.5, the SFT loss
    let r15 = matrix::run(&models, &ds, &MatrixSpec { mask: Mask::LainTurns, action_weight: 1.5, leave_one_in: false, leave_one_out: false, ..matrix_spec(2) }, &no_cancel(), &mut |_| {}).unwrap().unwrap();
    let fp15 = r15.cells[0].plans.iter().find(|p| p.plan == QuantPlan::FP32).unwrap();
    assert!((fp15.ce - f("lain_ce_action_1p5")).abs() < TOL, "weighted Lain CE {} vs {}", fp15.ce, f("lain_ce_action_1p5"));
    // the N64-QAT row of the same cell has no such counterpart, and says so
    let n64 = cell.plans.iter().find(|p| p.plan == QuantPlan::N64).unwrap();
    assert_eq!(n64.reference.scores, "none");
    // the KV table scores with its own loop: its FP32 corner carries the same label, so it
    // is held to the same numbers, all-token and on the Lain-turn mask
    let b = BootstrapSpec { resamples: 0, ..Default::default() };
    let k = kv::run(&models, &ds, &KvSpec { threads: 2, bootstrap: b, ..Default::default() }, &no_cancel(), &mut |_| {}).unwrap().unwrap();
    let corner = &k.cells[0].corners[0];
    assert_eq!((corner.label.as_str(), corner.reference.scores.as_str()), ("FP32", "training_metrics_on_tiny"));
    assert!((corner.ce - f("all_ce")).abs() < TOL, "KV FP32 corner {} vs {}", corner.ce, f("all_ce"));
    let k = kv::run(&models, &ds, &KvSpec { mask: Mask::LainTurns, threads: 2, bootstrap: b, ..Default::default() }, &no_cancel(), &mut |_| {}).unwrap().unwrap();
    assert!((k.cells[0].corners[0].ce - f("lain_ce")).abs() < TOL, "KV FP32 corner, Lain turns: {} vs {}", k.cells[0].corners[0].ce, f("lain_ce"));
}
