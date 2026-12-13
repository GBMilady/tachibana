//! Eval suite v2 (`tachibana::eval::{data, score, stats, suite, compare}`).
//!
//! The reference cross-checks need only the crate's own fixtures: a tiny random-init model
//! and `tests/fixtures/eval/`, whose expected numbers were produced by the training code
//! (`tools/gen_eval_fixtures.py <Lain-Language-Model/tools/train>`). The text path (16k
//! tokenizer, real models) runs when the models root exists and is skipped otherwise, with a
//! `SKIP(models-root)` line, or fails under `TACHIBANA_REQUIRE_ROOT=1`.
//! Nothing is written outside the system temp directory.

mod common;

use tachibana::eval::compare::{compare, compare_files, CompareSpec};
use tachibana::eval::data::{self, Dataset, DatasetSpec, LongDocs};
use tachibana::eval::score::Mask;
use tachibana::eval::stats::BootstrapSpec;
use tachibana::eval::suite::{self, SuiteReport, SuiteSpec, VariantSpec};
use tachibana::eval;
use tachibana::model::Model;
use tachibana::registry::{self, Entry, Support};
use tachibana::tok::Tokenizer;
use serde_json::Value;
use std::path::{Path, PathBuf};
use std::sync::atomic::AtomicBool;
use std::sync::Arc;

const TOL: f64 = 1e-4;

fn fixtures() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures")
}

fn read_json(p: &Path) -> Value {
    serde_json::from_str(&std::fs::read_to_string(p).unwrap_or_else(|e| panic!("{}: {e}", p.display()))).unwrap()
}

fn tiny(name: &str) -> (Entry, Arc<Model>) {
    let dir = fixtures().join("tiny").join(name);
    let model = Arc::new(Model::load(&dir).unwrap_or_else(|e| panic!("{name}: {e:#}")));
    let entry = Entry {
        id: name.to_string(),
        dir,
        display_name: name.to_string(),
        family: "tiny".into(),
        stage: String::new(),
        n64_tps: None,
        rdram_mb: None,
        val_ce: None,
        plain_lain_ce: None,
        notes: String::new(),
        params: None,
        fp_counterpart: None,
        target_label: None,
        memory_unit: None,
        cfg: Some(model.cfg.clone()),
        support: Support::Ok,
    };
    (entry, model)
}

fn tokens_dataset(file: &str, name: &str, long_docs: LongDocs) -> Dataset {
    data::load(&DatasetSpec::Tokens { path: file.to_string(), name: Some(name.to_string()), long_docs }, Some(&fixtures().join("eval")), None).unwrap()
}

fn fp32() -> Vec<VariantSpec> {
    vec![VariantSpec { quant: "fp32".into(), top_k: None }]
}

fn run(models: &[(Entry, Arc<Model>)], datasets: &[Dataset], spec: &SuiteSpec) -> SuiteReport {
    suite::run(models, datasets, spec, &AtomicBool::new(false), &mut |_| {}).expect("not cancelled")
}

fn temp_dir(tag: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("lain-eval-suite-{tag}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

/// All-token CE, the three buckets, the Lain-turn CE (plain and action-weighted) and the
/// shard-window val CE against numbers computed by the training code.
#[test]
fn metrics_match_the_training_code() {
    let want = read_json(&fixtures().join("eval/expected.json"));
    let model_name = want["model"].as_str().unwrap();
    let models = [tiny(model_name)];
    let docs = tokens_dataset("docs.json", "lain", LongDocs::Truncate);
    assert_eq!(docs.docs.len() as u64, want["docs"].as_u64().unwrap());
    let f = |k: &str| want[k].as_f64().unwrap();

    let spec = SuiteSpec { variants: Some(fp32()), threads: 4, ..Default::default() };
    let report = run(&models, &[docs.clone()], &spec);
    let row = &report.rows[0];
    println!("all {:.6} (ref {:.4})  plain {:?} post {:?} special {:?}  lain {:?} (ref {:.6})", row.all_ce, f("all_ce"), row.buckets.plain.ce, row.buckets.post_special.ce, row.buckets.special.ce, row.lain_ce, f("lain_ce"));
    // eval_lain_val_ce rounds to 4 decimals
    assert!((row.all_ce - f("all_ce")).abs() < TOL, "all-token CE {} vs {}", row.all_ce, f("all_ce"));
    assert_eq!(row.ce, row.all_ce);
    for (name, got) in [("plain", &row.buckets.plain), ("post_special", &row.buckets.post_special), ("special", &row.buckets.special)] {
        let w = want["buckets"][name].as_f64().unwrap();
        assert!((got.ce.unwrap() - w).abs() < TOL, "bucket {name}: {} vs {w}", got.ce.unwrap());
        assert!(got.tokens > 0, "bucket {name} is empty: the fixture must exercise it");
    }
    assert_eq!(row.buckets.plain.tokens + row.buckets.post_special.tokens + row.buckets.special.tokens, row.all_tokens);
    // compute_eval_ppl over build_sft_examples(action_weight=1.0)
    assert!((row.lain_ce.unwrap() - f("lain_ce")).abs() < TOL, "Lain CE {} vs {}", row.lain_ce.unwrap(), f("lain_ce"));
    assert_eq!(row.lain_tokens, want["lain_targets"].as_u64().unwrap());
    assert!(want["docs_longer_than_context"].as_u64().unwrap() > 0 && row.windows == row.docs as u64, "truncation: one window per record");
    assert!(row.ci95[0] < row.ce && row.ce < row.ci95[1], "{:?} around {}", row.ci95, row.ce);
    assert!(row.bpb.is_none(), "pre-tokenised documents carry no byte counts");

    // the SFT loss: Lain turns only, action tokens weighted 1.5
    let spec15 = SuiteSpec { variants: Some(fp32()), mask: Mask::LainTurns, action_weight: 1.5, threads: 4, ..Default::default() };
    let r15 = run(&models, &[docs], &spec15);
    let row15 = &r15.rows[0];
    assert!((row15.ce - f("lain_ce_action_1p5")).abs() < TOL, "weighted Lain CE {} vs {}", row15.ce, f("lain_ce_action_1p5"));
    assert_eq!(row15.lain_ce, Some(row15.ce));
    assert_eq!(row15.tokens, want["lain_targets"].as_u64().unwrap());
    assert!((row15.all_ce - row.all_ce).abs() < 1e-12, "the mask does not change the all-token CE");

    // eval_validation_ce over the windows training's ShardStreamer drew
    let windows = tokens_dataset("shard_windows.json", "val", LongDocs::Truncate);
    assert_eq!(windows.docs.len() as u64, want["shard_windows"].as_u64().unwrap());
    let rv = run(&models, &[windows], &spec);
    assert!((rv.rows[0].all_ce - f("val_ce_shard_windows")).abs() < TOL, "val CE {} vs {}", rv.rows[0].all_ce, f("val_ce_shard_windows"));
    assert_eq!(rv.rows[0].lain_ce.is_some(), rv.rows[0].lain_tokens > 0);
}

/// One thread and eight give the same report, byte for byte, timing fields aside.
#[test]
fn report_does_not_depend_on_the_thread_count() {
    let models = [tiny("tiny-l1"), tiny("tiny-p2-siliconmax")];
    let datasets = [tokens_dataset("docs.json", "lain", LongDocs::Truncate), tokens_dataset("shard_windows.json", "val", LongDocs::Windows)];
    let mk = |threads| SuiteSpec { threads, keep_per_doc: true, bootstrap: BootstrapSpec { resamples: 200, ..Default::default() }, ..Default::default() };
    let (a, b) = (run(&models, &datasets, &mk(1)), run(&models, &datasets, &mk(8)));
    assert_eq!((a.threads, b.threads), (1, 8));
    let (ja, jb) = (serde_json::to_string(&a.without_timing()).unwrap(), serde_json::to_string(&b.without_timing()).unwrap());
    assert!(ja == jb, "reports differ between 1 and 8 threads");
    assert!(ja.len() > 2000);

    // default variants: FP32-capable models run FP32 + N64-QAT; QAT-only models omit invalid FP32
    let dense: Vec<&str> = a.rows.iter().filter(|r| r.model_id == "tiny-l1" && r.dataset == "lain").map(|r| r.variant.as_str()).collect();
    assert_eq!(dense, ["FP32", "N64-QAT"]);
    let moe: Vec<&str> = a.rows.iter().filter(|r| r.model_id == "tiny-p2-siliconmax" && r.dataset == "lain").map(|r| r.variant.as_str()).collect();
    assert_eq!(moe, ["N64-QAT", "N64-QAT k=4"], "QAT-only MoE omits bogus FP32 and adds native k=4 variant");
    let m = a.rows.iter().find(|r| r.model_id == "tiny-p2-siliconmax").unwrap();
    assert!(m.expert_load.is_some() && m.top_k == Some(2) && m.relu2_active_pct.is_some());
    // one QAT delta per FP32-capable model and dataset (tiny-l1 only; QAT-only models have no bogus FP32 delta)
    assert_eq!(a.qat.len(), 2);
    for q in &a.qat {
        assert_eq!(q.model_id, "tiny-l1");
        assert!((q.ppl_delta_pct - 100.0 * (q.ppl_n64 - q.ppl_fp32) / q.ppl_fp32).abs() < 1e-9);
        assert_eq!(q.gate_pass, q.ppl_delta_pct <= 3.0);
        assert_eq!(q.note.is_some(), q.ppl_delta_pct < 0.0);
        assert!(q.ce_delta.ci95[0] <= q.ce_delta.delta && q.ce_delta.delta <= q.ce_delta.ci95[1]);
    }
    // the two models are paired on the same documents under each shared variant (N64-QAT on 2 datasets)
    assert_eq!(a.model_pairs.len(), 2, "N64-QAT shared across both models on two datasets");
    assert!(a.model_pairs.iter().all(|p| ["a", "b", "none"].contains(&p.better.as_str())));
    // per-document sums are kept on request and reproduce the headline CE
    let r = &a.rows[0];
    let pd = r.per_doc.as_ref().unwrap();
    let (num, den) = pd.iter().fold((0.0, 0.0), |(n, d), x| (n + x[0], d + x[1]));
    assert!((num / den - r.ce).abs() < 1e-12 && pd.len() == r.docs);
    // the report reads back from its own JSON (serde_json parses floats to within an ulp)
    let back: SuiteReport = serde_json::from_str(&a.to_json()).unwrap();
    assert_eq!((back.rows.len(), back.qat.len(), back.model_pairs.len(), &back.spec), (a.rows.len(), a.qat.len(), a.model_pairs.len(), &a.spec));
    assert!(back.rows.iter().zip(&a.rows).all(|(x, y)| x.model_id == y.model_id && x.variant == y.variant && (x.ce - y.ce).abs() < 1e-12 && x.tokens == y.tokens && x.expert_load == y.expert_load));
    assert!(a.to_markdown().contains("## QAT delta") && a.to_markdown().contains("tiny-p2-siliconmax"));
    // rows under training's key names
    let rows = a.training_rows();
    assert_eq!(rows.len(), 4);
    assert!(rows[0].get("val_ce").is_none(), "no shard-kind dataset here, so no val_* keys");
}

#[test]
fn variants_masks_and_errors() {
    let models = [tiny("tiny-l1")];
    let docs = tokens_dataset("docs.json", "lain", LongDocs::Truncate);
    // an explicit variant list; a top_k variant is skipped for a dense model
    let spec = SuiteSpec { variants: Some(vec![VariantSpec { quant: "n64".into(), top_k: None }, VariantSpec { quant: "n64".into(), top_k: Some(2) }, VariantSpec { quant: "n64-qat".into(), top_k: None }]), threads: 2, ..Default::default() };
    let r = run(&models, &[docs.clone()], &spec);
    assert_eq!(r.rows.len(), 1);
    assert_eq!((r.rows[0].variant.as_str(), r.rows[0].quant.as_str(), r.rows[0].top_k), ("N64-QAT", "N64-QAT", None));
    assert!(r.qat.is_empty(), "no FP32 row, no delta");
    assert!(VariantSpec { quant: "int4".into(), top_k: None }.to_variant().is_err());
    // windows rule on a long record scores more targets than truncation
    let w = run(&models, &[tokens_dataset("docs.json", "lain", LongDocs::Windows)], &SuiteSpec { variants: Some(fp32()), threads: 2, ..Default::default() });
    let t = run(&models, &[docs.clone()], &SuiteSpec { variants: Some(fp32()), threads: 2, ..Default::default() });
    assert!(w.rows[0].all_tokens > t.rows[0].all_tokens && w.rows[0].windows > w.rows[0].docs as u64);
    // a token outside the model's vocabulary is refused before any scoring
    let bad = Dataset::from_tokens("bad", LongDocs::Truncate, vec![("x".into(), vec![0, 40, 600, 41])]);
    let err = suite::try_run(&models, &[bad], &SuiteSpec::default(), &AtomicBool::new(false), &mut |_| {}).unwrap_err();
    assert!(format!("{err:#}").contains("outside the 512-token vocabulary"), "{err:#}");
    assert!(suite::check(&models, &[Dataset::from_tokens("empty", LongDocs::Truncate, vec![])]).is_err());
    // cancellation
    let stop = AtomicBool::new(true);
    assert!(suite::run(&models, &[docs.clone()], &SuiteSpec::default(), &stop, &mut |_| {}).is_none());
    // progress reaches the planned total
    let mut last = (0, 0);
    let spec = SuiteSpec { variants: Some(fp32()), threads: 3, ..Default::default() };
    suite::run(&models, &[docs], &spec, &AtomicBool::new(false), &mut |p| last = (p.tokens_done, p.tokens_total)).unwrap();
    assert!(last.0 == last.1 && last.0 > 0, "{last:?}");
    // a spec survives JSON both ways, and defaults fill in
    let spec: SuiteSpec = serde_json::from_str(r#"{"datasets":[{"kind":"jsonl","path":"x.jsonl","eos":true,"tail":256},{"kind":"shards","dir":"s"},{"kind":"builtin"}],"mask":"lain_turns","action_weight":1.5}"#).unwrap();
    assert_eq!(spec.mask, Mask::LainTurns);
    assert_eq!(spec.datasets[1], DatasetSpec::Shards { dir: "s".into(), name: None, split: "val".into(), windows: 64, window_tokens: 513, seed: 0 });
    let again: SuiteSpec = serde_json::from_str(&serde_json::to_string(&spec).unwrap()).unwrap();
    assert_eq!(again, spec);
}

#[test]
fn shard_loader() {
    let dir = fixtures().join("eval/shards");
    let a = data::load_shards(&dir, "val", 12, 129, 7, None, None).unwrap();
    let b = data::load_shards(&dir, "val", 12, 129, 7, None, None).unwrap();
    let c = data::load_shards(&dir, "val", 12, 129, 8, None, None).unwrap();
    assert_eq!(a.docs, b.docs, "same seed, same windows");
    assert_ne!(a.docs, c.docs, "another seed, other windows");
    assert_eq!((a.kind.as_str(), a.long_docs, a.docs.len()), ("shards", LongDocs::Truncate, 12));
    assert!(a.note.as_deref().unwrap().contains("not the same windows"));
    // every window is a slice of one of the split's files, and both files get drawn
    let files: Vec<(String, Vec<u32>)> = ["val_0000.bin", "val_0001.bin"].iter().map(|f| (f.to_string(), std::fs::read(dir.join(f)).unwrap().chunks_exact(2).map(|b| u16::from_le_bytes([b[0], b[1]]) as u32).collect())).collect();
    let big = data::load_shards(&dir, "val", 64, 129, 1, None, None).unwrap();
    let mut seen = [false; 2];
    for d in &big.docs {
        assert_eq!(d.tokens.len(), 129);
        let (name, rest) = d.id.split_once('@').unwrap();
        let off: usize = rest.split('#').next().unwrap().parse().unwrap();
        let fi = files.iter().position(|(f, _)| f == name).expect("a val shard");
        assert_eq!(&files[fi].1[off..off + 129], &d.tokens[..]);
        seen[fi] = true;
    }
    assert!(seen[0] && seen[1]);
    // the train split, and a window longer than the shard takes it whole
    let t = data::load_shards(&dir, "train", 3, 4000, 1, None, Some("t")).unwrap();
    assert!(t.name == "t" && t.docs.iter().all(|d| d.tokens.len() == 2048));
    // through a spec, relative to a base directory
    let s = data::load(&DatasetSpec::Shards { dir: "shards".into(), name: None, split: "val".into(), windows: 5, window_tokens: 65, seed: 3 }, Some(&fixtures().join("eval")), None).unwrap();
    assert_eq!((s.docs.len(), s.docs[0].tokens.len(), s.name.as_str()), (5, 65, "shards:val"));

    // refusals
    let tmp = temp_dir("shards");
    let err = data::load_shards(&tmp, "val", 4, 16, 0, None, None).unwrap_err();
    assert!(format!("{err:#}").contains("no shard manifest"), "{err:#}");
    std::fs::write(tmp.join("manifest.json"), r#"{"vocab_size": 512, "train_shards": [], "val_shards": ["v.bin"]}"#).unwrap();
    std::fs::write(tmp.join("v.bin"), [1u8, 0, 2, 0, 3]).unwrap();
    assert!(format!("{:#}", data::load_shards(&tmp, "val", 4, 16, 0, None, None).unwrap_err()).contains("odd byte length"));
    let ids: Vec<u8> = [40u16, 41, 600, 42].iter().flat_map(|t| t.to_le_bytes()).collect();
    std::fs::write(tmp.join("v.bin"), &ids).unwrap();
    assert!(format!("{:#}", data::load_shards(&tmp, "val", 4, 16, 0, None, None).unwrap_err()).contains("outside the vocabulary (512)"));
    // a caller-supplied vocabulary tightens the manifest's
    let ids: Vec<u8> = [40u16, 41, 300, 42].iter().flat_map(|t| t.to_le_bytes()).collect();
    std::fs::write(tmp.join("v.bin"), &ids).unwrap();
    assert!(data::load_shards(&tmp, "val", 4, 16, 0, None, None).is_ok());
    assert!(data::load_shards(&tmp, "val", 4, 16, 0, Some(256), None).is_err());
    assert!(format!("{:#}", data::load_shards(&tmp, "train", 4, 16, 0, None, None).unwrap_err()).contains("no train shards"));
    assert!(data::load_shards(&tmp, "test", 4, 16, 0, None, None).is_err());
    let _ = std::fs::remove_dir_all(&tmp);
}

/// `messages` records render exactly as training's `render_jsonl_record`.
#[test]
fn messages_render_as_training_does() {
    let want: Vec<String> = serde_json::from_value(read_json(&fixtures().join("eval/messages_rendered.json"))).unwrap();
    let raw = std::fs::read_to_string(fixtures().join("eval/messages.jsonl")).unwrap();
    let got: Vec<String> = raw.lines().filter(|l| !l.trim().is_empty()).map(|l| data::render_record(&serde_json::from_str(l).unwrap()).unwrap()).collect();
    assert_eq!(got, want);
    assert!(got[2].contains("line one\nline two") && !got[2].contains("skipped"), "unknown roles are dropped");
    // the v1 suite's shapes still load
    assert_eq!(data::render_record(&serde_json::json!({"prompt": "p"})).unwrap(), "p");
    assert_eq!(data::render_record(&serde_json::json!("bare")).unwrap(), "bare");
    assert!(data::render_record(&serde_json::json!({"other": 1})).is_err());
}

fn edit_ce(report: &Value, model: &str, variant: &str, add: f64) -> Value {
    let mut v = report.clone();
    let key = if v.get("schema").is_some() { "rows" } else { "results" };
    for r in v[key].as_array_mut().unwrap() {
        if r["model_id"] == model && r["variant"] == variant {
            r["ce"] = Value::from(r["ce"].as_f64().unwrap() + add);
        }
    }
    v
}

#[test]
fn comparison_flags_a_regression() {
    let v1_path = fixtures().join("eval/report_v1.json");
    let v1 = read_json(&v1_path);
    let n = v1["results"].as_array().unwrap().len();
    let (model, variant) = (v1["results"][1]["model_id"].as_str().unwrap().to_string(), v1["results"][1]["variant"].as_str().unwrap().to_string());

    // a report against itself
    let same = compare(&v1, &v1, &CompareSpec::default()).unwrap();
    assert!(!same.regressed && same.rows.len() == n && same.rows.iter().all(|r| r.delta == 0.0 && r.method == "point" && r.dataset == "builtin"));
    // one row 0.05 nats worse
    let worse = edit_ce(&v1, &model, &variant, 0.05);
    let c = compare(&v1, &worse, &CompareSpec::default()).unwrap();
    assert!(c.regressed);
    let flagged: Vec<&str> = c.rows.iter().filter(|r| r.regressed).map(|r| r.variant.as_str()).collect();
    assert_eq!(flagged, [variant.as_str()]);
    assert!((c.rows.iter().find(|r| r.regressed).unwrap().delta - 0.05).abs() < 1e-12);
    // the other direction is an improvement, and a wide threshold lets it through
    let back = compare(&worse, &v1, &CompareSpec::default()).unwrap();
    assert!(!back.regressed && back.rows.iter().filter(|r| r.improved).count() == 1);
    assert!(!compare(&v1, &worse, &CompareSpec { threshold: 0.1, ..Default::default() }).unwrap().regressed);
    // through files
    let tmp = temp_dir("compare");
    let worse_path = tmp.join("worse.json");
    std::fs::write(&worse_path, serde_json::to_string(&worse).unwrap()).unwrap();
    let cf = compare_files(&v1_path, &worse_path, &CompareSpec::default()).unwrap();
    assert!(cf.regressed && cf.b.contains("worse.json") && cf.to_markdown().contains("REGRESSED"));
    assert!(compare(&v1, &serde_json::json!({"nothing": 1}), &CompareSpec::default()).is_err());

    // v1 against v2: rows match by model, variant and the built-in dataset
    let rows: Vec<Value> = v1["results"].as_array().unwrap().iter().map(|r| serde_json::json!({"model_id": r["model_id"], "variant": r["variant"], "dataset": "builtin", "ce": r["ce"], "ci95": [r["ce"].as_f64().unwrap() - 0.2, r["ce"].as_f64().unwrap() + 0.2], "tokens": r["tokens_scored"]})).collect();
    let mut v2 = serde_json::json!({"schema": suite::SCHEMA, "generated_utc": "x", "rows": rows});
    v2["rows"].as_array_mut().unwrap().push(serde_json::json!({"model_id": "new-model", "variant": "FP32", "dataset": "builtin", "ce": 3.0, "ci95": [2.9, 3.1], "tokens": 10}));
    let m = compare(&v1, &v2, &CompareSpec::default()).unwrap();
    assert!(m.rows.len() == n && !m.regressed && m.only_in_a.is_empty());
    assert_eq!(m.only_in_b, ["new-model / FP32 / builtin"]);
    assert!(m.rows.iter().all(|r| r.method == "point"), "v1 has no interval");
    // v2 against v2 with intervals: a rise inside the noise is not a regression, one outside is
    let small = compare(&v2, &edit_ce(&v2, &model, &variant, 0.05), &CompareSpec::default()).unwrap();
    assert!(!small.regressed && small.rows.iter().all(|r| r.method == "interval" || r.model_id == "new-model"));
    assert!(compare(&v2, &edit_ce(&v2, &model, &variant, 0.5), &CompareSpec::default()).unwrap().regressed);
    let _ = std::fs::remove_dir_all(&tmp);
}

/// Two real suite reports with per-document sums compare with a paired bootstrap.
#[test]
fn comparison_pairs_documents_when_reports_keep_them() {
    let models = [tiny("tiny-l1")];
    let docs = tokens_dataset("docs.json", "lain", LongDocs::Truncate);
    let spec = SuiteSpec { variants: Some(fp32()), threads: 4, keep_per_doc: true, ..Default::default() };
    let a = serde_json::to_value(run(&models, &[docs], &spec)).unwrap();
    let same = compare(&a, &a, &CompareSpec::default()).unwrap();
    assert_eq!((same.rows[0].method.as_str(), same.rows[0].delta, same.rows[0].ci95, same.regressed), ("paired-bootstrap", 0.0, Some([0.0, 0.0]), false));
    // every document 0.02 nats per token worse: far inside each run's own interval, yet
    // the paired test sees it
    let mut b = a.clone();
    let row = &mut b["rows"][0];
    let per_doc: Vec<[f64; 2]> = serde_json::from_value(row["per_doc"].clone()).unwrap();
    let shifted: Vec<[f64; 2]> = per_doc.iter().map(|x| [x[0] + 0.02 * x[1], x[1]]).collect();
    row["per_doc"] = serde_json::to_value(&shifted).unwrap();
    row["ce"] = Value::from(row["ce"].as_f64().unwrap() + 0.02);
    let c = compare(&a, &b, &CompareSpec::default()).unwrap();
    let r = &c.rows[0];
    assert!(c.regressed && r.method == "paired-bootstrap" && (r.delta - 0.02).abs() < 1e-9, "{r:?}");
    let ci = r.ci95.unwrap();
    assert!(ci[0] > 0.0199 && ci[1] < 0.0201, "{ci:?}");
    let width = a["rows"][0]["ci95"][1].as_f64().unwrap() - a["rows"][0]["ci95"][0].as_f64().unwrap();
    assert!(width > 0.02, "the unpaired interval ({width:.4}) would have hidden a 0.02 shift");
}

// ---- the text path, on the real export -------------------------------------------------------

struct Real {
    root: PathBuf,
    tok: Tokenizer,
    models: Vec<(Entry, Arc<Model>)>,
}

/// The real export, or what it lacks: the test is then skipped (`tests/common/mod.rs`).
fn real(max_models: usize) -> Option<Real> {
    common::or_skip_root((|| {
        let root = registry::resolve_root(None).map_err(|e| format!("no models root: {e:#}"))?;
        let tok_path = root.join("tokenizers/lain16k.tok");
        if !tok_path.is_file() {
            return Err(format!("no tokenizer at {}", tok_path.display()));
        }
        let tok = Tokenizer::load(&tok_path).map_err(|e| format!("the tokenizer does not load: {e:#}"))?;
        let entries: Vec<Entry> = registry::scan(&root, Some(tok.vocab_size())).map_err(|e| format!("the models root {} does not scan: {e:#}", root.display()))?.into_iter().filter(|e| e.runnable()).take(max_models).collect();
        if entries.is_empty() {
            return Err(format!("no runnable model under {}", root.display()));
        }
        let models = entries.into_iter().map(|e| (e.clone(), Arc::new(Model::load(&e.dir).unwrap()))).collect();
        Ok(Real { root, tok, models })
    })())
}

const SFT_SAMPLE: &str = r#"{"messages":[{"role":"system","content":"[U:Kirt|B:close(a+52,t+38,p+28,w68)|M:likes N64]"},{"role":"user","content":"hey lain, are you still awake?"},{"role":"lain","content":"<mood:sleepy>...mm. the monitors are still on, so I am too.<rel:aff=+1>"}]}
{"messages":[{"role":"system","content":"[U:?|B:stranger(a+0,t+0,p+0,w0)]"},{"role":"user","content":"my name is Alice and i like old computers"},{"role":"lain","content":"<mood:smile>Alice. I'll remember.<mem:name=Alice><mem:like:computers=likes old computers>"},{"role":"user","content":"what is the wired?"},{"role":"lain","content":"<mood:thinking>Another layer over this one. People think it is only a network."}]}
{"text":"<|sys|>[U:Al|B:friend(a+30,t+20,p+10,w5)]<|end|>\n<|user|>tell me about protocol 7<|end|>\n<|lain|><mood:wired>It was never just a protocol.<|end|>"}
{"prompt":"The Wired is not merely a network of computers; it is"}
"#;

#[test]
fn text_datasets_on_the_real_export() {
    let Some(r) = real(2) else { return };
    let tmp = temp_dir("text");
    std::fs::write(tmp.join("sft.jsonl"), SFT_SAMPLE).unwrap();
    let sft = DatasetSpec::Jsonl { path: tmp.join("sft.jsonl").display().to_string(), name: Some("sft".into()), bos: true, eos: true, tail: None, max_docs: None, min_tokens: 4, long_docs: LongDocs::Truncate };
    let spec = SuiteSpec { datasets: vec![DatasetSpec::Builtin { name: None }, sft.clone()], threads: 0, bootstrap: BootstrapSpec { resamples: 200, ..Default::default() }, ..Default::default() };
    let datasets = suite::load_datasets(&spec, Some(&r.root), Some(&r.tok)).unwrap();
    assert_eq!(datasets[1].docs.len(), 4);
    // BOS ... EOS, and the bytes add up to the rendered text
    let d0 = &datasets[1].docs[0];
    assert_eq!((d0.tokens[0], *d0.tokens.last().unwrap()), (r.tok.bos, r.tok.eos));
    let rendered = data::render_record(&serde_json::from_str(SFT_SAMPLE.lines().next().unwrap()).unwrap()).unwrap();
    assert_eq!(d0.token_bytes.as_ref().unwrap().iter().sum::<u32>() as usize, rendered.len());
    assert_eq!(r.tok.decode(&d0.tokens[1..d0.tokens.len() - 1]), rendered);
    // tail / max_docs
    let tail = data::load(&DatasetSpec::Jsonl { path: tmp.join("sft.jsonl").display().to_string(), name: None, bos: true, eos: true, tail: Some(3), max_docs: Some(2), min_tokens: 4, long_docs: LongDocs::Truncate }, None, Some(&r.tok)).unwrap();
    assert_eq!(tail.docs.len(), 2);
    assert_eq!(tail.docs[0].tokens, datasets[1].docs[1].tokens, "tail 3 starts at the second record");
    assert!(data::load(&sft, None, None).is_err(), "text needs a tokenizer");

    let report = run(&r.models, &datasets, &spec);
    for row in report.rows.iter().filter(|x| x.dataset == "sft") {
        assert!(row.lain_ce.is_some() && row.lain_tokens > 0 && row.bpb.is_some() && row.buckets.special.tokens > 0, "{} {}", row.model_id, row.variant);
        assert!(row.ce.is_finite() && row.ci95[0] <= row.ce && row.ce <= row.ci95[1]);
    }
    assert!(report.rows.iter().filter(|x| x.dataset == "builtin").all(|x| x.lain_tokens > 0 || x.lain_ce.is_none()));
    let fp32_models = r.models.iter().filter(|(_, m)| m.cfg.precision_capabilities(None).supports_fp32).count();
    assert_eq!(report.qat.len(), 2 * fp32_models);
    println!("{}", report.to_markdown());
    let tr = report.training_rows();
    assert!(tr[0]["lain_val_ce"].is_number() && tr[0]["lain_buckets"]["plain"].is_number());

    // on the built-in prompts the suite scores exactly what the v1 eval scores
    let prompts = eval::load_builtin(&r.root).unwrap();
    for (entry, model) in &r.models {
        for v in eval::default_variants(model) {
            let v1 = eval::eval_variant(model, Some(entry), &r.tok, &prompts, v, &AtomicBool::new(false), |_| {}).unwrap();
            let row = report.rows.iter().find(|x| x.model_id == model.id && x.dataset == "builtin" && x.variant == v.label()).unwrap();
            assert!((row.all_ce - v1.ce).abs() < 1e-9, "{} {}: suite {} vs v1 {}", model.id, v.label(), row.all_ce, v1.ce);
            assert_eq!(row.all_tokens as usize, v1.tokens_scored);
            assert_eq!(row.relu2_active_pct.map(|x| (x * 1e6).round()), v1.relu2_active_pct.map(|x| (x * 1e6).round()));
            assert_eq!(row.expert_load, v1.expert_load);
        }
    }
    // and a v1 report file lines up with it row for row
    let v1_file = eval::Report::new(&r.tok, &prompts, r.models.iter().flat_map(|(e, m)| eval::default_variants(m).into_iter().map(|v| eval::eval_variant(m, Some(e), &r.tok, &prompts, v, &AtomicBool::new(false), |_| {}).unwrap()).collect::<Vec<_>>()).collect());
    let c = compare(&serde_json::from_str(&v1_file.to_json()).unwrap(), &serde_json::to_value(&report).unwrap(), &CompareSpec::default()).unwrap();
    assert!(!c.regressed && c.only_in_a.is_empty() && c.rows.iter().all(|x| x.delta.abs() < 1e-9), "{}", c.to_markdown());
    let _ = std::fs::remove_dir_all(&tmp);
}

/// Printed, not asserted: 32k tokens x 4 models x 2 variants on 8 threads.
///   cargo test --test eval_suite throughput -- --ignored --nocapture
#[test]
#[ignore]
fn throughput_32k_tokens_4_models_2_variants_8_threads() {
    let Some(r) = real(4) else { return };
    // about 32k tokens of text the root always has: the reference sources
    let mut text = String::new();
    for f in ["reference/lain_model.py", "reference/make-lain-tok.py", "reference/fast_tok.py"] {
        text.push_str(&std::fs::read_to_string(r.root.join(f)).unwrap_or_default());
    }
    let ids = r.tok.encode(&text, false, false);
    let window = r.models[0].1.capacity() + 1;
    let docs: Vec<(String, Vec<u32>)> = ids.chunks(window).filter(|c| c.len() == window).take(64).enumerate().map(|(i, c)| (format!("w{i}"), c.to_vec())).collect();
    let ds = Dataset::from_tokens("text-32k", LongDocs::Truncate, docs);
    let targets: usize = ds.docs.iter().map(|d| d.tokens.len() - 1).sum();
    let spec = SuiteSpec { variants: Some(vec![VariantSpec { quant: "fp32".into(), top_k: None }, VariantSpec { quant: "n64".into(), top_k: None }]), threads: 8, bootstrap: BootstrapSpec { resamples: 1000, ..Default::default() }, ..Default::default() };
    let t0 = std::time::Instant::now();
    let report = run(&r.models, &[ds], &spec);
    let secs = t0.elapsed().as_secs_f64();
    let total = targets * r.models.len() * 2;
    println!("{} scored targets x {} models x 2 variants = {} steps on 8 threads: {:.1} s ({:.0} tok/s)", targets, r.models.len(), total, secs, total as f64 / secs);
    for row in &report.rows {
        println!("  {:<26} {:<8} CE {:.4} [{:.4}, {:.4}]  {:.0} tok/s", row.model_id, row.variant, row.ce, row.ci95[0], row.ci95[1], row.mac_tps);
    }
    for p in report.model_pairs.iter().filter(|p| p.variant == "N64-QAT") {
        println!("  {} vs {}: Δ CE {:+.4} [{:+.4}, {:+.4}] better: {}", p.a, p.b, p.ce_delta.delta, p.ce_delta.ci95[0], p.ce_delta.ci95[1], p.better);
    }
}
