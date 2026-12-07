//! Cart-LoRA adapters through the operations layer: `adapter_load`, `adapters`,
//! `adapter_unload`, `adapter_route`, and `adapter` / `adapter_scale` on `generate`,
//! `score`, `compare`, `chat_open`, `chat_edit`.
//!
//! Hermetic: the models root is `tests/fixtures/root_tiny` (its `tiny-dense` is the
//! `tiny-l1` model the `tests/fixtures/lora/tiny__tiny-l1.*` fixtures were made for), the
//! machine is a `resources::FixedProbe`, and files are written only under the system temp
//! dir. The engine itself is checked against the reference in `tests/lora.rs`; here the
//! question is whether the ops hand it the adapter, book it, and label the result.

use tachibana::chat::{self, ChatEvent, KvMode, RunParams};
use tachibana::lora::{self, Adapter, SCRATCH_MAX};
use tachibana::model::{Model, QuantMode, Session};
use tachibana::ops::{self, lora_ops, Ctx, JobCtl};
use tachibana::resources::{FixedProbe, Governor, GovernorConfig};
use tachibana::sample::{SampleParams, Sampler};
use safetensors::{Dtype, SafeTensors};
use serde_json::{json, Value};
use std::path::{Path, PathBuf};
use std::sync::atomic::AtomicBool;
use std::sync::Arc;

const GIB: u64 = 1024 * 1024 * 1024;
/// A logit error below the engine's FP32 tolerance (max error < 1e-3, `tests/lora.rs`)
/// moves a log-probability by less than twice that: once through the token's own logit and
/// once through the log-partition.
const LOGPROB_TOL: f64 = 2e-3;
const DENSE: &str = "tiny-dense";
const L1: &str = "tiny__tiny-l1";

fn root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/root_tiny")
}

/// A file of `tests/fixtures/lora`.
fn fx(name: &str) -> String {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/lora").join(name).to_str().unwrap().to_string()
}

fn canon(path: &str) -> String {
    std::fs::canonicalize(path).unwrap().to_str().unwrap().to_string()
}

fn tmp(tag: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("lain-eval-ops-lora-{tag}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

/// A context on a fake machine with room for everything: no headroom, no safety margin.
fn ctx() -> Arc<Ctx> {
    let probe = Arc::new(FixedProbe::machine(64 * GIB, 32 * GIB, 8));
    let cfg = GovernorConfig { headroom_bytes: Some(0), safety_factor: 1.0, worker_overhead_bytes: 0, probe_ttl_ms: 0, ..Default::default() };
    Ctx::open_with(root(), Governor::new(probe, cfg, None)).unwrap()
}

fn call(ctx: &Ctx, op: &str, a: Value) -> anyhow::Result<Value> {
    ops::run_op(ctx, op, a, &JobCtl::new("t"))
}

fn ok(ctx: &Ctx, op: &str, a: Value) -> Value {
    call(ctx, op, a.clone()).unwrap_or_else(|e| panic!("{op} {a}: {e:#}"))
}

fn err(ctx: &Ctx, op: &str, a: Value) -> anyhow::Error {
    call(ctx, op, a.clone()).err().unwrap_or_else(|| panic!("{op} {a} was not refused"))
}

/// The governor's books as `resources` shows them: every reservation, and the totals.
fn books(ctx: &Ctx) -> Value {
    let st = &ok(ctx, "resources", json!({}))["status"];
    json!({"reservations": st["reservations"], "by_kind": st["by_kind"], "reserved_bytes": st["reserved_bytes"], "reserved_pending_bytes": st["reserved_pending_bytes"], "reserved_resident_bytes": st["reserved_resident_bytes"], "released_credit_bytes": st["released_credit_bytes"]})
}

fn adapter_rows(ctx: &Ctx) -> Vec<Value> {
    ok(ctx, "resources", json!({}))["status"]["reservations"].as_array().unwrap().iter().filter(|r| r["kind"] == "adapter").cloned().collect()
}

/// The reference's dump for the `tiny-l1` adapter: the token IDs it ran, and its logits
/// with and without the adapter at every position.
struct Expect {
    bytes: Vec<u8>,
}

impl Expect {
    fn load() -> Self {
        Self { bytes: std::fs::read(fx(&format!("{L1}.expect.safetensors"))).unwrap() }
    }
    fn tokens(&self) -> Vec<u32> {
        let st = SafeTensors::deserialize(&self.bytes).unwrap();
        let t = st.tensor("tokens").unwrap();
        assert_eq!(t.dtype(), Dtype::I64);
        t.data().chunks_exact(8).map(|b| i64::from_le_bytes(b.try_into().unwrap()) as u32).collect()
    }
    /// One row of logits per position.
    fn logits(&self, name: &str) -> Vec<Vec<f32>> {
        let st = SafeTensors::deserialize(&self.bytes).unwrap();
        let t = st.tensor(name).unwrap_or_else(|_| panic!("the fixture has no {name}"));
        assert_eq!(t.dtype(), Dtype::F32);
        let v = t.shape()[1];
        let flat: Vec<f32> = t.data().chunks_exact(4).map(|b| f32::from_le_bytes(b.try_into().unwrap())).collect();
        flat.chunks(v).map(|r| r.to_vec()).collect()
    }
    /// What `score {ids, per_token}` must return against these logits: entry `j` is the
    /// log-probability of `tokens[j + 1]` under row `j`.
    fn logprobs(&self, name: &str) -> Vec<f64> {
        let (tokens, rows) = (self.tokens(), self.logits(name));
        (0..tokens.len() - 1)
            .map(|j| {
                let row = &rows[j];
                let max = row.iter().cloned().fold(f32::MIN, f32::max) as f64;
                let log_z = max + row.iter().map(|&l| (l as f64 - max).exp()).sum::<f64>().ln();
                row[tokens[j + 1] as usize] as f64 - log_z
            })
            .collect()
    }
}

fn scored(v: &Value) -> Vec<f64> {
    v["tokens"].as_array().unwrap().iter().map(|t| t["logprob"].as_f64().unwrap()).collect()
}

fn worst(got: &[f64], want: &[f64]) -> f64 {
    assert_eq!(got.len(), want.len());
    got.iter().zip(want).map(|(g, w)| (g - w).abs()).fold(0.0, f64::max)
}

fn score_ids(ctx: &Ctx, ids: &[u32], quant: &str, adapter: Option<&str>) -> Value {
    let mut a = json!({"model": DENSE, "ids": ids, "per_token": true, "variant": {"quant": quant}});
    if let Some(p) = adapter {
        a["adapter"] = json!(p);
    }
    ok(ctx, "score", a)
}

// ---- load, list, unload: the books ------------------------------------------------------------

#[test]
fn a_loaded_adapter_is_on_the_books_and_unloading_returns_them() {
    let ctx = ctx();
    // a model on the books first, so "the prior state" is not an empty one
    ok(&ctx, "generate", json!({"model": DENSE, "prompt": "The Wired is", "max_tokens": 2, "seed": 1}));
    let before = books(&ctx);
    assert!(adapter_rows(&ctx).is_empty());
    assert_eq!(ok(&ctx, "adapters", json!({}))["count"], 0);

    let path = fx(&format!("{L1}.fp32.lnlr"));
    let r = ok(&ctx, "adapter_load", json!({"path": path, "model": DENSE}));
    assert_eq!(r["schema"], "lain-eval/adapter_load/v1");
    assert_eq!(r["already_loaded"], false);
    assert_eq!(r["compatible"], json!({"model_id": DENSE, "ok": true}));
    let a = &r["adapter"];
    assert_eq!((a["name"].as_str(), a["source"].as_str(), a["weight_fmt"].as_str()), (Some(L1), Some("lnlr"), Some("fp32")));
    assert_eq!((a["rank"].as_u64(), a["alpha"].as_f64(), a["gain"].as_f64(), a["n_layers"].as_u64(), a["dim"].as_u64()), (Some(4), Some(8.0), Some(2.0), Some(4), Some(64)));
    assert_eq!(a["targets"], json!(["q", "k", "v", "o", "w1", "w2"]));
    assert_eq!(a["keywords"], json!(["wired", "navi"]));
    assert_eq!(a["path"], canon(&path), "the key is the canonical path");
    assert_eq!(a["sha256"].as_str().unwrap().len(), 64);
    assert_eq!((a["reference_checked"].as_bool(), a["reference_note"].is_null()), (Some(true), true), "an FP32 payload at intensity 1 is what the reference ran");
    // reserved as Kind::Adapter, keyed by the path, at the bytes really held
    let resident = a["resident_bytes"].as_u64().unwrap();
    assert_eq!(resident as usize, Adapter::load(Path::new(&path)).unwrap().resident_bytes());
    assert_eq!(a["reservation"], json!({"kind": "adapter", "key": canon(&path), "bytes": resident, "resident": true, "holders": 1}));
    let rows = adapter_rows(&ctx);
    assert_eq!(rows.len(), 1, "`resources` shows it: {rows:?}");
    assert_eq!((rows[0]["key"].as_str().unwrap(), rows[0]["bytes"].as_u64().unwrap(), rows[0]["resident"].as_bool().unwrap()), (canon(&path).as_str(), resident, true));
    let st = ok(&ctx, "resources", json!({}))["status"].clone();
    assert_eq!(st["by_kind"]["adapter"]["count"], 1);
    assert_eq!(st["by_kind"]["adapter"]["bytes"], resident);
    assert_eq!(st["reserved_bytes"].as_u64().unwrap(), before["reserved_bytes"].as_u64().unwrap() + resident, "the load buffer is gone, only the adapter was added");

    // the path is the key: loading again, by another spelling too, finds the loaded one
    let other_spelling = format!("{}/../lora/{L1}.fp32.lnlr", Path::new(&path).parent().unwrap().display());
    for p in [path.clone(), other_spelling] {
        let again = ok(&ctx, "adapter_load", json!({"path": p}));
        assert_eq!(again["already_loaded"], true);
        assert_eq!(again["loaded"], 1);
    }
    assert_eq!(adapter_rows(&ctx).len(), 1);

    // `adapters` lists it, with whether it fits a model
    let l = ok(&ctx, "adapters", json!({"model": "tiny-moe"}));
    assert_eq!((l["count"].as_u64(), l["resident_bytes"].as_u64(), l["scratch_limit_bytes"].as_u64()), (Some(1), Some(resident), Some(SCRATCH_MAX as u64)));
    assert_eq!(l["adapters"][0]["slot"], 0);
    assert_eq!(l["adapters"][0]["users"], 0);
    assert_eq!(l["adapters"][0]["compatible"]["ok"], false, "tiny-moe is another geometry: {}", l["adapters"][0]["compatible"]);
    assert!(l["adapters"][0]["compatible"]["reason"].as_str().unwrap().contains("the model"), "{}", l["adapters"][0]["compatible"]);
    assert_eq!(ok(&ctx, "models_loaded", json!({}))["count"], 1, "asking whether an adapter fits a model does not load the model");

    // a second adapter: an INT8 payload says what the reference did not check
    let int8 = fx(&format!("{L1}.int8.lnlr"));
    let r8 = ok(&ctx, "adapter_load", json!({"path": int8}));
    assert_eq!(r8["adapter"]["weight_fmt"], "int8");
    assert_eq!(r8["adapter"]["reference_checked"], false);
    assert_eq!(r8["adapter"]["reference_note"], lora_ops::REF_QUANT_PAYLOAD);
    assert_eq!(r8["adapter"]["slot"], 1);
    assert_eq!(adapter_rows(&ctx).len(), 2);

    // unload by path, then the rest: the books are what they were
    let u = ok(&ctx, "adapter_unload", json!({"path": path}));
    assert_eq!(u["unloaded"].as_array().unwrap().len(), 1);
    assert_eq!((u["freed_bytes"].as_u64(), u["loaded"].as_u64()), (Some(resident), Some(1)));
    let u = ok(&ctx, "adapter_unload", json!({"all": true}));
    assert_eq!((u["unloaded"].as_array().unwrap().len(), u["in_use"].as_array().unwrap().len(), u["loaded"].as_u64()), (1, 0, Some(0)));
    assert_eq!(books(&ctx), before, "unloading returns the books to the prior state");
    assert_eq!(ok(&ctx, "adapters", json!({}))["count"], 0);
    // an adapter that is not loaded is not an error, and says so
    let u = ok(&ctx, "adapter_unload", json!({"path": path}));
    assert_eq!(u["not_loaded"], json!([canon(&path)]));
    assert!(ops::is_bad_args(&err(&ctx, "adapter_unload", json!({}))));
    assert!(ops::is_bad_args(&err(&ctx, "adapter_unload", json!({"path": path, "all": true}))));
}

#[test]
fn an_adapter_named_by_an_op_is_loaded_once_and_stays_loaded() {
    let ctx = ctx();
    let path = fx(&format!("{L1}.adapter.safetensors"));
    // four sides name the same file at once: one adapter, one reservation
    let g = ok(&ctx, "generate", json!({"models": [DENSE, DENSE, DENSE, DENSE], "prompt": "The Wired is", "max_tokens": 4, "seed": 5, "adapter": path}));
    let results = g["results"].as_array().unwrap();
    assert_eq!(results.len(), 4);
    for r in results {
        assert_eq!(r["adapter"]["source"], "safetensors");
        assert_eq!(r["text"], results[0]["text"]);
    }
    assert_eq!(adapter_rows(&ctx).len(), 1);
    let l = ok(&ctx, "adapters", json!({}));
    assert_eq!(l["count"], 1);
    assert_eq!(l["adapters"][0]["users"], 0, "the run is over");
    // a state dict and the FP32 image exported from it are the same adapter bit for bit,
    // under two keys
    let lnlr = fx(&format!("{L1}.fp32.lnlr"));
    let g2 = ok(&ctx, "generate", json!({"model": DENSE, "prompt": "The Wired is", "max_tokens": 4, "seed": 5, "adapter": lnlr, "per_token": true}));
    let g1 = ok(&ctx, "generate", json!({"model": DENSE, "prompt": "The Wired is", "max_tokens": 4, "seed": 5, "adapter": path, "per_token": true}));
    assert_eq!(g1["tokens"], g2["tokens"]);
    assert_eq!(ok(&ctx, "adapters", json!({}))["count"], 2);
}

#[test]
fn an_adapter_load_is_admitted_by_the_memory_guard_like_any_load() {
    // a machine with 100 kB free: the 61,600-byte image does not fit beside its load plan
    let probe = Arc::new(FixedProbe::machine(64 * GIB, 100_000, 8));
    let cfg = GovernorConfig { headroom_bytes: Some(0), safety_factor: 1.0, worker_overhead_bytes: 0, probe_ttl_ms: 0, ..Default::default() };
    let ctx = Ctx::open_with(root(), Governor::new(probe, cfg, None)).unwrap();
    let path = fx(&format!("{L1}.fp32.lnlr"));
    let file = std::fs::metadata(&path).unwrap().len();
    let e = err(&ctx, "adapter_load", json!({"path": path}));
    let r = ops::guard::refusal(&e).unwrap_or_else(|| panic!("not a refusal: {e:#}"));
    // eight times the file for the matrices (the bound before it is parsed) and the file itself
    assert_eq!(r.needed_bytes, 9 * file, "{r:?}");
    assert!(r.plan.contains("load adapter"), "{}", r.plan);
    assert!(adapter_rows(&ctx).is_empty());
    assert_eq!(ok(&ctx, "adapters", json!({}))["count"], 0, "a refused load leaves nothing");
    // the overrides apply as to any load: `warn` goes ahead and says so
    let w = ok(&ctx, "adapter_load", json!({"path": path, "mem_guard": "warn"}));
    assert_eq!(w["resource_warning"]["policy"], "warn");
    let resident = w["adapter"]["resident_bytes"].as_u64().unwrap();
    let rows = adapter_rows(&ctx);
    assert_eq!((rows.len(), rows[0]["bytes"].as_u64()), (1, Some(resident)), "booked at the real size once loaded");
    // already loaded: nothing new to admit, so nothing to refuse
    assert_eq!(ok(&ctx, "adapter_load", json!({"path": path}))["already_loaded"], true);
    ok(&ctx, "adapter_unload", json!({"all": true}));
    assert!(adapter_rows(&ctx).is_empty());
    assert_eq!(ok(&ctx, "resources", json!({}))["status"]["reserved_bytes"], 0);
}

// ---- the scratch limit ------------------------------------------------------------------------

#[test]
fn the_scratch_limit_is_reported_and_never_enforced() {
    let ctx = ctx();
    // every LNLR image of the tiny models: the payload figure is the file minus its header
    for stem in ["tiny__tiny-l1", "tiny__tiny-smoke", "tiny__tiny-p2-siliconmax", "tiny__tiny-qknorm-embfactor-sf"] {
        for fmt in ["fp32", "int8", "q4_0"] {
            let path = fx(&format!("{stem}.{fmt}.lnlr"));
            let a = ok(&ctx, "adapter_load", json!({"path": path}))["adapter"].clone();
            let file = std::fs::metadata(&path).unwrap().len();
            assert_eq!(a["file_bytes"], file);
            assert_eq!(a["scratch"]["as_loaded"], json!({"weight_fmt": fmt, "payload_bytes": file - lora::HEADER_BYTES as u64, "fits": true}), "{stem}.{fmt}");
            assert_eq!(a["scratch"]["payload_bytes"][fmt], file - lora::HEADER_BYTES as u64, "{stem}.{fmt}");
            assert_eq!(a["scratch"]["limit_bytes"], 262_144);
            assert!(a["scratch"].get("note").is_none());
        }
    }
    // The all-target rank-4 adapters of the two real models (docs/lora.md): state dicts,
    // which need no model to load. One is over the limit in every format, the other fits
    // in INT8 only. Both load, and say so.
    let wide = ok(&ctx, "adapter_load", json!({"path": fx("real__A10-R2F-8L-Wide1600.adapter.safetensors")}))["adapter"].clone();
    assert_eq!(wide["scratch"]["payload_bytes"]["int8"], 275_200);
    assert_eq!(wide["scratch"]["fits"], json!({"fp32": false, "int8": false, "q4_0": false}));
    assert_eq!(wide["scratch"]["as_loaded"]["fits"], false);
    let note = wide["scratch"]["note"].as_str().unwrap();
    assert!(note.contains("262144") && note.contains("The engine has no such limit"), "{note}");
    let moe = ok(&ctx, "adapter_load", json!({"path": fx("real__A10-R2C-k4-MoE.adapter.safetensors")}))["adapter"].clone();
    assert_eq!(moe["scratch"]["payload_bytes"]["int8"], 167_360);
    assert_eq!(moe["scratch"]["fits"], json!({"fp32": false, "int8": true, "q4_0": false}));
    // the INT8 image of that adapter is the one that was exported: it fits as loaded
    let moe8 = ok(&ctx, "adapter_load", json!({"path": fx("real__A10-R2C-k4-MoE.int8.lnlr")}))["adapter"].clone();
    assert_eq!(moe8["scratch"]["as_loaded"], json!({"weight_fmt": "int8", "payload_bytes": 167_520 - 160, "fits": true}));
    assert_eq!(moe8["reference_checked"], false);
    // nothing was refused: all of them are loaded and on the books
    let n = ok(&ctx, "adapters", json!({}))["count"].as_u64().unwrap();
    assert_eq!(n, 15);
    assert_eq!(adapter_rows(&ctx).len(), 15);
}

// ---- named errors -----------------------------------------------------------------------------

#[test]
fn an_adapter_that_does_not_fit_or_is_no_adapter_is_a_named_error() {
    let ctx = ctx();
    let real = fx("real__A10-R2C-k4-MoE.adapter.safetensors");
    let l1 = fx(&format!("{L1}.fp32.lnlr"));
    let named = |e: &anyhow::Error, code: &str| {
        let ae = lora_ops::adapter_error(e).unwrap_or_else(|| panic!("not an adapter error: {e:#}"));
        assert_eq!(ae.code(), code);
        assert!(format!("{e:#}").starts_with(&format!("{code}: ")), "the name starts the message: {e:#}");
        assert!(!ops::is_bad_args(e));
    };
    // every op that takes an adapter refuses one made for another geometry, before it runs
    let gen = json!({"model": DENSE, "prompt": "The Wired is", "max_tokens": 4, "seed": 1, "adapter": real});
    let e = err(&ctx, "generate", gen);
    named(&e, "adapter_incompatible");
    assert_eq!(ok(&ctx, "adapters", json!({}))["count"], 0, "an adapter loaded only to find it does not fit is not kept");
    let text = format!("{e:#}");
    assert!(text.contains("real__A10-R2C-k4-MoE") && text.contains(DENSE) && text.contains("the model has 4 x 64"), "{text}");
    named(&err(&ctx, "score", json!({"model": DENSE, "text": "The Wired is a network.", "adapter": real})), "adapter_incompatible");
    named(&err(&ctx, "compare", json!({"a": {"model": DENSE}, "b": {"model": DENSE, "adapter": real}, "prompt": "x", "max_tokens": 2, "seed": 1})), "adapter_incompatible");
    named(&err(&ctx, "generate", json!({"models": [{"model": DENSE, "adapter": l1}, {"model": "tiny-moe", "adapter": l1}], "prompt": "x", "max_tokens": 2, "seed": 1})), "adapter_incompatible");
    named(&err(&ctx, "chat_open", json!({"model": "tiny-moe", "adapter": l1})), "adapter_incompatible");
    assert_eq!(ok(&ctx, "resources", json!({}))["chat_sessions"], 0, "a refused chat_open leaves no session");
    // adapter_load with a model: refused, and the adapter is not kept
    ok(&ctx, "adapter_unload", json!({"all": true}));
    named(&err(&ctx, "adapter_load", json!({"path": real, "model": DENSE})), "adapter_incompatible");
    assert_eq!(ok(&ctx, "adapters", json!({}))["count"], 0);
    assert!(adapter_rows(&ctx).is_empty());
    // ... unless it was loaded already: then it stays
    ok(&ctx, "adapter_load", json!({"path": real}));
    named(&err(&ctx, "adapter_load", json!({"path": real, "model": DENSE})), "adapter_incompatible");
    assert_eq!(ok(&ctx, "adapters", json!({}))["count"], 1);
    ok(&ctx, "adapter_unload", json!({"all": true}));

    // a chat session keeps its adapter through a refused change of model
    let sid = ok(&ctx, "chat_open", json!({"model": DENSE, "config": {"reply_cap": 8}, "seed": 3, "adapter": l1}))["session_id"].as_str().unwrap().to_string();
    named(&err(&ctx, "chat_edit", json!({"session_id": sid, "op": "set_model", "args": {"model": "tiny-moe"}})), "adapter_incompatible");
    named(&err(&ctx, "chat_edit", json!({"session_id": sid, "op": "set_adapter", "args": {"adapter": real}})), "adapter_incompatible");
    let st = ok(&ctx, "chat_state", json!({"session_id": sid}));
    assert_eq!((st["model_id"].as_str(), st["adapter"]["name"].as_str()), (Some(DENSE), Some(L1)));
    let t = ok(&ctx, "chat_send", json!({"session_id": sid, "user": "hello"}));
    assert!(t["stats"]["generated"].as_u64().unwrap() > 0 && t["adapter"]["name"] == L1);
    ok(&ctx, "chat_close", json!({"session_id": sid}));
    // (the adapter the session ran under stays loaded until it is unloaded)
    assert_eq!(ok(&ctx, "adapter_unload", json!({"all": true}))["unloaded"].as_array().unwrap().len(), 1);

    // a file that is no adapter, and no file at all
    let dir = tmp("invalid");
    let junk = dir.join("junk.lnlr");
    std::fs::write(&junk, b"LNLR this is not a header").unwrap();
    named(&err(&ctx, "adapter_load", json!({"path": junk.to_str().unwrap()})), "adapter_invalid");
    named(&err(&ctx, "adapter_load", json!({"path": fx(&format!("{L1}.fp32.lnlr.delta.txt"))})), "adapter_invalid");
    named(&err(&ctx, "generate", json!({"model": DENSE, "prompt": "x", "adapter": dir.join("absent.lnlr").to_str().unwrap()})), "adapter_invalid");
    // a corrupted image fails its CRC
    let mut image = std::fs::read(&l1).unwrap();
    let last = image.len() - 1;
    image[last] ^= 0x55;
    let corrupt = dir.join("corrupt.lnlr");
    std::fs::write(&corrupt, &image).unwrap();
    named(&err(&ctx, "adapter_load", json!({"path": corrupt.to_str().unwrap()})), "adapter_invalid");
    // none of them left anything on the books
    assert!(adapter_rows(&ctx).is_empty());
    assert_eq!(ok(&ctx, "adapters", json!({}))["count"], 0);

    // usage errors stay usage errors
    for a in [
        json!({"model": DENSE, "prompt": "x", "adapter_scale": 0.5}),
        json!({"model": DENSE, "prompt": "x", "adapter": l1, "adapter_scale": 2.5}),
        json!({"model": DENSE, "prompt": "x", "adapter": l1, "adapter_scale": -0.1}),
    ] {
        let e = err(&ctx, "generate", a.clone());
        assert!(ops::is_bad_args(&e), "{a}: {e:#}");
    }
    assert!(ops::is_bad_args(&err(&ctx, "compare", json!({"a": {"model": DENSE}, "b": {"model": DENSE}, "prompt": "x", "adapter_scale": 0.5}))));
    assert!(ops::is_bad_args(&err(&ctx, "compare", json!({"a": {"model": DENSE}, "b": {"model": DENSE, "adapter_scale": 0.5}, "prompt": "x"}))));
    let _ = std::fs::remove_dir_all(&dir);
}

// ---- generate, score, compare -----------------------------------------------------------------

#[test]
fn generate_under_an_adapter_is_the_engine_and_the_copied_loop_has_not_drifted() {
    let ctx = ctx();
    let path = fx(&format!("{L1}.adapter.safetensors"));
    let base_args = json!({"model": DENSE, "prompt": "The Wired is", "max_tokens": 24, "seed": 5, "per_token": true, "variant": {"quant": "fp32"}});
    let with = |extra: Value| {
        let mut a = base_args.clone();
        for (k, v) in extra.as_object().unwrap() {
            a[k] = v.clone();
        }
        ok(&ctx, "generate", a)
    };
    let base = with(json!({}));
    assert!(base.get("adapter").is_none(), "a result without an adapter is what it was");
    // Intensity 0 goes through lora_ops' copy of the generation loop and must give exactly
    // what gen::run gives: every token, logprob, entropy and rank, and the bookkeeping.
    let zero = with(json!({"adapter": path, "adapter_scale": 0}));
    for k in ["tokens", "text", "generated", "stop_reason", "prompt_tokens", "dropped", "mean_logprob", "mean_entropy", "seed", "prompt"] {
        assert_eq!(zero[k], base[k], "{k}: the adapted loop at intensity 0 differs from gen::run");
    }
    assert_eq!(zero["adapter"]["scale"], 0.0);
    assert_eq!(zero["adapter"]["reference_checked"], true);
    // the same holds in N64-QAT, with a stop set and for a long run that fills the context
    for extra in [json!({"variant": {"quant": "n64"}}), json!({"stop": "none", "max_tokens": 200}), json!({"temperature": 0, "max_tokens": 8})] {
        let (b, z) = (with(extra.clone()), {
            let mut e = extra.clone();
            e["adapter"] = json!(path);
            e["adapter_scale"] = json!(0);
            with(e)
        });
        for k in ["tokens", "text", "generated", "stop_reason"] {
            assert_eq!(z[k], b[k], "{extra}: {k}");
        }
    }

    // with the adapter the run is another one
    let lora = with(json!({"adapter": path}));
    let ad = &lora["adapter"];
    assert_eq!((ad["name"].as_str(), ad["weight_fmt"].as_str(), ad["scale"].as_f64(), ad["rank"].as_u64()), (Some(L1), Some("fp32"), Some(1.0), Some(4)));
    assert_eq!((ad["reference_checked"].as_bool(), ad["reference_note"].is_null()), (Some(true), true));
    assert_eq!(ad["scratch"]["limit_bytes"], 262_144);
    assert_eq!(ad["scratch"]["fits"], true);
    assert_eq!(ad["path"], canon(&path));
    assert_ne!(lora["tokens"][0]["logprob"], base["tokens"][0]["logprob"], "the adapter changed nothing");
    assert_ne!(lora["tokens"][0]["entropy"], base["tokens"][0]["entropy"]);

    // and it is the engine's: the first token's statistics are those of a session the
    // adapter was attached to by hand, fed the same prompt
    let model = Arc::new(Model::load(&root().join("models").join(DENSE)).unwrap());
    let adapter = Arc::new(Adapter::load(Path::new(&path)).unwrap());
    let prompt = ctx.tok.encode("The Wired is", true, false);
    for (result, attach) in [(&base, false), (&lora, true)] {
        let mut s = Session::new(model.clone(), QuantMode::FP32);
        if attach {
            s.set_adapter(Some(adapter.clone())).unwrap();
        }
        let logits = s.feed(&prompt).to_vec();
        let first = result["tokens"][0]["id"].as_u64().unwrap() as u32;
        let stat = Sampler::default().stat(&logits, first);
        assert_eq!(result["tokens"][0]["logprob"].as_f64().unwrap(), stat.logprob as f64, "adapter attached: {attach}");
        assert_eq!(result["tokens"][0]["entropy"].as_f64().unwrap(), stat.entropy as f64);
        assert_eq!(result["tokens"][0]["rank"].as_u64().unwrap(), stat.rank as u64);
    }

    // a quantized payload, and an intensity other than 1, say what the reference never ran
    for (fmt, label) in [("int8", "int8"), ("q4_0", "q4_0")] {
        let q = with(json!({"adapter": fx(&format!("{L1}.{fmt}.lnlr"))}));
        assert_eq!(q["adapter"]["weight_fmt"], label);
        assert_eq!(q["adapter"]["reference_checked"], false, "{fmt}");
        assert_eq!(q["adapter"]["reference_note"], lora_ops::REF_QUANT_PAYLOAD);
        assert_ne!(q["tokens"][0]["logprob"], base["tokens"][0]["logprob"], "{fmt}: the adapter acts");
        assert_ne!(q["tokens"][0]["logprob"], lora["tokens"][0]["logprob"], "{fmt}: it is not the FP32 adapter");
    }
    let half = with(json!({"adapter": path, "adapter_scale": 0.5}));
    assert_eq!((half["adapter"]["scale"].as_f64(), half["adapter"]["reference_checked"].as_bool()), (Some(0.5), Some(false)));
    assert_eq!(half["adapter"]["reference_note"], lora_ops::REF_SCALED);
    assert_ne!(half["tokens"][0]["logprob"], lora["tokens"][0]["logprob"]);
    assert_ne!(half["tokens"][0]["logprob"], base["tokens"][0]["logprob"]);
    assert_eq!(with(json!({"adapter": path, "adapter_scale": 1}))["tokens"], lora["tokens"]);
}

#[test]
fn score_on_the_reference_tokens_matches_the_reference_with_and_without_the_adapter() {
    let ctx = ctx();
    let ex = Expect::load();
    let tokens = ex.tokens();
    assert_eq!(tokens.len(), 40);
    let (want_base, want_lora) = (ex.logprobs("base_fp32"), ex.logprobs("lora_fp32"));
    assert!(worst(&want_base, &want_lora) > 0.05, "the reference's two dumps are too close to tell apart");

    // FP32: every one of the 39 scored positions is the reference's, without and with
    let base = score_ids(&ctx, &tokens, "fp32", None);
    assert_eq!(base["tokens_scored"], 39);
    assert!(base.get("adapter").is_none());
    let w_base = worst(&scored(&base), &want_base);
    assert!(w_base < LOGPROB_TOL, "base: worst logprob error {w_base:.3e}");
    let mut w_lora = 0f64;
    for file in [format!("{L1}.adapter.safetensors"), format!("{L1}.fp32.lnlr")] {
        let r = score_ids(&ctx, &tokens, "fp32", Some(&fx(&file)));
        assert_eq!(r["adapter"]["reference_checked"], true);
        let w = worst(&scored(&r), &want_lora);
        assert!(w < LOGPROB_TOL, "{file}: worst logprob error {w:.3e}");
        assert!(worst(&scored(&r), &want_base) > 0.05, "{file}: the adapter did not act");
        w_lora = w_lora.max(w);
    }
    // the per-token IDs are the ones given, shifted by one: nothing was added in front
    let ids: Vec<u64> = base["tokens"].as_array().unwrap().iter().map(|t| t["id"].as_u64().unwrap()).collect();
    assert_eq!(ids, tokens[1..].iter().map(|&t| t as u64).collect::<Vec<_>>());

    // N64-QAT, as tests/lora.rs holds it: the first position strictly, the later ones
    // counted (a rounding flip may move them; on this model none does)
    let mut lead = Vec::new();
    for (name, adapter) in [("base_qat", None), ("lora_qat", Some(fx(&format!("{L1}.adapter.safetensors"))))] {
        let got = scored(&score_ids(&ctx, &tokens, "n64", adapter.as_deref()));
        let want = ex.logprobs(name);
        assert!((got[0] - want[0]).abs() < LOGPROB_TOL, "{name} at the first position: {:.3e}", (got[0] - want[0]).abs());
        lead.push(got.iter().zip(&want).take_while(|(g, w)| (*g - *w).abs() < LOGPROB_TOL).count());
    }
    println!("score {{ids}} against the reference on {L1}: FP32 worst logprob error base {w_base:.2e}, adapter {w_lora:.2e} (bound {LOGPROB_TOL:.0e}); N64-QAT strict prefix base {} / adapter {} of 39", lead[0], lead[1]);

    // a quantized payload moves the numbers away from the FP32 adapter's and is labelled
    let int8 = score_ids(&ctx, &tokens, "fp32", Some(&fx(&format!("{L1}.int8.lnlr"))));
    assert_eq!(int8["adapter"]["reference_checked"], false);
    assert!(int8["adapter"]["reference_note"].as_str().unwrap().contains("INT8"));
    let d = worst(&scored(&int8), &want_lora);
    assert!(d > 0.0 && worst(&scored(&int8), &want_base) > d, "INT8 sits nearer the FP32 adapter than the base model (off by {d:.3e})");

    // `ids` is one of three inputs, fed as given
    assert!(ops::is_bad_args(&err(&ctx, "score", json!({"model": DENSE, "ids": tokens, "text": "x"}))));
    assert!(ops::is_bad_args(&err(&ctx, "score", json!({"model": DENSE}))));
    assert!(ops::is_bad_args(&err(&ctx, "score", json!({"model": DENSE, "ids": [1, 100000]}))));
    assert!(ops::is_bad_args(&err(&ctx, "score", json!({"model": DENSE, "ids": [1]}))));
}

#[test]
fn sides_take_their_own_adapter_and_every_adapted_side_is_labelled() {
    let ctx = ctx();
    let path = fx(&format!("{L1}.fp32.lnlr"));
    let int8 = fx(&format!("{L1}.int8.lnlr"));
    // one model against itself, without and with: only the adapted side says so
    let c = ok(&ctx, "compare", json!({"a": {"model": DENSE}, "b": {"model": DENSE, "adapter": path}, "prompt": "The Wired is", "max_tokens": 12, "seed": 2, "temperature": 0}));
    assert!(c["a"].get("adapter").is_none());
    assert_eq!(c["b"]["adapter"]["name"], L1);
    assert_ne!(c["a"]["tokens"][0]["logprob"], c["b"]["tokens"][0]["logprob"]);
    // the call's adapter is every side's unless a side says otherwise
    let c = ok(&ctx, "compare", json!({"sides": [{"model": DENSE}, {"model": DENSE, "adapter": null}, {"model": DENSE, "adapter": int8}, {"model": DENSE, "adapter_scale": 0.5}], "prompt": "The Wired is", "max_tokens": 8, "seed": 2, "adapter": path, "adapter_scale": 1}));
    let sides = c["sides"].as_array().unwrap();
    assert_eq!((sides[0]["adapter"]["weight_fmt"].as_str(), sides[0]["adapter"]["reference_checked"].as_bool()), (Some("fp32"), Some(true)));
    assert!(sides[1].get("adapter").is_none(), "null opts a side out");
    assert_eq!((sides[2]["adapter"]["weight_fmt"].as_str(), sides[2]["adapter"]["reference_checked"].as_bool()), (Some("int8"), Some(false)));
    assert_eq!((sides[3]["adapter"]["scale"].as_f64(), sides[3]["adapter"]["reference_checked"].as_bool()), (Some(0.5), Some(false)));
    // the sides of `compare` are the single runs: same seed, same numbers
    let alone = ok(&ctx, "generate", json!({"model": DENSE, "prompt": "The Wired is", "max_tokens": 8, "seed": 2, "adapter": int8, "per_token": true}));
    assert_eq!(sides[2]["tokens"], alone["tokens"]);
    let plain = ok(&ctx, "generate", json!({"model": DENSE, "prompt": "The Wired is", "max_tokens": 8, "seed": 2, "per_token": true}));
    assert_eq!(sides[1]["tokens"], plain["tokens"], "a base side beside adapted ones is the base run");

    // the multi-model forms of generate and score
    let g = ok(&ctx, "generate", json!({"models": [{"model": DENSE}, {"model": DENSE, "adapter": null}, {"model": "tiny-moe", "adapter": null}, {"model": DENSE, "adapter": int8, "adapter_scale": 2}], "prompt": "The Wired is", "max_tokens": 6, "seed": 5, "adapter": path, "adapter_scale": 0.5}));
    let r = g["results"].as_array().unwrap();
    assert_eq!(r[0]["adapter"]["scale"], 0.5);
    assert!(r[1].get("adapter").is_none() && r[2].get("adapter").is_none());
    assert_eq!((r[3]["adapter"]["weight_fmt"].as_str(), r[3]["adapter"]["scale"].as_f64()), (Some("int8"), Some(2.0)));
    let s = ok(&ctx, "score", json!({"models": [{"model": DENSE, "adapter": null}, {"model": DENSE}], "text": "The Wired is a network.", "adapter": path}));
    let r = s["results"].as_array().unwrap();
    assert!(r[0].get("adapter").is_none());
    assert_eq!(r[1]["adapter"]["reference_checked"], true);
    assert_ne!(r[0]["ce"], r[1]["ce"]);
}

// ---- chat -------------------------------------------------------------------------------------

#[test]
fn a_chat_session_runs_under_its_adapter_and_says_so_on_every_generated_turn() {
    let ctx = ctx();
    let path = fx(&format!("{L1}.fp32.lnlr"));
    let int8 = fx(&format!("{L1}.int8.lnlr"));
    let before = books(&ctx);
    let open = |extra: Value| {
        let mut a = json!({"model": DENSE, "config": {"reply_cap": 12, "kv_mode": "prefix"}, "seed": 3, "temperature": 0});
        for (k, v) in extra.as_object().unwrap() {
            a[k] = v.clone();
        }
        ok(&ctx, "chat_open", a)
    };
    let o = open(json!({"adapter": path}));
    let sid = o["session_id"].as_str().unwrap().to_string();
    assert_eq!((o["adapter"]["name"].as_str(), o["adapter"]["scale"].as_f64(), o["adapter"]["reference_checked"].as_bool()), (Some(L1), Some(1.0), Some(true)));
    let plain = open(json!({}));
    assert!(plain.get("adapter").is_none());
    let pid = plain["session_id"].as_str().unwrap().to_string();

    // a generated turn carries the adapter; the same turn on the base model is another one
    let send = |id: &str, user: &str| ok(&ctx, "chat_send", json!({"session_id": id, "user": user}));
    let t = send(&sid, "tell me about the wired");
    assert!(t["stats"]["generated"].as_u64().unwrap() > 0);
    assert_eq!((t["adapter"]["name"].as_str(), t["adapter"]["reference_checked"].as_bool()), (Some(L1), Some(true)));
    assert!(t["events"].as_array().unwrap().iter().any(|e| e.as_str().unwrap().contains("adapter: tiny__tiny-l1 (fp32, scale 1")), "{}", t["events"]);
    let tp = send(&pid, "tell me about the wired");
    assert!(tp.get("adapter").is_none());
    assert_ne!(t["stats"]["mean_logprob"], tp["stats"]["mean_logprob"], "the adapter changed nothing");
    // a scripted turn generates nothing, so no adapter acted on it
    let scripted = ok(&ctx, "chat_send", json!({"session_id": sid, "user": "hello", "scripted_reply": "<mood:smile>hi."}));
    assert!(scripted.get("adapter").is_none());

    // the session holds the adapter: it is in use, and unload leaves it
    let st = ok(&ctx, "chat_state", json!({"session_id": sid, "include": ["transcript"]}));
    assert_eq!(st["adapter"]["path"], canon(&path));
    assert_eq!(st["transcript"][0]["adapter"]["name"], L1);
    assert!(st["transcript"][1].get("adapter").is_none());
    assert!(ok(&ctx, "chat_state", json!({"session_id": pid}))["adapter"].is_null());
    assert!(ok(&ctx, "adapters", json!({}))["adapters"][0]["users"].as_u64().unwrap() > 0);
    let u = ok(&ctx, "adapter_unload", json!({"all": true}));
    assert_eq!(u["unloaded"].as_array().unwrap().len(), 0);
    assert_eq!(u["in_use"][0]["path"], canon(&path));
    assert!(u["in_use"][0]["users"].as_u64().unwrap() > 0);
    assert_eq!(adapter_rows(&ctx).len(), 1);

    // prefix reuse holds while nothing changes ...
    let t2 = send(&sid, "and the navi?");
    assert!(t2["stats"]["reused"].as_u64().unwrap() > 0, "{}", t2["stats"]);
    // ... and a change of intensity empties the KV cache: nothing computed at the old one is reused
    let e = ok(&ctx, "chat_edit", json!({"session_id": sid, "op": "set_adapter", "args": {"adapter_scale": 0.5}}));
    assert_eq!((e["adapter"]["name"].as_str(), e["adapter"]["scale"].as_f64(), e["adapter"]["reference_checked"].as_bool()), (Some(L1), Some(0.5), Some(false)));
    let t3 = send(&sid, "who are you?");
    assert_eq!(t3["stats"]["reused"], 0, "{}", t3["stats"]);
    assert_eq!((t3["adapter"]["scale"].as_f64(), t3["adapter"]["reference_checked"].as_bool()), (Some(0.5), Some(false)));
    assert_eq!(t3["adapter"]["reference_note"], lora_ops::REF_SCALED);
    // so does a change of adapter; regenerate runs under the one now in force
    let e = ok(&ctx, "chat_edit", json!({"session_id": sid, "op": "set_adapter", "args": {"adapter": int8}}));
    assert_eq!((e["adapter"]["weight_fmt"].as_str(), e["adapter"]["scale"].as_f64()), (Some("int8"), Some(1.0)));
    let r = ok(&ctx, "chat_edit", json!({"session_id": sid, "op": "regenerate"}));
    assert_eq!(r["turn"]["stats"]["reused"], 0);
    assert_eq!((r["turn"]["adapter"]["weight_fmt"].as_str(), r["turn"]["adapter"]["reference_checked"].as_bool()), (Some("int8"), Some(false)));
    let t4 = send(&sid, "are you there?");
    assert!(t4["stats"]["reused"].as_u64().unwrap() > 0);
    assert_eq!(ok(&ctx, "adapters", json!({}))["count"], 2);

    // chat_save: the file format has no adapter field, and the result says what was left out
    let dir = tmp("chat");
    let file = dir.join("session.json");
    let saved = ok(&ctx, "chat_save", json!({"session_id": sid, "path": file.to_str().unwrap()}));
    assert_eq!(saved["adapter_saved"], false);
    assert_eq!(saved["adapter_left_out"]["session_adapter"]["weight_fmt"], "int8");
    assert_eq!(saved["adapter_left_out"]["turns_generated_under_an_adapter"], 4);
    assert!(saved["adapter_left_out"]["note"].as_str().unwrap().contains("no adapter field"));
    let raw: Value = serde_json::from_str(&std::fs::read_to_string(&file).unwrap()).unwrap();
    let mut keys: Vec<&str> = raw.as_object().unwrap().keys().map(String::as_str).collect();
    keys.sort();
    assert_eq!(keys, ["config", "log", "memory", "mood", "note", "saved_utc", "schema", "specials_emitted", "tool", "turns"], "the session-file layout is unchanged");
    assert_eq!(raw["schema"], "lain-eval/chat-session/v1");
    for t in raw["turns"].as_array().unwrap() {
        assert!(t.get("adapter").is_none() && t["capture"].get("adapter").is_none() && t["capture"]["run"].get("adapter").is_none());
    }
    assert!(raw["log"].as_array().unwrap().iter().any(|l| l.as_str().unwrap().contains("adapter: tiny__tiny-l1")), "the log line is the trace a file keeps");
    // a session without an adapter saves as before, with nothing to say about one
    let plain_saved = ok(&ctx, "chat_save", json!({"session_id": pid, "path": dir.join("plain.json").to_str().unwrap()}));
    assert!(plain_saved.get("adapter_saved").is_none() && plain_saved.get("adapter_left_out").is_none());
    // chat_load reopens on the base model
    let loaded = ok(&ctx, "chat_load", json!({"path": file.to_str().unwrap(), "model": DENSE, "seed": 3}));
    let lid = loaded["session_id"].as_str().unwrap().to_string();
    assert!(ok(&ctx, "chat_state", json!({"session_id": lid}))["adapter"].is_null());
    assert!(send(&lid, "still there?").get("adapter").is_none());

    // back to the base model, then everything closed: the adapters are free and the books return
    let e = ok(&ctx, "chat_edit", json!({"session_id": sid, "op": "set_adapter", "args": {"adapter": null}}));
    assert!(e["adapter"].is_null());
    let t5 = send(&sid, "one more");
    assert!(t5.get("adapter").is_none());
    assert_eq!(t5["stats"]["reused"], 0, "the cache computed under the adapter is not reused by the base model");
    for a in [json!({}), json!({"adapter_scale": 0.5}), json!({"adapter": null, "adapter_scale": 0.5}), json!({"adapter": 3})] {
        let e = err(&ctx, "chat_edit", json!({"session_id": sid, "op": "set_adapter", "args": a}));
        assert!(ops::is_bad_args(&e), "{a}: {e:#}");
    }
    for id in [&sid, &pid, &lid] {
        ok(&ctx, "chat_close", json!({"session_id": id}));
    }
    let u = ok(&ctx, "adapter_unload", json!({"all": true}));
    assert_eq!((u["unloaded"].as_array().unwrap().len(), u["in_use"].as_array().unwrap().len()), (2, 0));
    ok(&ctx, "model_unload", json!({"all": true}));
    let after = books(&ctx);
    assert_eq!(after["reservations"], before["reservations"]);
    assert_eq!(after["by_kind"], before["by_kind"]);
    let _ = std::fs::remove_dir_all(&dir);
}

/// The library seam under the chat ops: the token record of the KV session must go when
/// the session is reset for another adapter, or the next turn would take a common prefix
/// against positions that are no longer there.
#[test]
fn the_kv_session_never_reuses_positions_computed_under_another_adapter_or_intensity() {
    let model = Arc::new(Model::load(&root().join("models").join(DENSE)).unwrap());
    let adapter = Arc::new(Adapter::load(Path::new(&fx(&format!("{L1}.adapter.safetensors")))).unwrap());
    let other = Arc::new(Adapter::load(Path::new(&fx(&format!("{L1}.int8.lnlr")))).unwrap());
    let p = RunParams { quant: QuantMode::N64, top_k: None, kv_mode: KvMode::Prefix, ctx_cap: model.cfg.seq_len, max_new: 6, stop: Vec::new(), sample: SampleParams { temperature: 0.7, top_p: 0.9 }, seed: 9 };
    let first: Vec<u32> = (40..70).collect();
    let mut second = first.clone();
    second.extend(70..80u32);
    // (positions reused, the tokens generated with their logprob bits)
    let turn = |kv: &mut Option<chat::KvState>, prompt: &[u32], ad: Option<(&Arc<Adapter>, f32)>| {
        let (mut reused, mut out) = (usize::MAX, Vec::new());
        chat::run_turn_adapted(kv, &model, &p, ad, prompt, &AtomicBool::new(false), |ev| match ev {
            ChatEvent::Primed { reused: r, .. } => reused = r,
            ChatEvent::Token { stat, .. } => out.push((stat.id, stat.logprob.to_bits())),
            _ => {}
        })
        .unwrap();
        (reused, out)
    };
    let fresh = |prompt: &[u32], ad: Option<(&Arc<Adapter>, f32)>| turn(&mut None, prompt, ad).1;
    let cases: [(Option<(&Arc<Adapter>, f32)>, Option<(&Arc<Adapter>, f32)>, bool); 7] = [
        (None, None, true),
        (Some((&adapter, 1.0)), Some((&adapter, 1.0)), true),
        (None, Some((&adapter, 1.0)), false),
        (Some((&adapter, 1.0)), None, false),
        (Some((&adapter, 1.0)), Some((&other, 1.0)), false),
        (Some((&adapter, 1.0)), Some((&adapter, 0.5)), false),
        // 7 clamps to 2: the same intensity as 2, so the cache stays
        (Some((&adapter, 2.0)), Some((&adapter, 7.0)), true),
    ];
    for (i, (a, b, reuse)) in cases.into_iter().enumerate() {
        let mut kv = None;
        turn(&mut kv, &first, a);
        let (reused, got) = turn(&mut kv, &second, b);
        assert_eq!(reused > 0, reuse, "case {i}: reused {reused}");
        // either way the turn is the one a fresh session gives
        assert_eq!(got, fresh(&second, b), "case {i}: the turn depends on what ran before it");
        let st = kv.as_ref().unwrap();
        assert_eq!(st.session.pos(), st.tokens.len(), "case {i}");
        assert_eq!(st.session.adapter().is_some(), b.is_some(), "case {i}");
    }
    assert_ne!(fresh(&second, None), fresh(&second, Some((&adapter, 1.0))));
    // `run_turn` is the base model, as before
    let mut kv = None;
    let mut base = Vec::new();
    chat::run_turn(&mut kv, &model, &p, &second, &AtomicBool::new(false), |ev| {
        if let ChatEvent::Token { stat, .. } = ev {
            base.push((stat.id, stat.logprob.to_bits()));
        }
    });
    assert_eq!(base, fresh(&second, None));
    // an adapter that does not fit is refused before the session is touched
    let wrong = Arc::new(Adapter::load(Path::new(&fx("real__A10-R2C-k4-MoE.adapter.safetensors"))).unwrap());
    let mut events = 0;
    let e = chat::run_turn_adapted(&mut kv, &model, &p, Some((&wrong, 1.0)), &second, &AtomicBool::new(false), |_| events += 1).unwrap_err();
    assert!(e.contains("the model has"), "{e}");
    assert_eq!(events, 0);
    assert_eq!(kv.as_ref().unwrap().session.pos(), kv.as_ref().unwrap().tokens.len());
}

// ---- routing ----------------------------------------------------------------------------------

#[test]
fn adapter_route_scores_as_the_cartridge_does() {
    let ctx = ctx();
    let l1 = fx(&format!("{L1}.fp32.lnlr"));
    let smoke = fx("tiny__tiny-smoke.fp32.lnlr");
    // nothing loaded: the base model
    let r = ok(&ctx, "adapter_route", json!({"prompt": "tell me about the Wired and my navi"}));
    assert_eq!((r["banks"].as_array().unwrap().len(), r["routed"].is_null(), r["base_model"].as_bool(), r["source"].as_str()), (0, true, Some(true), Some("loaded")));
    ok(&ctx, "adapter_load", json!({"path": l1}));
    ok(&ctx, "adapter_load", json!({"path": smoke}));
    // the three turns the cartridge's own lain_lora_score was run on (tools/lora_harness.c),
    // with its answers as recorded beside the image
    let recorded = std::fs::read_to_string(format!("{l1}.delta.txt")).unwrap();
    let want: Vec<i64> = recorded.lines().find_map(|l| l.strip_prefix("score ")).unwrap().split(' ').map(|v| v.parse().unwrap()).collect();
    let turns = [("tell me about the Wired and my navi", 0, 50), ("heartwired", 500, 0), ("", -100, 40)];
    for ((prompt, affinity, wired), want) in turns.into_iter().zip(&want) {
        let r = ok(&ctx, "adapter_route", json!({"prompt": prompt, "affinity": affinity, "wired_sync": wired}));
        assert_eq!(r["banks"][0]["score"], *want, "{prompt:?}");
        // both banks have the same routing header: the lowest slot wins the tie
        assert_eq!(r["banks"][1]["score"], *want);
        if *want > 0 {
            assert_eq!(r["routed"], json!({"name": L1, "path": canon(&l1), "index": 0, "score": want}));
            assert_eq!(r["base_model"], false);
        } else {
            assert!(r["routed"].is_null() && r["base_model"] == true);
        }
    }
    let r = ok(&ctx, "adapter_route", json!({"prompt": "tell me about the Wired and my navi", "affinity": 0, "wired_sync": 50}));
    assert_eq!(r["banks"][0], json!({"name": L1, "path": canon(&l1), "index": 0, "eligible": true, "score": 31, "keyword_hits": ["wired", "navi"], "bond_gate": true, "wired_gate": true, "aff_min": -100, "aff_max": 100, "wired_min": 40}));
    // with a model, a bank that does not fit it is skipped, as lain_lora_bank_compatible
    let r = ok(&ctx, "adapter_route", json!({"prompt": "the wired", "wired_sync": 50, "model": "tiny-moe"}));
    assert_eq!((r["banks"][0]["eligible"].as_bool(), r["banks"][0]["score"].as_i64()), (Some(false), Some(21)));
    let fits_moe = Adapter::load(Path::new(&smoke)).unwrap().compatible(&Model::load(&root().join("models/tiny-moe")).unwrap().cfg).is_ok();
    assert_eq!(r["banks"][1]["eligible"], fits_moe);
    assert_eq!(r["routed"].is_null(), !fits_moe);
    // the bond state of a chat session, unless given
    let sid = ok(&ctx, "chat_open", json!({"model": DENSE, "config": {"reply_cap": 8}}))["session_id"].as_str().unwrap().to_string();
    ok(&ctx, "chat_edit", json!({"session_id": sid, "op": "set_rel", "args": {"affinity": 30, "wired_sync": 45}}));
    let r = ok(&ctx, "adapter_route", json!({"prompt": "nothing here", "session_id": sid}));
    assert_eq!((r["affinity"].as_i64(), r["wired_sync"].as_i64(), r["routed"]["score"].as_i64()), (Some(30), Some(45), Some(11)));
    let r = ok(&ctx, "adapter_route", json!({"prompt": "nothing here", "session_id": sid, "wired_sync": 10}));
    assert_eq!((r["wired_sync"].as_i64(), r["routed"]["score"].as_i64()), (Some(10), Some(6)));
    assert!(ok(&ctx, "chat_state", json!({"session_id": sid}))["adapter"].is_null(), "routing attaches nothing");
    ok(&ctx, "chat_close", json!({"session_id": sid}));
    // a registry file instead of the loaded adapters: the library's own answer
    let reg_path = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/corpus/registry.json");
    let reg = lora::Registry::load(&reg_path).unwrap();
    for (prompt, affinity, wired) in [("explain the wired protocol", 0, 50), ("how much ram does the n64 cpu have", 0, 0), ("hm", -100, 0), ("i love you lain", 80, 20)] {
        let r = ok(&ctx, "adapter_route", json!({"prompt": prompt, "affinity": affinity, "wired_sync": wired, "registry": reg_path.to_str().unwrap()}));
        assert_eq!(r["source"], "registry");
        assert_eq!(r["banks"].as_array().unwrap().len(), reg.banks.len());
        match reg.route(prompt, affinity, wired) {
            Some((bank, score)) => assert_eq!((r["routed"]["id"].as_str(), r["routed"]["score"].as_i64()), (Some(bank.id.as_str()), Some(score as i64)), "{prompt:?}"),
            None => assert!(r["routed"].is_null(), "{prompt:?}"),
        }
    }
    assert!(ops::is_bad_args(&err(&ctx, "adapter_route", json!({"prompt": "x", "registry": "/no/such/registry.json"}))));
    assert!(ops::is_bad_args(&err(&ctx, "adapter_route", json!({}))));
}

// ---- the registry, and the variant error text -------------------------------------------------

#[test]
fn the_adapter_ops_are_registered_with_closed_schemas() {
    for name in ["adapter_load", "adapters", "adapter_unload", "adapter_route"] {
        let op = ops::find_op(name).unwrap_or_else(|| panic!("{name} is not in ops::OPS"));
        assert_eq!(op.kind, ops::OpKind::Sync, "{name}");
        let schema = ops::op_schema(op);
        assert_eq!(schema["additionalProperties"], false);
        assert!(schema["properties"]["mem_guard"].is_object());
        assert!(tachibana::mcp::tools().iter().any(|t| t["name"] == name), "{name} is not in tools/list");
    }
    for (name, props) in [("generate", vec!["adapter", "adapter_scale"]), ("score", vec!["adapter", "adapter_scale", "ids"]), ("compare", vec!["adapter", "adapter_scale"]), ("chat_open", vec!["adapter", "adapter_scale"])] {
        let schema = ops::op_schema(ops::find_op(name).unwrap());
        for p in props {
            assert!(schema["properties"][p]["description"].is_string(), "{name}.{p}");
        }
    }
    let edit = ops::op_schema(ops::find_op("chat_edit").unwrap());
    assert!(edit["properties"]["op"]["enum"].as_array().unwrap().contains(&json!("set_adapter")));
    assert_eq!(edit["properties"]["args"]["properties"]["adapter"]["type"], json!(["string", "null"]));
    let side = &ops::op_schema(ops::find_op("compare").unwrap())["properties"]["sides"]["items"]["properties"];
    assert_eq!(side["adapter"]["type"], json!(["string", "null"]));
    assert!(side["adapter_scale"]["maximum"] == 2);
}

#[test]
fn a_variant_parse_error_lists_every_spelling_the_parser_accepts() {
    // the ops parser: any letter case, four spellings
    for spelling in ops::QUANT_SPELLINGS {
        for s in [spelling.to_string(), spelling.to_uppercase()] {
            let want = if spelling == "fp32" { QuantMode::FP32 } else { QuantMode::N64 };
            assert_eq!(ops::parse_quant(Some(&s)).unwrap(), want, "{s}");
        }
    }
    assert_eq!(ops::parse_quant(None).unwrap(), QuantMode::N64);
    for bad in ["int8", "n64qat", "qat_sim", ""] {
        let e = ops::parse_quant(Some(bad)).unwrap_err();
        assert!(ops::is_bad_args(&e));
        let text = format!("{e:#}");
        for spelling in ops::QUANT_SPELLINGS {
            assert!(text.contains(&format!("{spelling:?}")), "{text} does not name {spelling}");
        }
        assert!(text.contains("any letter case") && text.contains(&format!("{bad:?}")), "{text}");
    }
    // through an op, as a caller meets it
    let ctx = ctx();
    let text = format!("{:#}", err(&ctx, "generate", json!({"model": DENSE, "prompt": "x", "variant": {"quant": "q8"}})));
    assert!(text.contains("\"n64-qat\"") && text.contains("\"qat\"") && text.contains("\"fp32\"") && text.contains("\"q8\""), "{text}");

    // the session-file parser: exact case, three spellings, and it still does not take `qat`
    use tachibana::chat::session::VariantSpec;
    let v = |q: &str| VariantSpec { quant: q.into(), top_k: None }.quant_mode();
    assert_eq!((v("n64"), v("n64-qat"), v("fp32")), (Ok(QuantMode::N64), Ok(QuantMode::N64), Ok(QuantMode::FP32)));
    for bad in ["qat", "N64", "FP32", "int8"] {
        let text = v(bad).unwrap_err();
        for spelling in ["\"n64\"", "\"n64-qat\"", "\"fp32\""] {
            assert!(text.contains(spelling), "{text} does not name {spelling}");
        }
        assert!(text.contains("exact case") && text.contains(&format!("{bad:?}")), "{text}");
    }
}

// ---- flag records: the adapter beside the model -------------------------------------------------

/// Every key named `adapter`, `*_adapter` or `*_adapters` anywhere in a value.
fn adapter_keys(v: &Value) -> usize {
    match v {
        Value::Object(o) => o.iter().map(|(k, x)| usize::from(k == "adapter" || k.ends_with("_adapter") || k.ends_with("_adapters")) + adapter_keys(x)).sum(),
        Value::Array(a) => a.iter().map(adapter_keys).sum(),
        _ => 0,
    }
}

fn file_sha(path: &str) -> String {
    tachibana::flag::sha256_file(Path::new(path)).unwrap()
}

/// What a flag record must say of an adapter file run at `scale`.
fn want_ref(path: &str, source: &str, fmt: &str, scale: f64, checked: bool) -> Value {
    json!({"name": L1, "sha256": file_sha(path), "source": source, "weight_fmt": fmt, "scale": scale, "reference_checked": checked})
}

fn jsonl(path: &Path) -> Vec<Value> {
    std::fs::read_to_string(path).unwrap().lines().filter(|l| !l.trim().is_empty()).map(|l| serde_json::from_str(l).unwrap()).collect()
}

#[test]
fn generate_with_record_under_an_adapter_records_the_adapter_beside_the_model() {
    let ctx = ctx();
    let (fp32, int8, dict) = (fx(&format!("{L1}.fp32.lnlr")), fx(&format!("{L1}.int8.lnlr")), fx(&format!("{L1}.adapter.safetensors")));
    let dir = tmp("flag-gen");
    let ledger = dir.join("ledger");
    let l = ledger.to_str().unwrap();
    let gen = |extra: Value| {
        let mut a = json!({"model": DENSE, "prompt": "what is the wired?", "chat": true, "max_tokens": 8, "seed": 5, "record": true});
        for (k, v) in extra.as_object().unwrap() {
            a[k] = v.clone();
        }
        ok(&ctx, "generate", a)
    };
    // the base model: no adapter anywhere, and the record has the keys it always had
    let base = gen(json!({}));
    assert_eq!(adapter_keys(&base["record"]), 0);
    let mut keys: Vec<&str> = base["record"].as_object().unwrap().keys().map(String::as_str).collect();
    keys.sort();
    assert_eq!(keys, ["max_new", "model", "output", "prompt", "prompt_ids", "quant", "seed", "stop", "temperature", "tok_per_s", "tokens", "top_p"]);
    // name, file hash, source, payload format, intensity, and whether the reference checked it
    let a = gen(json!({"adapter": fp32}));
    assert_eq!(a["record"]["adapter"], want_ref(&fp32, "lnlr", "fp32", 1.0, true));
    assert_eq!(a["record"]["model"], base["record"]["model"], "the model is still the base model, hashes and all");
    assert_ne!(a["record"]["output"], base["record"]["output"]);
    let b = gen(json!({"adapter": int8, "adapter_scale": 0.5}));
    assert_eq!(b["record"]["adapter"], want_ref(&int8, "lnlr", "int8", 0.5, false));
    let c = gen(json!({"adapter": dict}));
    assert_eq!(c["record"]["adapter"], want_ref(&dict, "safetensors", "fp32", 1.0, true));
    let d = gen(json!({"adapter": fp32, "adapter_scale": 2}));
    assert_eq!(d["record"]["adapter"], want_ref(&fp32, "lnlr", "fp32", 2.0, false));
    assert_ne!(a["record"]["adapter"]["sha256"], b["record"]["adapter"]["sha256"]);
    // what the record says is what the result says
    for g in [&a, &b, &c, &d] {
        for k in ["name", "sha256", "source", "weight_fmt", "scale", "reference_checked"] {
            assert_eq!(g["record"]["adapter"][k], g["adapter"][k], "{k}");
        }
        assert!(g["record"]["adapter"].get("path").is_none(), "no machine path in a record");
    }

    // flagged, the record keeps it: on the generation and beside the flag's model
    let r = ok(&ctx, "flag_generation", json!({"generation": b["record"], "label": "bad", "ledger": l}));
    assert_eq!(r["report"]["flag"]["adapter"], L1);
    let id = r["report"]["flag"]["id"].as_str().unwrap().to_string();
    let rec = ok(&ctx, "flags_get", json!({"ledger": l, "id": id}))["report"].clone();
    assert_eq!(rec["generation"]["adapter"], b["record"]["adapter"]);
    assert_eq!(rec["adapter"], b["record"]["adapter"]);
    assert_eq!(rec["model"]["id"], DENSE);
    let r = ok(&ctx, "flag_generation", json!({"generation": base["record"], "label": "good", "ledger": l}));
    assert!(r["report"]["flag"].get("adapter").is_none());
    let rec = ok(&ctx, "flags_get", json!({"ledger": l, "id": r["report"]["flag"]["id"]}))["report"].clone();
    assert_eq!(adapter_keys(&rec), 0);

    // sides: each record carries its own side's adapter, and an arena pick keeps every slot's
    let g = ok(&ctx, "generate", json!({"models": [{"model": DENSE}, {"model": DENSE, "adapter": null}, {"model": DENSE, "adapter": int8}], "prompt": "who is lain?", "chat": true, "max_tokens": 8, "seed": 7, "record": true, "adapter": fp32}));
    let slots: Vec<Value> = g["results"].as_array().unwrap().iter().map(|r| r["record"].clone()).collect();
    assert_eq!(slots[0]["adapter"], want_ref(&fp32, "lnlr", "fp32", 1.0, true));
    assert_eq!(adapter_keys(&slots[1]), 0);
    assert_eq!(slots[2]["adapter"], want_ref(&int8, "lnlr", "int8", 1.0, false));
    let r = ok(&ctx, "flag_arena", json!({"slots": slots, "winner": 2, "ledger": l}));
    let rec = ok(&ctx, "flags_get", json!({"ledger": l, "id": r["report"]["flag"]["id"]}))["report"].clone();
    assert_eq!(rec["adapter"], slots[2]["adapter"], "the flag's adapter is the winner's");
    assert_eq!((rec["arena"]["slots"][0]["adapter"]["weight_fmt"].as_str(), rec["arena"]["slots"][1].get("adapter"), rec["arena"]["slots"][2]["adapter"]["weight_fmt"].as_str()), (Some("fp32"), None, Some("int8")));

    // the export: each side of a pair, and the rejected reply, keep their own
    let out = dir.join("export");
    let e = ok(&ctx, "flags_export", json!({"ledger": l, "out_dir": out.to_str().unwrap()}))["report"].clone();
    let pairs = jsonl(&out.join("pairs.simpo.jsonl"));
    let arena: Vec<&Value> = pairs.iter().filter(|p| p["source"] == "arena").collect();
    assert_eq!(arena.len(), 2);
    for p in &arena {
        assert_eq!(p["chosen_adapter"], slots[2]["adapter"]);
        assert_eq!((p["chosen_policy"].as_str(), p["rejected_policy"].as_str()), (Some(DENSE), Some(DENSE)), "the policy alone does not tell the sides apart");
    }
    assert!(arena.iter().any(|p| p["rejected_adapter"] == slots[0]["adapter"]) && arena.iter().any(|p| p.get("rejected_adapter").is_none()));
    // the base generation flagged good against the adapted one flagged bad, on one prompt
    let regen: Vec<&Value> = pairs.iter().filter(|p| p["source"] == "regenerate").collect();
    assert_eq!(regen.len(), 1);
    assert!(regen[0].get("chosen_adapter").is_none());
    assert_eq!(regen[0]["rejected_adapter"], b["record"]["adapter"]);
    let rejected = jsonl(&out.join("rejected.jsonl"));
    assert_eq!(rejected.len(), 1);
    assert_eq!((rejected[0]["policy"].as_str(), &rejected[0]["adapter"]), (Some(DENSE), &b["record"]["adapter"]));
    let weighted = jsonl(&out.join("weighted.sft.jsonl"));
    assert_eq!(weighted.len(), 1);
    assert_eq!(adapter_keys(&weighted[0]), 0, "the good row is the base model's");
    assert_eq!(e["adapter_rows"], json!({"pairs": 3, "rejected": 1}));
    // every row still has the keys its loader reads, as strings
    for p in &pairs {
        assert!(p["prompt"].is_string() && p["chosen"].is_string() && p["rejected"].is_string());
    }
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn chat_flag_records_the_adapter_of_every_turn_it_captures() {
    let ctx = ctx();
    let (fp32, int8) = (fx(&format!("{L1}.fp32.lnlr")), fx(&format!("{L1}.int8.lnlr")));
    let dir = tmp("flag-chat");
    let ledger = dir.join("ledger");
    let l = ledger.to_str().unwrap();
    // short turns and no card: the tiny model's 128-token context then holds the last two
    // turns (a reply may take 32 tokens), which run under different adapters
    let config = json!({"reply_cap": 6, "kv_mode": "prefix", "card": "off", "heuristics": false, "auto_episode": false});
    let sid = ok(&ctx, "chat_open", json!({"model": DENSE, "config": config, "seed": 3, "adapter": fp32}))["session_id"].as_str().unwrap().to_string();
    let send = |user: &str| ok(&ctx, "chat_send", json!({"session_id": sid, "user": user}));
    let set = |a: Value| ok(&ctx, "chat_edit", json!({"session_id": sid, "op": "set_adapter", "args": a}));
    let flag = |extra: Value| {
        let mut a = json!({"session_id": sid, "ledger": l});
        for (k, v) in extra.as_object().unwrap() {
            a[k] = v.clone();
        }
        let r = ok(&ctx, "chat_flag", a);
        let rec = ok(&ctx, "flags_get", json!({"ledger": l, "id": r["report"]["flag"]["id"]}))["report"].clone();
        (r["report"]["flag"].clone(), rec)
    };
    // turn 0 under the FP32 image, 1 scripted, 2 on the base model, 3 under the INT8 image,
    // 4 under the FP32 image at half intensity
    send("wired?");
    ok(&ctx, "chat_send", json!({"session_id": sid, "user": "hi", "scripted_reply": "<mood:smile>hi."}));
    set(json!({"adapter": null}));
    send("navi?");
    set(json!({"adapter": int8}));
    send("who?");
    set(json!({"adapter": fp32, "adapter_scale": 0.5}));
    send("there?");
    let want: [Option<Value>; 5] = [Some(want_ref(&fp32, "lnlr", "fp32", 1.0, true)), None, None, Some(want_ref(&int8, "lnlr", "int8", 1.0, false)), Some(want_ref(&fp32, "lnlr", "fp32", 0.5, false))];
    let check = |rec: &Value, what: &str| {
        for t in rec["turns"].as_array().unwrap() {
            let i = t["index"].as_u64().unwrap() as usize;
            match &want[i] {
                Some(a) => assert_eq!(&t["adapter"], a, "{what}: turn {i}"),
                None => assert!(t.get("adapter").is_none(), "{what}: turn {i} ran under no adapter"),
            }
            if t["scripted"] == false {
                assert_eq!(t["run"]["model_id"], DENSE, "{what}: the model stays the base model");
            }
            // the adapters of the earlier replies its prompt held (no turn here was refused,
            // so those are the `turns_in_context` turns before it), each named once
            let held = t["turns_in_context"].as_u64().unwrap() as usize;
            let mut history: Vec<Value> = Vec::new();
            for a in want[i - held..i].iter().flatten() {
                if !history.contains(a) {
                    history.push(a.clone());
                }
            }
            assert_eq!(t.get("history_adapters").cloned().unwrap_or(json!([])), json!(history), "{what}: the history of turn {i} ({held} turns)");
        }
        let target = &rec["turns"][rec["target"].as_u64().unwrap() as usize];
        assert_eq!(rec.get("adapter"), target.get("adapter"), "{what}: the flag's adapter is its target's");
    };

    // the last reply
    let (sum, rec) = flag(json!({"scope": "reply", "label": "good", "rating": 4}));
    assert_eq!((rec["turns"].as_array().unwrap().len(), rec["turns"][0]["index"].as_u64()), (1, Some(4)));
    check(&rec, "reply");
    assert_eq!(sum["adapter"], L1);
    // a turn by index: the INT8 one, with a correction; the base one; the first
    let (_, rec) = flag(json!({"scope": "reply", "turn": 3, "label": "bad", "corrected_reply": "<mood:idle>a terminal."}));
    check(&rec, "reply 3");
    assert_eq!(rec["adapter"]["weight_fmt"], "int8");
    let (sum, rec) = flag(json!({"scope": "reply", "turn": 2, "label": "good"}));
    check(&rec, "reply 2");
    assert!(sum.get("adapter").is_none());
    assert!(rec.get("adapter").is_none() && rec["turns"][0].get("adapter").is_none(), "a base-model turn is not given an adapter");
    let (_, rec) = flag(json!({"scope": "reply", "turn": 0, "label": "bad", "tags": ["off_voice"]}));
    check(&rec, "reply 0");
    // the context window: each turn its own
    let (_, rec) = flag(json!({"scope": "window", "label": "good"}));
    let window: Vec<u64> = rec["turns"].as_array().unwrap().iter().map(|t| t["index"].as_u64().unwrap()).collect();
    assert!(window.contains(&3) && window.contains(&4), "the window holds turns under different adapters: {window:?}");
    check(&rec, "window");
    // the whole log: two adapter files, three settings, and two turns under none
    let (sum, rec) = flag(json!({"scope": "conversation", "label": "good"}));
    assert_eq!(rec["turns"].as_array().unwrap().len(), 5);
    check(&rec, "conversation");
    assert_eq!(sum["adapter"], L1);
    assert_ne!(rec["turns"][0]["adapter"]["sha256"], rec["turns"][3]["adapter"]["sha256"]);
    assert_ne!(rec["turns"][0]["adapter"], rec["turns"][4]["adapter"], "the same file at another intensity is another setting");
    // (the session inside the record is a session file: frozen, no adapter field)
    assert_eq!(adapter_keys(&rec["session"]), 0);

    // a saved session has no adapter field, but each turn's log line names its adapter:
    // flagged from the file, the turns still say what they ran under, and that it was read back
    let file = dir.join("session.json");
    ok(&ctx, "chat_save", json!({"session_id": sid, "path": file.to_str().unwrap()}));
    let r = ok(&ctx, "chat_flag", json!({"session_file": file.to_str().unwrap(), "model": DENSE, "scope": "conversation", "label": "good", "ledger": dir.join("from-file").to_str().unwrap()}));
    let rec = ok(&ctx, "flags_get", json!({"ledger": dir.join("from-file").to_str().unwrap(), "id": r["report"]["flag"]["id"]}))["report"].clone();
    for (i, t) in rec["turns"].as_array().unwrap().iter().enumerate() {
        match &want[i] {
            Some(a) => {
                let mut from_log = a.clone();
                from_log.as_object_mut().unwrap().remove("source");
                from_log["from_log"] = json!(true);
                assert_eq!(t["adapter"], from_log, "from the file: turn {i}");
            }
            None => assert!(t.get("adapter").is_none(), "from the file: turn {i}"),
        }
    }
    assert_eq!(rec["adapter"]["from_log"], true);

    // the export keeps it in every file
    let out = dir.join("export");
    let e = ok(&ctx, "flags_export", json!({"ledger": l, "out_dir": out.to_str().unwrap()}))["report"].clone();
    let (a0, a3, a4) = (want[0].clone().unwrap(), want[3].clone().unwrap(), want[4].clone().unwrap());
    // pairs: the correction of the INT8 turn (the user's text against the adapted reply)
    let pairs = jsonl(&out.join("pairs.simpo.jsonl"));
    let fix: Vec<&Value> = pairs.iter().filter(|p| p["source"] == "correction").collect();
    assert_eq!(fix.len(), 1);
    assert_eq!((fix[0]["chosen_policy"].as_str(), fix[0].get("chosen_adapter"), &fix[0]["rejected_adapter"]), (Some("user"), None, &a3));
    // rejected: turn 0, flagged bad without a correction
    let rejected = jsonl(&out.join("rejected.jsonl"));
    assert_eq!(rejected.len(), 1);
    assert_eq!((rejected[0]["policy"].as_str(), &rejected[0]["adapter"]), (Some(DENSE), &a0));
    assert!(rejected[0]["prompt"].is_string() && rejected[0]["rejected"].is_string() && rejected[0]["critique"].is_array());
    // weighted: one row per endorsed or corrected reply; `adapter` is the reply's own
    let weighted = jsonl(&out.join("weighted.sft.jsonl"));
    let ends = |row: &Value, reply: &str| row["text"].as_str().unwrap().ends_with(&format!("<|lain|>{reply}<|end|>"));
    let raw = |i: usize| rec["turns"][i]["raw"].as_str().unwrap().to_string();
    let row = |i: usize| weighted.iter().find(|w| ends(w, &raw(i))).unwrap_or_else(|| panic!("no weighted row for turn {i}"));
    assert_eq!((&row(4)["adapter"], &row(4)["history_adapters"]), (&a4, &json!([a3])));
    // the base-model reply is the base model's; the flag was on that one reply, and the row
    // still says its prompt holds a reply generated under the FP32 image
    assert!(row(2).get("adapter").is_none());
    assert_eq!(row(2)["history_adapters"], json!([a0]));
    let corrected = weighted.iter().find(|w| w["label"] == "corrected").unwrap();
    assert!(corrected.get("adapter").is_none(), "the corrected reply is the user's");
    assert_eq!(corrected["history_adapters"], json!([a0]));
    for w in &weighted {
        assert!(w["text"].is_string() && w["weight"].is_number());
    }
    // sft: the loader trains on every reply of a row, so the row also names the adapters
    // of the earlier replies it holds
    let sft = jsonl(&out.join("sft.jsonl"));
    assert!(!sft.is_empty());
    let last = sft.iter().find(|r| r["messages"].as_array().map(|m| m.last().unwrap()["content"] == raw(4)).unwrap_or(false)).expect("a row that ends in the last reply");
    assert_eq!(last["adapter"], a4);
    let lain: Vec<&Value> = last["messages"].as_array().unwrap().iter().filter(|m| m["role"] == "lain").collect();
    assert!(lain.iter().any(|m| m["content"] == raw(3)), "the row holds the INT8 turn's reply");
    assert_eq!(last["history_adapters"], json!([a3]), "the earlier reply of the row ran under the INT8 image");
    for r in &sft {
        let keys: Vec<&str> = r.as_object().unwrap().keys().map(String::as_str).filter(|k| !["messages", "text", "flag_id", "scope", "adapter", "history_adapters"].contains(k)).collect();
        assert!(keys.is_empty(), "{keys:?}");
        // a message is {role, content} and nothing else: the provenance is beside the messages
        for m in r["messages"].as_array().into_iter().flatten() {
            assert_eq!(m.as_object().unwrap().len(), 2);
        }
    }
    assert!(e["adapter_rows"]["pairs"].as_u64().unwrap() >= 1 && e["adapter_rows"]["rejected"] == 1 && e["adapter_rows"]["weighted"].as_u64().unwrap() >= 2 && e["adapter_rows"]["sft"].as_u64().unwrap() >= 1, "{}", e["adapter_rows"]);

    ok(&ctx, "chat_close", json!({"session_id": sid}));
    let _ = std::fs::remove_dir_all(&dir);
}
