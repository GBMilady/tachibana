//! Model diff (`tachibana::modeldiff`) on the tiny fixture models, which between them cover
//! every quantizer, plus two real models when the default models root is present.
//! Everything written goes under the system temp directory. Without the models root
//! (`$LAIN_MODELS_ROOT`, else the crate's `library/`) the real-model test prints a
//! `SKIP(models-root)` line, or fails under `TACHIBANA_REQUIRE_ROOT=1`.

mod common;

use tachibana::modeldiff::{self, BehaviourSpec, DiffReport, DiffSpec};
use serde_json::Value;
use std::path::{Path, PathBuf};
use std::sync::atomic::AtomicBool;

fn tiny(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/tiny").join(name)
}

fn tiny_all() -> Vec<PathBuf> {
    let mut v: Vec<PathBuf> = std::fs::read_dir(Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/tiny")).unwrap().flatten().map(|e| e.path()).filter(|p| p.join("model.safetensors").is_file()).collect();
    v.sort();
    assert!(v.len() >= 10);
    v
}

fn tmp(name: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("lain-eval-modeldiff-{}-{name}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

fn copy_model(src: &Path, dst: &Path) {
    std::fs::create_dir_all(dst).unwrap();
    for f in ["config.json", "model.safetensors"] {
        std::fs::copy(src.join(f), dst.join(f)).unwrap();
    }
}

/// Rewrites one F32 tensor of a safetensors file in place.
fn edit_tensor(path: &Path, name: &str, f: impl Fn(usize, f32) -> f32) {
    let mut bytes = std::fs::read(path).unwrap();
    let n = u64::from_le_bytes(bytes[..8].try_into().unwrap()) as usize;
    let header: Value = serde_json::from_slice(&bytes[8..8 + n]).unwrap();
    let off = header[name]["data_offsets"].as_array().unwrap_or_else(|| panic!("no tensor {name}"));
    let (start, end) = (8 + n + off[0].as_u64().unwrap() as usize, 8 + n + off[1].as_u64().unwrap() as usize);
    for (i, c) in bytes[start..end].chunks_exact_mut(4).enumerate() {
        let v = f32::from_le_bytes(c.try_into().unwrap());
        c.copy_from_slice(&f(i, v).to_le_bytes());
    }
    std::fs::write(path, bytes).unwrap();
}

fn probe(docs: usize) -> BehaviourSpec {
    let mut b = BehaviourSpec::new(modeldiff::synthetic_probe(512, docs, 24, 7));
    b.diverge_threshold = 1e-4;
    b
}

fn run(base: &Path, others: &[&Path], behaviour: Option<BehaviourSpec>) -> DiffReport {
    let mut spec = DiffSpec::new(base.display().to_string(), others.iter().map(|p| p.display().to_string()).collect());
    spec.behaviour = behaviour;
    modeldiff::run(&spec, &AtomicBool::new(false), &mut |_| {}).unwrap().expect("not cancelled")
}

#[test]
fn a_model_against_itself_is_all_zeros_for_every_quantizer() {
    let mut quantizers = std::collections::BTreeSet::new();
    for dir in tiny_all() {
        let name = dir.file_name().unwrap().to_string_lossy().into_owned();
        let r = run(&dir, &[&dir], Some(probe(2)));
        let p = &r.pairs[0];
        assert!(p.identical, "{name}");
        assert!(p.config.is_empty() && p.meta.is_empty());
        assert!(p.structure.only_in_a.is_empty() && p.structure.only_in_b.is_empty() && p.structure.shape_changed.is_empty());
        assert_eq!(p.structure.comparable, p.tensors.len());
        assert_eq!(p.total_rel_l2, 0.0);
        for t in &p.tensors {
            assert!(t.delta.l2 == 0.0 && t.delta.rel_l2 == 0.0 && t.delta.cosine == 1.0 && t.delta.changed == 0, "{name}: {}", t.name);
            if let Some(q) = &t.n64 {
                assert_eq!(q.quant_a, q.quant_b);
                quantizers.insert(q.quant_a.clone());
                assert_eq!(q.levels_changed, Some(0), "{name}: {}", t.name);
                assert_eq!(q.scales_moved, Some(0));
                assert_eq!(q.delta.changed, 0);
                let total: f64 = q.levels_a.iter().map(|l| l.share).sum();
                assert!((total - 1.0).abs() < 1e-9, "{name}: {} level shares sum to {total}", t.name);
                let range = if q.quant_a.starts_with("Q4") {
                    -8..=7
                } else if q.quant_a.starts_with("P4") {
                    -3..=3
                } else {
                    -1..=1
                };
                assert!(q.levels_a.iter().all(|l| range.contains(&l.level)), "{name}: {} {:?}", t.name, q.levels_a);
                if q.quant_a.starts_with("P4") {
                    assert!(q.levels_a.iter().all(|l| l.level % 2 != 0 || l.share == 0.0 || l.level == 0), "{:?}", q.levels_a);
                }
            }
        }
        assert_eq!((p.quant.levels_changed, p.quant.scales_moved, p.quant.quantizer_mismatch), (0, 0, 0));
        assert!(p.quant.tensors > 0 && p.quant.weights > 0, "{name}: nothing quantized?");
        let b = p.behaviour.as_ref().unwrap_or_else(|| panic!("{name}: no behaviour: {:?}", p.notes));
        assert_eq!((b.kl_ab, b.kl_ba, b.kl_max), (0.0, 0.0, 0.0), "{name}");
        assert_eq!(b.top1_agree_pct, 100.0);
        assert_eq!((b.docs, b.positions), (2, 48));
        let res = b.residual.as_ref().unwrap();
        assert!(res.first_divergent.is_none() && res.layers.iter().all(|l| l.rel_l2 == 0.0 && l.cosine == 1.0));
        assert_eq!((res.layers[0].site.as_str(), res.layers.last().unwrap().site.as_str()), ("embed", "final_norm"));
    }
    // the fixtures exercise every weight quantizer the engine has
    for q in ["Q4-g32", "Q4-g64", "P4-g64", "T3-g64", "T3-row", "T3-col", "T3-head"] {
        assert!(quantizers.contains(q), "no tiny fixture uses {q}: {quantizers:?}");
    }
}

#[test]
fn a_perturbed_tensor_is_ranked_first_with_the_right_magnitude() {
    let d = tmp("perturb");
    let (a, b) = (tiny("tiny-l1"), d.join("b"));
    copy_model(&a, &b);
    // doubling is exact in f32, so the relative change is exactly 1 and the cosine exactly 1
    let target = "layers.1.ffn.w1.weight";
    edit_tensor(&b.join("model.safetensors"), target, |_, v| v * 2.0);
    let r = run(&a, &[&b], Some(probe(3)));
    let p = &r.pairs[0];
    assert!(!p.identical);
    assert_eq!(p.ranked[0].name, target);
    assert!((p.ranked[0].rel_l2 - 1.0).abs() < 1e-9, "rel L2 {}", p.ranked[0].rel_l2);
    assert!((p.ranked[0].cosine - 1.0).abs() < 1e-9);
    assert!(p.ranked[1].rel_l2 == 0.0, "only one tensor changed");
    for t in &p.tensors {
        assert_eq!(t.delta.changed > 0, t.name == target, "{}", t.name);
    }
    for g in &p.groups {
        assert_eq!(g.rel_l2 > 0.0, g.group == "layers.1", "{}", g.group);
    }
    // a Q4 grid is scale-invariant: every scale moved, no weight changed level
    let t = p.tensors.iter().find(|t| t.name == target).unwrap();
    let q = t.n64.as_ref().unwrap();
    assert_eq!(q.quant_a, "Q4-g64");
    assert_eq!(q.levels_changed, Some(0));
    assert_eq!(q.scales_moved, q.groups);
    assert!((q.delta.rel_l2 - 1.0).abs() < 1e-5, "N64 set rel L2 {}", q.delta.rel_l2);
    assert_eq!(q.levels_a, q.levels_b);
    // behaviour: the residual stream is identical up to layer 0 and splits at layer 1
    let bh = p.behaviour.as_ref().unwrap();
    assert!(bh.kl_ab > 0.0 && bh.kl_ba > 0.0 && bh.top1_agree_pct < 100.0);
    let res = bh.residual.as_ref().unwrap();
    assert_eq!(res.first_divergent.as_deref(), Some("resid_post.1"));
    assert!(res.layers[0].rel_l2 == 0.0 && res.layers[1].rel_l2 == 0.0 && res.layers[2].rel_l2 > 0.0, "{:?}", res.layers);
    assert_eq!(bh.kl_by_position.len(), 24);
    assert!(bh.worst_docs.len() == 3 && bh.worst_docs[0].kl_mean >= bh.worst_docs[1].kl_mean);
    let _ = std::fs::remove_dir_all(&d);
}

#[test]
fn level_changes_are_counted_on_the_quantization_grid() {
    let d = tmp("levels");
    let (a, b) = (tiny("tiny-fp16attn-global"), d.join("b"));
    copy_model(&a, &b);
    // sign flips keep every |w|, so the ternary absmean scales stay put and only signs move
    let target = "layers.0.ffn.w2.weight";
    edit_tensor(&b.join("model.safetensors"), target, |i, v| if i % 5 == 0 { -v } else { v });
    let r = run(&a, &[&b], None);
    let p = &r.pairs[0];
    let t = p.tensors.iter().find(|t| t.name == target).unwrap();
    let q = t.n64.as_ref().unwrap();
    assert_eq!(q.quant_a, "T3-g64");
    let changed = q.levels_changed.unwrap();
    let n = t.shape.iter().product::<usize>() as u64;
    assert!(changed > 0 && changed <= n / 5 + 1, "{changed} of {n}");
    assert_eq!(q.scales_moved, Some(0), "absmean scales are unchanged by sign flips");
    assert_eq!(p.quant.levels_changed, changed);
    assert!((q.levels_changed_pct.unwrap() - 100.0 * changed as f64 / n as f64).abs() < 1e-9);
    assert_eq!(p.ranked[0].name, target);
    assert_eq!(p.groups.iter().find(|g| g.group == "layers.0").unwrap().levels_changed, changed);
    assert!(p.behaviour.is_none());
    let _ = std::fs::remove_dir_all(&d);
}

#[test]
fn different_architectures_give_a_structural_report() {
    // dense ReLU^2 against a SwiGLU MoE with fewer layers, same width
    let r = run(&tiny("tiny-l1"), &[&tiny("tiny-smoke-moe")], Some(probe(2)));
    let p = &r.pairs[0];
    assert!(!p.identical);
    assert!(p.config.iter().any(|c| c.field == "arch_type") && p.config.iter().any(|c| c.field == "n_layers"));
    assert!(p.structure.only_in_a.iter().any(|t| t.name == "layers.3.attn.wq.weight"));
    assert!(p.structure.only_in_b.iter().any(|t| t.name.contains(".moe.router_w")));
    assert!(p.structure.comparable > 0);
    let b = p.behaviour.as_ref().expect("same vocabulary, so behaviour runs");
    assert!(b.kl_ab > 0.0);
    // residual streams are compared over the layers both have: embed + 2, then the final norm
    assert_eq!(b.residual.as_ref().unwrap().layers.len(), 4);
    assert_eq!((b.top_k_a, b.top_k_b.is_some()), (None, true));

    // a different width: shapes change, and the per-layer part is skipped with a note
    let r = run(&tiny("tiny-l1"), &[&tiny("tiny-qknorm-embfactor-sf")], Some(probe(1)));
    let p = &r.pairs[0];
    assert!(p.structure.shape_changed.iter().any(|s| s.name == "layers.0.attn.wq.weight" && s.a == vec![64, 64] && s.b == vec![128, 128]));
    assert!(p.behaviour.as_ref().unwrap().residual.is_none());
    assert!(p.notes.iter().any(|n| n.contains("different widths")), "{:?}", p.notes);
    // the quantizers differ where the tensor is shared: reported, levels not compared
    assert!(p.tensors.iter().filter_map(|t| t.n64.as_ref()).all(|q| q.quant_a == q.quant_b || q.levels_changed.is_none()));
}

#[test]
fn an_export_the_engine_refuses_still_gets_config_and_weights() {
    let d = tmp("refused");
    let (a, b) = (tiny("tiny-l1"), d.join("b"));
    copy_model(&a, &b);
    let cfg_path = b.join("config.json");
    let mut cfg: Value = serde_json::from_str(&std::fs::read_to_string(&cfg_path).unwrap()).unwrap();
    cfg["model_config"]["arch_type"] = "something-new".into();
    cfg["val_ce"] = 1.23.into();
    std::fs::write(&cfg_path, serde_json::to_string(&cfg).unwrap()).unwrap();
    let r = run(&a, &[&b], Some(probe(1)));
    let p = &r.pairs[0];
    assert!(p.b.load_error.as_deref().unwrap_or("").contains("arch_type"), "{:?}", p.b.load_error);
    assert!(p.a.load_error.is_none());
    assert_eq!(p.config.len(), 1);
    assert_eq!(p.config[0].field, "arch_type");
    assert!(p.meta.iter().any(|m| m.field == "val_ce"));
    assert!(!p.identical, "the config differs");
    assert!(p.total_rel_l2 == 0.0 && !p.tensors.is_empty() && p.tensors.iter().all(|t| t.n64.is_none()));
    assert!(p.behaviour.is_none() && p.notes.iter().any(|n| n.contains("could not load")));
    let _ = std::fs::remove_dir_all(&d);
}

#[test]
fn several_exports_against_one_base_cancel_and_round_trip() {
    let d = tmp("multi");
    let b = d.join("copy");
    copy_model(&tiny("tiny-l1"), &b);
    let r = run(&tiny("tiny-l1"), &[&b, &tiny("tiny-l2")], None);
    assert_eq!(r.pairs.len(), 2);
    assert!(r.pairs[0].identical && !r.pairs[1].identical);
    assert_eq!(r.schema, modeldiff::SCHEMA);
    // serde round trip and a rendering
    // (floats may move in their last digit through JSON text, so compare structure)
    let back: DiffReport = serde_json::from_str(&r.to_json()).unwrap();
    assert_eq!((back.schema.as_str(), back.pairs.len(), back.pairs[1].tensors.len()), (modeldiff::SCHEMA, 2, r.pairs[1].tensors.len()));
    assert_eq!(back.pairs[1].ranked.iter().map(|x| &x.name).collect::<Vec<_>>(), r.pairs[1].ranked.iter().map(|x| &x.name).collect::<Vec<_>>());
    assert_eq!(back.pairs[0].structure, r.pairs[0].structure);
    let md = r.to_markdown();
    assert!(md.contains("# Model diff") && md.contains("Identical"));
    // the spec is serde both ways with defaults
    let spec: DiffSpec = serde_json::from_value(serde_json::json!({"base": "a", "others": ["b"]})).unwrap();
    assert!(spec.weights && spec.quant && spec.behaviour.is_none() && spec.top == 20);

    let spec = DiffSpec::new(tiny("tiny-l1").display().to_string(), vec![b.display().to_string()]);
    let cancelled = AtomicBool::new(true);
    assert!(modeldiff::run(&spec, &cancelled, &mut |_| {}).unwrap().is_none());
    let empty = DiffSpec::new(tiny("tiny-l1").display().to_string(), Vec::new());
    assert!(modeldiff::run(&empty, &AtomicBool::new(false), &mut |_| {}).is_err());
    let missing = DiffSpec::new(d.join("nope").display().to_string(), vec![b.display().to_string()]);
    assert!(modeldiff::run(&missing, &AtomicBool::new(false), &mut |_| {}).is_err());
    // progress is reported through every stage
    let mut stages = std::collections::BTreeSet::new();
    let mut spec = DiffSpec::new(tiny("tiny-l1").display().to_string(), vec![b.display().to_string()]);
    spec.behaviour = Some(probe(1));
    modeldiff::run(&spec, &AtomicBool::new(false), &mut |p| {
        stages.insert(p.stage);
    })
    .unwrap();
    assert!(stages.contains("load") && stages.contains("weights") && stages.contains("behaviour"), "{stages:?}");
    let _ = std::fs::remove_dir_all(&d);
}

/// A caller that already holds an export loaded hands the model in: it is used as it is,
/// not loaded a second time, and the report is the one `run` gives.
#[test]
fn a_model_handed_in_is_used_and_gives_the_same_report() {
    use tachibana::model::Model;
    use std::sync::Arc;
    let d = tmp("handed");
    let (base, other) = (tiny("tiny-smoke"), d.join("step-2"));
    copy_model(&base, &other);
    edit_tensor(&other.join("model.safetensors"), "layers.0.attn.wq.weight", |i, v| if i % 3 == 0 { v * 1.5 } else { v });
    let mut spec = DiffSpec::new(base.display().to_string(), vec![other.display().to_string()]);
    spec.behaviour = Some(probe(2));
    let no = AtomicBool::new(false);
    let plain = modeldiff::run(&spec, &no, &mut |_| {}).unwrap().unwrap();
    assert!(plain.pairs[0].quant.levels_changed > 0 && plain.pairs[0].behaviour.is_some());

    let model = Arc::new(Model::load(&other).unwrap());
    let given = modeldiff::run_with(&spec, &[(other.clone(), model.clone())], &no, &mut |_| {}).unwrap().unwrap();
    assert_eq!(given.pairs, plain.pairs);
    assert_eq!(Arc::strong_count(&model), 1, "the diff let go of the model it was handed");
    // both sides handed in, and a model for a directory the spec does not name is ignored
    let base_model = Arc::new(Model::load(&base).unwrap());
    let both = modeldiff::run_with(&spec, &[(d.join("elsewhere"), model.clone()), (base.clone(), base_model), (other.clone(), model)], &no, &mut |_| {}).unwrap().unwrap();
    assert_eq!(both.pairs, plain.pairs);
    // without `quant` and `behaviour` no model is wanted, handed in or not
    let mut weights_only = spec.clone();
    weights_only.quant = false;
    weights_only.behaviour = None;
    assert!(!weights_only.loads_models() && spec.loads_models());
    let r = modeldiff::run(&weights_only, &no, &mut |_| {}).unwrap().unwrap();
    assert_eq!(r.pairs[0].quant.tensors, 0);
    assert_eq!(r.pairs[0].total_rel_l2, plain.pairs[0].total_rel_l2);
    let _ = std::fs::remove_dir_all(&d);
}

/// `cost` is what a run keeps in memory, part by part, from the files' headers alone.
#[test]
fn cost_counts_what_a_run_keeps() {
    use tachibana::resources::{estimate_model, estimate_session};
    let (a, b) = (tiny("tiny-smoke"), tiny("tiny-smoke-moe"));
    let (ea, eb) = (estimate_model(&a).unwrap(), estimate_model(&b).unwrap());
    let spec = |others: &[&Path]| DiffSpec::new(a.display().to_string(), others.iter().map(|p| p.display().to_string()).collect());

    // the default (weights and the N64 weight set): each export's file is kept and each is
    // loaded as a model of the diff's own; the loader reads each file once more
    let c = modeldiff::cost(&spec(&[&b]), &[]);
    let (base, other) = (c.base.clone().unwrap(), c.other.clone().unwrap());
    assert_eq!((base.id.as_str(), base.file_bytes, base.model_bytes, base.open_bytes), (ea.id.as_str(), ea.file_bytes, ea.resident_bytes, ea.file_bytes));
    assert_eq!((other.file_bytes, other.model_bytes, other.open_bytes), (eb.file_bytes, eb.resident_bytes, eb.file_bytes));
    assert_eq!((base.session_bytes, base.capture_bytes), (0, 0));
    assert!(base.scratch_bytes > 0 && base.scratch_bytes < ea.fp32_bytes * 2);
    assert_eq!(c.open_bytes, ea.file_bytes + eb.file_bytes);
    assert_eq!(c.total_bytes(), base.held_bytes() + other.held_bytes() + c.open_bytes);
    assert!(c.total_bytes() > ea.resident_bytes + eb.resident_bytes + ea.file_bytes + eb.file_bytes);

    // weights only: no model, so nothing is read a second time
    let mut s = spec(&[&b]);
    s.quant = false;
    let c = modeldiff::cost(&s, &[]);
    let base = c.base.clone().unwrap();
    assert_eq!((base.file_bytes, base.model_bytes, base.open_bytes, c.open_bytes), (ea.file_bytes, 0, 0, 0));
    // structure only: nothing is kept; each file is in memory while its header is read
    s.weights = false;
    let c = modeldiff::cost(&s, &[]);
    assert_eq!((c.base.clone().unwrap().held_bytes(), c.other.clone().unwrap().held_bytes(), c.total_bytes()), (0, 0, ea.file_bytes + eb.file_bytes));
    // the N64 weight set without the FP32 statistics: the models, no file kept
    let mut s = spec(&[&b]);
    s.weights = false;
    let base = modeldiff::cost(&s, &[]).base.unwrap();
    assert_eq!((base.file_bytes, base.model_bytes, base.open_bytes, base.scratch_bytes), (0, ea.resident_bytes, ea.file_bytes, 0));

    // a behavioural probe: a session on each side, and what it captures
    let mut s = spec(&[&b]);
    s.behaviour = Some(probe(1));
    let c = modeldiff::cost(&s, &[]);
    let cfg: tachibana::config::ModelMeta = serde_json::from_str(&std::fs::read_to_string(a.join("config.json")).unwrap()).unwrap();
    assert_eq!(c.base.clone().unwrap().session_bytes, estimate_session(&cfg.model_config, cfg.model_config.seq_len).total_bytes);
    assert!(c.base.unwrap().capture_bytes > 0 && c.other.unwrap().session_bytes > 0);

    // a model the caller hands in is not loaded here: its file is kept, nothing more
    let c = modeldiff::cost(&spec(&[&b]), &[b.clone()]);
    let other = c.other.clone().unwrap();
    assert_eq!((other.file_bytes, other.model_bytes, other.open_bytes), (eb.file_bytes, 0, 0));
    assert_eq!(c.open_bytes, ea.file_bytes);
    assert_eq!(c.base.unwrap().model_bytes, ea.resident_bytes);

    // several others are opened one after the other: the base and the costliest of them
    let all = tiny_all();
    let refs: Vec<&Path> = all.iter().map(|p| p.as_path()).collect();
    let many = modeldiff::cost(&spec(&refs), &[]);
    let costliest = all.iter().map(|p| modeldiff::cost(&spec(&[p.as_path()]), &[]).total_bytes()).max().unwrap();
    assert_eq!(many.total_bytes(), costliest);
    // an export that is not there is left out (the run reports it)
    let c = modeldiff::cost(&spec(&[&tiny("no-such-export")]), &[]);
    assert!(c.base.is_some() && c.other.is_none());
}

/// Two real exports with different architectures (when the default models root exists).
#[test]
fn real_models_with_different_architectures() {
    let Some(root) = common::or_skip_root(tachibana::registry::resolve_root(None).map_err(|e| format!("no models root: {e:#}"))) else { return };
    let mut dirs: Vec<PathBuf> = match std::fs::read_dir(root.join("models")) {
        Ok(rd) => rd.flatten().map(|e| e.path()).filter(|p| p.join("model.safetensors").is_file() && p.join("config.json").is_file()).collect(),
        Err(e) => {
            common::skip_root(format!("no models directory at {}: {e}", root.join("models").display()));
            return;
        }
    };
    dirs.sort();
    if dirs.len() < 2 {
        common::skip_root(format!("needs two models under {}, found {}", root.join("models").display(), dirs.len()));
        return;
    }
    let cfg = |p: &Path| -> Value { serde_json::from_str(&std::fs::read_to_string(p.join("config.json")).unwrap()).unwrap() };
    let a = &dirs[0];
    // prefer a partner whose architecture differs
    let b = dirs[1..].iter().find(|d| cfg(d)["model_config"]["arch_type"] != cfg(a)["model_config"]["arch_type"]).unwrap_or(&dirs[1]);
    let vocab = cfg(a)["model_config"]["vocab_size"].as_u64().unwrap() as usize;
    let mut spec = DiffSpec::new(a.display().to_string(), vec![b.display().to_string()]);
    spec.behaviour = Some(BehaviourSpec::new(modeldiff::synthetic_probe(vocab, 1, 16, 3)));
    let r = modeldiff::run(&spec, &AtomicBool::new(false), &mut |_| {}).unwrap().unwrap();
    let p = &r.pairs[0];
    assert!(!p.identical && !p.config.is_empty());
    assert!(!p.structure.only_in_a.is_empty() || !p.structure.only_in_b.is_empty() || !p.structure.shape_changed.is_empty());
    assert!(p.structure.comparable > 0 && !p.ranked.is_empty());
    println!(
        "{} vs {}: {} config fields differ, {} comparable tensors, {} only in A, {} only in B, {} reshaped; total rel L2 {:.3}; {:.1} % of {} quantized weights on another level; behaviour {}",
        p.a.id,
        p.b.id,
        p.config.len(),
        p.structure.comparable,
        p.structure.only_in_a.len(),
        p.structure.only_in_b.len(),
        p.structure.shape_changed.len(),
        p.total_rel_l2,
        p.quant.levels_changed_pct,
        p.quant.weights,
        p.behaviour.as_ref().map(|b| format!("KL {:.3}, same argmax {:.0} %, first divergence {:?}", b.kl_ab, b.top1_agree_pct, b.residual.as_ref().and_then(|x| x.first_divergent.clone()))).unwrap_or_else(|| format!("skipped: {:?}", p.notes))
    );
}
