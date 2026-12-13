//! Prompt matrix, bulk runner and soft-target dumps against the real models root
//! (`$LAIN_MODELS_ROOT`, else the crate's `library/`; those tests skip when it is absent, with a
//! `SKIP(models-root)` line, or fail under `TACHIBANA_REQUIRE_ROOT=1`).
//! The soft-target tokenizer provenance tests are hermetic: they run on the tiny root in
//! `tests/fixtures/root_tiny`. Everything is written under the system temp directory.

mod common;

use tachibana::bulk::matrix::{run_matrix, MatrixSpec};
use tachibana::bulk::prompts::{load_prompts, PromptOptions, PromptSource, Template};
use tachibana::bulk::runner::{read_cells, read_lines, read_manifest, run_bulk, BulkCtx, BulkSpec, OutputFormat};
use tachibana::bulk::soft::{doc_positions, estimate, root_tokenizer_sha256, run_soft, run_soft_on, run_soft_tok, tokenizer_sha256, SoftFile, SoftSpec};
use tachibana::bulk::{BulkModel, Grid, Sampling, SideSpec, VariantSpec};
use tachibana::eval::data::{Dataset, DatasetSpec, LongDocs};
use tachibana::model::{Model, QuantMode, Session};
use tachibana::registry::resolve_root;
use tachibana::sample::Sampler;
use tachibana::tok::Tokenizer;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, OnceLock};

struct Env {
    root: PathBuf,
    tok: Tokenizer,
    tok_path: PathBuf,
    models: Vec<BulkModel>,
}

/// The real models root with its tokenizer and every model of that vocabulary; `Err` names
/// what is missing, and the test is skipped: see `tests/common/mod.rs`.
fn env() -> Result<&'static Env, &'static str> {
    static ENV: OnceLock<Result<Env, String>> = OnceLock::new();
    ENV.get_or_init(|| {
        let root = resolve_root(None).map_err(|e| format!("no models root: {e:#}"))?;
        let tok_path = root.join("tokenizers/lain16k.tok");
        let tok = Tokenizer::load(&tok_path).map_err(|e| format!("no tokenizer: {e:#}"))?;
        let models_dir = root.join("models");
        let mut dirs: Vec<PathBuf> = std::fs::read_dir(&models_dir).map_err(|e| format!("no models directory at {}: {e}", models_dir.display()))?.flatten().map(|e| e.path()).filter(|p| p.join("model.safetensors").is_file()).collect();
        dirs.sort();
        let mut models = Vec::new();
        for d in dirs {
            let m = Arc::new(Model::load(&d).map_err(|e| format!("the model at {} does not load: {e:#}", d.display()))?);
            if m.cfg.vocab_size != tok.vocab_size() {
                continue;
            }
            models.push(BulkModel { id: m.id.clone(), model: m, weights_path: Some(d.join("model.safetensors")) });
        }
        if models.is_empty() {
            return Err(format!("no model with the tokenizer's vocabulary under {}", models_dir.display()));
        }
        Ok(Env { root, tok, tok_path, models })
    })
    .as_ref()
    .map_err(|e| e.as_str())
}

macro_rules! env_or_skip {
    () => {
        match env() {
            Ok(e) => e,
            Err(missing) => {
                common::skip_root(missing);
                return;
            }
        }
    };
}

fn fixture(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/bulk").join(name)
}

fn tmp(name: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("lain-eval-bulk-{}-{name}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    d
}

fn n64() -> VariantSpec {
    VariantSpec::default()
}
fn fp32() -> VariantSpec {
    VariantSpec { quant: "fp32".into(), top_k: None }
}

fn shard_bytes(dir: &Path) -> Vec<(String, Vec<u8>)> {
    let mut v: Vec<(String, Vec<u8>)> = std::fs::read_dir(dir)
        .unwrap()
        .flatten()
        .filter(|e| e.file_name().to_string_lossy().starts_with("shard-"))
        .map(|e| (e.file_name().to_string_lossy().into_owned(), std::fs::read(e.path()).unwrap()))
        .collect();
    v.sort();
    v
}

fn bulk_spec(e: &Env, n_models: usize, workers: usize) -> BulkSpec {
    BulkSpec {
        prompts: PromptSource { path: fixture("prompts.jsonl").display().to_string(), options: PromptOptions::default() },
        grid: Grid { models: e.models.iter().take(n_models).map(|m| m.id.clone()).collect(), variants: vec![n64()], seeds: vec![0, 1], max_tokens: 12, ..Grid::default() },
        format: OutputFormat::Cells,
        per_token: true,
        shard_records: 7,
        seed: 42,
        workers,
        label: None,
    }
}

fn ctx(e: &Env) -> BulkCtx<'_> {
    BulkCtx { models: &e.models, tok: &e.tok, tok_path: Some(&e.tok_path), base: Some(&e.root) }
}

fn no_cancel() -> AtomicBool {
    AtomicBool::new(false)
}

#[test]
fn prompt_templates() {
    let e = env_or_skip!();
    let ps = load_prompts(&PromptSource { path: fixture("prompts.jsonl").display().to_string(), options: PromptOptions::default() }, None, &e.tok).unwrap();
    assert_eq!(ps.len(), 10);
    let by = |id: &str| ps.iter().find(|p| p.id == id).unwrap_or_else(|| panic!("{id}"));
    assert_eq!(by("raw-wired").template, Template::Raw);
    assert_eq!(by("prompts:3").text, "In computer architecture, a cache is", "a record without an id is named by its line");
    let m = by("msg-open");
    assert_eq!(m.text, "<|sys|>[U:Kirt|B:friend(a+30,t+20,p+10,w40)|M:likes N64]<|end|>\n<|user|>hey lain, are you there?<|end|>\n<|lain|>");
    assert_eq!(m.tokens[0], e.tok.bos);
    let r = by("msg-reference");
    assert_eq!(r.reference.as_deref(), Some("<mood:smile>...hello."), "a closing Lain turn becomes the reference");
    assert!(r.text.ends_with("<|user|>hi<|end|>\n<|lain|>"));
    assert!(by("msg-multi").text.contains("<|lain|><mood:thinking>Watching packets go by.<|end|>\n<|user|>anything interesting?<|end|>\n<|lain|>"), "assistant is Lain");
    let c = by("chat-memory");
    assert_eq!(c.template, Template::Chat);
    assert!(c.text.starts_with("<|sys|>[U:Kirt|B:"), "{}", c.text);
    assert!(c.text.contains("likes N64") && c.text.contains("<|user|>hello<|end|>\n<|lain|><mood:smile>hi.<|end|>") && c.text.ends_with("<|user|>what do i like?<|end|>\n<|lain|>"), "{}", c.text);
    let msgs = c.messages.as_ref().unwrap();
    assert_eq!(msgs.first().unwrap().role, "system");
    assert_eq!(msgs.last().unwrap().content, "what do i like?");
    // the heuristics ran on the chat record's own message, as they would on the cartridge
    assert!(by("chat-minimal").text.starts_with("<|sys|>[U:Alice|B:"), "{}", by("chat-minimal").text);
    // eval_lain's cut for raw text
    let opt = PromptOptions { cut_at_last_lain: true, ..PromptOptions::default() };
    let v = serde_json::json!({"id": "x", "text": "<|user|>hi<|end|>\n<|lain|>hello there<|end|>"});
    let p = tachibana::bulk::prompts::prompt_from_value(&v, "x", &e.tok, &opt).unwrap();
    assert_eq!((p.text.as_str(), p.reference.as_deref()), ("<|user|>hi<|end|>\n<|lain|>", Some("hello there")));
}

#[test]
fn prompt_matrix_three_models_two_variants_two_seeds() {
    let e = env_or_skip!();
    let ids: Vec<String> = e.models.iter().take(3).map(|m| m.id.clone()).collect();
    let spec = MatrixSpec {
        prompts: vec![serde_json::json!({"id": "a", "prompt": "The Wired is"}), serde_json::json!({"id": "b", "messages": [{"role": "user", "content": "are you awake?"}]})],
        grid: Grid {
            models: ids.clone(),
            variants: vec![n64(), fp32()],
            // the first side again: a model must agree with itself
            sides: vec![SideSpec { model: ids[0].clone(), variant: n64() }],
            seeds: vec![1, 2],
            sampling: vec![Sampling { temperature: 0.8, top_p: 0.95 }],
            max_tokens: 12,
            ..Grid::default()
        },
        options: PromptOptions::default(),
        per_token: true,
    };
    let run = || run_matrix(&e.models, &e.tok, &spec, &no_cancel(), &mut |_, _| {}).unwrap().unwrap();
    let (r1, r2) = (run(), run());
    let n_sides = ids.len() * 2 + 1;
    assert_eq!(r1.sides.len(), n_sides);
    assert_eq!(r1.cells.len(), 2 * n_sides * 2, "prompts x sides x samplings x seeds");
    assert_eq!(r1.agreement.len(), 2 * 2 * n_sides * (n_sides - 1) / 2);
    for (a, b) in r1.cells.iter().zip(&r2.cells) {
        assert_eq!((&a.completion, &a.stop, a.seed), (&b.completion, &b.stop, b.seed), "matrix is deterministic");
        assert_eq!(a.tokens.as_ref().unwrap().len(), a.n_tokens);
    }
    // side 0 and its duplicate (the last side)
    let dup = r1.pairs.iter().find(|p| p.a == 0 && p.b == n_sides - 1).unwrap();
    assert_eq!(dup.a_label, format!("{}@n64", ids[0]));
    assert_eq!(dup.b_label, format!("{}@n64#2", ids[0]));
    assert_eq!((dup.mean_same_rate, dup.identical, dup.cells), (1.0, 4, 4), "a model agrees with itself everywhere");
    assert!(r1.agreement.iter().filter(|r| r.a == 0 && r.b == n_sides - 1).all(|r| r.same_rate == 1.0 && r.first_divergence.is_none()));
    // different seeds give different text somewhere, different models too
    assert!(r1.cells.iter().filter(|c| c.side == 0 && c.prompt == 0).map(|c| &c.completion).collect::<std::collections::HashSet<_>>().len() > 1);
    assert!(r1.pairs.iter().any(|p| p.mean_same_rate < 1.0));
    // a cancelled matrix returns nothing
    assert!(run_matrix(&e.models, &e.tok, &spec, &AtomicBool::new(true), &mut |_, _| {}).unwrap().is_none());
}

#[test]
fn bulk_is_byte_identical_for_one_and_eight_workers() {
    let e = env_or_skip!();
    let n_models = e.models.len().min(2);
    let (d1, d8) = (tmp("w1"), tmp("w8"));
    let r1 = run_bulk(&ctx(e), &bulk_spec(e, n_models, 1), &d1, &no_cancel(), &mut |_| {}).unwrap();
    let r8 = run_bulk(&ctx(e), &bulk_spec(e, n_models, 8), &d8, &no_cancel(), &mut |_| {}).unwrap();
    let total = 10 * n_models * 2;
    assert_eq!((r1.state.as_str(), r1.cells_done, r1.cells_total), ("done", total, total));
    assert_eq!((r8.state.as_str(), r8.workers), ("done", 8));
    let (s1, s8) = (shard_bytes(&d1), shard_bytes(&d8));
    assert_eq!(s1.len(), total.div_ceil(7));
    assert!(s1.iter().all(|(n, _)| n.ends_with(".jsonl")), "no open shard left");
    assert_eq!(s1, s8, "shards differ between 1 and 8 workers");

    let m = read_manifest(&d8).unwrap();
    assert_eq!((m.state.as_str(), m.cells_total, m.cells_done), ("done", total, total));
    assert_eq!(m.shards.iter().map(|s| s.cells).sum::<usize>(), total);
    assert_eq!(m.prompts.count, 10);
    assert_eq!(m.models.len(), n_models);
    assert!(m.models.iter().all(|x| x.weights_sha256.as_ref().map(|h| h.len()) == Some(64)) && m.tokenizer_sha256.is_some());
    assert_eq!(m.run_id, read_manifest(&d1).unwrap().run_id, "workers are not part of the run's identity");

    let cells = read_cells(&d8).unwrap();
    assert_eq!(cells.len(), total);
    assert_eq!(cells.iter().map(|c| c.key.as_str()).collect::<std::collections::HashSet<_>>().len(), total, "keys are unique");
    assert_eq!(m.tokens_generated, cells.iter().map(|c| c.n_tokens as u64).sum::<u64>());
    let c = &cells[0];
    assert_eq!(c.key, format!("raw-wired|{}@n64|t0.7p0.9|0", e.models[0].id));
    assert_eq!(c.token_ids.as_ref().unwrap().len(), c.n_tokens);
    assert!(c.n_tokens <= 12 && c.logprobs.as_ref().unwrap().len() == c.n_tokens);
    // the seed is a function of the key, so the two seed indices differ
    assert_ne!(cells[0].seed, cells[1].seed);
    println!("bulk 8 workers: {} cells, {} tokens, {:.0} tok/s ({:.2}s)", r8.cells_done, r8.tokens_generated, r8.tok_per_s, r8.seconds);
    let _ = (std::fs::remove_dir_all(&d1), std::fs::remove_dir_all(&d8));
}

#[test]
fn bulk_resumes_after_a_cancel_to_the_same_bytes() {
    let e = env_or_skip!();
    let n_models = e.models.len().min(2);
    let (whole, cut) = (tmp("whole"), tmp("cut"));
    run_bulk(&ctx(e), &bulk_spec(e, n_models, 4), &whole, &no_cancel(), &mut |_| {}).unwrap();

    // stop once a few cells are on disk
    let cancel = no_cancel();
    let r = run_bulk(&ctx(e), &bulk_spec(e, n_models, 3), &cut, &cancel, &mut |p| {
        if p.cells_done >= 9 {
            cancel.store(true, Ordering::Relaxed);
        }
    })
    .unwrap();
    assert_eq!(r.state, "cancelled");
    assert!(r.cells_done >= 9 && r.cells_done < r.cells_total, "stopped midway: {} of {}", r.cells_done, r.cells_total);
    assert_eq!(read_manifest(&cut).unwrap().state, "cancelled");
    assert_eq!(read_lines(&cut).unwrap().len(), r.cells_done, "what is on disk is a prefix");
    // a torn write at the end of the open shard must not survive the resume
    if let Some(part) = std::fs::read_dir(&cut).unwrap().flatten().map(|e| e.path()).find(|p| p.extension().map(|x| x == "part").unwrap_or(false)) {
        use std::io::Write;
        std::fs::OpenOptions::new().append(true).open(&part).unwrap().write_all(b"{\"key\": \"torn").unwrap();
    }
    // a different run must not be mixed into the directory
    let mut other = bulk_spec(e, n_models, 3);
    other.seed = 43;
    assert!(run_bulk(&ctx(e), &other, &cut, &no_cancel(), &mut |_| {}).unwrap_err().to_string().contains("different bulk run"));

    let r2 = run_bulk(&ctx(e), &bulk_spec(e, n_models, 5), &cut, &no_cancel(), &mut |_| {}).unwrap();
    assert_eq!(r2.state, "done");
    assert_eq!(r2.cells_resumed, r.cells_done);
    assert_eq!(shard_bytes(&whole), shard_bytes(&cut), "resumed run differs from the uninterrupted one");
    // a third invocation has nothing to do
    let r3 = run_bulk(&ctx(e), &bulk_spec(e, n_models, 5), &cut, &no_cancel(), &mut |_| {}).unwrap();
    assert_eq!((r3.state.as_str(), r3.tokens_generated, r3.cells_resumed), ("done", 0, r3.cells_total));
    let _ = (std::fs::remove_dir_all(&whole), std::fs::remove_dir_all(&cut));
}

#[test]
fn corpus_format_is_what_the_training_tools_read() {
    let e = env_or_skip!();
    let dir = tmp("corpus");
    let mut spec = bulk_spec(e, 1, 4);
    spec.format = OutputFormat::Corpus;
    spec.grid.seeds = vec![0];
    spec.per_token = false;
    run_bulk(&ctx(e), &spec, &dir, &no_cancel(), &mut |_| {}).unwrap();
    let lines = read_lines(&dir).unwrap();
    assert_eq!(lines.len(), 10);
    let prompts = load_prompts(&spec.prompts, None, &e.tok).unwrap();
    for (line, p) in lines.iter().zip(&prompts) {
        assert_eq!(line["meta"]["id"], p.id.as_str());
        let rendered = tachibana::eval::data::render_record(line).unwrap();
        match p.template {
            Template::Raw => {
                assert!(line.get("messages").is_none());
                assert!(line["text"].as_str().unwrap().starts_with(&p.text));
                assert_eq!(rendered, line["text"].as_str().unwrap());
            }
            Template::Messages | Template::Chat => {
                assert!(line.get("text").is_none(), "a top-level text would shadow messages in render_jsonl_record");
                let msgs = line["messages"].as_array().unwrap();
                assert_eq!(msgs.last().unwrap()["role"], "lain");
                assert!(msgs.iter().all(|m| m.as_object().unwrap().len() == 2), "only role and content");
                // training's rendering of the record is the prompt, Lain's turn, <|end|>
                assert_eq!(rendered, format!("{}{}<|end|>", p.text, msgs.last().unwrap()["content"].as_str().unwrap()));
            }
        }
    }
    let _ = std::fs::remove_dir_all(&dir);
}

/// Six sides at once (every model, two of them a second time under another variant), six
/// workers: each side's output equals that side run alone, so no state leaks between them.
#[test]
fn six_sides_run_concurrently_without_sharing_sessions() {
    let e = env_or_skip!();
    let mut sides: Vec<SideSpec> = e.models.iter().map(|m| SideSpec { model: m.id.clone(), variant: n64() }).collect();
    for m in e.models.iter().cycle().take(6usize.saturating_sub(sides.len())) {
        sides.push(SideSpec { model: m.id.clone(), variant: fp32() });
    }
    let spec_for = |sides: Vec<SideSpec>, workers: usize| {
        let mut s = bulk_spec(e, 0, workers);
        s.grid.models.clear();
        s.grid.sides = sides;
        s.grid.seeds = vec![3];
        s.grid.max_tokens = 10;
        s.prompts.options.max_prompts = Some(5);
        s
    };
    let all = tmp("six");
    let r = run_bulk(&ctx(e), &spec_for(sides.clone(), 6), &all, &no_cancel(), &mut |_| {}).unwrap();
    assert_eq!(r.cells_total, 5 * sides.len());
    let together = read_cells(&all).unwrap();
    assert_eq!(read_manifest(&all).unwrap().sides.len(), sides.len());
    for (i, side) in sides.iter().enumerate() {
        let alone_dir = tmp(&format!("six-{i}"));
        run_bulk(&ctx(e), &spec_for(vec![side.clone()], 1), &alone_dir, &no_cancel(), &mut |_| {}).unwrap();
        let alone = read_cells(&alone_dir).unwrap();
        assert_eq!(alone.len(), 5);
        for a in &alone {
            let t = together.iter().find(|c| c.key == a.key).unwrap_or_else(|| panic!("{} missing from the joint run", a.key));
            assert_eq!((&t.completion, &t.token_ids, &t.logprobs), (&a.completion, &a.token_ids, &a.logprobs), "{}", a.key);
        }
        let _ = std::fs::remove_dir_all(&alone_dir);
    }
    println!("{} sides x 5 prompts on 6 workers: {:.0} tok/s", sides.len(), r.tok_per_s);
    let _ = std::fs::remove_dir_all(&all);
}

fn soft_dataset(e: &Env) -> Dataset {
    let text = std::fs::read_to_string(fixture("corpus.txt")).unwrap();
    let ids = e.tok.encode(&text, true, false);
    assert!(ids.len() > 800, "corpus fixture is {} tokens", ids.len());
    // a short document, one longer than a 512-token window, and one too short to score
    Dataset::from_tokens("fixture", LongDocs::Windows, vec![("short".into(), ids[..40].to_vec()), ("long".into(), ids[40..740].to_vec()), ("one".into(), ids[740..741].to_vec()), ("tail".into(), ids[741..800].to_vec())])
}

fn soft_spec(e: &Env, workers: usize, temperature: f32) -> SoftSpec {
    let b = e.models.get(1).unwrap_or(&e.models[0]);
    SoftSpec {
        dataset: DatasetSpec::Tokens { path: "in-memory".into(), name: None, long_docs: LongDocs::Windows },
        teachers: vec![SideSpec { model: e.models[0].id.clone(), variant: n64() }, SideSpec { model: b.id.clone(), variant: fp32() }],
        k: 8,
        temperature,
        window: None,
        workers,
        label: None,
    }
}

fn lnst_files(dir: &Path) -> Vec<PathBuf> {
    let mut v: Vec<PathBuf> = std::fs::read_dir(dir).unwrap().flatten().map(|e| e.path()).filter(|p| p.extension().map(|x| x == "lnst").unwrap_or(false)).collect();
    v.sort();
    v
}

/// A soft-target run writes `manifest.json` into its output directory. A directory that
/// already holds another kind of manifest (a models root has one) is refused before
/// anything is written, and the file there is left as it was.
#[test]
fn soft_dump_refuses_a_directory_that_holds_another_manifest() {
    let e = env_or_skip!();
    let ds = soft_dataset(e);
    for foreign in [r#"{"models": [{"id": "some-model", "path": "models/some-model"}]}"#, r#"{"schema": "lain-eval/bulk/v1", "run_id": "x"}"#, "not json"] {
        let dir = tmp("soft-foreign");
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("manifest.json"), foreign).unwrap();
        let err = run_soft_on(&e.models, &ds, &soft_spec(e, 1, 1.0), &dir, &no_cancel(), &mut |_| {}).expect_err("refused");
        assert!(format!("{err:#}").contains("not a soft-target run's"), "{err:#}");
        assert_eq!(std::fs::read_to_string(dir.join("manifest.json")).unwrap(), foreign, "the manifest that was there is untouched");
        let others: Vec<_> = std::fs::read_dir(&dir).unwrap().flatten().map(|f| f.file_name().to_string_lossy().into_owned()).filter(|n| n != "manifest.json").collect();
        assert!(others.is_empty(), "nothing else was written: {others:?}");
        let _ = std::fs::remove_dir_all(&dir);
    }
}

#[test]
fn soft_targets_match_the_engine_and_align_across_teachers() {
    let e = env_or_skip!();
    let ds = soft_dataset(e);
    let dir = tmp("soft");
    let mut first: Option<(usize, u64)> = None;
    let r = run_soft_on(&e.models, &ds, &soft_spec(e, 1, 1.0), &dir, &no_cancel(), &mut |p| {
        first.get_or_insert((p.docs_total, p.positions_total));
    })
    .unwrap();
    assert_eq!(r.state, "done");
    let window = e.models.iter().take(2).map(|m| m.model.capacity()).min().unwrap();
    assert_eq!(r.window, window);
    let positions: usize = ds.docs.iter().map(|d| doc_positions(d.tokens.len(), window, ds.long_docs)).sum();
    assert_eq!(positions, 39 + (window - 1) + (700 - window - 1) + 58, "windows of {window}");
    assert_eq!(first, Some((ds.docs.len() * 2, positions as u64 * 2)), "totals are known before any model runs");
    assert_eq!(r.estimate.positions, positions as u64);
    assert_eq!(estimate(&ds, window, 8, 2).positions, positions as u64);

    let files = lnst_files(&dir);
    assert_eq!(files.len(), 2);
    for (f, info) in files.iter().zip(&r.files) {
        assert_eq!(std::fs::metadata(f).unwrap().len(), info.bytes, "size was known up front");
    }
    let (a, b) = (SoftFile::open(&files[0]).unwrap(), SoftFile::open(&files[1]).unwrap());
    assert_eq!((a.k, a.vocab, a.temperature, a.n_docs, a.n_positions), (8, e.tok.vocab_size(), 1.0, 4, positions));
    assert_eq!(a.doc_ids(), vec!["short", "long", "one", "tail"]);
    assert_eq!(a.meta["teacher"], format!("{}@n64", e.models[0].id));
    // multi-teacher alignment: same document index, same inputs and targets
    assert_eq!(a.doc_index_bytes(), b.doc_index_bytes());
    assert_eq!(a.input_ids(0, positions), b.input_ids(0, positions));
    assert_eq!(a.target_ids(0, positions), b.target_ids(0, positions));
    assert_ne!(a.target_lp(0, positions), b.target_lp(0, positions), "two teachers, two distributions");
    assert_eq!(a.doc(2).n_positions, 0, "a one-token document scores nothing");
    let long = a.doc(1);
    assert_eq!((long.first_position, long.n_positions, long.n_tokens), (39, 698, 700));
    // the second window of the long document starts from its own first token
    assert_eq!(a.input_ids(39 + window - 1, 1)[0] as u32, ds.docs[1].tokens[window]);

    // against the engine, teacher by teacher, on the short document
    for (file, quant, model) in [(&a, QuantMode::N64, &e.models[0]), (&b, QuantMode::FP32, e.models.get(1).unwrap_or(&e.models[0]))] {
        let mut s = Session::new(model.model.clone(), quant);
        let mut sampler = Sampler::default();
        let toks = &ds.docs[0].tokens;
        for t in 0..toks.len() - 1 {
            let logits = s.step(toks[t]).to_vec();
            let p = file.position(t);
            assert_eq!((p.input_id as u32, p.target_id as u32), (toks[t], toks[t + 1]));
            let mut order: Vec<u32> = (0..logits.len() as u32).collect();
            order.sort_by(|x, y| logits[*y as usize].total_cmp(&logits[*x as usize]).then(x.cmp(y)));
            assert_eq!(p.topk_ids.iter().map(|&i| i as u32).collect::<Vec<_>>(), order[..8].to_vec(), "top-k ids at {t}");
            for (&id, &lp) in p.topk_ids.iter().zip(&p.topk_lp) {
                let want = -sampler.nll(&logits, id as u32);
                assert!((lp as f64 - want).abs() < 1e-5, "log-softmax at {t}: {lp} vs {want}");
            }
            assert!((p.target_lp as f64 + sampler.nll(&logits, toks[t + 1])).abs() < 1e-5);
            assert!((p.entropy - sampler.stat(&logits, toks[t + 1]).entropy).abs() < 1e-4);
            assert!(p.topk_lp.windows(2).all(|w| w[0] >= w[1]));
        }
    }

    // more workers, same bytes
    let dir4 = tmp("soft4");
    run_soft_on(&e.models, &ds, &soft_spec(e, 4, 1.0), &dir4, &no_cancel(), &mut |_| {}).unwrap();
    for (x, y) in files.iter().zip(lnst_files(&dir4)) {
        assert!(std::fs::read(x).unwrap() == std::fs::read(&y).unwrap(), "{} differs with 4 workers", x.display());
    }

    // cancel after the first document, resume, same bytes again
    let dirc = tmp("softc");
    let cancel = no_cancel();
    let seen = AtomicUsize::new(0);
    let rc = run_soft_on(&e.models, &ds, &soft_spec(e, 2, 1.0), &dirc, &cancel, &mut |p| {
        if seen.fetch_add(1, Ordering::Relaxed) >= 1 && p.positions_done > 0 {
            cancel.store(true, Ordering::Relaxed);
        }
    })
    .unwrap();
    assert_eq!(rc.state, "cancelled");
    assert!(lnst_files(&dirc).len() < 2, "at least one teacher is still a .part");
    let rr = run_soft_on(&e.models, &ds, &soft_spec(e, 3, 1.0), &dirc, &no_cancel(), &mut |_| {}).unwrap();
    assert_eq!(rr.state, "done");
    assert!(rr.positions_done < positions as u64 * 2, "the resume skipped what was done");
    for (x, y) in files.iter().zip(lnst_files(&dirc)) {
        assert!(std::fs::read(x).unwrap() == std::fs::read(&y).unwrap(), "{} differs after a resume", x.display());
    }
    // another run's files are refused
    assert!(run_soft_on(&e.models, &ds, &soft_spec(e, 2, 2.0), &dirc, &no_cancel(), &mut |_| {}).unwrap_err().to_string().contains("different soft-target run"));

    // temperature: log-softmax of logits / T
    let dirt = tmp("softt");
    run_soft_on(&e.models, &ds, &soft_spec(e, 0, 2.0), &dirt, &no_cancel(), &mut |_| {}).unwrap();
    let t2 = SoftFile::open(&lnst_files(&dirt)[0]).unwrap();
    let mut s = Session::new(e.models[0].model.clone(), QuantMode::N64);
    let logits = s.step(ds.docs[0].tokens[0]).to_vec();
    let z: f64 = logits.iter().map(|&l| ((l / 2.0) as f64).exp()).sum::<f64>().ln();
    let p = t2.position(0);
    for (&id, &lp) in p.topk_ids.iter().zip(&p.topk_lp) {
        assert!((lp as f64 - ((logits[id as usize] / 2.0) as f64 - z)).abs() < 1e-4);
    }
    assert!(p.entropy > a.position(0).entropy, "a higher temperature flattens the distribution");
    for d in [dir, dir4, dirc, dirt] {
        let _ = std::fs::remove_dir_all(&d);
    }
}

// ---- soft targets: tokenizer provenance (hermetic, on the tiny fixture root) ------------------

/// The tiny models root: a 512-piece tokenizer and the random-init `tiny-dense`.
struct Tiny {
    root: PathBuf,
    tok_path: PathBuf,
    tok: Tokenizer,
    models: Vec<BulkModel>,
}

fn tiny() -> Tiny {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/root_tiny");
    let tok_path = root.join("tokenizers/lain16k.tok");
    let tok = Tokenizer::load(&tok_path).unwrap();
    let dir = root.join("models/tiny-dense");
    let m = Arc::new(Model::load(&dir).unwrap());
    assert_eq!(m.cfg.vocab_size, tok.vocab_size());
    Tiny { root, tok_path, tok, models: vec![BulkModel { id: "tiny-dense".into(), model: m, weights_path: Some(dir.join("model.safetensors")) }] }
}

/// The spec `tests/fixtures/bulk/soft-v1-no-tokenizer-key.lnst` was written with.
fn tiny_soft_spec() -> SoftSpec {
    SoftSpec { dataset: DatasetSpec::Builtin { name: None }, teachers: vec![SideSpec { model: "tiny-dense".into(), variant: fp32() }], k: 4, temperature: 1.5, window: Some(16), workers: 1, label: None }
}

/// SHA-256 of a file with the `sha2` crate directly: lowercase hex of the whole file's
/// bytes, which is `hashlib.sha256(Path(tokenizer).read_bytes()).hexdigest()` in the trainer.
fn file_sha256(path: &Path) -> String {
    use sha2::{Digest, Sha256};
    Sha256::digest(std::fs::read(path).unwrap()).iter().map(|b| format!("{b:02x}")).collect()
}

/// A second tokenizer of the same vocabulary size: the fixture with one score bit flipped.
fn other_tokenizer_same_size(t: &Tiny, dir: &Path) -> PathBuf {
    let mut raw = std::fs::read(&t.tok_path).unwrap();
    // LNKT v1: a 32-byte header, then per piece { f32 score, u16 length, u8 flags, u8 pad, text }
    let mut at = 32;
    for _ in 0..t.tok.vocab_size() - 1 {
        at += 8 + u16::from_be_bytes([raw[at + 4], raw[at + 5]]) as usize;
    }
    raw[at + 3] ^= 1; // lowest mantissa bit of the last piece's score
    std::fs::create_dir_all(dir).unwrap();
    let path = dir.join("other.tok");
    std::fs::write(&path, raw).unwrap();
    let other = Tokenizer::load(&path).unwrap();
    assert_eq!(other.vocab_size(), t.tok.vocab_size(), "same vocabulary size");
    assert_ne!(file_sha256(&path), file_sha256(&t.tok_path));
    path
}

/// The smallest LNKT file there is: 64 one-byte pieces.
fn tokenizer_of_64(dir: &Path) -> PathBuf {
    let mut raw = b"LNKT".to_vec();
    for v in [1u32, 64, 1, 0, 1, 0, 0] {
        raw.extend_from_slice(&v.to_be_bytes());
    }
    for i in 0..64u8 {
        raw.extend_from_slice(&0f32.to_be_bytes());
        raw.extend_from_slice(&[0, 1, 0, 0, i]);
    }
    std::fs::create_dir_all(dir).unwrap();
    let path = dir.join("small.tok");
    std::fs::write(&path, raw).unwrap();
    assert_eq!(Tokenizer::load(&path).unwrap().vocab_size(), 64);
    path
}

/// The bytes before the per-position sections: 48-byte header, meta block, document index.
fn lnst_head(raw: &[u8]) -> &[u8] {
    let data = u64::from_le_bytes(raw[40..48].try_into().unwrap()) as usize;
    let n_docs = u64::from_le_bytes(raw[24..32].try_into().unwrap()) as usize;
    &raw[..data + 16 * n_docs]
}

fn close(a: &[f32], b: &[f32]) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(x, y)| (x - y).abs() < 1e-4)
}

#[test]
fn soft_dump_names_its_tokenizer_by_the_hash_the_trainer_computes() {
    let t = tiny();
    let want = file_sha256(&t.tok_path);
    assert_eq!(tokenizer_sha256(&t.tok_path).unwrap(), want);
    assert_eq!(root_tokenizer_sha256(Some(&t.root), Some(&t.tok)), Some(want.clone()));
    assert_eq!(root_tokenizer_sha256(None, Some(&t.tok)), None);
    assert_eq!(root_tokenizer_sha256(Some(&t.root), None), None);

    let dir = tmp("soft-tok");
    let r = run_soft(&t.models, Some(&t.tok), Some(&t.root), &tiny_soft_spec(), &dir, &no_cancel(), &mut |_| {}).unwrap();
    assert_eq!(r.state, "done");
    assert_eq!(r.tokenizer_sha256.as_deref(), Some(want.as_str()));
    let file = &lnst_files(&dir)[0];
    let new = SoftFile::open(file).unwrap();
    assert_eq!(new.meta["tokenizer_sha256"], want.as_str(), "the meta block names the tokenizer file");
    assert_eq!(new.tokenizer_sha256(), Some(want.as_str()));
    let manifest: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(dir.join("manifest.json")).unwrap()).unwrap();
    assert_eq!(manifest["tokenizer_sha256"], want.as_str());

    // still LNST v1 with the same 48-byte header layout: against the dump the previous
    // writer made from the same spec, only the meta block (hence its length and the data
    // offset) differs, and it differs by exactly the new key
    let old_raw = std::fs::read(fixture("soft-v1-no-tokenizer-key.lnst")).unwrap();
    let new_raw = std::fs::read(file).unwrap();
    assert_eq!(new_raw[..20], old_raw[..20], "magic, version 1, k, vocab, temperature");
    assert_eq!(new_raw[24..40], old_raw[24..40], "n_docs, n_positions");
    let old = SoftFile::from_bytes(old_raw.clone()).unwrap();
    let mut meta = new.meta.clone();
    assert!(meta.as_object_mut().unwrap().remove("tokenizer_sha256").is_some());
    assert_eq!(meta, old.meta);
    assert_eq!(new.doc_index_bytes(), old.doc_index_bytes());
    let n = old.n_positions;
    assert_eq!((new.n_positions, new.k), (n, old.k));
    assert_eq!(new.input_ids(0, n), old.input_ids(0, n));
    assert_eq!(new.target_ids(0, n), old.target_ids(0, n));
    assert!(close(&new.target_lp(0, n), &old.target_lp(0, n)) && close(&new.entropy(0, n), &old.entropy(0, n)));
    assert!((0..n).all(|p| close(&new.position(p).topk_lp, &old.position(p).topk_lp)));

    // without a tokenizer to name, the head is byte for byte what the previous writer wrote
    let ds = tachibana::eval::data::load(&tiny_soft_spec().dataset, Some(&t.root), Some(&t.tok)).unwrap();
    let dir_none = tmp("soft-tok-none");
    let rn = run_soft_on(&t.models, &ds, &tiny_soft_spec(), &dir_none, &no_cancel(), &mut |_| {}).unwrap();
    assert_eq!(rn.tokenizer_sha256, None);
    let none_raw = std::fs::read(&lnst_files(&dir_none)[0]).unwrap();
    assert!(lnst_head(&none_raw) == lnst_head(&old_raw), "no hash: header, meta and document index unchanged");
    assert_eq!(none_raw.len(), old_raw.len());
    assert!(!std::fs::read_to_string(dir_none.join("manifest.json")).unwrap().contains("tokenizer_sha256"));

    // the hash is part of a run's identity: files of a run under another tokenizer are not resumed
    let err = run_soft_tok(&t.models, &ds, &tiny_soft_spec(), Some(&"0".repeat(64)), &dir, &no_cancel(), &mut |_| {}).unwrap_err();
    assert!(err.to_string().contains("different soft-target run"), "{err:#}");
    let err = run_soft_tok(&t.models, &ds, &tiny_soft_spec(), None, &dir, &no_cancel(), &mut |_| {}).unwrap_err();
    assert!(err.to_string().contains("different soft-target run"), "{err:#}");
    // only the form the trainer compares against is written
    for bad in ["abc".to_string(), want.to_uppercase()] {
        let err = run_soft_tok(&t.models, &ds, &tiny_soft_spec(), Some(&bad), &tmp("soft-tok-bad"), &no_cancel(), &mut |_| {}).unwrap_err();
        assert!(err.to_string().contains("64 lowercase hex"), "{err:#}");
    }

    // a root whose tokenizer file is not the tokenizer in use gives no hash rather than a wrong one
    let other_root = tmp("soft-tok-root");
    let other = other_tokenizer_same_size(&t, &other_root.join("tokenizers"));
    std::fs::rename(&other, other_root.join("tokenizers/lain16k.tok")).unwrap();
    assert_eq!(root_tokenizer_sha256(Some(&other_root), Some(&t.tok)), None);
    for d in [dir, dir_none, other_root, tmp("soft-tok-bad")] {
        let _ = std::fs::remove_dir_all(&d);
    }
}

#[test]
fn soft_old_v1_dump_without_a_tokenizer_hash_still_loads() {
    // written by the writer as it was before `tokenizer_sha256` existed
    let path = fixture("soft-v1-no-tokenizer-key.lnst");
    let f = SoftFile::open(&path).unwrap();
    assert_eq!((f.k, f.vocab, f.temperature, f.n_docs, f.n_positions), (4, 512, 1.5, 3, 77));
    assert_eq!(f.doc_ids(), vec!["wired", "memory", "navi_chat"]);
    assert!(f.meta.get("tokenizer_sha256").is_none());
    assert_eq!(f.tokenizer_sha256(), None);
    assert_eq!((0..3).map(|d| f.doc(d).n_positions).sum::<usize>(), 77);
    for p in 0..f.n_positions {
        let row = f.position(p);
        assert!(row.topk_lp.windows(2).all(|w| w[0] >= w[1]) && row.topk_lp.iter().all(|lp| lp.is_finite() && *lp <= 0.0));
        assert!(row.topk_ids.iter().all(|&i| (i as usize) < f.vocab) && row.entropy.is_finite() && row.target_lp <= 0.0);
    }

    // read against a tokenizer: nothing to compare but the vocabulary size, so it loads
    // (with any 512-piece tokenizer: that is the gap the hash closes for newer dumps)
    let t = tiny();
    let dir = tmp("soft-old");
    SoftFile::open_for(&path, &t.tok_path).unwrap();
    f.check_tokenizer(&t.tok_path).unwrap();
    f.check_tokenizer(&other_tokenizer_same_size(&t, &dir)).unwrap();
    f.check_tokenizer_sha256(&"0".repeat(64)).unwrap();
    // another vocabulary size is refused, hash or no hash
    let err = format!("{:#}", SoftFile::open_for(&path, &tokenizer_of_64(&dir)).err().unwrap());
    assert!(err.contains("dump vocabulary 512 does not match the 64-piece tokenizer"), "{err}");
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn soft_dump_read_against_another_tokenizer_of_the_same_size_is_refused() {
    let t = tiny();
    let dir = tmp("soft-other");
    run_soft(&t.models, Some(&t.tok), Some(&t.root), &tiny_soft_spec(), &dir, &no_cancel(), &mut |_| {}).unwrap();
    let file = lnst_files(&dir).remove(0);
    let other = other_tokenizer_same_size(&t, &dir.join("tok"));
    let (made, have) = (file_sha256(&t.tok_path), file_sha256(&other));

    // its own tokenizer: accepted
    let f = SoftFile::open_for(&file, &t.tok_path).unwrap();
    f.check_tokenizer_sha256(&made).unwrap();
    // same vocabulary size, different file: refused, naming both
    assert_eq!(f.vocab, Tokenizer::load(&other).unwrap().vocab_size());
    let err = format!("{:#}", SoftFile::open_for(&file, &other).err().unwrap());
    assert!(err.contains(&format!("dump was made with tokenizer {}", &made[..12])), "{err}");
    assert!(err.contains(&format!("is {}", &have[..12])) && err.contains("other.tok") && err.contains("vocabulary size (512) is the same"), "{err}");
    assert!(err.contains(file.file_name().unwrap().to_str().unwrap()), "the error names the dump: {err}");
    let err = f.check_tokenizer_sha256(&have).unwrap_err().to_string();
    assert!(err.contains(&made[..12]) && err.contains(&have[..12]), "{err}");
    // and another vocabulary size
    assert!(format!("{:#}", f.check_tokenizer(&tokenizer_of_64(&dir.join("tok"))).unwrap_err()).contains("does not match the 64-piece tokenizer"));
    // a plain `open` checks nothing about the tokenizer
    assert!(SoftFile::open(&file).is_ok());
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn soft_tokenizer_hash_of_the_real_root_is_its_tok_file() {
    let e = env_or_skip!();
    assert_eq!(root_tokenizer_sha256(Some(&e.root), Some(&e.tok)), Some(file_sha256(&e.tok_path)));
}

/// Printed, not asserted: `cargo test --test bulk throughput -- --ignored --nocapture`.
#[test]
#[ignore]
fn throughput_eight_workers() {
    let e = env_or_skip!();
    let dir = tmp("throughput");
    let mut spec = bulk_spec(e, 0, 8);
    spec.grid.models = e.models.iter().map(|m| m.id.clone()).collect();
    spec.grid.seeds = (0..8).collect();
    spec.grid.max_tokens = 64;
    spec.grid.stop = "none".into();
    spec.per_token = false;
    spec.shard_records = 1000;
    let r = run_bulk(&ctx(e), &spec, &dir, &no_cancel(), &mut |_| {}).unwrap();
    println!("bulk runner, 8 workers, {} models: {} cells, {} tokens in {:.1}s = {:.0} tok/s", e.models.len(), r.cells_done, r.tokens_generated, r.seconds, r.tok_per_s);
    let ds = soft_dataset(e);
    let sdir = tmp("throughput-soft");
    let mut s = soft_spec(e, 8, 1.0);
    s.teachers = e.models.iter().map(|m| SideSpec { model: m.id.clone(), variant: n64() }).collect();
    let rs = run_soft_on(&e.models, &ds, &s, &sdir, &no_cancel(), &mut |_| {}).unwrap();
    println!("soft targets, 8 workers, {} teachers: {} positions in {:.1}s = {:.0} positions/s, {} bytes per teacher", s.teachers.len(), rs.positions_done, rs.seconds, rs.positions_per_s, rs.estimate.bytes_per_teacher);
    if std::env::var_os("LAIN_BULK_KEEP").is_some() {
        println!("kept: {} and {}", dir.display(), sdir.display());
    } else {
        let _ = (std::fs::remove_dir_all(&dir), std::fs::remove_dir_all(&sdir));
    }
}
