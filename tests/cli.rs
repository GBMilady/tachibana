//! The CLI over the operations layer, against the hermetic `tests/fixtures/root_tiny` root:
//! every op is reachable, the short forms keep their flags, exit codes are 0 / 1 / 2, and
//! the `eval` op agrees exactly with the engine it wraps.

use tachibana::eval;
use tachibana::model::QuantMode;
use tachibana::ops::{self, Ctx, JobCtl};
use serde_json::{json, Value};
use std::path::{Path, PathBuf};
use std::process::{Command, Output};
use std::sync::atomic::AtomicBool;

const BIN: &str = env!("CARGO_BIN_EXE_tachibana");

fn root() -> String {
    format!("{}/tests/fixtures/root_tiny", env!("CARGO_MANIFEST_DIR"))
}

fn temp(tag: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("lain-eval-cli-{tag}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

/// The binary on the fixture root, with the memory guard switched off by its documented
/// variable: what these tests prove does not depend on how much memory the machine has free
/// (the guard itself is tested below, on a child whose governor is starved on purpose).
fn run(args: &[&str]) -> Output {
    Command::new(BIN).args(["--root", &root()]).args(args).env("TACHIBANA_MEM_GUARD", "off").output().unwrap()
}

fn ok(args: &[&str]) -> String {
    let o = run(args);
    assert!(o.status.success(), "{args:?} exited {:?}: {}", o.status.code(), String::from_utf8_lossy(&o.stderr));
    String::from_utf8_lossy(&o.stdout).into_owned()
}

fn code(args: &[&str]) -> i32 {
    run(args).status.code().unwrap_or(-1)
}

fn json_of(args: &[&str]) -> Value {
    let out = ok(args);
    serde_json::from_str(&out).unwrap_or_else(|e| panic!("{args:?}: stdout is not one JSON object ({e}): {out}"))
}

#[test]
fn help_lists_every_operation_and_each_is_reachable() {
    let help = ok(&["--help"]);
    for op in ops::OPS {
        assert!(help.lines().any(|l| l.trim_start().starts_with(op.name)), "--help lists {}", op.name);
        // reachable both as a subcommand and through `call`; wrong arguments are a usage
        // error, an unknown command would say so
        // (an unknown flag and empty JSON arguments keep every op from doing work or writing)
        for args in [vec![op.name, "--no-such-flag"], vec!["call", op.name, "{}"]] {
            let o = run(&args);
            let err = String::from_utf8_lossy(&o.stderr);
            assert!(!err.contains("unknown command"), "{args:?}: {err}");
            assert!(matches!(o.status.code(), Some(0 | 1 | 2)), "{args:?}: exit {:?}", o.status.code());
        }
        let o = run(&[op.name, "--no-such-flag"]);
        assert!(o.status.code() == Some(2) && String::from_utf8_lossy(&o.stderr).contains("unknown flag"), "{}: a bad flag is a usage error naming the flags", op.name);
    }
    for short in ["list", "gen", "chat", "bench", "eval", "verify", "score", "mcp", "call"] {
        assert!(help.contains(short), "--help mentions {short}");
    }
    // the flags that say which settings a run reads, and that nothing else does
    for flag in ["--settings shared|FILE", "--profile NAME", "--no-settings", "--settings-write"] {
        assert!(help.contains(flag), "--help mentions {flag}");
    }
    assert!(help.contains("reads no settings file unless its own command line says so"));
}

#[test]
fn short_forms_keep_todays_flags() {
    let list = ok(&["list"]);
    assert!(list.contains("tiny-dense") && list.contains("tiny-moe") && list.contains("GEOMETRY"));

    let out = ok(&["gen", "--model", "tiny-dense", "--prompt", "The Wired is", "--temp", "0.5", "--top-p", "0.9", "--max", "8", "--seed", "1", "--qat"]);
    assert!(out.starts_with("The Wired is"));
    let again = ok(&["gen", "--model", "tiny-dense", "--prompt", "The Wired is", "--temp", "0.5", "--top-p", "0.9", "--max", "8", "--seed", "1", "--qat"]);
    assert_eq!(out, again, "a fixed seed repeats");
    let chat = ok(&["gen", "--model", "tiny-moe", "--chat", "--system", "SYS", "--prompt", "hi", "--max", "4", "--k", "1"]);
    assert!(chat.starts_with("<|sys|>SYS<|end|>\n<|user|>hi<|end|>\n<|lain|>"), "{chat}");

    let bench = ok(&["bench", "--model", "tiny-dense", "--tokens", "16", "--seed", "1", "--repeats", "1"]);
    assert!(bench.contains("gen tok/s") && bench.contains("tiny-dense") && bench.contains("N64-QAT"));

    let tmp = temp("short");
    let txt = tmp.join("doc.txt");
    std::fs::write(&txt, "The network is a place where memory and record blur together.").unwrap();
    let out = ok(&["eval", "--model", "tiny-dense", "--file", txt.to_str().unwrap(), "--out", tmp.to_str().unwrap(), "--no-builtin"]);
    assert!(out.contains("tiny-dense") && out.contains("report:"));
    let job_dir = std::fs::read_dir(&tmp).unwrap().flatten().map(|e| e.path()).find(|p| p.is_dir()).expect("<out>/<job_id>/");
    for f in ["status.json", "result.json", "report.md"] {
        assert!(job_dir.join(f).is_file(), "{f}");
    }
    let result: Value = serde_json::from_str(&std::fs::read_to_string(job_dir.join("result.json")).unwrap()).unwrap();
    assert_eq!(result["report"]["prompts"].as_array().unwrap().len(), 1, "--no-builtin leaves only the file");

    let script = tmp.join("turns.txt");
    std::fs::write(&script, "# a scripted turn, then a generated one\n> my name is Alice\n< <mood:smile>hello, Alice.<mem:like:tea=likes tea>\n> what do i like?\n").unwrap();
    let out = ok(&[
        "chat", "--model", "tiny-moe", "--script", script.to_str().unwrap(), "--ctx", "128", "--kv", "prefix", "--card", "compact", "--no-episodes", "--history", "2", "--reply", "16", "--stop", "eos", "--system", "SYS", "--prefill", "<mood:", "--temp", "0.7",
        "--top-p", "0.9", "--seed", "2", "--fp32", "--k", "1",
    ]);
    assert!(out.contains("#1 you  ▸ my name is Alice") && out.contains("[smile] hello, Alice."), "{out}");
    assert!(out.contains("likes tea") && out.contains("user \"Alice\""), "{out}");
    assert!(out.contains("#2 you  ▸ what do i like?") && out.contains("seed 2"), "{out}");
    let auto = ok(&["chat", "--model", "tiny-dense", "--auto", "2", "--reply", "8"]);
    assert!(auto.contains("#2 you"));
    assert!(!Path::new(&root()).join("reports").exists(), "nothing written under the models root");
}

#[test]
fn generic_flags_map_onto_arguments() {
    let g = json_of(&["generate", "--model", "tiny-dense", "--prompt", "hi", "--max-tokens", "4", "--per-token", "--fp32", "--seed", "9", "--json"]);
    assert_eq!(g["variant"]["quant"], "fp32");
    assert_eq!(g["tokens"].as_array().unwrap().len(), 4);
    assert_eq!(g["seed"], 9);
    assert_eq!(g["schema"], "lain-eval/generate/v1");
    let k = json_of(&["generate", "--model", "tiny-moe", "--prompt", "hi", "--max-tokens", "2", "--k", "4", "--json"]);
    assert_eq!(k["variant"], json!({"quant": "n64", "top_k": 4, "label": "N64-QAT k=4"}));
    let t = json_of(&["tokenize", "--ids", "0", "--ids", "4", "--json"]);
    assert_eq!(t["text"], "<|bos|><|lain|>");
    let t = json_of(&["tokenize", "--text", "<|lain|>", "--bos", "--json"]);
    assert_eq!(t["ids"], json!([0, 4]));
    let b = json_of(&["bench", "--model", "tiny-dense", "--prompt-tokens", "8", "--prompt-tokens", "16", "--new-tokens", "8", "--repeats", "2", "--warmup", "0", "--json"]);
    let rows = b["rows"].as_array().unwrap();
    assert_eq!(rows.len(), 4, "2 variants x 2 prompt lengths");
    assert!(rows.iter().all(|r| r["gen_tps"]["median"].as_f64().unwrap() > 0.0 && r["gen_tps"]["stddev"].is_number() && r["prime_tps"]["min"].is_number()));
    assert_eq!(rows[1]["prompt_tokens"], 16);
    assert_eq!(b["contended"], false);
    assert!(b["host"]["cores"].as_u64().unwrap() >= 1 && b["seed"] == 42);
    let c = json_of(&["compare", "--a", r#"{"model":"tiny-moe","variant":{"top_k":1}}"#, "--b", r#"{"model":"tiny-moe"}"#, "--prompt", "The Wired", "--max-tokens", "6", "--seed", "1", "--json"]);
    assert!(c["common"].as_u64().unwrap() > 0);
    let s = json_of(&["score", "--model", "tiny-dense", "--text", "The Wired is a network.", "--json"]);
    assert!(s["ce"].as_f64().unwrap() > 0.0 && s.get("tokens").is_none());
    let v = json_of(&["verify", "--json"]);
    assert_eq!(v["pass"], true);
    assert_eq!(v["models"].as_array().unwrap().len(), 2);
    let m = json_of(&["model_info", "--model", "tiny-moe", "--json"]);
    assert_eq!(m["native_top_k"], 2);
}

#[test]
fn exit_codes() {
    assert_eq!(code(&["list"]), 0);
    assert_eq!(code(&["verify"]), 0);
    // usage errors
    assert_eq!(code(&["no-such-command"]), 2);
    assert_eq!(code(&["generate", "--model", "tiny-dense"]), 2, "a missing argument");
    assert_eq!(code(&["generate", "--model", "tiny-dense", "--prompt", "x", "--no-such-flag", "1"]), 2);
    assert_eq!(code(&["generate", "--model", "tiny-dense", "--prompt", "x", "--max-tokens", "many"]), 2);
    assert_eq!(code(&["call", "generate", "{not json"]), 2);
    assert_eq!(code(&["call", "no_such_op", "{}"]), 2);
    assert_eq!(code(&["gen"]), 2);
    assert_eq!(code(&["generate", "--model", "tiny-moe", "--prompt", "x", "--k", "99"]), 2, "top_k out of range");
    assert_eq!(Command::new(BIN).args(["--root", "/no/such/models/root", "list"]).output().unwrap().status.code(), Some(2));
    // runtime failures
    let tmp = temp("codes");
    assert_eq!(code(&["eval", "--file", "/no/such/file.txt", "--out", tmp.to_str().unwrap()]), 1);
    assert_eq!(code(&["job_status", "--job-id", "nope"]), 1);
    assert_eq!(code(&["score", "--model", "tiny-dense", "--file", "/no/such/file.txt"]), 1);
    // --json keeps stdout to the result object, and errors off it
    let o = run(&["--json", "generate", "--model", "tiny-dense"]);
    assert!(o.stdout.is_empty() && !o.stderr.is_empty());
}

/// The `eval` op is a shell over `eval::eval_variant`: its numbers are the engine's, exactly.
#[test]
fn eval_op_equals_direct_eval_variant() {
    // (a machine with room for everything, whatever the real one has free)
    let roomy = tachibana::resources::Governor::new(std::sync::Arc::new(tachibana::resources::FixedProbe::machine(64 << 30, 32 << 30, 8)), Default::default(), None);
    let ctx = Ctx::open_with(PathBuf::from(root()), roomy).unwrap();
    let out = temp("inproc");
    let ctl = JobCtl::new(ops::new_job_id("eval"));
    let r = ops::run_op(&ctx, "eval", json!({"out_dir": out.display().to_string()}), &ctl).unwrap();
    let results = r["report"]["results"].as_array().unwrap();
    assert_eq!(results.len(), 2 + 3, "dense: fp32, n64; MoE (4 experts, native 2): fp32, n64, n64 k=4");
    let prompts = eval::load_builtin(&ctx.root).unwrap();
    let mut checked = 0;
    for e in ctx.select(&[]).unwrap() {
        let (_, model) = ctx.model(&e.id).unwrap();
        for v in eval::default_variants(&model) {
            let direct = eval::eval_variant(&model, Some(&e), &ctx.tok, &prompts, v, &AtomicBool::new(false), |_| {}).unwrap();
            let from_op = results.iter().find(|x| x["model_id"] == e.id.as_str() && x["variant"] == direct.variant.as_str()).unwrap_or_else(|| panic!("{} {}", e.id, direct.variant));
            assert_eq!(from_op["ce"].as_f64().unwrap().to_bits(), direct.ce.to_bits(), "{} {}", e.id, direct.variant);
            for (a, b) in from_op["prompts"].as_array().unwrap().iter().zip(&direct.prompts) {
                assert_eq!(a["ce"].as_f64().unwrap().to_bits(), b.ce.to_bits());
            }
            checked += 1;
        }
    }
    assert_eq!(checked, results.len());
    // requested variants replace the defaults; a top-k on a dense model collapses
    let ctl = JobCtl::new(ops::new_job_id("eval"));
    let r = ops::run_op(&ctx, "eval", json!({"out_dir": out.display().to_string(), "variants": [{"quant": "fp32"}, {"quant": "fp32", "top_k": 1}]}), &ctl).unwrap();
    let labels: Vec<(&str, &str)> = r["report"]["results"].as_array().unwrap().iter().map(|x| (x["model_id"].as_str().unwrap(), x["variant"].as_str().unwrap())).collect();
    assert_eq!(labels, [("tiny-dense", "FP32"), ("tiny-moe", "FP32"), ("tiny-moe", "FP32 k=1")]);
    // the score op follows the same rule as the suite
    let text = prompts[0].text.clone();
    let ctl = JobCtl::new("score");
    let s = ops::run_op(&ctx, "score", json!({"model": "tiny-dense", "text": text, "variant": {"quant": "fp32"}}), &ctl).unwrap();
    let (e, model) = ctx.model("tiny-dense").unwrap();
    let direct = eval::eval_variant(&model, Some(&e), &ctx.tok, &prompts[..1], eval::Variant { quant: QuantMode::FP32, top_k: None }, &AtomicBool::new(false), |_| {}).unwrap();
    assert_eq!(s["ce"].as_f64().unwrap().to_bits(), direct.ce.to_bits());
    // cancellation reaches a job op
    let ctl = JobCtl::new(ops::new_job_id("bench"));
    ctl.cancel.store(true, std::sync::atomic::Ordering::Relaxed);
    let err = ops::run_op(&ctx, "bench", json!({}), &ctl).unwrap_err();
    assert!(ops::is_cancelled(&err));
}

/// stdout belongs to the MCP transport: the library never prints to it.
#[test]
fn library_never_prints_to_stdout() {
    fn walk(dir: &Path, out: &mut Vec<PathBuf>) {
        for e in std::fs::read_dir(dir).unwrap().flatten() {
            let p = e.path();
            if p.is_dir() {
                if p.file_name().map(|n| n != "tui").unwrap_or(true) {
                    walk(&p, out);
                }
            } else if p.extension().map(|x| x == "rs").unwrap_or(false) && p.file_name().map(|n| n != "main.rs").unwrap_or(true) {
                out.push(p);
            }
        }
    }
    let mut files = Vec::new();
    walk(&Path::new(env!("CARGO_MANIFEST_DIR")).join("src"), &mut files);
    assert!(files.len() > 10);
    let mut hits = Vec::new();
    for f in files {
        for (n, line) in std::fs::read_to_string(&f).unwrap().lines().enumerate() {
            if line.trim_start().starts_with("//") {
                continue;
            }
            for needle in ["println!", "print!"] {
                let mut from = 0;
                while let Some(i) = line[from..].find(needle) {
                    let at = from + i;
                    // eprintln! / eprint! go to stderr and are fine
                    let before = line[..at].chars().next_back();
                    if before != Some('e') {
                        hits.push(format!("{}:{}: {}", f.display(), n + 1, line.trim()));
                    }
                    from = at + needle.len();
                }
            }
        }
    }
    hits.dedup();
    assert!(hits.is_empty(), "library code prints to stdout:\n{}", hits.join("\n"));
}

// ---- memory guard ----------------------------------------------------------------------------

/// A child process whose governor keeps an absurd headroom: every plan is short of memory,
/// so the refusal path runs on any machine. `guard` sets `TACHIBANA_MEM_GUARD`.
fn starved(args: &[&str], guard: Option<&str>) -> Output {
    let mut c = Command::new(BIN);
    c.args(args).env("TACHIBANA_MEM_HEADROOM_MB", "1000000000").env_remove("TACHIBANA_MEM_GUARD");
    if let Some(g) = guard {
        c.env("TACHIBANA_MEM_GUARD", g);
    }
    c.output().unwrap()
}

#[test]
fn memory_guard_refusal_is_exit_3_and_every_cli_scope_overrides_it() {
    let r = root();
    let gen = ["generate", "--model", "tiny-dense", "--prompt", "The Wired is", "--max-tokens", "4", "--seed", "1", "--json"];
    let with = |pre: &[&str], post: &[&str]| -> Vec<String> { ["--root", r.as_str()].iter().chain(pre).chain(gen.iter()).chain(post).map(|s| s.to_string()).collect() };
    let go = |pre: &[&str], post: &[&str], env: Option<&str>| {
        let a = with(pre, post);
        starved(&a.iter().map(|s| s.as_str()).collect::<Vec<_>>(), env)
    };
    // refused: exit code 3, and the structured refusal on stdout with --json
    let o = go(&[], &[], None);
    assert_eq!(o.status.code(), Some(3), "{}", String::from_utf8_lossy(&o.stderr));
    let v: Value = serde_json::from_slice(&o.stdout).unwrap();
    assert_eq!(v["error"], "resource_refused");
    assert!(v["assessment"]["shortfall_bytes"].as_u64().unwrap() > 0);
    assert_eq!(v["assessment"]["overrides"].as_array().unwrap().len(), 5);
    // without --json the reason and the overrides go to stderr
    let a: Vec<String> = with(&[], &[]).into_iter().filter(|x| x != "--json").collect();
    let o = starved(&a.iter().map(|s| s.as_str()).collect::<Vec<_>>(), None);
    assert_eq!(o.status.code(), Some(3));
    assert!(String::from_utf8_lossy(&o.stderr).contains("--mem-guard"));
    // invocation: the flag after the command
    let o = go(&[], &["--mem-guard", "off"], None);
    assert_eq!(o.status.code(), Some(0), "{}", String::from_utf8_lossy(&o.stderr));
    assert_eq!(serde_json::from_slice::<Value>(&o.stdout).unwrap()["generated"], 4);
    // warn: runs, and says so in the result
    let o = go(&[], &["--mem-guard", "warn"], None);
    assert_eq!(o.status.code(), Some(0));
    assert_eq!(serde_json::from_slice::<Value>(&o.stdout).unwrap()["resource_warning"]["policy_scope"], "invocation");
    // session: the flag before the command
    let o = go(&["--mem-guard", "off"], &[], None);
    assert_eq!(o.status.code(), Some(0), "{}", String::from_utf8_lossy(&o.stderr));
    // disabled completely: the environment
    let o = go(&[], &[], Some("off"));
    assert_eq!(o.status.code(), Some(0), "{}", String::from_utf8_lossy(&o.stderr));
    // the most specific scope wins in the other direction too
    let o = go(&[], &["--mem-guard", "enforce"], Some("off"));
    assert_eq!(o.status.code(), Some(3));
    assert_eq!(serde_json::from_slice::<Value>(&o.stdout).unwrap()["assessment"]["policy_scope"], "invocation");
    // a job op: the flag covers everything the job starts
    let bench = ["--root", r.as_str(), "bench", "--model", "tiny-dense", "--tokens", "4", "--repeats", "1", "--warmup", "0", "--json"];
    assert_eq!(starved(&bench, None).status.code(), Some(3));
    let mut b = bench.to_vec();
    b.extend(["--mem-guard", "off"]);
    assert_eq!(starved(&b, None).status.code(), Some(0));
    // a bad value is a usage error
    assert_eq!(go(&[], &["--mem-guard", "maybe"], None).status.code(), Some(2));
    assert_eq!(go(&["--mem-guard", "maybe"], &[], None).status.code(), Some(2));
}

#[test]
fn batch_lines_carry_their_own_mem_guard_and_a_process_policy_holds_until_exit() {
    let dir = temp("batch");
    let file = dir.join("batch.jsonl");
    let gen = |model: &str| json!({"model": model, "prompt": "The Wired is", "max_tokens": 4, "seed": 1});
    let lines = [
        json!({"op": "generate", "arguments": gen("tiny-dense")}),
        json!({"op": "generate", "arguments": gen("tiny-dense"), "mem_guard": "off"}),
        json!({"op": "generate", "arguments": gen("tiny-moe")}),
        json!({"op": "resources_policy", "arguments": {"scope": "process", "policy": "off"}}),
        json!({"op": "generate", "arguments": gen("tiny-moe")}),
        json!({"op": "resources", "arguments": {}}),
    ];
    std::fs::write(&file, lines.iter().map(|l| l.to_string()).collect::<Vec<_>>().join("\n")).unwrap();
    let o = starved(&["--root", &root(), "call", "--batch", file.to_str().unwrap()], None);
    assert_eq!(o.status.code(), Some(3), "the worst line decides the exit code: {}", String::from_utf8_lossy(&o.stderr));
    let out: Vec<Value> = String::from_utf8_lossy(&o.stdout).lines().map(|l| serde_json::from_str(l).unwrap()).collect();
    assert_eq!(out.len(), 6);
    assert_eq!(out[0]["error"], "resource_refused");
    assert_eq!(out[1]["ok"], true, "a mem_guard on the line covers that line");
    assert_eq!(out[2]["error"], "resource_refused", "and only that line");
    assert_eq!(out[3]["result"]["effective_scope"], "process");
    assert_eq!(out[4]["ok"], true, "the process policy holds for the lines after it");
    assert_eq!(out[5]["result"]["status"]["policy"]["process"], "off");
    let _ = std::fs::remove_dir_all(&dir);
}

fn copy_tree(from: &Path, to: &Path) {
    std::fs::create_dir_all(to).unwrap();
    for e in std::fs::read_dir(from).unwrap() {
        let e = e.unwrap();
        let dest = to.join(e.file_name());
        if e.file_type().unwrap().is_dir() {
            copy_tree(&e.path(), &dest);
        } else {
            std::fs::copy(e.path(), &dest).unwrap();
        }
    }
}

#[test]
fn flag_ops_write_where_they_are_told_and_default_to_the_root_only_from_flags() {
    let dir = temp("flags");
    let ledger = dir.join("ledger");
    let ls = ledger.to_str().unwrap();
    // a saved chat to flag (one CLI process is one session, so the chat is made here)
    let saved = dir.join("session.json");
    {
        let ctx = Ctx::open(PathBuf::from(root())).unwrap();
        let ctl = JobCtl::new("t");
        let o = ops::run_op(&ctx, "chat_open", json!({"model": "tiny-dense", "config": {"reply_cap": 8}, "seed": 3, "mem_guard": "off"}), &ctl).unwrap();
        ops::run_op(&ctx, "chat_send", json!({"session_id": o["session_id"], "user": "tell me about the wired"}), &ctl).unwrap();
        ops::run_op(&ctx, "chat_save", json!({"session_id": o["session_id"], "path": saved.to_str().unwrap()}), &ctl).unwrap();
    }
    let f = json_of(&["chat_flag", "--session-file", saved.to_str().unwrap(), "--model", "tiny-dense", "--scope", "reply", "--label", "bad", "--tags", "loop,flat", "--rating", "2", "--corrected-reply", "<mood:idle>the wired is here.", "--ledger", ls, "--json"]);
    assert_eq!(f["schema"], "lain-eval/chat_flag/v1");
    let flag = &f["report"]["flag"];
    assert_eq!((flag["source"].as_str(), flag["label"].as_str(), flag["scope"].as_str(), flag["model"].as_str()), (Some("cli"), Some("bad"), Some("reply"), Some("tiny-dense")));
    assert_eq!(flag["tags"], json!(["loop", "flat"]));
    assert_eq!(f["report"]["ledger"], ledger.join("flags.jsonl").to_str().unwrap());
    let l = json_of(&["flags_list", "--ledger", ls, "--label", "bad", "--json"]);
    assert_eq!(l["report"]["flags"].as_array().unwrap().len(), 1);
    let g = json_of(&["flags_get", "--ledger", ls, "--id", flag["id"].as_str().unwrap(), "--json"]);
    assert_eq!(g["report"]["corrected_reply"], "<mood:idle>the wired is here.");
    // the export goes to <ledger>/export unless --out says otherwise
    let e = json_of(&["flags_export", "--ledger", ls, "--json"]);
    assert_eq!(e["report"]["pairs"], 1, "the correction is a preference pair");
    assert!(ledger.join("export/pairs.simpo.jsonl").is_file());
    let out = dir.join("elsewhere");
    json_of(&["flags_export", "--ledger", ls, "--out", out.to_str().unwrap(), "--reward-temperature", "2", "--json"]);
    assert!(out.join("pairs.simpo.jsonl").is_file());
    // usage errors: a closed set, a missing required flag; `call` fills in no default
    assert_eq!(code(&["chat_flag", "--session-file", saved.to_str().unwrap(), "--scope", "page", "--label", "bad", "--ledger", ls]), 2);
    assert_eq!(code(&["flags_get", "--ledger", ls]), 2);
    assert_eq!(code(&["call", "flags_list", "{}"]), 2);
    assert_eq!(code(&["call", "flags_export", &json!({"ledger": ls}).to_string()]), 2);
    // the default ledger is <root>/flags: shown on a copy of the root, never on the fixture
    let own_root = dir.join("root");
    copy_tree(Path::new(&root()), &own_root);
    let at = |args: &[&str]| -> Value {
        let o = Command::new(BIN).args(["--root", own_root.to_str().unwrap()]).args(args).arg("--json").env("TACHIBANA_MEM_GUARD", "off").output().unwrap();
        assert!(o.status.success(), "{args:?}: {}", String::from_utf8_lossy(&o.stderr));
        serde_json::from_slice(&o.stdout).unwrap()
    };
    let w = at(&["chat_flag", "--session-file", saved.to_str().unwrap(), "--scope", "conversation", "--label", "good"]);
    assert_eq!(w["report"]["ledger"], own_root.join("flags/flags.jsonl").to_str().unwrap());
    assert_eq!(at(&["flags_list"])["report"]["records"], 1);
    assert!(own_root.join("flags/flags.jsonl").is_file());
    assert!(!Path::new(&root()).join("flags").exists(), "a flag was written under the fixture root");
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn shaped_arguments_are_given_as_json_flags() {
    // a tagged shape (anyOf) and a list of them are JSON on the command line
    let dir = temp("shapes");
    let s = json_of(&["suite", "--models", "tiny-dense", "--spec", r#"{"threads": 1, "datasets": [{"kind": "builtin"}]}"#, "--parallel-models", "2", "--json"]);
    assert_eq!(s["report"]["rows"][0]["model_id"], "tiny-dense");
    let m = json_of(&["precision_kv", "--models", "tiny-dense", "--datasets", r#"{"kind": "builtin"}"#, "--spec", r#"{"threads": 1, "bootstrap": {"resamples": 10}}"#, "--json"]);
    assert!(m["report"].is_object());
    // a report given as a path (a string) or inline (an object)
    let path = dir.join("suite.json");
    std::fs::write(&path, serde_json::to_string(&s).unwrap()).unwrap();
    let c = json_of(&["suite_compare", "--a", path.to_str().unwrap(), "--b", &serde_json::to_string(&s["report"]).unwrap(), "--json"]);
    assert!(c["report"].is_object());
    assert_eq!(code(&["precision_kv", "--models", "tiny-dense", "--datasets", "{not json"]), 2);
    let _ = std::fs::remove_dir_all(&dir);
}
