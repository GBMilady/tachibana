//! The MCP server, driven as a harness would: the built binary in `mcp` mode over piped
//! stdio, against the hermetic `tests/fixtures/root_tiny` root. Nothing is written outside
//! the system temp directory.

use serde_json::{json, Value};
use std::collections::HashMap;
use std::io::{BufRead, BufReader, Write};
use std::path::PathBuf;
use std::process::{Child, ChildStdin, Command, Stdio};
use std::sync::mpsc::{channel, Receiver};
use std::time::{Duration, Instant};

const BIN: &str = env!("CARGO_BIN_EXE_tachibana");
const MODERN: &str = "2026-07-28";

fn root() -> String {
    format!("{}/tests/fixtures/root_tiny", env!("CARGO_MANIFEST_DIR"))
}

fn temp(tag: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("lain-eval-mcp-{tag}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

struct Client {
    child: Child,
    stdin: Option<ChildStdin>,
    rx: Receiver<String>,
    stash: HashMap<String, Value>,
    next: u64,
    /// Send the per-request metadata of the 2026-07-28 revision.
    modern: bool,
}

impl Client {
    /// A server with the memory guard switched off by its documented variable: what these
    /// sessions prove does not depend on how much memory the machine has free. (The guard
    /// over MCP has its own test, on servers started with `start_env` and `start_with`.)
    fn start(modern: bool) -> Self {
        Self::start_env(modern, &[("TACHIBANA_MEM_GUARD", "off")])
    }

    /// As `start`, with extra environment for the server (its `env` block in `.mcp.json`).
    fn start_env(modern: bool, env: &[(&str, &str)]) -> Self {
        Self::start_with(modern, &[], env)
    }

    /// As `start_env`, with flags before the `mcp` command.
    fn start_with(modern: bool, flags: &[&str], env: &[(&str, &str)]) -> Self {
        let mut child = Command::new(BIN).args(["--root", &root()]).args(flags).arg("mcp").env_remove("TACHIBANA_MEM_GUARD").envs(env.iter().copied()).stdin(Stdio::piped()).stdout(Stdio::piped()).stderr(Stdio::null()).spawn().expect("spawn the mcp server");
        let stdin = child.stdin.take();
        let stdout = child.stdout.take().unwrap();
        let (tx, rx) = channel();
        std::thread::spawn(move || {
            for line in BufReader::new(stdout).lines() {
                let Ok(line) = line else { break };
                if tx.send(line).is_err() {
                    break;
                }
            }
        });
        Self { child, stdin, rx, stash: HashMap::new(), next: 1, modern }
    }

    fn write_line(&mut self, line: &str) {
        let w = self.stdin.as_mut().unwrap();
        writeln!(w, "{line}").unwrap();
        w.flush().unwrap();
    }

    fn meta(&self) -> Value {
        json!({"io.modelcontextprotocol/protocolVersion": MODERN, "io.modelcontextprotocol/clientCapabilities": {}, "io.modelcontextprotocol/clientInfo": {"name": "tests", "version": "0"}})
    }

    /// Sends a request and returns its ID without waiting for the answer.
    fn send(&mut self, method: &str, mut params: Value) -> u64 {
        let id = self.next;
        self.next += 1;
        if self.modern {
            params["_meta"] = self.meta();
        }
        self.write_line(&json!({"jsonrpc": "2.0", "id": id, "method": method, "params": params}).to_string());
        id
    }

    /// The next message from the server; every line must be one JSON-RPC message.
    fn read(&mut self, timeout: Duration) -> Option<Value> {
        let line = self.rx.recv_timeout(timeout).ok()?;
        let v: Value = serde_json::from_str(&line).unwrap_or_else(|e| panic!("stdout line is not JSON ({e}): {line}"));
        assert_eq!(v["jsonrpc"], "2.0", "not a JSON-RPC message: {line}");
        assert!(v.get("result").is_some() || v.get("error").is_some(), "neither result nor error: {line}");
        Some(v)
    }

    fn wait(&mut self, id: u64, timeout: Duration) -> Value {
        let key = id.to_string();
        let deadline = Instant::now() + timeout;
        loop {
            if let Some(v) = self.stash.remove(&key) {
                return v;
            }
            let left = deadline.saturating_duration_since(Instant::now());
            let v = self.read(left).unwrap_or_else(|| panic!("no response to request {id} within {timeout:?}"));
            self.stash.insert(v.get("id").map(|i| i.to_string()).unwrap_or_else(|| "null".into()), v);
        }
    }

    fn request(&mut self, method: &str, params: Value) -> Value {
        let id = self.send(method, params);
        self.wait(id, Duration::from_secs(120))
    }

    /// Calls a tool: `Ok(structuredContent)`, or `Err(text)` for a tool execution error.
    fn tool(&mut self, name: &str, arguments: Value) -> Result<Value, String> {
        let r = self.request("tools/call", json!({"name": name, "arguments": arguments}));
        let res = r.get("result").unwrap_or_else(|| panic!("{name}: protocol error {r}"));
        let text = res["content"][0]["text"].as_str().unwrap_or("").to_string();
        if res["isError"] == json!(true) {
            return Err(text);
        }
        let sc = res["structuredContent"].clone();
        assert_eq!(serde_json::from_str::<Value>(&text).unwrap(), sc, "{name}: the text block is the structured content serialized");
        if self.modern {
            assert_eq!(res["resultType"], "complete");
        }
        Ok(sc)
    }

    /// Polls a job with long polls until it has finished.
    fn finish_job(&mut self, job_id: &str) -> Value {
        let t0 = Instant::now();
        loop {
            let s = self.tool("job_status", json!({"job_id": job_id, "wait_ms": 5000})).unwrap();
            if matches!(s["state"].as_str(), Some("done" | "failed" | "cancelled")) {
                return s;
            }
            assert!(t0.elapsed() < Duration::from_secs(180), "job {job_id} did not finish: {s}");
        }
    }

    /// Closes stdin and returns the exit code.
    fn close(mut self) -> i32 {
        drop(self.stdin.take());
        let t0 = Instant::now();
        loop {
            if let Some(st) = self.child.try_wait().unwrap() {
                return st.code().unwrap_or(-1);
            }
            if t0.elapsed() > Duration::from_secs(10) {
                let _ = self.child.kill();
                panic!("the server did not exit after end of input");
            }
            std::thread::sleep(Duration::from_millis(20));
        }
    }
}

fn strip_timing(v: &mut Value) {
    const TIMING: [&str; 4] = ["generated_utc", "mac_tps", "prime_ms", "elapsed_s"];
    match v {
        Value::Object(o) => {
            for k in TIMING {
                o.remove(k);
            }
            o.values_mut().for_each(strip_timing);
        }
        Value::Array(a) => a.iter_mut().for_each(strip_timing),
        _ => {}
    }
}

fn cli_json(args: &[&str]) -> Value {
    let out = Command::new(BIN).args(["--root", &root()]).args(args).arg("--json").env("TACHIBANA_MEM_GUARD", "off").output().unwrap();
    assert!(out.status.success(), "{args:?}: {}", String::from_utf8_lossy(&out.stderr));
    serde_json::from_slice(&out.stdout).unwrap_or_else(|e| panic!("{args:?}: stdout is not one JSON object: {e}"))
}

#[test]
fn modern_session_end_to_end() {
    let mut c = Client::start(true);

    // discovery replaces the handshake in 2026-07-28
    let d = c.request("server/discover", json!({}));
    let res = &d["result"];
    assert_eq!(res["resultType"], "complete");
    assert!(res["supportedVersions"].as_array().unwrap().contains(&json!(MODERN)));
    assert!(res["capabilities"]["tools"].is_object());
    assert!(res["ttlMs"].is_number() && res["cacheScope"].is_string());
    assert_eq!(res["_meta"]["io.modelcontextprotocol/serverInfo"]["name"], "tachibana");

    // the tool list is the ops registry
    let l = c.request("tools/list", json!({}));
    let tools = l["result"]["tools"].as_array().unwrap().clone();
    let names: Vec<&str> = tools.iter().map(|t| t["name"].as_str().unwrap()).collect();
    let ops: Vec<&str> = tachibana::ops::OPS.iter().map(|o| o.name).collect();
    assert_eq!(names, ops, "tools/list is generated from ops::OPS, in order");
    for t in &tools {
        assert_eq!(t["inputSchema"]["type"], "object", "{}", t["name"]);
        assert!(t["description"].as_str().map(|d| !d.is_empty()).unwrap_or(false));
    }
    assert_eq!(l["result"]["resultType"], "complete");

    // models
    let m = c.tool("models", json!({})).unwrap();
    let ids: Vec<&str> = m["models"].as_array().unwrap().iter().map(|x| x["id"].as_str().unwrap()).collect();
    assert_eq!(ids, ["tiny-dense", "tiny-moe"]);
    assert_eq!(m["tokenizer"]["vocab_size"], 512);
    assert_eq!(m["schema"], "lain-eval/models/v1");
    assert!(m["models"][0]["support"]["status"] == "ok" && m["models"][1]["native_top_k"] == 2);
    let info = c.tool("model_info", json!({"model": "tiny-moe"})).unwrap();
    assert_eq!(info["weights_sha256"].as_str().unwrap().len(), 64);
    assert!(info["config"]["dim"].is_number() && info["quant_summary"].is_string());
    // a model reference may be a directory
    let by_dir = c.tool("model_info", json!({"model": format!("{}/models/tiny-dense", root())})).unwrap();
    assert_eq!(by_dir["id"], "tiny-dense");

    // tokenizer round trip
    let t = c.tool("tokenize", json!({"text": "<|lain|>hi <mood:blush>", "bos": true})).unwrap();
    let tok_ids = t["ids"].as_array().unwrap().clone();
    assert_eq!((tok_ids[0].as_u64(), tok_ids[1].as_u64()), (Some(0), Some(4)));
    let back = c.tool("tokenize", json!({"ids": tok_ids})).unwrap();
    assert_eq!(back["text"], "<|bos|><|lain|>hi <mood:blush>");

    // one seed, one text; a seed left out is drawn and returned
    let g = json!({"model": "tiny-dense", "prompt": "The Wired is", "max_tokens": 24, "seed": 5, "per_token": true});
    let a = c.tool("generate", g.clone()).unwrap();
    let b = c.tool("generate", g).unwrap();
    assert_eq!(a["text"], b["text"]);
    assert_eq!(a["seed"], 5);
    assert_eq!(a["tokens"].as_array().unwrap().len() as u64, a["generated"].as_u64().unwrap());
    assert!(a["tokens"][0]["logprob"].as_f64().unwrap() < 0.0);
    assert_eq!(a["provenance"]["models"][0]["weights_sha256"].as_str().unwrap().len(), 64);
    assert_eq!(a["provenance"]["tokenizer"]["sha256"], m["tokenizer"]["sha256"]);
    let r1 = c.tool("generate", json!({"model": "tiny-dense", "prompt": "x", "max_tokens": 4})).unwrap();
    assert!(r1["seed"].is_u64(), "a drawn seed is returned");
    let fp = c.tool("generate", json!({"model": "tiny-moe", "prompt": "x", "max_tokens": 4, "seed": 1, "variant": {"quant": "fp32", "top_k": 4}})).unwrap();
    assert_eq!(fp["variant"], json!({"quant": "fp32", "top_k": 4, "label": "FP32 k=4"}));

    // compare, score, verify
    let cmp = c.tool("compare", json!({"a": {"model": "tiny-moe", "variant": {"top_k": 1}}, "b": {"model": "tiny-moe", "variant": {"top_k": 4}}, "prompt": "The Wired", "max_tokens": 12, "seed": 2})).unwrap();
    assert!(cmp["common"].as_u64().unwrap() > 0 && cmp["a"]["text"].is_string() && cmp["b"]["tokens"].is_array());
    let sc = c.tool("score", json!({"model": "tiny-dense", "text": "The Wired is a network.", "per_token": true})).unwrap();
    assert_eq!(sc["tokens"].as_array().unwrap().len() as u64, sc["tokens_scored"].as_u64().unwrap());
    assert!((sc["ppl"].as_f64().unwrap() - sc["ce"].as_f64().unwrap().exp()).abs() < 1e-9);
    let v = c.tool("verify", json!({"models": ["tiny-dense"]})).unwrap();
    let fp32 = v["models"][0]["variants"].as_array().unwrap().iter().find(|x| x["variant"] == "fp32").unwrap().clone();
    assert_eq!(fp32["pass"], true, "{fp32}");

    // eval: a job with an explicit out_dir, polled to done; files only there
    assert!(c.tool("eval", json!({"models": ["tiny-dense"]})).unwrap_err().contains("out_dir"), "the server has no default write location");
    let out = temp("eval");
    let j = c.tool("eval", json!({"models": ["tiny-dense"], "out_dir": out.display().to_string(), "label": "ckpt-1"})).unwrap();
    let job_id = j["job_id"].as_str().unwrap().to_string();
    assert!(job_id.starts_with("eval-"), "{job_id}");
    assert!(matches!(j["state"].as_str(), Some("queued" | "running" | "done")));
    let done = c.finish_job(&job_id);
    assert_eq!(done["state"], "done", "{done}");
    assert!(done["progress"]["total"].as_u64().unwrap() > 0);
    let result = &done["result"];
    assert_eq!(result["label"], "ckpt-1");
    assert_eq!(result["report"]["results"].as_array().unwrap().len(), 2, "fp32 and n64 for a dense model");
    let dir = out.join(&job_id);
    for f in ["status.json", "result.json", "report.md"] {
        assert!(dir.join(f).is_file(), "{f} under <out_dir>/<job_id>/");
    }
    let status: Value = serde_json::from_str(&std::fs::read_to_string(dir.join("status.json")).unwrap()).unwrap();
    assert_eq!(status["state"], "done");
    assert!(!PathBuf::from(root()).join("reports").exists(), "nothing written under the models root");
    let listed = c.tool("jobs", json!({})).unwrap();
    assert!(listed["jobs"].as_array().unwrap().iter().any(|x| x["job_id"] == job_id.as_str() && x.get("result").is_none()));

    // a long bench is cancelled and reports it within 2 s
    let j = c.tool("bench", json!({"repeats": 1_000_000, "new_tokens": 64})).unwrap();
    let bench_id = j["job_id"].as_str().unwrap().to_string();
    std::thread::sleep(Duration::from_millis(150));
    // a long poll on the running job does not block another call
    let poll = c.send("tools/call", json!({"name": "job_status", "arguments": {"job_id": bench_id, "wait_ms": 4000}}));
    let t0 = Instant::now();
    let quick = c.tool("tokenize", json!({"text": "still answering"})).unwrap();
    assert!(quick["count"].as_u64().unwrap() > 0 && t0.elapsed() < Duration::from_millis(1500), "a call was served during a long poll ({:?})", t0.elapsed());
    let t0 = Instant::now();
    let cancelled = c.tool("job_cancel", json!({"job_id": bench_id})).unwrap();
    assert_eq!(cancelled["state"], "cancelled", "{cancelled}");
    assert!(t0.elapsed() < Duration::from_secs(2), "cancel took {:?}", t0.elapsed());
    let polled = c.wait(poll, Duration::from_secs(10));
    assert_eq!(polled["result"]["structuredContent"]["state"], "cancelled", "the long poll returns when the job ends");

    // a cancelled request gets no response; the server keeps serving
    let big = "the wired is a second layer of reality ".repeat(60_000);
    let slow = c.send("tools/call", json!({"name": "score", "arguments": {"model": "tiny-dense", "text": big}}));
    std::thread::sleep(Duration::from_millis(200));
    c.write_line(&json!({"jsonrpc": "2.0", "method": "notifications/cancelled", "params": {"requestId": slow, "reason": "test"}}).to_string());
    let pong = c.request("ping", json!({}));
    assert!(pong["result"].is_object());
    std::thread::sleep(Duration::from_millis(400));
    while let Some(v) = c.read(Duration::from_millis(50)) {
        assert_ne!(v["id"], json!(slow), "a cancelled request must not be answered");
    }

    // errors do not kill the server
    let r = c.request("tools/call", json!({"name": "no_such_tool", "arguments": {}}));
    assert_eq!(r["error"]["code"], -32602, "unknown tool is a protocol error: {r}");
    let r = c.request("tools/call", json!({"arguments": {}}));
    assert_eq!(r["error"]["code"], -32602);
    assert!(c.tool("generate", json!({"model": "tiny-dense"})).unwrap_err().contains("invalid arguments"), "a missing argument is a tool execution error");
    assert!(c.tool("generate", json!({"model": "tiny-dense", "prompt": "x", "bogus": 1})).unwrap_err().contains("bogus"));
    assert!(c.tool("generate", json!({"model": "nope", "prompt": "x"})).unwrap_err().contains("no model"));
    assert!(c.tool("job_status", json!({"job_id": "nope"})).is_err());
    let r = c.request("no/such/method", json!({}));
    assert_eq!(r["error"]["code"], -32601);
    c.write_line("{this is not json");
    let r = c.read(Duration::from_secs(5)).expect("a parse error response");
    assert_eq!(r["error"]["code"], -32700);
    assert!(r.get("id").is_none() || r["id"].is_null());
    // version negotiation: an unknown version is refused with the supported list
    c.write_line(&json!({"jsonrpc": "2.0", "id": "v1", "method": "tools/list", "params": {"_meta": {"io.modelcontextprotocol/protocolVersion": "1900-01-01", "io.modelcontextprotocol/clientCapabilities": {}}}}).to_string());
    let r = c.read(Duration::from_secs(5)).unwrap();
    assert_eq!(r["error"]["code"], -32022);
    assert!(r["error"]["data"]["supported"].as_array().unwrap().contains(&json!(MODERN)));
    // required per-request metadata
    c.write_line(&json!({"jsonrpc": "2.0", "id": "v2", "method": "tools/list", "params": {}}).to_string());
    assert_eq!(c.read(Duration::from_secs(5)).unwrap()["error"]["code"], -32602);
    c.write_line(&json!({"jsonrpc": "2.0", "id": "v3", "method": "tools/list", "params": {"_meta": {"io.modelcontextprotocol/protocolVersion": MODERN}}}).to_string());
    assert_eq!(c.read(Duration::from_secs(5)).unwrap()["error"]["code"], -32602);

    // a chat session: the tag protocol through a scripted reply, then a generated turn
    let o = c.tool("chat_open", json!({"model": "tiny-moe", "config": {"reply_cap": 16}, "seed": 3})).unwrap();
    let sid = o["session_id"].as_str().unwrap().to_string();
    assert_eq!(o["seq_len"], 128);
    assert_eq!(o["beyond_seq_len"], false);
    let t = c.tool("chat_send", json!({"session_id": sid, "user": "hello there", "scripted_reply": "<mood:blush>h-hi...<mem:name=Kirt><mem:like:n64=likes N64><rel:aff=+5,trust=+2>"})).unwrap();
    assert_eq!(t["visible"], "h-hi...");
    assert_eq!(t["mood"], "blush");
    assert!(t["raw"].as_str().unwrap().contains("<mem:name=Kirt>"));
    assert!(t["events"].as_array().unwrap().len() >= 3);
    let st = c.tool("chat_state", json!({"session_id": sid, "include": ["log", "transcript"]})).unwrap();
    assert_eq!(st["user_name"], "Kirt");
    assert_eq!(st["bond"]["affinity"], 5);
    assert!(st["memory"].as_array().unwrap().iter().any(|m| m["key"] == "n64" && m["text"] == "likes N64"));
    assert_eq!(st["transcript"].as_array().unwrap().len(), 1);
    let st = c.tool("chat_edit", json!({"session_id": sid, "op": "set_rel", "args": {"affinity": 50, "trust": 30}})).unwrap();
    assert_eq!(st["bond"]["affinity"], 50);
    let st = c.tool("chat_edit", json!({"session_id": sid, "op": "upsert_memory", "args": {"kind": "fact", "key": "cat", "text": "cat is named Mika", "pinned": true}})).unwrap();
    assert!(st["memory"].as_array().unwrap().iter().any(|m| m["key"] == "cat" && m["pinned"] == true));
    assert!(st["next_card"].as_str().unwrap().starts_with("[U:Kirt|B:"));
    let t = c.tool("chat_send", json!({"session_id": sid, "user": "what is my name?"})).unwrap();
    assert!(t["stats"]["generated"].as_u64().unwrap() > 0 && t["stats"]["seed"] == 3);
    assert!(t["card"].as_str().unwrap().contains("[U:Kirt|B:"), "{t}");
    assert!(t["n64_est"]["ttft_s"].is_number());
    let st = c.tool("chat_edit", json!({"session_id": sid, "op": "undo"})).unwrap();
    assert_eq!(st["turns"], 1);
    assert!(c.tool("chat_edit", json!({"session_id": sid, "op": "explode"})).is_err());
    let cl = c.tool("chat_close", json!({"session_id": sid})).unwrap();
    assert_eq!(cl["closed"], true);
    assert!(c.tool("chat_state", json!({"session_id": sid})).unwrap_err().contains("no chat session"));

    // chat_script: a whole conversation as one job
    let j = c.tool("chat_script", json!({"model": "tiny-dense", "config": {"reply_cap": 16}, "seed": 7, "wait_ms": 20000, "steps": [{"user": "my name is Alice", "scripted_reply": "<mood:smile>hello, Alice."}, {"user": "do you remember me?"}]})).unwrap();
    let done = if j["state"] == "done" { j } else { c.finish_job(j["job_id"].as_str().unwrap()) };
    assert_eq!(done["state"], "done", "{done}");
    assert_eq!(done["result"]["turns"].as_array().unwrap().len(), 2);
    assert_eq!(done["result"]["state"]["user_name"], "Alice");
    assert!(done["result"]["totals"]["generated"].as_u64().unwrap() > 0);

    // the CLI prints the same objects (timing aside)
    for (op, arguments) in [
        ("models", json!({})),
        ("tokenize", json!({"text": "<|lain|>hi <mood:blush>", "bos": true})),
        ("generate", json!({"model": "tiny-dense", "prompt": "The Wired is", "max_tokens": 16, "seed": 5, "per_token": true})),
        ("score", json!({"model": "tiny-moe", "text": "The Wired is a network.", "per_token": true, "variant": {"quant": "fp32"}})),
        // wave 3: multi-model forms and the new sync ops
        ("generate", json!({"models": [{"model": "tiny-dense"}, {"model": "tiny-moe", "variant": {"quant": "fp32"}}], "prompt": "The Wired is", "max_tokens": 8, "seed": 5})),
        ("compare", json!({"sides": [{"model": "tiny-dense"}, {"model": "tiny-moe"}, {"model": "tiny-moe", "variant": {"quant": "fp32"}}], "prompt": "The Wired is", "max_tokens": 8, "seed": 5})),
        ("score", json!({"models": ["tiny-dense", "tiny-moe"], "text": "The Wired is a network."})),
        ("probe_sites", json!({"model": "tiny-moe"})),
        ("trace_lens", json!({"model": "tiny-dense", "text": "The Wired is", "spec": {"k": 3}})),
        ("trace_dla", json!({"model": "tiny-moe", "text": "The Wired is"})),
        ("trace_attn", json!({"model": "tiny-dense", "text": "The Wired is"})),
        ("steer_fit", json!({"model": "tiny-dense", "pos_texts": ["The Wired is"], "neg_texts": ["Present day"], "spec": {"site": "resid_post.0", "quant": "fp32", "positions": {"kind": "last"}}})),
        ("latent_neighbors", json!({"model": "tiny-dense", "spec": tachibana::latent::neighbors::NeighborSpec { space: tachibana::latent::neighbors::Space::Embedding { projected: false }, query: tachibana::latent::neighbors::Query::Token { token: 5 }, metric: tachibana::latent::neighbors::Metric::Cosine, k: 3, quant: tachibana::model::QuantPlan::FP32, exclude_query: false }})),
        // Cart-LoRA: a run under an adapter, and token IDs scored as given
        ("generate", json!({"model": "tiny-dense", "prompt": "The Wired is", "max_tokens": 8, "seed": 5, "per_token": true, "adapter": lora_fixture("tiny__tiny-l1.int8.lnlr"), "adapter_scale": 1.5})),
        ("score", json!({"model": "tiny-dense", "ids": [22, 322, 137, 143, 224], "per_token": true, "adapter": lora_fixture("tiny__tiny-l1.fp32.lnlr")})),
        ("compare", json!({"a": {"model": "tiny-dense"}, "b": {"model": "tiny-dense", "adapter": lora_fixture("tiny__tiny-l1.fp32.lnlr")}, "prompt": "The Wired is", "max_tokens": 8, "seed": 5})),
    ] {
        let mut via_mcp = c.tool(op, arguments.clone()).unwrap();
        let mut via_cli = cli_json(&["call", op, &arguments.to_string()]);
        strip_timing(&mut via_mcp);
        strip_timing(&mut via_cli);
        assert_eq!(via_cli, via_mcp, "`call {op} --json` equals the MCP result");
    }

    // end of input: running work is cancelled and the server exits 0
    let j = c.tool("bench", json!({"repeats": 1_000_000})).unwrap();
    assert!(j["job_id"].is_string());
    assert_eq!(c.close(), 0);
}

#[test]
fn legacy_handshake_is_still_served() {
    let mut c = Client::start(false);
    // before initialize, a request without per-request metadata is refused
    let r = c.request("tools/list", json!({}));
    assert_eq!(r["error"]["code"], -32602);
    let init = c.request("initialize", json!({"protocolVersion": "2025-06-18", "capabilities": {}, "clientInfo": {"name": "tests", "version": "0"}}));
    let res = &init["result"];
    assert_eq!(res["protocolVersion"], "2025-06-18");
    assert!(res["capabilities"]["tools"].is_object());
    assert_eq!(res["serverInfo"]["name"], "tachibana");
    c.write_line(&json!({"jsonrpc": "2.0", "method": "notifications/initialized"}).to_string());
    assert!(c.request("ping", json!({}))["result"].is_object());
    let l = c.request("tools/list", json!({}));
    assert_eq!(l["result"]["tools"].as_array().unwrap().len(), tachibana::ops::OPS.len());
    let m = c.tool("models", json!({})).unwrap();
    assert_eq!(m["models"].as_array().unwrap().len(), 2);
    // an unknown legacy version negotiates down to one the server speaks
    let init = c.request("initialize", json!({"protocolVersion": "2030-01-01", "capabilities": {}}));
    assert_eq!(init["result"]["protocolVersion"], "2025-11-25");
    assert_eq!(c.close(), 0);
}

// ---- memory guard ----------------------------------------------------------------------------

/// The structured content of a tool error.
fn tool_error(c: &mut Client, name: &str, arguments: Value) -> Value {
    let r = c.request("tools/call", json!({"name": name, "arguments": arguments}));
    let res = &r["result"];
    assert_eq!(res["isError"], true, "{name}: expected a tool error: {r}");
    res["structuredContent"].clone()
}

#[test]
fn memory_guard_over_mcp_refuses_with_structured_content_and_each_scope_overrides() {
    // an absurd headroom makes every plan short of memory on any machine
    let starved = [("TACHIBANA_MEM_HEADROOM_MB", "1000000000")];
    let gen = |model: &str| json!({"model": model, "prompt": "The Wired is", "max_tokens": 4, "seed": 1});
    let mut c = Client::start_env(true, &starved);
    // every tool takes mem_guard
    let l = c.request("tools/list", json!({}));
    for t in l["result"]["tools"].as_array().unwrap() {
        assert_eq!(t["inputSchema"]["properties"]["mem_guard"]["enum"], json!(["enforce", "warn", "off"]), "{}", t["name"]);
    }
    // refused: a tool error whose structured content carries the numbers and the overrides
    let r = tool_error(&mut c, "generate", gen("tiny-dense"));
    assert_eq!(r["error"], "resource_refused");
    assert!(r["assessment"]["needed_bytes"].as_u64().unwrap() > 0);
    assert!(r["assessment"]["shortfall_bytes"].as_u64().unwrap() > 0);
    assert_eq!(r["assessment"]["overrides"].as_array().unwrap().len(), 5);
    // invocation
    assert_eq!(c.tool("generate", { let mut a = gen("tiny-dense"); a["mem_guard"] = json!("off"); a }).unwrap()["generated"], 4);
    assert_eq!(tool_error(&mut c, "generate", gen("tiny-moe"))["error"], "resource_refused");
    // a job that could never fit is refused at submit, the same way
    let bench = json!({"models": ["tiny-moe"], "new_tokens": 4, "repeats": 1, "warmup": 0, "seed": 1});
    assert_eq!(tool_error(&mut c, "bench", bench.clone())["error"], "resource_refused");
    // batch job: mem_guard is stored on the job and shown by job_status
    let j = c.tool("bench", { let mut a = bench.clone(); a["mem_guard"] = json!("off"); a["wait_ms"] = json!(20000); a }).unwrap();
    let done = c.finish_job(j["job_id"].as_str().unwrap());
    assert_eq!(done["state"], "done", "{done}");
    assert_eq!(done["mem_guard"], "off");
    c.tool("model_unload", json!({"all": true})).unwrap();
    // chat session: its own scope from chat_open to chat_close
    let o = c.tool("chat_open", json!({"model": "tiny-dense", "config": {"reply_cap": 16}, "mem_guard": "off"})).unwrap();
    let sid = o["session_id"].as_str().unwrap().to_string();
    assert!(c.tool("chat_send", json!({"session_id": sid, "user": "hello"})).is_ok());
    c.tool("chat_close", json!({"session_id": sid})).unwrap();
    c.tool("model_unload", json!({"all": true})).unwrap();
    // connection (session scope)
    let s = c.tool("resources_policy", json!({"scope": "session", "policy": "warn"})).unwrap();
    assert_eq!(s["effective_scope"], "session");
    let g = c.tool("generate", gen("tiny-moe")).unwrap();
    assert_eq!(g["resource_warning"]["policy_scope"], "session");
    c.tool("resources_policy", json!({"scope": "session", "policy": "clear"})).unwrap();
    c.tool("model_unload", json!({"all": true})).unwrap();
    assert_eq!(tool_error(&mut c, "generate", gen("tiny-moe"))["error"], "resource_refused");
    // until the process exits
    c.tool("resources_policy", json!({"scope": "process", "policy": "off"})).unwrap();
    assert_eq!(c.tool("generate", gen("tiny-moe")).unwrap()["generated"], 4);
    let st = c.tool("resources", json!({})).unwrap();
    assert_eq!(st["effective_policy"], "off");
    assert_eq!(st["effective_scope"], "process");
    assert_eq!(c.tool("models_loaded", json!({})).unwrap()["count"], 1);
    assert_eq!(c.close(), 0);

    // `--mem-guard P` before `mcp` is the policy the connection starts with
    let mut c = Client::start_with(true, &["--mem-guard", "warn"], &starved);
    assert_eq!(c.tool("generate", gen("tiny-dense")).unwrap()["resource_warning"]["policy_scope"], "session");
    c.tool("resources_policy", json!({"scope": "session", "policy": "enforce"})).unwrap();
    assert_eq!(tool_error(&mut c, "generate", gen("tiny-moe"))["error"], "resource_refused");
    assert_eq!(c.close(), 0);

    // disabled completely: the variable in the server's env block
    let mut c = Client::start_env(false, &[starved[0], ("TACHIBANA_MEM_GUARD", "off")]);
    c.request("initialize", json!({"protocolVersion": "2025-06-18", "capabilities": {}, "clientInfo": {"name": "tests", "version": "0"}}));
    assert_eq!(c.tool("generate", gen("tiny-dense")).unwrap()["generated"], 4);
    assert_eq!(c.tool("resources", json!({})).unwrap()["effective_scope"], "environment");
    assert_eq!(c.close(), 0);
}

#[test]
fn many_jobs_and_sessions_run_at_once_over_mcp() {
    let mut c = Client::start(true);
    // more chat sessions than the old cap of 16
    let ids: Vec<String> = (0..24).map(|i| c.tool("chat_open", json!({"model": if i % 2 == 0 { "tiny-dense" } else { "tiny-moe" }, "config": {"reply_cap": 16}})).unwrap()["session_id"].as_str().unwrap().to_string()).collect();
    // jobs overlap: several are running at the same moment
    let jobs: Vec<String> = (0..6)
        .map(|i| c.tool("bench", json!({"models": ["tiny-dense"], "new_tokens": 48, "prompt_tokens": [16], "repeats": 40, "warmup": 0, "seed": i})).unwrap()["job_id"].as_str().unwrap().to_string())
        .collect();
    let mut peak = 0;
    let t0 = Instant::now();
    loop {
        let l = c.tool("jobs", json!({})).unwrap();
        let states: Vec<&str> = l["jobs"].as_array().unwrap().iter().filter_map(|j| j["state"].as_str()).collect();
        peak = peak.max(states.iter().filter(|s| **s == "running").count());
        if states.iter().all(|s| matches!(*s, "done" | "failed" | "cancelled")) || peak >= 2 {
            break;
        }
        assert!(t0.elapsed() < Duration::from_secs(120));
    }
    assert!(peak >= 2, "jobs never ran side by side");
    for j in &jobs {
        let d = c.finish_job(j);
        assert_eq!(d["state"], "done", "{d}");
        assert_eq!(d["result"]["contended"], true, "a bench beside other work is marked, not prevented");
    }
    for id in &ids {
        assert_eq!(c.tool("chat_close", json!({"session_id": id})).unwrap()["closed"], true);
    }
    assert_eq!(c.close(), 0);
}

/// The first path at which two values differ.
fn first_diff(a: &Value, b: &Value, path: &str) -> Option<String> {
    match (a, b) {
        (Value::Object(x), Value::Object(y)) => x.keys().chain(y.keys()).find_map(|k| match (x.get(k), y.get(k)) {
            (Some(p), Some(q)) => first_diff(p, q, &format!("{path}.{k}")),
            _ => Some(format!("{path}.{k}: on one side only")),
        }),
        (Value::Array(x), Value::Array(y)) if x.len() == y.len() => x.iter().zip(y).enumerate().find_map(|(i, (p, q))| first_diff(p, q, &format!("{path}[{i}]"))),
        _ if a == b => None,
        _ => Some(format!("{path}: {a} vs {b}")),
    }
}

#[test]
fn schemas_come_from_the_registry_and_flag_ops_write_only_to_a_given_ledger() {
    let dir = temp("flags");
    let ledger = dir.join("ledger");
    let ls = ledger.to_str().unwrap();
    let mut c = Client::start(true);
    // every tool's inputSchema is the registry's schema for that op, unchanged
    let l = c.request("tools/list", json!({}));
    let tools = l["result"]["tools"].as_array().unwrap();
    assert_eq!(tools.len(), tachibana::ops::OPS.len());
    assert_eq!(tools.len(), 154, "the count in README.md and docs/mcp.md (the_docs_list_every_operation_of_the_registry reads both)");
    for (t, op) in tools.iter().zip(tachibana::ops::OPS) {
        assert_eq!(t["name"], op.name);
        // (a job op also takes the server's own `wait_ms`)
        let mut schema = t["inputSchema"].clone();
        if op.kind == tachibana::ops::OpKind::Job {
            assert!(schema["properties"].as_object_mut().unwrap().remove("wait_ms").is_some(), "{}", op.name);
        }
        let want = tachibana::ops::op_schema(op);
        assert!(schema == want, "{}: tools/list is not the registry's schema: {:?}", op.name, first_diff(&schema, &want, ""));
        assert_eq!(t["inputSchema"]["additionalProperties"], false, "{}", op.name);
        assert!(t["inputSchema"]["properties"]["mem_guard"]["enum"].is_array(), "{}", op.name);
    }
    let spec = &tools.iter().find(|t| t["name"] == "suite").unwrap()["inputSchema"]["properties"]["spec"];
    assert_eq!(spec["properties"]["mask"]["enum"], json!(["all", "lain_turns"]));
    assert_eq!(spec["properties"]["mask"]["default"], "all");
    assert_eq!(spec["properties"]["bootstrap"]["properties"]["resamples"]["default"], 1000);

    // a chat on the server, flagged: no ledger, no write
    let o = c.tool("chat_open", json!({"model": "tiny-dense", "config": {"reply_cap": 8}, "seed": 3})).unwrap();
    let id = o["session_id"].as_str().unwrap().to_string();
    c.tool("chat_send", json!({"session_id": id, "user": "tell me about the wired"})).unwrap();
    let e = c.tool("chat_flag", json!({"session_id": id, "scope": "reply", "label": "bad"})).unwrap_err();
    assert!(e.contains("ledger"), "{e}");
    let f = c.tool("chat_flag", json!({"session_id": id, "scope": "reply", "label": "bad", "tags": ["loop"], "corrected_reply": "<mood:idle>the wired is here.", "ledger": ls})).unwrap();
    assert_eq!(f["report"]["flag"]["source"], "mcp");
    assert_eq!(f["report"]["ledger"], ledger.join("flags.jsonl").to_str().unwrap());
    // a generation handed over explicitly, and an arena pick
    let g = c.tool("generate", json!({"models": [{"model": "tiny-dense"}, {"model": "tiny-moe"}], "prompt": "The Wired is", "max_tokens": 4, "seed": 5, "record": true})).unwrap();
    let slots: Vec<Value> = g["results"].as_array().unwrap().iter().map(|r| r["record"].clone()).collect();
    c.tool("flag_generation", json!({"generation": slots[0], "label": "good", "ledger": ls})).unwrap();
    c.tool("flag_arena", json!({"slots": slots, "winner": 1, "ledger": ls})).unwrap();
    assert!(c.tool("flag_arena", json!({"slots": slots, "winner": 1})).is_err());
    let list = c.tool("flags_list", json!({"ledger": ls})).unwrap();
    assert_eq!(list["report"]["records"], 3);
    assert!(c.tool("flags_list", json!({})).is_err(), "no default ledger over MCP");
    let got = c.tool("flags_get", json!({"ledger": ls, "id": f["report"]["flag"]["id"]})).unwrap();
    assert_eq!(got["report"]["kind"], "chat");
    // the export needs its directory too
    assert!(c.tool("flags_export", json!({"ledger": ls})).is_err(), "no default out_dir over MCP");
    let out = dir.join("export");
    let e = c.tool("flags_export", json!({"ledger": ls, "out_dir": out.to_str().unwrap()})).unwrap();
    assert_eq!(e["report"]["pairs"], 2, "a correction and an arena preference");
    assert!(out.join("pairs.simpo.jsonl").is_file());
    c.tool("chat_close", json!({"session_id": id})).unwrap();
    assert_eq!(c.close(), 0);
    assert!(!std::path::Path::new(&root()).join("flags").exists(), "a flag was written under the fixture root");
    let _ = std::fs::remove_dir_all(&dir);
}

// ---- Cart-LoRA adapters --------------------------------------------------------------------

/// A file of `tests/fixtures/lora`.
fn lora_fixture(name: &str) -> String {
    format!("{}/tests/fixtures/lora/{name}", env!("CARGO_MANIFEST_DIR"))
}

/// The PyTorch reference's dump for the `tiny-l1` adapter (`tools/gen_lora_fixtures.py`):
/// the token IDs it ran, and for one of its logit dumps the log-probability of each next
/// token, which is what `score {ids, per_token}` returns.
fn lora_reference(name: &str) -> (Vec<u32>, Vec<f64>) {
    use safetensors::SafeTensors;
    let bytes = std::fs::read(lora_fixture("tiny__tiny-l1.expect.safetensors")).unwrap();
    let st = SafeTensors::deserialize(&bytes).unwrap();
    let tokens: Vec<u32> = st.tensor("tokens").unwrap().data().chunks_exact(8).map(|b| i64::from_le_bytes(b.try_into().unwrap()) as u32).collect();
    let t = st.tensor(name).unwrap();
    let vocab = t.shape()[1];
    let flat: Vec<f32> = t.data().chunks_exact(4).map(|b| f32::from_le_bytes(b.try_into().unwrap())).collect();
    let logprobs = (0..tokens.len() - 1)
        .map(|j| {
            let row = &flat[j * vocab..(j + 1) * vocab];
            let max = row.iter().cloned().fold(f32::MIN, f32::max) as f64;
            let log_z = max + row.iter().map(|&l| (l as f64 - max).exp()).sum::<f64>().ln();
            row[tokens[j + 1] as usize] as f64 - log_z
        })
        .collect();
    (tokens, logprobs)
}

/// The acceptance run of the LoRA ops, as a harness would drive it: load a fixture adapter,
/// run with and without it, compare with what the reference computed, see it on the books,
/// unload it. `tiny-dense` of the hermetic root is the `tiny-l1` model the fixture is for.
#[test]
fn adapters_over_mcp_match_the_reference_and_are_on_the_books_until_unloaded() {
    let canonical = |p: &str| std::fs::canonicalize(p).unwrap().to_str().unwrap().to_string();
    let adapter_rows = |c: &mut Client| -> Vec<Value> { c.tool("resources", json!({})).unwrap()["status"]["reservations"].as_array().unwrap().iter().filter(|r| r["kind"] == "adapter").cloned().collect() };
    let books = |c: &mut Client| -> Value {
        let st = c.tool("resources", json!({})).unwrap()["status"].clone();
        json!({"reservations": st["reservations"], "by_kind": st["by_kind"], "reserved_bytes": st["reserved_bytes"]})
    };
    let mut c = Client::start(true);
    let l = c.request("tools/list", json!({}));
    let names: Vec<&str> = l["result"]["tools"].as_array().unwrap().iter().map(|t| t["name"].as_str().unwrap()).collect();
    for tool in ["adapter_load", "adapters", "adapter_unload", "adapter_route"] {
        assert!(names.contains(&tool), "{tool} is not a tool");
    }

    // the base model first: the books before any adapter
    let (tokens, want_base) = lora_reference("base_fp32");
    let (_, want_lora) = lora_reference("lora_fp32");
    let score = |c: &mut Client, adapter: Option<&str>| {
        let mut a = json!({"model": "tiny-dense", "ids": tokens, "per_token": true, "variant": {"quant": "fp32"}});
        if let Some(p) = adapter {
            a["adapter"] = json!(p);
        }
        c.tool("score", a).unwrap()
    };
    let logprobs = |v: &Value| -> Vec<f64> { v["tokens"].as_array().unwrap().iter().map(|t| t["logprob"].as_f64().unwrap()).collect() };
    let worst = |got: &[f64], want: &[f64]| got.iter().zip(want).map(|(g, w)| (g - w).abs()).fold(0.0, f64::max);
    let base = score(&mut c, None);
    assert!(base.get("adapter").is_none());
    let before = books(&mut c);
    assert!(adapter_rows(&mut c).is_empty());

    // load: the header, the governor reservation, the scratch figures
    let path = lora_fixture("tiny__tiny-l1.fp32.lnlr");
    let loaded = c.tool("adapter_load", json!({"path": path, "model": "tiny-dense"})).unwrap();
    assert_eq!(loaded["schema"], "lain-eval/adapter_load/v1");
    assert_eq!(loaded["already_loaded"], false);
    assert_eq!(loaded["compatible"]["ok"], true);
    let a = &loaded["adapter"];
    assert_eq!((a["name"].as_str(), a["weight_fmt"].as_str(), a["rank"].as_u64(), a["reference_checked"].as_bool()), (Some("tiny__tiny-l1"), Some("fp32"), Some(4), Some(true)));
    let file = std::fs::metadata(&path).unwrap().len();
    assert_eq!(a["scratch"]["as_loaded"], json!({"weight_fmt": "fp32", "payload_bytes": file - 160, "fits": true}));
    assert_eq!(a["scratch"]["limit_bytes"], 262_144);
    let resident = a["resident_bytes"].as_u64().unwrap();
    assert_eq!(a["reservation"], json!({"kind": "adapter", "key": canonical(&path), "bytes": resident, "resident": true, "holders": 1}));
    // `adapters` and `resources` show it
    let listed = c.tool("adapters", json!({})).unwrap();
    assert_eq!((listed["count"].as_u64(), listed["adapters"][0]["path"].as_str().map(str::to_string)), (Some(1), Some(canonical(&path))));
    let rows = adapter_rows(&mut c);
    assert_eq!(rows.len(), 1);
    assert_eq!((rows[0]["key"].as_str().map(str::to_string), rows[0]["bytes"].as_u64()), (Some(canonical(&path)), Some(resident)));

    // generate with and without it: the same seed, another distribution
    let gen = |c: &mut Client, extra: Value| {
        let mut a = json!({"model": "tiny-dense", "prompt": "The Wired is", "max_tokens": 16, "seed": 5, "per_token": true, "variant": {"quant": "fp32"}});
        for (k, v) in extra.as_object().unwrap() {
            a[k] = v.clone();
        }
        c.tool("generate", a).unwrap()
    };
    let g_base = gen(&mut c, json!({}));
    let g_lora = gen(&mut c, json!({"adapter": path}));
    assert!(g_base.get("adapter").is_none());
    assert_eq!((g_lora["adapter"]["name"].as_str(), g_lora["adapter"]["scale"].as_f64(), g_lora["adapter"]["reference_checked"].as_bool()), (Some("tiny__tiny-l1"), Some(1.0), Some(true)));
    assert_ne!(g_lora["tokens"][0]["logprob"], g_base["tokens"][0]["logprob"], "the adapter changed nothing");
    assert_ne!(g_lora["tokens"][0]["entropy"], g_base["tokens"][0]["entropy"]);
    assert_eq!(gen(&mut c, json!({"adapter": path, "adapter_scale": 0}))["tokens"], g_base["tokens"], "intensity 0 is the base model");

    // the reference's own tokens, scored: its logits with and without the adapter, at
    // every position (a logit error under the engine's 1e-3 moves a logprob by under 2e-3)
    let lora = score(&mut c, Some(&path));
    assert_eq!(lora["tokens_scored"], 39);
    let (w_base, w_lora) = (worst(&logprobs(&base), &want_base), worst(&logprobs(&lora), &want_lora));
    assert!(w_base < 2e-3 && w_lora < 2e-3, "against the reference: base {w_base:.3e}, adapter {w_lora:.3e}");
    assert!(worst(&logprobs(&lora), &want_base) > 0.05 && worst(&logprobs(&base), &want_lora) > 0.05, "with and without the adapter differ");
    assert_eq!(lora["adapter"]["reference_checked"], true);
    println!("over MCP, score {{ids}} against the reference: worst logprob error base {w_base:.2e}, adapter {w_lora:.2e}");

    // an INT8 or Q4_0 payload: computed, and labelled as never compared with the reference
    for fmt in ["int8", "q4_0"] {
        let q = lora_fixture(&format!("tiny__tiny-l1.{fmt}.lnlr"));
        let r = score(&mut c, Some(&q));
        assert_eq!((r["adapter"]["weight_fmt"].as_str(), r["adapter"]["reference_checked"].as_bool()), (Some(fmt), Some(false)));
        assert!(r["adapter"]["reference_note"].as_str().unwrap().contains("no PyTorch reference"), "{}", r["adapter"]);
        let g = gen(&mut c, json!({"adapter": q}));
        assert_eq!(g["adapter"]["reference_checked"], false);
        assert!(worst(&logprobs(&r), &want_base) > worst(&logprobs(&r), &want_lora), "{fmt} is nearer the FP32 adapter than the base model");
    }
    assert_eq!(c.tool("adapters", json!({})).unwrap()["count"], 3, "an adapter named by an op stays loaded");

    // the cartridge's scratch limit is a figure in the result, not a refusal
    let wide = c.tool("adapter_load", json!({"path": lora_fixture("real__A10-R2F-8L-Wide1600.adapter.safetensors")})).unwrap();
    assert_eq!(wide["adapter"]["scratch"]["fits"], json!({"fp32": false, "int8": false, "q4_0": false}));
    assert_eq!(wide["adapter"]["scratch"]["payload_bytes"]["int8"], 275_200);
    assert!(wide["adapter"]["scratch"]["note"].as_str().unwrap().contains("262144"));
    // an adapter for another model is a named error, in the text a client reads
    let e = c.tool("generate", json!({"model": "tiny-dense", "prompt": "x", "adapter": lora_fixture("real__A10-R2F-8L-Wide1600.adapter.safetensors")})).unwrap_err();
    assert!(e.starts_with("adapter_incompatible: ") && e.contains("tiny-dense"), "{e}");
    let e = c.tool("adapter_load", json!({"path": lora_fixture("tiny__tiny-l1.fp32.lnlr.delta.txt")})).unwrap_err();
    assert!(e.starts_with("adapter_invalid: "), "{e}");
    assert!(c.tool("generate", json!({"model": "tiny-dense", "prompt": "x", "adapter": path, "adapter_scale": 3})).unwrap_err().starts_with("invalid arguments"));

    // a chat under the adapter: every generated turn says so; chat_save says what it left out
    let o = c.tool("chat_open", json!({"model": "tiny-dense", "config": {"reply_cap": 8}, "seed": 3, "adapter": path, "adapter_scale": 1.5})).unwrap();
    let sid = o["session_id"].as_str().unwrap().to_string();
    assert_eq!((o["adapter"]["scale"].as_f64(), o["adapter"]["reference_checked"].as_bool()), (Some(1.5), Some(false)));
    let t = c.tool("chat_send", json!({"session_id": sid, "user": "tell me about the wired"})).unwrap();
    assert_eq!((t["adapter"]["name"].as_str(), t["adapter"]["reference_checked"].as_bool()), (Some("tiny__tiny-l1"), Some(false)));
    let e = c.tool("chat_edit", json!({"session_id": sid, "op": "set_adapter", "args": {"adapter_scale": 1}})).unwrap();
    assert_eq!(e["adapter"]["reference_checked"], true);
    let r = c.tool("chat_edit", json!({"session_id": sid, "op": "regenerate"})).unwrap();
    assert_eq!(r["turn"]["adapter"]["reference_checked"], true);
    let route = c.tool("adapter_route", json!({"prompt": "tell me about the Wired and my navi", "wired_sync": 50, "session_id": sid})).unwrap();
    assert_eq!((route["routed"]["index"].as_u64(), route["routed"]["score"].as_i64()), (Some(0), Some(31)));
    let dir = temp("lora");
    let saved = c.tool("chat_save", json!({"session_id": sid, "path": dir.join("session.json").to_str().unwrap()})).unwrap();
    assert_eq!(saved["adapter_saved"], false);
    assert!(saved["adapter_left_out"]["note"].as_str().unwrap().contains("no adapter field"));
    let in_use = c.tool("adapter_unload", json!({"path": path})).unwrap();
    assert_eq!(in_use["unloaded"].as_array().unwrap().len(), 0);
    assert!(in_use["in_use"][0]["users"].as_u64().unwrap() > 0, "a chat session holds it: {in_use}");
    c.tool("chat_close", json!({"session_id": sid})).unwrap();

    // unload: the books are what they were before the first adapter
    let u = c.tool("adapter_unload", json!({"path": path})).unwrap();
    assert_eq!(u["unloaded"].as_array().unwrap().len(), 1);
    let u = c.tool("adapter_unload", json!({"all": true})).unwrap();
    assert_eq!((u["unloaded"].as_array().unwrap().len(), u["in_use"].as_array().unwrap().len(), u["loaded"].as_u64()), (3, 0, Some(0)));
    assert!(adapter_rows(&mut c).is_empty());
    assert_eq!(books(&mut c), before, "adapter_unload returns the books to the prior state");
    assert_eq!(c.tool("adapters", json!({})).unwrap()["count"], 0);
    assert_eq!(c.close(), 0);
    let _ = std::fs::remove_dir_all(&dir);
}

// ---- the docs against the registry ---------------------------------------------------------------

fn doc(path: &str) -> String {
    let p = format!("{}/{path}", env!("CARGO_MANIFEST_DIR"));
    std::fs::read_to_string(&p).unwrap_or_else(|e| panic!("{p}: {e}"))
}

/// `docs/mcp.md` has one table row per operation of the registry, with its kind, and no
/// row for an operation that does not exist; `README.md` names every operation in its
/// group table; both give the registry's count. No doc gives the binary as a path under
/// the models root (the crate does not have to live there), says the TUI is outside the
/// memory governor, or says a wrapped tool has no op.
#[test]
fn the_docs_list_every_operation_of_the_registry() {
    use tachibana::ops::{OpKind, OPS};
    let (mcp, readme) = (doc("docs/mcp.md"), doc("README.md"));
    // rows of the op tables: "| `name` | sync | ..." / "| `name` | job | ..."
    let mut rows: Vec<(String, &str)> = Vec::new();
    for line in mcp.lines() {
        let Some(rest) = line.strip_prefix("| `") else { continue };
        let Some((name, rest)) = rest.split_once('`') else { continue };
        let kind = rest.trim_start_matches(" | ").split(' ').next().unwrap_or("");
        if kind == "sync" || kind == "job" {
            rows.push((name.to_string(), if kind == "job" { "job" } else { "sync" }));
        }
    }
    let registry: Vec<(String, &str)> = OPS.iter().map(|o| (o.name.to_string(), if o.kind == OpKind::Job { "job" } else { "sync" })).collect();
    for row in &rows {
        assert!(registry.contains(row), "docs/mcp.md has a row for {row:?}, which is not in the registry (or not of that kind)");
        assert_eq!(rows.iter().filter(|r| r.0 == row.0).count(), 1, "docs/mcp.md lists {} twice", row.0);
    }
    for op in &registry {
        assert!(rows.contains(op), "docs/mcp.md has no row for {op:?}");
    }
    let n = OPS.len();
    assert!(mcp.contains(&format!("That is {n} operations")), "docs/mcp.md gives the count");
    assert!(readme.contains(&format!("any of the {n} operations")) && readme.contains(&format!("The {n} operations")), "README.md gives the count");
    // the README's group table: every op once, between the table's header and its end
    let table: String = readme.lines().skip_while(|l| !l.starts_with("| Group | Operations |")).take_while(|l| l.starts_with('|')).collect::<Vec<_>>().join("\n");
    let named: Vec<&str> = table.split('`').skip(1).step_by(2).collect();
    for op in OPS {
        assert_eq!(named.iter().filter(|x| **x == op.name).count(), 1, "README.md's group table names {} once", op.name);
    }
    assert_eq!(named.len(), n, "and nothing that is not an op: {named:?}");

    // what this wave made false. The old count, the old binary path and "the TUI is
    // outside the governor" are looked for in every doc; the "no op yet" phrases only in
    // the docs this check was written with (flag.md and lora.md have their own owners)
    let docs_dir = format!("{}/docs", env!("CARGO_MANIFEST_DIR"));
    let mut texts = vec![("README.md".to_string(), readme)];
    for e in std::fs::read_dir(&docs_dir).unwrap() {
        let path = e.unwrap().path();
        if path.extension().map(|x| x == "md").unwrap_or(false) {
            texts.push((format!("docs/{}", path.file_name().unwrap().to_string_lossy()), std::fs::read_to_string(&path).unwrap()));
        }
    }
    assert!(texts.len() >= 19, "{}", texts.len());
    let everywhere = [
        "68 operations",
        "LainModels",
        "The sessions of its views are not reserved",
        "not their KV caches",
        "does not go through `Ctx`",
        "logs warnings to stderr",
    ];
    let wiring = ["no CLI / MCP op yet", "Library only", "not yet reachable from the CLI", "not wired into the CLI", "is a later step", "is a later package", "wiring wave", "have no row in `src/tui/keymap.rs`"];
    // a machine path, spelled so that this file does not contain one
    let machine = [concat!("/", "Users", "/"), concat!("/", "Volumes", "/")];
    for (name, text) in &texts {
        let flat = text.split_whitespace().collect::<Vec<_>>().join(" ");
        for stale in everywhere {
            assert!(!flat.contains(stale), "{name} still says {stale:?}");
        }
        if name != "docs/flag.md" && name != "docs/lora.md" {
            for stale in wiring {
                assert!(!flat.contains(stale), "{name} still says {stale:?}");
            }
        }
        for m in machine {
            assert!(!flat.contains(m), "{name} has a machine path");
        }
    }
}

/// The server's `instructions` tell a model about adapters, and name no tool the registry
/// does not have.
#[test]
fn the_instructions_mention_adapters_and_only_name_tools_that_exist() {
    let mut c = Client::start(true);
    let d = c.request("server/discover", json!({}));
    let text = d["result"]["instructions"].as_str().unwrap().to_string();
    for op in ["adapter_load", "adapters", "adapter_unload", "adapter_route"] {
        assert!(text.contains(&format!("`{op}`")), "{op}: {text}");
    }
    assert!(text.contains("`adapter`") && text.contains("`adapter_scale`") && text.contains("`reference_checked`"), "{text}");
    // and that defaults may come from a settings profile, with the tool that shows which
    assert!(text.contains("defaults for arguments left out may come from a settings profile") && text.contains("`settings_get`"), "{text}");
    // every op-like name in backticks is an op, or an argument / field the text explains
    let ops: Vec<&str> = tachibana::ops::OPS.iter().map(|o| o.name).collect();
    let fields = ["models", "sides", "wait_ms", "state", "result", "out_dir", "spec", "report", "scripted_reply", "mem_guard", "adapter", "adapter_scale", "reference_checked"];
    for name in text.split('`').skip(1).step_by(2) {
        assert!(ops.contains(&name) || fields.contains(&name), "the instructions name `{name}`, which is neither an op nor a known argument");
    }
    // the legacy handshake carries the same text
    let mut legacy = Client::start(false);
    let init = legacy.request("initialize", json!({"protocolVersion": "2025-06-18", "capabilities": {}, "clientInfo": {"name": "tests", "version": "0"}}));
    assert_eq!(init["result"]["instructions"].as_str(), Some(text.as_str()));
}
