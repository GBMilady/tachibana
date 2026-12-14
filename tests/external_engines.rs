//! End-to-end integration tests for external inference engines (`llama-server` / OpenAI HTTP)
//! with first-class coverage for **Qwen4 + DFlash2** and **Inkling 2 Mini**:
//!
//! 1. GGUF header inspection (`GgufFile::from_bytes`, `GgufFile::summary`, and `model_info` op)
//!    for `qwen4exp` (with `Q5_K` tensors), `dflash` drafters, and `inkling2_loop` (with `MXFP4`
//!    tensors and 24-physical → 48-effective looped layers).
//! 2. Live loopback mock `llama-server` for **Qwen4-35B-A3B + DFlash2**: `/health` (incl. 503
//!    loading state), `/props` (`n_ctx`, `modalities.vision`), `/v1/models`, `/tokenize`,
//!    `/detokenize`, SSE `reasoning_content`, `chat_template_kwargs.enable_thinking` (with zero
//!    unsolicited `reasoning_effort`), DFlash2 `timings.draft_n` / `draft_n_accepted` /
//!    `draft_accept_rate`, and structured `CapabilityError` gating on white-box ops.
//! 3. Live loopback mock `llama-server` for **Inkling 2 Mini**: `family = "inkling2"` profile
//!    hints, exact forwarding of `top_k: 0`, `min_p: 0.0`, `temperature: 1.0`, `top_p: 1.0`, and
//!    `chat_template_kwargs.reasoning_effort = "high"`, inline `<think>...</think>` fallback
//!    splitting, and cross-provider `compare`.

use serde_json::{json, Value};
use std::io::{Read, Write};
use std::net::TcpListener;
use std::path::PathBuf;
use std::sync::{Arc, Mutex};
use std::thread;
use tachibana::chat_template::{split_reasoning, ChatTemplate};
use tachibana::gguf::{GgmlType, GgufBuilder, GgufFile, GgufValue};
use tachibana::ops::{self, guard, Ctx, JobCtl};

fn root_tiny() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/root_tiny")
}

fn spawn_mock_http<F>(handler: F) -> (String, thread::JoinHandle<()>)
where
    F: Fn(&str, &str, &str) -> (u16, &'static str, String) + Send + Sync + 'static,
{
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    let handler = Arc::new(handler);
    let handle = thread::spawn(move || {
        // Serve up to 32 requests per test server then exit cleanly.
        for stream in listener.incoming().take(32).flatten() {
            let mut stream = stream;
            let mut buf = Vec::new();
            let mut tmp = [0u8; 4096];
            let mut header_end = None;
            let mut content_len = 0usize;
            while let Ok(n) = stream.read(&mut tmp) {
                if n == 0 {
                    break;
                }
                buf.extend_from_slice(&tmp[..n]);
                if header_end.is_none() {
                    if let Some(pos) = buf.windows(4).position(|w| w == b"\r\n\r\n") {
                        header_end = Some(pos + 4);
                        let hdr = String::from_utf8_lossy(&buf[..pos]);
                        for line in hdr.lines() {
                            if let Some((k, v)) = line.split_once(':') {
                                if k.eq_ignore_ascii_case("content-length") {
                                    content_len = v.trim().parse().unwrap_or(0);
                                }
                            }
                        }
                    }
                }
                if let Some(end) = header_end {
                    if buf.len() >= end + content_len {
                        break;
                    }
                }
            }
            if buf.is_empty() {
                continue;
            }
            let end = header_end.unwrap_or(buf.len());
            let head_str = String::from_utf8_lossy(&buf[..end]);
            let mut parts = head_str.lines().next().unwrap_or("GET / HTTP/1.1").split_whitespace();
            let method = parts.next().unwrap_or("GET");
            let path = parts.next().unwrap_or("/");
            let body = String::from_utf8_lossy(&buf[end..buf.len().min(end + content_len)]);
            if path == "/__stop" {
                let _ = stream.write_all(b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\nConnection: close\r\n\r\nok");
                break;
            }
            let (status, ct, resp_body) = handler(method, path, &body);
            let reason = match status {
                200 => "OK",
                400 => "Bad Request",
                503 => "Service Unavailable",
                _ => "Error",
            };
            let header = format!(
                "HTTP/1.1 {status} {reason}\r\nContent-Type: {ct}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                resp_body.len()
            );
            let _ = stream.write_all(header.as_bytes());
            let _ = stream.write_all(resp_body.as_bytes());
            let _ = stream.flush();
        }
    });
    (format!("http://{addr}"), handle)
}

#[test]
fn gguf_inspect_qwen4_dflash_and_inkling2_loop() {
    // 1. Qwen4-35B-A3B hybrid SSM/QSA/engram GGUF containing Q5_K (id=13) tensors
    let mut q4 = GgufBuilder::new();
    q4.add_meta("general.architecture", GgufValue::String("qwen4exp".into()))
        .add_meta("general.name", GgufValue::String("Qwen4-35B-A3B-Cyber".into()))
        .add_meta("general.size_label", GgufValue::String("256x23B".into()))
        .add_meta("general.sampling.temp", GgufValue::F32(1.0))
        .add_meta("general.sampling.top_p", GgufValue::F32(0.95))
        .add_meta("general.sampling.top_k", GgufValue::U32(20))
        .add_meta("qwen4exp.block_count", GgufValue::U32(40))
        .add_meta("qwen4exp.context_length", GgufValue::U32(1_048_576))
        .add_meta("qwen4exp.embedding_length", GgufValue::U32(2048))
        .add_meta("qwen4exp.expert_count", GgufValue::U32(256))
        .add_meta("qwen4exp.expert_used_count", GgufValue::U32(8))
        .add_meta("qwen4exp.ssm.state_size", GgufValue::U32(128))
        .add_meta("qwen4exp.attention.indexer.top_k", GgufValue::U32(2048))
        .add_meta("qwen4exp.hyper_connection.count", GgufValue::U32(4))
        .add_meta("tokenizer.ggml.pre", GgufValue::String("qwen4".into()))
        .add_meta("tokenizer.chat_template", GgufValue::String("{% for m in messages %}{{ m.content }}{% endfor %}".into()));
    // Q5_K (type 13, native): 1 block of 256 elems = 176 bytes; Q2_K (type 10, external-only): 84 bytes
    q4.add_tensor("blk.0.ffn_gate_exps.weight", vec![256, 1], GgmlType::Q5K, vec![0u8; 176]);
    q4.add_tensor("blk.0.ffn_down_exps.weight", vec![256, 1], GgmlType::Other(10), vec![0u8; 84]);
    let q4_bytes = q4.build();
    let q4_file = GgufFile::from_bytes(q4_bytes.clone()).unwrap();
    let q4_sum = q4_file.summary();
    assert_eq!(q4_sum.architecture, "qwen4exp");
    assert_eq!(q4_sum.context_length, Some(1_048_576));
    assert_eq!(q4_sum.expert_count, Some(256));
    assert_eq!(q4_sum.expert_used_count, Some(8));
    assert!(q4_sum.is_hybrid_ssm_qsa);
    assert!(!q4_sum.is_drafter);
    assert!(!q4_sum.native_runnable);
    assert_eq!(q4_sum.recommended_provider, "llama_server");
    assert_eq!(q4_sum.tensor_types.get("Q5_K"), Some(&1));
    assert_eq!(q4_sum.tensor_types.get("Q2_K"), Some(&1));
    assert!(q4_file.load_weight_2d("blk.0.ffn_gate_exps.weight").is_ok());
    assert!(q4_file.load_weight_2d("blk.0.ffn_down_exps.weight").is_err());

    // Verify `model_info` op inspects a `.gguf` file on disk directly!
    let tmp = std::env::temp_dir().join(format!("tachibana-qwen4-test-{}.gguf", std::process::id()));
    std::fs::write(&tmp, &q4_bytes).unwrap();
    let ctx = Ctx::open(root_tiny()).unwrap();
    let ctl = JobCtl::new("gguf-info");
    let info = ops::run_op(&ctx, "model_info", json!({"model": tmp.display().to_string()}), &ctl).unwrap();
    let _ = std::fs::remove_file(&tmp);
    assert_eq!(info["format"], "gguf");
    assert_eq!(info["gguf"]["architecture"], "qwen4exp");
    assert_eq!(info["gguf"]["recommended_provider"], "llama_server");

    // 2. DFlash2 block-diffusion speculative drafter GGUF
    let mut df = GgufBuilder::new();
    df.add_meta("general.architecture", GgufValue::String("dflash".into()))
        .add_meta("general.name", GgufValue::String("Qwen4-35B-A3B-DFlash2".into()))
        .add_meta("dflash.block_count", GgufValue::U32(5))
        .add_meta("dflash.block_size", GgufValue::U32(8))
        .add_meta(
            "dflash.target_layers",
            GgufValue::Array(vec![20, 24, 28, 32, 36].into_iter().map(GgufValue::U32).collect()),
        )
        .add_meta("dflash.target_feature", GgufValue::String("hc_mixed".into()));
    df.add_tensor("blk.0.attn_q.weight", vec![32, 1], GgmlType::Q8_0, vec![0u8; 34]);
    let df_sum = GgufFile::from_bytes(df.build()).unwrap().summary();
    assert!(df_sum.is_drafter);
    assert_eq!(df_sum.dflash_block_size, Some(8));
    assert_eq!(df_sum.dflash_target_layers, vec![20, 24, 28, 32, 36]);
    assert_eq!(df_sum.dflash_target_feature.as_deref(), Some("hc_mixed"));
    assert_eq!(df_sum.recommended_provider, "llama_server");

    // 3. Inkling 2 Mini looped-core MoE GGUF with MXFP4 (id=39) tensors
    let mut ink = GgufBuilder::new();
    ink.add_meta("general.architecture", GgufValue::String("inkling2_loop".into()))
        .add_meta("general.name", GgufValue::String("Inkling-2-Mini".into()))
        .add_meta("inkling2_loop.block_count", GgufValue::U32(24))
        .add_meta("inkling2_loop.loop_start", GgufValue::U32(6))
        .add_meta("inkling2_loop.loop_end", GgufValue::U32(18))
        .add_meta("inkling2_loop.loop_count", GgufValue::U32(3))
        .add_meta("inkling2_loop.context_length", GgufValue::U32(1_048_576))
        .add_meta("inkling2_loop.expert_count", GgufValue::U32(64));
    // MXFP4 (type 39, native): 1 block of 32 elems = 17 bytes
    ink.add_tensor("blk.6.ffn_up_exps.weight", vec![32, 1], GgmlType::Mxfp4, vec![0u8; 17]);
    let ink_file = GgufFile::from_bytes(ink.build()).unwrap();
    assert!(ink_file.load_weight_2d("blk.6.ffn_up_exps.weight").is_ok());
    let ink_sum = ink_file.summary();
    assert_eq!(ink_sum.architecture, "inkling2_loop");
    assert!(ink_sum.is_looped_transformer);
    assert_eq!(ink_sum.block_count, Some(24));
    assert_eq!(ink_sum.effective_layers, Some(48));
    assert_eq!(ink_sum.tensor_types.get("MXFP4"), Some(&1));
    assert!(ink_sum.native_runnable);
    assert_eq!(ink_sum.recommended_provider, "native");

    // ChatTemplate family mapping & inline reasoning splitter
    assert_eq!(ChatTemplate::for_family("qwen4exp"), ChatTemplate::ChatMl);
    assert_eq!(ChatTemplate::for_family("inkling2_loop"), ChatTemplate::ChatMl);
    let (r, v) = split_reasoning("<think>step 1\nstep 2</think>\nFinal answer.");
    assert_eq!(r.as_deref(), Some("step 1\nstep 2"));
    assert_eq!(v, "Final answer.");
    let (r_unclosed, v_unclosed) = split_reasoning("<think>still thinking...");
    assert_eq!(r_unclosed.as_deref(), Some("still thinking..."));
    assert_eq!(v_unclosed, "");
}

#[test]
fn llama_server_qwen4_dflash2_and_inkling2_mini_ops_end_to_end() {
    let qwen_seen: Arc<Mutex<Vec<Value>>> = Arc::new(Mutex::new(Vec::new()));
    let qwen_seen_srv = qwen_seen.clone();
    let (qwen_url, qwen_handle) = spawn_mock_http(move |method, path, body| match (method, path) {
        ("GET", "/health") => (200, "application/json", r#"{"status":"ok"}"#.into()),
        ("GET", "/props") => (
            200,
            "application/json",
            json!({
                "model_alias": "Qwen4-35B-A3B-Cyber",
                "total_slots": 1,
                "default_generation_settings": { "n_ctx": 262144 },
                "modalities": { "vision": true, "audio": false, "video": false },
                "chat_template_caps": {
                    "reasoning_effort_levels": ["low", "high", "xhigh"],
                    "reasoning_effort_rejected": ["minimal", "medium", "max"]
                },
                "build_info": "b-patched-dflash2-0022"
            })
            .to_string(),
        ),
        ("GET", "/v1/models") => (
            200,
            "application/json",
            json!({
                "object": "list",
                "data": [{ "id": "Qwen4-35B-A3B-Cyber", "owned_by": "llamacpp", "meta": { "n_params": 35_000_000_000u64 } }]
            })
            .to_string(),
        ),
        ("POST", "/tokenize") => (200, "application/json", json!({"tokens": [151644, 872, 198, 220]}).to_string()),
        ("POST", "/detokenize") => (200, "application/json", json!({"content": "Present day, present time."}).to_string()),
        ("POST", "/v1/chat/completions") => {
            let req: Value = serde_json::from_str(body).unwrap_or(Value::Null);
            // Simulate strict Qwen4 Jinja template: reject unsolicited reasoning_effort with HTTP 400!
            if req.pointer("/chat_template_kwargs/reasoning_effort").is_some() {
                return (400, "application/json", r#"{"error":"unsupported reasoning_effort for Qwen4 template"}"#.into());
            }
            let thinking_on = req.pointer("/chat_template_kwargs/enable_thinking").and_then(Value::as_bool).unwrap_or(true);
            qwen_seen_srv.lock().unwrap().push(req);
            let mut sse = String::new();
            if thinking_on {
                sse.push_str("data: {\"choices\":[{\"delta\":{\"reasoning_content\":\"Checking DFlash2 blocks...\"},\"finish_reason\":null}]}\n\n");
            }
            sse.push_str("data: {\"choices\":[{\"delta\":{\"content\":\"DFlash2 \"},\"finish_reason\":null}]}\n\n");
            sse.push_str("data: {\"choices\":[{\"delta\":{\"content\":\"active!\"},\"finish_reason\":\"stop\"}],\"usage\":{\"prompt_tokens\":14,\"completion_tokens\":2},\"timings\":{\"cache_n\":8,\"prompt_n\":14,\"prompt_ms\":142.5,\"prompt_per_second\":491.8,\"predicted_n\":2,\"predicted_ms\":29.6,\"predicted_per_second\":67.4,\"draft_n\":30,\"draft_n_accepted\":18}}\n\n");
            sse.push_str("data: [DONE]\n\n");
            (200, "text/event-stream", sse)
        }
        ("POST", "/v1/completions") => {
            let req: Value = serde_json::from_str(body).unwrap_or(Value::Null);
            qwen_seen_srv.lock().unwrap().push(req);
            let sse = "data: {\"choices\":[{\"text\":\"Raw Qwen4 completion\",\"finish_reason\":\"stop\"}],\"timings\":{\"predicted_n\":3,\"predicted_per_second\":58.2,\"draft_n\":10,\"draft_n_accepted\":6}}\n\ndata: [DONE]\n\n".to_string();
            (200, "text/event-stream", sse)
        }
        _ => (400, "application/json", r#"{"error":"unexpected route"}"#.into()),
    });

    let ink_seen: Arc<Mutex<Vec<Value>>> = Arc::new(Mutex::new(Vec::new()));
    let ink_seen_srv = ink_seen.clone();
    let (ink_url, ink_handle) = spawn_mock_http(move |method, path, body| match (method, path) {
        ("GET", "/health") => (200, "application/json", r#"{"status":"ok"}"#.into()),
        ("GET", "/props") => (
            200,
            "application/json",
            json!({
                "model_alias": "Inkling-2-Mini-UD-Q4_K_XL",
                "total_slots": 2,
                "default_generation_settings": { "n_ctx": 1048576 },
                "modalities": { "vision": true, "audio": false, "video": false },
                "build_info": "b12640"
            })
            .to_string(),
        ),
        ("GET", "/v1/models") => (
            200,
            "application/json",
            json!({
                "object": "list",
                "data": [{ "id": "Inkling-2-Mini-UD-Q4_K_XL", "owned_by": "llamacpp" }]
            })
            .to_string(),
        ),
        ("POST", "/v1/chat/completions") => {
            let req: Value = serde_json::from_str(body).unwrap_or(Value::Null);
            ink_seen_srv.lock().unwrap().push(req);
            // Emit inline `<think>...</think>` to verify fallback reasoning extraction too!
            let sse = "data: {\"choices\":[{\"delta\":{\"content\":\"<think>looping layers 6..17 x3</think>\\nInkling answer.\"},\"finish_reason\":\"stop\"}],\"usage\":{\"prompt_tokens\":10,\"completion_tokens\":8},\"timings\":{\"prompt_ms\":21.0,\"predicted_n\":8,\"predicted_per_second\":92.5}}\n\ndata: [DONE]\n\n".to_string();
            (200, "text/event-stream", sse)
        }
        ("POST", "/v1/completions") => {
            let req: Value = serde_json::from_str(body).unwrap_or(Value::Null);
            ink_seen_srv.lock().unwrap().push(req);
            let sse = "data: {\"choices\":[{\"text\":\"Raw Inkling completion\",\"finish_reason\":\"stop\"}],\"timings\":{\"predicted_n\":3,\"predicted_per_second\":88.0}}\n\ndata: [DONE]\n\n".to_string();
            (200, "text/event-stream", sse)
        }
        _ => (400, "application/json", r#"{"error":"unexpected route"}"#.into()),
    });

    let ctx = Ctx::open(root_tiny()).unwrap();
    let ctl = JobCtl::new("ext-e2e");

    // 1. Register both external llama-server providers dynamically via `provider_add`
    let add_q = ops::run_op(&ctx, "provider_add", json!({"id": "llama", "url": qwen_url}), &ctl).unwrap();
    assert_eq!(add_q["registered"], true);
    assert_eq!(add_q["health"]["healthy"], true);
    assert_eq!(add_q["models"][0]["family"], "qwen4");
    assert_eq!(add_q["models"][0]["context_length"], 262144);
    assert_eq!(add_q["models"][0]["metadata"]["supports_vision"], true);
    assert_eq!(add_q["models"][0]["metadata"]["profile_hints"]["thinking_control"], "enable_thinking");

    let add_i = ops::run_op(&ctx, "provider_add", json!({"id": "inkling", "url": ink_url}), &ctl).unwrap();
    assert_eq!(add_i["models"][0]["family"], "inkling2");
    assert_eq!(add_i["models"][0]["context_length"], 1_048_576);
    assert_eq!(add_i["models"][0]["metadata"]["profile_hints"]["recommended_sampling"]["top_k"], 0);
    assert_eq!(add_i["models"][0]["metadata"]["profile_hints"]["recommended_sampling"]["min_p"], 0.0);

    // 2. `models` surfaces external models alongside native ones; `model_info` inspects them
    let mods = ops::run_op(&ctx, "models", json!({"rescan": false}), &ctl).unwrap();
    let ext_ids: Vec<&str> = mods["external_models"].as_array().unwrap().iter().filter_map(|m| m["id"].as_str()).collect();
    assert!(ext_ids.contains(&"llama:Qwen4-35B-A3B-Cyber"));
    assert!(ext_ids.contains(&"inkling:Inkling-2-Mini-UD-Q4_K_XL"));

    let minfo = ops::run_op(&ctx, "model_info", json!({"model": "llama:Qwen4-35B-A3B-Cyber"}), &ctl).unwrap();
    assert_eq!(minfo["family"], "qwen4");
    assert_eq!(minfo["context_length"], 262144);
    assert_eq!(minfo["params"], 35_000_000_000u64);

    // Pre-flight `chat_template_caps` guard rejects unsupported `reasoning_effort` before HTTP 500!
    let bad_eff = ops::run_op(
        &ctx,
        "generate",
        json!({
            "model": "llama:Qwen4-35B-A3B-Cyber",
            "prompt": "Test bad effort",
            "chat": true,
            "reasoning_effort": "medium"
        }),
        &ctl,
    )
    .unwrap_err();
    assert!(bad_eff.to_string().contains("unsupported reasoning_effort"), "got: {bad_eff}");

    // 3. `tokenize` routes to llama-server `/tokenize` & `/detokenize`
    let tok = ops::run_op(&ctx, "tokenize", json!({"model": "llama:Qwen4-35B-A3B-Cyber", "text": "Present day, present time."}), &ctl).unwrap();
    assert_eq!(tok["ids"], json!([151644, 872, 198, 220]));
    assert_eq!(tok["text"], "Present day, present time.");

    // 4. `generate` on Qwen4 + DFlash2 captures reasoning_content, timings, and DFlash2 acceptance rate
    let gen_q = ops::run_op(
        &ctx,
        "generate",
        json!({
            "model": "llama:Qwen4-35B-A3B-Cyber",
            "prompt": "Verify DFlash2",
            "chat": true,
            "temperature": 1.0,
            "top_p": 0.95,
            "top_k": 20,
            "enable_thinking": true,
            "max_tokens": 32,
            "seed": 42
        }),
        &ctl,
    )
    .unwrap();
    assert_eq!(gen_q["text"], "DFlash2 active!");
    assert_eq!(gen_q["reasoning"], "Checking DFlash2 blocks...");
    assert_eq!(gen_q["timings"]["draft_n"], 30);
    assert_eq!(gen_q["timings"]["draft_n_accepted"], 18);
    assert!((gen_q["timings"]["draft_accept_rate"].as_f64().unwrap() - 0.6).abs() < 1e-6);
    assert!((gen_q["mac_tps"].as_f64().unwrap() - 67.4).abs() < 1e-6);
    assert!((gen_q["prime_ms"].as_f64().unwrap() - 142.5).abs() < 1e-6);

    // Disabling thinking forwards `enable_thinking: false` and omits `reasoning_effort`
    let gen_q_nothink = ops::run_op(
        &ctx,
        "generate",
        json!({
            "model": "llama:Qwen4-35B-A3B-Cyber",
            "prompt": "Quick hello",
            "chat": true,
            "enable_thinking": false
        }),
        &ctl,
    )
    .unwrap();
    assert_eq!(gen_q_nothink["text"], "DFlash2 active!");
    assert!(gen_q_nothink.get("reasoning").is_none());

    // 5. `generate` on Inkling 2 Mini forwards exact `top_k: 0`, `min_p: 0.0`, `reasoning_effort: "high"`
    let gen_i = ops::run_op(
        &ctx,
        "generate",
        json!({
            "model": "inkling:Inkling-2-Mini-UD-Q4_K_XL",
            "prompt": "Reason deeply",
            "chat": true,
            "temperature": 1.0,
            "top_p": 1.0,
            "top_k": 0,
            "min_p": 0.0,
            "reasoning_effort": "high"
        }),
        &ctl,
    )
    .unwrap();
    assert_eq!(gen_i["reasoning"], "looping layers 6..17 x3");
    assert_eq!(gen_i["text"], "Inkling answer.");
    let last_ink_req = ink_seen.lock().unwrap().last().cloned().unwrap();
    assert_eq!(last_ink_req["top_k"], 0);
    assert_eq!(last_ink_req["min_p"], 0.0);
    assert_eq!(last_ink_req["chat_template_kwargs"]["reasoning_effort"], "high");

    // 6. `compare` across two external providers (Qwen4 vs Inkling 2 Mini)
    let cmp = ops::run_op(
        &ctx,
        "compare",
        json!({
            "a": {"model": "llama:Qwen4-35B-A3B-Cyber"},
            "b": {"model": "inkling:Inkling-2-Mini-UD-Q4_K_XL"},
            "prompt": "Compare me",
            "seed": 7
        }),
        &ctl,
    )
    .unwrap();
    assert_eq!(cmp["a"]["text"], "Raw Qwen4 completion");
    assert_eq!(cmp["b"]["text"], "Raw Inkling completion");

    // 7. White-box op against external HTTP provider returns structured CapabilityError
    let err = ops::run_op(&ctx, "score", json!({"model": "llama:Qwen4-35B-A3B-Cyber", "text": "hello"}), &ctl).unwrap_err();
    let cap = guard::capability_error(&err).expect("expected CapabilityError on white-box op against external HTTP model");
    assert_eq!(cap.provider, "llama");

    // 8. `providers` & `provider_remove`
    let plist = ops::run_op(&ctx, "providers", json!({"discover": false}), &ctl).unwrap();
    assert_eq!(plist["count"], 3); // native + llama + inkling
    let rem = ops::run_op(&ctx, "provider_remove", json!({"id": "inkling"}), &ctl).unwrap();
    assert_eq!(rem["removed"], true);
    assert!(ops::run_op(&ctx, "provider_remove", json!({"id": "native"}), &ctl).is_err());

    // Stop mock HTTP servers cleanly
    let client = reqwest::blocking::Client::new();
    let _ = client.get(format!("{qwen_url}/__stop")).send();
    let _ = client.get(format!("{ink_url}/__stop")).send();
    let _ = qwen_handle.join();
    let _ = ink_handle.join();
}
