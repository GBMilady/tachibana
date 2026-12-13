//! Phase 4 end-to-end verification suite for Tachibana's External Provider Ecosystem:
//! - `NativeProvider` + `ProviderRegistry` (discovery, streaming generation with top-logprobs,
//!   full logits, white-box `probe_step`, and `as_native_arch()`)
//! - `OpenAiHttpProvider` against a live loopback HTTP+SSE server (Bearer auth, `/v1/models`,
//!   non-streaming JSON + `logprobs`, SSE `data:` streaming chunks, and structured
//!   `capability_unsupported` diagnostics on unsupported white-box calls)
//! - `SidecarProvider` against a live spawned Python3 JSON-RPC 2.0 child process
//!   (`tachibana-sidecar/v1` handshake, health, discovery, generation, white-box `logits` &
//!   `probe_step`, and black-box `capability_unsupported` gating)
//! - Default pure-Rust build confirms `compiled_ffi_backends()` is empty unless opt-in features enabled

use std::io::{BufRead, BufReader, Read, Write};
use std::net::TcpListener;
use std::path::PathBuf;
use std::sync::Arc;
use std::thread;
use tachibana::chat_template::ChatMessage;
use tachibana::model::{Probe, Site};
use tachibana::ops::guard::{capability_error, capability_unsupported_json};
use tachibana::providers::ffi::compiled_ffi_backends;
use tachibana::providers::native::NativeProvider;
use tachibana::providers::openai::{OpenAiHttpProvider, OpenAiProviderConfig};
use tachibana::providers::sidecar::{SidecarProvider, SidecarTransport};
use tachibana::providers::{Capability, GenerateRequest, ProviderRegistry};

fn tiny_smoke_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/tiny/tiny-smoke")
}

fn spawn_mock_openai_server(expected_token: &'static str) -> (String, thread::JoinHandle<()>) {
    let listener = TcpListener::bind("127.0.0.1:0").expect("bind loopback");
    let addr = listener.local_addr().unwrap();
    let url = format!("http://{addr}");

    let handle = thread::spawn(move || {
        // Handle 4 requests: health/models, discover/models, non-streaming chat, streaming chat
        for _ in 0..5 {
            let Ok((mut stream, _)) = listener.accept() else { break };
            let mut reader = BufReader::new(stream.try_clone().unwrap());
            let mut req_line = String::new();
            if reader.read_line(&mut req_line).unwrap_or(0) == 0 {
                continue;
            }
            let mut content_len = 0usize;
            let mut auth_ok = false;
            loop {
                let mut h = String::new();
                reader.read_line(&mut h).unwrap_or(0);
                let ht = h.trim();
                if ht.is_empty() {
                    break;
                }
                if let Some((k, v)) = ht.split_once(':') {
                    if k.eq_ignore_ascii_case("content-length") {
                        content_len = v.trim().parse().unwrap_or(0);
                    } else if k.eq_ignore_ascii_case("authorization") {
                        auth_ok = v.trim() == format!("Bearer {expected_token}");
                    }
                }
            }
            let mut body = vec![0u8; content_len];
            if content_len > 0 {
                let _ = reader.read_exact(&mut body);
            }
            if !auth_ok {
                let _ = write!(stream, "HTTP/1.1 401 Unauthorized\r\nContent-Length: 0\r\nConnection: close\r\n\r\n");
                continue;
            }

            if req_line.starts_with("GET /v1/models") {
                let resp = r#"{"object":"list","data":[{"id":"qwen2.5-7b-vllm","owned_by":"vllm"}]}"#;
                let _ = write!(
                    stream,
                    "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                    resp.len(),
                    resp
                );
            } else if req_line.starts_with("POST /v1/chat/completions") {
                let parsed: serde_json::Value = serde_json::from_slice(&body).unwrap_or_default();
                let is_stream = parsed.get("stream").and_then(|v| v.as_bool()).unwrap_or(false);
                if is_stream {
                    let sse = concat!(
                        "data: {\"choices\":[{\"delta\":{\"content\":\"Present \"},\"finish_reason\":null}]}\n\n",
                        "data: {\"choices\":[{\"delta\":{\"content\":\"day.\"},\"finish_reason\":\"stop\"}]}\n\n",
                        "data: [DONE]\n\n"
                    );
                    let _ = write!(
                        stream,
                        "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                        sse.len(),
                        sse
                    );
                } else {
                    let resp = r#"{"choices":[{"message":{"role":"assistant","content":"Present time."},"finish_reason":"stop","logprobs":{"content":[{"token":"Present","logprob":-0.12,"top_logprobs":[{"token":"Present","logprob":-0.12},{"token":"Wired","logprob":-2.1}]}]}}],"usage":{"prompt_tokens":9,"completion_tokens":3}}"#;
                    let _ = write!(
                        stream,
                        "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                        resp.len(),
                        resp
                    );
                }
            }
        }
    });

    (url, handle)
}

#[test]
fn native_and_openai_http_providers_coexist_with_streaming_and_capability_gating() {
    let (url, _server) = spawn_mock_openai_server("secret-test-key");
    let lib_root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("library");
    let registry = ProviderRegistry::new();

    // 1. Native provider with registered tiny-smoke model
    let native = Arc::new(NativeProvider::new("native", lib_root));
    native.register_path("tiny-smoke", tiny_smoke_dir());
    registry.register(native);

    // 2. OpenAI-compatible HTTP+SSE provider
    let mut cfg = OpenAiProviderConfig::new("vllm-local", &url);
    cfg.api_key = Some("secret-test-key".into());
    cfg.supports_logprobs = true;
    registry.register(Arc::new(OpenAiHttpProvider::new(cfg).unwrap()));

    // Discovery merges both native and remote models cleanly
    let (models, warnings) = registry.discover_all();
    assert!(warnings.is_empty(), "unexpected provider warnings: {warnings:?}");
    assert!(models.iter().any(|m| m.provider_id == "native" && m.id == "tiny-smoke"));
    assert!(models.iter().any(|m| m.provider_id == "vllm-local" && m.id == "qwen2.5-7b-vllm"));

    // Health checks pass for both
    let healths = registry.list_providers();
    assert!(healths.iter().all(|h| h.healthy), "unhealthy provider: {healths:?}");

    // Native model supports full white-box probes, logits, and native arch access
    let nat_model = registry.resolve_and_load("native:tiny-smoke").unwrap();
    assert!(nat_model.as_native_arch().is_some());
    assert!(ProviderRegistry::require_model_capability(nat_model.as_ref(), Capability::WhiteBoxProbes).is_ok());
    let (logits, traces) = nat_model.probe_step(&[0, 1, 2], &Probe::capture([Site::ResidPost(0)])).unwrap();
    assert!(!logits.is_empty());
    assert_eq!(traces.len(), 3);
    assert!(traces[2].get(Site::ResidPost(0)).is_some());

    // Remote OpenAI model supports non-streaming JSON + top_logprobs and live SSE streaming
    let ext_model = registry.resolve_and_load("vllm-local:qwen2.5-7b-vllm").unwrap();
    assert!(ext_model.as_native_arch().is_none());

    let req = GenerateRequest {
        messages: vec![ChatMessage::user("What time is it?")],
        max_tokens: 16,
        temperature: 0.0,
        top_logprobs: Some(2),
        ..Default::default()
    };
    let resp = ext_model.generate(&req, None).unwrap();
    assert_eq!(resp.text, "Present time.");
    assert_eq!(resp.prompt_tokens, Some(9));
    assert_eq!(resp.completion_tokens, Some(3));
    assert_eq!(resp.logprobs.len(), 1);
    assert_eq!(resp.logprobs[0].top_alternatives.len(), 2);

    let mut chunks = Vec::new();
    let streamed = ext_model
        .generate(&req, Some(&mut |c| if !c.text.is_empty() { chunks.push(c.text); }))
        .unwrap();
    assert_eq!(chunks, vec!["Present ", "day."]);
    assert_eq!(streamed.text, "Present day.");

    // White-box op on remote model returns structured `capability_unsupported` error!
    let err = ext_model.probe_step(&[1, 2], &Probe::capture([Site::Logits])).unwrap_err();
    let cap_err = capability_error(&err).expect("must downcast to CapabilityError");
    let j = capability_unsupported_json(cap_err);
    assert_eq!(j["error"], "capability_unsupported");
    assert_eq!(j["provider"], "vllm-local");
    assert_eq!(j["model_id"], "qwen2.5-7b-vllm");
    assert_eq!(j["required_capability"], "whitebox_probes");
    assert_eq!(j["advertised_capabilities"]["whitebox_probes"], false);
    assert!(j["hint"].as_str().unwrap().contains("tachibana-core"));
}

#[test]
fn sidecar_provider_stdio_jsonrpc_supports_whitebox_and_gates_missing_capabilities() {
    let py_script = r#"
import json, sys
for raw in sys.stdin:
    req = json.loads(raw)
    rid = req["id"]
    m = req["method"]
    p = req.get("params", {})
    if m == "handshake":
        res = {
            "protocol": "tachibana-sidecar/v1",
            "capabilities": {
                "text_generation": True,
                "logits": True,
                "whitebox_probes": True,
                "activation_edits": False,
                "weight_introspection": False,
                "quant_grid": False,
                "adapter_hotswap": False,
                "cow_state_fork": False,
                "batched_prefill": True,
                "batched_decode": False
            }
        }
    elif m == "health":
        res = {"ok": True, "detail": "python-torch-bridge"}
    elif m == "discover":
        res = {"models": [{"id": "torch-lain-bridge", "family": "pytorch", "context_length": 2048}]}
    elif m == "generate":
        res = {"text": "Wired signal.", "finish_reason": "stop", "prompt_tokens": 4, "completion_tokens": 2, "logprobs": [], "elapsed_ms": 1}
    elif m == "logits":
        res = {"logits": [0.1, 0.9, -0.4, 0.2]}
    elif m == "probe_step":
        res = {
            "logits": [0.1, 0.9, -0.4, 0.2],
            "traces": [{"pos": 0, "token": p["tokens"][0], "sites": [[{"resid_post": 0}, [1.5, -0.5]]]}]
        }
    else:
        print(json.dumps({"jsonrpc": "2.0", "id": rid, "error": {"code": -32601, "message": "unknown"}}), flush=True)
        continue
    print(json.dumps({"jsonrpc": "2.0", "id": rid, "result": res}), flush=True)
"#;

    let transport = SidecarTransport::Stdio {
        command: "python3".into(),
        args: vec!["-u".into(), "-c".into(), py_script.into()],
        env: Default::default(),
    };
    let sidecar = Arc::new(SidecarProvider::connect("torch-sidecar", transport).unwrap());
    let registry = ProviderRegistry::new();
    registry.register(sidecar);

    let (models, warnings) = registry.discover_all();
    assert!(warnings.is_empty());
    assert_eq!(models.len(), 1);
    assert_eq!(models[0].qualified_id(), "torch-sidecar:torch-lain-bridge");

    let model = registry.resolve_and_load("torch-sidecar:torch-lain-bridge").unwrap();
    let gen = model.generate(&GenerateRequest { prompt: Some("hi".into()), ..Default::default() }, None).unwrap();
    assert_eq!(gen.text, "Wired signal.");

    let logits = model.logits_for_tokens(&[1, 2]).unwrap();
    assert_eq!(logits, vec![0.1, 0.9, -0.4, 0.2]);

    let (p_logits, traces) = model.probe_step(&[7], &Probe::capture([Site::ResidPost(0)])).unwrap();
    assert_eq!(p_logits.len(), 4);
    assert_eq!(traces.len(), 1);
    assert_eq!(traces[0].get(Site::ResidPost(0)), Some(&[1.5f32, -0.5][..]));

    // Unsupported capability (`QuantGrid`) is gated with structured diagnostic!
    let cap_err = ProviderRegistry::require_model_capability(model.as_ref(), Capability::QuantGrid).unwrap_err();
    assert_eq!(cap_err.to_json()["error"], "capability_unsupported");
    assert_eq!(cap_err.to_json()["required_capability"], "quant_grid");
}

#[test]
fn default_build_stays_pure_rust_with_no_ffi_backends_enabled() {
    if !cfg!(feature = "backend-llamacpp") && !cfg!(feature = "backend-candle") {
        assert!(compiled_ffi_backends().is_empty());
    }
}
