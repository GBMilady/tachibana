//! Phase 3 end-to-end verification suite for `tachibana-core`:
//! - Auto-detected HuggingFace SafeTensors BF16 Qwen2/Llama (with QKV biases, white-box
//!   probes, logit lens `unembed(ResidPost) == Logits`, `head_write`, chunked GEMM `prefill`
//!   vs stepped `ParityStrict`, and O(1) CoW `fork_boxed()`)
//! - HuggingFace Gemma2 F16 (`RmsNormUnitOffset`, `SandwichNorm`, `GeGLU`, alternating
//!   sliding window, attention & final logit soft-capping, tied embeddings)
//! - HuggingFace Mixtral-style Top-K MoE (router probes + expert directions)
//! - Native GGUF v3 `Q8_0` quantized Llama model + embedded `GgufTokenizer` + `ChatTemplate`
//! - On-disk HuggingFace PEFT `adapter_config.json` + BF16 `adapter_model.safetensors`
//!   loaded via `PeftAdapter::load` and stacked onto `TransformerSession`

use safetensors::tensor::TensorView;
use safetensors::Dtype;
use std::path::PathBuf;
use std::sync::Arc;
use tachibana::arch::{load_architecture, ArchSession};
use tachibana::backend::default_backend;
use tachibana::capabilities::{ExecutionPolicy, SiteId};
use tachibana::chat_template::{ChatMessage, ChatTemplate};
use tachibana::gguf::{GgmlType, GgufBuilder, GgufValue};
use tachibana::model::{Edit, ExtSite, LoadOptions, Probe, QuantMode, QuantPlan, Site};
use tachibana::peft::PeftAdapter;
use tachibana::quant_kernels::encode_q8_0;
use tachibana::sample::argmax;
use tachibana::tensor::{f32_to_bf16, f32_to_f16};
use tachibana::tokenizer::load_tokenizer;
use tachibana::transformer::{StandardTransformerArch, TransformerSession};

fn det_f32(n: usize, seed: u32, scale: f32) -> Vec<f32> {
    let mut s = seed.wrapping_mul(747796405).wrapping_add(2891336453);
    (0..n)
        .map(|_| {
            s = s.wrapping_mul(1664525).wrapping_add(1013904223);
            (((s >> 8) as f32 / (1u32 << 24) as f32) * 2.0 - 1.0) * scale
        })
        .collect()
}

fn to_bf16_bytes(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|&x| f32_to_bf16(x).to_le_bytes()).collect()
}

fn to_f16_bytes(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|&x| f32_to_f16(x).to_le_bytes()).collect()
}

fn to_f32_bytes(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|&x| x.to_le_bytes()).collect()
}

fn tmp_dir(tag: &str) -> PathBuf {
    let p = std::env::temp_dir().join(format!("tachibana_p3_{tag}_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&p);
    std::fs::create_dir_all(&p).unwrap();
    p
}

#[test]
fn hf_bf16_qwen2_loads_probes_prefills_and_forks_end_to_end() {
    let dir = tmp_dir("qwen2_bf16");
    let (dim, hid, n_layers, n_heads, n_kv_heads, vocab) = (32, 64, 2, 4, 2, 48);
    let hd = dim / n_heads;
    let kvd = n_kv_heads * hd;

    let cfg = serde_json::json!({
        "model_type": "qwen2",
        "hidden_size": dim,
        "intermediate_size": hid,
        "num_hidden_layers": n_layers,
        "num_attention_heads": n_heads,
        "num_key_value_heads": n_kv_heads,
        "vocab_size": vocab,
        "max_position_embeddings": 128,
        "rms_norm_eps": 1e-6,
        "rope_theta": 1000000.0,
        "tie_word_embeddings": false
    });
    std::fs::write(dir.join("config.json"), cfg.to_string()).unwrap();

    let mut owned: Vec<(String, Dtype, Vec<usize>, Vec<u8>)> = Vec::new();
    let mut seed = 10u32;
    let mut add_bf16 = |dst: &mut Vec<(String, Dtype, Vec<usize>, Vec<u8>)>, name: &str, rows: usize, cols: usize, s: f32| {
        seed += 1;
        dst.push((name.into(), Dtype::BF16, vec![rows, cols], to_bf16_bytes(&det_f32(rows * cols, seed, s))));
    };
    let add_f32_1d = |dst: &mut Vec<(String, Dtype, Vec<usize>, Vec<u8>)>, name: &str, len: usize, val: Option<f32>, s: u32| {
        let v = match val {
            Some(c) => vec![c; len],
            None => det_f32(len, s, 0.05),
        };
        dst.push((name.into(), Dtype::F32, vec![len], to_f32_bytes(&v)));
    };

    add_bf16(&mut owned, "model.embed_tokens.weight", vocab, dim, 0.4);
    add_bf16(&mut owned, "lm_head.weight", vocab, dim, 0.2);
    add_f32_1d(&mut owned, "model.norm.weight", dim, Some(1.0), 1);
    for i in 0..n_layers {
        let p = format!("model.layers.{i}");
        add_f32_1d(&mut owned, &format!("{p}.input_layernorm.weight"), dim, Some(1.0), 2 + i as u32);
        add_f32_1d(&mut owned, &format!("{p}.post_attention_layernorm.weight"), dim, Some(1.0), 3 + i as u32);
        add_bf16(&mut owned, &format!("{p}.self_attn.q_proj.weight"), dim, dim, 0.2);
        add_bf16(&mut owned, &format!("{p}.self_attn.k_proj.weight"), kvd, dim, 0.2);
        add_bf16(&mut owned, &format!("{p}.self_attn.v_proj.weight"), kvd, dim, 0.2);
        add_bf16(&mut owned, &format!("{p}.self_attn.o_proj.weight"), dim, dim, 0.2);
        add_f32_1d(&mut owned, &format!("{p}.self_attn.q_proj.bias"), dim, None, 40 + i as u32);
        add_f32_1d(&mut owned, &format!("{p}.self_attn.k_proj.bias"), kvd, None, 50 + i as u32);
        add_f32_1d(&mut owned, &format!("{p}.self_attn.v_proj.bias"), kvd, None, 60 + i as u32);
        add_bf16(&mut owned, &format!("{p}.mlp.gate_proj.weight"), hid, dim, 0.2);
        add_bf16(&mut owned, &format!("{p}.mlp.up_proj.weight"), hid, dim, 0.2);
        add_bf16(&mut owned, &format!("{p}.mlp.down_proj.weight"), dim, hid, 0.2);
    }

    let views: Vec<(&str, TensorView<'_>)> = owned
        .iter()
        .map(|(n, dt, sh, data)| (n.as_str(), TensorView::new(*dt, sh.clone(), data).unwrap()))
        .collect();
    std::fs::write(dir.join("model.safetensors"), safetensors::serialize(views, &None).unwrap()).unwrap();

    // Auto-detect through universal ArchLoader!
    let arch = load_architecture(&dir, LoadOptions::default()).unwrap();
    assert_eq!(arch.family(), "qwen2");
    assert!(arch.capabilities().whitebox_probes && arch.capabilities().cow_state_fork);
    if cfg!(unix) {
        assert!(arch.mapped_bytes() > 0);
    }

    let prompt: Vec<u32> = (0..20).map(|i| (i * 5 + 1) % vocab as u32).collect();
    let mut strict = arch.clone().open_session(QuantMode::FP32, 64, default_backend(), ExecutionPolicy::ParityStrict);
    let mut fast = arch.clone().open_session(QuantMode::FP32, 64, default_backend(), ExecutionPolicy::Fast);
    let l_strict = strict.prefill(&prompt).to_vec();
    let l_fast = fast.prefill(&prompt).to_vec();
    let diff = l_strict.iter().zip(&l_fast).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
    assert!(diff < 1e-4, "Qwen2 BF16 prefill vs strict diff={diff}");
    assert_eq!(argmax(&l_strict), argmax(&l_fast));

    // CoW fork after 20 tokens (> 1 KV page of 16)
    let mut forked = fast.fork_boxed().unwrap();
    let (tot, sh) = forked.cow_stats();
    assert_eq!(tot, sh);
    assert_eq!(forked.unique_state_bytes(), 0);
    assert_eq!(fast.step(3), forked.step(3));

    // White-box probes: ResidPost(last) -> unembed == Logits; sum(head_write(HeadOut)) == AttnOut; Edit::Add shifts logits!
    let probe = Probe::capture([Site::ResidPost(n_layers - 1), Site::AttnOut(0), Site::Logits])
        .with_capture_ext(ExtSite::HeadOut(0, 0))
        .with_capture_ext(ExtSite::HeadOut(0, 1))
        .with_capture_ext(ExtSite::HeadOut(0, 2))
        .with_capture_ext(ExtSite::HeadOut(0, 3));
    strict.set_probe(Some(probe));
    let step_logits = strict.step(7).to_vec();
    let trace = strict.take_trace();
    let resid_last = trace.get(Site::ResidPost(n_layers - 1)).unwrap();
    let unemb = arch.unembed(QuantPlan::FP32, resid_last).unwrap();
    let u_diff = unemb.iter().zip(&step_logits).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
    assert!(u_diff < 1e-4, "logit lens unembed mismatch: {u_diff}");

    let attn0 = trace.get(Site::AttnOut(0)).unwrap();
    let mut rebuilt = vec![0f32; dim];
    for h in 0..n_heads {
        let ho = trace.get_ext(ExtSite::HeadOut(0, h)).unwrap();
        let hw = arch.head_write(QuantPlan::FP32, 0, h, ho).unwrap();
        for (r, v) in rebuilt.iter_mut().zip(&hw) {
            *r += v;
        }
    }
    let hw_diff = attn0.iter().zip(&rebuilt).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
    assert!(hw_diff < 1e-4, "per-head write rebuild mismatch: {hw_diff}");

    // Steering edit visibly changes output logits
    let steer = Probe::edits([Edit::add(Site::ResidPost(0), vec![2.0; dim], 1.0)]);
    let mut steered = fast.fork_boxed().unwrap();
    steered.set_probe(Some(steer));
    let steered_logits = steered.step(7).to_vec();
    let base_logits = fast.step(7).to_vec();
    let steer_delta = steered_logits.iter().zip(&base_logits).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
    assert!(steer_delta > 1e-3, "steering edit had no effect: {steer_delta}");

    // Also test on-disk PEFT BF16 adapter stacking on TransformerSession!
    let peft_dir = tmp_dir("qwen2_peft");
    std::fs::write(peft_dir.join("adapter_config.json"), r#"{"r": 4, "lora_alpha": 8.0}"#).unwrap();
    let lora_a = to_bf16_bytes(&det_f32(4 * dim, 901, 0.3));
    let lora_b = to_bf16_bytes(&det_f32(dim * 4, 902, 0.3));
    let p_views = [
        ("base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight", TensorView::new(Dtype::BF16, vec![4, dim], &lora_a).unwrap()),
        ("base_model.model.model.layers.0.self_attn.q_proj.lora_B.weight", TensorView::new(Dtype::BF16, vec![dim, 4], &lora_b).unwrap()),
    ];
    std::fs::write(peft_dir.join("adapter_model.safetensors"), safetensors::serialize(p_views, &None).unwrap()).unwrap();

    let peft = Arc::new(PeftAdapter::load(&peft_dir).unwrap());
    let model_concrete = StandardTransformerArch::load_hf(&dir).unwrap();
    let mut ts_base = TransformerSession::new(model_concrete.clone(), 64, default_backend(), ExecutionPolicy::Fast);
    let mut ts_zero = TransformerSession::new(model_concrete.clone(), 64, default_backend(), ExecutionPolicy::Fast);
    let mut ts_lora = TransformerSession::new(model_concrete, 64, default_backend(), ExecutionPolicy::Fast);
    ts_zero.adapters_mut().push(peft.clone(), 0.0);
    ts_lora.adapters_mut().push(peft, 1.0);

    // Step 2 tokens so causal attention has >1 key and q_proj LoRA shifts attention weights.
    ts_base.step(5);
    ts_zero.step(5);
    ts_lora.step(5);
    let lb = ts_base.step(6).to_vec();
    let lz = ts_zero.step(6).to_vec();
    let ll = ts_lora.step(6).to_vec();
    assert_eq!(lb, lz, "zero-scale PEFT adapter must be bit-identical to base");
    let lora_diff = lb.iter().zip(&ll).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
    assert!(lora_diff > 1e-4, "PEFT adapter did not affect logits");

    let _ = std::fs::remove_dir_all(&dir);
    let _ = std::fs::remove_dir_all(&peft_dir);
}

#[test]
fn hf_gemma2_f16_sandwich_geglu_softcap_and_mixtral_moe() {
    // 1. Gemma2: F16, SandwichNorm, RmsNormUnitOffset, GeGLU, softcaps, tied embeddings
    let gdir = tmp_dir("gemma2_f16");
    let (dim, hid, n_layers, n_heads, n_kv_heads, vocab) = (32, 64, 2, 4, 2, 40);
    let kvd = n_kv_heads * (dim / n_heads);
    let gcfg = serde_json::json!({
        "model_type": "gemma2",
        "hidden_size": dim,
        "intermediate_size": hid,
        "num_hidden_layers": n_layers,
        "num_attention_heads": n_heads,
        "num_key_value_heads": n_kv_heads,
        "vocab_size": vocab,
        "max_position_embeddings": 64,
        "rms_norm_eps": 1e-6,
        "tie_word_embeddings": true,
        "attn_logit_softcapping": 50.0,
        "final_logit_softcapping": 5.0,
        "sliding_window": 4
    });
    std::fs::write(gdir.join("config.json"), gcfg.to_string()).unwrap();

    let mut owned: Vec<(String, Dtype, Vec<usize>, Vec<u8>)> = Vec::new();
    let mut seed = 100u32;
    let mut add_f16 = |dst: &mut Vec<(String, Dtype, Vec<usize>, Vec<u8>)>, name: &str, rows: usize, cols: usize| {
        seed += 1;
        dst.push((name.into(), Dtype::F16, vec![rows, cols], to_f16_bytes(&det_f32(rows * cols, seed, 0.3))));
    };
    let add_norm = |dst: &mut Vec<(String, Dtype, Vec<usize>, Vec<u8>)>, name: &str| {
        dst.push((name.into(), Dtype::F32, vec![dim], to_f32_bytes(&vec![0.0; dim])));
    };
    add_f16(&mut owned, "model.embed_tokens.weight", vocab, dim);
    add_norm(&mut owned, "model.norm.weight");
    for i in 0..n_layers {
        let p = format!("model.layers.{i}");
        add_norm(&mut owned, &format!("{p}.input_layernorm.weight"));
        add_norm(&mut owned, &format!("{p}.post_attention_layernorm.weight"));
        add_norm(&mut owned, &format!("{p}.pre_feedforward_layernorm.weight"));
        add_norm(&mut owned, &format!("{p}.post_feedforward_layernorm.weight"));
        add_f16(&mut owned, &format!("{p}.self_attn.q_proj.weight"), dim, dim);
        add_f16(&mut owned, &format!("{p}.self_attn.k_proj.weight"), kvd, dim);
        add_f16(&mut owned, &format!("{p}.self_attn.v_proj.weight"), kvd, dim);
        add_f16(&mut owned, &format!("{p}.self_attn.o_proj.weight"), dim, dim);
        add_f16(&mut owned, &format!("{p}.mlp.gate_proj.weight"), hid, dim);
        add_f16(&mut owned, &format!("{p}.mlp.up_proj.weight"), hid, dim);
        add_f16(&mut owned, &format!("{p}.mlp.down_proj.weight"), dim, hid);
    }
    let views: Vec<(&str, TensorView<'_>)> = owned
        .iter()
        .map(|(n, dt, sh, data)| (n.as_str(), TensorView::new(*dt, sh.clone(), data).unwrap()))
        .collect();
    std::fs::write(gdir.join("model.safetensors"), safetensors::serialize(views, &None).unwrap()).unwrap();

    let gemma = load_architecture(&gdir, LoadOptions::default()).unwrap();
    assert_eq!(gemma.family(), "gemma2");
    let mut s_strict = gemma.clone().open_session(QuantMode::FP32, 32, default_backend(), ExecutionPolicy::ParityStrict);
    let mut s_fast = gemma.clone().open_session(QuantMode::FP32, 32, default_backend(), ExecutionPolicy::Fast);
    let toks = [1, 4, 9, 2, 7, 15, 3, 8];
    let l1 = s_strict.prefill(&toks).to_vec();
    let l2 = s_fast.prefill(&toks).to_vec();
    assert!(l1.iter().all(|v| v.abs() <= 5.0 + 1e-5), "final_logit_softcapping violated");
    let diff = l1.iter().zip(&l2).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
    assert!(diff < 1e-4, "Gemma2 prefill vs strict diff={diff}");
    let _ = std::fs::remove_dir_all(&gdir);

    // 2. Mixtral MoE (4 experts, top-2) with router probe + expert unit direction
    let mdir = tmp_dir("mixtral_moe");
    let mcfg = serde_json::json!({
        "model_type": "mixtral",
        "hidden_size": dim,
        "intermediate_size": hid,
        "num_hidden_layers": 1,
        "num_attention_heads": n_heads,
        "num_key_value_heads": n_kv_heads,
        "vocab_size": vocab,
        "num_local_experts": 4,
        "num_experts_per_tok": 2
    });
    std::fs::write(mdir.join("config.json"), mcfg.to_string()).unwrap();
    let mut mown: Vec<(String, Dtype, Vec<usize>, Vec<u8>)> = Vec::new();
    let mut add_m = |dst: &mut Vec<(String, Dtype, Vec<usize>, Vec<u8>)>, name: &str, rows: usize, cols: usize| {
        seed += 1;
        dst.push((name.into(), Dtype::F32, vec![rows, cols], to_f32_bytes(&det_f32(rows * cols, seed, 0.2))));
    };
    add_m(&mut mown, "model.embed_tokens.weight", vocab, dim);
    add_m(&mut mown, "lm_head.weight", vocab, dim);
    mown.push(("model.norm.weight".into(), Dtype::F32, vec![dim], to_f32_bytes(&vec![1.0; dim])));
    mown.push(("model.layers.0.input_layernorm.weight".into(), Dtype::F32, vec![dim], to_f32_bytes(&vec![1.0; dim])));
    mown.push(("model.layers.0.post_attention_layernorm.weight".into(), Dtype::F32, vec![dim], to_f32_bytes(&vec![1.0; dim])));
    add_m(&mut mown, "model.layers.0.self_attn.q_proj.weight", dim, dim);
    add_m(&mut mown, "model.layers.0.self_attn.k_proj.weight", kvd, dim);
    add_m(&mut mown, "model.layers.0.self_attn.v_proj.weight", kvd, dim);
    add_m(&mut mown, "model.layers.0.self_attn.o_proj.weight", dim, dim);
    add_m(&mut mown, "model.layers.0.block_sparse_moe.gate.weight", 4, dim);
    for e in 0..4 {
        add_m(&mut mown, &format!("model.layers.0.block_sparse_moe.experts.{e}.w1.weight"), hid, dim);
        add_m(&mut mown, &format!("model.layers.0.block_sparse_moe.experts.{e}.w2.weight"), dim, hid);
        add_m(&mut mown, &format!("model.layers.0.block_sparse_moe.experts.{e}.w3.weight"), hid, dim);
    }
    let mviews: Vec<(&str, TensorView<'_>)> = mown
        .iter()
        .map(|(n, dt, sh, data)| (n.as_str(), TensorView::new(*dt, sh.clone(), data).unwrap()))
        .collect();
    std::fs::write(mdir.join("model.safetensors"), safetensors::serialize(mviews, &None).unwrap()).unwrap();

    let mixtral = load_architecture(&mdir, LoadOptions::default()).unwrap();
    assert_eq!(mixtral.family(), "mixtral");
    let mut ms = mixtral.clone().open_session(QuantMode::FP32, 32, default_backend(), ExecutionPolicy::Fast);
    ms.set_probe(Some(Probe::capture([Site::Router(0), Site::RouterTopK(0)]).with_capture_ext(ExtSite::ExpertGates(0))));
    ms.step(2);
    let tr = ms.take_trace();
    assert_eq!(tr.get(Site::Router(0)).unwrap().len(), 4);
    assert_eq!(tr.get(Site::RouterTopK(0)).unwrap().len(), 4); // 2 indices + 2 weights
    let gates = tr.get_ext(ExtSite::ExpertGates(0)).unwrap();
    assert!((gates.iter().sum::<f32>() - 1.0).abs() < 1e-5);
    assert_eq!(mixtral.hidden_unit_direction(QuantPlan::FP32, &SiteId::Base(Site::ExpertHidden(0, 1)), 0).unwrap().len(), dim);
    let _ = std::fs::remove_dir_all(&mdir);
}

#[test]
fn gguf_v3_q8_0_llama_end_to_end_with_embedded_tokenizer_and_chat_template() {
    let (dim, hid, n_layers, n_heads, n_kv_heads, vocab) = (32, 64, 2, 4, 2, 8);
    let kvd = n_kv_heads * (dim / n_heads);
    let mut b = GgufBuilder::new();
    b.add_meta("general.architecture", GgufValue::String("llama".into()))
        .add_meta("llama.embedding_length", GgufValue::U32(dim as u32))
        .add_meta("llama.block_count", GgufValue::U32(n_layers as u32))
        .add_meta("llama.attention.head_count", GgufValue::U32(n_heads as u32))
        .add_meta("llama.attention.head_count_kv", GgufValue::U32(n_kv_heads as u32))
        .add_meta("llama.feed_forward_length", GgufValue::U32(hid as u32))
        .add_meta("llama.context_length", GgufValue::U32(64))
        .add_meta("llama.rope.freq_base", GgufValue::F32(500000.0))
        .add_meta("tokenizer.ggml.model", GgufValue::String("llama".into()))
        .add_meta("tokenizer.ggml.bos_token_id", GgufValue::U32(0))
        .add_meta("tokenizer.ggml.eos_token_id", GgufValue::U32(1))
        .add_meta(
            "tokenizer.ggml.tokens",
            GgufValue::Array(
                ["<s>", "</s>", "\u{2581}user:", "\u{2581}hello", "\u{2581}wired", "\u{2581}assistant:", "\n", "\u{2581}lain"]
                    .iter()
                    .map(|s| GgufValue::String((*s).into()))
                    .collect(),
            ),
        )
        .add_meta("tokenizer.ggml.scores", GgufValue::Array(vec![GgufValue::F32(-1.0); vocab]))
        .add_meta(
            "tokenizer.ggml.token_type",
            GgufValue::Array(vec![
                GgufValue::U32(3),
                GgufValue::U32(3),
                GgufValue::U32(1),
                GgufValue::U32(1),
                GgufValue::U32(1),
                GgufValue::U32(1),
                GgufValue::U32(1),
                GgufValue::U32(1),
            ]),
        );

    let mut seed = 500u32;
    let mut add_q8 = |dst: &mut GgufBuilder, name: &str, rows: usize, cols: usize| {
        seed += 1;
        // GGML dims are [cols, rows]
        dst.add_tensor(name, vec![cols, rows], GgmlType::Q8_0, encode_q8_0(&det_f32(rows * cols, seed, 0.25)));
    };
    add_q8(&mut b, "token_embd.weight", vocab, dim);
    b.add_tensor("output_norm.weight", vec![dim], GgmlType::F32, to_f32_bytes(&vec![1.0; dim]));
    for i in 0..n_layers {
        let p = format!("blk.{i}");
        b.add_tensor(format!("{p}.attn_norm.weight"), vec![dim], GgmlType::F32, to_f32_bytes(&vec![1.0; dim]));
        b.add_tensor(format!("{p}.ffn_norm.weight"), vec![dim], GgmlType::F32, to_f32_bytes(&vec![1.0; dim]));
        add_q8(&mut b, &format!("{p}.attn_q.weight"), dim, dim);
        add_q8(&mut b, &format!("{p}.attn_k.weight"), kvd, dim);
        add_q8(&mut b, &format!("{p}.attn_v.weight"), kvd, dim);
        add_q8(&mut b, &format!("{p}.attn_output.weight"), dim, dim);
        add_q8(&mut b, &format!("{p}.ffn_gate.weight"), hid, dim);
        add_q8(&mut b, &format!("{p}.ffn_up.weight"), hid, dim);
        add_q8(&mut b, &format!("{p}.ffn_down.weight"), dim, hid);
    }

    let path = std::env::temp_dir().join(format!("tachibana_p3_llama_q8_{}.gguf", std::process::id()));
    std::fs::write(&path, b.build()).unwrap();

    // Auto-load both model and tokenizer straight from the single GGUF file!
    let arch = load_architecture(&path, LoadOptions::default()).unwrap();
    let tok = load_tokenizer(&path).unwrap();
    assert_eq!(arch.family(), "llama");
    assert_eq!(tok.kind(), "gguf");
    if cfg!(unix) {
        assert!(arch.mapped_bytes() > 0);
    }

    let prompt_str = ChatTemplate::Plain.render(&[ChatMessage::user("hello wired")], true);
    let ids = tok.encode(&prompt_str, true, false);
    assert!(ids.len() >= 3);

    let mut s_strict = arch.clone().open_session(QuantMode::FP32, 64, default_backend(), ExecutionPolicy::ParityStrict);
    let mut s_fast = arch.clone().open_session(QuantMode::FP32, 64, default_backend(), ExecutionPolicy::Fast);
    let l1 = s_strict.prefill(&ids).to_vec();
    let l2 = s_fast.prefill(&ids).to_vec();
    let diff = l1.iter().zip(&l2).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
    assert!(diff < 1e-4, "GGUF Q8_0 Llama prefill vs strict diff={diff}");
    assert_eq!(argmax(&l1), argmax(&l2));

    let _ = std::fs::remove_file(&path);
}
