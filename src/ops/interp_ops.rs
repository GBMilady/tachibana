//! Ops over the interpretability tools: residual tracing (`trace`), the neuron steerer
//! (`steer`) and the latent explorer (`latent`), plus `probe_sites`, which lists the engine
//! probe sites and quantization-plan components of a model (`docs/engine-probes.md`): the
//! whole site grammar (first-pass and extended sites, `trace::site::GRAMMAR`) and what each
//! tool accepts on that model.
//!
//! The libraries take token IDs. These ops also take text and tokenize it with the root's
//! tokenizer (a leading `<|bos|>`, as every other op): a `*_text` / `*_texts` argument
//! fills the spec's token field of the same name.
//!
//! The ops that keep activations while they run (`trace_lens`, `trace_dla`, `trace_attn`,
//! `trace_patch`, `latent_capture`) book them with the memory governor as captures, sized
//! from the spec before anything is stepped (`*_capture_bytes`, `hold_captures`).

use super::lab::{self, done, or_cancelled, p_datasets, p_model, p_out_dir, p_str, schema, Lab};
use super::schema::{self as sc, Obj};
use super::{bad, guard, Cancelled, Ctx, JobCtl};
use crate::model::{AnySite, ExtSite, Model, Site};
use crate::registry::Entry;
use crate::trace::site;
use crate::trace::TraceError;
use crate::{latent, precision, steer, trace};
use anyhow::{Context as _, Result};
use serde_json::{json, Value};
use std::sync::Arc;

fn encode(ctx: &Ctx, text: &str) -> Vec<u32> {
    ctx.tok.encode(text, true, false)
}

fn p_text(name: &'static str, field: &str) -> (&'static str, Value) {
    (name, json!({"type": "string", "description": format!("Text, tokenized here into `spec.{field}` (leading <|bos|>). Give this or the token IDs in the spec.")}))
}

fn p_texts(name: &'static str, what: &str) -> (&'static str, Value) {
    (name, json!({"type": "array", "items": {"type": "string"}, "description": format!("Texts, each tokenized here (leading <|bos|>): {what}")}))
}

fn p_token_docs(name: &'static str, what: &str) -> (&'static str, Value) {
    (name, json!({"type": "array", "items": {"type": "array", "items": {"type": "integer", "minimum": 0}}, "description": format!("Token-ID documents: {what}")}))
}

/// `<key>` (text) -> `spec.<field>` (token IDs).
fn text_into(ctx: &Ctx, l: &mut Lab, sv: &mut Value, key: &str, field: &str) -> Result<()> {
    if let Some(t) = l.string(key)? {
        if sv.get(field).map(|f| !f.is_null()).unwrap_or(false) {
            return Err(bad(format!("{}: give {key} or spec.{field}, not both", l.op)));
        }
        sv[field] = json!(encode(ctx, &t));
    }
    Ok(())
}

/// `<key>` (texts) -> `spec.<field>` (a list of token-ID lists).
fn texts_into(ctx: &Ctx, l: &mut Lab, sv: &mut Value, key: &str, field: &str) -> Result<()> {
    if let Some(ts) = l.typed::<Vec<String>>(key)? {
        if sv.get(field).and_then(|f| f.as_array()).map(|f| !f.is_empty()).unwrap_or(false) {
            return Err(bad(format!("{}: give {key} or spec.{field}, not both", l.op)));
        }
        sv[field] = json!(ts.iter().map(|t| encode(ctx, t)).collect::<Vec<_>>());
    }
    Ok(())
}

/// Token documents from `<docs_key>` (token IDs), `<texts_key>` (texts) or, when allowed,
/// `datasets`.
fn docs_of(ctx: &Ctx, l: &mut Lab, docs_key: &str, texts_key: &str, datasets: bool) -> Result<Option<Vec<Vec<u32>>>> {
    let mut out: Vec<Vec<u32>> = Vec::new();
    let mut any = false;
    if let Some(d) = l.typed::<Vec<Vec<u32>>>(docs_key)? {
        out.extend(d);
        any = true;
    }
    if let Some(ts) = l.typed::<Vec<String>>(texts_key)? {
        out.extend(ts.iter().map(|t| encode(ctx, t)));
        any = true;
    }
    if datasets && l.has("datasets") {
        for ds in l.datasets(ctx)? {
            out.extend(ds.docs.into_iter().map(|d| d.tokens));
        }
        any = true;
    }
    Ok(any.then_some(out))
}

fn trace_err<T>(r: std::result::Result<T, TraceError>) -> Result<T> {
    r.map_err(|e| match e {
        TraceError::Cancelled => anyhow::Error::new(Cancelled),
        TraceError::Invalid(m) => bad(m),
    })
}

fn model_and_hold(ctx: &Ctx, l: &mut Lab, sessions: usize) -> Result<(Entry, Arc<Model>, super::SessionHold)> {
    let (e, m) = l.one_model(ctx)?;
    let hold = ctx.hold_sessions(&m, 0, sessions.max(1), &format!("{} on {}", l.op, e.id))?;
    Ok((e, m, hold))
}

// ---- capture buffers ---------------------------------------------------------------------------
//
// A trace op steps its prompt once under a capturing probe and keeps one `Trace` per stepped
// position until it returns (`trace::capture_run`); `latent_capture` keeps the rows its
// workers have produced ahead of the writer, the writers' buffers and the covariance
// accumulators. These are booked with the governor as `Kind::Capture` for as long as the op
// runs (`hold_captures`), beside the model and the sessions. The sizes below are the f32
// payloads, computed from the spec before anything runs; a spec the library will refuse
// sizes to whatever its valid parts add up to (the library reports the error).

/// The most f32 values one position's trace holds for `sites` on `m`, at position `pos`
/// (0-based), with `top_k` experts live. Exact for the sites of one width; for the others
/// the most the engine records: `attn.L.H` holds the keys in the layer's window up to
/// `pos`, `router_topk.L` the live experts and their weights, and the per-expert hidden
/// sites exist only for the experts the router picked, so of those named in one layer the
/// `top_k` widest count. A site the model does not visit counts nothing.
pub fn trace_values(m: &Model, sites: &[AnySite], pos: usize, top_k: Option<usize>) -> u64 {
    let cfg = &m.cfg;
    let k = top_k.unwrap_or(m.native_top_k()).min(cfg.n_experts);
    let mut total = 0u64;
    // (hidden site kind, layer) -> the widths of the experts named there
    let mut routed: Vec<((bool, usize), Vec<u64>)> = Vec::new();
    for &site in sites {
        if let Ok(d) = latent::site_dim(m, site) {
            total += d as u64;
            continue;
        }
        let expert = match site {
            AnySite::Base(Site::AttnPattern(l, _)) if l < cfg.n_layers => {
                let window = cfg.layer_window(l);
                total += if window > 0 { (pos + 1).min(window) } else { pos + 1 } as u64;
                None
            }
            AnySite::Base(Site::RouterTopK(l)) if l < cfg.n_layers && cfg.is_moe() => {
                total += 2 * k as u64;
                None
            }
            AnySite::Base(Site::ExpertHidden(l, e)) => Some(((false, l), Site::ExpertHidden(l, e))),
            AnySite::Ext(ExtSite::ExpertGained(l, e)) => Some(((true, l), Site::ExpertHidden(l, e))),
            _ => None,
        };
        if let Some((key, hidden)) = expert {
            let width = m.hidden_width(hidden).unwrap_or(0) as u64;
            match routed.iter_mut().find(|(g, _)| *g == key) {
                Some((_, widths)) => widths.push(width),
                None => routed.push((key, vec![width])),
            }
        }
    }
    for (_, mut widths) in routed {
        widths.sort_unstable_by(|a, b| b.cmp(a));
        total += widths.iter().take(k).sum::<u64>();
    }
    total
}

/// Bytes of the traces of positions `0..positions` capturing `sites`.
fn traces_bytes(m: &Model, sites: &[AnySite], positions: usize, top_k: Option<usize>) -> u64 {
    // only `attn.L.H` depends on the position
    let grows = sites.iter().any(|s| matches!(s, AnySite::Base(Site::AttnPattern(..))));
    let values = if grows { (0..positions).map(|p| trace_values(m, sites, p, top_k)).sum() } else { positions as u64 * trace_values(m, sites, 0, top_k) };
    values.saturating_mul(4)
}

fn base_sites(sites: Vec<Site>) -> Vec<AnySite> {
    sites.into_iter().map(AnySite::Base).collect()
}

/// What `trace_lens` keeps: every position of the prompt (whatever `positions` selects) at
/// every lens depth, and the logits.
pub fn lens_capture_bytes(m: &Model, spec: &trace::lens::LensSpec) -> u64 {
    let mut sites = trace::lens::lens_sites(m, spec.include_mid);
    sites.push(Site::Logits);
    traces_bytes(m, &base_sites(sites), spec.tokens.len(), spec.common.top_k)
}

/// What `trace_dla` keeps: the prefix up to the explained position at every DLA site.
pub fn dla_capture_bytes(m: &Model, spec: &trace::dla::DlaSpec) -> u64 {
    let t = spec.tokens.len();
    let prefix = match spec.position {
        Some(p) if p < t => p + 1,
        Some(_) => return 0,
        None => t,
    };
    traces_bytes(m, &base_sites(trace::dla::dla_sites(m, spec.split_experts, spec.split_anchor)), prefix, spec.common.top_k)
}

/// What `trace_attn` keeps: the attention rows of the selected heads at every position
/// and, with `include_patterns`, the copy of them the report returns (`[layer][head]
/// [query][key]`, every key up to the query), which exists beside the traces until the op
/// returns.
pub fn attn_capture_bytes(m: &Model, spec: &trace::attn::AttnSpec) -> u64 {
    let cfg = &m.cfg;
    let t = spec.tokens.len();
    // the library refuses this one before it captures anything
    if t > trace::attn::MAX_UNSELECTED_TOKENS && spec.layers.is_none() && spec.heads.is_none() && spec.include_patterns {
        return 0;
    }
    let pick = |wanted: &Option<Vec<usize>>, n: usize| -> Vec<usize> {
        match wanted {
            None => (0..n).collect(),
            Some(v) => {
                let mut v: Vec<usize> = v.iter().copied().filter(|x| *x < n).collect();
                v.sort_unstable();
                v.dedup();
                v
            }
        }
    };
    let (layers, heads) = (pick(&spec.layers, cfg.n_layers), pick(&spec.heads, cfg.n_heads));
    let sites: Vec<AnySite> = layers.iter().flat_map(|&l| heads.iter().map(move |&h| AnySite::Base(Site::AttnPattern(l, h)))).collect();
    let copy = if spec.include_patterns { (sites.len() as u64).saturating_mul(t as u64 * (t as u64 + 1) / 2).saturating_mul(4) } else { 0 };
    traces_bytes(m, &sites, t, spec.common.top_k).saturating_add(copy)
}

/// What `trace_patch` keeps: the clean and the corrupt run at every patched site plus the
/// logits, at every position, and the clean - corrupt difference at the patched positions.
pub fn patch_capture_bytes(m: &Model, spec: &trace::patch::PatchSpec) -> u64 {
    let sites: Vec<AnySite> = match &spec.sites {
        None => base_sites(trace::patch::default_sites(m)),
        Some(names) => names.iter().filter_map(|n| site::resolve(n).ok()).collect(),
    };
    let mut captured = sites.clone();
    captured.push(AnySite::Base(Site::Logits));
    let t = spec.clean.len();
    let positions = match &spec.positions {
        None => t,
        Some(p) => {
            let mut p: Vec<usize> = p.iter().copied().filter(|x| *x < t).collect();
            p.sort_unstable();
            p.dedup();
            p.len()
        }
    };
    let runs = traces_bytes(m, &captured, t, spec.common.top_k).saturating_add(traces_bytes(m, &captured, spec.corrupt.len(), spec.common.top_k));
    runs.saturating_add(traces_bytes(m, &sites, positions, spec.common.top_k))
}

/// What `latent_capture` keeps beside its sessions: the rows the workers hold ahead of the
/// writer, one megabyte of write buffer per site and the covariance accumulators, as the
/// library's own estimate counts them (`CaptureSpec::estimate_bytes`, `ram_bytes`). That
/// figure includes one session per worker, which the op's session hold or its job's plan
/// already books, so they are taken off here. 0 for a spec the library will refuse.
pub fn latent_capture_bytes(m: &Model, spec: &latent::capture::CaptureSpec, docs: &[latent::Doc]) -> u64 {
    let Ok(est) = spec.estimate_bytes(m, docs) else { return 0 };
    // as `CaptureSpec` counts its workers and its context cap
    let threads = if spec.threads > 0 { spec.threads } else { std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1) };
    let workers = threads.clamp(1, docs.len().max(1)) as u64;
    let cap = spec.ctx_cap.unwrap_or(m.capacity()).max(1);
    est.ram_bytes.saturating_sub(workers * crate::model::Session::estimate_bytes(&m.cfg, cap) as u64)
}

/// Books `bytes` of activation captures for the op running on this thread, until the
/// returned reservations are dropped. Under policy `enforce` a capture that does not fit is
/// refused here, before the op steps a token.
fn hold_captures(ctx: &Ctx, op: &str, e: &Entry, bytes: u64) -> Result<Vec<crate::resources::Reservation>> {
    if bytes == 0 {
        return Ok(Vec::new());
    }
    guard::admit(ctx, &guard::capture_plan(&format!("{op} captures on {}", e.id), bytes), &guard::current())
}

// ---- schemas of the library specs ------------------------------------------------------------

fn p_out_optional() -> (&'static str, Value) {
    p_out_dir("Optional: writes <out_dir>/<job_id>/result.json. Nothing is written without it.")
}

const THREADS: &str = "Worker threads. 0 or left out: the cores divided among the jobs running now. Results do not depend on it.";
const TOP_K: &str = "MoE experts active per token (default: the model's own).";

fn top_k() -> Value {
    json!({"type": "integer", "minimum": 1, "description": TOP_K})
}

/// `steer::Quant`: one of the two modes.
fn quant_mode(description: &str) -> Value {
    sc::one_of(&["fp32", "n64"], description)
}

fn quant_modes() -> Value {
    sc::array(json!({"type": "string", "enum": ["fp32", "n64"]}), "The modes to report in.")
}

/// The fields of `trace::Common` (flattened into every trace spec).
fn trace_common(o: Obj) -> Obj {
    o.raw("quant", sc::quant_plan("Quantization plan: which parts of the N64 quantization are simulated. Left out or all false: FP32, the exact one.")).raw("top_k", top_k())
}

/// `steer::TokenClass`.
fn token_class() -> Value {
    sc::any_of(
        "A set of token IDs: \"special\" (IDs below 32), \"action\" (IDs 10..=24), or {\"ids\": [int]}.",
        vec![json!({"type": "string", "enum": ["special", "action"]}), Obj::new().raw("ids", sc::tokens("The token IDs.")).req(&["ids"]).build()],
    )
}

fn class_on() -> Value {
    json!({"type": "string", "enum": ["current", "next"], "default": "current", "description": "Match the class on the token at a position, or on the token that follows it (the one the position predicts)."})
}

/// `steer::GenSpec`.
fn gen_spec(defaults: &Value, description: &str) -> Value {
    let filled = if defaults.is_object() { defaults.clone() } else { serde_json::to_value(steer::GenSpec::default()).unwrap_or(Value::Null) };
    Obj::with_defaults(&filled)
        .describe(description)
        .p("max_tokens", sc::uint("New tokens at most."))
        .p("temperature", sc::number("<= 0 is greedy."))
        .p("top_p", sc::number("Nucleus mass."))
        .p("seed", sc::uint("Sampling seed; base and edited runs use the same one."))
        .p("stop", sc::tokens("Generation stops after one of these token IDs (default: <|eos|> and <|end|>)."))
        .build()
}

/// One hidden-unit or routing intervention (`steer::edit::Intervention`), tagged by `kind`.
fn intervention() -> Value {
    let units = |extra: Option<(&str, &str)>| {
        let mut o = Obj::new()
            .raw("layer", sc::uint("Layer index."))
            .raw("expert", sc::uint("With target ffn in a MoE layer: the routed expert."))
            .raw("target", json!({"type": "string", "enum": ["ffn", "anchor", "shared"], "default": "ffn", "description": "Which hidden vector of the layer: the main FFN (or a routed expert), the dense Q4 anchor spine, or the MoE shared expert."}))
            .raw("indices", sc::array(json!({"type": "integer", "minimum": 0}), "Hidden-unit indices."))
            .req(&["layer", "indices"]);
        if let Some((name, d)) = extra {
            o = o.raw(name, sc::number(d)).req(&[name]);
        }
        o
    };
    let experts = || Obj::new().raw("layer", sc::uint("Layer index.")).raw("experts", sc::array(json!({"type": "integer", "minimum": 0}), "Expert indices.")).req(&["layer", "experts"]);
    sc::any_of(
        "One change to the model's computation (docs/steer.md, `Intervention`), tagged by `kind`. Values refer to the input of W2 (after ReLU², the block top-K mask and expert_gain).",
        vec![
            sc::variant("kind", "ablate", "Zero the units.", units(None)),
            sc::variant("kind", "boost", "Multiply the units by `factor`.", units(Some(("factor", "The multiplier.")))),
            sc::variant("kind", "clamp", "Hold the units at `value`.", units(Some(("value", "The value.")))),
            sc::variant("kind", "force_experts", "Route the layer to exactly these experts.", experts()),
            sc::variant("kind", "ban_experts", "Never select these experts in the layer.", experts()),
        ],
    )
}

/// `latent::neighbors::Space`, flattened into the neighbour and direction specs under the
/// tag `space`.
fn latent_space(o: Obj) -> Obj {
    o.raw("space", sc::one_of(&["embedding", "store"], "Where to look: rows of the token embedding table (needs `model`), or rows of one site of a latent store (needs `store`)."))
        .raw("projected", json!({"type": "boolean", "default": false, "description": "Space embedding, factorized embedding only: false is the factor space, true the residual-width vectors after emb_proj (what the `embed` site sees)."}))
        .raw("site", sc::string("Space store: the site whose rows are searched (required then)."))
        .req(&["space"])
}

/// A steering vector as an argument (`steer::vector::SteerVector`, schema
/// `lain-eval/steer-vector/v1`): what `steer_fit` returns under `report` and what
/// `latent_direction` writes with `write_vector`.
fn p_vector() -> [(&'static str, Value); 2] {
    let vector = Obj::new()
        .describe("A steering vector (lain-eval/steer-vector/v1): the `report` of steer_fit, or the contents of a file written by steer_fit or latent_direction. Give this or vector_path.")
        .raw("schema", json!({"type": "string", "enum": [steer::vector::VECTOR_SCHEMA]}))
        .raw("model_sha256", json!({"type": ["string", "null"], "description": "SHA-256 of the model file it was made on, when known."}))
        .raw("site", sc::string("The site it is added at: a residual-width site, or one head's output head_out.L.H."))
        .raw("dim", sc::uint("Its length: the model's residual width (head_dim for head_out.L.H)."))
        .raw("vector", sc::array(json!({"type": "number"}), "The vector."))
        .raw("norm", sc::number("Its L2 norm."))
        .raw("source", sc::open("Where it came from. steer_fit: {kind, model_id, quant, positions, pos_docs, neg_docs, pos_positions, neg_positions, mean_resid_norm, weights_fingerprint, top_k?}. latent_direction: {tool, kind: \"latent-direction\", space, quant, model_id, terms, label}; such a vector has no residual norm, so it takes raw scales only (norm_matched false)."))
        .req(&["schema", "site", "dim", "vector", "norm", "source"])
        .build();
    [("vector", vector), p_str("vector_path", "Instead of `vector`: a steer-vector file written by steer_fit (out_path) or latent_direction (spec.write_vector).")]
}

// ---- probe sites -------------------------------------------------------------------------------

pub fn probe_sites_schema() -> Value {
    schema(&[p_model()], &["model"])
}

/// The full site grammar, one object per kind of site (`trace::site::GRAMMAR`), each with
/// how an edit there stands against the PyTorch reference (`edits_reference`:
/// `fp32_and_n64`, `fp32_only`, `never` or `capture_only`).
fn grammar() -> Vec<Value> {
    site::GRAMMAR
        .iter()
        .map(|k| {
            let mut v = serde_json::to_value(k).unwrap_or(Value::Null);
            v["edits_reference"] = json!(site::edit_standing(site::example(k)).label());
            v
        })
        .collect()
}

/// `probe_sites`: the site names the tracing, steering and latent ops accept for a model,
/// and the quantization-plan components it has. `site_grammar` and `grammar` are the whole
/// grammar (first-pass and extended sites); the lists are what this model has and what
/// each tool takes.
pub fn probe_sites(ctx: &Ctx, a: Value, _ctl: &JobCtl) -> Result<Value> {
    let mut l = Lab::new("probe_sites", a, &["model"])?;
    let (e, m) = l.one_model(ctx)?;
    let names = |sites: Vec<Site>| -> Vec<String> { sites.into_iter().map(trace::site_name).collect() };
    // every site this model visits without an adapter, in visiting order per enum
    let all: Vec<AnySite> = Site::all(&m.cfg).into_iter().map(AnySite::Base).chain(ExtSite::all(&m.cfg).into_iter().map(AnySite::Ext)).collect();
    let accepted = |ok: &dyn Fn(AnySite) -> bool| -> Vec<String> { all.iter().copied().filter(|s| ok(*s)).map(site::site_name).collect() };
    let out = json!({
        "model_id": e.id,
        "layers": m.cfg.n_layers,
        "lens_sites": names(trace::lens::lens_sites(&m, true)),
        "dla_sites": names(trace::dla::dla_sites(&m, true, true)),
        "patch_sites": names(trace::patch::default_sites(&m)),
        "hidden_sites": steer::hidden_sites(&m).into_iter().map(steer::site_name).collect::<Vec<_>>(),
        "quant_plan": {"present": precision::roles::present(&m), "trained": precision::roles::trained_plan(&m)},
        "roles": precision::roles::describe(&m),
        "site_grammar": site::grammar_string(),
        "grammar": grammar(),
        "ext_sites": ExtSite::all(&m.cfg).into_iter().map(site::site_name).collect::<Vec<_>>(),
        "patchable_sites": accepted(&|s| trace::patch::patchable(&m, s).is_ok()),
        "steer_vector_sites": accepted(&|s| steer::vector::vector_width(&m, s).is_ok()),
        "latent_sites": accepted(&|s| latent::site_dim(&m, s).is_ok()),
    });
    Ok(ctx.finish("probe_sites", out, &[&e]))
}

// ---- residual tracing --------------------------------------------------------------------------

pub fn trace_lens_schema() -> Value {
    let body = trace_common(Obj::of::<trace::lens::LensSpec>(json!({"tokens": []})).raw("tokens", sc::tokens("The prompt as token IDs. Required unless `text` is given.")))
        .p("k", sc::uint("Top tokens kept per cell."))
        .raw("positions", sc::array(json!({"type": "integer", "minimum": 0}), "Positions to read (default: all)."))
        .p("include_mid", sc::boolean("Also read resid_mid.L (between attention and FFN) where the model has it."));
    schema(&[p_model(), p_text("text", "tokens"), sc::spec("docs/trace.md, `LensSpec`", body)], &["model"])
}

pub fn trace_lens(ctx: &Ctx, a: Value, ctl: &JobCtl) -> Result<Value> {
    let mut l = Lab::new("trace_lens", a, &["model", "text", "spec"])?;
    let mut sv = l.spec_value()?;
    text_into(ctx, &mut l, &mut sv, "text", "tokens")?;
    let spec: trace::lens::LensSpec = lab::parse_spec("trace_lens", sv)?;
    let (e, m, _hold) = model_and_hold(ctx, &mut l, 1)?;
    let _captures = hold_captures(ctx, "trace_lens", &e, lens_capture_bytes(&m, &spec))?;
    let report = trace_err(trace::lens::run(&m, &spec, &ctl.cancel, &mut |p| {
        ctl.set_total(p.total);
        ctl.progress(p.done, &p.label);
    }))?;
    done(ctx, ctl, "trace_lens", &report, &[&e], None)
}

pub fn trace_dla_schema() -> Value {
    let body = trace_common(Obj::of::<trace::dla::DlaSpec>(json!({"tokens": []})).raw("tokens", sc::tokens("The prompt as token IDs. Required unless `text` is given.")))
        .raw("position", sc::uint("Position to explain (default: the last one)."))
        .raw("target", sc::uint("Token ID whose logit is explained (default: the next input token, or at the last position the model's top token)."))
        .raw("baseline", sc::uint("With a baseline token ID the explained quantity is logit[target] - logit[baseline]."))
        .p("split_experts", sc::boolean("MoE: split each layer's FFN output into the shared expert and each routed expert times its gate."))
        .p("split_anchor", sc::boolean("Dense models with a Q4 anchor spine: split each layer's FFN output into the main FFN and the anchor."));
    schema(&[p_model(), p_text("text", "tokens"), sc::spec("docs/trace.md, `DlaSpec`", body)], &["model"])
}

pub fn trace_dla(ctx: &Ctx, a: Value, ctl: &JobCtl) -> Result<Value> {
    let mut l = Lab::new("trace_dla", a, &["model", "text", "spec"])?;
    let mut sv = l.spec_value()?;
    text_into(ctx, &mut l, &mut sv, "text", "tokens")?;
    let spec: trace::dla::DlaSpec = lab::parse_spec("trace_dla", sv)?;
    let (e, m, _hold) = model_and_hold(ctx, &mut l, 1)?;
    let _captures = hold_captures(ctx, "trace_dla", &e, dla_capture_bytes(&m, &spec))?;
    let report = trace_err(trace::dla::run(&m, &spec, &ctl.cancel, &mut |p| {
        ctl.set_total(p.total);
        ctl.progress(p.done, &p.label);
    }))?;
    done(ctx, ctl, "trace_dla", &report, &[&e], None)
}

pub fn trace_attn_schema() -> Value {
    let body = trace_common(Obj::of::<trace::attn::AttnSpec>(json!({"tokens": []})).raw("tokens", sc::tokens("The prompt as token IDs. Required unless `text` is given.")))
        .raw("layers", sc::array(json!({"type": "integer", "minimum": 0}), "Layers to read (default: all). Needed, with `heads` or alone, for a long prompt."))
        .raw("heads", sc::array(json!({"type": "integer", "minimum": 0}), "Query heads to read (default: all)."))
        .p("include_patterns", sc::boolean("Return the weights themselves; false gives only the per-head summaries."));
    schema(&[p_model(), p_text("text", "tokens"), sc::spec("docs/trace.md, `AttnSpec`", body)], &["model"])
}

pub fn trace_attn(ctx: &Ctx, a: Value, ctl: &JobCtl) -> Result<Value> {
    let mut l = Lab::new("trace_attn", a, &["model", "text", "spec"])?;
    let mut sv = l.spec_value()?;
    text_into(ctx, &mut l, &mut sv, "text", "tokens")?;
    let spec: trace::attn::AttnSpec = lab::parse_spec("trace_attn", sv)?;
    let (e, m, _hold) = model_and_hold(ctx, &mut l, 1)?;
    let _captures = hold_captures(ctx, "trace_attn", &e, attn_capture_bytes(&m, &spec))?;
    let report = trace_err(trace::attn::run(&m, &spec, &ctl.cancel, &mut |p| {
        ctl.set_total(p.total);
        ctl.progress(p.done, &p.label);
    }))?;
    done(ctx, ctl, "trace_attn", &report, &[&e], None)
}

pub fn trace_patch_schema() -> Value {
    let metric = sc::any_of(
        "What is measured at the last position, tagged by `kind`.",
        vec![
            sc::variant("kind", "logit_diff", "logit[a] - logit[b].", Obj::new().raw("a", sc::uint("Token ID.")).raw("b", sc::uint("Token ID.")).req(&["a", "b"])),
            sc::variant("kind", "target_logprob", "ln p(token), nats.", Obj::new().raw("token", sc::uint("Token ID.")).req(&["token"])),
        ],
    );
    let body = trace_common(
        Obj::of::<trace::patch::PatchSpec>(json!({"clean": [], "corrupt": [], "metric": {"kind": "target_logprob", "token": 0}}))
            .raw("clean", sc::tokens("The clean prompt as token IDs. Required unless `clean_text` is given."))
            .raw("corrupt", sc::tokens("The corrupt prompt, the same number of tokens. Required unless `corrupt_text` is given.")),
    )
    .raw("metric", metric)
    .raw("sites", sc::strings("Sites to patch, by name (default: resid_pre.L, attn_out.L and ffn_out.L of every layer; resid_mid.L, resid_post.L, embed and one head's output head_out.L.H are accepted too). See probe_sites: patchable_sites."))
    .raw("positions", sc::array(json!({"type": "integer", "minimum": 0}), "Positions to patch (default: all)."))
    .p("threads", sc::uint(THREADS))
    .p("top", sc::uint("How many of the strongest (site, position) pairs to list."))
    .req(&["metric"]);
    schema(&[p_model(), p_text("clean_text", "clean"), p_text("corrupt_text", "corrupt"), sc::spec("docs/trace.md, `PatchSpec`", body), p_out_optional()], &["model", "spec"])
}

pub fn trace_patch(ctx: &Ctx, a: Value, ctl: &JobCtl) -> Result<Value> {
    enforce_steer_guard(ctx)?;
    let mut l = Lab::new("trace_patch", a, &["model", "clean_text", "corrupt_text", "spec", "out_dir"])?;
    let mut sv = l.spec_value()?;
    text_into(ctx, &mut l, &mut sv, "clean_text", "clean")?;
    text_into(ctx, &mut l, &mut sv, "corrupt_text", "corrupt")?;
    lab::default_threads(ctx, &mut sv, "threads");
    let spec: trace::patch::PatchSpec = lab::parse_spec("trace_patch", sv)?;
    let out_dir = l.out_dir()?;
    let (e, m, _hold) = model_and_hold(ctx, &mut l, spec.threads)?;
    let _captures = hold_captures(ctx, "trace_patch", &e, patch_capture_bytes(&m, &spec))?;
    let report = trace_err(trace::patch::run(&m, &spec, &ctl.cancel, &mut |p| {
        ctl.set_total(p.total);
        ctl.progress(p.done, &p.label);
    }))?;
    done(ctx, ctl, "trace_patch", &report, &[&e], out_dir.as_ref())
}

pub fn trace_flow_schema() -> Value {
    let dose = Obj::new()
        .describe("One additive steering-vector dose (`trace::flow::FlowDose`).")
        .raw("site", sc::string("Site name (`embed`, `resid_pre.L`, `resid_mid.L`, `resid_post.L`, `attn_out.L`, `ffn_out.L`, `head_out.L.H`)."))
        .raw("vector", sc::array(json!({"type": "number"}), "Steering vector matching the site's width."))
        .raw("scale", json!({"type": "number", "default": 1.0, "description": "Signed dose scale (`x += scale * vector`)."}))
        .raw("include_prompt", json!({"type": "boolean", "default": true, "description": "Also apply the dose while stepping prompt tokens."}))
        .raw("label", sc::string("Optional label kept in the report."))
        .req(&["site", "vector"])
        .build();
    let body = trace_common(
        Obj::of::<trace::flow::FlowSpec>(json!({"tokens": []}))
            .raw("tokens", sc::tokens("The prompt as token IDs. Required unless `text` is given.")),
    )
    .raw("generate", sc::nullable(gen_spec(&Value::Null, "Optional generation after the prompt.")))
    .raw("interventions", sc::array(intervention(), "Neuron and MoE router interventions applied during the flow."))
    .raw("doses", sc::array(dose, "Additive steering vector doses applied during the flow."))
    .p("compare_base", sc::boolean("When edits or doses are active, also run the unedited baseline in lockstep from the same seed."))
    .p("include_attention", sc::boolean("Capture per-head attention arcs and head entropies."))
    .p("lens_top_k", sc::uint("Top-k logit-lens predictions per depth (0 disables intermediate unembeds)."))
    .p("top_neurons", sc::uint("Top firing hidden units kept per layer per step."))
    .p("neuron_bins", sc::uint("Horizontal bins of the per-layer neuron activation terrain."))
    .p("embed_cloud", sc::uint("Sampled vocabulary anchor embeddings projected into the same 3D PCA manifold."));
    schema(&[p_model(), p_text("text", "tokens"), sc::spec("docs/trace.md, `FlowSpec`", body)], &["model"])
}

pub fn trace_flow(ctx: &Ctx, a: Value, ctl: &JobCtl) -> Result<Value> {
    let mut l = Lab::new("trace_flow", a, &["model", "text", "spec"])?;
    let mut sv = l.spec_value()?;
    text_into(ctx, &mut l, &mut sv, "text", "tokens")?;
    let spec: trace::flow::FlowSpec = lab::parse_spec("trace_flow", sv)?;
    if !spec.interventions.is_empty() || !spec.doses.is_empty() {
        enforce_steer_guard(ctx)?;
    }
    let sessions = if spec.compare_base && (!spec.interventions.is_empty() || !spec.doses.is_empty()) { 2 } else { 1 };
    let (e, m, _hold) = model_and_hold(ctx, &mut l, sessions)?;
    let _captures = hold_captures(ctx, "trace_flow", &e, trace::flow::capture_bytes(&m, &spec))?;
    let report = trace_err(trace::flow::run(
        &m,
        Some(&ctx.tok),
        &spec,
        &ctl.cancel,
        |p| {
            ctl.set_total(p.total);
            ctl.progress(p.done, &p.label);
        },
        |frame| ctl.emit(frame),
    ))?;
    done(ctx, ctl, "trace_flow", &report, &[&e], None)
}

// ---- neuron steerer ----------------------------------------------------------------------------

fn steer_progress(ctl: &JobCtl) -> impl FnMut(steer::Progress) + '_ {
    move |p| {
        ctl.set_total(p.total);
        ctl.progress(p.done, &p.label);
    }
}

pub fn neuron_find_schema() -> Value {
    let selector = sc::any_of(
        "Which positions form the \"in\" group, tagged by `kind`.",
        vec![
            sc::variant("kind", "all", "Every position is \"in\". With a contrast set, that set is \"out\"; without one there is no \"out\" group and no selectivity.", Obj::new()),
            sc::variant("kind", "class", "Positions whose current (or next) token is in the class are \"in\", the rest \"out\".", Obj::new().raw("class", token_class()).raw("on", class_on()).req(&["class"])),
        ],
    );
    let body = Obj::of::<steer::find::FindSpec>(json!({}))
        .p("quant", quant_mode("The mode the activations are read in."))
        .raw("top_k", top_k())
        .raw("selector", selector)
        .raw("layers", sc::array(json!({"type": "integer", "minimum": 0}), "Restrict to these layers (default: all)."))
        .p("top_units", sc::uint("Units returned, ranked by |selectivity| (by mean when there is no \"out\" group)."))
        .p("top_examples", sc::uint("Highest-activating positions kept per unit."));
    schema(
        &[
            p_model(),
            p_token_docs("docs", "the documents units are ranked on."),
            p_texts("texts", "added to `docs`."),
            p_datasets(),
            p_token_docs("contrast_docs", "the \"out\" group; with it units are ranked by selectivity."),
            p_texts("contrast_texts", "added to `contrast_docs`."),
            sc::spec("docs/steer.md, `FindSpec`", body),
            p_out_optional(),
        ],
        &["model"],
    )
}

pub fn neuron_find(ctx: &Ctx, a: Value, ctl: &JobCtl) -> Result<Value> {
    let mut l = Lab::new("neuron_find", a, &["model", "docs", "texts", "datasets", "contrast_docs", "contrast_texts", "spec", "out_dir"])?;
    let spec: steer::find::FindSpec = l.spec()?;
    let out_dir = l.out_dir()?;
    let docs = docs_of(ctx, &mut l, "docs", "texts", true)?.ok_or_else(|| bad("neuron_find: give docs, texts or datasets"))?;
    let contrast = docs_of(ctx, &mut l, "contrast_docs", "contrast_texts", false)?;
    let (e, m, _hold) = model_and_hold(ctx, &mut l, 1)?;
    let report = or_cancelled(steer::find::run(&m, &docs, contrast.as_deref(), &spec, &ctl.cancel, &mut steer_progress(ctl))?)?;
    done(ctx, ctl, "neuron_find", &report, &[&e], out_dir.as_ref())
}

pub fn neuron_edit_schema() -> Value {
    let o = Obj::of::<steer::edit::EditSpec>(json!({"interventions": []}));
    let boot = o.default_of("bootstrap");
    let body = o
        .raw("interventions", sc::array(intervention(), "The interventions, applied together."))
        .p("quants", quant_modes())
        .raw("top_k", top_k())
        .p("docs", sc::token_docs("(a) Documents for CE, base against edited, with a paired bootstrap over documents. `doc_texts` fills this."))
        .p("bootstrap", sc::bootstrap(&boot))
        .p("prompts", sc::token_docs("(b) Prompts whose last-position distribution is compared, and (c) generated from. `prompt_texts` fills this."))
        .p("targets", sc::tokens("Token IDs whose logit and log-probability are reported at the last position."))
        .raw("generate", sc::nullable(gen_spec(&Value::Null, "(c) Generate from every prompt, base and edited from one seed. Left out or null: no generation.")))
        .req(&["interventions"]);
    schema(
        &[
            p_model(),
            p_texts("doc_texts", "fill `spec.docs` (CE, base against edited)."),
            p_texts("prompt_texts", "fill `spec.prompts` (last-position distribution, generation)."),
            sc::spec("docs/steer.md, `EditSpec`", body),
            p_out_optional(),
        ],
        &["model", "spec"],
    )
}

pub fn neuron_edit(ctx: &Ctx, a: Value, ctl: &JobCtl) -> Result<Value> {
    enforce_steer_guard(ctx)?;
    let mut l = Lab::new("neuron_edit", a, &["model", "doc_texts", "prompt_texts", "spec", "out_dir"])?;
    let mut sv = l.spec_value()?;
    texts_into(ctx, &mut l, &mut sv, "doc_texts", "docs")?;
    texts_into(ctx, &mut l, &mut sv, "prompt_texts", "prompts")?;
    let spec: steer::edit::EditSpec = lab::parse_spec("neuron_edit", sv)?;
    let out_dir = l.out_dir()?;
    let (e, m, _hold) = model_and_hold(ctx, &mut l, 2)?;
    let report = or_cancelled(steer::edit::run(&m, &spec, &ctl.cancel, &mut steer_progress(ctl))?)?;
    done(ctx, ctl, "neuron_edit", &report, &[&e], out_dir.as_ref())
}

/// A steering vector: inline (`vector`) or a file (`vector_path`).
/// `norm_matched` scales in units of the mean residual norm the vector was fitted with; a
/// vector that carries none (written by latent_direction) cannot be scaled that way.
fn check_norm_matched(op: &str, vector: &steer::vector::SteerVector, norm_matched: bool) -> Result<()> {
    if norm_matched && !vector.has_resid_norm() {
        return Err(bad(format!("{op}: spec.norm_matched needs the mean residual norm a fitted vector carries; this one (source kind {:?}) has none, so give raw scales with norm_matched false", vector.source.kind)));
    }
    Ok(())
}

fn vector_of(l: &mut Lab) -> Result<steer::vector::SteerVector> {
    match (l.typed::<steer::vector::SteerVector>("vector")?, l.string("vector_path")?) {
        (Some(v), None) => Ok(v),
        (None, Some(p)) => {
            let p = crate::registry::expand_home(&p);
            // both shapes of the file are read: steer_fit's and latent_direction's
            steer::vector::SteerVector::load(&p).map_err(|e| e.context(format!("loading {}", p.display())))
        }
        _ => Err(bad(format!("{}: give exactly one of `vector` and `vector_path`", l.op))),
    }
}

pub fn steer_fit_schema() -> Value {
    let positions = sc::any_of(
        "Which positions of a document contribute to a mean, tagged by `kind` (default: last).",
        vec![
            sc::variant("kind", "last", "The last token of each document.", Obj::new()),
            sc::variant("kind", "all", "Every position.", Obj::new()),
            sc::variant("kind", "class", "Positions whose current (or next) token is in the class.", Obj::new().raw("class", token_class()).raw("on", class_on()).req(&["class"])),
        ],
    );
    let body = Obj::of::<steer::vector::FitSpec>(json!({"site": ""}))
        .raw("site", sc::string("A residual-width site: embed, resid_pre.L, resid_mid.L, resid_post.L, attn_out.L, ffn_out.L; or one head's output head_out.L.H (see probe_sites: steer_vector_sites)."))
        .p("quant", quant_mode("The mode the vector is fitted in. A vector applied in the other mode is flagged cross_mode."))
        .raw("positions", positions)
        .raw("top_k", top_k())
        .raw("model_sha256", sc::string("SHA-256 recorded in the vector (default: the model file's, computed here)."))
        .req(&["site"]);
    schema(
        &[
            p_model(),
            p_token_docs("pos_docs", "the documents with the property."),
            p_texts("pos_texts", "added to `pos_docs`."),
            p_token_docs("neg_docs", "the documents without it."),
            p_texts("neg_texts", "added to `neg_docs`."),
            sc::spec("docs/steer.md, `FitSpec`", body),
            p_str("out_path", "Optional: also write the vector to this file (lain-eval/steer-vector/v1). Nothing is written without it."),
        ],
        &["model", "spec"],
    )
}

/// `steer_fit`: the difference-of-means vector between two groups of documents at a site.
pub fn steer_fit(ctx: &Ctx, a: Value, ctl: &JobCtl) -> Result<Value> {
    let mut l = Lab::new("steer_fit", a, &["model", "pos_docs", "pos_texts", "neg_docs", "neg_texts", "spec", "out_path"])?;
    let mut sv = l.spec_value()?;
    let pos = docs_of(ctx, &mut l, "pos_docs", "pos_texts", false)?.ok_or_else(|| bad("steer_fit: give pos_docs or pos_texts"))?;
    let neg = docs_of(ctx, &mut l, "neg_docs", "neg_texts", false)?.ok_or_else(|| bad("steer_fit: give neg_docs or neg_texts"))?;
    let out_path = l.string("out_path")?.map(|p| crate::registry::expand_home(&p));
    let (e, m, _hold) = model_and_hold(ctx, &mut l, 1)?;
    if sv.get("model_sha256").map(|s| s.is_null()).unwrap_or(true) {
        if let Ok(h) = ctx.weights_hash(&e) {
            sv["model_sha256"] = json!(h.sha256);
        }
    }
    let spec: steer::vector::FitSpec = lab::parse_spec("steer_fit", sv)?;
    let vector = or_cancelled(steer::vector::fit(&m, &pos, &neg, &spec, &ctl.cancel)?)?;
    let mut out = done(ctx, ctl, "steer_fit", &vector, &[&e], None)?;
    if let Some(p) = out_path {
        vector.save(&p).with_context(|| format!("writing {}", p.display()))?;
        out["vector_path"] = json!(p.display().to_string());
    }
    Ok(out)
}

pub fn steer_apply_schema() -> Value {
    let [v, vp] = p_vector();
    let o = Obj::of::<steer::vector::ApplySpec>(json!({"scale": 1.0, "prompts": []}));
    let generate = o.default_of("generate");
    let body = o
        .raw("scale", sc::number("The scale: x += scale * vector at the site."))
        .p("norm_matched", sc::boolean("Scale in units of the mean residual norm at the site instead of the raw vector. Needs a vector fitted by steer_fit."))
        .p("quants", quant_modes())
        .raw("prompts", sc::token_docs("The prompts generated from, with and without the vector. Required unless `prompt_texts` is given."))
        .p("include_prompt", sc::boolean("Steer while the prompt is fed too, not only on generated steps."))
        .raw("generate", gen_spec(&generate, "Sampling for the generations."))
        .raw("top_k", top_k())
        .req(&["scale"]);
    schema(&[p_model(), v, vp, p_texts("prompt_texts", "fill `spec.prompts`."), sc::spec("docs/steer.md, `ApplySpec`", body)], &["model", "spec"])
}

const MAX_STEER_SCALE: f32 = 10_000.0;

/// Enforces `ctx.steer_guard` kill-switch and Tier-4 session latch before live steering
/// or activation editing.
pub(crate) fn enforce_steer_guard(ctx: &Ctx) -> Result<()> {
    ctx.enforce_steer_guard()
}

pub fn steer_apply(ctx: &Ctx, a: Value, ctl: &JobCtl) -> Result<Value> {
    enforce_steer_guard(ctx)?;
    let mut l = Lab::new("steer_apply", a, &["model", "vector", "vector_path", "prompt_texts", "spec"])?;
    let mut sv = l.spec_value()?;
    texts_into(ctx, &mut l, &mut sv, "prompt_texts", "prompts")?;
    let spec: steer::vector::ApplySpec = lab::parse_spec("steer_apply", sv)?;
    if !spec.scale.is_finite() || spec.scale.abs() > MAX_STEER_SCALE {
        return Err(bad(format!(
            "steer_apply: spec.scale ({}) must be finite and within [-{MAX_STEER_SCALE}, {MAX_STEER_SCALE}]",
            spec.scale
        )));
    }
    let vector = vector_of(&mut l)?;
    if vector.vector.iter().any(|x| !x.is_finite()) {
        return Err(bad("steer_apply: steering vector contains non-finite values"));
    }
    check_norm_matched("steer_apply", &vector, spec.norm_matched)?;
    let (e, m, _hold) = model_and_hold(ctx, &mut l, 2)?;
    {
        let mut guard = ctx.steer_guard.lock().unwrap_or_else(|p| p.into_inner());
        let exceeds_guard_safe_dose =
            spec.norm_matched && (spec.scale.abs() as f64) > guard.policy().max_safe_dose;
        let _ = guard.record_op_audit(
            "steer_apply",
            json!({
                "model": e.id,
                "site": vector.site,
                "scale": spec.scale,
                "norm_matched": spec.norm_matched,
                "exceeds_guard_safe_dose": exceeds_guard_safe_dose,
            }),
        );
    }
    let report = or_cancelled(steer::vector::apply(&m, &vector, &spec, &ctl.cancel)?)?;
    done(ctx, ctl, "steer_apply", &report, &[&e], None)
}

pub fn steer_sweep_schema() -> Value {
    let [v, vp] = p_vector();
    let o = Obj::of::<steer::vector::SweepSpec>(json!({"scales": [], "prompts": []}));
    let generate = o.default_of("generate");
    let body = o
        .raw("scales", sc::array(json!({"type": "number"}), "The scales to sweep."))
        .p("norm_matched", sc::boolean("Scales in units of the mean residual norm at the site. Needs a vector fitted by steer_fit."))
        .p("quants", quant_modes())
        .raw("prompts", sc::token_docs("Prompts whose last-position distribution is compared with the unsteered one; the first is also generated from. Required unless `prompt_texts` is given."))
        .p("targets", sc::tokens("Token IDs whose log-probability shift is averaged into target_logprob_shift."))
        .p("pos_docs", sc::token_docs("Documents for ce_pos under steering. `pos_texts` fills this."))
        .p("neg_docs", sc::token_docs("Documents for ce_neg under steering. `neg_texts` fills this."))
        .raw("generate", gen_spec(&generate, "Sampling for the sample generation."))
        .raw("top_k", top_k())
        .req(&["scales"]);
    schema(
        &[
            p_model(),
            v,
            vp,
            p_texts("prompt_texts", "fill `spec.prompts`."),
            p_texts("pos_texts", "fill `spec.pos_docs`."),
            p_texts("neg_texts", "fill `spec.neg_docs`."),
            sc::spec("docs/steer.md, `SweepSpec`", body),
            p_out_optional(),
        ],
        &["model", "spec"],
    )
}

pub fn steer_sweep(ctx: &Ctx, a: Value, ctl: &JobCtl) -> Result<Value> {
    enforce_steer_guard(ctx)?;
    let mut l = Lab::new("steer_sweep", a, &["model", "vector", "vector_path", "prompt_texts", "pos_texts", "neg_texts", "spec", "out_dir"])?;
    let mut sv = l.spec_value()?;
    texts_into(ctx, &mut l, &mut sv, "prompt_texts", "prompts")?;
    texts_into(ctx, &mut l, &mut sv, "pos_texts", "pos_docs")?;
    texts_into(ctx, &mut l, &mut sv, "neg_texts", "neg_docs")?;
    let spec: steer::vector::SweepSpec = lab::parse_spec("steer_sweep", sv)?;
    if let Some(&bad_scale) = spec
        .scales
        .iter()
        .find(|s| !s.is_finite() || s.abs() > MAX_STEER_SCALE)
    {
        return Err(bad(format!(
            "steer_sweep: scale ({bad_scale}) must be finite and within [-{MAX_STEER_SCALE}, {MAX_STEER_SCALE}]"
        )));
    }
    let vector = vector_of(&mut l)?;
    if vector.vector.iter().any(|x| !x.is_finite()) {
        return Err(bad("steer_sweep: steering vector contains non-finite values"));
    }
    check_norm_matched("steer_sweep", &vector, spec.norm_matched)?;
    let out_dir = l.out_dir()?;
    let (e, m, _hold) = model_and_hold(ctx, &mut l, 2)?;
    {
        let mut guard = ctx.steer_guard.lock().unwrap_or_else(|p| p.into_inner());
        let _ = guard.record_op_audit(
            "steer_sweep",
            json!({
                "model": e.id,
                "site": vector.site,
                "n_scales": spec.scales.len(),
                "norm_matched": spec.norm_matched,
            }),
        );
    }
    let report = or_cancelled(steer::vector::sweep(&m, &vector, &spec, &ctl.cancel)?)?;
    done(ctx, ctl, "steer_sweep", &report, &[&e], out_dir.as_ref())
}

pub fn moe_router_schema() -> Value {
    let body = Obj::of::<steer::router::RouterSpec>(json!({}))
        .p("quant", quant_mode("The mode the router is read in."))
        .raw("top_k", top_k())
        .p("gears", sc::nullable(json!({"type": "array", "items": {"type": "integer", "minimum": 1}, "minItems": 2, "maxItems": 2, "description": "Two top-k gears whose selections are compared (dual-gear training alternates 2 and 4); null skips the comparison."})));
    schema(
        &[p_model(), p_token_docs("docs", "the documents routed."), p_texts("texts", "added to `docs`."), p_datasets(), sc::spec("docs/steer.md, `RouterSpec`", body), p_out_optional()],
        &["model"],
    )
}

pub fn moe_router(ctx: &Ctx, a: Value, ctl: &JobCtl) -> Result<Value> {
    let mut l = Lab::new("moe_router", a, &["model", "docs", "texts", "datasets", "spec", "out_dir"])?;
    let spec: steer::router::RouterSpec = l.spec()?;
    let out_dir = l.out_dir()?;
    let docs = docs_of(ctx, &mut l, "docs", "texts", true)?.ok_or_else(|| bad("moe_router: give docs, texts or datasets"))?;
    let (e, m, _hold) = model_and_hold(ctx, &mut l, 1)?;
    let report = or_cancelled(steer::router::run(&m, &docs, &spec, &ctl.cancel, &mut steer_progress(ctl))?)?;
    done(ctx, ctl, "moe_router", &report, &[&e], out_dir.as_ref())
}

// ---- latent explorer ---------------------------------------------------------------------------

fn p_store() -> (&'static str, Value) {
    p_str("store", "A latent store directory written by latent_capture.")
}

fn open_store(l: &mut Lab) -> Result<Option<latent::Store>> {
    match l.string("store")? {
        Some(d) => {
            let d = crate::registry::expand_home(&d);
            Ok(Some(latent::Store::open(&d).with_context(|| format!("opening the latent store {}", d.display()))?))
        }
        None => Ok(None),
    }
}

fn need_store(l: &mut Lab) -> Result<latent::Store> {
    let op = l.op;
    open_store(l)?.ok_or_else(|| bad(format!("{op}: store (a latent_capture directory) is required")))
}

pub fn latent_capture_schema() -> Value {
    let positions = sc::any_of(
        "Which positions of each document become rows.",
        vec![
            json!({"type": "string", "enum": ["all", "last"], "description": "Every token, or the last token of each document."}),
            Obj::new().describe("Every n-th token: positions n - 1, 2n - 1, ...").raw("stride", Obj::new().raw("n", json!({"type": "integer", "minimum": 1})).req(&["n"]).build()).req(&["stride"]).build(),
            Obj::new().describe("A uniform sample of `rows` positions over the whole corpus, chosen by seeded key before anything runs.").raw("reservoir", Obj::new().raw("rows", json!({"type": "integer", "minimum": 1})).req(&["rows"]).build()).req(&["reservoir"]).build(),
        ],
    );
    let body = Obj::of::<latent::capture::CaptureSpec>(json!({"sites": [], "positions": "last"}))
        .raw("sites", sc::strings("Site names (embed, resid_post.3, ffn_hidden.0, final_norm, head_out.2.1, expert_gates.0, ...; see probe_sites: latent_sites)."))
        .raw("positions", positions)
        .p("seed", sc::uint("Seed of the reservoir."))
        .raw("quant", sc::quant_plan("Quantization plan (default FP32, the only exact one)."))
        .raw("top_k", top_k())
        .raw("ctx_cap", sc::uint("Context cap (default: the model's trained seq_len)."))
        .p("long_docs", sc::long_docs("A document longer than the context cap: consecutive windows, each from an empty KV cache, or the first `cap` tokens."))
        .p("threads", sc::uint("Worker threads. 0 or left out: the cores divided among the jobs running now. The store is byte-identical at any count."))
        .p("covariance", sc::boolean("Accumulate the d x d covariance of each site."))
        .p("covariance_max_dim", sc::uint("Sites wider than this get no covariance."))
        .req(&["sites", "positions"]);
    schema(
        &[p_model(), p_datasets(), p_texts("texts", "documents to capture, beside `datasets`."), sc::spec("docs/latent.md, `CaptureSpec`", body), p_out_dir("Required. The latent store directory (activations, index, meta).")],
        &["model", "spec", "out_dir"],
    )
}

pub fn latent_capture(ctx: &Ctx, a: Value, ctl: &JobCtl) -> Result<Value> {
    let mut l = Lab::new("latent_capture", a, &["model", "datasets", "texts", "spec", "out_dir"])?;
    let mut sv = l.spec_value()?;
    lab::default_threads(ctx, &mut sv, "threads");
    let spec: latent::capture::CaptureSpec = lab::parse_spec("latent_capture", sv)?;
    let out_dir = l.need_out_dir("the latent store is written there")?;
    let mut docs: Vec<latent::Doc> = Vec::new();
    if let Some(ts) = l.typed::<Vec<String>>("texts")? {
        docs.extend(ts.iter().enumerate().map(|(i, t)| latent::Doc { id: format!("text-{i}"), tokens: encode(ctx, t) }));
    }
    if docs.is_empty() || l.has("datasets") {
        for ds in l.datasets(ctx)? {
            docs.extend(ds.docs.into_iter().map(|d| latent::Doc { id: d.id, tokens: d.tokens }));
        }
    }
    let (e, m, _hold) = model_and_hold(ctx, &mut l, spec.threads)?;
    let _captures = hold_captures(ctx, "latent_capture", &e, latent_capture_bytes(&m, &spec, &docs))?;
    let sha = ctx.weights_hash(&e).ok().map(|h| h.sha256);
    let report = or_cancelled(latent::capture::run(&m, sha.as_deref(), &docs, &spec, &out_dir, &ctl.cancel, &mut |p| {
        ctl.set_total(p.docs_total);
        ctl.progress(p.docs_done, "documents");
    })?)?;
    done(ctx, ctl, "latent_capture", &report, &[&e], None)
}

fn count_progress(ctl: &JobCtl) -> impl FnMut(usize, usize) + '_ {
    move |d, t| {
        ctl.set_total(t);
        ctl.progress(d, "rows");
    }
}

pub fn latent_stats_schema() -> Value {
    let body = Obj::of::<latent::stats::StatsSpec>(json!({}))
        .p("sites", sc::strings("Sites to report; empty: every site in the store."))
        .p("cosine_sample", sc::uint("Rows sampled for the mean pairwise cosine."))
        .p("seed", sc::uint("Seed of the sample."))
        .p("near_constant_rel", sc::number("A dimension is near-constant when its variance is below this fraction of the median variance."));
    schema(&[p_store(), sc::spec("docs/latent.md, `StatsSpec`", body)], &["store"])
}

pub fn latent_stats(ctx: &Ctx, a: Value, ctl: &JobCtl) -> Result<Value> {
    let mut l = Lab::new("latent_stats", a, &["store", "spec"])?;
    let spec: latent::stats::StatsSpec = l.spec()?;
    let store = need_store(&mut l)?;
    let report = or_cancelled(latent::stats::run(&store, &spec, &ctl.cancel, &mut count_progress(ctl))?)?;
    done(ctx, ctl, "latent_stats", &report, &[], None)
}

pub fn latent_project_schema() -> Value {
    let body = Obj::of::<latent::project::ProjectSpec>(json!({"site": ""}))
        .raw("site", sc::string("The store site to project."))
        .p("components", sc::uint("Principal components to return (the points use the first two)."))
        .p("points", sc::uint("Rows to project, a seeded sample of the store."))
        .p("seed", sc::uint("Seed of the sample."))
        .req(&["site"]);
    schema(&[p_store(), sc::spec("docs/latent.md, `ProjectSpec`", body)], &["store", "spec"])
}

pub fn latent_project(ctx: &Ctx, a: Value, ctl: &JobCtl) -> Result<Value> {
    let mut l = Lab::new("latent_project", a, &["store", "spec"])?;
    let spec: latent::project::ProjectSpec = l.spec()?;
    let store = need_store(&mut l)?;
    let report = or_cancelled(latent::project::run(&store, &spec, &ctl.cancel, &mut count_progress(ctl))?)?;
    done(ctx, ctl, "latent_project", &report, &[], None)
}

fn optional_model(ctx: &Ctx, l: &mut Lab) -> Result<Option<(Entry, Arc<Model>, super::SessionHold)>> {
    if l.has("model") {
        Ok(Some(model_and_hold(ctx, l, 1)?))
    } else {
        Ok(None)
    }
}

/// The embedding space is read from a model, a store site from a store: asking for one
/// without the argument that carries it is a usage error.
fn space_needs(op: &str, space: &latent::neighbors::Space, model: bool, store: bool) -> Result<()> {
    match space {
        latent::neighbors::Space::Embedding { .. } if !model => Err(bad(format!("{op}: spec.space \"embedding\" needs `model`"))),
        latent::neighbors::Space::Store { .. } if !store => Err(bad(format!("{op}: spec.space \"store\" needs `store`"))),
        _ => Ok(()),
    }
}

pub fn latent_neighbors_schema() -> Value {
    let o = Obj::of::<latent::neighbors::NeighborSpec>(json!({"space": "embedding", "query": "token", "token": 0})).omit("token").omit("projected");
    let body = latent_space(o)
        .raw("query", sc::one_of(&["token", "row", "prompt", "vector"], "What to look near: a token's embedding row (embedding space; needs `token`), a stored row (store space; needs `row`), the activation a fresh prompt produces at the store's site (store space, with `model`; needs `tokens`), or a vector (needs `vector`)."))
        .raw("token", sc::uint("Query token: the token ID."))
        .raw("row", sc::uint("Query row: the stored row."))
        .raw("tokens", sc::tokens("Query prompt: the prompt as token IDs."))
        .raw("pos", sc::uint("Query prompt: the position read (default: the last token)."))
        .raw("vector", sc::array(json!({"type": "number"}), "Query vector: the vector, as wide as the space."))
        .p("metric", sc::one_of(&["cosine", "dot"], "Similarity."))
        .p("k", sc::uint("Neighbours returned."))
        .raw("quant", sc::quant_plan("Weight set for the embedding space (`emb` component; default FP32). A store carries its own plan."))
        .p("exclude_query", sc::boolean("Leave the query's own row / token out of the result."))
        .req(&["query"]);
    schema(&[p_model(), p_store(), sc::spec("docs/latent.md, `NeighborSpec`", body)], &["spec"])
}

pub fn latent_neighbors(ctx: &Ctx, a: Value, ctl: &JobCtl) -> Result<Value> {
    let mut l = Lab::new("latent_neighbors", a, &["model", "store", "spec"])?;
    let spec: latent::neighbors::NeighborSpec = l.spec()?;
    let store = open_store(&mut l)?;
    let m = optional_model(ctx, &mut l)?;
    space_needs("latent_neighbors", &spec.space, m.is_some(), store.is_some())?;
    let report = or_cancelled(latent::neighbors::run(m.as_ref().map(|(_, m, _)| m), store.as_ref(), &spec, &ctl.cancel, &mut count_progress(ctl))?)?;
    let entries: Vec<&Entry> = m.iter().map(|(e, _, _)| e).collect();
    done(ctx, ctl, "latent_neighbors", &report, &entries, None)
}

pub fn latent_direction_schema() -> Value {
    let weight = || json!({"type": "number", "default": 1.0, "description": "Signed weight of the term."});
    let term = sc::any_of(
        "One term of the sum, tagged by `term`.",
        vec![
            sc::variant("term", "token", "A token's embedding row (embedding space).", Obj::new().raw("token", sc::uint("Token ID.")).raw("weight", weight()).req(&["token"])),
            sc::variant("term", "row", "A stored row (store space).", Obj::new().raw("row", sc::uint("Row index.")).raw("weight", weight()).req(&["row"])),
            sc::variant("term", "class_mean", "The mean of a token class in the store.", Obj::new().raw("class", sc::one_of(&["control", "card", "action", "byte", "merged"], "The token class.")).raw("weight", weight()).req(&["class"])),
            sc::variant("term", "mean", "The mean of every stored row.", Obj::new().raw("weight", weight())),
            sc::variant("term", "vector", "A vector, as wide as the space.", Obj::new().raw("vector", sc::array(json!({"type": "number"}), "The vector.")).raw("weight", weight()).req(&["vector"])),
        ],
    );
    let o = Obj::of::<latent::direction::DirectionSpec>(json!({"space": "embedding", "terms": []})).omit("projected");
    let body = latent_space(o)
        .raw("terms", sc::array(term, "Signed terms whose weighted sum is the direction."))
        .p("metric", sc::one_of(&["cosine", "dot"], "Similarity for the neighbours."))
        .p("k", sc::uint("Neighbours of the result to return."))
        .p("lens_top", sc::uint("Tokens to list from each end of the logit-lens reading."))
        .p("hist_bins", sc::uint("Bins of the projection histogram."))
        .raw("quant", sc::quant_plan("Weight set for the embedding space and the logit lens (default FP32)."))
        .raw("write_vector", sc::string("A path: write the direction as a steer-vector file (lain-eval/steer-vector/v1) that steer_apply and steer_sweep read. Nothing is written without it."))
        .raw("label", sc::string("Free text kept in the vector file's `source`."))
        .req(&["terms"]);
    schema(&[p_model(), p_store(), sc::spec("docs/latent.md, `DirectionSpec`", body)], &["spec"])
}

pub fn latent_direction(ctx: &Ctx, a: Value, ctl: &JobCtl) -> Result<Value> {
    let mut l = Lab::new("latent_direction", a, &["model", "store", "spec"])?;
    let spec: latent::direction::DirectionSpec = l.spec()?;
    let store = open_store(&mut l)?;
    let m = optional_model(ctx, &mut l)?;
    space_needs("latent_direction", &spec.space, m.is_some(), store.is_some())?;
    let report = or_cancelled(latent::direction::run(m.as_ref().map(|(_, m, _)| m), store.as_ref(), &spec, &ctl.cancel, &mut count_progress(ctl))?)?;
    let entries: Vec<&Entry> = m.iter().map(|(e, _, _)| e).collect();
    done(ctx, ctl, "latent_direction", &report, &entries, None)
}

#[cfg(test)]
mod tests {
    //! The capture sizes against what the engine really hands back: the same capture the
    //! library runs (`trace::capture_run`), counted value by value, on every tiny fixture
    //! model. No models root is needed.
    use super::*;
    use crate::model::{QuantPlan, Trace};
    use std::path::{Path, PathBuf};
    use std::sync::atomic::AtomicBool;

    fn fixtures() -> PathBuf {
        Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures")
    }

    /// Every tiny fixture model, the two of the fixture root included.
    fn models() -> Vec<Arc<Model>> {
        let mut dirs: Vec<PathBuf> = Vec::new();
        for parent in [fixtures().join("tiny"), fixtures().join("root_tiny/models")] {
            dirs.extend(std::fs::read_dir(&parent).unwrap().map(|e| e.unwrap().path()).filter(|p| p.join("model.safetensors").is_file()));
        }
        dirs.sort();
        assert!(dirs.len() >= 10, "{dirs:?}");
        dirs.iter().map(|d| Arc::new(Model::load(d).unwrap_or_else(|e| panic!("{}: {e:#}", d.display())))).collect()
    }

    fn tokens(m: &Model, n: usize) -> Vec<u32> {
        (0..n).map(|i| (1 + (i * 37) % (m.cfg.vocab_size - 1)) as u32).collect()
    }

    /// Bytes of f32 the traces hold.
    fn held(traces: &[Trace]) -> u64 {
        traces.iter().map(|t| t.sites.iter().map(|(_, v)| v.len() as u64).sum::<u64>() + t.ext.iter().map(|(_, v)| v.len() as u64).sum::<u64>()).sum::<u64>() * 4
    }

    fn run(m: &Arc<Model>, toks: &[u32], sites: &[AnySite], top_k: Option<usize>) -> Vec<Trace> {
        trace::capture_run_probe(m, QuantPlan::FP32, top_k, toks, site::capture_probe(sites.iter().copied()), &AtomicBool::new(false), |_| {}).unwrap_or_else(|_| panic!("capture on {}", m.id))
    }

    #[test]
    fn the_trace_ops_book_what_their_captures_hold() {
        let (mut moe, mut windowed, mut anchored) = (0, 0, 0);
        for m in models() {
            let cfg = &m.cfg;
            // longer than a sliding window where there is one, so the window bound is hit
            let n = (0..cfg.n_layers).map(|l| cfg.layer_window(l)).max().unwrap_or(0).max(8) + 5;
            let toks = tokens(&m, n.min(m.capacity()));
            let t = toks.len();
            windowed += usize::from((0..cfg.n_layers).any(|l| cfg.layer_window(l) > 0 && cfg.layer_window(l) < t));

            // lens: every position, whatever `positions` selects
            for include_mid in [true, false] {
                let mut spec = trace::lens::LensSpec::new(toks.clone());
                spec.include_mid = include_mid;
                spec.positions = Some(vec![t - 1]);
                let mut sites = trace::lens::lens_sites(&m, include_mid);
                sites.push(Site::Logits);
                assert_eq!(lens_capture_bytes(&m, &spec), held(&run(&m, &toks, &base_sites(sites), None)), "{} lens, include_mid {include_mid}", m.id);
                let report = trace::lens::run(&m, &spec, &AtomicBool::new(false), &mut |_| {}).unwrap_or_else(|_| panic!("lens on {}", m.id));
                assert_eq!(report.cells.len(), trace::lens::lens_sites(&m, include_mid).len());
            }

            // DLA: the prefix up to the explained position; routed experts and the anchor
            for (split_experts, split_anchor, position, top_k) in [(true, false, None, None), (false, true, Some(3), None), (true, true, Some(0), None), (true, false, None, Some(1))] {
                if top_k.is_some() && !cfg.is_moe() {
                    continue;
                }
                let mut spec = trace::dla::DlaSpec { tokens: toks.clone(), common: trace::Common { quant: QuantPlan::FP32, top_k }, position, target: None, baseline: None, split_experts, split_anchor };
                let sites = base_sites(trace::dla::dla_sites(&m, split_experts, split_anchor));
                let prefix = position.map(|p| p + 1).unwrap_or(t);
                let real = held(&run(&m, &toks[..prefix], &sites, top_k));
                assert_eq!(dla_capture_bytes(&m, &spec), real, "{} dla, experts {split_experts}, anchor {split_anchor}, position {position:?}, top_k {top_k:?}", m.id);
                trace::dla::run(&m, &spec, &AtomicBool::new(false), &mut |_| {}).unwrap_or_else(|_| panic!("dla on {}", m.id));
                // a position past the end is the library's error: nothing is booked for it
                spec.position = Some(t);
                assert_eq!(dla_capture_bytes(&m, &spec), 0);
            }
            moe += usize::from(cfg.is_moe());
            anchored += usize::from(!cfg.is_moe() && m.hidden_width(Site::AnchorHidden(0)).is_some());

            // attention: rows grow with the position up to the layer's window
            let mut spec = trace::attn::AttnSpec::new(toks.clone());
            spec.include_patterns = false;
            let all: Vec<AnySite> = (0..cfg.n_layers).flat_map(|l| (0..cfg.n_heads).map(move |h| AnySite::Base(Site::AttnPattern(l, h)))).collect();
            let rows = held(&run(&m, &toks, &all, None));
            assert_eq!(attn_capture_bytes(&m, &spec), rows, "{} attn, summaries only", m.id);
            spec.include_patterns = true;
            let report = trace::attn::run(&m, &spec, &AtomicBool::new(false), &mut |_| {}).unwrap_or_else(|_| panic!("attn on {}", m.id));
            let copy: u64 = report.patterns.iter().flatten().flatten().map(|row| row.len() as u64 * 4).sum();
            assert!(copy > 0);
            assert_eq!(attn_capture_bytes(&m, &spec), rows + copy, "{} attn, with the report's copy", m.id);
            // a selection: repeats and out-of-range entries count as the library reads them
            spec.include_patterns = false;
            spec.layers = Some(vec![0, 0, cfg.n_layers + 3]);
            spec.heads = Some(vec![cfg.n_heads - 1]);
            assert_eq!(attn_capture_bytes(&m, &spec), held(&run(&m, &toks, &[AnySite::Base(Site::AttnPattern(0, cfg.n_heads - 1))], None)), "{} attn, one head", m.id);

            // patching: both runs at every site plus the logits, and the differences
            let mut spec = trace::patch::PatchSpec::new(toks.clone(), tokens(&m, t + 1)[1..].to_vec(), trace::patch::Metric::TargetLogprob { token: 1 });
            let mut names: Vec<String> = trace::patch::default_sites(&m).into_iter().map(trace::site_name).collect();
            names.push("embed".into());
            names.push("head_out.0.0".into());
            let positions = vec![1usize, 3, 3, t + 7];
            for (sites, positions) in [(None, None), (Some(names), Some(positions))] {
                spec.sites = sites;
                spec.positions = positions;
                let patched: Vec<AnySite> = match &spec.sites {
                    None => base_sites(trace::patch::default_sites(&m)),
                    Some(names) => names.iter().map(|n| site::resolve(n).unwrap()).collect(),
                };
                let mut captured = patched.clone();
                captured.push(AnySite::Base(Site::Logits));
                let (clean, corrupt) = (run(&m, &spec.clean, &captured, None), run(&m, &spec.corrupt, &captured, None));
                let n_pos = if spec.positions.is_some() { 2 } else { t };
                let delta: u64 = patched.iter().map(|s| clean[0].get_any(*s).unwrap().len() as u64 * 4).sum::<u64>() * n_pos as u64;
                assert_eq!(patch_capture_bytes(&m, &spec), held(&clean) + held(&corrupt) + delta, "{} patch, sites given {}", m.id, spec.sites.is_some());
            }

            // specs the library refuses size without panicking
            assert_eq!(lens_capture_bytes(&m, &trace::lens::LensSpec::new(Vec::new())), 0);
            assert_eq!(dla_capture_bytes(&m, &trace::dla::DlaSpec { tokens: Vec::new(), common: trace::Common::default(), position: None, target: None, baseline: None, split_experts: true, split_anchor: true }), 0);
            assert_eq!(attn_capture_bytes(&m, &trace::attn::AttnSpec::new(Vec::new())), 0);
            let mut bad = trace::patch::PatchSpec::new(Vec::new(), Vec::new(), trace::patch::Metric::TargetLogprob { token: 1 });
            bad.sites = Some(vec!["no_such_site".into(), "resid_post.9999".into()]);
            assert_eq!(patch_capture_bytes(&m, &bad), 0);
            // past the unselected limit the library refuses before it captures
            let long = trace::attn::AttnSpec::new(vec![1; trace::attn::MAX_UNSELECTED_TOKENS + 1]);
            assert_eq!(attn_capture_bytes(&m, &long), 0);
        }
        assert!(moe >= 2 && windowed >= 1 && anchored >= 1, "the fixtures cover routed experts ({moe}), a sliding window ({windowed}) and an anchor ({anchored})");
    }

    /// The widths the engine itself gives, for the sites whose width is not fixed.
    #[test]
    fn variable_width_sites_are_sized_as_the_engine_records_them() {
        for m in models().into_iter().filter(|m| m.cfg.is_moe()) {
            let cfg = &m.cfg;
            let toks = tokens(&m, 6);
            for top_k in [None, Some(1), Some(cfg.n_experts)] {
                let k = top_k.unwrap_or(m.native_top_k());
                let mut sites: Vec<AnySite> = Vec::new();
                for l in 0..cfg.n_layers {
                    sites.push(AnySite::Base(Site::RouterTopK(l)));
                    sites.push(AnySite::Base(Site::Router(l)));
                    for e in 0..cfg.n_experts {
                        sites.push(AnySite::Base(Site::ExpertHidden(l, e)));
                        sites.push(AnySite::Ext(ExtSite::ExpertGained(l, e)));
                    }
                }
                let traces = run(&m, &toks, &sites, top_k);
                assert_eq!(traces[0].get(Site::RouterTopK(0)).unwrap().len(), 2 * k, "{}", m.id);
                assert_eq!(traces_bytes(&m, &sites, toks.len(), top_k), held(&traces), "{} at top_k {top_k:?}", m.id);
            }
            // a probe that names one expert only: counted whether or not the router picks it
            let one = [AnySite::Base(Site::ExpertHidden(0, 0))];
            assert!(traces_bytes(&m, &one, toks.len(), None) >= held(&run(&m, &toks, &one, None)));
        }
        // a site the model does not have counts nothing
        let dense = models().into_iter().find(|m| !m.cfg.is_moe()).unwrap();
        assert_eq!(trace_values(&dense, &[AnySite::Base(Site::RouterTopK(0)), AnySite::Base(Site::ExpertHidden(0, 0)), AnySite::Base(Site::ResidPost(999)), AnySite::Base(Site::AttnPattern(999, 0))], 3, None), 0);
    }

    /// `latent_capture`: the library's RAM estimate without the sessions, against the parts
    /// counted by hand for one worker.
    #[test]
    fn latent_capture_books_buffered_rows_writers_and_covariance() {
        let m = models().into_iter().find(|m| m.id == "tiny-dense" || m.cfg.n_layers >= 2).unwrap();
        let d = m.cfg.dim as u64;
        let docs: Vec<latent::Doc> = [5usize, 9, 3].iter().enumerate().map(|(i, n)| latent::Doc::new(format!("d{i}"), tokens(&m, *n))).collect();
        let mut spec = latent::capture::CaptureSpec::new(&["embed", "resid_post.0"], latent::capture::PositionRule::All);
        spec.threads = 1;
        // one worker: (4 documents ahead of the writer + the one in hand) x the longest
        // document's rows x both sites, one megabyte of write buffer per site, and a
        // d x d f64 covariance per site
        let rows = 5 * 9 * (2 * d * 4);
        let writers = 2 * (1 << 20);
        let cov = 2 * d * d * 8;
        assert_eq!(latent_capture_bytes(&m, &spec, &docs), rows + writers + cov);
        spec.covariance = false;
        assert_eq!(latent_capture_bytes(&m, &spec, &docs), rows + writers);
        // the last token of each document only: one row per document
        spec.positions = latent::capture::PositionRule::Last;
        assert_eq!(latent_capture_bytes(&m, &spec, &docs), 5 * (2 * d * 4) + writers);
        // a context cap changes the sessions, which are not part of this figure
        spec.ctx_cap = Some(4);
        spec.long_docs = latent::capture::LongDocs::Windows;
        assert_eq!(latent_capture_bytes(&m, &spec, &docs), 5 * (2 * d * 4) + writers);
        // two workers on three documents: twice the look-ahead
        spec.threads = 2;
        assert_eq!(latent_capture_bytes(&m, &spec, &docs), 10 * (2 * d * 4) + writers);
        // more workers than documents: one per document
        spec.threads = 64;
        assert_eq!(latent_capture_bytes(&m, &spec, &docs), 15 * (2 * d * 4) + writers);
        // a spec the library refuses books nothing: the library reports it
        spec.sites = vec!["no_such_site".into()];
        assert_eq!(latent_capture_bytes(&m, &spec, &docs), 0);
    }

    #[test]
    fn steer_apply_and_sweep_respect_steer_guard_latch_and_killswitch() {
        use crate::bus::Caller;
        use crate::resources::{FixedProbe, Governor};

        let root = fixtures().join("root_tiny");
        let probe = Arc::new(FixedProbe::machine(64 << 30, 32 << 30, 8));
        let gov = Governor::new(probe, Default::default(), None);
        let ctx = Ctx::open_with(root, gov).expect("open root_tiny Ctx");
        let admin = Caller::cli();

        // Fit a valid steering vector on tiny-dense.
        let fit = ctx
            .call(
                &admin,
                "steer-guard-fit",
                "steer_fit",
                json!({
                    "model": "tiny-dense",
                    "pos_docs": [[1, 2, 3, 4]],
                    "neg_docs": [[1, 5, 6, 7]],
                    "spec": {"site": "resid_post.0", "quant": "fp32"}
                }),
            )
            .expect("steer_fit");
        let vec_report = fit["report"].clone();

        let apply_args = json!({
            "model": "tiny-dense",
            "vector": vec_report,
            "spec": {
                "scale": 0.25,
                "norm_matched": false,
                "quants": ["fp32"],
                "prompts": [[1, 2, 3]],
                "generate": {"max_tokens": 2, "temperature": 0.0, "seed": 1}
            }
        });
        let sweep_args = json!({
            "model": "tiny-dense",
            "vector": fit["report"].clone(),
            "spec": {
                "scales": [0.0, 0.25],
                "norm_matched": false,
                "quants": ["fp32"],
                "prompts": [[1, 2, 3]],
                "generate": {"max_tokens": 2, "temperature": 0.0, "seed": 1}
            }
        });

        // Baseline: steering succeeds when guard is unlatched and mutation is enabled.
        ctx.call(&admin, "steer-apply-ok", "steer_apply", apply_args.clone())
            .expect("baseline steer_apply should succeed");

        // 1. Disabling steering_mutation_enabled via steer_guard blocks steer_apply and steer_sweep.
        ctx.call(
            &admin,
            "steer-kill-off",
            "steer_guard",
            json!({"action": "set_mutation_enabled", "enabled": false, "reason": "test kill-switch"}),
        )
        .expect("set_mutation_enabled false");
        let err_apply = ctx
            .call(&admin, "steer-apply-killed", "steer_apply", apply_args.clone())
            .unwrap_err();
        assert!(crate::ops::is_forbidden(&err_apply), "expected Forbidden, got: {err_apply:#}");
        let err_sweep = steer_sweep(&ctx, sweep_args.clone(), &JobCtl::new("sweep-killed")).unwrap_err();
        assert!(crate::ops::is_forbidden(&err_sweep), "expected Forbidden, got: {err_sweep:#}");

        // Re-enable mutation kill-switch.
        ctx.call(
            &admin,
            "steer-kill-on",
            "steer_guard",
            json!({"action": "set_mutation_enabled", "enabled": true, "reason": "restore"}),
        )
        .expect("set_mutation_enabled true");

        // 2. Activating Tier-4 session latch blocks steer_apply and steer_sweep.
        {
            let mut g = ctx.steer_guard.lock().unwrap();
            g.latch_tier4("test latch", chrono::Utc::now()).unwrap();
        }
        let err_latched_apply = ctx
            .call(&admin, "steer-apply-latched", "steer_apply", apply_args.clone())
            .unwrap_err();
        assert!(
            crate::ops::is_forbidden(&err_latched_apply),
            "expected Forbidden when Tier-4 latched, got: {err_latched_apply:#}"
        );
        let err_latched_sweep =
            steer_sweep(&ctx, sweep_args.clone(), &JobCtl::new("sweep-latched")).unwrap_err();
        assert!(
            crate::ops::is_forbidden(&err_latched_sweep),
            "expected Forbidden when Tier-4 latched, got: {err_latched_sweep:#}"
        );

        // Admin reset clears Tier-4 latch and steer_apply works again.
        ctx.call(
            &admin,
            "steer-reset-t4",
            "steer_guard",
            json!({"action": "admin_reset_tier4", "reason": "reviewed"}),
        )
        .expect("admin_reset_tier4");
        ctx.call(&admin, "steer-apply-restored", "steer_apply", apply_args)
            .expect("steer_apply after admin_reset_tier4");
    }

    #[test]
    fn mutation_kill_switch_blocks_neuron_edit_trace_flow_edits_and_prefix_splice_edits() {
        use crate::bus::Caller;
        use crate::resources::{FixedProbe, Governor};

        let root = fixtures().join("root_tiny");
        let probe = Arc::new(FixedProbe::machine(64 << 30, 32 << 30, 8));
        let gov = Governor::new(probe, Default::default(), None);
        let ctx = Ctx::open_with(root, gov).expect("open root_tiny Ctx");
        let admin = Caller::cli();
        let dim = ctx.resolve("tiny-dense").unwrap().cfg.unwrap().dim;
        let steer_vec = vec![0.5f32; dim];

        // Engage kill-switch: steering_mutation_enabled = false.
        ctx.call(
            &admin,
            "kill-all-off",
            "steer_guard",
            json!({"action": "set_mutation_enabled", "enabled": false, "reason": "full kill-switch test"}),
        )
        .expect("set_mutation_enabled false");

        // 1. neuron_edit MUST be blocked.
        let err_neuron = neuron_edit(
            &ctx,
            json!({
                "model": "tiny-dense",
                "spec": {
                    "interventions": [{"kind": "ablate", "layer": 0, "indices": [0]}],
                    "quants": ["fp32"],
                    "prompts": [[1, 2, 3]]
                }
            }),
            &JobCtl::new("neuron-edit-killed"),
        )
        .unwrap_err();
        assert!(crate::ops::is_forbidden(&err_neuron), "expected Forbidden on neuron_edit, got: {err_neuron:#}");

        // 2. trace_flow WITH interventions or doses MUST be blocked.
        let err_flow_inter = ctx
            .call(
                &admin,
                "flow-inter-killed",
                "trace_flow",
                json!({
                    "model": "tiny-dense",
                    "spec": {
                        "tokens": [1, 2, 3],
                        "interventions": [{"kind": "ablate", "layer": 0, "indices": [0]}]
                    }
                }),
            )
            .unwrap_err();
        assert!(
            crate::ops::is_forbidden(&err_flow_inter),
            "expected Forbidden on trace_flow with interventions, got: {err_flow_inter:#}"
        );

        let err_flow_dose = ctx
            .call(
                &admin,
                "flow-dose-killed",
                "trace_flow",
                json!({
                    "model": "tiny-dense",
                    "spec": {
                        "tokens": [1, 2, 3],
                        "doses": [{"site": "resid_post.0", "vector": steer_vec.clone(), "scale": 0.5}]
                    }
                }),
            )
            .unwrap_err();
        assert!(
            crate::ops::is_forbidden(&err_flow_dose),
            "expected Forbidden on trace_flow with doses, got: {err_flow_dose:#}"
        );

        // Read-only trace_flow (no interventions/doses) MUST still succeed.
        ctx.call(
            &admin,
            "flow-readonly-ok",
            "trace_flow",
            json!({
                "model": "tiny-dense",
                "spec": {"tokens": [1, 2, 3]}
            }),
        )
        .expect("read-only trace_flow should succeed when kill-switch is active");

        // 3. prefix_splice_eval WITH non-empty arm edits MUST be blocked.
        let err_splice_edit = ctx
            .call(
                &admin,
                "splice-edit-killed",
                "prefix_splice_eval",
                json!({
                    "model": "tiny-dense",
                    "prefix_tokens": [1, 2],
                    "arms": [{
                        "id": "edited",
                        "suffix_tokens": [3, 4],
                        "edits": [{"site": "resid_post.0", "op": "add", "vector": steer_vec, "scale": 0.5}]
                    }]
                }),
            )
            .unwrap_err();
        assert!(
            crate::ops::is_forbidden(&err_splice_edit),
            "expected Forbidden on prefix_splice_eval with edits, got: {err_splice_edit:#}"
        );

        // Read-only prefix_splice_eval (no arm edits) MUST still succeed.
        ctx.call(
            &admin,
            "splice-readonly-ok",
            "prefix_splice_eval",
            json!({
                "model": "tiny-dense",
                "prefix_tokens": [1, 2],
                "arms": [{"id": "clean", "suffix_tokens": [3, 4]}]
            }),
        )
        .expect("read-only prefix_splice_eval should succeed when kill-switch is active");
    }
}
