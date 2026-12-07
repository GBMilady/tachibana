//! The Lain64 forward pass: a port of `reference/lain_model.py` (`LainModel.forward`) as a
//! single incremental KV-cache step. Everything (golden tests, playground, arena, eval)
//! runs through `Session::step`, one token at a time.

use crate::blas::{exp_inplace, gemv, gemv_t};
use crate::config::{ModelConfig, ModelMeta};
use crate::quant::{act_quant_g32, kv_quant_int8, mean_sq, quantize_weight, TernaryMode, WeightQuant};
use anyhow::{anyhow, bail, Context, Result};
use safetensors::{Dtype, SafeTensors};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::path::Path;
use std::sync::Arc;

pub mod probe;
use crate::lora::Adapter;
use probe::ProbeState;
pub use probe::{AnySite, Edit, EditOp, ExtSite, Probe, Site, Trace, When, LORA_TARGETS};

pub const FP32: usize = 0;
pub const QAT: usize = 1;

/// A bias-free linear layer holding both weight sets: `[FP32, N64-QAT dequantized]`.
#[derive(Clone)]
pub struct Lin {
    pub rows: usize,
    pub cols: usize,
    w: [Arc<Vec<f32>>; 2],
    pub quant: WeightQuant,
}

impl Lin {
    fn new(w: Vec<f32>, rows: usize, cols: usize, quant: WeightQuant, name: &str) -> Result<Self> {
        let fp = Arc::new(w);
        let q = if quant == WeightQuant::None {
            fp.clone()
        } else {
            Arc::new(quantize_weight(&fp, rows, cols, quant).map_err(|e| anyhow!("{name}: {e}"))?)
        };
        Ok(Self { rows, cols, w: [fp, q], quant })
    }

    #[inline]
    fn fwd(&self, wi: usize, x: &[f32], y: &mut [f32]) {
        gemv(&self.w[wi], self.rows, self.cols, x, y);
    }

    fn apply(&self, wi: usize, x: &[f32]) -> Vec<f32> {
        let mut y = vec![0f32; self.rows];
        self.fwd(wi, x, &mut y);
        y
    }

    pub fn weights(&self, wi: usize) -> &[f32] {
        &self.w[wi]
    }

    /// The same FP32 weights with the QAT set rebuilt under another quantizer.
    fn requant(&self, quant: WeightQuant, name: &str) -> Result<Lin> {
        let q = if quant == WeightQuant::None {
            self.w[0].clone()
        } else {
            Arc::new(quantize_weight(&self.w[0], self.rows, self.cols, quant).map_err(|e| anyhow!("{name}: {e}"))?)
        };
        Ok(Lin { rows: self.rows, cols: self.cols, w: [self.w[0].clone(), q], quant })
    }

    /// Bytes held, counting a weight set shared between FP32 and QAT once.
    fn resident_bytes(&self) -> usize {
        self.w[0].len() * 4 + if Arc::ptr_eq(&self.w[0], &self.w[1]) { 0 } else { self.w[1].len() * 4 }
    }

    /// Column `c` of the matrix: what input `c` contributes to each output.
    fn column(&self, wi: usize, c: usize) -> Vec<f32> {
        (0..self.rows).map(|r| self.w[wi][r * self.cols + c]).collect()
    }
}

#[derive(Clone)]
pub struct Relu2 {
    pub w1: Lin,
    pub w2: Lin,
    pub gain: Option<Vec<f32>>,
    pub anchor: Option<(Lin, Lin)>,
    pub block: usize,
    pub max_active: usize,
}

#[derive(Clone)]
pub struct Swiglu {
    pub w1: Lin,
    pub w2: Lin,
    pub w3: Lin,
}

#[derive(Clone)]
pub enum Ffn {
    Relu2(Relu2),
    Swiglu(Swiglu),
}

#[derive(Clone)]
pub struct Moe {
    pub router: Lin,
    pub router_b: Option<Vec<f32>>,
    pub logit_bias: bool,
    pub shared: Option<Ffn>,
    pub experts: Vec<Ffn>,
}

#[derive(Clone)]
pub enum Mixer {
    Dense(Ffn),
    Moe(Moe),
}

#[derive(Clone)]
pub struct Layer {
    pub attn_norm: Vec<f32>,
    pub ffn_norm: Option<Vec<f32>>,
    pub wq: Lin,
    pub wk: Lin,
    pub wv: Lin,
    pub wo: Lin,
    pub q_norm: Option<Vec<f32>>,
    pub k_norm: Option<Vec<f32>>,
    pub qk_temp: Option<Vec<f32>>,
    pub v_res_alpha: Option<f32>,
    /// 0 = global; otherwise the sliding window length.
    pub window: usize,
    pub mixer: Mixer,
}

#[derive(Clone)]
pub struct Model {
    pub id: String,
    pub cfg: ModelConfig,
    emb: [Arc<Vec<f32>>; 2],
    emb_d: usize,
    pub emb_quant: WeightQuant,
    pub emb_proj: Option<Lin>,
    pub wcls: Option<Lin>,
    pub layers: Vec<Layer>,
    final_norm: Vec<f32>,
    unet_w: Vec<f32>,
    x_resid: Option<Vec<f32>>,
    x0_resid: Option<Vec<f32>>,
    /// `1 / theta^(2j / rope_dim)` for the `rope_dim / 2` rotated pairs.
    rope_inv_freq: Vec<f32>,
    /// BF8 activation fake-quant on the input of attention / ReLU^2 / emb_proj linears.
    pub act_bf8: bool,
    pub n_params: u64,
    pub warnings: Vec<String>,
}

// ---- tensor inventory -------------------------------------------------------------------

/// Whether a ReLU^2 FFN of this role is scale-free ternary (and so owns an `expert_gain`).
fn scalefree(cfg: &ModelConfig, bits: usize, role_ffn_or_expert: bool) -> bool {
    cfg.ternary_scalefree && role_ffn_or_expert && bits == 2 && cfg.q2_alphabet == "ternary3"
}

fn ffn_tensors(cfg: &ModelConfig, prefix: &str, hidden: usize, bits: usize, role_main: bool, role_expert: bool, out: &mut Vec<(String, Vec<usize>)>) {
    let d = cfg.dim;
    out.push((format!("{prefix}.w1.weight"), vec![hidden, d]));
    out.push((format!("{prefix}.w2.weight"), vec![d, hidden]));
    if cfg.ffn_type == "swiglu" {
        out.push((format!("{prefix}.w3.weight"), vec![hidden, d]));
        return;
    }
    if scalefree(cfg, bits, role_main || role_expert) {
        out.push((format!("{prefix}.expert_gain"), vec![hidden]));
    }
    if role_main && !cfg.is_moe() && cfg.shared_hidden_dim > 0 {
        out.push((format!("{prefix}.anchor_w1.weight"), vec![cfg.shared_hidden_dim, d]));
        out.push((format!("{prefix}.anchor_w2.weight"), vec![d, cfg.shared_hidden_dim]));
    }
}

/// Every tensor (name, shape) the reference `LainModel(cfg).state_dict()` holds.
pub fn expected_tensors(cfg: &ModelConfig) -> Vec<(String, Vec<usize>)> {
    let d = cfg.dim;
    let hd = cfg.head_dim();
    let kvd = cfg.kv_dim();
    let emb_d = if cfg.emb_factor_dim > 0 { cfg.emb_factor_dim } else { d };
    let mut t = vec![("tok_emb.weight".to_string(), vec![cfg.vocab_size, emb_d])];
    if cfg.emb_factor_dim > 0 {
        t.push(("emb_proj.weight".into(), vec![d, emb_d]));
    }
    for i in 0..cfg.n_layers {
        let p = format!("layers.{i}");
        t.push((format!("{p}.attn_norm.weight"), vec![d]));
        if !cfg.parallel_attn_ffn {
            t.push((format!("{p}.ffn_norm.weight"), vec![d]));
        }
        t.push((format!("{p}.attn.wq.weight"), vec![d, d]));
        t.push((format!("{p}.attn.wk.weight"), vec![kvd, d]));
        t.push((format!("{p}.attn.wv.weight"), vec![kvd, d]));
        t.push((format!("{p}.attn.wo.weight"), vec![d, d]));
        if cfg.value_residual && i > 0 {
            t.push((format!("{p}.attn.v_res_alpha"), vec![]));
        }
        if cfg.qk_norm && !cfg.qk_norm_scalar {
            t.push((format!("{p}.attn.q_norm.weight"), vec![hd]));
            t.push((format!("{p}.attn.k_norm.weight"), vec![hd]));
        }
        if cfg.qk_norm_scalar {
            t.push((format!("{p}.attn.qk_temp"), vec![1, cfg.n_heads, 1, 1]));
        }
        if cfg.is_moe() {
            t.push((format!("{p}.moe.router_w"), vec![cfg.n_experts, d]));
            if cfg.router_bias {
                t.push((format!("{p}.moe.router_b"), vec![cfg.n_experts]));
            }
            if cfg.shared_hidden_dim > 0 {
                ffn_tensors(cfg, &format!("{p}.moe.shared"), cfg.shared_hidden_dim, cfg.qat_bits_attn, false, false, &mut t);
            }
            for e in 0..cfg.n_experts {
                ffn_tensors(cfg, &format!("{p}.moe.experts.{e}"), cfg.moe_hidden_dim, cfg.qat_bits_ffn, false, true, &mut t);
            }
        } else {
            ffn_tensors(cfg, &format!("{p}.ffn"), cfg.hidden_dim, cfg.qat_bits_ffn, true, false, &mut t);
        }
    }
    if cfg.unet_skips {
        t.push(("unet_skip_weights".into(), vec![cfg.n_unet_skips()]));
    }
    if cfg.x0_residual {
        t.push(("x_resid_weights".into(), vec![cfg.n_layers]));
        t.push(("x0_resid_weights".into(), vec![cfg.n_layers]));
    }
    t.push(("final_norm.weight".into(), vec![d]));
    if !cfg.tied_emb {
        t.push(("wcls.weight".into(), vec![cfg.vocab_size, d]));
    }
    t
}

/// Config-level checks (the reference's `validate()` plus what this engine implements).
pub fn check_config(cfg: &ModelConfig) -> Result<(), String> {
    if !matches!(cfg.arch_type.as_str(), "dense" | "gqa" | "rdram-moe" | "block-sparse-relu2") {
        return Err(format!("unknown arch_type {:?}", cfg.arch_type));
    }
    if !matches!(cfg.ffn_type.as_str(), "swiglu" | "relu2") {
        return Err(format!("unknown ffn_type {:?}", cfg.ffn_type));
    }
    if !matches!(cfg.q2_alphabet.as_str(), "pareto4" | "ternary3") {
        return Err(format!("unknown q2_alphabet {:?}", cfg.q2_alphabet));
    }
    if !matches!(cfg.qat_group_size, 32 | 64) {
        return Err(format!("qat_group_size must be 32 or 64, got {}", cfg.qat_group_size));
    }
    if cfg.dim == 0 || cfg.n_layers == 0 || cfg.n_heads == 0 || cfg.n_kv_heads == 0 || cfg.vocab_size == 0 || cfg.seq_len == 0 {
        return Err("zero-sized geometry".into());
    }
    if cfg.dim % cfg.n_heads != 0 || cfg.n_heads % cfg.n_kv_heads != 0 {
        return Err(format!("invalid head geometry dim={} Q={} KV={}", cfg.dim, cfg.n_heads, cfg.n_kv_heads));
    }
    if cfg.head_dim() % 2 != 0 {
        return Err(format!("head_dim {} must be even for RoPE", cfg.head_dim()));
    }
    if cfg.is_moe() {
        if cfg.n_experts < 2 || cfg.n_experts_active < 1 || cfg.n_experts_active > cfg.n_experts {
            return Err("invalid MoE expert counts".into());
        }
    } else if cfg.sparse_block_size > 0 {
        if cfg.ffn_type != "relu2" {
            return Err("block sparsity requires ffn_type=relu2".into());
        }
        if cfg.hidden_dim % cfg.sparse_block_size != 0 {
            return Err("hidden_dim not divisible by sparse_block_size".into());
        }
    }
    Ok(())
}

/// Compares a safetensors header against the reference tensor inventory. Any missing,
/// mis-shaped or extra tensor (LoRA adapters, a parameter this build does not know) makes
/// the model unsupported rather than silently wrong.
pub fn check_tensors(cfg: &ModelConfig, have: &BTreeMap<String, (String, Vec<usize>)>) -> Result<(), String> {
    let want = expected_tensors(cfg);
    let mut problems = Vec::new();
    for (name, shape) in &want {
        match have.get(name) {
            None => problems.push(format!("missing {name}")),
            Some((dtype, s)) => {
                if dtype != "F32" {
                    problems.push(format!("{name} is {dtype}, expected F32"));
                } else if s != shape {
                    problems.push(format!("{name} shape {s:?}, expected {shape:?}"));
                }
            }
        }
    }
    let known: std::collections::HashSet<&str> = want.iter().map(|(n, _)| n.as_str()).collect();
    for name in have.keys() {
        if !known.contains(name.as_str()) {
            problems.push(format!("unexpected {name}"));
        }
    }
    if problems.is_empty() {
        Ok(())
    } else {
        let n = problems.len();
        problems.truncate(4);
        Err(format!("{}{}", problems.join("; "), if n > 4 { format!("; … {} more", n - 4) } else { String::new() }))
    }
}

/// Reads only the JSON header of a safetensors file: name -> (dtype, shape).
pub fn read_header(path: &Path) -> Result<BTreeMap<String, (String, Vec<usize>)>> {
    use std::io::Read;
    let mut f = std::fs::File::open(path).with_context(|| format!("opening {}", path.display()))?;
    let mut n = [0u8; 8];
    f.read_exact(&mut n)?;
    let n = u64::from_le_bytes(n) as usize;
    if n > 100 << 20 {
        bail!("safetensors header too large");
    }
    let mut buf = vec![0u8; n];
    f.read_exact(&mut buf)?;
    let v: serde_json::Value = serde_json::from_slice(&buf)?;
    let mut out = BTreeMap::new();
    for (k, t) in v.as_object().ok_or_else(|| anyhow!("bad safetensors header"))? {
        if k == "__metadata__" {
            continue;
        }
        let dtype = t["dtype"].as_str().unwrap_or("?").to_string();
        let shape = t["shape"].as_array().map(|a| a.iter().filter_map(|x| x.as_u64().map(|x| x as usize)).collect()).unwrap_or_default();
        out.insert(k.clone(), (dtype, shape));
    }
    Ok(out)
}

fn f32_tensor(st: &SafeTensors, name: &str) -> Result<Vec<f32>> {
    let t = st.tensor(name).map_err(|e| anyhow!("tensor {name}: {e}"))?;
    if t.dtype() != Dtype::F32 {
        bail!("tensor {name} is not F32");
    }
    Ok(t.data().chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect())
}

struct Builder<'a> {
    st: SafeTensors<'a>,
    cfg: &'a ModelConfig,
    n_params: u64,
}

impl<'a> Builder<'a> {
    fn vec(&mut self, name: &str) -> Result<Vec<f32>> {
        let v = f32_tensor(&self.st, name)?;
        self.n_params += v.len() as u64;
        Ok(v)
    }

    fn lin(&mut self, name: &str, rows: usize, cols: usize, quant: WeightQuant) -> Result<Lin> {
        let w = self.vec(name)?;
        Lin::new(w, rows, cols, quant, name)
    }

    fn wq(&self, bits: usize, mode: TernaryMode) -> WeightQuant {
        WeightQuant::from_bits(bits, self.cfg.qat_group_size, &self.cfg.q2_alphabet, mode)
    }

    /// `_make_ffn(cfg, hidden, qat_bits=bits, role=...)`.
    fn ffn(&mut self, prefix: &str, hidden: usize, bits: usize, role_main: bool, role_expert: bool) -> Result<Ffn> {
        let cfg = self.cfg;
        let d = cfg.dim;
        if cfg.ffn_type == "swiglu" {
            let q = self.wq(bits, TernaryMode::Group);
            return Ok(Ffn::Swiglu(Swiglu {
                w1: self.lin(&format!("{prefix}.w1.weight"), hidden, d, q)?,
                w2: self.lin(&format!("{prefix}.w2.weight"), d, hidden, q)?,
                w3: self.lin(&format!("{prefix}.w3.weight"), hidden, d, q)?,
            }));
        }
        let sf = scalefree(cfg, bits, role_main || role_expert);
        let (m1, m2) = if sf { (TernaryMode::Row, TernaryMode::Col) } else { (TernaryMode::Group, TernaryMode::Group) };
        let w1 = self.lin(&format!("{prefix}.w1.weight"), hidden, d, self.wq(bits, m1))?;
        let w2 = self.lin(&format!("{prefix}.w2.weight"), d, hidden, self.wq(bits, m2))?;
        let gain = if sf { Some(self.vec(&format!("{prefix}.expert_gain"))?) } else { None };
        let anchor = if role_main && !cfg.is_moe() && cfg.shared_hidden_dim > 0 {
            // the protected 4-bit spine: role "shared", quantized at the attention bit width
            let a = cfg.shared_hidden_dim;
            let q = self.wq(cfg.qat_bits_attn, TernaryMode::Group);
            Some((
                self.lin(&format!("{prefix}.anchor_w1.weight"), a, d, q)?,
                self.lin(&format!("{prefix}.anchor_w2.weight"), d, a, q)?,
            ))
        } else {
            None
        };
        let sparse = role_main && cfg.sparse_block_size > 0;
        Ok(Ffn::Relu2(Relu2 {
            w1,
            w2,
            gain,
            anchor,
            block: if sparse { cfg.sparse_block_size } else { 0 },
            max_active: if sparse { cfg.sparse_max_active } else { 0 },
        }))
    }
}

impl Model {
    /// Loads `dir/config.json` + `dir/model.safetensors`.
    pub fn load(dir: &Path) -> Result<Self> {
        let cfg_path = dir.join("config.json");
        let meta: ModelMeta = serde_json::from_str(&std::fs::read_to_string(&cfg_path).with_context(|| format!("reading {}", cfg_path.display()))?)
            .with_context(|| format!("parsing {}", cfg_path.display()))?;
        let id = if meta.id.is_empty() { dir.file_name().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default() } else { meta.id.clone() };
        Self::from_parts(id, meta.model_config, &dir.join("model.safetensors"))
    }

    pub fn from_parts(id: String, cfg: ModelConfig, weights: &Path) -> Result<Self> {
        check_config(&cfg).map_err(|e| anyhow!("unsupported config: {e}"))?;
        let header = read_header(weights)?;
        check_tensors(&cfg, &header).map_err(|e| anyhow!("unsupported tensor layout: {e}"))?;
        let bytes = std::fs::read(weights).with_context(|| format!("reading {}", weights.display()))?;
        let st = SafeTensors::deserialize(&bytes).map_err(|e| anyhow!("{}: {e}", weights.display()))?;
        let mut b = Builder { st, cfg: &cfg, n_params: 0 };

        let d = cfg.dim;
        let hd = cfg.head_dim();
        let kvd = cfg.kv_dim();
        let emb_d = if cfg.emb_factor_dim > 0 { cfg.emb_factor_dim } else { d };
        let attn_q = b.wq(cfg.qat_bits_attn, TernaryMode::Group);

        // The tied embedding / classifier table is itself fake-quantized in QAT mode.
        let emb_fp = Arc::new(b.vec("tok_emb.weight")?);
        let emb_q = if attn_q == WeightQuant::None {
            emb_fp.clone()
        } else {
            Arc::new(quantize_weight(&emb_fp, cfg.vocab_size, emb_d, attn_q).map_err(|e| anyhow!("tok_emb.weight: {e}"))?)
        };
        let emb_proj = if cfg.emb_factor_dim > 0 { Some(b.lin("emb_proj.weight", d, emb_d, attn_q)?) } else { None };

        let mut layers = Vec::with_capacity(cfg.n_layers);
        for i in 0..cfg.n_layers {
            let p = format!("layers.{i}");
            let attn_norm = b.vec(&format!("{p}.attn_norm.weight"))?;
            let ffn_norm = if cfg.parallel_attn_ffn { None } else { Some(b.vec(&format!("{p}.ffn_norm.weight"))?) };
            let qk_q = if cfg.ternary_qk { WeightQuant::from_bits(2, cfg.qat_group_size, "ternary3", TernaryMode::Head(hd)) } else { attn_q };
            let wq = b.lin(&format!("{p}.attn.wq.weight"), d, d, qk_q)?;
            let wk = b.lin(&format!("{p}.attn.wk.weight"), kvd, d, qk_q)?;
            let wv = b.lin(&format!("{p}.attn.wv.weight"), kvd, d, attn_q)?;
            let wo = b.lin(&format!("{p}.attn.wo.weight"), d, d, attn_q)?;
            let v_res_alpha = if cfg.value_residual && i > 0 { Some(b.vec(&format!("{p}.attn.v_res_alpha"))?[0]) } else { None };
            let (q_norm, k_norm) = if cfg.qk_norm && !cfg.qk_norm_scalar {
                (Some(b.vec(&format!("{p}.attn.q_norm.weight"))?), Some(b.vec(&format!("{p}.attn.k_norm.weight"))?))
            } else {
                (None, None)
            };
            let qk_temp = if cfg.qk_norm_scalar { Some(b.vec(&format!("{p}.attn.qk_temp"))?) } else { None };
            let mixer = if cfg.is_moe() {
                let router_q = if cfg.router_qat_q4 { WeightQuant::Q4(cfg.qat_group_size) } else { WeightQuant::None };
                let router = b.lin(&format!("{p}.moe.router_w"), cfg.n_experts, d, router_q)?;
                let router_b = if cfg.router_bias { Some(b.vec(&format!("{p}.moe.router_b"))?) } else { None };
                let shared = if cfg.shared_hidden_dim > 0 {
                    Some(b.ffn(&format!("{p}.moe.shared"), cfg.shared_hidden_dim, cfg.qat_bits_attn, false, false)?)
                } else {
                    None
                };
                let mut experts = Vec::with_capacity(cfg.n_experts);
                for e in 0..cfg.n_experts {
                    experts.push(b.ffn(&format!("{p}.moe.experts.{e}"), cfg.moe_hidden_dim, cfg.qat_bits_ffn, false, true)?);
                }
                Mixer::Moe(Moe { router, router_b, logit_bias: cfg.router_logit_bias, shared, experts })
            } else {
                Mixer::Dense(b.ffn(&format!("{p}.ffn"), cfg.hidden_dim, cfg.qat_bits_ffn, true, false)?)
            };
            layers.push(Layer { attn_norm, ffn_norm, wq, wk, wv, wo, q_norm, k_norm, qk_temp, v_res_alpha, window: cfg.layer_window(i), mixer });
        }
        let unet_w = if cfg.unet_skips { b.vec("unet_skip_weights")? } else { Vec::new() };
        let (x_resid, x0_resid) = if cfg.x0_residual { (Some(b.vec("x_resid_weights")?), Some(b.vec("x0_resid_weights")?)) } else { (None, None) };
        let final_norm = b.vec("final_norm.weight")?;
        let wcls = if cfg.tied_emb { None } else { Some(b.lin("wcls.weight", cfg.vocab_size, d, attn_q)?) };
        let n_params = b.n_params;
        drop(b);

        // precompute_rope_freqs: inverse frequencies in f32 like the reference; the angles
        // are formed per position at run time, so a session is not tied to `seq_len`
        let rope_dim = cfg.rope_dim();
        let rope_inv_freq: Vec<f32> = (0..rope_dim / 2).map(|j| 1.0f32 / cfg.rope_theta.powf((2 * j) as f32 / rope_dim as f32)).collect();

        let mut warnings = Vec::new();
        let unknown = cfg.unknown_truthy_fields();
        if !unknown.is_empty() {
            warnings.push(format!("config fields this build does not know: {}", unknown.join(", ")));
        }
        if cfg.qat_bits_attn == 2 && cfg.q2_alphabet != "pareto4" && (cfg.emb_factor_dim > 0 || !cfg.tied_emb) {
            warnings.push("emb_proj/wcls 2-bit alphabet depends on whether set_qat() ran in the reference; using q2_alphabet".into());
        }

        Ok(Self {
            id,
            act_bf8: cfg.act_bf8_qat,
            emb: [emb_fp, emb_q],
            emb_d,
            emb_quant: attn_q,
            emb_proj,
            wcls,
            layers,
            final_norm,
            unet_w,
            x_resid,
            x0_resid,
            rope_inv_freq,
            n_params,
            warnings,
            cfg,
        })
    }

    /// Every weight matrix under its `state_dict` key, as used in mode `wi` (diagnostics).
    pub fn named_weights(&self, wi: usize) -> Vec<(String, &[f32])> {
        let mut out: Vec<(String, &[f32])> = vec![("tok_emb.weight".into(), &self.emb[wi][..])];
        if let Some(p) = &self.emb_proj {
            out.push(("emb_proj.weight".into(), p.weights(wi)));
        }
        if let Some(p) = &self.wcls {
            out.push(("wcls.weight".into(), p.weights(wi)));
        }
        fn ffn<'a>(prefix: String, f: &'a Ffn, wi: usize, out: &mut Vec<(String, &'a [f32])>) {
            match f {
                Ffn::Relu2(r) => {
                    out.push((format!("{prefix}.w1.weight"), r.w1.weights(wi)));
                    out.push((format!("{prefix}.w2.weight"), r.w2.weights(wi)));
                    if let Some((a1, a2)) = &r.anchor {
                        out.push((format!("{prefix}.anchor_w1.weight"), a1.weights(wi)));
                        out.push((format!("{prefix}.anchor_w2.weight"), a2.weights(wi)));
                    }
                }
                Ffn::Swiglu(s) => {
                    out.push((format!("{prefix}.w1.weight"), s.w1.weights(wi)));
                    out.push((format!("{prefix}.w2.weight"), s.w2.weights(wi)));
                    out.push((format!("{prefix}.w3.weight"), s.w3.weights(wi)));
                }
            }
        }
        for (i, l) in self.layers.iter().enumerate() {
            let p = format!("layers.{i}");
            out.push((format!("{p}.attn.wq.weight"), l.wq.weights(wi)));
            out.push((format!("{p}.attn.wk.weight"), l.wk.weights(wi)));
            out.push((format!("{p}.attn.wv.weight"), l.wv.weights(wi)));
            out.push((format!("{p}.attn.wo.weight"), l.wo.weights(wi)));
            match &l.mixer {
                Mixer::Dense(f) => ffn(format!("{p}.ffn"), f, wi, &mut out),
                Mixer::Moe(m) => {
                    out.push((format!("{p}.moe.router_w"), m.router.weights(wi)));
                    if let Some(s) = &m.shared {
                        ffn(format!("{p}.moe.shared"), s, wi, &mut out);
                    }
                    for (e, x) in m.experts.iter().enumerate() {
                        ffn(format!("{p}.moe.experts.{e}"), x, wi, &mut out);
                    }
                }
            }
        }
        out
    }

    /// Classifier on an already-normed vector, written into `out` (`[vocab]`): the untied
    /// `wcls`, the factorized tied head `E (P^T h)`, or the tied embedding table.
    fn classify_into(&self, wi: usize, h: &[f32], out: &mut [f32]) {
        if let Some(wcls) = &self.wcls {
            wcls.fwd(wi, h, out);
        } else if let Some(p) = &self.emb_proj {
            let mut low = vec![0f32; self.emb_d];
            gemv_t(p.weights(wi), p.rows, p.cols, h, &mut low);
            gemv(&self.emb[wi], self.cfg.vocab_size, self.emb_d, &low, out);
        } else {
            gemv(&self.emb[wi], self.cfg.vocab_size, self.cfg.dim, h, out);
        }
    }

    /// Logits for a vector that has already been through the final norm
    /// (a `Site::FinalNorm` capture). The weight set follows the plan's `emb` component.
    pub fn classify(&self, quant: impl Into<QuantPlan>, h: &[f32]) -> Vec<f32> {
        let mut out = vec![0f32; self.cfg.vocab_size];
        self.classify_into(usize::from(quant.into().emb), h, &mut out);
        out
    }

    /// The logit lens: final norm + classifier applied to a residual-stream vector from any
    /// layer. On `ResidPost(last layer)` this is exactly the step's logits.
    pub fn unembed(&self, quant: impl Into<QuantPlan>, resid: &[f32]) -> Vec<f32> {
        let mut h = vec![0f32; resid.len()];
        rmsnorm(resid, &self.final_norm, self.cfg.rms_eps, &mut h);
        self.classify(quant, &h)
    }

    /// A token's row of the embedding table (`emb_factor_dim` wide when the embedding is
    /// factorized, `dim` otherwise), in the plan's `emb` weight set.
    pub fn embedding(&self, quant: impl Into<QuantPlan>, token: u32) -> &[f32] {
        let wi = usize::from(quant.into().emb);
        &self.emb[wi][token as usize * self.emb_d..(token as usize + 1) * self.emb_d]
    }

    /// Width of the embedding table rows.
    pub fn embedding_dim(&self) -> usize {
        self.emb_d
    }

    /// The direction in final-norm space whose dot product with the classifier input is
    /// this token's logit (`[dim]`).
    pub fn classifier_row(&self, quant: impl Into<QuantPlan>, token: u32) -> Vec<f32> {
        let wi = usize::from(quant.into().emb);
        let t = token as usize;
        if let Some(wcls) = &self.wcls {
            wcls.weights(wi)[t * wcls.cols..(t + 1) * wcls.cols].to_vec()
        } else if let Some(p) = &self.emb_proj {
            // logit = e_t . (P^T h) = (P e_t) . h
            p.apply(wi, &self.emb[wi][t * self.emb_d..(t + 1) * self.emb_d])
        } else {
            self.emb[wi][t * self.emb_d..(t + 1) * self.emb_d].to_vec()
        }
    }

    /// Gain weights of the final norm.
    pub fn final_norm(&self) -> &[f32] {
        &self.final_norm
    }

    /// Per-layer residual mixing scalars: `(x_resid, x0_resid, unet_skip)`; empty when the
    /// model does not use them.
    pub fn residual_scalars(&self) -> (&[f32], &[f32], &[f32]) {
        (self.x_resid.as_deref().unwrap_or(&[]), self.x0_resid.as_deref().unwrap_or(&[]), &self.unet_w)
    }

    fn hidden_ffn(&self, site: Site) -> Option<(&Ffn, bool)> {
        // (ffn, anchor?)
        match site {
            Site::FfnHidden(l) => match &self.layers.get(l)?.mixer {
                Mixer::Dense(f) => Some((f, false)),
                Mixer::Moe(m) => m.shared.as_ref().map(|f| (f, false)),
            },
            Site::AnchorHidden(l) => match &self.layers.get(l)?.mixer {
                Mixer::Dense(f @ Ffn::Relu2(Relu2 { anchor: Some(_), .. })) => Some((f, true)),
                _ => None,
            },
            Site::ExpertHidden(l, e) => match &self.layers.get(l)?.mixer {
                Mixer::Moe(m) => m.experts.get(e).map(|f| (f, false)),
                Mixer::Dense(_) => None,
            },
            _ => None,
        }
    }

    /// Number of hidden units at a hidden-activation site (`FfnHidden`, `AnchorHidden`,
    /// `ExpertHidden`), or `None` when the model has no such site.
    pub fn hidden_width(&self, site: Site) -> Option<usize> {
        match self.hidden_ffn(site)? {
            (Ffn::Relu2(r), true) => r.anchor.as_ref().map(|(a1, _)| a1.rows),
            (Ffn::Relu2(r), false) => Some(r.w1.rows),
            (Ffn::Swiglu(s), _) => Some(s.w1.rows),
        }
    }

    /// What one hidden unit writes into the residual stream per unit of activation at its
    /// site: its column of the down projection, times `expert_gain` where the FFN has one
    /// (`[dim]`). A routed expert's contribution is further scaled by its gate weight at run
    /// time (`Site::RouterTopK`). With `classifier_row` this gives a unit's direct effect on
    /// a logit without a forward pass (the final norm in between is not linear).
    pub fn hidden_unit_direction(&self, quant: impl Into<QuantPlan>, site: Site, unit: usize) -> Option<Vec<f32>> {
        let plan: QuantPlan = quant.into();
        let (f, anchor) = self.hidden_ffn(site)?;
        let moe_shared = matches!((site, self.layers.get(site.layer()?).map(|l| &l.mixer)), (Site::FfnHidden(_), Some(Mixer::Moe(_))));
        let wi = usize::from(if anchor || moe_shared { plan.anchor_shared } else { plan.ffn });
        match (f, anchor) {
            (Ffn::Relu2(r), true) => {
                let (_, a2) = r.anchor.as_ref()?;
                (unit < a2.cols).then(|| a2.column(wi, unit))
            }
            (Ffn::Relu2(r), false) => {
                if unit >= r.w2.cols {
                    return None;
                }
                let mut col = r.w2.column(wi, unit);
                if let Some(g) = &r.gain {
                    for v in col.iter_mut() {
                        *v *= g[unit];
                    }
                }
                Some(col)
            }
            (Ffn::Swiglu(s), _) => (unit < s.w2.cols).then(|| s.w2.column(wi, unit)),
        }
    }

    /// What one unit of `ExtSite::FfnGained` / `ExtSite::ExpertGained` writes into the
    /// residual stream per unit of activation: its column of the down projection, without
    /// `expert_gain` (the site sits after it), so it is defined for a gain-0 unit too.
    /// `None` for any other site, or a unit or layer the model does not have.
    pub fn gained_unit_direction(&self, quant: impl Into<QuantPlan>, site: ExtSite, unit: usize) -> Option<Vec<f32>> {
        let plan: QuantPlan = quant.into();
        let (hidden, layer) = match site {
            ExtSite::FfnGained(l) => (Site::FfnHidden(l), l),
            ExtSite::ExpertGained(l, e) => (Site::ExpertHidden(l, e), l),
            _ => return None,
        };
        let (f, _) = self.hidden_ffn(hidden)?;
        let moe_shared = matches!((site, &self.layers.get(layer)?.mixer), (ExtSite::FfnGained(_), Mixer::Moe(_)));
        let wi = usize::from(if moe_shared { plan.anchor_shared } else { plan.ffn });
        let w2 = match f {
            Ffn::Relu2(r) => &r.w2,
            Ffn::Swiglu(s) => &s.w2,
        };
        (unit < w2.cols).then(|| w2.column(wi, unit))
    }

    /// What one query head writes into the residual stream for a given `ExtSite::HeadOut`
    /// vector: the head's `head_dim` columns of `wo` applied to it (`[dim]`). Summed over the
    /// heads of a layer this rebuilds `AttnOut` exactly when no BF8 rounding sits in front of
    /// `wo` (FP32, or a model trained without `act_bf8_qat`); with BF8 the heads are rounded
    /// together and the sum is approximate. With `classifier_row` it gives per-head direct
    /// logit attribution. `None` for a layer or head the model does not have.
    pub fn head_write(&self, quant: impl Into<QuantPlan>, layer: usize, head: usize, head_out: &[f32]) -> Option<Vec<f32>> {
        let wi = usize::from(quant.into().attn);
        let l = self.layers.get(layer)?;
        let hd = self.cfg.head_dim();
        if head >= self.cfg.n_heads || head_out.len() != hd {
            return None;
        }
        let w = l.wo.weights(wi);
        let cols = l.wo.cols;
        Some((0..l.wo.rows).map(|r| w[r * cols + head * hd..r * cols + (head + 1) * hd].iter().zip(head_out).map(|(a, b)| a * b).sum()).collect())
    }

    /// A model over the same FP32 weights whose QAT weight set is rebuilt with other
    /// quantizers: a what-if for the precision suite ("what if the FFN were Q4-g64?").
    /// `None` keeps a role as it is. Nothing is reloaded and the FP32 set is shared.
    pub fn requantized(&self, spec: &Requant) -> Result<Model> {
        let mut m = self.clone();
        let cfg = &self.cfg;
        if let Some(q) = spec.emb {
            m.emb[1] = if q == WeightQuant::None {
                m.emb[0].clone()
            } else {
                Arc::new(quantize_weight(&m.emb[0], cfg.vocab_size, m.emb_d, q).map_err(|e| anyhow!("tok_emb.weight: {e}"))?)
            };
            m.emb_quant = q;
            if let Some(p) = &m.emb_proj {
                m.emb_proj = Some(p.requant(q, "emb_proj.weight")?);
            }
            if let Some(p) = &m.wcls {
                m.wcls = Some(p.requant(q, "wcls.weight")?);
            }
        }
        fn ffn(f: &mut Ffn, up: Option<WeightQuant>, down: Option<WeightQuant>, anchor: Option<WeightQuant>, name: &str) -> Result<()> {
            match f {
                Ffn::Relu2(r) => {
                    if let Some(q) = up {
                        r.w1 = r.w1.requant(q, &format!("{name}.w1"))?;
                    }
                    if let Some(q) = down {
                        r.w2 = r.w2.requant(q, &format!("{name}.w2"))?;
                    }
                    if let (Some(q), Some((a1, a2))) = (anchor, r.anchor.as_mut()) {
                        *a1 = a1.requant(q, &format!("{name}.anchor_w1"))?;
                        *a2 = a2.requant(q, &format!("{name}.anchor_w2"))?;
                    }
                }
                Ffn::Swiglu(s) => {
                    if let Some(q) = up {
                        s.w1 = s.w1.requant(q, &format!("{name}.w1"))?;
                        s.w3 = s.w3.requant(q, &format!("{name}.w3"))?;
                    }
                    if let Some(q) = down {
                        s.w2 = s.w2.requant(q, &format!("{name}.w2"))?;
                    }
                }
            }
            Ok(())
        }
        for (i, l) in m.layers.iter_mut().enumerate() {
            if let Some(q) = spec.attn_qk {
                l.wq = l.wq.requant(q, &format!("layers.{i}.attn.wq"))?;
                l.wk = l.wk.requant(q, &format!("layers.{i}.attn.wk"))?;
            }
            if let Some(q) = spec.attn_vo {
                l.wv = l.wv.requant(q, &format!("layers.{i}.attn.wv"))?;
                l.wo = l.wo.requant(q, &format!("layers.{i}.attn.wo"))?;
            }
            match &mut l.mixer {
                Mixer::Dense(f) => ffn(f, spec.ffn_up, spec.ffn_down, spec.anchor_shared, &format!("layers.{i}.ffn"))?,
                Mixer::Moe(mo) => {
                    if let Some(q) = spec.router {
                        mo.router = mo.router.requant(q, &format!("layers.{i}.moe.router_w"))?;
                    }
                    if let Some(s) = mo.shared.as_mut() {
                        ffn(s, spec.anchor_shared, spec.anchor_shared, None, &format!("layers.{i}.moe.shared"))?;
                    }
                    for (e, x) in mo.experts.iter_mut().enumerate() {
                        ffn(x, spec.ffn_up, spec.ffn_down, None, &format!("layers.{i}.moe.experts.{e}"))?;
                    }
                }
            }
        }
        Ok(m)
    }

    /// Bytes this model holds: FP32 and QAT weight sets (a set shared between the two, or a
    /// tensor that is not quantized, counted once) plus the small per-layer vectors. A model
    /// made by `requantized` shares its FP32 set with the original; this counts it in full.
    pub fn resident_bytes(&self) -> usize {
        fn ffn(f: &Ffn) -> usize {
            match f {
                Ffn::Relu2(r) => r.w1.resident_bytes() + r.w2.resident_bytes() + r.gain.as_ref().map_or(0, |g| g.len() * 4) + r.anchor.as_ref().map_or(0, |(a, b)| a.resident_bytes() + b.resident_bytes()),
                Ffn::Swiglu(s) => s.w1.resident_bytes() + s.w2.resident_bytes() + s.w3.resident_bytes(),
            }
        }
        let mut n = self.emb[0].len() * 4 + if Arc::ptr_eq(&self.emb[0], &self.emb[1]) { 0 } else { self.emb[1].len() * 4 };
        n += self.emb_proj.as_ref().map_or(0, Lin::resident_bytes) + self.wcls.as_ref().map_or(0, Lin::resident_bytes);
        n += (self.final_norm.len() + self.unet_w.len() + self.rope_inv_freq.len()) * 4;
        n += (self.x_resid.as_ref().map_or(0, Vec::len) + self.x0_resid.as_ref().map_or(0, Vec::len)) * 4;
        for l in &self.layers {
            n += l.wq.resident_bytes() + l.wk.resident_bytes() + l.wv.resident_bytes() + l.wo.resident_bytes();
            n += (l.attn_norm.len() + l.ffn_norm.as_ref().map_or(0, Vec::len) + l.q_norm.as_ref().map_or(0, Vec::len) + l.k_norm.as_ref().map_or(0, Vec::len) + l.qk_temp.as_ref().map_or(0, Vec::len)) * 4;
            n += match &l.mixer {
                Mixer::Dense(f) => ffn(f),
                Mixer::Moe(m) => m.router.resident_bytes() + m.router_b.as_ref().map_or(0, |b| b.len() * 4) + m.shared.as_ref().map_or(0, ffn) + m.experts.iter().map(ffn).sum::<usize>(),
            };
        }
        n
    }

    /// The trained context (`seq_len`), the default capacity of a session.
    pub fn capacity(&self) -> usize {
        self.cfg.seq_len
    }

    pub fn native_top_k(&self) -> usize {
        self.cfg.n_experts_active
    }

    /// One-line description of what N64-QAT mode quantizes for this model.
    pub fn quant_summary(&self) -> String {
        let l = &self.layers[0];
        let ffn = |f: &Ffn| match f {
            Ffn::Relu2(r) => {
                if r.w1.quant == r.w2.quant {
                    r.w1.quant.label()
                } else {
                    format!("{}/{}", r.w1.quant.label(), r.w2.quant.label().trim_start_matches("T3-"))
                }
            }
            Ffn::Swiglu(s) => s.w1.quant.label(),
        };
        let mut parts = vec![format!("emb {}", self.emb_quant.label()), format!("attn {}", l.wv.quant.label())];
        if l.wq.quant != l.wv.quant {
            parts.push(format!("q/k {}", l.wq.quant.label()));
        }
        match &l.mixer {
            Mixer::Dense(f) => {
                parts.push(format!("ffn {}", ffn(f)));
                if let Ffn::Relu2(Relu2 { anchor: Some((a, _)), .. }) = f {
                    parts.push(format!("anchor {}", a.quant.label()));
                }
            }
            Mixer::Moe(m) => {
                parts.push(format!("experts {}", ffn(&m.experts[0])));
                if let Some(s) = &m.shared {
                    parts.push(format!("shared {}", ffn(s)));
                }
                parts.push(format!("router {}", m.router.quant.label()));
            }
        }
        if self.act_bf8 {
            parts.push("act BF8-g32".into());
        }
        parts.push("KV INT8".into());
        parts.join(" · ")
    }
}

// ---- inference session ------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct QuantMode {
    /// Weight (and, where the model has it, BF8 activation) fake-quant: `set_qat(q4=...)`.
    pub weights: bool,
    /// INT8 KV cache fake-quant: `set_qat(kv_int8=...)`.
    pub kv_int8: bool,
}

impl QuantMode {
    pub const FP32: QuantMode = QuantMode { weights: false, kv_int8: false };
    pub const N64: QuantMode = QuantMode { weights: true, kv_int8: true };
    pub fn label(&self) -> &'static str {
        match (self.weights, self.kv_int8) {
            (false, false) => "FP32",
            (true, true) => "N64-QAT",
            (true, false) => "QAT-W",
            (false, true) => "KV-INT8",
        }
    }
}

/// Which parts of the N64 quantization are simulated, component by component.
/// `QuantMode::FP32` is none of them and `QuantMode::N64` all of them; anything in between
/// isolates what one component costs.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct QuantPlan {
    /// Token embedding / tied classifier table, `emb_proj` and an untied `wcls`.
    pub emb: bool,
    /// Attention projections `wq`, `wk`, `wv`, `wo`.
    pub attn: bool,
    /// The main FFN and the routed MoE experts.
    pub ffn: bool,
    /// The dense Q4 anchor spine and the MoE shared expert.
    pub anchor_shared: bool,
    /// The MoE router matrix (quantized only in models trained with `router_qat_q4`).
    pub router: bool,
    /// Per-32 BF8 activation fake-quant on linear inputs (only in models trained with it).
    pub act_bf8: bool,
    /// INT8 KV cache.
    pub kv_int8: bool,
}

impl QuantPlan {
    pub const FP32: QuantPlan = QuantPlan { emb: false, attn: false, ffn: false, anchor_shared: false, router: false, act_bf8: false, kv_int8: false };
    pub const N64: QuantPlan = QuantPlan { emb: true, attn: true, ffn: true, anchor_shared: true, router: true, act_bf8: true, kv_int8: true };
    /// Component names, in field order.
    pub const COMPONENTS: [&'static str; 7] = ["emb", "attn", "ffn", "anchor_shared", "router", "act_bf8", "kv_int8"];

    /// The plan with one named component switched; `None` for an unknown name.
    pub fn with(mut self, component: &str, on: bool) -> Option<Self> {
        match component {
            "emb" => self.emb = on,
            "attn" => self.attn = on,
            "ffn" => self.ffn = on,
            "anchor_shared" => self.anchor_shared = on,
            "router" => self.router = on,
            "act_bf8" => self.act_bf8 = on,
            "kv_int8" => self.kv_int8 = on,
            _ => return None,
        }
        Some(self)
    }

    /// FP32 with only this component quantized.
    pub fn only(component: &str) -> Option<Self> {
        Self::FP32.with(component, true)
    }

    /// N64 with this component left in FP32.
    pub fn without(component: &str) -> Option<Self> {
        Self::N64.with(component, false)
    }

    pub fn get(&self, component: &str) -> Option<bool> {
        Some(match component {
            "emb" => self.emb,
            "attn" => self.attn,
            "ffn" => self.ffn,
            "anchor_shared" => self.anchor_shared,
            "router" => self.router,
            "act_bf8" => self.act_bf8,
            "kv_int8" => self.kv_int8,
            _ => return None,
        })
    }

    fn any_weights(&self) -> bool {
        self.emb || self.attn || self.ffn || self.anchor_shared || self.router || self.act_bf8
    }

    /// The nearest two-switch mode: `weights` when any weight or activation component is
    /// on. Exact for `FP32` and `N64`.
    pub fn mode(&self) -> QuantMode {
        QuantMode { weights: self.any_weights(), kv_int8: self.kv_int8 }
    }

    /// `FP32`, `N64-QAT`, or the list of components that are on.
    pub fn label(&self) -> String {
        if *self == Self::FP32 {
            "FP32".into()
        } else if *self == Self::N64 {
            "N64-QAT".into()
        } else {
            Self::COMPONENTS.iter().filter(|c| self.get(c) == Some(true)).copied().collect::<Vec<_>>().join("+")
        }
    }
}

impl From<QuantMode> for QuantPlan {
    fn from(q: QuantMode) -> Self {
        QuantPlan { emb: q.weights, attn: q.weights, ffn: q.weights, anchor_shared: q.weights, router: q.weights, act_bf8: q.weights, kv_int8: q.kv_int8 }
    }
}

/// Replacement quantizers for `Model::requantized`, by weight role. `None` keeps the role's
/// trained quantizer; `Some(WeightQuant::None)` leaves the role in FP32 inside the QAT set.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Requant {
    /// `tok_emb`, `emb_proj`, `wcls`.
    pub emb: Option<WeightQuant>,
    /// `wq`, `wk`.
    pub attn_qk: Option<WeightQuant>,
    /// `wv`, `wo`.
    pub attn_vo: Option<WeightQuant>,
    /// Up projections of the main FFN and routed experts (`w1`, SwiGLU `w3`).
    pub ffn_up: Option<WeightQuant>,
    /// Down projections of the main FFN and routed experts (`w2`).
    pub ffn_down: Option<WeightQuant>,
    /// Anchor spine and MoE shared expert, both projections.
    pub anchor_shared: Option<WeightQuant>,
    /// MoE router matrix.
    pub router: Option<WeightQuant>,
}

/// How the KV cache is stored. `Int8` is the N64 runtime's cache and the only choice the
/// reference can check; `Q4` is a what-if with no reference behind it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum KvQuant {
    #[default]
    Fp32,
    /// Symmetric INT8 per head-position (`fake_quant_kv_int8_ste`): scale `max_abs / 127`.
    Int8,
    /// Symmetric 4-bit per head-position, as section C4 of
    /// `PHASE-C-CONTEXT-AND-MEMORY-ARCHITECTURE.md` sketches it: one scale per head and
    /// position (`max_abs / 7`), values in `-8..=7`. The scale is kept in f32 here; the
    /// doc's BF16 scale storage is not modelled.
    Q4,
}

impl KvQuant {
    pub fn label(self) -> &'static str {
        match self {
            KvQuant::Fp32 => "fp32",
            KvQuant::Int8 => "int8",
            KvQuant::Q4 => "q4",
        }
    }
    pub fn parse(s: &str) -> Option<Self> {
        [KvQuant::Fp32, KvQuant::Int8, KvQuant::Q4].into_iter().find(|k| k.label() == s)
    }
    /// Bytes per cached value (K or V) on the cartridge, not counting scales.
    pub fn n64_bytes_per_value(self) -> f64 {
        match self {
            KvQuant::Fp32 => 4.0,
            KvQuant::Int8 => 1.0,
            KvQuant::Q4 => 0.5,
        }
    }
}

/// The quantization of one layer, role by role. `QuantPlan::attn` is `attn_qk` and
/// `attn_vo` together.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct LayerQuant {
    /// `wq`, `wk`.
    pub attn_qk: bool,
    /// `wv`, `wo`.
    pub attn_vo: bool,
    /// The main FFN and the routed MoE experts.
    pub ffn: bool,
    /// The dense Q4 anchor spine and the MoE shared expert.
    pub anchor_shared: bool,
    pub router: bool,
    /// BF8 rounding of this layer's linear inputs (only in models trained with it).
    pub act_bf8: bool,
    pub kv: KvQuant,
}

impl From<QuantPlan> for LayerQuant {
    fn from(p: QuantPlan) -> Self {
        LayerQuant { attn_qk: p.attn, attn_vo: p.attn, ffn: p.ffn, anchor_shared: p.anchor_shared, router: p.router, act_bf8: p.act_bf8, kv: if p.kv_int8 { KvQuant::Int8 } else { KvQuant::Fp32 } }
    }
}

/// A quantization plan per layer (role x layer). `QuantGrid::uniform(plan, n_layers)` is
/// exactly `plan`; from there single cells can be switched to see what one role in one
/// layer costs.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct QuantGrid {
    /// Token embedding / tied classifier, `emb_proj`, untied `wcls` (not per layer).
    pub emb: bool,
    /// BF8 rounding of `emb_proj`'s input (factorized embeddings only).
    #[serde(default)]
    pub emb_act_bf8: bool,
    pub layers: Vec<LayerQuant>,
}

impl QuantGrid {
    /// Role names `set` / `get` accept. `attn` is both attention halves; `kv_int8` is
    /// `kv == Int8`.
    pub const ROLES: [&'static str; 9] = ["emb", "attn", "attn_qk", "attn_vo", "ffn", "anchor_shared", "router", "act_bf8", "kv_int8"];

    pub fn uniform(plan: impl Into<QuantPlan>, n_layers: usize) -> Self {
        let plan: QuantPlan = plan.into();
        Self { emb: plan.emb, emb_act_bf8: plan.act_bf8, layers: vec![LayerQuant::from(plan); n_layers] }
    }

    /// Switches one role in one layer (`None`: every layer). `emb` ignores the layer.
    /// Returns false for an unknown role or a layer out of range.
    pub fn set(&mut self, role: &str, layer: Option<usize>, on: bool) -> bool {
        if role == "emb" {
            self.emb = on;
            return true;
        }
        if layer.map(|l| l >= self.layers.len()).unwrap_or(false) || !Self::ROLES.contains(&role) {
            return false;
        }
        if role == "act_bf8" && layer.is_none() {
            self.emb_act_bf8 = on;
        }
        for (i, lq) in self.layers.iter_mut().enumerate() {
            if layer.map(|l| l != i).unwrap_or(false) {
                continue;
            }
            match role {
                "attn" => {
                    lq.attn_qk = on;
                    lq.attn_vo = on;
                }
                "attn_qk" => lq.attn_qk = on,
                "attn_vo" => lq.attn_vo = on,
                "ffn" => lq.ffn = on,
                "anchor_shared" => lq.anchor_shared = on,
                "router" => lq.router = on,
                "act_bf8" => lq.act_bf8 = on,
                "kv_int8" => lq.kv = if on { KvQuant::Int8 } else { KvQuant::Fp32 },
                _ => return false,
            }
        }
        true
    }

    /// Sets the KV cache precision of one layer (`None`: every layer).
    pub fn set_kv(&mut self, layer: Option<usize>, kv: KvQuant) -> bool {
        if layer.map(|l| l >= self.layers.len()).unwrap_or(false) {
            return false;
        }
        for (i, lq) in self.layers.iter_mut().enumerate() {
            if layer.map(|l| l == i).unwrap_or(true) {
                lq.kv = kv;
            }
        }
        true
    }

    /// Whether a role is on in a layer (`None`: in every layer).
    pub fn get(&self, role: &str, layer: Option<usize>) -> Option<bool> {
        if role == "emb" {
            return Some(self.emb);
        }
        let one = |lq: &LayerQuant| -> Option<bool> {
            Some(match role {
                "attn" => lq.attn_qk && lq.attn_vo,
                "attn_qk" => lq.attn_qk,
                "attn_vo" => lq.attn_vo,
                "ffn" => lq.ffn,
                "anchor_shared" => lq.anchor_shared,
                "router" => lq.router,
                "act_bf8" => lq.act_bf8,
                "kv_int8" => lq.kv == KvQuant::Int8,
                _ => return None,
            })
        };
        match layer {
            Some(l) => one(self.layers.get(l)?),
            None => {
                let mut all = true;
                for lq in &self.layers {
                    all &= one(lq)?;
                }
                Some(all)
            }
        }
    }

    /// The whole-model plan this grid equals, when it is uniform and expressible as one
    /// (both attention halves alike, KV FP32 or INT8).
    pub fn as_plan(&self) -> Option<QuantPlan> {
        let first = *self.layers.first()?;
        if self.layers.iter().any(|l| *l != first) || first.attn_qk != first.attn_vo || first.kv == KvQuant::Q4 || self.emb_act_bf8 != first.act_bf8 {
            return None;
        }
        Some(QuantPlan { emb: self.emb, attn: first.attn_qk, ffn: first.ffn, anchor_shared: first.anchor_shared, router: first.router, act_bf8: first.act_bf8, kv_int8: first.kv == KvQuant::Int8 })
    }

    /// The coarsest description: a component is on when any layer has it on.
    pub fn summary(&self) -> QuantPlan {
        let any = |f: fn(&LayerQuant) -> bool| self.layers.iter().any(f);
        QuantPlan {
            emb: self.emb,
            attn: any(|l| l.attn_qk || l.attn_vo),
            ffn: any(|l| l.ffn),
            anchor_shared: any(|l| l.anchor_shared),
            router: any(|l| l.router),
            act_bf8: self.emb_act_bf8 || any(|l| l.act_bf8),
            kv_int8: any(|l| l.kv != KvQuant::Fp32),
        }
    }

    /// The plan's label when the grid is one, else `grid(<roles on somewhere>)`.
    pub fn label(&self) -> String {
        match self.as_plan() {
            Some(p) => p.label(),
            None => format!("grid({})", self.summary().label()),
        }
    }
}

/// Symmetric 4-bit quantization of one head-position vector (the `KvQuant::Q4` what-if).
fn kv_quant_q4(x: &mut [f32]) {
    let max_abs = x.iter().fold(0f32, |m, v| m.max(v.abs()));
    let scale = max_abs / 7.0;
    let safe = if scale == 0.0 { 1.0 } else { scale };
    for v in x {
        *v = (*v / safe).round_ties_even().clamp(-8.0, 7.0) * scale;
    }
}

/// Activation statistics accumulated over every token a session has stepped.
#[derive(Debug, Clone, Default)]
pub struct Stats {
    pub tokens: u64,
    /// Per layer: ternary/main hidden units with activation > 0 (anchor and shared excluded).
    pub relu_active: Vec<u64>,
    pub relu_total: Vec<u64>,
    /// Per layer: block-sparse blocks left active after the top-K cap.
    pub block_active: Vec<u64>,
    pub block_total: Vec<u64>,
    /// Per layer, per expert: times the router selected the expert.
    pub expert_counts: Vec<Vec<u64>>,
}

impl Stats {
    fn new(m: &Model) -> Self {
        let n = m.cfg.n_layers;
        Self {
            tokens: 0,
            relu_active: vec![0; n],
            relu_total: vec![0; n],
            block_active: vec![0; n],
            block_total: vec![0; n],
            expert_counts: if m.cfg.is_moe() { vec![vec![0; m.cfg.n_experts]; n] } else { Vec::new() },
        }
    }

    pub fn relu_active_frac(&self) -> Option<f64> {
        let t: u64 = self.relu_total.iter().sum();
        (t > 0).then(|| self.relu_active.iter().sum::<u64>() as f64 / t as f64)
    }

    pub fn relu_active_frac_layer(&self, i: usize) -> Option<f64> {
        (self.relu_total[i] > 0).then(|| self.relu_active[i] as f64 / self.relu_total[i] as f64)
    }

    pub fn block_active_frac(&self) -> Option<f64> {
        let t: u64 = self.block_total.iter().sum();
        (t > 0).then(|| self.block_active.iter().sum::<u64>() as f64 / t as f64)
    }

    /// Expert load summed over layers.
    pub fn expert_load(&self) -> Option<Vec<u64>> {
        let first = self.expert_counts.first()?;
        let mut out = vec![0u64; first.len()];
        for l in &self.expert_counts {
            for (o, c) in out.iter_mut().zip(l) {
                *o += c;
            }
        }
        Some(out)
    }

    pub fn merge(&mut self, o: &Stats) {
        self.tokens += o.tokens;
        let add = |a: &mut Vec<u64>, b: &Vec<u64>| {
            if a.len() < b.len() {
                a.resize(b.len(), 0);
            }
            for (x, y) in a.iter_mut().zip(b) {
                *x += y;
            }
        };
        add(&mut self.relu_active, &o.relu_active);
        add(&mut self.relu_total, &o.relu_total);
        add(&mut self.block_active, &o.block_active);
        add(&mut self.block_total, &o.block_total);
        if self.expert_counts.len() < o.expert_counts.len() {
            self.expert_counts.resize(o.expert_counts.len(), Vec::new());
        }
        for (a, b) in self.expert_counts.iter_mut().zip(&o.expert_counts) {
            add(a, b);
        }
    }
}

/// Visits a probe site when a probe is attached.
macro_rules! tap {
    ($probe:expr, $site:expr, $pos:expr, $v:expr) => {
        if let Some(p) = $probe.as_deref_mut() {
            p.visit($site, $pos, $v);
        }
    };
}

/// `tap!` for an extended site.
macro_rules! tap_ext {
    ($probe:expr, $site:expr, $pos:expr, $v:expr) => {
        if let Some(p) = $probe.as_deref_mut() {
            p.visit_ext($site, $pos, $v);
        }
    };
}

pub struct Session {
    pub model: Arc<Model>,
    plan: QuantPlan,
    top_k: usize,
    pos: usize,
    /// `[layer][kv_head]` -> `[pos * head_dim]`, post-RoPE (and post-INT8 in QAT mode).
    kc: Vec<Vec<Vec<f32>>>,
    /// Post value-residual blend (and post-INT8).
    vc: Vec<Vec<Vec<f32>>>,
    logits: Vec<f32>,
    /// Most positions the KV cache may hold.
    cap: usize,
    pub stats: Stats,
    /// Capture / edit hooks; `None` (the default) costs one check per site.
    probe: Option<Box<ProbeState>>,
    /// Per-layer plan; `None` means `plan` applies to every layer.
    grid: Option<Box<QuantGrid>>,
    /// The active LNLR adapter and its runtime intensity (`lain_lora_set_scale`).
    adapter: Option<(Arc<Adapter>, f32)>,
}

/// Adds the active adapter's delta for one linear: `out += (alpha / rank) * scale * B (A x)`,
/// where `x` is exactly what the linear itself was given (after any BF8 rounding), as
/// `QatLoraLinear.forward` does. The delta is a probe site.
#[inline]
fn lora_add(lora: Option<&(Arc<Adapter>, f32)>, layer: usize, target: usize, x: &[f32], out: &mut [f32], pos: usize, probe: &mut Option<Box<ProbeState>>) {
    let Some((adapter, scale)) = lora else { return };
    let Some(mut delta) = adapter.delta(layer, target, x, out.len(), *scale) else { return };
    tap_ext!(probe, ExtSite::LoraDelta(layer, target), pos, &mut delta);
    for (o, v) in out.iter_mut().zip(&delta) {
        // a zero delta leaves the output bit-identical (also the sign of a zero)
        if *v != 0.0 {
            *o += v;
        }
    }
}

fn rmsnorm(x: &[f32], w: &[f32], eps: f32, out: &mut [f32]) {
    let inv = inv_rms(x, eps);
    for ((o, &v), &g) in out.iter_mut().zip(x).zip(w) {
        *o = v * inv * g;
    }
}

/// `rsqrt(mean(x^2) + eps)`; the mean is summed in torch's order so the norm is bit-identical.
fn inv_rms(x: &[f32], eps: f32) -> f32 {
    1.0 / (mean_sq(x) + eps).sqrt()
}

fn softmax_inplace(x: &mut [f32]) {
    let m = x.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    for v in x.iter_mut() {
        *v -= m;
    }
    exp_inplace(x);
    let s: f32 = x.iter().sum();
    let inv = 1.0 / s;
    for v in x.iter_mut() {
        *v *= inv;
    }
}

/// Indices of the `k` largest scores, descending (lower index first on ties).
fn top_k_idx(scores: &[f32], k: usize) -> Vec<usize> {
    let mut idx: Vec<usize> = (0..scores.len()).collect();
    idx.sort_by(|&a, &b| scores[b].total_cmp(&scores[a]).then(a.cmp(&b)));
    idx.truncate(k);
    idx
}

impl Session {
    /// A session limited to the trained context (`seq_len`).
    pub fn new(model: Arc<Model>, quant: QuantMode) -> Self {
        let cap = model.capacity();
        Self::with_capacity(model, quant, cap)
    }

    /// A session whose KV cache holds up to `cap` positions. `cap` may exceed the trained
    /// `seq_len`: RoPE angles are formed per position, as the reference does when given a
    /// longer sequence. Past `seq_len` the model is extrapolating.
    pub fn with_capacity(model: Arc<Model>, quant: QuantMode, cap: usize) -> Self {
        Self::with_plan(model, quant.into(), cap)
    }

    /// As `with_capacity`, with the quantization chosen component by component.
    pub fn with_plan(model: Arc<Model>, plan: QuantPlan, cap: usize) -> Self {
        let nl = model.cfg.n_layers;
        let nkv = model.cfg.n_kv_heads;
        let reserve = cap.min(model.capacity()) * model.cfg.head_dim();
        let mk = || (0..nl).map(|_| (0..nkv).map(|_| Vec::with_capacity(reserve)).collect()).collect();
        let stats = Stats::new(&model);
        let top_k = model.native_top_k();
        Self { kc: mk(), vc: mk(), logits: vec![0.0; model.cfg.vocab_size], cap: cap.max(1), stats, top_k, plan, pos: 0, model, probe: None, grid: None, adapter: None }
    }

    /// As `with_plan`, with the quantization chosen per layer and role. The grid must have
    /// one entry per layer of the model.
    pub fn with_grid(model: Arc<Model>, grid: QuantGrid, cap: usize) -> std::result::Result<Self, String> {
        let mut s = Self::with_plan(model, grid.summary(), cap);
        s.set_grid(grid)?;
        Ok(s)
    }

    pub fn capacity(&self) -> usize {
        self.cap
    }

    /// The two-switch view of the plan (exact for FP32 and N64; see `QuantPlan::mode`).
    pub fn quant(&self) -> QuantMode {
        self.plan.mode()
    }

    /// The whole-model plan. With a non-uniform grid attached this is its summary (a
    /// component is on when any layer has it on); `grid()` has the detail.
    pub fn plan(&self) -> QuantPlan {
        self.plan
    }

    /// The per-layer plan in force (the uniform grid of `plan()` when none was set).
    pub fn grid(&self) -> QuantGrid {
        match &self.grid {
            Some(g) => (**g).clone(),
            None => QuantGrid::uniform(self.plan, self.model.cfg.n_layers),
        }
    }

    /// Sets a per-layer plan. Like `set_plan` this resets the session when it changes
    /// anything: cached K/V were produced under the old plan.
    pub fn set_grid(&mut self, grid: QuantGrid) -> std::result::Result<(), String> {
        if grid.layers.len() != self.model.cfg.n_layers {
            return Err(format!("grid has {} layers, the model has {}", grid.layers.len(), self.model.cfg.n_layers));
        }
        if self.grid() == grid {
            return Ok(());
        }
        self.plan = grid.summary();
        self.grid = if grid.as_plan() == Some(self.plan) { None } else { Some(Box::new(grid)) };
        self.reset();
        Ok(())
    }

    /// Attaches an LNLR adapter (or with `None` removes it). The base weights stay shared
    /// with every other session of the model. Like a plan change this resets the session
    /// when the adapter changes, since cached K/V were produced under the other one (the
    /// cartridge likewise drops its KV session when the routed bank changes).
    pub fn set_adapter(&mut self, adapter: Option<Arc<Adapter>>) -> std::result::Result<(), String> {
        let same = match (&self.adapter, &adapter) {
            (Some((a, _)), Some(b)) => Arc::ptr_eq(a, b),
            (None, None) => true,
            _ => false,
        };
        self.set_adapter_keep_cache(adapter)?;
        if !same {
            self.reset();
        }
        Ok(())
    }

    /// As `set_adapter` without clearing the KV cache: the adapter starts (or stops) acting
    /// on the next step, on top of a prefix computed without it.
    pub fn set_adapter_keep_cache(&mut self, adapter: Option<Arc<Adapter>>) -> std::result::Result<(), String> {
        if let Some(a) = &adapter {
            a.compatible(&self.model.cfg)?;
        }
        let scale = self.adapter.as_ref().map(|(_, s)| *s).unwrap_or(1.0);
        self.adapter = adapter.map(|a| (a, scale));
        Ok(())
    }

    pub fn adapter(&self) -> Option<&Arc<Adapter>> {
        self.adapter.as_ref().map(|(a, _)| a)
    }

    /// Runtime intensity of the active adapter, multiplied into `alpha / rank` and clamped
    /// to `[0, 2]` as `lain_lora_set_scale` does (1 by default; 0 bypasses the adapter).
    /// Takes effect on the next step; the KV cache is kept.
    pub fn set_adapter_scale(&mut self, scale: f32) {
        if let Some((_, s)) = self.adapter.as_mut() {
            // as the C: anything that is not >= 0 (NaN included) is 0, anything above 2 is 2
            *s = if !(scale >= 0.0) {
                0.0
            } else if scale > 2.0 {
                2.0
            } else {
                scale
            };
        }
    }

    pub fn adapter_scale(&self) -> f32 {
        self.adapter.as_ref().map(|(_, s)| *s).unwrap_or(1.0)
    }

    #[inline]
    fn layer_quant(&self, layer: usize) -> LayerQuant {
        match &self.grid {
            Some(g) => g.layers[layer],
            None => LayerQuant::from(self.plan),
        }
    }

    pub fn top_k(&self) -> usize {
        self.top_k
    }

    /// Tokens stepped so far.
    pub fn pos(&self) -> usize {
        self.pos
    }

    pub fn remaining(&self) -> usize {
        self.cap - self.pos
    }

    /// Drops every cached position from `n` on, so the next step is position `n`. Used for
    /// session prefix reuse: keep the shared prefix, re-feed the rest. Statistics keep
    /// counting.
    pub fn truncate(&mut self, n: usize) {
        if n >= self.pos {
            return;
        }
        let hd = self.model.cfg.head_dim();
        for l in self.kc.iter_mut().chain(self.vc.iter_mut()) {
            for h in l {
                h.truncate(n * hd);
            }
        }
        self.pos = n;
    }

    /// StreamingLLM window roll, as `lain_arch_shift_kv`: keeps the first `keep` positions
    /// (attention sinks), drops the next `drop`, and slides the rest down. The next step is
    /// position `pos - drop`. Like the C, cached K keeps the RoPE rotation of the position
    /// it was written at; it is not re-rotated.
    pub fn shift(&mut self, keep: usize, drop: usize) {
        if drop == 0 || keep + drop >= self.pos {
            return;
        }
        let hd = self.model.cfg.head_dim();
        for l in self.kc.iter_mut().chain(self.vc.iter_mut()) {
            for h in l {
                h.drain(keep * hd..(keep + drop) * hd);
            }
        }
        self.pos -= drop;
    }

    /// Clears the KV cache and statistics. An attached probe stays attached.
    pub fn reset(&mut self) {
        self.pos = 0;
        for l in self.kc.iter_mut().chain(self.vc.iter_mut()) {
            for h in l {
                h.clear();
            }
        }
        self.stats = Stats::new(&self.model);
    }

    /// Changing the quantization mode invalidates the cache (the cached K/V were produced by
    /// the other weight set), so this resets the session; re-prime it from the context.
    pub fn set_quant(&mut self, quant: QuantMode) {
        self.set_plan(quant.into());
    }

    /// As `set_quant`, component by component.
    pub fn set_plan(&mut self, plan: QuantPlan) {
        if plan != self.plan || self.grid.is_some() {
            self.plan = plan;
            self.grid = None;
            self.reset();
        }
    }

    /// Live MoE `top_k` override (`set_moe_topk`). Earlier tokens' residual streams, and so
    /// their cached K/V, depend on `top_k`; this resets the session too.
    pub fn set_top_k(&mut self, k: usize) {
        let k = if self.model.cfg.is_moe() { k.clamp(1, self.model.cfg.n_experts) } else { self.top_k };
        if k != self.top_k {
            self.top_k = k;
            self.reset();
        }
    }

    /// Attaches (or with `None` removes) a probe. The KV cache is left alone, so a probe can
    /// start acting mid-sequence on top of an unedited prefix.
    pub fn set_probe(&mut self, probe: Option<Probe>) {
        self.probe = probe.map(|p| Box::new(ProbeState::new(p)));
    }

    /// The attached probe, if any.
    pub fn probe(&self) -> Option<&Probe> {
        self.probe.as_deref().map(|p| &p.probe)
    }

    /// The captures of the last step (empty without a probe). Taking it leaves an empty trace.
    pub fn take_trace(&mut self) -> Trace {
        self.probe.as_deref_mut().map(|p| std::mem::take(&mut p.trace)).unwrap_or_default()
    }

    /// Steps every token and returns the trace of each position. Needs a probe with
    /// captures to return anything useful.
    pub fn trace_tokens(&mut self, tokens: &[u32]) -> Vec<Trace> {
        tokens
            .iter()
            .map(|&t| {
                self.step(t);
                self.take_trace()
            })
            .collect()
    }

    pub fn logits(&self) -> &[f32] {
        &self.logits
    }

    /// Cached `(K, V)` of one layer / KV head, `[pos * head_dim]` each (diagnostics).
    pub fn kv_cache(&self, layer: usize, kv_head: usize) -> (&[f32], &[f32]) {
        (&self.kc[layer][kv_head], &self.vc[layer][kv_head])
    }

    /// Bytes this session holds: the KV cache as allocated, the logits buffer and the last
    /// trace. The model is counted by `Model::resident_bytes`.
    pub fn resident_bytes(&self) -> usize {
        let kv: usize = self.kc.iter().chain(self.vc.iter()).flatten().map(|h| h.capacity() * 4).sum();
        kv + self.logits.capacity() * 4 + self.probe.as_deref().map_or(0, |p| p.trace.bytes())
    }

    /// Bytes a session of `positions` cached tokens needs on this machine (FP32 K and V per
    /// layer and KV head, plus the logits buffer), before it is created.
    pub fn estimate_bytes(cfg: &ModelConfig, positions: usize) -> usize {
        cfg.n_layers * cfg.n_kv_heads * positions * cfg.head_dim() * 4 * 2 + cfg.vocab_size * 4
    }

    /// Feeds a run of tokens; returns the logits after the last one.
    pub fn feed(&mut self, tokens: &[u32]) -> &[f32] {
        for &t in tokens {
            self.step(t);
        }
        &self.logits
    }

    /// Advances one token and returns the next-token logits. Panics when the context is
    /// full (`pos == seq_len`): check `remaining()` first.
    pub fn step(&mut self, tok: u32) -> &[f32] {
        let m = self.model.clone();
        let cfg = &m.cfg;
        assert!(self.pos < self.cap, "context full ({} tokens)", self.cap);
        assert!((tok as usize) < cfg.vocab_size, "token {tok} out of vocabulary");
        let (emb_q, emb_actq) = match &self.grid {
            Some(g) => (g.emb, g.emb_act_bf8),
            None => (self.plan.emb, self.plan.act_bf8),
        };
        let w_emb = usize::from(emb_q);
        let actq = emb_actq && m.act_bf8;
        let lora = self.adapter.clone();
        let lora = lora.as_ref();
        let d = cfg.dim;
        let eps = cfg.rms_eps;
        let pos = self.pos;
        let mut scratch = Vec::new();
        // the probe lives outside `self` for the step, so sites can be visited while the
        // KV cache is borrowed
        let mut probe = self.probe.take();
        if let Some(p) = probe.as_deref_mut() {
            p.begin(pos, tok);
        }

        let e = &m.emb[w_emb][tok as usize * m.emb_d..(tok as usize + 1) * m.emb_d];
        let mut x = match &m.emb_proj {
            Some(p) => {
                let xin = if actq {
                    act_quant_g32(e, &mut scratch);
                    &scratch[..]
                } else {
                    e
                };
                p.apply(w_emb, xin)
            }
            None => e.to_vec(),
        };
        tap!(probe, Site::Embed, pos, &mut x);
        let x0 = x.clone();
        let n_layers = cfg.n_layers;
        let n_skips = cfg.n_unet_skips();
        let mut enc: Vec<Vec<f32>> = Vec::with_capacity(n_skips);
        let mut v0: Vec<f32> = Vec::new();
        let mut h = vec![0f32; d];

        for i in 0..n_layers {
            let layer = &m.layers[i];
            if i > 0 {
                if let (Some(xr), Some(x0r)) = (&m.x_resid, &m.x0_resid) {
                    for (xv, &x0v) in x.iter_mut().zip(&x0) {
                        *xv = xr[i] * *xv + x0r[i] * x0v;
                    }
                }
            }
            if n_skips > 0 && i >= n_layers - n_skips {
                let s = n_layers - 1 - i;
                let w = m.unet_w[s];
                for (xv, &ev) in x.iter_mut().zip(&enc[s]) {
                    *xv += w * ev;
                }
            }
            if i < n_skips {
                enc.push(x.clone());
            }
            tap!(probe, Site::ResidPre(i), pos, &mut x);
            let lq = self.layer_quant(i);
            let actq = lq.act_bf8 && m.act_bf8;
            rmsnorm(&x, &layer.attn_norm, eps, &mut h);
            let mut attn_out = self.attention(&m, i, &h, &mut v0, lq, actq, lora, &mut probe);
            tap!(probe, Site::AttnOut(i), pos, &mut attn_out);
            match &layer.ffn_norm {
                None => {
                    // parallel attention + FFN off one shared norm
                    let mut f = self.mix(&m, i, &h, lq, actq, lora, &mut probe);
                    tap!(probe, Site::FfnOut(i), pos, &mut f);
                    for ((xv, a), b) in x.iter_mut().zip(&attn_out).zip(&f) {
                        *xv = *xv + a + b;
                    }
                }
                Some(fnorm) => {
                    for (xv, a) in x.iter_mut().zip(&attn_out) {
                        *xv += a;
                    }
                    tap!(probe, Site::ResidMid(i), pos, &mut x);
                    rmsnorm(&x, fnorm, eps, &mut h);
                    let mut f = self.mix(&m, i, &h, lq, actq, lora, &mut probe);
                    tap!(probe, Site::FfnOut(i), pos, &mut f);
                    for (xv, b) in x.iter_mut().zip(&f) {
                        *xv += b;
                    }
                }
            }
            tap!(probe, Site::ResidPost(i), pos, &mut x);
        }

        rmsnorm(&x, &m.final_norm, eps, &mut h);
        tap!(probe, Site::FinalNorm, pos, &mut h);
        m.classify_into(w_emb, &h, &mut self.logits);
        tap!(probe, Site::Logits, pos, &mut self.logits);
        self.probe = probe;
        self.pos += 1;
        self.stats.tokens += 1;
        &self.logits
    }

    #[allow(clippy::too_many_arguments)]
    fn attention(&mut self, m: &Model, i: usize, h: &[f32], v0: &mut Vec<f32>, lq: LayerQuant, actq: bool, lora: Option<&(Arc<Adapter>, f32)>, probe: &mut Option<Box<ProbeState>>) -> Vec<f32> {
        let cfg = &m.cfg;
        let l = &m.layers[i];
        let (w_qk, w_vo) = (usize::from(lq.attn_qk), usize::from(lq.attn_vo));
        let pos = self.pos;
        let (d, hd, nh, nkv) = (cfg.dim, cfg.head_dim(), cfg.n_heads, cfg.n_kv_heads);
        let kv_mul = nh / nkv;
        let eps = cfg.rms_eps;
        let mut hq = Vec::new();
        let hin = if actq {
            act_quant_g32(h, &mut hq);
            &hq[..]
        } else {
            h
        };
        let mut q = l.wq.apply(w_qk, hin);
        let mut k = l.wk.apply(w_qk, hin);
        let mut v = l.wv.apply(w_vo, hin);
        if lora.is_some() {
            lora_add(lora, i, 0, hin, &mut q, pos, probe);
            lora_add(lora, i, 1, hin, &mut k, pos, probe);
            lora_add(lora, i, 2, hin, &mut v, pos, probe);
        }

        if let Some(temp) = &l.qk_temp {
            // gainless QK-Norm with one learnable temperature per query head
            for (hh, qh) in q.chunks_exact_mut(hd).enumerate() {
                let inv = inv_rms(qh, eps);
                let t = temp[hh];
                for e in qh {
                    *e = *e * inv * t;
                }
            }
            for kh in k.chunks_exact_mut(hd) {
                let inv = inv_rms(kh, eps);
                for e in kh {
                    *e *= inv;
                }
            }
        } else if let (Some(qw), Some(kw)) = (&l.q_norm, &l.k_norm) {
            for qh in q.chunks_exact_mut(hd) {
                let inv = inv_rms(qh, eps);
                for (e, g) in qh.iter_mut().zip(qw) {
                    *e = *e * inv * g;
                }
            }
            for kh in k.chunks_exact_mut(hd) {
                let inv = inv_rms(kh, eps);
                for (e, g) in kh.iter_mut().zip(kw) {
                    *e = *e * inv * g;
                }
            }
        }

        // ResFormer value residual: blend toward layer 0's raw (pre-blend, unquantized) V.
        if i == 0 {
            if cfg.value_residual {
                *v0 = v.clone();
            }
        } else if let Some(alpha) = l.v_res_alpha {
            if !v0.is_empty() {
                let a = alpha.clamp(0.0, 1.0);
                for (ve, &v0e) in v.iter_mut().zip(v0.iter()) {
                    *ve = (1.0 - a) * *ve + a * v0e;
                }
            }
        }

        // interleaved partial RoPE on pairs (2j, 2j+1) of the first rope_dim dims
        let half = m.rope_inv_freq.len();
        let (mut cos, mut sin) = (vec![0f32; half], vec![0f32; half]);
        for j in 0..half {
            let a = self.pos as f32 * m.rope_inv_freq[j];
            cos[j] = a.cos();
            sin[j] = a.sin();
        }
        for head in q.chunks_exact_mut(hd).chain(k.chunks_exact_mut(hd)) {
            for j in 0..half {
                let (a, b) = (head[2 * j], head[2 * j + 1]);
                head[2 * j] = a * cos[j] - b * sin[j];
                head[2 * j + 1] = a * sin[j] + b * cos[j];
            }
        }

        match lq.kv {
            KvQuant::Fp32 => {}
            KvQuant::Int8 => {
                for kh in k.chunks_exact_mut(hd) {
                    kv_quant_int8(kh);
                }
                for vh in v.chunks_exact_mut(hd) {
                    kv_quant_int8(vh);
                }
            }
            KvQuant::Q4 => {
                for kh in k.chunks_exact_mut(hd).chain(v.chunks_exact_mut(hd)) {
                    kv_quant_q4(kh);
                }
            }
        }
        for g in 0..nkv {
            self.kc[i][g].extend_from_slice(&k[g * hd..(g + 1) * hd]);
            self.vc[i][g].extend_from_slice(&v[g * hd..(g + 1) * hd]);
        }

        // causal attention over the cache: everything for global layers, the most recent
        // `window` positions (current one included) for sliding layers
        let t = self.pos + 1;
        let start = if l.window > 0 && t > l.window { t - l.window } else { 0 };
        let n = t - start;
        let scale = 1.0 / (hd as f32).sqrt();
        let mut y = vec![0f32; d];
        let mut sc = vec![0f32; n];
        for hh in 0..nh {
            let g = hh / kv_mul;
            let kmat = &self.kc[i][g][start * hd..t * hd];
            let vmat = &self.vc[i][g][start * hd..t * hd];
            gemv(kmat, n, hd, &q[hh * hd..(hh + 1) * hd], &mut sc);
            for s in sc.iter_mut() {
                *s *= scale;
            }
            softmax_inplace(&mut sc);
            tap!(probe, Site::AttnPattern(i, hh), self.pos, &mut sc);
            gemv_t(vmat, n, hd, &sc, &mut y[hh * hd..(hh + 1) * hd]);
            tap_ext!(probe, ExtSite::HeadOut(i, hh), pos, &mut y[hh * hd..(hh + 1) * hd]);
        }
        let yin = if actq {
            act_quant_g32(&y, &mut hq);
            &hq[..]
        } else {
            &y[..]
        };
        let mut out = l.wo.apply(w_vo, yin);
        lora_add(lora, i, 3, yin, &mut out, pos, probe);
        out
    }

    #[allow(clippy::too_many_arguments)]
    fn mix(&mut self, m: &Model, i: usize, h: &[f32], lq: LayerQuant, actq: bool, lora: Option<&(Arc<Adapter>, f32)>, probe: &mut Option<Box<ProbeState>>) -> Vec<f32> {
        let (w_ffn, w_anchor) = (usize::from(lq.ffn), usize::from(lq.anchor_shared));
        match &m.layers[i].mixer {
            // the adapter's W1 / W2 / W3 targets are the dense main FFN, or the MoE shared expert
            Mixer::Dense(f) => self.ffn(f, i, h, w_ffn, w_anchor, actq, true, Site::FfnHidden(i), lora, probe),
            Mixer::Moe(mo) => self.moe(mo, i, h, lq, actq, lora, probe),
        }
    }

    /// One FFN. `wi` picks the weight set of its own projections and `wi_anchor` that of the
    /// anchor spine. `track` adds its hidden activations to the sparsity statistics (the
    /// main FFN and routed experts; not the Q4 shared expert). `site` is where its hidden
    /// activation is visible to a probe.
    #[allow(clippy::too_many_arguments)]
    fn ffn(&mut self, f: &Ffn, layer: usize, x: &[f32], wi: usize, wi_anchor: usize, actq: bool, track: bool, site: Site, lora: Option<&(Arc<Adapter>, f32)>, probe: &mut Option<Box<ProbeState>>) -> Vec<f32> {
        let pos = self.pos;
        // the same activation after `expert_gain`: what the down projection is given
        let gained = match site {
            Site::ExpertHidden(l, e) => ExtSite::ExpertGained(l, e),
            _ => ExtSite::FfnGained(layer),
        };
        match f {
            Ffn::Swiglu(s) => {
                // w2(silu(w1 x) * w3 x); SwiGLU linears never take the BF8 activation quant
                let mut a = s.w1.apply(wi, x);
                let mut b = s.w3.apply(wi, x);
                if lora.is_some() {
                    lora_add(lora, layer, 4, x, &mut a, pos, probe);
                    lora_add(lora, layer, 6, x, &mut b, pos, probe);
                }
                for (av, bv) in a.iter_mut().zip(&b) {
                    let z = *av;
                    *av = z / (1.0 + (-z).exp()) * bv;
                }
                tap!(probe, site, pos, &mut a);
                tap_ext!(probe, gained, pos, &mut a);
                let mut out = s.w2.apply(wi, &a);
                lora_add(lora, layer, 5, &a, &mut out, pos, probe);
                out
            }
            Ffn::Relu2(r) => {
                let mut xq = Vec::new();
                let xin = if actq {
                    act_quant_g32(x, &mut xq);
                    &xq[..]
                } else {
                    x
                };
                let mut a = r.w1.apply(wi, xin);
                lora_add(lora, layer, 4, xin, &mut a, pos, probe);
                for v in a.iter_mut() {
                    let p = v.max(0.0);
                    *v = p * p;
                }
                if r.block > 0 {
                    let n_blk = a.len() / r.block;
                    let mut kept: Option<Vec<bool>> = None;
                    if r.max_active > 0 && r.max_active < n_blk {
                        // deterministic top-K_max block cap by block L2 norm
                        let norms: Vec<f32> = a.chunks_exact(r.block).map(|b| (b.iter().map(|v| v * v).sum::<f32>() + 1e-12).sqrt()).collect();
                        let keep = top_k_idx(&norms, r.max_active);
                        let mut mask = vec![false; n_blk];
                        for b in keep {
                            mask[b] = true;
                        }
                        for (b, blk) in a.chunks_exact_mut(r.block).enumerate() {
                            if !mask[b] {
                                blk.fill(0.0);
                            }
                        }
                        kept = Some(mask);
                    }
                    if let Some(p) = probe.as_deref_mut() {
                        p.record_ext(ExtSite::SparseMask(layer), || match &kept {
                            Some(m) => m.iter().map(|&k| if k { 1.0 } else { 0.0 }).collect(),
                            None => vec![1.0; n_blk],
                        });
                    }
                }
                // a probe sees (and may edit) the activation before the statistics count it
                tap!(probe, site, pos, &mut a);
                if r.block > 0 && track {
                    self.stats.block_active[layer] += a.chunks_exact(r.block).filter(|b| b.iter().any(|&v| v > 0.0)).count() as u64;
                    self.stats.block_total[layer] += (a.len() / r.block) as u64;
                }
                if track {
                    self.stats.relu_active[layer] += a.iter().filter(|&&v| v > 0.0).count() as u64;
                    self.stats.relu_total[layer] += a.len() as u64;
                }
                if let Some(g) = &r.gain {
                    for (v, gv) in a.iter_mut().zip(g) {
                        *v *= gv;
                    }
                }
                tap_ext!(probe, gained, pos, &mut a);
                let mut aq = Vec::new();
                let ain = if actq {
                    act_quant_g32(&a, &mut aq);
                    &aq[..]
                } else {
                    &a[..]
                };
                let mut out = r.w2.apply(wi, ain);
                lora_add(lora, layer, 5, ain, &mut out, pos, probe);
                let mut aq = Vec::new();
                if let Some((a1, a2)) = &r.anchor {
                    let mut ha = a1.apply(wi_anchor, xin);
                    for v in ha.iter_mut() {
                        let p = v.max(0.0);
                        *v = p * p;
                    }
                    tap!(probe, Site::AnchorHidden(layer), pos, &mut ha);
                    let o2 = if actq {
                        act_quant_g32(&ha, &mut aq);
                        a2.apply(wi_anchor, &aq)
                    } else {
                        a2.apply(wi_anchor, &ha)
                    };
                    for (o, v) in out.iter_mut().zip(&o2) {
                        *o += v;
                    }
                }
                out
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn moe(&mut self, mo: &Moe, layer: usize, h: &[f32], lq: LayerQuant, actq: bool, lora: Option<&(Arc<Adapter>, f32)>, probe: &mut Option<Box<ProbeState>>) -> Vec<f32> {
        let pos = self.pos;
        let (w_ffn, w_shared, w_router) = (usize::from(lq.ffn), usize::from(lq.anchor_shared), usize::from(lq.router));
        let ne = mo.experts.len();
        // the router reads the un-quantized activation; its weights are Q4 when router_qat_q4
        let mut raw = mo.router.apply(w_router, h);
        tap!(probe, Site::Router(layer), pos, &mut raw);
        let (forced, banned) = match probe.as_deref() {
            Some(p) => p.router_override(layer, pos),
            None => (None, Vec::new()),
        };
        let k = self.top_k.clamp(1, ne).min(ne.saturating_sub(banned.iter().filter(|&&e| e < ne).count()).max(1));
        // forced experts replace the selection; banned ones can never win it
        let pick = |sel: &mut [f32]| -> Vec<usize> {
            if let Some(f) = &forced {
                let mut out: Vec<usize> = Vec::with_capacity(f.len());
                for &e in f {
                    if e < ne && !out.contains(&e) {
                        out.push(e);
                    }
                }
                if !out.is_empty() {
                    return out;
                }
            }
            for &e in &banned {
                if e < ne {
                    sel[e] = f32::NEG_INFINITY;
                }
            }
            top_k_idx(sel, k)
        };
        let (top, weights): (Vec<usize>, Vec<f32>) = if mo.logit_bias {
            // logit-space bias -> top-K -> softmax over the winning (un-biased) logits only
            let mut sel: Vec<f32> = match &mo.router_b {
                Some(b) => raw.iter().zip(b).map(|(r, b)| r + b).collect(),
                None => raw.clone(),
            };
            let top = pick(&mut sel);
            let mut w: Vec<f32> = top.iter().map(|&e| raw[e]).collect();
            softmax_inplace(&mut w);
            (top, w)
        } else {
            // biased selection in probability space, un-biased gates renormalized over top-K
            let mut probs = raw.clone();
            softmax_inplace(&mut probs);
            let mut sel: Vec<f32> = match &mo.router_b {
                Some(b) => probs.iter().zip(b).map(|(p, b)| p + b).collect(),
                None => probs.clone(),
            };
            let top = pick(&mut sel);
            let mut w: Vec<f32> = top.iter().map(|&e| probs[e]).collect();
            let s = w.iter().sum::<f32>().max(1e-9);
            for v in w.iter_mut() {
                *v /= s;
            }
            (top, w)
        };
        if let Some(p) = probe.as_deref_mut() {
            p.record(Site::RouterTopK(layer), || top.iter().map(|&e| e as f32).chain(weights.iter().copied()).collect());
            p.record_ext(ExtSite::ExpertGates(layer), || {
                let mut g = vec![0f32; ne];
                for (&e, &w) in top.iter().zip(&weights) {
                    g[e] += w;
                }
                g
            });
        }

        let mut out = match &mo.shared {
            Some(s) => self.ffn(s, layer, h, w_shared, w_shared, actq, false, Site::FfnHidden(layer), lora, probe),
            None => vec![0f32; h.len()],
        };
        // accumulate in expert-index order, like the reference's per-expert dispatch
        let mut order: Vec<(usize, f32)> = top.into_iter().zip(weights).collect();
        order.sort_by_key(|&(e, _)| e);
        for (e, w) in order {
            self.stats.expert_counts[layer][e] += 1;
            let o = self.ffn(&mo.experts[e], layer, h, w_ffn, w_ffn, actq, true, Site::ExpertHidden(layer, e), None, probe);
            for (ov, v) in out.iter_mut().zip(&o) {
                *ov += v * w;
            }
        }
        out
    }
}
