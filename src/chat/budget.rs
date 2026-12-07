//! Turn-latency budget: what a chat turn costs on the N64 under each KV mode and card mode.
//!
//! A fixed list of user messages is played for N turns (replies are generated, so the
//! transcript grows as it would in play) once per combination of KV mode and card mode.
//! Per turn the report gives the prompt size, how many positions the KV session reused and
//! how many had to be computed (`fed`), the tokens generated, and from those the N64
//! estimates: time to first token = fed / `n64_tps`, reply time = generated / `n64_tps`,
//! and the INT8 KV bytes in use. The estimates assume a prefill position costs what a
//! generated token costs (it skips the classifier, so this is an upper bound) and use the
//! model's own `n64_tps` metadata; nothing here is measured on hardware.
//!
//! Counts are deterministic for a fixed seed; Mac wall-clock time is deliberately left out.

use super::session::{ConfigSpec, VariantSpec};
use super::{headless_turn, n64_kv_bytes, CardMode, ChatConfig, Conversation, KvMode, KvState};
use crate::model::Model;
use crate::sample::SampleParams;
use crate::tok::Tokenizer;
use serde::{Deserialize, Serialize};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

pub const SCHEMA: &str = "lain-eval/chat-budget/v1";

/// The conversation played when a spec gives none.
pub const DEFAULT_MESSAGES: [&str; 8] = [
    "hey lain, are you still awake?",
    "my name is Kirt and i like the hum of old monitors",
    "tell me about the wired",
    "what do you think protocol 7 really is?",
    "remember that my cat is named Mika",
    "do you remember what i told you about my cat?",
    "i trust you. what happens when everyone is connected?",
    "it is late. what are you doing right now?",
];

fn d_turns() -> usize {
    8
}
fn d_temp() -> f32 {
    0.7
}
fn d_top_p() -> f32 {
    0.9
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct BudgetSpec {
    /// User messages, cycled; empty = `DEFAULT_MESSAGES`.
    #[serde(default)]
    pub messages: Vec<String>,
    #[serde(default = "d_turns")]
    pub turns: usize,
    /// `reset`, `prefix`, `stream`; empty = all three.
    #[serde(default)]
    pub kv_modes: Vec<String>,
    /// `verbose`, `compact`, `off`; empty = all three.
    #[serde(default)]
    pub card_modes: Vec<String>,
    /// Other settings (context cap, reply cap, history, …). `kv_mode` and `card` are set
    /// per combination.
    #[serde(default)]
    pub config: ConfigSpec,
    #[serde(default)]
    pub variant: VariantSpec,
    #[serde(default = "d_temp")]
    pub temperature: f32,
    #[serde(default = "d_top_p")]
    pub top_p: f32,
    /// Turn `i` of every combination samples with `seed + i`.
    #[serde(default)]
    pub seed: u64,
    /// The model's N64 speed (tokens per second) from its metadata; without it the time
    /// estimates are left out.
    #[serde(default)]
    pub n64_tps: Option<f64>,
}

impl Default for BudgetSpec {
    fn default() -> Self {
        Self { messages: Vec::new(), turns: d_turns(), kv_modes: Vec::new(), card_modes: Vec::new(), config: ConfigSpec::default(), variant: VariantSpec::default(), temperature: d_temp(), top_p: d_top_p(), seed: 0, n64_tps: None }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BudgetTurn {
    pub index: usize,
    pub prompt_tokens: usize,
    pub reused: usize,
    pub fed: usize,
    pub generated: usize,
    pub shifts: usize,
    pub ctx_used: usize,
    pub turns_in_context: usize,
    pub turns_dropped: usize,
    pub folded: bool,
    /// The memory card was in the prompt.
    pub card_in_prompt: bool,
    /// fed / n64_tps.
    pub n64_ttft_s: Option<f64>,
    /// generated / n64_tps.
    pub n64_reply_s: Option<f64>,
    /// INT8 KV bytes at `ctx_used`.
    pub n64_kv_bytes: usize,
    /// The composer refused the turn.
    pub notice: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BudgetRow {
    pub kv_mode: String,
    pub card_mode: String,
    pub turns: Vec<BudgetTurn>,
    pub mean_prompt_tokens: f64,
    pub mean_reused: f64,
    pub mean_fed: f64,
    pub mean_generated: f64,
    /// Mean `fed` over the second half of the turns, once the transcript has grown.
    pub late_fed: f64,
    pub mean_n64_ttft_s: Option<f64>,
    pub max_n64_ttft_s: Option<f64>,
    /// Mean of time-to-first-token + reply time.
    pub mean_n64_turn_s: Option<f64>,
    pub peak_n64_kv_bytes: usize,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BudgetReport {
    pub schema: String,
    pub model_id: String,
    pub variant: VariantSpec,
    pub seq_len: usize,
    pub ctx_cap: usize,
    pub reply_budget: usize,
    pub n64_tps: Option<f64>,
    /// INT8 KV bytes with the context full.
    pub n64_kv_bytes_at_cap: usize,
    pub turns: usize,
    pub seed: u64,
    pub rows: Vec<BudgetRow>,
    pub cancelled: bool,
    /// How to read the numbers.
    pub notes: Vec<String>,
}

impl BudgetReport {
    pub fn to_json(&self) -> String {
        serde_json::to_string_pretty(self).unwrap_or_else(|_| "{}".into())
    }

    pub fn to_markdown(&self) -> String {
        let f = |x: Option<f64>| x.map(|v| format!("{v:.1}")).unwrap_or_else(|| "—".into());
        let mut s = format!(
            "# Turn-latency budget: {}\n\n{} · ctx {} (seq_len {}) · reply budget {} · {} turns · seed {} · N64 {} tok/s\n\n",
            self.model_id,
            self.variant.label(),
            self.ctx_cap,
            self.seq_len,
            self.reply_budget,
            self.turns,
            self.seed,
            self.n64_tps.map(|t| format!("{t}")).unwrap_or_else(|| "unknown".into())
        );
        s.push_str("| KV mode | Card | prompt | reused | fed | fed (late) | gen | N64 TTFT s (mean / max) | N64 turn s | KV KiB peak |\n|---|---|---:|---:|---:|---:|---:|---:|---:|---:|\n");
        for r in &self.rows {
            s.push_str(&format!(
                "| {} | {} | {:.0} | {:.0} | {:.0} | {:.0} | {:.0} | {} / {} | {} | {:.0} |\n",
                r.kv_mode,
                r.card_mode,
                r.mean_prompt_tokens,
                r.mean_reused,
                r.mean_fed,
                r.late_fed,
                r.mean_generated,
                f(r.mean_n64_ttft_s),
                f(r.max_n64_ttft_s),
                f(r.mean_n64_turn_s),
                r.peak_n64_kv_bytes as f64 / 1024.0
            ));
        }
        s.push('\n');
        for n in &self.notes {
            s.push_str(&format!("- {n}\n"));
        }
        s
    }
}

#[derive(Debug, Clone)]
pub struct BudgetProgress {
    /// Turns played so far over every combination.
    pub done: usize,
    pub total: usize,
    pub label: String,
}

/// Seconds are reported to the millisecond and averages to three decimals, so a report
/// reads the same after a JSON round trip.
fn r3(x: f64) -> f64 {
    (x * 1000.0).round() / 1000.0
}

fn mean(xs: impl Iterator<Item = f64>) -> f64 {
    let v: Vec<f64> = xs.collect();
    if v.is_empty() {
        0.0
    } else {
        r3(v.iter().sum::<f64>() / v.len() as f64)
    }
}

/// Plays the conversation under every KV mode x card mode combination.
pub fn run(model: &Arc<Model>, tok: &Tokenizer, spec: &BudgetSpec, cancel: &AtomicBool, progress: &mut dyn FnMut(BudgetProgress)) -> Result<BudgetReport, String> {
    let quant = spec.variant.quant_mode()?;
    let kv_modes: Vec<KvMode> = if spec.kv_modes.is_empty() {
        KvMode::ALL.to_vec()
    } else {
        spec.kv_modes.iter().map(|s| KvMode::parse(s).ok_or_else(|| format!("kv mode {s:?}: expected reset, prefix or stream"))).collect::<Result<_, _>>()?
    };
    let card_modes: Vec<CardMode> = if spec.card_modes.is_empty() {
        CardMode::ALL.to_vec()
    } else {
        spec.card_modes.iter().map(|s| CardMode::parse(s).ok_or_else(|| format!("card mode {s:?}: expected verbose, compact or off"))).collect::<Result<_, _>>()?
    };
    let mut base: ChatConfig = ChatConfig::for_model(&model.cfg);
    spec.config.apply(&mut base)?;
    let messages: Vec<&str> = if spec.messages.is_empty() { DEFAULT_MESSAGES.to_vec() } else { spec.messages.iter().map(|s| s.as_str()).collect() };
    let sample = SampleParams { temperature: spec.temperature, top_p: spec.top_p };
    let n64 = spec.n64_tps.filter(|t| *t > 0.0);
    let total = kv_modes.len() * card_modes.len() * spec.turns;
    let mut done = 0usize;
    let mut rows = Vec::new();
    let mut cancelled = false;
    'combos: for &kv_mode in &kv_modes {
        for &card in &card_modes {
            let mut cfg = base.clone();
            cfg.kv_mode = kv_mode;
            cfg.card = card;
            let mut conv = Conversation::new(cfg);
            let mut kv: Option<KvState> = None;
            let mut turns = Vec::with_capacity(spec.turns);
            for i in 0..spec.turns {
                if cancel.load(Ordering::Relaxed) {
                    cancelled = true;
                    break 'combos;
                }
                let msg = messages[i % messages.len()];
                let res = headless_turn(&mut conv, &mut kv, tok, model, quant, spec.variant.top_k, sample, spec.seed.wrapping_add(i as u64), msg);
                let t = conv.turns.last().ok_or("no turn")?;
                let st = &t.stats;
                turns.push(BudgetTurn {
                    index: i,
                    prompt_tokens: st.prompt_tokens,
                    reused: st.reused,
                    fed: st.fed,
                    generated: st.generated,
                    shifts: st.shifts,
                    ctx_used: st.ctx_used,
                    turns_in_context: t.turns_in_context,
                    turns_dropped: t.turns_dropped,
                    folded: t.folded.is_some(),
                    card_in_prompt: !t.card.is_empty(),
                    n64_ttft_s: n64.map(|tps| r3(st.fed as f64 / tps)),
                    n64_reply_s: n64.map(|tps| r3(st.generated as f64 / tps)),
                    n64_kv_bytes: n64_kv_bytes(&model.cfg, st.ctx_used),
                    notice: res.err(),
                });
                done += 1;
                progress(BudgetProgress { done, total, label: format!("{} / {}", kv_mode.label(), card.label()) });
            }
            let ok: Vec<&BudgetTurn> = turns.iter().filter(|t| t.notice.is_none()).collect();
            let late: Vec<&&BudgetTurn> = ok.iter().skip(ok.len() / 2).collect();
            let ttft: Vec<f64> = ok.iter().filter_map(|t| t.n64_ttft_s).collect();
            rows.push(BudgetRow {
                kv_mode: kv_mode.label().to_string(),
                card_mode: card.label().to_string(),
                mean_prompt_tokens: mean(ok.iter().map(|t| t.prompt_tokens as f64)),
                mean_reused: mean(ok.iter().map(|t| t.reused as f64)),
                mean_fed: mean(ok.iter().map(|t| t.fed as f64)),
                mean_generated: mean(ok.iter().map(|t| t.generated as f64)),
                late_fed: mean(late.iter().map(|t| t.fed as f64)),
                mean_n64_ttft_s: (!ttft.is_empty()).then(|| mean(ttft.iter().copied())),
                max_n64_ttft_s: ttft.iter().copied().fold(None, |m: Option<f64>, v| Some(m.map_or(v, |m| m.max(v)))),
                mean_n64_turn_s: n64.map(|_| mean(ok.iter().map(|t| t.n64_ttft_s.unwrap_or(0.0) + t.n64_reply_s.unwrap_or(0.0)))),
                peak_n64_kv_bytes: turns.iter().map(|t| t.n64_kv_bytes).max().unwrap_or(0),
                turns,
            });
        }
    }
    Ok(BudgetReport {
        schema: SCHEMA.to_string(),
        model_id: model.id.clone(),
        variant: spec.variant.clone(),
        seq_len: model.cfg.seq_len,
        ctx_cap: base.ctx_cap,
        reply_budget: base.reply_budget(),
        n64_tps: n64,
        n64_kv_bytes_at_cap: n64_kv_bytes(&model.cfg, base.ctx_cap),
        turns: spec.turns,
        seed: spec.seed,
        rows,
        cancelled,
        notes: vec![
            "fed = prompt positions that had to be computed this turn; reused = positions kept from the previous turn's KV session (longest common prefix).".into(),
            "N64 TTFT = fed / n64_tps and reply = generated / n64_tps: estimates from the model's metadata, counting a prefill position as a full token (an upper bound; prefill skips the classifier).".into(),
            "With the card on, each turn adds an episode to |E:, so the head of the prompt changes and reuse stays near zero; once whole turns are dropped from the front, the head changes with the card off too.".into(),
            "KV bytes: INT8 K and V plus one FP32 scale per head-position; sliding layers hold at most their window.".into(),
        ],
    })
}
