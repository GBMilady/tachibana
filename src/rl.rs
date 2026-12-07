//! Rollouts and rewards: the on-policy half of preference training, as a measurement.
//!
//! For every context (a dialogue cut at its last `<|lain|>`), any number of policy models
//! each sample N candidate replies. Every candidate gets a reward with named components
//! (`reward`), optionally including its likelihood under judge models. From that come ranked
//! candidates, per-policy statistics with bootstrap intervals, pairwise win rates, and
//! preference pairs in the JSONL shape `train_lain.py --stage simpo` reads.
//!
//! What the training side defines, and what is this tool's design, is spelled out with file
//! and line in `docs/rl.md`. In short: the pair format, the cut at `<|lain|>`, the sampling
//! defaults (64 tokens, temperature 0.85, top-p 0.92) and the SimPO score come from the
//! training code; the reward function, choosing "chosen" among the policy's own samples, and
//! the rejected / weighted files are designed here. The training side reads both of those
//! files: `generate_dataset.py --mode rewrite --rejected-jsonl` and
//! `train_lain.py --record-weights`.

pub mod env;
pub mod reward;

use crate::chat::gates;
use crate::chat::session::VariantSpec;
use crate::chat::{Conversation, Stop};
use crate::eval::stats::{bootstrap_ratio, ratio, BootstrapSpec};
use crate::model::{Model, Session};
use crate::sample::{Rng, SampleParams, Sampler};
use crate::tok::{self, Tokenizer};
use reward::{q9, Reward, ReplyFacts, RewardSpec, GRADED};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::Instant;

pub const SCHEMA: &str = "lain-eval/rl/v1";

// ---- contexts -------------------------------------------------------------------------------

/// One situation a policy replies to.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Context {
    /// Stable identity: seeds and resume key off it.
    pub key: String,
    /// The rendered dialogue up to and including the last `<|lain|>`.
    pub prompt: String,
    /// Tags the reply should emit, as tag text (`<mem:like:n64=likes N64>`). Compared as
    /// the memory writes the cartridge would perform.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub expect_tags: Vec<String>,
    /// Small talk: the reply should write nothing to memory.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub expect_no_mem: bool,
    /// Grounded recall: the visible reply should contain one of these (a fact in the card).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub recall_any: Vec<String>,
    /// The dataset's own Lain reply for this context, when the record had one.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reference: Option<String>,
}

fn strings(v: &serde_json::Value, key: &str) -> Vec<String> {
    v.get(key).and_then(|a| a.as_array()).map(|a| a.iter().filter_map(|s| s.as_str().map(str::to_string)).collect()).unwrap_or_default()
}

impl Context {
    /// A `text` / `messages` JSONL record, rendered and cut as `eval_lain.py` and
    /// `generate_dataset.py --mode simpo` do. Optional record fields: `id`, `expect_tags`,
    /// `expect_no_mem`, `recall_any`. `Ok(None)` when the record has no Lain turn.
    pub fn from_record(line: &str, line_no: usize) -> Result<Option<Context>, String> {
        let Some(prompt) = gates::prompt_of_record(line)? else { return Ok(None) };
        let v: serde_json::Value = serde_json::from_str(line).map_err(|e| format!("not JSON: {e}"))?;
        let key = match v.get("id") {
            Some(serde_json::Value::String(s)) if !s.is_empty() => s.clone(),
            Some(serde_json::Value::Number(n)) => n.to_string(),
            _ => format!("line:{line_no}"),
        };
        // the dataset's own reply: what follows the cut
        let reference = if let Some(t) = v.get("text").and_then(|t| t.as_str()) {
            let rest = &t[prompt.len().min(t.len())..];
            let rest = rest.split("<|end|>").next().unwrap_or("");
            (!rest.trim().is_empty()).then(|| rest.to_string())
        } else {
            v.get("messages").and_then(|m| m.as_array()).and_then(|m| m.last()).and_then(|m| {
                let role = m.get("role").and_then(|r| r.as_str()).unwrap_or("").to_lowercase();
                let content = m.get("content").and_then(|c| c.as_str()).unwrap_or("");
                (matches!(role.as_str(), "lain" | "assistant") && !content.trim().is_empty()).then(|| content.to_string())
            })
        };
        Ok(Some(Context {
            key,
            prompt,
            expect_tags: strings(&v, "expect_tags"),
            expect_no_mem: v.get("expect_no_mem").and_then(|b| b.as_bool()).unwrap_or(false),
            recall_any: strings(&v, "recall_any"),
            reference,
        }))
    }

    /// Every usable record of a JSONL file, and the number skipped (no Lain turn, bad JSON).
    pub fn load_jsonl(path: &Path) -> Result<(Vec<Context>, usize), String> {
        let raw = std::fs::read_to_string(path).map_err(|e| format!("reading {}: {e}", path.display()))?;
        let (mut out, mut skipped) = (Vec::new(), 0);
        for (i, line) in raw.lines().enumerate() {
            if line.trim().is_empty() {
                continue;
            }
            match Context::from_record(line.trim(), i + 1) {
                Ok(Some(c)) => out.push(c),
                Ok(None) | Err(_) => skipped += 1,
            }
        }
        Ok((out, skipped))
    }

    /// The context a live conversation would hand the model for `user`: card, history and
    /// template as `chat::Conversation` composes them. The conversation is left unchanged.
    pub fn from_conversation(conv: &mut Conversation, tok: &Tokenizer, user: &str, key: &str) -> Result<Context, String> {
        let prep = conv.begin_user_turn(tok, user);
        let out = prep.map(|p| {
            let text = tok.decode(&p.tokens);
            text.strip_prefix("<|bos|>").map(str::to_string).unwrap_or(text)
        });
        conv.finish_turn(Stop::Cancelled);
        conv.undo();
        Ok(Context { key: key.to_string(), prompt: out?, ..Default::default() })
    }

    /// With no explicit expectation, take the reference reply's memory writes as the
    /// expectation: none of them means "write nothing".
    fn with_reference_expectations(&self) -> Context {
        let mut c = self.clone();
        if c.expect_tags.is_empty() && !c.expect_no_mem {
            if let Some(r) = &c.reference {
                if reward::memory_writes(r).is_empty() {
                    c.expect_no_mem = true;
                } else {
                    c.expect_tags = vec![r.clone()];
                }
            }
        }
        c
    }
}

// ---- models -------------------------------------------------------------------------------

/// A model in one variant, as a policy (it samples) or a judge (it scores).
#[derive(Clone)]
pub struct Policy {
    pub label: String,
    pub model: Arc<Model>,
    pub variant: VariantSpec,
}

impl Policy {
    pub fn new(model: Arc<Model>, variant: VariantSpec) -> Self {
        Self { label: format!("{}@{}", model.id, variant.label()), model, variant }
    }

    fn session(&self) -> Result<Session, String> {
        let mut s = Session::new(self.model.clone(), self.variant.quant_mode()?);
        if let Some(k) = self.variant.top_k {
            s.set_top_k(k);
        }
        Ok(s)
    }
}

// ---- spec -------------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PairStrategy {
    /// One pair per pool: the highest reward against the lowest.
    BestVsWorst,
    /// The highest reward against each lower candidate.
    BestVsEach,
    /// Every ordered pair with a positive margin.
    AllOrdered,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct PairSpec {
    pub strategy: PairStrategy,
    /// A pair needs `reward(chosen) - reward(rejected)` above this. Equal rewards never pair.
    pub min_margin: f64,
    /// Most pairs kept per pool, largest margins first (0 = no limit).
    pub max_per_context: usize,
    /// Pool the candidates of every policy for a context; otherwise pair within a policy.
    pub across_policies: bool,
    /// The chosen side must be valid for the dataset validator: nothing malformed is taught.
    pub require_valid_chosen: bool,
}

impl Default for PairSpec {
    fn default() -> Self {
        Self { strategy: PairStrategy::BestVsWorst, min_margin: 0.0, max_per_context: 1, across_policies: true, require_valid_chosen: true }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct RlSpec {
    /// Candidates per context per policy.
    pub samples: usize,
    pub max_new_tokens: usize,
    /// 0 is greedy (then every sample of a policy is the same).
    pub temperature: f32,
    pub top_p: f32,
    pub seed: u64,
    /// Worker threads; 0 picks the machine's parallelism. Results do not depend on it.
    pub workers: usize,
    pub reward: RewardSpec,
    /// Use the dataset's own reply as the memory-tag expectation when a record gives none.
    pub tags_from_reference: bool,
    pub pairs: PairSpec,
    /// Where shards, pairs and the manifest go. `None` keeps everything in memory.
    pub out_dir: Option<PathBuf>,
    /// Contexts per shard file.
    pub shard_contexts: usize,
    /// Reuse the complete shards already in `out_dir` when they belong to the same run.
    pub resume: bool,
    pub bootstrap: BootstrapSpec,
    /// Keep per-token ids / logprob / entropy on every candidate.
    pub per_token: bool,
    /// Return the ranked candidates in the report (they are always in the shards).
    pub keep_results: bool,
    /// Candidates below this total go to the rejected file; `None` = any failed component.
    pub rejected_below: Option<f64>,
    /// Also write reward-weighted SFT examples. `train_lain.py --record-weights` reads the
    /// weight (see `docs/rl.md`); without that flag the SFT loader reads `text` only.
    pub emit_weighted: bool,
    /// Weight = exp((reward - best reward in the context) / this).
    pub weight_temperature: f64,
}

impl Default for RlSpec {
    fn default() -> Self {
        Self {
            samples: 4,
            max_new_tokens: 64,
            temperature: 0.85,
            top_p: 0.92,
            seed: 0,
            workers: 0,
            reward: RewardSpec::default(),
            tags_from_reference: true,
            pairs: PairSpec::default(),
            out_dir: None,
            shard_contexts: 64,
            resume: true,
            bootstrap: BootstrapSpec::default(),
            per_token: false,
            keep_results: true,
            rejected_below: None,
            emit_weighted: false,
            weight_temperature: 1.0,
        }
    }
}

// ---- results ------------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TokenOut {
    pub id: u32,
    pub logprob: f32,
    pub entropy: f32,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct JudgeScore {
    pub judge: String,
    /// Mean log-likelihood per target token (the reply plus its stop token), nats.
    pub avg_logprob: f64,
    pub tokens: usize,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Candidate {
    pub policy: String,
    pub sample: usize,
    pub seed: u64,
    /// The reply as emitted, tags included, without the stop token.
    pub reply: String,
    /// What the N64 would show.
    pub visible: String,
    /// Generated token IDs (stop token excluded).
    pub ids: Vec<u32>,
    /// The stop token's ID when the reply ended on one.
    pub stop_id: Option<u32>,
    /// `<|end|>`, `<|eos|>`, `max_tokens` or `context_full`.
    pub stop: String,
    /// Prompt tokens dropped from the front to fit the model's context.
    pub prompt_dropped: usize,
    /// Sum of the policy's log-probabilities over the reply and its stop token (T=1).
    pub policy_logprob: f64,
    pub policy_avg_logprob: f64,
    pub mean_entropy: f64,
    pub judges: Vec<JudgeScore>,
    pub reward: Reward,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub per_token: Option<Vec<TokenOut>>,
}

/// One context with its candidates, best first.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ContextResult {
    pub key: String,
    pub prompt: String,
    pub candidates: Vec<Candidate>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Stat {
    pub mean: f64,
    pub ci95: [f64; 2],
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PolicyStats {
    pub policy: String,
    pub contexts: usize,
    pub candidates: usize,
    /// Mean reward over all candidates, interval by bootstrap over contexts.
    pub reward: Stat,
    /// Mean over contexts of the best candidate's reward.
    pub best_of_n: Stat,
    /// Mean of every component over the candidates it applies to.
    pub components: BTreeMap<String, f64>,
    pub mean_policy_logprob: f64,
    pub mean_entropy: f64,
    pub mean_tokens: f64,
}

/// `wins[i][j]`: contexts where policy `i`'s mean reward beat policy `j`'s; a tie counts
/// half for each, so `wins[i][j] + wins[j][i] == contests[i][j]`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct WinMatrix {
    pub policies: Vec<String>,
    pub wins: Vec<Vec<f64>>,
    pub contests: Vec<Vec<usize>>,
}

/// A preference pair. Serialized with the three keys `load_simpo_pairs` reads (`prompt`,
/// `chosen`, `rejected`, both replies ending in `<|end|>`) plus bookkeeping it ignores.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Pair {
    pub prompt: String,
    pub chosen: String,
    pub rejected: String,
    pub margin: f64,
    pub context_key: String,
    pub chosen_policy: String,
    pub rejected_policy: String,
    pub chosen_reward: Reward,
    pub rejected_reward: Reward,
}

/// A flawed student reply with its critique: the inputs of
/// `build_simpo_rewrite_prompt(context, rejected_reply, critique)`, read from
/// `rejected.jsonl` by `generate_dataset.py --mode rewrite --rejected-jsonl`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Rejected {
    pub prompt: String,
    pub rejected: String,
    pub critique: Vec<String>,
    pub reward: f64,
    pub context_key: String,
    pub policy: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Artifacts {
    pub dir: PathBuf,
    pub shards: Vec<String>,
    pub pairs: String,
    pub rejected: String,
    pub weighted: Option<String>,
    pub report: String,
    pub manifest: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RlReport {
    pub schema: String,
    pub tool: String,
    pub generated_utc: String,
    pub spec: RlSpec,
    pub policies: Vec<String>,
    pub judges: Vec<String>,
    pub contexts: usize,
    /// Contexts taken from shards of an earlier run.
    pub resumed_contexts: usize,
    pub candidates: usize,
    pub stats: Vec<PolicyStats>,
    pub win_matrix: WinMatrix,
    pub pairs: usize,
    pub rejected: usize,
    pub cancelled: bool,
    pub seconds: f64,
    pub artifacts: Option<Artifacts>,
    /// Empty unless `keep_results`.
    pub results: Vec<ContextResult>,
}

impl RlReport {
    pub fn to_json(&self) -> String {
        serde_json::to_string_pretty(self).unwrap_or_else(|_| "{}".into())
    }
}

#[derive(Debug, Clone)]
pub struct RlProgress {
    pub done: usize,
    pub total: usize,
}

// ---- seeds --------------------------------------------------------------------------------

/// The seed of one rollout: a function of the run seed, the context key, the policy and the
/// sample index only, so scheduling and worker count cannot change a result.
pub fn rollout_seed(run_seed: u64, key: &str, policy: &str, sample: usize) -> u64 {
    let mut h: u64 = 0xcbf29ce484222325;
    let mut eat = |b: &[u8]| {
        for &x in b {
            h ^= x as u64;
            h = h.wrapping_mul(0x100000001b3);
        }
        h ^= 0xff;
        h = h.wrapping_mul(0x100000001b3);
    };
    eat(&run_seed.to_le_bytes());
    eat(key.as_bytes());
    eat(policy.as_bytes());
    eat(&(sample as u64).to_le_bytes());
    // splitmix64 finish
    let mut z = h.wrapping_add(0x9E3779B97F4A7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D049BB133111EB);
    z ^ (z >> 31)
}

// ---- stepping -----------------------------------------------------------------------------

/// The most recent prompt tokens that leave `reserve` positions free.
pub fn fit_prompt(ids: &[u32], cap: usize, reserve: usize) -> &[u32] {
    let keep = cap.saturating_sub(reserve).max(1);
    if ids.len() > keep {
        &ids[ids.len() - keep..]
    } else {
        ids
    }
}

/// Puts the session at "prompt fed, logits predict the first reply token". A session that
/// still holds the same prompt is rewound instead of re-primed.
fn prime(s: &mut Session, held: &mut Vec<u32>, fed: &[u32]) {
    let p = fed.len();
    if held.as_slice() == fed && s.pos() >= p && p > 0 {
        s.truncate(p - 1);
        s.step(fed[p - 1]);
    } else {
        s.reset();
        s.feed(fed);
        *held = fed.to_vec();
    }
}

/// Teacher-forced log-likelihood of `targets` after a primed prompt: `(sum, tokens scored)`.
/// Stops early when the context fills.
fn force(s: &mut Session, sampler: &mut Sampler, targets: &[u32]) -> (f64, usize) {
    let (mut sum, mut n) = (0f64, 0usize);
    for (i, &t) in targets.iter().enumerate() {
        sum -= sampler.nll(s.logits(), t);
        n += 1;
        if i + 1 < targets.len() {
            if s.remaining() == 0 {
                break;
            }
            s.step(t);
        }
    }
    (sum, n)
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Scored {
    pub sum_logprob: f64,
    pub tokens: usize,
    pub avg_logprob: f64,
    /// `-avg_logprob`: cross-entropy in nats per token.
    pub ce: f64,
}

/// Teacher-forced score of `targets` given `prompt_ids` under one model variant.
pub fn teacher_forced(p: &Policy, prompt_ids: &[u32], targets: &[u32]) -> Result<Scored, String> {
    if prompt_ids.is_empty() || targets.is_empty() {
        return Err("teacher_forced needs a prompt and at least one target".into());
    }
    let mut s = p.session()?;
    let mut held = Vec::new();
    prime(&mut s, &mut held, prompt_ids);
    let (sum, n) = force(&mut s, &mut Sampler::default(), targets);
    let avg = sum / n.max(1) as f64;
    Ok(Scored { sum_logprob: sum, tokens: n, avg_logprob: avg, ce: -avg })
}

/// `seq_avg_logprob` of `train_lain.py` for one side of a SimPO pair: the mean
/// log-probability of the reply tokens (the trailing `<|end|>` and `<|eos|>` included) given
/// the prompt, on `encode(prompt, bos) + encode(reply, eos)` cut to `seq_len + 1`.
pub fn simpo_avg_logprob(p: &Policy, tok: &Tokenizer, prompt: &str, reply_with_end: &str) -> Result<f64, String> {
    let p_ids = tok.encode(prompt, true, false);
    let mut seq = p_ids.clone();
    seq.extend(tok.encode(reply_with_end, false, true));
    seq.truncate(p.model.cfg.seq_len + 1);
    let p_len = p_ids.len().min(seq.len().saturating_sub(1));
    if p_len < 1 || seq.len() <= p_len + 1 {
        return Err("pair too short after truncation (load_simpo_pairs would drop it)".into());
    }
    Ok(teacher_forced(p, &seq[..p_len], &seq[p_len..])?.avg_logprob)
}

/// The SimPO margin `beta * (chosen - rejected) - gamma`; the loss is `-logsigmoid` of it.
pub fn simpo_margin(beta: f64, gamma: f64, chosen_lp: f64, rejected_lp: f64) -> f64 {
    beta * (chosen_lp - rejected_lp) - gamma
}

/// One worker's sessions: one per policy and per judge, each remembering the prompt it holds.
pub(crate) struct Lane {
    pol: Vec<(Session, Vec<u32>)>,
    jud: Vec<(Session, Vec<u32>)>,
    sampler: Sampler,
}

impl Lane {
    pub(crate) fn new(policies: &[Policy], judges: &[Policy]) -> Result<Self, String> {
        let mk = |ps: &[Policy]| ps.iter().map(|p| p.session().map(|s| (s, Vec::new()))).collect::<Result<Vec<_>, String>>();
        Ok(Self { pol: mk(policies)?, jud: mk(judges)?, sampler: Sampler::default() })
    }

    /// Scores `targets` after `prompt_ids` under every judge.
    pub(crate) fn judge(&mut self, judges: &[Policy], prompt_ids: &[u32], targets: &[u32]) -> Vec<JudgeScore> {
        let mut out = Vec::with_capacity(judges.len());
        for (j, p) in judges.iter().enumerate() {
            let (s, held) = &mut self.jud[j];
            let fed = fit_prompt(prompt_ids, p.model.capacity(), targets.len() + 1);
            prime(s, held, fed);
            let (sum, n) = force(s, &mut self.sampler, targets);
            out.push(JudgeScore { judge: p.label.clone(), avg_logprob: q9(sum / n.max(1) as f64), tokens: n });
        }
        out
    }

    /// Scores `targets` after `prompt_ids` under policy `i` (for a reply the policy did not
    /// sample itself).
    pub(crate) fn policy_score(&mut self, policies: &[Policy], i: usize, prompt_ids: &[u32], targets: &[u32]) -> (f64, usize) {
        let (s, held) = &mut self.pol[i];
        let fed = fit_prompt(prompt_ids, policies[i].model.capacity(), targets.len() + 1);
        prime(s, held, fed);
        force(s, &mut self.sampler, targets)
    }

    /// Samples one reply from policy `i` and scores it.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn sample(&mut self, policies: &[Policy], judges: &[Policy], tok: &Tokenizer, ctx: &Context, prompt_ids: &[u32], spec: &RlSpec, i: usize, sample: usize, seed: u64) -> Candidate {
        let p = &policies[i];
        let fed = fit_prompt(prompt_ids, p.model.capacity(), spec.max_new_tokens.max(1));
        let dropped = prompt_ids.len() - fed.len();
        let (ids, stop_id, stop, lp_sum, ent_sum, per_token) = {
            let (s, held) = &mut self.pol[i];
            prime(s, held, fed);
            let mut rng = Rng::new(seed);
            let params = SampleParams { temperature: spec.temperature, top_p: spec.top_p };
            let (mut ids, mut toks) = (Vec::with_capacity(spec.max_new_tokens), Vec::new());
            let (mut lp, mut ent) = (0f64, 0f64);
            let mut stop_id = None;
            let mut stop = "max_tokens";
            while ids.len() < spec.max_new_tokens {
                let id = self.sampler.sample(s.logits(), params, &mut rng);
                let st = self.sampler.stat(s.logits(), id);
                lp += st.logprob as f64;
                ent += st.entropy as f64;
                if spec.per_token {
                    toks.push(TokenOut { id, logprob: st.logprob, entropy: st.entropy });
                }
                if id == tok::EOS || id == tok::END {
                    stop_id = Some(id);
                    stop = if id == tok::END { "<|end|>" } else { "<|eos|>" };
                    break;
                }
                ids.push(id);
                if s.remaining() == 0 {
                    stop = "context_full";
                    break;
                }
                s.step(id);
            }
            (ids, stop_id, stop, lp, ent, toks)
        };
        let scored = ids.len() + stop_id.is_some() as usize;
        let mut targets = ids.clone();
        targets.extend(stop_id);
        let judges_out = if judges.is_empty() || targets.is_empty() { Vec::new() } else { self.judge(judges, prompt_ids, &targets) };
        let judge_avg = (!judges_out.is_empty()).then(|| judges_out.iter().map(|j| j.avg_logprob).sum::<f64>() / judges_out.len() as f64);
        let policy_avg = q9(lp_sum / scored.max(1) as f64);
        let reply = tok.decode(&ids);
        let facts = ReplyFacts { ids: Some(&ids), hit_cap: stop_id.is_none(), judge_avg_logprob: judge_avg, policy_avg_logprob: Some(policy_avg) };
        let (reward, assessment) = reward::score(ctx, &reply, &facts, &spec.reward);
        Candidate {
            policy: p.label.clone(),
            sample,
            seed,
            visible: assessment.cartridge.visible,
            reply,
            stop_id,
            stop: stop.to_string(),
            prompt_dropped: dropped,
            policy_logprob: q9(lp_sum),
            policy_avg_logprob: policy_avg,
            mean_entropy: q9(ent_sum / scored.max(1) as f64),
            judges: judges_out,
            reward,
            per_token: spec.per_token.then_some(per_token),
            ids,
        }
    }
}

/// Best first; equal rewards keep policy order, then sample order.
fn rank(cands: &mut [Candidate], policies: &[Policy]) {
    let order = |c: &Candidate| policies.iter().position(|p| p.label == c.policy).unwrap_or(usize::MAX);
    cands.sort_by(|a, b| b.reward.total.total_cmp(&a.reward.total).then(order(a).cmp(&order(b))).then(a.sample.cmp(&b.sample)));
}

fn rollout_context(lane: &mut Lane, policies: &[Policy], judges: &[Policy], tok: &Tokenizer, ctx: &Context, spec: &RlSpec, stop: &dyn Fn() -> bool) -> Option<ContextResult> {
    let scored_ctx = if spec.tags_from_reference { ctx.with_reference_expectations() } else { ctx.clone() };
    let prompt_ids = tok.encode(&ctx.prompt, true, false);
    let mut cands = Vec::with_capacity(policies.len() * spec.samples);
    for (i, p) in policies.iter().enumerate() {
        for n in 0..spec.samples {
            if stop() {
                return None;
            }
            let seed = rollout_seed(spec.seed, &ctx.key, &p.label, n);
            cands.push(lane.sample(policies, judges, tok, &scored_ctx, &prompt_ids, spec, i, n, seed));
        }
    }
    rank(&mut cands, policies);
    Some(ContextResult { key: ctx.key.clone(), prompt: ctx.prompt.clone(), candidates: cands })
}

// ---- aggregation ---------------------------------------------------------------------------

/// Per-policy reward statistics. Intervals resample contexts.
pub fn policy_stats(policies: &[String], results: &[ContextResult], boot: &BootstrapSpec) -> Vec<PolicyStats> {
    policies
        .iter()
        .map(|label| {
            let (mut all, mut best) = (Vec::new(), Vec::new());
            let mut comp: BTreeMap<String, (f64, f64)> = BTreeMap::new();
            let (mut lp, mut ent, mut toks, mut n) = (0f64, 0f64, 0f64, 0usize);
            for r in results {
                let mine: Vec<&Candidate> = r.candidates.iter().filter(|c| &c.policy == label).collect();
                if mine.is_empty() {
                    continue;
                }
                all.push((mine.iter().map(|c| c.reward.total).sum::<f64>(), mine.len() as f64));
                best.push((mine.iter().map(|c| c.reward.total).fold(f64::NEG_INFINITY, f64::max), 1.0));
                for c in &mine {
                    for (k, v) in &c.reward.components {
                        let e = comp.entry(k.clone()).or_insert((0.0, 0.0));
                        e.0 += v;
                        e.1 += 1.0;
                    }
                    lp += c.policy_avg_logprob;
                    ent += c.mean_entropy;
                    toks += c.ids.len() as f64;
                    n += 1;
                }
            }
            let d = n.max(1) as f64;
            PolicyStats {
                policy: label.clone(),
                contexts: all.len(),
                candidates: n,
                reward: Stat { mean: ratio(&all), ci95: bootstrap_ratio(&all, boot) },
                best_of_n: Stat { mean: ratio(&best), ci95: bootstrap_ratio(&best, boot) },
                components: comp.into_iter().map(|(k, (s, c))| (k, s / c)).collect(),
                mean_policy_logprob: lp / d,
                mean_entropy: ent / d,
                mean_tokens: toks / d,
            }
        })
        .collect()
}

/// Pairwise wins on mean reward per context, over the contexts both policies answered.
pub fn win_matrix(policies: &[String], results: &[ContextResult]) -> WinMatrix {
    let n = policies.len();
    let mut wins = vec![vec![0f64; n]; n];
    let mut contests = vec![vec![0usize; n]; n];
    for r in results {
        let means: Vec<Option<f64>> = policies
            .iter()
            .map(|label| {
                let v: Vec<f64> = r.candidates.iter().filter(|c| &c.policy == label).map(|c| c.reward.total).collect();
                (!v.is_empty()).then(|| v.iter().sum::<f64>() / v.len() as f64)
            })
            .collect();
        for i in 0..n {
            for j in 0..n {
                if i == j {
                    continue;
                }
                if let (Some(a), Some(b)) = (means[i], means[j]) {
                    contests[i][j] += 1;
                    wins[i][j] += if a > b { 1.0 } else if a == b { 0.5 } else { 0.0 };
                }
            }
        }
    }
    WinMatrix { policies: policies.to_vec(), wins, contests }
}

/// Preference pairs from ranked candidates. The chosen side always has the strictly higher
/// reward; equal rewards and identical texts never pair.
pub fn build_pairs(results: &[ContextResult], spec: &PairSpec) -> Vec<Pair> {
    let mut out = Vec::new();
    for r in results {
        let pools: Vec<Vec<&Candidate>> = if spec.across_policies {
            vec![r.candidates.iter().collect()]
        } else {
            let mut labels: Vec<&str> = Vec::new();
            for c in &r.candidates {
                if !labels.contains(&c.policy.as_str()) {
                    labels.push(&c.policy);
                }
            }
            labels.iter().map(|l| r.candidates.iter().filter(|c| c.policy == *l).collect()).collect()
        };
        for pool in pools {
            // candidates are already ranked best first; pairs are (margin, chosen, rejected) by pool index
            let ok_chosen = |c: &Candidate| !spec.require_valid_chosen || c.reward.components.get("protocol").map(|v| *v >= 1.0).unwrap_or(true);
            let pairable = |ci: usize, ri: usize| -> Option<f64> {
                let (c, rj) = (pool[ci], pool[ri]);
                let margin = c.reward.total - rj.reward.total;
                (margin > 0.0 && margin > spec.min_margin && c.reply != rj.reply && ok_chosen(c) && !c.reply.trim().is_empty() && !rj.reply.trim().is_empty()).then_some(margin)
            };
            let mut found: Vec<(f64, usize, usize)> = Vec::new();
            match spec.strategy {
                PairStrategy::BestVsWorst => {
                    if let Some(bi) = pool.iter().position(|c| ok_chosen(c)) {
                        let wi = pool.len() - 1;
                        if let Some(m) = pairable(bi, wi) {
                            found.push((m, bi, wi));
                        }
                    }
                }
                PairStrategy::BestVsEach => {
                    if let Some(bi) = pool.iter().position(|c| ok_chosen(c)) {
                        for ri in bi + 1..pool.len() {
                            if let Some(m) = pairable(bi, ri) {
                                found.push((m, bi, ri));
                            }
                        }
                    }
                }
                PairStrategy::AllOrdered => {
                    for ci in 0..pool.len() {
                        for ri in ci + 1..pool.len() {
                            if let Some(m) = pairable(ci, ri) {
                                found.push((m, ci, ri));
                            }
                        }
                    }
                }
            }
            found.sort_by(|a, b| b.0.total_cmp(&a.0));
            if spec.max_per_context > 0 {
                found.truncate(spec.max_per_context);
            }
            for (margin, ci, ri) in found {
                let (c, rj) = (pool[ci], pool[ri]);
                out.push(Pair {
                    prompt: r.prompt.clone(),
                    chosen: format!("{}<|end|>", c.reply),
                    rejected: format!("{}<|end|>", rj.reply),
                    margin: q9(margin),
                    context_key: r.key.clone(),
                    chosen_policy: c.policy.clone(),
                    rejected_policy: rj.policy.clone(),
                    chosen_reward: c.reward.clone(),
                    rejected_reward: rj.reward.clone(),
                });
            }
        }
    }
    out
}

/// Flawed replies with their critique, for a teacher to rewrite.
pub fn build_rejected(results: &[ContextResult], below: Option<f64>) -> Vec<Rejected> {
    let mut out = Vec::new();
    for r in results {
        for c in &r.candidates {
            let flawed = match below {
                Some(t) => c.reward.total < t,
                None => !c.reward.failed.is_empty(),
            };
            if flawed {
                out.push(Rejected {
                    prompt: r.prompt.clone(),
                    rejected: if c.reply.trim().is_empty() { "uh...".into() } else { c.reply.clone() },
                    critique: c.reward.critique.clone(),
                    reward: c.reward.total,
                    context_key: r.key.clone(),
                    policy: c.policy.clone(),
                });
            }
        }
    }
    out
}

// ---- files --------------------------------------------------------------------------------

fn write_atomic(path: &Path, body: &str) -> Result<(), String> {
    let tmp = path.with_extension(format!("{}.tmp", path.extension().and_then(|e| e.to_str()).unwrap_or("out")));
    std::fs::write(&tmp, body).map_err(|e| format!("writing {}: {e}", tmp.display()))?;
    std::fs::rename(&tmp, path).map_err(|e| format!("renaming to {}: {e}", path.display()))
}

fn jsonl<T: Serialize>(items: &[T]) -> String {
    let mut s = String::new();
    for it in items {
        s.push_str(&serde_json::to_string(it).unwrap_or_else(|_| "{}".into()));
        s.push('\n');
    }
    s
}

fn shard_name(k: usize) -> String {
    format!("rollouts-{k:05}.jsonl")
}

#[derive(Serialize, Deserialize)]
struct Manifest {
    schema: String,
    tool: String,
    generated_utc: String,
    /// Identifies the run: everything that determines a rollout. Shards are reused only
    /// when it matches.
    fingerprint: String,
    complete: bool,
    spec: RlSpec,
    policies: Vec<ManifestModel>,
    judges: Vec<ManifestModel>,
    contexts: usize,
    shards: Vec<String>,
    files: BTreeMap<String, String>,
}

#[derive(Serialize, Deserialize)]
struct ManifestModel {
    label: String,
    model_id: String,
    variant: VariantSpec,
    params: u64,
}

fn manifest_model(p: &Policy) -> ManifestModel {
    ManifestModel { label: p.label.clone(), model_id: p.model.id.clone(), variant: p.variant.clone(), params: p.model.n_params }
}

fn fingerprint(policies: &[Policy], judges: &[Policy], contexts: &[Context], spec: &RlSpec) -> String {
    let mut h: u64 = 0xcbf29ce484222325;
    let mut eat = |s: &str| {
        for &b in s.as_bytes() {
            h ^= b as u64;
            h = h.wrapping_mul(0x100000001b3);
        }
        h ^= 0xff;
        h = h.wrapping_mul(0x100000001b3);
    };
    eat(&format!("{} {} {} {} {} {} {} {}", spec.samples, spec.max_new_tokens, spec.temperature, spec.top_p, spec.seed, spec.shard_contexts, spec.per_token, spec.tags_from_reference));
    eat(&serde_json::to_string(&spec.reward).unwrap_or_default());
    for p in policies {
        eat(&format!("P {} {}", p.label, p.model.n_params));
    }
    for j in judges {
        eat(&format!("J {} {}", j.label, j.model.n_params));
    }
    for c in contexts {
        eat(&serde_json::to_string(c).unwrap_or_default());
    }
    format!("{h:016x}")
}

// ---- the run ------------------------------------------------------------------------------

/// Samples, scores and aggregates. With `out_dir` set, each shard of contexts is written as
/// soon as it is complete (write-then-rename), so a cancelled run leaves only whole shards
/// and the next run with `resume` picks them up; the pair, rejected and report files are
/// written at the end of a complete run and are identical to those of an uninterrupted one.
pub fn run(policies: &[Policy], judges: &[Policy], tok: &Tokenizer, contexts: &[Context], spec: &RlSpec, cancel: &AtomicBool, progress: &mut dyn FnMut(RlProgress)) -> Result<RlReport, String> {
    if policies.is_empty() {
        return Err("no policy model".into());
    }
    if spec.samples == 0 || spec.max_new_tokens == 0 {
        return Err("samples and max_new_tokens must be at least 1".into());
    }
    {
        let mut seen = std::collections::HashSet::new();
        for p in policies {
            if !seen.insert(p.label.as_str()) {
                return Err(format!("policy {} is listed twice", p.label));
            }
        }
        let mut keys = std::collections::HashSet::new();
        for c in contexts {
            if !keys.insert(c.key.as_str()) {
                return Err(format!("context key {:?} is not unique", c.key));
            }
        }
    }
    let t0 = Instant::now();
    let total = contexts.len();
    let per_shard = spec.shard_contexts.max(1);
    let n_shards = total.div_ceil(per_shard);
    let fp = fingerprint(policies, judges, contexts, spec);
    let mut slots: Vec<Option<ContextResult>> = vec![None; total];
    let mut resumed = 0usize;

    if let Some(dir) = &spec.out_dir {
        std::fs::create_dir_all(dir).map_err(|e| format!("creating {}: {e}", dir.display()))?;
        let same_run = std::fs::read_to_string(dir.join("manifest.json")).ok().and_then(|s| serde_json::from_str::<Manifest>(&s).ok()).map(|m| m.fingerprint == fp).unwrap_or(false);
        for k in 0..n_shards {
            let path = dir.join(shard_name(k));
            if !path.is_file() {
                continue;
            }
            if !(spec.resume && same_run) {
                // another run's shard: it will be replaced when this one completes the shard
                let _ = std::fs::remove_file(&path);
                continue;
            }
            let raw = std::fs::read_to_string(&path).map_err(|e| format!("reading {}: {e}", path.display()))?;
            let rows: Vec<ContextResult> = raw.lines().filter(|l| !l.trim().is_empty()).map(serde_json::from_str).collect::<Result<_, _>>().map_err(|e| format!("{}: {e}", path.display()))?;
            let range = k * per_shard..((k + 1) * per_shard).min(total);
            if rows.len() == range.len() && rows.iter().zip(&contexts[range.clone()]).all(|(r, c)| r.key == c.key) {
                for (i, r) in range.zip(rows) {
                    slots[i] = Some(r);
                    resumed += 1;
                }
            } else {
                let _ = std::fs::remove_file(&path);
            }
        }
        // mark the directory as this run's before any new shard lands
        let m = Manifest {
            schema: SCHEMA.into(),
            tool: format!("lain-eval-tui {}", env!("CARGO_PKG_VERSION")),
            generated_utc: crate::eval::utc_now().0,
            fingerprint: fp.clone(),
            complete: false,
            spec: spec.clone(),
            policies: policies.iter().map(manifest_model).collect(),
            judges: judges.iter().map(manifest_model).collect(),
            contexts: total,
            shards: Vec::new(),
            files: BTreeMap::new(),
        };
        write_atomic(&dir.join("manifest.json"), &serde_json::to_string_pretty(&m).unwrap_or_default())?;
    }

    let pending: Vec<usize> = (0..total).filter(|&i| slots[i].is_none()).collect();
    let mut done = total - pending.len();
    progress(RlProgress { done, total });
    let workers = if spec.workers == 0 { std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1) } else { spec.workers }.clamp(1, pending.len().max(1));
    let next = AtomicUsize::new(0);
    // an internal failure stops the workers without touching the caller's cancel flag
    let abort = AtomicBool::new(false);
    let mut failure: Option<String> = None;
    let write_shard = |slots: &[Option<ContextResult>], k: usize| -> Result<(), String> {
        let Some(dir) = &spec.out_dir else { return Ok(()) };
        let range = k * per_shard..((k + 1) * per_shard).min(total);
        if slots[range.clone()].iter().all(|s| s.is_some()) {
            let rows: Vec<&ContextResult> = slots[range].iter().map(|s| s.as_ref().unwrap()).collect();
            write_atomic(&dir.join(shard_name(k)), &jsonl(&rows))?;
        }
        Ok(())
    };

    std::thread::scope(|scope| {
        let (tx, rx) = std::sync::mpsc::channel::<Result<(usize, ContextResult), String>>();
        for _ in 0..workers {
            let tx = tx.clone();
            let (pending, next, abort) = (&pending, &next, &abort);
            scope.spawn(move || {
                let stop = || cancel.load(Ordering::Relaxed) || abort.load(Ordering::Relaxed);
                let mut lane = match Lane::new(policies, judges) {
                    Ok(l) => l,
                    Err(e) => {
                        let _ = tx.send(Err(e));
                        return;
                    }
                };
                loop {
                    let n = next.fetch_add(1, Ordering::Relaxed);
                    if n >= pending.len() || stop() {
                        return;
                    }
                    let i = pending[n];
                    match rollout_context(&mut lane, policies, judges, tok, &contexts[i], spec, &stop) {
                        Some(r) => {
                            if tx.send(Ok((i, r))).is_err() {
                                return;
                            }
                        }
                        None => return,
                    }
                }
            });
        }
        drop(tx);
        for msg in rx {
            match msg {
                Ok((i, r)) => {
                    slots[i] = Some(r);
                    done += 1;
                    if let Err(e) = write_shard(&slots, i / per_shard) {
                        failure.get_or_insert(e);
                        abort.store(true, Ordering::Relaxed);
                    }
                    progress(RlProgress { done, total });
                }
                Err(e) => {
                    failure.get_or_insert(e);
                    abort.store(true, Ordering::Relaxed);
                }
            }
        }
    });
    if let Some(e) = failure {
        return Err(e);
    }

    let complete = slots.iter().all(|s| s.is_some());
    let results: Vec<ContextResult> = slots.into_iter().flatten().collect();
    let labels: Vec<String> = policies.iter().map(|p| p.label.clone()).collect();
    let pairs = build_pairs(&results, &spec.pairs);
    let rejected = build_rejected(&results, spec.rejected_below);
    let mut report = RlReport {
        schema: SCHEMA.into(),
        tool: format!("lain-eval-tui {}", env!("CARGO_PKG_VERSION")),
        generated_utc: crate::eval::utc_now().0,
        spec: spec.clone(),
        policies: labels.clone(),
        judges: judges.iter().map(|j| j.label.clone()).collect(),
        contexts: results.len(),
        resumed_contexts: resumed,
        candidates: results.iter().map(|r| r.candidates.len()).sum(),
        stats: policy_stats(&labels, &results, &spec.bootstrap),
        win_matrix: win_matrix(&labels, &results),
        pairs: pairs.len(),
        rejected: rejected.len(),
        cancelled: !complete,
        seconds: 0.0,
        artifacts: None,
        results: Vec::new(),
    };

    if let (Some(dir), true) = (&spec.out_dir, complete) {
        write_atomic(&dir.join("pairs.simpo.jsonl"), &jsonl(&pairs))?;
        write_atomic(&dir.join("rejected.jsonl"), &jsonl(&rejected))?;
        let weighted = if spec.emit_weighted {
            let t = if spec.weight_temperature > 0.0 { spec.weight_temperature } else { 1.0 };
            let mut rows = Vec::new();
            for r in &results {
                let best = r.candidates.first().map(|c| c.reward.total).unwrap_or(0.0);
                for c in r.candidates.iter().filter(|c| !c.reply.trim().is_empty()) {
                    rows.push(serde_json::json!({
                        "text": format!("{}{}<|end|>", r.prompt, c.reply),
                        "weight": q9(((c.reward.total - best) / t).exp()),
                        "reward": c.reward.total,
                        "context_key": r.key,
                        "policy": c.policy,
                    }));
                }
            }
            write_atomic(&dir.join("weighted.sft.jsonl"), &jsonl(&rows))?;
            Some("weighted.sft.jsonl".to_string())
        } else {
            None
        };
        let shards: Vec<String> = (0..n_shards).map(shard_name).collect();
        report.seconds = t0.elapsed().as_secs_f64();
        report.artifacts = Some(Artifacts {
            dir: dir.clone(),
            shards: shards.clone(),
            pairs: "pairs.simpo.jsonl".into(),
            rejected: "rejected.jsonl".into(),
            weighted: weighted.clone(),
            report: "report.json".into(),
            manifest: "manifest.json".into(),
        });
        write_atomic(&dir.join("report.json"), &report.to_json())?;
        let mut files = BTreeMap::new();
        files.insert("pairs".to_string(), "pairs.simpo.jsonl".to_string());
        files.insert("rejected".to_string(), "rejected.jsonl".to_string());
        files.insert("report".to_string(), "report.json".to_string());
        if let Some(w) = weighted {
            files.insert("weighted".to_string(), w);
        }
        let m = Manifest {
            schema: SCHEMA.into(),
            tool: report.tool.clone(),
            generated_utc: report.generated_utc.clone(),
            fingerprint: fp,
            complete: true,
            spec: spec.clone(),
            policies: policies.iter().map(manifest_model).collect(),
            judges: judges.iter().map(manifest_model).collect(),
            contexts: total,
            shards,
            files,
        };
        write_atomic(&dir.join("manifest.json"), &serde_json::to_string_pretty(&m).unwrap_or_default())?;
    }
    report.seconds = t0.elapsed().as_secs_f64();
    if spec.keep_results {
        report.results = results;
    }
    Ok(report)
}

/// Graded component names, for callers building tables.
pub fn graded_components() -> &'static [&'static str] {
    &GRADED
}
