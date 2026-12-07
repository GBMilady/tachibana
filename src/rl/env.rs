//! The reward oracle as an environment: `reset(context)` gives an observation, `step(action)`
//! gives the reward breakdown. One reply per episode, so every step ends it. This is the
//! surface an external optimiser (or a harness over MCP) drives turn by turn.

use super::reward::{self, ReplyFacts, Reward};
use super::{rollout_seed, Context, JudgeScore, Lane, Policy, RlSpec};
use crate::tok::{self, Tokenizer};
use serde::{Deserialize, Serialize};
use std::sync::Arc;

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Observation {
    pub key: String,
    /// The dialogue up to and including `<|lain|>`: what the policy must continue.
    pub prompt: String,
    pub prompt_tokens: usize,
    /// The `[U:…]` memory card in the system turn, when there is one.
    pub card: Option<String>,
    /// The last user message.
    pub user: Option<String>,
    pub max_new_tokens: usize,
    /// The context carries memory-tag or recall expectations, so those components apply.
    pub has_expectations: bool,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum Action {
    /// A reply written by the caller (tags included, no stop token).
    Reply { text: String },
    /// Let the environment's policy model sample the reply.
    Sample {
        #[serde(default)]
        seed: Option<u64>,
    },
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct StepResult {
    pub reply: String,
    pub visible: String,
    pub reward: Reward,
    /// Always true: an episode is one reply.
    pub done: bool,
    pub stop: String,
    pub tokens: usize,
    /// Mean log-probability of the reply under the environment's policy, when it has one.
    pub policy_avg_logprob: Option<f64>,
    pub judges: Vec<JudgeScore>,
    pub seed: Option<u64>,
}

pub struct RlEnv {
    tok: Arc<Tokenizer>,
    spec: RlSpec,
    policy: Vec<Policy>,
    judges: Vec<Policy>,
    lane: Lane,
    ctx: Option<Context>,
    prompt_ids: Vec<u32>,
    done: bool,
    episode: u64,
}

fn between<'a>(s: &'a str, open: &str, close: &str) -> Option<&'a str> {
    let a = s.rfind(open)? + open.len();
    let b = s[a..].find(close)? + a;
    Some(&s[a..b])
}

impl RlEnv {
    /// `policy` samples for `Action::Sample` and supplies the policy log-probability;
    /// `judges` score every reply. Either may be absent.
    pub fn new(tok: Arc<Tokenizer>, spec: RlSpec, policy: Option<Policy>, judges: Vec<Policy>) -> Result<Self, String> {
        let policy: Vec<Policy> = policy.into_iter().collect();
        let lane = Lane::new(&policy, &judges)?;
        Ok(Self { tok, spec, policy, judges, lane, ctx: None, prompt_ids: Vec::new(), done: true, episode: 0 })
    }

    pub fn reset(&mut self, ctx: Context) -> Observation {
        let ctx = if self.spec.tags_from_reference { ctx.with_reference_expectations() } else { ctx };
        self.prompt_ids = self.tok.encode(&ctx.prompt, true, false);
        self.done = false;
        self.episode += 1;
        let card = ctx.prompt.find("[U:").and_then(|a| ctx.prompt[a..].find(']').map(|b| ctx.prompt[a..a + b + 1].to_string()));
        let obs = Observation {
            key: ctx.key.clone(),
            prompt: ctx.prompt.clone(),
            prompt_tokens: self.prompt_ids.len(),
            card,
            user: between(&ctx.prompt, "<|user|>", "<|end|>").map(str::to_string),
            max_new_tokens: self.spec.max_new_tokens,
            has_expectations: ctx.expect_no_mem || !ctx.expect_tags.is_empty() || !ctx.recall_any.is_empty(),
        };
        self.ctx = Some(ctx);
        obs
    }

    pub fn step(&mut self, action: Action) -> Result<StepResult, String> {
        let ctx = self.ctx.clone().ok_or("reset the environment with a context first")?;
        if self.done {
            return Err("the episode is over: reset before stepping again".into());
        }
        let out = match action {
            Action::Sample { seed } => {
                if self.policy.is_empty() {
                    return Err("this environment has no policy model to sample from".into());
                }
                let seed = seed.unwrap_or_else(|| rollout_seed(self.spec.seed, &ctx.key, &self.policy[0].label, self.episode as usize));
                let c = self.lane.sample(&self.policy, &self.judges, &self.tok, &ctx, &self.prompt_ids, &self.spec, 0, 0, seed);
                StepResult { reply: c.reply, visible: c.visible, reward: c.reward, done: true, stop: c.stop, tokens: c.ids.len(), policy_avg_logprob: Some(c.policy_avg_logprob), judges: c.judges, seed: Some(seed) }
            }
            Action::Reply { text } => {
                let ids = self.tok.encode(&text, false, false);
                // score the reply as a finished turn: its tokens and the closing <|end|>
                let mut targets = ids.clone();
                targets.push(tok::END);
                let judges = if self.judges.is_empty() { Vec::new() } else { self.lane.judge(&self.judges, &self.prompt_ids, &targets) };
                let judge_avg = (!judges.is_empty()).then(|| judges.iter().map(|j| j.avg_logprob).sum::<f64>() / judges.len() as f64);
                let policy_avg = (!self.policy.is_empty()).then(|| {
                    let (sum, n) = self.lane.policy_score(&self.policy, 0, &self.prompt_ids, &targets);
                    reward::q9(sum / n.max(1) as f64)
                });
                let facts = ReplyFacts { ids: Some(&ids), hit_cap: false, judge_avg_logprob: judge_avg, policy_avg_logprob: policy_avg };
                let (reward, a) = reward::score(&ctx, &text, &facts, &self.spec.reward);
                StepResult { reply: text, visible: a.cartridge.visible, reward, done: true, stop: "<|end|>".into(), tokens: ids.len(), policy_avg_logprob: policy_avg, judges, seed: None }
            }
        };
        self.done = true;
        Ok(out)
    }
}
