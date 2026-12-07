//! The RL rollout / reward tool: reward components on hand-written replies (no model), and
//! rollouts, judges, pairs, win rates, resume and the environment against real models from
//! the models root (`$LAIN_MODELS_ROOT`, else the crate's `library/`; skipped when it is absent,
//! with a `SKIP(models-root)` line, or failed under `TACHIBANA_REQUIRE_ROOT=1`).
//! Files are written only under the system temp directory.

mod common;

use tachibana::chat::session::VariantSpec;
use tachibana::chat::{ChatConfig, Conversation};
use tachibana::model::{Model, QuantMode, Session};
use tachibana::registry::resolve_root;
use tachibana::rl::env::{Action, RlEnv};
use tachibana::rl::reward::{self, ReplyFacts, RewardSpec, GRADED};
use tachibana::rl::{self, Candidate, Context, ContextResult, PairSpec, PairStrategy, Policy, RlSpec};
use tachibana::sample::Sampler;
use tachibana::tok::Tokenizer;
use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

const GOOD: &str = "<mood:smile>I can hear the hum of your console from here, and it is kind of nice to listen to tonight.<mem:like:n64=likes N64>";

fn ctx_expecting() -> Context {
    Context { key: "k".into(), prompt: "<|sys|>[U:Kirt|B:friend(a+32,t+20,p+10,w40)]<|end|>\n<|user|>i like the n64<|end|>\n<|lain|>".into(), expect_tags: vec!["<mem:like:n64=likes N64>".into()], ..Default::default() }
}

/// The graded components a reply scores below 1 on.
fn lost(ctx: &Context, reply: &str, spec: &RewardSpec) -> BTreeSet<String> {
    let (r, _) = reward::score(ctx, reply, &ReplyFacts::default(), spec);
    let by_value: BTreeSet<String> = GRADED.iter().filter(|n| r.components.get(**n).map(|v| *v < 1.0).unwrap_or(false)).map(|n| n.to_string()).collect();
    assert_eq!(by_value, r.failed.iter().cloned().collect::<BTreeSet<_>>(), "failed list matches the component values");
    assert_eq!(r.failed.is_empty(), r.critique.is_empty(), "a critique line exists exactly when something failed: {:?}", r.critique);
    by_value
}

fn set(names: &[&str]) -> BTreeSet<String> {
    names.iter().map(|s| s.to_string()).collect()
}

#[test]
fn reward_components_on_hand_written_replies() {
    let spec = RewardSpec::default();
    let ctx = ctx_expecting();
    // a well-formed reply scores every applicable component, and the total is their weight sum
    let (r, a) = reward::score(&ctx, GOOD, &ReplyFacts::default(), &spec);
    assert!(a.tag_errors.is_empty() && a.mood_first, "{:?}", a.tag_errors);
    assert!(r.failed.is_empty(), "{:?} {:?}", r.failed, r.critique);
    let names: Vec<&str> = r.components.keys().map(|s| s.as_str()).collect();
    assert_eq!(names, ["cartridge", "finished", "length", "memory_tags", "mood_first", "no_loop", "no_role_tokens", "no_slop", "protocol"]);
    let w = &spec.weights;
    let full = w.protocol + w.mood_first + w.cartridge + w.no_slop + w.no_loop + w.length + w.no_role_tokens + w.finished + w.memory_tags;
    assert!((r.total - full).abs() < 1e-12, "{} vs {full}", r.total);
    assert!(!r.components.contains_key("recall") && !r.components.contains_key("judge"), "components without a basis are absent");

    // each defect costs exactly the components it should
    let body = "I can hear the hum of your console from here, and it is kind of nice to listen to tonight.";
    let mem = "<mem:like:n64=likes N64>";
    // an unclosed tag is a validator error, and the N64 would print it
    assert_eq!(lost(&ctx, &format!("<mood:smile>{body}{mem} <mood:blush"), &spec), set(&["protocol", "cartridge"]));
    // an unknown tag likewise
    assert_eq!(lost(&ctx, &format!("<mood:smile>{body}<foo:bar>{mem}"), &spec), set(&["protocol", "cartridge"]));
    // the validator rejects an out-of-range delta that the C parser clamps and consumes
    assert_eq!(lost(&ctx, &format!("<mood:smile>{body}{mem}<rel:aff=+500>"), &spec), set(&["protocol"]));
    // <tool:> is valid for the validator; chat_memory.c prints it (tool simulation off)
    let no_tools = RewardSpec { sim_tools: false, ..RewardSpec::default() };
    assert_eq!(lost(&ctx, &format!("<mood:smile>{body}{mem}<tool:outfit=cyberia>"), &no_tools), set(&["cartridge"]));
    assert_eq!(lost(&ctx, &format!("<mood:smile>{body}{mem}<tool:outfit=cyberia>"), &spec), set(&[]));
    // slop
    assert_eq!(lost(&ctx, &format!("<mood:smile>{body} It's important to remember the hum.{mem}"), &spec), set(&["no_slop"]));
    // a repetition loop, still inside the length band
    assert_eq!(lost(&ctx, &format!("<mood:smile>the wired is here the wired is here the wired is here the wired is here{mem}"), &spec), set(&["no_loop"]));
    // wrong length, both ways
    assert_eq!(lost(&ctx, &format!("<mood:smile>hi there.{mem}"), &spec), set(&["length"]));
    let long = "word ".repeat(70);
    assert_eq!(lost(&ctx, &format!("<mood:smile>{long}{mem}"), &spec), set(&["length", "no_loop"]));
    // a wrong memory tag, a missing one, an extra one
    assert_eq!(lost(&ctx, &format!("<mood:smile>{body}<mem:like:ps1=likes the PS1>"), &spec), set(&["memory_tags"]));
    assert_eq!(lost(&ctx, &format!("<mood:smile>{body}"), &spec), set(&["memory_tags"]));
    assert_eq!(lost(&ctx, &format!("<mood:smile>{body}{mem}<mem:fact:extra=something else>"), &spec), set(&["memory_tags"]));
    // no mood first
    assert_eq!(lost(&ctx, &format!("{body}{mem}"), &spec), set(&["mood_first"]));
    // another turn opened inside the reply: a role token, which the validator also rejects
    assert_eq!(lost(&ctx, &format!("<mood:smile>{body}{mem}<|user|>"), &spec), set(&["no_role_tokens", "protocol"]));
    // ran to the cap
    let (r, _) = reward::score(&ctx, GOOD, &ReplyFacts { hit_cap: true, ..Default::default() }, &spec);
    assert_eq!(r.failed, ["finished"]);

    // graded memory agreement: same key, other value is half credit
    let (r, _) = reward::score(&ctx, &format!("<mood:smile>{body}<mem:like:n64=loves the N64 a lot>"), &ReplyFacts::default(), &spec);
    assert_eq!(r.components["memory_tags"], 0.5);
    // small talk: any memory write is spam
    let quiet = Context { expect_tags: Vec::new(), expect_no_mem: true, ..ctx.clone() };
    assert_eq!(lost(&quiet, &format!("<mood:smile>{body}"), &spec), set(&[]));
    assert_eq!(lost(&quiet, GOOD, &spec), set(&["memory_tags"]));
    // grounded recall
    let recall = Context { expect_tags: Vec::new(), recall_any: vec!["Mika".into()], ..ctx.clone() };
    assert_eq!(lost(&recall, "<mood:smile>Her name is mika, and she sleeps on the warm side of your monitor every night.", &spec), set(&[]));
    assert_eq!(lost(&recall, "<mood:smile>I am not sure I ever heard what your cat is called, to be honest with you.", &spec), set(&["recall"]));
    // likelihood terms: judge, policy and their difference, weighted into the total
    let facts = ReplyFacts { judge_avg_logprob: Some(-2.0), policy_avg_logprob: Some(-3.0), ..Default::default() };
    let (r, _) = reward::score(&ctx, GOOD, &facts, &spec);
    assert_eq!((r.components["judge"], r.components["policy"], r.components["advantage"]), (-2.0, -3.0, 1.0));
    assert!((r.total - (full + w.judge * -2.0)).abs() < 1e-12);
}

#[test]
fn contexts_load_from_records() {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/rl/contexts.jsonl");
    let (ctxs, skipped) = Context::load_jsonl(&path).unwrap();
    assert_eq!((ctxs.len(), skipped), (6, 1), "the record without a Lain turn is skipped");
    let c = &ctxs[1];
    assert_eq!(c.key, "extract-1");
    assert!(c.prompt.starts_with("<|sys|>[U:Kirt|B:acquaint(") && c.prompt.ends_with("<|user|>i really like the N64, it was my first console<|end|>\n<|lain|>"));
    assert_eq!(c.expect_tags, ["<mem:like:console=likes the N64>"]);
    assert!(c.reference.as_deref().unwrap().starts_with("<mood:smile>Your first one"));
    // the cut is at the LAST <|lain|>: earlier Lain turns stay in the prompt
    assert!(ctxs[4].prompt.contains("<|lain|><mood:look_down>") && ctxs[4].prompt.ends_with("<|user|>prove it<|end|>\n<|lain|>"));
    // a text record: no id, so the key is the line; the reference stops at <|end|>
    assert_eq!(ctxs[5].key, "line:6");
    assert!(ctxs[5].reference.as_deref().unwrap().ends_with("listen from this side."));
    assert_eq!(ctxs[5].recall_any, ["synthwave"]);
    // seeds depend on run seed, key, policy and sample, nothing else
    let s = rl::rollout_seed(7, "extract-1", "m@n64", 0);
    assert_eq!(s, rl::rollout_seed(7, "extract-1", "m@n64", 0));
    for other in [rl::rollout_seed(8, "extract-1", "m@n64", 0), rl::rollout_seed(7, "extract-2", "m@n64", 0), rl::rollout_seed(7, "extract-1", "m@fp32", 0), rl::rollout_seed(7, "extract-1", "m@n64", 1)] {
        assert_ne!(s, other);
    }
}

fn cand(policy: &str, sample: usize, total: f64, reply: &str, valid: bool) -> Candidate {
    let mut components = BTreeMap::new();
    components.insert("protocol".to_string(), if valid { 1.0 } else { 0.0 });
    Candidate {
        policy: policy.into(),
        sample,
        seed: 0,
        reply: reply.into(),
        visible: reply.into(),
        ids: vec![1],
        stop_id: Some(5),
        stop: "<|end|>".into(),
        prompt_dropped: 0,
        policy_logprob: -1.0,
        policy_avg_logprob: -1.0,
        mean_entropy: 1.0,
        judges: Vec::new(),
        reward: reward::Reward { total, components, failed: Vec::new(), critique: Vec::new() },
        per_token: None,
    }
}

#[test]
fn preference_pairs_and_win_rates_on_constructed_results() {
    // ranked best first, as `run` leaves them
    let results = vec![
        ContextResult { key: "a".into(), prompt: "P<|lain|>".into(), candidates: vec![cand("x", 0, 5.0, "best", true), cand("y", 0, 5.0, "tied with best", true), cand("x", 1, 3.0, "mid", true), cand("y", 1, 1.0, "worst", true)] },
        // every reward equal: no pair at all
        ContextResult { key: "b".into(), prompt: "Q<|lain|>".into(), candidates: vec![cand("x", 0, 2.0, "one", true), cand("y", 0, 2.0, "two", true)] },
        // the top candidate is malformed: the best valid one is chosen instead
        ContextResult { key: "c".into(), prompt: "R<|lain|>".into(), candidates: vec![cand("x", 0, 9.0, "<mood:bad", false), cand("y", 0, 4.0, "valid", true), cand("x", 1, 1.0, "low", true)] },
        // identical texts never pair, whatever the rewards
        ContextResult { key: "d".into(), prompt: "S<|lain|>".into(), candidates: vec![cand("x", 0, 3.0, "same", true), cand("y", 0, 1.0, "same", true)] },
    ];
    let check = |pairs: &[rl::Pair]| {
        for p in pairs {
            assert!(p.chosen_reward.total > p.rejected_reward.total, "chosen must have the strictly higher reward");
            assert!((p.margin - (p.chosen_reward.total - p.rejected_reward.total)).abs() < 1e-9 && p.margin > 0.0);
            assert!(p.chosen.ends_with("<|end|>") && p.rejected.ends_with("<|end|>") && p.prompt.ends_with("<|lain|>"));
            assert_ne!(p.chosen, p.rejected);
        }
    };
    let one = rl::build_pairs(&results, &PairSpec::default());
    check(&one);
    let got: Vec<(&str, &str, &str)> = one.iter().map(|p| (p.context_key.as_str(), p.chosen.as_str(), p.rejected.as_str())).collect();
    assert_eq!(got, [("a", "best<|end|>", "worst<|end|>"), ("c", "valid<|end|>", "low<|end|>")]);

    let all = rl::build_pairs(&results, &PairSpec { strategy: PairStrategy::AllOrdered, max_per_context: 0, ..PairSpec::default() });
    check(&all);
    // context a: 4 candidates, 6 ordered pairs, minus the tie between the two 5.0s
    assert_eq!(all.iter().filter(|p| p.context_key == "a").count(), 5);
    assert!(all.iter().all(|p| p.context_key != "b" && p.context_key != "d"), "ties and identical texts are excluded");
    assert!(all.iter().all(|p| p.chosen != "<mood:bad<|end|>"), "a malformed reply is never the chosen side");
    // margins: a minimum, and the largest first when capped
    let wide = rl::build_pairs(&results, &PairSpec { strategy: PairStrategy::AllOrdered, max_per_context: 0, min_margin: 2.5, ..PairSpec::default() });
    assert!(wide.iter().all(|p| p.margin > 2.5) && wide.len() < all.len());
    let each = rl::build_pairs(&results, &PairSpec { strategy: PairStrategy::BestVsEach, max_per_context: 2, ..PairSpec::default() });
    let a: Vec<f64> = each.iter().filter(|p| p.context_key == "a").map(|p| p.margin).collect();
    assert_eq!(a, [4.0, 2.0]);
    // within one policy only
    let within = rl::build_pairs(&results, &PairSpec { across_policies: false, ..PairSpec::default() });
    check(&within);
    assert!(within.iter().all(|p| p.chosen_policy == p.rejected_policy));

    // win rates on mean reward per context
    let labels = vec!["x".to_string(), "y".to_string()];
    let m = rl::win_matrix(&labels, &results);
    // a: x mean 4.0 vs y 3.0 -> x; b: tie; c: x 5.0 vs y 4.0 -> x; d: x 3 vs y 1 -> x
    assert_eq!(m.wins, [[0.0, 3.5], [0.5, 0.0]]);
    assert_eq!(m.contests, [[0, 4], [4, 0]]);
    let stats = rl::policy_stats(&labels, &results, &Default::default());
    assert_eq!(stats[0].candidates, 6);
    assert!((stats[0].reward.mean - (5.0 + 3.0 + 2.0 + 9.0 + 1.0 + 3.0) / 6.0).abs() < 1e-12);
    assert!((stats[0].best_of_n.mean - (5.0 + 2.0 + 9.0 + 3.0) / 4.0).abs() < 1e-12);
    assert!(stats[0].reward.ci95[0] <= stats[0].reward.mean && stats[0].reward.mean <= stats[0].reward.ci95[1]);
    // rejected replies: by default anything with a failed component, or below a threshold
    let below = rl::build_rejected(&results, Some(2.5));
    assert_eq!(below.len(), 5);
    assert!(below.iter().all(|r| r.reward < 2.5));
}

// ---- with real models -----------------------------------------------------------------------

struct Env {
    tok: Arc<Tokenizer>,
    a: Policy,
    b: Policy,
    contexts: Vec<Context>,
}

/// The real tokenizer and two policies, or `None` after the skip line that names what the
/// models root lacks (`tests/common/mod.rs`).
fn env() -> Option<Env> {
    let root = common::or_skip_root(resolve_root(None).map_err(|e| format!("no models root: {e:#}")))?;
    let tok_path = root.join("tokenizers/lain16k.tok");
    if !tok_path.is_file() {
        common::skip_root(format!("no tokenizer at {}", tok_path.display()));
        return None;
    }
    let tok = Arc::new(Tokenizer::load(&tok_path).unwrap());
    let models_dir = root.join("models");
    let mut dirs: Vec<PathBuf> = common::or_skip_root(std::fs::read_dir(&models_dir).map_err(|e| format!("no models directory at {}: {e}", models_dir.display())))?.flatten().map(|e| e.path()).filter(|p| p.join("model.safetensors").is_file()).collect();
    dirs.sort();
    let first = Arc::new(Model::load(common::or_skip_root(dirs.first().ok_or_else(|| format!("no model under {}", models_dir.display())))?).unwrap());
    let n64 = VariantSpec::default();
    // two different policies: two models when there are two, else one model in two precisions
    let b = match dirs.get(1) {
        Some(d) => Policy::new(Arc::new(Model::load(d).unwrap()), n64.clone()),
        None => Policy::new(first.clone(), VariantSpec { quant: "fp32".into(), top_k: None }),
    };
    let (contexts, _) = Context::load_jsonl(&Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/rl/contexts.jsonl")).unwrap();
    Some(Env { tok, a: Policy::new(first, n64), b, contexts })
}

fn spec() -> RlSpec {
    RlSpec { samples: 3, max_new_tokens: 20, seed: 7, shard_contexts: 2, ..RlSpec::default() }
}

fn run(e: &Env, s: &RlSpec) -> rl::RlReport {
    rl::run(&[e.a.clone(), e.b.clone()], &[e.b.clone()], &e.tok, &e.contexts, s, &AtomicBool::new(false), &mut |_| {}).unwrap()
}

#[test]
fn rollouts_do_not_depend_on_the_worker_count() {
    let Some(e) = env() else { return };
    let one = run(&e, &RlSpec { workers: 1, ..spec() });
    let four = run(&e, &RlSpec { workers: 4, ..spec() });
    assert_eq!(one.results, four.results, "same candidates, rewards and order for 1 and 4 workers");
    assert_eq!(one.stats, four.stats);
    assert_eq!(one.win_matrix, four.win_matrix);
    assert_eq!((one.contexts, one.candidates), (6, 6 * 2 * 3));
    assert!(!one.cancelled);
    for r in &one.results {
        // ranked best first, every candidate scored by the judge and by its own policy
        assert!(r.candidates.windows(2).all(|w| w[0].reward.total >= w[1].reward.total));
        for c in &r.candidates {
            assert_eq!(c.judges.len(), 1);
            assert!(c.reward.components.contains_key("judge") && c.reward.components.contains_key("policy") && c.reward.components.contains_key("advantage"));
            assert!(c.policy_avg_logprob <= 0.0 && c.ids.len() <= 20);
            assert_eq!(c.seed, rl::rollout_seed(7, &r.key, &c.policy, c.sample));
        }
    }
    // samples of one policy differ (temperature 0.85), and a different run seed changes them
    let c0 = &one.results[0].candidates;
    let texts: BTreeSet<&str> = c0.iter().filter(|c| c.policy == e.a.label).map(|c| c.reply.as_str()).collect();
    assert!(texts.len() > 1, "three samples of one policy should not all be identical");
    let other = run(&e, &RlSpec { workers: 4, seed: 8, ..spec() });
    assert_ne!(one.results, other.results);

    // the win matrix accounts for every contest
    let m = &one.win_matrix;
    assert_eq!(m.policies, [e.a.label.clone(), e.b.label.clone()]);
    assert_eq!(m.contests[0][1], 6);
    assert!((m.wins[0][1] + m.wins[1][0] - m.contests[0][1] as f64).abs() < 1e-12);
    assert_eq!((m.wins[0][0], m.wins[1][1]), (0.0, 0.0));
    // per-policy statistics with intervals
    for s in &one.stats {
        assert_eq!((s.contexts, s.candidates), (6, 18));
        assert!(s.reward.ci95[0] <= s.reward.mean && s.reward.mean <= s.reward.ci95[1]);
        assert!(s.best_of_n.mean >= s.reward.mean);
        assert!(s.components.contains_key("protocol") && s.components.contains_key("memory_tags") && s.components.contains_key("recall"));
    }
    // real pairs obey the same rules
    let pairs = rl::build_pairs(&one.results, &PairSpec { strategy: PairStrategy::AllOrdered, max_per_context: 0, require_valid_chosen: false, ..PairSpec::default() });
    assert!(!pairs.is_empty());
    for p in &pairs {
        assert!(p.chosen_reward.total > p.rejected_reward.total && p.margin > 0.0);
    }
    println!("{} | {}", serde_json::to_string(&one.stats[0]).unwrap(), serde_json::to_string(&one.win_matrix).unwrap());
}

/// The judge term is plain teacher-forced likelihood: stepping the judge over prompt + reply
/// the way the eval suite scores text gives the same number.
#[test]
fn judge_score_is_teacher_forced_cross_entropy() {
    let Some(e) = env() else { return };
    let rep = run(&e, &RlSpec { workers: 2, ..spec() });
    let mut checked = 0;
    for r in rep.results.iter().take(3) {
        let prompt_ids = e.tok.encode(&r.prompt, true, false);
        for c in r.candidates.iter().take(2) {
            let mut targets = c.ids.clone();
            targets.extend(c.stop_id);
            if targets.is_empty() {
                continue;
            }
            let fed = rl::fit_prompt(&prompt_ids, e.b.model.capacity(), targets.len() + 1);
            // eval style: one sequence, NLL of token t+1 after stepping token t
            let seq: Vec<u32> = fed.iter().chain(&targets).copied().collect();
            let mut s = Session::new(e.b.model.clone(), QuantMode::N64);
            let mut sampler = Sampler::default();
            let (mut nll, mut n) = (0f64, 0usize);
            for t in 0..seq.len() - 1 {
                let logits = s.step(seq[t]);
                if t + 1 >= fed.len() {
                    nll += sampler.nll(logits, seq[t + 1]);
                    n += 1;
                }
            }
            let ce = nll / n as f64;
            assert_eq!(n, c.judges[0].tokens);
            // stored numbers are rounded to 9 decimals
            assert!((c.judges[0].avg_logprob + ce).abs() < 1e-9, "judge avg logprob {} vs CE {ce}", c.judges[0].avg_logprob);
            let tf = rl::teacher_forced(&e.b, fed, &targets).unwrap();
            assert!((tf.ce - ce).abs() < 1e-9 && tf.tokens == n);
            // and the policy's own log-probability is the same quantity under the policy
            if c.policy == e.a.label && c.prompt_dropped == 0 {
                let own = rl::teacher_forced(&e.a, &prompt_ids, &targets).unwrap();
                assert!((own.avg_logprob - c.policy_avg_logprob).abs() < 1e-5, "{} vs {}", own.avg_logprob, c.policy_avg_logprob);
            }
            checked += 1;
        }
    }
    assert!(checked >= 4);
    // the SimPO score of train_lain.py on a pair, and its margin
    let chosen = e.contexts[1].reference.clone().unwrap() + "<|end|>";
    let c_lp = rl::simpo_avg_logprob(&e.a, &e.tok, &e.contexts[1].prompt, &chosen).unwrap();
    let r_lp = rl::simpo_avg_logprob(&e.a, &e.tok, &e.contexts[1].prompt, "uh...<|end|>").unwrap();
    assert!(c_lp < 0.0 && r_lp < 0.0);
    assert!((rl::simpo_margin(2.0, 0.5, c_lp, r_lp) - (2.0 * (c_lp - r_lp) - 0.5)).abs() < 1e-12);
}

fn tmp(name: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("lain-eval-rl-{}-{name}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    d
}

#[test]
fn resume_equals_an_uninterrupted_run() {
    let Some(e) = env() else { return };
    let (dir_a, dir_b) = (tmp("full"), tmp("resumed"));
    let full = run(&e, &RlSpec { workers: 3, out_dir: Some(dir_a.clone()), emit_weighted: true, ..spec() });
    let art = full.artifacts.clone().expect("artifacts");
    assert_eq!(art.shards, ["rollouts-00000.jsonl", "rollouts-00001.jsonl", "rollouts-00002.jsonl"]);

    // interrupted: cancel once two contexts are in, single worker so shard 0 is whole
    let s = RlSpec { workers: 1, out_dir: Some(dir_b.clone()), emit_weighted: true, ..spec() };
    let cancel = AtomicBool::new(false);
    let part = rl::run(&[e.a.clone(), e.b.clone()], &[e.b.clone()], &e.tok, &e.contexts, &s, &cancel, &mut |p| {
        if p.done >= 2 {
            cancel.store(true, Ordering::Relaxed);
        }
    })
    .unwrap();
    assert!(part.cancelled && part.artifacts.is_none() && part.contexts < 6);
    assert!(dir_b.join("rollouts-00000.jsonl").is_file() && !dir_b.join("pairs.simpo.jsonl").exists(), "only whole shards, no final files");
    assert!(std::fs::read_dir(&dir_b).unwrap().flatten().all(|f| !f.file_name().to_string_lossy().ends_with(".tmp")));

    let resumed = rl::run(&[e.a.clone(), e.b.clone()], &[e.b.clone()], &e.tok, &e.contexts, &RlSpec { workers: 4, ..s.clone() }, &AtomicBool::new(false), &mut |_| {}).unwrap();
    assert!(!resumed.cancelled && resumed.resumed_contexts >= 2, "resumed {}", resumed.resumed_contexts);
    for f in ["rollouts-00000.jsonl", "rollouts-00001.jsonl", "rollouts-00002.jsonl", "pairs.simpo.jsonl", "rejected.jsonl", "weighted.sft.jsonl"] {
        let (x, y) = (std::fs::read(dir_a.join(f)).unwrap(), std::fs::read(dir_b.join(f)).unwrap());
        assert!(x == y, "{f} differs between the uninterrupted and the resumed run");
    }
    assert_eq!(full.results, resumed.results);

    // the pair file is what load_simpo_pairs reads: prompt / chosen / rejected, replies closed
    let pairs = std::fs::read_to_string(dir_a.join("pairs.simpo.jsonl")).unwrap();
    assert_eq!(pairs.lines().count(), full.pairs);
    for line in pairs.lines() {
        let v: serde_json::Value = serde_json::from_str(line).unwrap();
        let (p, c, r) = (v["prompt"].as_str().unwrap(), v["chosen"].as_str().unwrap(), v["rejected"].as_str().unwrap());
        assert!(p.ends_with("<|lain|>") && c.ends_with("<|end|>") && r.ends_with("<|end|>") && c != r);
        assert!(v["margin"].as_f64().unwrap() > 0.0);
        // both sides survive the loader's own length test
        assert!(rl::simpo_avg_logprob(&e.a, &e.tok, p, c).is_ok() && rl::simpo_avg_logprob(&e.a, &e.tok, p, r).is_ok());
    }
    // rejected replies carry what build_simpo_rewrite_prompt(context, rejected_reply) needs
    let rejected = std::fs::read_to_string(dir_a.join("rejected.jsonl")).unwrap();
    assert_eq!(rejected.lines().count(), full.rejected);
    for line in rejected.lines() {
        let v: serde_json::Value = serde_json::from_str(line).unwrap();
        assert!(v["prompt"].as_str().unwrap().ends_with("<|lain|>") && !v["rejected"].as_str().unwrap().is_empty());
        assert!(!v["critique"].as_array().unwrap().is_empty());
    }
    // a manifest that says the run is complete, and a report without the bulk
    let m: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(dir_a.join("manifest.json")).unwrap()).unwrap();
    assert_eq!((m["schema"].as_str(), m["complete"].as_bool(), m["contexts"].as_u64()), (Some("lain-eval/rl/v1"), Some(true), Some(6)));
    let rep: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(dir_a.join("report.json")).unwrap()).unwrap();
    assert!(rep["results"].as_array().unwrap().is_empty() && rep["stats"].as_array().unwrap().len() == 2);

    // a different run in the same directory does not reuse the shards
    let other = rl::run(&[e.a.clone(), e.b.clone()], &[e.b.clone()], &e.tok, &e.contexts, &RlSpec { seed: 99, workers: 4, ..s }, &AtomicBool::new(false), &mut |_| {}).unwrap();
    assert_eq!(other.resumed_contexts, 0);
    assert_ne!(other.results, full.results);
    let _ = std::fs::remove_dir_all(&dir_a);
    let _ = std::fs::remove_dir_all(&dir_b);
}

#[test]
fn environment_scores_replies_step_by_step() {
    let Some(e) = env() else { return };
    let mut env = RlEnv::new(e.tok.clone(), spec(), Some(e.a.clone()), vec![e.b.clone()]).unwrap();
    assert!(env.step(Action::Reply { text: "x".into() }).is_err(), "no context yet");
    let obs = env.reset(e.contexts[1].clone());
    assert_eq!(obs.key, "extract-1");
    assert_eq!(obs.card.as_deref(), Some("[U:Kirt|B:acquaint(a+12,t+8,p+2,w10)]"));
    assert_eq!(obs.user.as_deref(), Some("i really like the N64, it was my first console"));
    assert!(obs.has_expectations && obs.prompt_tokens > 10);
    // the dataset's own reply earns every graded component
    let gold = e.contexts[1].reference.clone().unwrap();
    let r = env.step(Action::Reply { text: gold }).unwrap();
    assert!(r.done && r.reward.failed.is_empty(), "{:?}", r.reward.critique);
    assert_eq!(r.reward.components["memory_tags"], 1.0);
    assert!(r.reward.components.contains_key("judge") && r.reward.components.contains_key("advantage"));
    assert!(!r.visible.contains('<'));
    assert!(env.step(Action::Reply { text: "again".into() }).is_err(), "one reply per episode");
    // a flawed reply on the same context loses the right components
    env.reset(e.contexts[1].clone());
    let bad = env.step(Action::Reply { text: "Certainly! I'd be happy to help.".into() }).unwrap();
    for name in ["mood_first", "no_slop", "length", "memory_tags"] {
        assert!(bad.reward.failed.iter().any(|f| f == name), "{name} should fail: {:?}", bad.reward.failed);
    }
    assert!(bad.reward.total < r.reward.total);
    // sampled steps are reproducible by seed
    env.reset(e.contexts[0].clone());
    let s1 = env.step(Action::Sample { seed: Some(5) }).unwrap();
    env.reset(e.contexts[0].clone());
    let s2 = env.step(Action::Sample { seed: Some(5) }).unwrap();
    assert_eq!((&s1.reply, s1.reward.total), (&s2.reply, s2.reward.total));
    assert!(s1.policy_avg_logprob.unwrap() <= 0.0 && s1.tokens <= 20);
    // actions and results are plain JSON for a harness
    let a: Action = serde_json::from_str(r#"{"type":"sample"}"#).unwrap();
    assert_eq!(a, Action::Sample { seed: None });
    let a: Action = serde_json::from_str(r#"{"type":"reply","text":"<mood:smile>hi"}"#).unwrap();
    assert_eq!(a, Action::Reply { text: "<mood:smile>hi".into() });
    assert!(serde_json::to_string(&s1).unwrap().contains("\"reward\""));
    // no sampling without a policy
    let mut oracle = RlEnv::new(e.tok.clone(), spec(), None, Vec::new()).unwrap();
    oracle.reset(e.contexts[0].clone());
    assert!(oracle.step(Action::Sample { seed: None }).is_err());

    // a live conversation as the context
    let mut conv = Conversation::new(ChatConfig::for_model(&e.a.model.cfg));
    conv.scripted_turn(&e.tok, "my name is Alice", "<mood:smile>...hello, Alice.").unwrap();
    let turns = conv.turns.len();
    let ctx = Context::from_conversation(&mut conv, &e.tok, "what is my name?", "live-1").unwrap();
    assert!(ctx.prompt.starts_with("<|sys|>[U:Alice|B:") && ctx.prompt.ends_with("<|user|>what is my name?<|end|>\n<|lain|>"), "{}", ctx.prompt);
    assert_eq!(conv.turns.len(), turns, "the conversation is left as it was");
}
