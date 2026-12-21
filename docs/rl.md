# RL: rollouts, rewards and preference pairs (`tachibana::rl`)

Schema `lain-eval/rl/v1`. Nothing in the library prints. The ops over it are `rl_rollout`
(a job) and `rl_env_open` / `rl_env_reset` / `rl_env_step` / `rl_env_close`
([mcp.md](mcp.md)), run from the CLI, the MCP server and the TUI's lab view.

For each context (a dialogue cut at its last `<|lain|>`), any number of policy models each
sample N replies. Every reply gets a reward made of named components, optionally including
its likelihood under judge models. The run produces ranked candidates, per-policy
statistics with bootstrap intervals, pairwise win rates, SimPO preference pairs, and a file
of flawed replies with critiques for a teacher to rewrite. `rl::env::RlEnv` exposes the same
scoring as a reset / step environment.

## What the training side defines

All paths are under `Lain-Language-Model/` (training repository, not distributed with this
crate).

| Thing | Where | What this tool does with it |
|---|---|---|
| Preference stage | `tools/train/train_lain.py:648-684` (`run_simpo`), flags `:809-811` | The only preference / RL trainer. Loss `-logsigmoid(beta * (c_lp - r_lp) - gamma) + nll_weight * (-c_lp)` (`:671-674`), defaults beta 2.0, gamma 0.5, NLL weight 0.1. `rl::simpo_margin` is that margin. |
| Pair file | `train_lain.py:241-256` (`load_simpo_pairs`) | JSONL objects read by the keys `prompt`, `chosen`, `rejected` only. `pairs.simpo.jsonl` has exactly those plus extra keys the loader ignores. |
| Pair text layout | `tools/train/teachers/generate_dataset.py:149-164` | `prompt` is the rendered record through the last `<|lain|>`; `chosen` and `rejected` end in `<|end|>`. Matched. |
| Sequence score | `train_lain.py:259-272` (`seq_avg_logprob`) | Mean log-probability over the reply tokens, the trailing `<|end|>` and `<|eos|>` included, on `encode(prompt, bos) + encode(reply, eos)` cut to `seq_len + 1`. `rl::simpo_avg_logprob` computes the same number for one side of a pair. |
| Record rendering | `train_lain.py:176-183` (`render_jsonl_record`) | `text` or `messages` records; reused through `chat::gates::prompt_of_record`. |
| On-policy sampling | `generate_dataset.py:154` | 64 new tokens, temperature 0.85, top-p 0.92: the defaults of `RlSpec`. The requirements doc asks for temperature 0.8–1.0, top-p 0.92 (`docs/LAIN-TRAINING-DISTILLATION-AND-LORA-REQUIREMENTS.md:190`). |
| Empty student reply | `generate_dataset.py:156-157` | Replaced by `uh...`; `rejected.jsonl` does the same. |
| Teacher rewrite | `tools/train/teachers/prompts.py` (`build_simpo_rewrite_prompt(context, rejected_reply, critique=None)`), called for every row by `tools/train/teachers/generate_dataset.py --mode rewrite --rejected-jsonl <file>` (`load_rejected`, `run_rewrite_rejected`); `rewrite_rejected(context, bad_reply, critique)` in the requirements doc `:125` | `rejected.jsonl` rows carry `prompt` (the context), `rejected` and `critique`; all three are read. |
| Tag syntax, mood first | validator port in `chat::gates` (`validate_lain_dataset.py`), `prompts.py:30` | Components `protocol` and `mood_first`. |
| Slop and loops | `tools/train/eval_lain.py:37-40`, `:140-144` | Components `no_slop`, `no_loop` (via `chat::gates`). |
| Reply length | `prompts.py:22` ("12-65 visible words per standard turn") | Component `length`, on the text the N64 would show. |
| No memory writes on small talk | `prompts.py:39`; failure mode 3 in the requirements doc `:190-196` | Component `memory_tags` with `expect_no_mem`. |
| Failure modes to penalise | requirements doc `:190-196`; `docs/LAIN-MODEL-ARCHITECTURE-AND-TRAINING.md:249-256`; `tools/train/README.md:48` | Repetition, facts not in the card, `<mem:…>` spam, malformed tags map to `no_loop`, `recall`, `memory_tags`, `protocol`. "Flat voice" and "out-of-tier tone" have no deterministic test here. |
| Filtering rollouts with deterministic gates | requirements doc `:243` | The idea behind picking pairs by reward. |

## What is this tool's design (not defined by the training side)

- **A reward function.** The training code has no reward. Component weights, the way they
  add up, and graded memory agreement are defined here (`rl::reward`).
- **Choosing "chosen" among the policy's own samples.** Training builds pairs as *student
  sample = rejected, teacher rewrite = chosen* (`generate_dataset.py:154-164`). Here both
  sides can come from sampled candidates (best against worst by reward). Such pairs load in
  `--stage simpo` unchanged, but they are self-play pairs, not teacher pairs.
- **`rejected.jsonl`.** Read by `generate_dataset.py --mode rewrite --rejected-jsonl
  <file>` (training repo, `tools/train/teachers`): each row's `prompt`, `rejected` and
  `critique` go to `build_simpo_rewrite_prompt(context, rejected_reply, critique=None)`,
  and the teacher's rewrite becomes the `chosen` side of a SimPO pair.
  `generate_dataset.py --mode simpo` still samples the student itself from
  `--prompts-jsonl`; the rewrite mode is the path for replies sampled here.
- **Reward-weighted SFT.** `train_lain.py --record-weights` reads the `weight` of each
  `weighted.sft.jsonl` row `{text, weight, …}` written with `emit_weighted` (the loss is
  `sum(ce * w) / sum(w)`, so weights are relative within a batch). Without the flag the
  SFT loader reads `text` and ignores `weight`, and `build_sft_examples` weights tokens
  only by "is an action token" (weight 1.5).
- **Judges, win rates, the environment API.** Not on the training side.
- **DPO / ORPO** are named in the docs (`LAIN-MODEL-ARCHITECTURE-AND-TRAINING.md:249`) but
  only SimPO is implemented in `train_lain.py`; the pair file serves either.

## Contexts

`Context { key, prompt, expect_tags, expect_no_mem, recall_any, reference }`.

- `Context::load_jsonl(path)` / `from_record(line, n)`: `text` or `messages` records, cut at
  the last `<|lain|>`. Optional record fields: `id` (else the key is `line:N`),
  `expect_tags` (tag text such as `<mem:like:n64=likes N64>`), `expect_no_mem`,
  `recall_any` (strings, any of which the visible reply should contain). The text after the
  cut becomes `reference`.
- `Context::from_conversation(conv, tok, user, key)`: the prompt a live `chat::Conversation`
  would compose for a user message (card, history, template); the conversation is restored.
- With `tags_from_reference` (default), a record without explicit expectations takes the
  memory writes of its own reference reply as the expectation; none means "write nothing".

## Reward components

Graded components are 0 or 1 (`memory_tags` is 0..=1). A component appears only when it
applies. `total = Σ weight × value`.

| Component | Default weight | 1 when |
|---|---:|---|
| `protocol` | 2 | the dataset validator reports no tag error |
| `mood_first` | 1 | the reply opens with `<mood:` |
| `cartridge` | 1 | the game's parser leaves no tag text on screen and refuses no memory write |
| `no_slop` | 1 | no assistant-slop phrase |
| `no_loop` | 1 | no 4-gram repetition loop |
| `length` | 0.5 | visible words within `min_words..=max_words` (12..=65) |
| `no_role_tokens` | 1 | no `<|sys|>` / `<|user|>` / `<|lain|>` in the reply |
| `finished` | 0.5 | the reply ended on `<|end|>` / `<|eos|>` instead of the token cap |
| `memory_tags` | 2 | memory writes match the expectation (needs `expect_tags` or `expect_no_mem`) |
| `recall` | 2 | the visible reply contains a `recall_any` string |
| `judge` | 0.25 | value: mean per-token log-likelihood under the judges (nats) |
| `policy` | 0 | value: the policy's own mean per-token log-probability |
| `advantage` | 0 | value: `judge - policy` |

`protocol` and `cartridge` are different views and can disagree: the validator rejects
`<rel:aff=+500>` that the C parser clamps and consumes; `<tool:…>` is valid for the
validator but printed verbatim by `chat_memory.c` (set `reward.sim_tools: false` to score
that). Memory writes are compared as what the cartridge would store: a write with the same
kind, key and text counts 1, the same kind and key with other text 0.5, divided by the
larger of the expected and actual counts.

`judge` and `policy` cover the reply tokens plus the stop token, the sequence SimPO scores.
`Reward.critique` lists what failed in words; `Reward.failed` lists the component names.
Stored numbers are rounded to 9 decimals so values read back from a shard are bit-identical.

## Running

```rust
let policies = [Policy::new(model_a, VariantSpec::default()), Policy::new(model_b, VariantSpec::default())];
let judges = [Policy::new(teacher, VariantSpec::default())];
let (contexts, _skipped) = Context::load_jsonl(path)?;
let spec = RlSpec { samples: 4, out_dir: Some(dir), ..RlSpec::default() };
let report = rl::run(&policies, &judges, &tok, &contexts, &spec, &cancel, &mut |p| { /* p.done / p.total */ })?;
```

- Seeds are `rollout_seed(spec.seed, context key, policy label, sample index)`: results do
  not depend on the worker count or on scheduling.
- `RlSpec` (serde, every field defaulted): `samples`, `max_new_tokens`, `temperature`,
  `top_p`, `seed`, `workers` (0 = all cores), `reward`, `tags_from_reference`, `pairs`
  (`strategy`: `best_vs_worst` | `best_vs_each` | `all_ordered`, `min_margin`,
  `max_per_context`, `across_policies`, `require_valid_chosen`), `out_dir`,
  `shard_contexts`, `resume`, `bootstrap`, `per_token`, `keep_results`, `rejected_below`,
  `emit_weighted`, `weight_temperature`.
- A pair always has the strictly higher reward on the chosen side; equal rewards and
  identical texts never pair; with `require_valid_chosen` a reply the validator rejects is
  never the chosen side.

## Output files (`out_dir`)

Every file is written to a temporary name and renamed.

| File | Content | Training-side reader |
|---|---|---|
| `rollouts-NNNNN.jsonl` | one line per context: `{key, prompt, candidates[]}`, best first; each candidate has reply, visible text, token IDs, stop, seed, policy log-probability, judge scores and the reward breakdown | none |
| `pairs.simpo.jsonl` | `{prompt, chosen, rejected, margin, context_key, chosen_policy, rejected_policy, chosen_reward, rejected_reward}` | `train_lain.py --stage simpo` (`load_simpo_pairs`) |
| `rejected.jsonl` | `{prompt, rejected, critique[], reward, context_key, policy}` | `generate_dataset.py --mode rewrite --rejected-jsonl` (through `build_simpo_rewrite_prompt`) |
| `weighted.sft.jsonl` (opt-in) | `{text, weight, reward, context_key, policy}` | `--stage sft` reads `text`; `train_lain.py --record-weights` also reads `weight` |
| `report.json` | the `RlReport` without the per-candidate results | none |
| `manifest.json` | schema, run fingerprint, `complete`, spec, models, shard and file names | none |

A shard is written as soon as all of its contexts are done, so a cancelled run leaves only
whole shards. A later run with `resume` in the same directory reuses the shards when the
manifest fingerprint (sampling settings, reward spec, models, contexts) matches, and its
final files are byte-identical to those of an uninterrupted run. Shards of a different run
are discarded. The pair, rejected, report and final manifest files are written only by a
complete run.

## Report

`RlReport`: per policy `reward` and `best_of_n` (mean with a bootstrap interval over
contexts, `eval::stats`), the mean of every component, mean policy log-probability, entropy
and length; `win_matrix` on mean reward per context (`wins[i][j] + wins[j][i] ==
contests[i][j]`, a tie counts half each); pair and rejected counts; the ranked candidates
when `keep_results`.

## Environment

```rust
let mut env = RlEnv::new(tok, spec, Some(policy), judges)?;
let obs = env.reset(context);                       // prompt, card, last user message, token count
let r = env.step(Action::Reply { text })?;          // or Action::Sample { seed }
// r.reward (components, total, critique), r.visible, r.done == true
```

One reply per episode: `step` after `done` is an error until the next `reset`. `Action` and
`StepResult` are serde types (`{"type":"reply","text":…}`, `{"type":"sample","seed":…}`), so
an external optimiser can use the tool as a reward oracle over MCP: `rl_env_open` returns
an `env_id`, `rl_env_reset` takes a `context` or a `record`, `rl_env_step` takes the
`action`.

## Other entry points

`rl::teacher_forced(policy, prompt_ids, targets)`, `rl::simpo_avg_logprob`,
`rl::simpo_margin`, `rl::build_pairs`, `rl::build_rejected`, `rl::policy_stats`,
`rl::win_matrix`, `rl::reward::score`, `rl::reward::memory_writes`.
