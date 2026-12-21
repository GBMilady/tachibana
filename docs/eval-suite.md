# Eval suite v2

`tachibana::eval::{data, score, stats, suite, compare}`. The v1 suite (`eval::eval_variant`,
`eval::Report`) is unchanged and still drives the TUI's eval view and the `eval` op. v2 is
the `suite` op (a job; `spec` is the `SuiteSpec`) and `suite_compare` ([mcp.md](mcp.md)),
run from the CLI, the MCP server and the TUI's lab view.

v1 scores five prompts (about 135 tokens) on one thread and cannot rank models whose
training `val_ce` differ by a few thousandths of a nat. v2 measures what training measures,
on as many tokens as you give it, with intervals, and says whether one run is better than
another.

## What it computes, and the training code each number mirrors

All references are to the private training repository `Lain-Language-Model/tools/train`
(not distributed with this crate).

| Number | Definition | Training counterpart |
|---|---|---|
| `all_ce` | mean NLL (nats) of every target given the tokens before it | `eval_lain_val_ce(...)["total"]` (`ablate_codesign.py`), `eval_validation_ce` |
| `buckets.special` / `post_special` / `plain` | the same CE split by target ID < 32, input ID < 32 (target not), neither | `eval_lain_val_ce` buckets |
| `lain_ce` | `sum(w * nll) / sum(w)` over Lain turns: from the position whose input is `<|lain|>` through the `<|end|>` / `<|eos|>` target; `w` is `action_weight` on action-token targets (IDs 10..=24), 1 elsewhere | the mask of `build_sft_examples`; with weight 1.0 the masked NLL of `compute_eval_ppl` (`eval_lain.py`), with 1.5 the SFT loss of `train_lain.py` |
| `ce` | the headline: `all_ce` (`mask: "all"`) or `lain_ce` (`mask: "lain_turns"`) | |
| `ci95` | percentile bootstrap over documents for `ce` | none (training reports point values) |
| `ppl`, `bpb`, `acc1` | `exp(ce)`; NLL in bits per byte of the scored text (real byte counts, `null` for token-only data); share of targets that were the argmax | `val_ppl`; `val_bpb` uses a fixed bytes-per-token argument in training |
| `qat[].ppl_delta_pct` | signed `100 * (ppl_n64 - ppl_fp32) / ppl_fp32`, gate `<= 3 %` | G-QAT of `eval_lain.py` |
| `model_pairs[]` | `ce(B) - ce(A)` on the same documents with a paired bootstrap interval | none |

The G-QAT note: these exports were trained under QAT, so FP32 is the worse side by more
than a nat and the gate passes without saying anything about quantization loss. The delta
is reported signed, with that note on the row, and with a paired interval on the CE
difference.

Long documents follow one of two rules, set per dataset: `truncate` keeps the first
`seq_len + 1` tokens (training's rule, the default for JSONL and shards), `windows` scores
consecutive `seq_len`-token windows from an empty KV cache with the first token of each as
context only (the v1 rule, the default for the built-in prompts and `.txt`).

## Datasets (`eval::data`)

Every source becomes token-id documents; scoring needs no tokenizer.

```json
{"kind": "builtin"}
{"kind": "text",   "path": "notes.txt"}
{"kind": "jsonl",  "path": "lain_sft_val.jsonl", "bos": true, "eos": true, "tail": 256, "min_tokens": 8}
{"kind": "shards", "dir": "shards/lain16k", "split": "val", "windows": 64, "window_tokens": 513, "seed": 1337}
{"kind": "tokens", "path": "docs.json", "long_docs": "truncate"}
```

- JSONL records may be `{"text"}`, `{"messages": [{"role", "content"}]}`, `{"prompt"}` or a
  bare string. `messages` render exactly as `render_jsonl_record`: known roles (`system`,
  `sys`, `user`, `lain`, `assistant`) as `<role-token>content<|end|>` joined by newlines,
  other roles dropped. SFT and the ablation's held-out Lain split use `bos` + `eos`; the
  ablation takes the last 256 records (`tail`) of at least 8 tokens.
- Shards are a directory with `manifest.json` (`val_shards`, `train_shards`,
  `vocab_size`) and uint16 little-endian files, as `prepare_shards.py` writes them. Windows
  are drawn the way `ShardStreamer` draws them (a uniformly chosen shard, a uniform
  offset), with this crate's RNG: **the same distribution as training's validation sampler,
  not the same windows**. The loader refuses an odd byte length, a token outside the
  vocabulary and a missing manifest.
- `tokens` is `{"docs": [{"id": "...", "tokens": [..]}]}`.
- Relative paths resolve against the directory passed to `data::load` (the models root).

## Running it

```rust
use tachibana::eval::suite::{self, SuiteSpec};

let spec: SuiteSpec = serde_json::from_str(r#"{
  "datasets": [{"kind": "shards", "dir": "shards/lain16k", "windows": 64},
               {"kind": "jsonl", "path": "lain_val.jsonl", "eos": true, "tail": 256, "min_tokens": 8}],
  "mask": "all", "threads": 8, "keep_per_doc": true
}"#)?;
let datasets = suite::load_datasets(&spec, Some(&root), Some(&tokenizer))?;
suite::check(&models, &datasets)?;                       // vocabulary and length checks
let report = suite::run(&models, &datasets, &spec, &cancel, &mut |p| { /* p.tokens_done / p.tokens_total */ });

// several models at once: score each on a thread of the caller's, put the parts together
// in model order. The report is the one `run` gives, timing aside.
let part = suite::score_model(&entry, &model, &datasets, &spec, threads, &cancel, &mut |p| {})?;  // Ok(None): cancelled
let report = suite::assemble(parts, &datasets, &spec, seconds);
```

- `models: &[(registry::Entry, Arc<Model>)]`; variants default to each model's
  `eval::default_variants` (FP32, N64-QAT, and N64-QAT at k=2 / k=4 for a MoE) or come from
  `spec.variants` (`[{"quant": "fp32" | "n64", "top_k": 2}]`).
- `run` returns `None` when cancelled and panics on data a model cannot score; `try_run`
  returns that as an error instead.
- Threads: one `Session` per worker over the shared model, one document per work unit,
  results merged in document order. A report is byte-identical for 1 thread and N once the
  timing fields are removed (`SuiteReport::without_timing()`).
- `SuiteReport` (`schema: "lain-eval/suite/v2"`): `rows` (model x variant x dataset),
  `qat`, `model_pairs`, `datasets`, `spec`, `method`. `to_json()`, `to_markdown()`, and
  `training_rows()` which gives one object per model and variant under training's key names
  (`val_ce`, `val_ppl`, `val_bpb` from the first shard dataset; `lain_val_ce`,
  `lain_buckets` from the first JSONL dataset), rounded as `ablate_codesign.py` rounds them.
- Timing fields: `generated_utc`, `seconds`, `threads`, and per row `seconds`, `mac_tps`.

## Comparing two runs (`eval::compare`)

```rust
let c = tachibana::eval::compare::compare_files(&old_report, &new_report, &CompareSpec::default())?;
if c.regressed { /* c.rows[i].regressed, .delta, .ci95, .method */ }
```

Either file may be a v1 `Report` or a v2 `SuiteReport`. Rows match on model, variant and
dataset (a v1 report over `eval_prompts.json` is dataset `builtin`, the default name of the
v2 built-in dataset). A row regressed when its CE rose by more than `threshold` (0.01 nats
by default) and, where an interval exists, the interval lies above zero. The interval is a
paired bootstrap when both reports kept per-document sums over the same documents
(`keep_per_doc`), otherwise the two `ci95` half-widths combined as independent, otherwise
none (v1 has no intervals). With paired documents a shift of 0.02 nats is detected on 30
documents where each run's own interval is wider than that.

## Fixtures and tests

`tests/eval_suite.rs`. The reference cross-check uses a tiny random-init model
(`tests/fixtures/tiny/tiny-l1`, vocab 512) and `tests/fixtures/eval/`, generated from the
private training repository (not distributed with this crate) by

```bash
python3 tools/gen_eval_fixtures.py <path to Lain-Language-Model/tools/train>
```

The script imports `eval_lain_val_ce`, `eval_validation_ce`, `build_sft_examples`,
`collate_sft`, `compute_eval_ppl`, `ShardStreamer` and `render_jsonl_record` from the
directory it is given and re-implements none of them; the path is a command-line argument
and is written nowhere. The Rust numbers match to 1e-4 nats (`eval_lain_val_ce` rounds to
four decimals). Because the tiny models cannot use the 16k tokenizer, the documents there
are token IDs with role and action specials placed by hand; the text path (`messages`
rendering, BOS / EOS, byte counts, the built-in prompts against the v1 scorer) is checked by
string equality against training's rendering and end to end on the real export when the
models root exists.

The throughput measurement is an ignored test:

```bash
cargo test --test eval_suite throughput -- --ignored --nocapture
```

## Warm-prefix CoW splicing (`prefix_splice_eval`)

`tachibana::eval::prefix_splice` (`tachibana/prefix-splice/v1`) evaluates multiple suffix
or intervention arms against a single shared prompt prefix without paying `O(N * prefix_len)`
prefill cost:

- **Shared CoW KV prefix.** The prefix is prefilled once into an immutable
  `PrefixCheckpoint` (`WarmPrefixSplicer`), and every `TrialArm` runs on an O(1)
  Copy-on-Write `Session::fork` clone. Only KV pages modified by an arm's suffix or
  continuation are copied, reporting `total_tokens_saved` and `estimated_prefill_speedup`.
- **SHA-256 zero-bleed isolation.** `session_state_sha256` hashes paged KV and recurrent
  state directly via `LayerState::visit_raw_pages` without ever materializing `diag_flat`.
  After each arm drops its fork, O(pages) page-identity and `logits_sha256` verification
  (plus optional full cryptographic re-hash) proves zero bleed back into the shared
  checkpoint (`isolation_verified`, `all_arms_isolated`).
- **Per-arm activation edits.** Any arm may attach validated site or MoE routing `edits`
  (`add`, `scale`, `set`, `zero`, `replace`, `force_experts`, `ban_experts`) scoped
  strictly to its forked suffix and generation steps (`pos >= prefix_len`) and gated by
  `Ctx::enforce_steer_guard()`.
- **When to prefer it over `eval` / `suite`.** Use `prefix_splice_eval` whenever many
  candidate continuations, ablations, or steering doses share a long system prompt or
  context prefix and you want exact baseline-vs-arm `delta_ce`, tie-broken argmax
  predictions, or bounded continuations (`MAX_GEN_TOKENS = 65_536`). Use `suite` when
  scoring diverse independent documents across datasets with bootstrap confidence intervals
  and `lain_ce` / QAT gates.

See [mechinterp.md](mechinterp.md#warm-prefix-cow-splicing-prefix_splice_eval) for full
schema details, deterministic tie-breaking rules, and limitations.
