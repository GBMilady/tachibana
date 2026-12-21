# Bulk output, distillation dumps and the prompt matrix (`tachibana::bulk`)

Three library tools over the same grid, **sides x sampling settings x seeds**, where a side is
a model under a variant (`{"quant": "n64" | "fp32", "top_k": int?}`):

| Module | Scale | What it produces |
|---|---|---|
| `bulk::matrix` | a few prompts, interactive | every side stepped in lockstep on the same prompt and seed; per-cell text and per-token stats; token agreement for every pair of sides |
| `bulk::runner` | a prompt file of any size | resumable JSONL shards + `manifest.json`; analysis records or training-ready corpus records (teacher rollouts) |
| `bulk::soft` | a token corpus | teacher-forced soft targets: per position top-k IDs and log-probabilities, target log-probability, entropy; one aligned `LNST` file per teacher |

Nothing here caps how many models run at once. Models arrive as `Arc<Model>`, every worker
thread owns its own `Session`s, and `workers` is the caller's number (`0` = one per core).
Whether that many models and sessions fit in memory is for the caller to check before
loading. Library code never prints; progress goes through a callback, and every runner
takes a cancel flag.

The CLI, the MCP server and the TUI's lab view reach this module through the ops
`prompt_matrix`, `bulk_run` and `distill_dump` ([mcp.md](mcp.md)), which load native
`tachibana-core` models through the memory governor and pass the spec through (for
out-of-process HTTP/SSE providers, see [glassbox-providers.md](glassbox-providers.md)).

## Grid

```json
{
  "models": ["A10-R2C-k4-MoE", "A10-R2F-BF8-ScaleFree"],
  "variants": [{"quant": "n64"}, {"quant": "fp32"}, {"quant": "n64", "top_k": 2}],
  "sides": [{"model": "A10-R2C-k4-MoE", "variant": {"quant": "n64"}}],
  "seeds": [0, 1],
  "sampling": [{"temperature": 0.7, "top_p": 0.9}],
  "max_tokens": 64,
  "stop": "eos+end"
}
```

- `models` x `variants` is expanded; a variant with `top_k` is skipped for a model that is
  not a MoE. `sides` adds explicit sides as written; the same side twice is allowed and gets
  the label `model@variant#2`. With neither `models` nor `sides`, every loaded model is used.
- `stop`: `eos+end` (the reference `generate()`), `eos`, `eos+end+roles`, `none`.
- A prompt longer than a model's context keeps its newest `seq_len - 1` tokens (`dropped`
  says how many went); generation ends with `context_full` at `seq_len`.

## Prompt templates (`bulk::prompts`)

Files: `.jsonl` (one record per line), `.json` (an array, or `{"prompts": [...]}` like
`eval_prompts.json`), `.txt` (one raw prompt per non-empty line; `\n` in a line is a newline).

| Template | Record | Rendering |
|---|---|---|
| raw | `{"prompt": "..."}`, `{"text": "..."}` or a bare string | as is |
| messages | `{"messages": [{"role", "content"}, ...]}` | `"\n".join(role + content + "<|end|>")` as `render_jsonl_record` (`train_lain.py:176-183`), then `\n<|lain|>`. A final Lain turn is cut off and kept as `reference`, as `eval_lain.py:121-126` does |
| chat | `{"chat": {"config"?, "memory"?, "history"?: [{"user", "lain"}], "user"}}` | composed by `chat::Conversation`: the system turn carries the agent-memory card; `history` turns run through the heuristics and the tag parser first. `config` is a `chat::session::ConfigSpec`, `memory` a `MemoryFile` |

`text` wins over `messages` when a record has both, as in training. `cut_at_last_lain: true`
applies the `eval_lain.py` cut to raw text too. `chat_ctx` (default 512) is the context the
chat composer budgets for. An `id` is optional (`<file stem>:<line>` otherwise) and must be
unique: cell keys are built from it.

## Prompt matrix (`bulk::matrix::run_matrix`)

`MatrixSpec` = `{"prompts": [records], ...grid, "per_token": true}`. For each prompt,
sampling setting and seed, all sides run in lockstep through `gen::run` with **the same
seed** (the arena's rule, for any number of sides). `MatrixReport`
(`schema: "lain-eval/prompt-matrix/v1"`):

- `cells[]`: `prompt`, `side`, `sampling`, `seed`, `completion`, `stop`
  (`token:<id>` / `max_tokens` / `context_full`), `n_tokens`, `mean_logprob`,
  `mean_entropy`, `tok_per_s` (measured, not reproducible), `tokens[]` with
  `id, piece, logprob, entropy, rank`.
- `agreement[]`: per prompt / sampling / seed and per pair of sides: `common`,
  `same_tokens`, `same_rate`, `first_divergence`.
- `pairs[]`: per pair of sides: `mean_same_rate`, `identical` cells.

## Bulk runner (`bulk::runner::run_bulk`)

`BulkSpec` = `{"prompts": {"path": ...}, ...grid, "format": "cells" | "corpus",
"per_token": false, "shard_records": 1000, "seed": 0, "workers": 0, "label"?}`.

```text
out_dir/
  manifest.json            schema lain-eval/bulk/v1; spec, sides, weights and tokenizer
                           SHA-256, prompt digest, counts, state (write-then-rename)
  shard-00000.jsonl        shard_records cells each, in cell order
  shard-00001.jsonl.part   the shard being filled; renamed when complete
```

- **Order.** Cell index = `((prompt * sides + side) * samplings + sampling) * seeds + seed`.
  Workers compute whole (prompt, side) units in any order; a single writer appends cells in
  cell order, so the directory always holds a prefix of the run.
- **Seeds.** `seed = f(spec.seed, "<prompt id>|<side>|<sampling>|<seed index>")`, 53 bits.
  Never derived from scheduling.
- **Determinism.** Shards hold no timings. 1 worker and 8 workers write byte-identical
  shards (tested).
- **Resume.** A rerun on the same `out_dir` verifies `run_id` (spec without `workers` and
  `label`, prompt digest, sides, weights, tokenizer), repairs a torn last line of the open
  shard, skips what is on disk and continues. A cancelled and resumed run equals an
  uninterrupted one byte for byte (tested). A different run in the same directory is refused.
- Seeds and sampling settings of one (prompt, side) reuse the prompt's KV cache; only the
  last prompt step is redone, which is bit-identical to priming from scratch.

### `cells` records

```json
{"key": "raw-wired|A10-R2C-k4-MoE@n64|t0.7p0.9|0", "id": "raw-wired",
 "side": "A10-R2C-k4-MoE@n64", "model": "A10-R2C-k4-MoE", "variant": {"quant": "n64"},
 "temperature": 0.7, "top_p": 0.9, "seed_index": 0, "seed": 4186915273960711,
 "template": "raw", "prompt": "...", "reference": "...", "completion": "...",
 "stop": "max_tokens", "prompt_tokens": 14, "dropped": 0, "n_tokens": 12,
 "mean_logprob": -1.93, "mean_entropy": 3.61, "token_ids": [...], "logprobs": [...]}
```

`reference` appears when the source record had a reply; `token_ids` / `logprobs` with
`per_token`. `bulk::runner::read_cells` reads a directory back.

### `corpus` records: teacher rollouts the training tools read

| Prompt template | Line written | Read as is by |
|---|---|---|
| messages, chat | `{"messages": [<context...>, {"role": "lain", "content": <completion>}], "meta": {...}}` | `render_jsonl_record` (`train_lain.py:176-183`, so `--stage sft` via `build_sft_examples`, `train_lain.py:186-224`), `iter_documents` (`prepare_shards.py:55-72`), `render_record` (`validate_lain_dataset.py:216-253`), the audit in `teachers/merge_corpus.py:74` |
| raw | `{"text": <prompt + completion>, "meta": {...}}` | the same readers' `text` branch; `prepare_shards.py` for pretraining shards |

Those readers ignore `meta` (key, model, variant, sampling, seed, stop, token count, mean
log-probability). A `messages` line never has a top-level `text`: `render_jsonl_record`
checks `text` first and would drop the messages. Roles are written as `system` / `user` /
`lain`. The completion is the model's raw output, tags included, without the stop token.

Not produced here: SimPO preference pairs (`{"prompt", "chosen", "rejected"}`,
`load_simpo_pairs`, `train_lain.py:241-256`). They need a ranking step, which is the
rollout / reward tool's job; `cells` records carry everything it needs (`prompt`,
`completion`, `mean_logprob`).

## Soft targets (`bulk::soft::run_soft`)

`SoftSpec` = `{"dataset": <eval::data::DatasetSpec>, "teachers": [sides], "k": 256,
"temperature": 1.5, "window"?, "workers": 0, "label"?}`. The dataset is anything
`eval::data::load` reads (text, JSONL incl. `messages`, uint16 shards, token documents).
Every teacher is run teacher-forced over every document; per position `t` it stores, for
`p_T = softmax(logits_t / temperature)`: the top-k IDs and `log p_T`, `log p_T(token t+1)`
and the entropy of `p_T`.

- **Windowing** follows the dataset's `long_docs`: consecutive `window`-token windows, each
  from an empty KV cache and giving `len - 1` positions, or truncation to `window + 1`
  tokens. `window` defaults to the smallest teacher context.
- **Multi-teacher.** One `soft-NN-<side>.lnst` per teacher in one run. All share the
  document index and the `input_ids` / `target_ids` sections bit for bit (tested), so row
  `p` of one file is row `p` of every other.
- **Size up front.** `bulk::soft::estimate` and the first progress callback give documents,
  positions and bytes before any model runs; a file is exactly
  `48 + pad8(meta) + 16*docs + pad8(2n)*2 + pad8(4n)*2 + pad8(2nk) + pad8(4nk)` bytes for
  `n` positions. At k=16 that is 108 bytes per position: about 3.5 MB per teacher for 32k
  positions.
- **Resume / determinism.** Each file is preallocated as `.part` and filled per document;
  a `.done` log lists finished documents. A rerun continues; the result is byte-identical
  for any worker count and after a resume (tested). Files of a different run are refused.
  So is an `out_dir` that already holds a `manifest.json` which is not a soft-target
  run's (a models root, another tool's output): the run would replace that manifest, so it
  stops before writing anything and asks for a directory of its own.
- **Consumer.** `train_lain.py --soft-targets <dump>` (training repository, not
  distributed with this crate; `tools/train`:
  `SoftTargets`, `SoftTargetSet`, `open_soft_targets`; also `--soft-targets-weights` and
  `--soft-targets-tail {rest,uniform}`) reads these files in the `distill` stage in place
  of a live teacher. The listed rows are exact (stored against live log-probabilities
  agree to 1e-5); the gap to a live teacher is all unlisted mass. `tail=rest` (the
  default) takes the KL over k+1 buckets, a lower bound that puts no pressure on the tail
  shape; `tail=uniform` spreads the remaining mass `1 - sum(exp(topk_lp))` evenly over the
  other tokens, which over-states the loss. The loader refuses a dump whose vocabulary
  differs from the student's, and one whose `tokenizer_sha256` differs from the hash of its
  `--tokenizer` file (next item).
- **Tokenizer provenance.** The meta block carries `tokenizer_sha256`: the SHA-256 of the
  LNKT `.tok` file's bytes, 64 lowercase hex digits. That is exactly what the trainer
  computes (`hashlib.sha256(Path(args.tokenizer).read_bytes()).hexdigest()`, in
  `SoftTargetSet`) and compares as a string, so a dump from another tokenizer of the same
  vocabulary size is refused there ("dump was made with tokenizer ..., --tokenizer is
  ..."). The Rust reader has the same rule: `SoftFile::open_for(dump, tok_file)` or
  `check_tokenizer(tok_file)` refuses another vocabulary size and, when the dump names
  its tokenizer, another file; `check_tokenizer_sha256(hex)` compares a hash you already
  have. `SoftFile::open` alone checks nothing about the tokenizer.
  - *Optional inside v1.* The key is an addition to the meta JSON; the 48-byte header and
    the version are unchanged. Dumps written before the key existed do not have it and
    still load in both readers, which then compare the vocabulary size only: for those a
    same-size tokenizer swap is still undetected.
  - *What gets hashed.* `run_soft` (the `distill_dump` operation) hashes
    `<root>/tokenizers/lain16k.tok`, and only if that file parses to exactly the
    tokenizer it was given (`root_tokenizer_sha256`); otherwise the key is left out
    rather than written wrong. `run_soft_on` has no tokenizer and writes no key;
    `run_soft_tok` takes the hash from the caller (`tokenizer_sha256(path)`). The value is
    also in `manifest.json` and in the report (`tokenizer_sha256`, absent when not
    recorded).
  - *What it asserts.* The hash names the tokenizer of the models root the teachers ran
    under: the vocabulary their top-k IDs are in, and the tokenizer that encoded a text or
    JSONL dataset. For a dataset that is already token IDs (`shards`, `tokens`) nothing
    checks that those IDs were made with it.
  - *Resume.* The hash is part of the head that identifies a run, so a `.part` (or a
    finished file) written without the key, or under another tokenizer, is refused as a
    different run: finish or delete old partial dumps before rerunning into the same
    `out_dir`.
- **Defaults.** `temperature = 1.5`, the trainer's `--distill-temp`, and `k = 256`. At
  T = 1.5 a 16k-vocabulary teacher lists 22 % of its mass at k = 8, 42 % at k = 64 and
  57 % at k = 256 (measured on `A10-R2F-8L-Wide1600`), and the KD loss gap to the live
  teacher shrinks with k. 256 is the largest k measured; a position costs about
  `12 + 6k` bytes per teacher (1.5 KB at k = 256, 108 bytes at k = 16), so pass a smaller
  `k` for a corpus that will not fit. A dump made at T = 1.0 cannot stand in for one at 1.5.

### `LNST` v1 layout (little-endian, sections padded to 8 bytes)

```text
0   "LNST"            4   u32 version = 1     8   u32 k           12  u32 vocab
16  f32 temperature   20  u32 meta_len        24  u64 n_docs      32  u64 n_positions
40  u64 data_offset   48  meta JSON (teacher, model, variant, weights_sha256, window,
                          long_docs, dataset, doc_ids, tokenizer_sha256?)
data_offset:
  doc_index   n_docs x { u64 first_position, u32 n_positions, u32 n_tokens }
  input_ids   u16[n]      target_ids  u16[n]
  target_lp   f32[n]      entropy     f32[n]
  topk_ids    u16[n * k]  topk_lp     f32[n * k]     (descending probability)
```

`tokenizer_sha256` (optional, see "Tokenizer provenance") is the SHA-256 of the `.tok`
file, lowercase hex; a reader that knows its tokenizer file should refuse a dump whose
value differs.

Rust reader: `bulk::soft::SoftFile::open(path)` (`doc`, `position`, `input_ids`, ...), or
`SoftFile::open_for(path, tok_file)` to also check the tokenizer. A `numpy` reader:

```python
import json, numpy as np

def read_lnst(path):
    raw = np.memmap(path, dtype=np.uint8, mode="r")
    assert bytes(raw[:4]) == b"LNST"
    version, k, vocab = np.frombuffer(raw[4:16], "<u4")
    temperature = float(np.frombuffer(raw[16:20], "<f4")[0])
    meta_len = int(np.frombuffer(raw[20:24], "<u4")[0])
    n_docs, n, off = (int(x) for x in np.frombuffer(raw[24:48], "<u8"))
    meta = json.loads(bytes(raw[48:48 + meta_len]))
    pad8 = lambda b: (b + 7) // 8 * 8
    def take(dtype, count):
        nonlocal off
        a = np.frombuffer(raw, dtype, count, off)
        off += pad8(a.nbytes)
        return a
    docs = take(np.dtype([("first", "<u8"), ("n", "<u4"), ("tokens", "<u4")]), n_docs)
    out = dict(k=int(k), vocab=int(vocab), temperature=temperature, meta=meta, docs=docs)
    out["input_ids"], out["target_ids"] = take("<u2", n), take("<u2", n)
    out["target_lp"], out["entropy"] = take("<f4", n), take("<f4", n)
    out["topk_ids"] = take("<u2", n * int(k)).reshape(n, int(k))
    out["topk_lp"] = take("<f4", n * int(k)).reshape(n, int(k))
    return out
```

## Tests

`tests/bulk.rs` (real models root; skipped without one; writes only under the system temp
directory): the three templates; a 3-model x 2-variant x 2-seed matrix with a duplicated
side agreeing with itself at 100 %; 1 vs 8 workers byte-identical; cancel, torn line and
resume equal to an uninterrupted run; corpus lines rendered by the training rule; six sides
on six workers each equal to the side run alone; soft targets against the engine's
log-softmax, across two teachers, for 1 vs 4 workers, after a resume, and at temperature 2.
`cargo test --test bulk throughput -- --ignored --nocapture` prints throughput.

Tokenizer provenance (hermetic: `tests/fixtures/root_tiny`, no models root needed): a dump
names the SHA-256 of its `.tok` file, computed independently in the test, and otherwise
equals the dump the previous writer made (`tests/fixtures/bulk/soft-v1-no-tokenizer-key.lnst`,
written before the key existed) in header fields, meta and rows; that old dump still
loads, alone and against a tokenizer; a dump read against a second tokenizer of the same
vocabulary size (one score bit flipped) is refused with both hashes named; a run under
another hash is not resumed. The trainer's side of the agreement is not run by `cargo
test`: check it with the training repo's `tools/test-train-lain-eval-readers.py` (its own
fixture writer) and by opening a fresh dump with `SoftTargetSet(..., tokenizer=<tok>)`.
