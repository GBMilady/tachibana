# Latent space explorer (`tachibana::latent`)

Capture activations over a corpus and inspect their geometry: statistics, a PCA projection,
nearest neighbours, and arithmetic on directions. The library takes token IDs (the caller
tokenizes), so the tiny fixture models need no tokenizer. The ops over it are
`latent_capture`, `latent_stats`, `latent_project`, `latent_neighbors` and
`latent_direction` ([mcp.md](mcp.md)), run from the CLI, the MCP server and the TUI's lab
view; `latent_capture` also takes texts and the eval suite's datasets and tokenizes them.

Every entry point takes a `cancel: &AtomicBool` and a progress closure and returns
`Result<Option<Report>>` (`None` = cancelled). Every report is a serde type with a `schema`
string, the model ID, the quantization label and `exact` (true only for FP32: in a QAT plan
the activations can differ from the reference by rounding flips, see `tests/parity.rs`).

## Sites

A site name is read by the engine's `AnySite::parse` and printed from `AnySite::label`
(`crates/tachibana-core/src/model/probe.rs`, [engine-probes.md](engine-probes.md); see
also [mechinterp.md](mechinterp.md)). `trace`, `steer` and `latent` keep no
parser of their own: `site_name` and `parse_site` in all three are the same two functions
of `trace::site`, and `trace::site::resolve` is `parse_site` with an error that lists the
grammar. The grammar is the fourteen first-pass sites and the six extended ones:

`embed`, `resid_pre.L`, `attn.L.H`, `head_out.L.H`, `lora_delta.L.T`, `attn_out.L`,
`resid_mid.L`, `router.L`, `router_topk.L`, `expert_gates.L`, `sparse_mask.L`,
`ffn_hidden.L`, `ffn_gained.L`, `expert_hidden.L.E`, `expert_gained.L.E`,
`anchor_hidden.L`, `ffn_out.L`, `resid_post.L`, `final_norm`, `logits`.

The tools print an attention pattern as `attn.L.H`, as they always have; the engine's own
label `attn_pattern.L.H` is read too. Every other printed name is the engine's label. An
index is a plain number (`resid_post.+2` is refused). The `probe_sites` op returns this
list (`site_grammar`, and `grammar` with the vector, the capture-only flag and how edits
there stand against the reference) and, per model, what each tool takes
(`patchable_sites`, `steer_vector_sites`, `latent_sites`, `ext_sites`).

`latent::resolve(name)` is the parser with the error as an `anyhow` error.

A store holds one fixed-width row per selected position. `site_dim(model, site)` gives the
width of a site that can be stored and the reason for one that cannot:

| Site | Stored? |
|---|---|
| `embed`, `resid_pre.L`, `attn_out.L`, `resid_mid.L`, `ffn_hidden.L`, `anchor_hidden.L`, `ffn_out.L`, `resid_post.L`, `final_norm`, `logits`, `router.L` | yes, where the model has the site |
| `head_out.L.H` (`head_dim`), `ffn_gained.L` (`hidden`), `expert_gates.L` (`n_experts`), `sparse_mask.L` (`hidden / block`) | yes, where the model has the site (asked of the engine's `ExtSite::all`) |
| `attn.L.H` | no: grows with the position |
| `expert_hidden.L.E`, `expert_gained.L.E` | no: exist only where the router picked the expert |
| `router_topk.L` | no: its width follows the live top-k |
| `lora_delta.L.T` | no: visited only with a LoRA adapter attached, and the capture runs without one |

A row the engine does not deliver would be written as zeros, so before anything is written
a capture steps one token and checks that every extended site comes back with the promised
width. What each site is, exactly, is in `docs/engine-probes.md`.

## Capture

```rust
let mut spec = CaptureSpec::new(&["embed", "resid_post.9", "final_norm"], PositionRule::Reservoir { rows: 100_000 });
spec.quant = QuantMode::N64.into();
let est = spec.estimate_bytes(&model, &docs)?;        // rows, disk bytes, RAM bytes (sessions included)
let report = capture::run(&model, Some(&sha256), &docs, &spec, out_dir, &cancel, &mut |p| {})?;
```

- `PositionRule`: `All`, `Last`, `Stride { n }` (positions `n - 1, 2n - 1, …`), or
  `Reservoir { rows }`, a uniform sample of the whole corpus chosen by seeded key before
  anything runs. With a sparse rule a document is stepped only up to its last sampled
  position, and windows without a sampled position are skipped.
- Documents longer than the context cap (`ctx_cap`, default the model's `seq_len`) run as
  consecutive windows, each from an empty KV cache (`LongDocs::Windows`, the eval suite's
  rule), or are cut to the cap (`Truncate`).
- Threads: one `Session` per worker; the calling thread is the only writer and takes
  documents strictly in order, so rows, index and statistics are **byte-identical for 1 and
  N threads**. A worker never runs more than four documents per worker ahead of the writer.
- `quant` is a `QuantPlan` (default FP32), `top_k` the MoE override.

### Store layout (`lain-eval/latent-store/v1`)

Everything is under the explicit `out_dir`; nothing is written anywhere else. Files are
written to a `.tmp` name and renamed; `meta.json` is written last, so its presence means the
store is complete (a cancelled run leaves none).

| File | Content |
|---|---|
| `<site>.f32` | rows x dim little-endian f32, in document order |
| `index.jsonl` | one line per row: `{"doc": <document index>, "pos", "token", "row"}` |
| `docs.jsonl` | one JSON string per document: its ID, by document index |
| `<site>.stats.json` | streamed statistics: mean, per-dimension sample variance, row-norm mean / min / max and half-octave histogram, and per token class the row count, mean norm and mean vector |
| `<site>.cov.f64` | the `dim x dim` sample covariance (n - 1), row-major little-endian f64. Only for sites up to `covariance_max_dim` wide (default 2048: `logits` at 16k would need 2 GiB) |
| `meta.json` | model ID and SHA-256, quant plan, `exact`, top-k, the sites (name, dim, files, rows) and the spec |

`Store::open(dir)` reads `meta.json`; `Store::rows(site)` is a streaming reader (1 MiB
buffer) with `seek` / `read_into`; `Store::row(site, r)` reads one row. No function loads a
whole site: scans go chunk by chunk, samples seek. `capture::write_store` builds a store from
rows already in memory (imports, tests).

`estimate_bytes` counts rows exactly and bounds the disk use from above (within 2x in the
tests). Its `ram_bytes` is one session per worker, the rows the workers may hold ahead of
the writer, a megabyte of write buffer per site and the covariance accumulators. The
`latent_capture` op books that figure with the memory governor for as long as it runs:
the sessions as sessions, the rest as a `capture` reservation
([resources-policy.md](resources-policy.md)). One million rows of a 320-wide site are 1.28 GB per site, more than the resident
weights of all four real models, which is why the estimate exists.

Token classes need no tokenizer: they follow the fixed LNKT layout. `control` = 0..=5 and
25..=31, `card` = 6..=9 and 23 (`[U:` `|B:` `|M:` `]` `|E:`), `action` = 10..=22 and 24
(Lain's tags), `byte` = 32..288, `merged` = 288 and up.

## Statistics (`lain-eval/latent-stats/v1`)

`stats::run(&store, &StatsSpec, ..)`, per site: mean / min / max row norm and the histogram;
norm of the mean; total variance; participation ratio `(sum λ)² / sum λ²` (computed as
`trace² / ‖C‖_F²`, no decomposition needed); share of the variance on the first principal
axis and the top eigenvalues; mean pairwise cosine over a seeded sample of rows (anisotropy);
dead dimensions (variance exactly zero) and near-constant ones (below `near_constant_rel` x
the median variance); and per token class the row count, mean norm, cosine of the class mean
to the overall mean and the distance between them. `norm_growth` lists the mean norm along
the residual stream (`embed`, `resid_post.0`, …) with the ratio to the previous site.

## Projection (`lain-eval/latent-pca/v1`)

`project::run(&store, &ProjectSpec, ..)`: PCA from the stored covariance with a cyclic
Jacobi eigensolver in `project.rs` (`jacobi_eigh`, f64; about 0.7 s for `d = 320`, and cubic
in `d`, so a 1280-wide hidden layer takes on the order of a minute). Returns every
eigenvalue, `explained` and `components` (`[k][d]`, unit vectors, sign fixed so the largest
entry is positive), and `points`: a seeded sample of rows centred on the store mean and
projected on the first two components, each with its row, token, class, document and position.

## Neighbours (`lain-eval/latent-neighbors/v1`)

`neighbors::run(model, store, &NeighborSpec, ..)`. Scores are computed in f64; ties go to
the lower index.

- **Embedding space** (`{"space": "embedding", "projected": false}`): cosine or dot top-k
  among the token embedding rows, for a token or a vector, in the FP32 or the QAT weight set
  (`quant`, its `emb` component). For a factorized embedding, `projected: false` is the
  factor space (`emb_factor_dim` wide) and `projected: true` the residual-width vectors after
  `emb_proj`, i.e. what the `embed` site carries (with the BF8 rounding of the projection's
  input in a BF8 plan).
- **Store space** (`{"space": "store", "site": "resid_post.9"}`): brute-force scan of the
  stored rows for a stored row, a vector, or a fresh prompt's activation at the same site
  (`Query::Prompt`, run under the store's plan and top-k; an extended site is read the same
  way).

## Directions (`lain-eval/latent-direction/v1`)

`direction::run(model, store, &DirectionSpec, ..)`: a weighted sum of terms, so `a - b + c`
is three terms with weights `+1, -1, +1`. Terms are token embeddings (embedding space),
stored rows, class means, the overall mean (store space) or given vectors. The report has
the vector and its norm, its neighbours in the same space, the logit-lens reading (highest
and lowest tokens of `Model::unembed`, or `Model::classify` for `final_norm`) when the vector
is residual-width at a stream site, and for a store the histogram, mean and standard
deviation of every stored row projected on the unit vector.

With `write_vector` the result is saved as a steer-vector file, the format the neuron
steerer reads:

```json
{"schema": "lain-eval/steer-vector/v1", "model_sha256": "…", "site": "resid_post.4",
 "dim": 320, "vector": [ … ], "norm": 3.2, "source": { "kind": "latent-direction", "terms": [ … ] }}
```

A direction over a store of `head_out.L.H` rows is written at that site (`head_dim` wide;
the steerer adds it to the head's output), though the logit lens does not read it. A vector
that is neither residual-width at a probe site nor a head output (the factor space of a
factorized embedding, a hidden-activation store) cannot be a steer vector and the write is
refused. Nothing is written without `write_vector`.

## What is checked, and against what

`tools/gen_latent_fixtures.py <models root>` (torch; the reference is
`<models root>/reference/lain_model.py`, the tiny models are this crate's fixtures) writes
`tests/fixtures/latent/<model>.safetensors` for `tiny-l1`, `tiny-qknorm-embfactor-sf`
(factorized embedding) and `tiny-moe-nobias`, FP32, six documents, 312 positions:

- **Capture**: forward hooks give the layer-0 input (`embed`), every block output
  (`resid_post.L`) and the final norm. `tests/latent.rs` holds every row to 1e-5 of the
  site's rms (worst 6.9e-6). This also pins the site names.
- **PCA**: `torch.cov` (n - 1) and `torch.linalg.eigh` on the last block output.
  Covariance to 1e-4 of its largest entry, eigenvalues to 1e-4 relative (worst 6.9e-7), and
  components up to sign with `|cos| > 0.999` wherever both neighbouring eigenvalues differ
  by more than 1 %.
- **Neighbours**: index lists equal to a stable descending sort in torch (ties to the lower
  index): cosine and dot among embedding rows, in factor space and after `emb_proj`, and
  among the stored rows of the last block output (64 lists).

Checked in Rust on constructed data: the eigensolver (`A v = λ v`, orthonormality, trace),
every statistic (variances, dead and near-constant dimensions, participation ratio, top
share, anisotropy, class split, norm growth), the position rules and windowing, the seeded
sample, the byte estimate, cancellation, and the direction arithmetic with its steer-vector
file. A capture is byte-identical for 1 and 8 threads, in FP32 and in N64-QAT.

Not checked against the reference by this package: captures in a QAT plan (deterministic,
but only exact up to the first rounding flip), `ffn_hidden` / `anchor_hidden` / `attn_out` /
`router` / `logits` stores and stores of the extended sites (the engine's own probe tests
cover those sites: `tests/probe.rs` compares the captures of `head_out`, `ffn_gained` and
`expert_gates` with the reference in FP32 and `sparse_mask` exactly, `expert_gates` against
the reference's rule written out in the generator, not a hook), and the projected embedding
space under BF8 rounding. `tests/latent.rs` holds every stored row of an extended site to
the bits of a direct probe capture; that is an engine-side check, not a torch one. The
explorer makes no edits, so its reports carry no `unchecked_edits`.

Stored files: `tests/fixtures/latent/store-v1` is a store written before the tools shared
the engine's parser (and `tests/fixtures/steer/vectors-v1` the vector files of that time).
It opens and reads through every accessor, and the same capture today writes the same files
(`meta.json` apart from the tool version; the test holds the float payloads to 1e-5, and on
the machine that wrote the store they are the same bytes). The store was captured from
`tiny-l1` over three token documents with `PositionRule::Last`; `tests/latent.rs` has the
documents and the spec.

## Limits

- The reservoir keys every candidate position up front: 16 bytes per token of the corpus.
- The index is held in memory by the functions that label rows (12 bytes per row).
- The covariance is accumulated as a `d x d` f64 sum per site: 0.8 MB at `d = 320`, 13 MB at
  1280, and skipped above `covariance_max_dim`. Without it a site has statistics and
  neighbours but no PCA, participation ratio or eigenvalue share.
- Rows from window restarts of a long document have less context than their position
  suggests; the index keeps the absolute position.
