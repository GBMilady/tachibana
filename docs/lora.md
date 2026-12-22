# LNLR adapter inference

`crates/tachibana-core/src/lora.rs` loads Cart-LoRA adapters and
`crates/tachibana-core/src/model.rs` applies them inside `Session::step` (re-exported
from `tachibana::lora` and `tachibana::model`), where the reference model applies them. An
adapter is attached to a
session, never to a model: the base weights stay shared by every session, any number of
adapters can be loaded, each session has at most one active, and it can be switched
between turns. The LNLR wire format is read, never written or altered.

Headless, the same thing is the four adapter ops and the `adapter` / `adapter_scale`
arguments of `generate`, `score`, `compare`, `chat_open` and `chat_edit`:
[Operations](#operations) below, and the tables in [mcp.md](mcp.md#cart-lora-adapters).

## Where this comes from

Paths are relative to the models root (`reference/`) and to the two external companion
repositories of the family (`Lain-Language-Model/`, `SeriaLLM-Experiments-LaiN64/` —
training and cartridge repositories, not distributed with this crate).
Line numbers are those of the working trees as read on 2026-12-07. `Lain-Language-Model`
had uncommitted changes to `src/lain_lora.c` and `src/lain_lora.h` at that time (on top
of commit `966f4b6`); the citations and the C harness fixtures are from that state. Those
uncommitted changes are exactly the runtime intensity (`lain_lora_set_scale` /
`lain_lora_get_scale`, the `scale` factor in `lain_lora_apply`): `Session::set_adapter_scale`
mirrors a cartridge feature that is not committed yet. At the default scale 1.0 nothing
depends on it.

| What | Where |
|---|---|
| The LoRA forward: `out = F.linear(x, w_q) + F.linear(F.linear(x, A), B) * (alpha / rank)`, with `x` already BF8-rounded when the linear rounds its input, and `A` / `B` never quantized | `reference/lain_model.py:766-786` (`QatLoraLinear.forward`; state at `744-747`, per-linear `attach_lora` at `750-757`) |
| Which linears a target names: `q,k,v,o` are `attn.wq/wk/wv/wo`; `w1,w2,w3` are `blk.ffn` in a dense block, else `blk.moe.shared` (never the anchor spine, never a routed expert); the base is frozen | `reference/lain_model.py:1369-1392` (`LainModel.attach_lora`) |
| Exported key names `layers.{i}.{q,k,v,o,w1,w2,w3}.lora_{A,B}` | `reference/lain_model.py:1512-1529` (`export_lnlr_state_dict`) |
| The LoRA training stage: reads the bank from `lora_registry.json`, keeps the base in full QAT (`set_qat(q4=True, ...)`) so the delta compensates the 4-bit base, attaches, trains, exports with `--hidden-dim` = `shared_hidden_dim` for MoE models, else `hidden_dim` | `Lain-Language-Model/tools/train/train_lain.py:1093-1106` (`run_lora`: registry at `1094`, QAT at `1102`, `attach_lora` at `1106`), `1147-1166` (`export_lnlr_state_dict` and the `export-lnlr.py` call) |
| The exporter: key lookup, matrix packing per format, header, the scratch-size refusal | `Lain-Language-Model/tools/export-lnlr.py:376-406` (`_candidate_keys`, `_lookup_ab`), `302-348` (`pack_matrix`), `215-247` (`pack_header`), `173-201` (`validate`, `SCRATCH_MAX` at `48`) |
| LNLR v1 layout (160-byte big-endian header, payload order, FP32 / INT8 / Q4_0 matrices) and limits (`MAX_RANK 32`, `MAX_LAYERS 32`, `SCRATCH_MAX 262144`, `MAX_BANKS 16`) | `Lain-Language-Model/src/lain_lora.h:8-47`, `52-59` |
| The cartridge decoder and apply: header checks, target dimensions, `out += gain * scale * B (A x)`, skipped when the effective gain is 0 | `Lain-Language-Model/src/lain_lora.c:110-150` (`parse_header`), `62-84` (`target_dims`), `450-510` (`matvec_add`, `lain_lora_apply`), `265-271` (`lain_lora_set_scale`, clamp to `[0, 2]`) |
| Where the cartridge model calls it | `Lain-Language-Model/src/lain_arch.c:502-511` (SwiGLU `w1`, `w3`, `w2`), `601-669` (`q`, `k`, `v`, `o`) |
| Routing: bank compatibility, keyword match, score, the per-turn pick | `Lain-Language-Model/src/lain_lora.c:325-335` (`lain_lora_bank_compatible`), `337-359` (`prompt_has`), `361-378` (`lain_lora_score`), `397-441` (`lain_lora_route_turn`) |
| The game's call, once per user turn, with the bond state `rel_aff`, `rel_trust`, `rel_play`, `rel_wired` | `SeriaLLM-Experiments-LaiN64/src/chat/chat_engine.c:707-716` |
| The 16 banks: `slot, id, filename, name, domain_tag, keywords, aff_min, aff_max, wired_min, rank, alpha, targets, weight_fmt, role` | `Lain-Language-Model/tools/train/lora_registry.json` |

## Loading

```rust
use tachibana::lora::{Adapter, Registry};
let a = Arc::new(Adapter::load(path)?);          // LNLR image (by magic) or safetensors
a.compatible(&model.cfg)?;                       // also checked by Session::set_adapter
```

- `Adapter::from_lnlr(bytes)`: an LNLR v1 image. Refused: short header, wrong magic or
  version, rank or layer count of 0 or over 32, an empty or unknown target mask or weight
  format, a payload whose size is not what the header implies, a CRC mismatch.
- `Adapter::from_safetensors(bytes, default_name, alpha, n_layers)`: a state dict with the
  exported names, or the reference module names (`layers.{i}.attn.wq.lora_A`,
  `layers.{i}.ffn.w1.lora_A`, `layers.{i}.moe.shared.w1.lora_A`). The rank comes from the
  shapes; `alpha` from the argument, else the file's `alpha` / `lora_alpha` metadata.
  Routing fields come from the metadata when present. Refused: an `A` without its `B`,
  ranks or widths that differ between matrices or layers, a target present in some layers
  only, no LoRA tensors.
- `Adapter` fields mirror the header: `name`, `domain_tag`, `keywords`, `aff_min`,
  `aff_max`, `wired_min`, `n_layers`, `dim`, `kv_dim`, `hidden_dim`, `rank`, `target_mask`,
  `alpha`, `weight_fmt`. `targets()`, `has_target(t)`, `gain()` (`alpha / rank`),
  `matrices(layer, target)` (dequantized `A`, `B`), `resident_bytes()`,
  `payload_bytes(fmt)` (what the bank costs in the cartridge's scratch buffer).
- `Adapter::compatible(cfg)` is `lain_lora_bank_compatible` (layers, `dim`; `kv_dim` for
  K / V; the hidden width of the dense FFN or the MoE shared expert for W1 / W2 / W3), plus
  `w3` only on SwiGLU models.

INT8 and Q4_0 images are dequantized on load, so the engine computes with the same matrix
values the cartridge decodes; only the order of the floating-point sums differs.

## Applying

```rust
let mut s = Session::new(model.clone(), QuantMode::N64);
s.set_adapter(Some(a.clone()))?;       // resets the session when the adapter changes
s.set_adapter_scale(1.5);              // lain_lora_set_scale: [0, 2], 0 bypasses
s.set_adapter(None)?;                  // back to the base model
```

Per adapted linear, `out += (alpha / rank) * scale * B (A x)`, right after the base
linear, with exactly the input the base linear read:

| Target | Linear | Input `x` | Then |
|---|---|---|---|
| `q`, `k`, `v` | `wq`, `wk`, `wv` | the attention norm's output, BF8-rounded in BF8 plans | QK-norm, value residual, RoPE, KV rounding, the cache |
| `o` | `wo` | the concatenated head outputs, BF8-rounded in BF8 plans | `AttnOut` |
| `w1` (`w3`) | the dense main FFN's up-projection, or the MoE shared expert's | the FFN norm's output, BF8-rounded in BF8 plans (SwiGLU linears never round) | the activation |
| `w2` | its down-projection | the hidden activation after `expert_gain`, BF8-rounded in BF8 plans | `FfnOut` |

The adapter's own matrices are FP32 in every plan (the reference never fake-quants
them). The anchor spine and routed experts are never adapted. A delta that is exactly zero
leaves the output bit-identical, so a zero adapter, a zero scale and no adapter are the
same run.

- `Session::set_adapter(Option<Arc<Adapter>>)` checks `compatible`, and resets the session
  when the adapter changes: cached K / V were computed under the other one, and the
  cartridge likewise drops its KV session when the routed bank changes. Setting the same
  adapter again keeps the turn.
- `Session::set_adapter_keep_cache(..)` swaps without clearing: the adapter starts or
  stops acting at the next position on top of the prefix as cached. That is an experiment,
  not something the cartridge does.
- `Session::set_adapter_scale(f32)` / `adapter_scale()`; `Session::adapter()`.
- `ExtSite::LoraDelta(layer, target)` is the delta at one linear (`target` indexes
  `LORA_TARGETS`; label `lora_delta.L.w2`), visited when an adapter with that target is
  attached. It can be captured (`Probe::capture_ext`, `Trace::get_ext`: what the adapter
  writes, per layer and linear) and edited (`Edit::ext(site, EditOp::..)`: zeroing every
  delta gives the base model bit for bit; scaling one layer's delta is a per-layer
  intensity). It is an extended site (`docs/engine-probes.md`), so it is in neither
  `Site::all` nor `ExtSite::all`.

## Routing

```rust
let reg = Registry::load(registry_json_path)?;             // a path the caller gives
if let Some((bank, score)) = reg.route(prompt, affinity, wired_sync) { .. }
```

`lora::route(&[RouteBank], prompt, affinity, wired_sync) -> Option<Routed { index, score }>`
is `lain_lora_route_turn` in AUTO mode as a pure function. A bank scores +10 for each of
its keywords found in the prompt, +6 when `aff_min <= affinity <= aff_max` (the bond
gate), +5 when `wired_sync >= wired_min`. The highest positive score wins, the lowest slot
on a tie, and no bank scoring above 0 means the base model. Trust and playfulness are
passed by the game and ignored by the v1 score. Keywords are comma-separated, matched
without case, and a keyword that starts with a letter or digit must start a word ("wire"
hits "Wired" and "re-wired", not "rewired"). `lora::score(..)` and `lora::keyword_hit(..)`
are the pieces; `Adapter::route_bank(Some(cfg))` and `BankMeta::route_bank()` build the
inputs (an adapter that does not fit the model is not eligible).

Not modelled: MANUAL mode (pick a bank yourself with `set_adapter`), and the fallback to
the next-best bank when the chosen one fails its CRC at load time (here a bad image is
refused when it is loaded, before routing).

## Operations

`src/ops/lora_ops.rs` puts the library behind the ops registry, so the CLI and
`tachibana mcp` have it. Nothing there computes a delta: it loads, books, attaches
and labels.

```bash
tachibana adapter_load --path bank.lnlr --model <id> --json
tachibana call compare '{"a": {"model": "<id>"}, "b": {"model": "<id>", "adapter": "bank.lnlr"}, "prompt": "The Wired is", "seed": 5}' --json
tachibana call score '{"model": "<id>", "text": "…", "adapter": "bank.lnlr", "adapter_scale": 0.5}' --json
```

| Op | What it does |
|---|---|
| `adapter_load {path, model?}` | Reads the file (`Adapter::from_lnlr` by magic, else `from_safetensors`), reserves it with the memory governor, keeps it. With `model`, an adapter that does not fit is refused and not kept. |
| `adapters {model?}` | The loaded adapters in load order, each with its header, resident bytes, users, reservation, scratch fit, and with `model` whether it fits. |
| `adapter_unload {path}` / `{all: true}` | Drops adapters nobody holds; one in use stays and is listed under `in_use`. |
| `adapter_route {prompt, affinity?, wired_sync?, session_id?, registry?, model?, ood_gate?}` | `lora::route` over the loaded adapters (index = load order) or over a registry file, with every bank's score, keyword hits, gates, and optional hypersphere cosine OOD rejection gate (`ood_gate`). A pure report. |
| `xray_lora {adapters, reference?, energy?}` | Matrix-free factored QR-SVD spectral forensics over LNLR/PEFT/rsLoRA/inline adapters, N64 `SCRATCH_MAX` cartridge budgets, pairwise bank overlap matrix, and FP32-vs-packed quantization damage. |
| `adapter`, `adapter_scale` on `generate`, `score`, `compare` (also per side), `chat_open`, `chat_edit {op: "set_adapter"}` | `Session::set_adapter` and `set_adapter_scale` on the session the op runs. |

- **Key and memory.** An adapter is keyed by the canonical path of its file. Loading
  reserves `Kind::Adapter` under that key: before the file is parsed the plan books eight
  times its size (a state dict and an FP32 payload dequantize to their own size, INT8 to
  under 4x, Q4_0 to at most 6.4x) plus the file as a load buffer; once loaded the entry is
  set to `Adapter::resident_bytes()`, the buffer is released and the entry is marked
  resident. `resources` shows it; `adapter_unload` takes it off, and the books are what
  they were. A file that changed on disk (modification time or size) is loaded again the
  next time it is named; a chat session still holding the old adapter keeps it, and that
  copy is then no longer on the books. No test runs this path. The memory guard applies
  as to any load (`mem_guard`, [resources-policy.md](resources-policy.md)).
- **An `adapter` argument loads on demand** and the adapter stays loaded, as `model` does
  with the model cache. Several sides naming one file share one loaded adapter.
- **The scratch limit is reported, not enforced.** Every loaded adapter carries `scratch
  {limit_bytes: 262144, payload_bytes {fp32, int8, q4_0}, fits {…}, as_loaded {weight_fmt,
  payload_bytes, fits}, note?}` from `Adapter::payload_bytes`, and every result computed
  under one carries the `as_loaded` figures. An adapter over the limit loads and runs; the
  note says the cartridge could not route it. For an LNLR image `payload_bytes` in its
  own format is the file size minus the 160-byte header.
- **`reference_checked`.** Every result computed under an adapter says whether such a run
  was compared with the PyTorch reference, and why not when it was not:

  | Adapter as loaded | `adapter_scale` | `reference_checked` |
  |---|---|---|
  | FP32 matrices (a state dict, an FP32 image) | 1 | `true`: the runs of `tests/lora.rs`, FP32 and full QAT |
  | FP32 matrices | 0 | `true`: the base model bit for bit |
  | FP32 matrices | anything else | `false`: the reference has no runtime intensity |
  | INT8 or Q4_0 payload | any | `false`: no PyTorch reference; checked against the C decoder only |

  The field is about the adapter. It does not vouch for the base model's variant: the
  `qat_sim` case of one real model is the known open item of `verify`.
- **Named errors.** `adapter_incompatible` is `Adapter::compatible`'s refusal (layers,
  `dim`, `kv_dim`, the hidden width of the W1 / W2 / W3 target, `w3` without SwiGLU),
  raised before the session the adapter is for steps; `adapter_invalid` is a file the
  loader refuses (`lora_ops::AdapterError`, `lora_ops::adapter_error(&e)`). The name
  starts the message. `compare` checks every side before any side generates. The `models`
  forms of `generate` and `score` run each side on its own thread and each side checks
  its own adapter, so the call fails as a whole when one is refused, but another side may
  already have run. An adapter that a refused call loaded only to find it does not fit is
  dropped again; one that fit a side stays loaded.
- **`adapter_scale`** must be within 0..=2. The engine clamps to that range as the
  cartridge does; the ops refuse a value outside it instead of clamping out of sight.
- **Generation.** `gen::run` builds its own sessions and `gen::Side` has no adapter, so
  adapted sides run through `lora_ops::run_lockstep`, the same loop with
  `Session::set_adapter` after the session is made. A call without an adapter still goes
  through `gen::run`. `tests/ops_lora.rs` holds the two together: a run under an adapter
  at intensity 0 is the `gen::run` result token for token.
- **Chat.** `chat::run_turn_adapted` is `chat::run_turn` under an adapter and an
  intensity. Both are part of what the cached K / V were computed under, like the quant
  mode and the top-k: when either differs from the previous turn's the KV session starts
  empty, and the record of which token sits at which position is cleared with it, so the
  next turn never takes a common prefix against positions computed under another adapter
  (`Session::set_adapter_scale` alone keeps the cache; that mid-prefix behaviour and
  `set_adapter_keep_cache` are not exposed as ops). The turn records its adapter in
  `TurnCapture::adapter` and in a log line. Scripted turns generate nothing, so no
  adapter acts on them.
- **Flag records.** Text generated under an adapter is recorded as such: `generate
  {record: true, adapter}` puts `adapter {name, sha256, source, weight_fmt, scale,
  reference_checked}` in the `GenerationRecord`, and `chat_flag` records the adapter of
  every turn it captures (each turn its own, so a change of adapter or intensity between
  turns is kept), with the adapters of the earlier replies in each prompt. The training
  exports carry them per row. `docs/flag.md` ("The adapter") has the fields.
- **Session files.** The chat session-file format is frozen and has no adapter field, so
  `chat_save` does not write the adapter and says so (`adapter_saved: false`,
  `adapter_left_out`). `chat_load` opens on the base model. The log line `#N adapter:
  <name> (<fmt>, scale s, sha256 <64 hex>)` of a turn is the trace a file keeps (the
  whole file hash: `chat_flag {session_file}` reads the turn's adapter back from it, and
  marks it `from_log`).
- **Routing.** `adapter_route` is `lora::route` with the bond state given, or read from a
  chat session. It attaches nothing: the cartridge's per-turn AUTO routing of a chat is
  not simulated (attach the routed bank yourself with `set_adapter`).

Not wired: an adapter on `chat_script`, `chat_load`, `eval`, `bench` and the wrapped
library tools, the `lora_delta` site in the tracing ops, and an adapter picker in the TUI
(so the TUI's own generations never run under one, and its flag records name none).

`tests/ops_lora.rs` and `tests/mcp.rs` check the ops, on the hermetic root whose
`tiny-dense` is the `tiny-l1` model of the fixtures:

- `score {ids}` on the reference's own 40 tokens, FP32: each of the 39 next-token
  log-probabilities is the one the reference's logits give, without the adapter
  (`base_fp32`) and with it (`lora_fp32`, from the state dict and from the FP32 image),
  within 2e-3 (a logit error under the engine's 1e-3 moves a log-probability by less than
  twice that); N64-QAT strictly at the first position, as `tests/lora.rs` holds it. No op
  returns logits, so this is their projection on the next token, position by position;
- `generate` with and without the adapter, the same seed: the first token's log-probability,
  entropy and rank are those of a session the adapter was attached to by hand;
- an INT8, a Q4_0 and a scaled run are computed and say `reference_checked: false`;
- the books: one `Kind::Adapter` entry keyed by the path at `resident_bytes()`, one entry
  for four sides naming one file, an adapter held by a chat session is not unloaded, and
  after `adapter_unload` the reservations and totals equal those before the load;
- the scratch figures against the file sizes of all thirteen images, and the two real
  all-target adapters loading over the limit with the note;
- `adapter_incompatible` on every op that takes an adapter (`generate`, `score`,
  `compare`, the `models` form, `chat_open`, `chat_edit` with `set_adapter` and with
  `set_model`, `adapter_load {model}`), `adapter_invalid` on `adapter_load` and
  `generate`, and that a refused load, open or model switch leaves nothing behind;
- `adapter_route` against the scores the cartridge's `lain_lora_score` recorded beside
  the image, and against `Registry::route` on a registry file;
- the KV session across changes of adapter and intensity: no reuse, and the turn equals
  the one a fresh session gives;
- flag records: `generate {record: true, adapter}` records name, file hash, source,
  payload format, intensity and `reference_checked` (and nothing on the base model);
  `chat_flag` on a conversation run under the FP32 image, the base model, the INT8 image
  and the FP32 image at half intensity records each turn's own in all three scopes and
  from the saved session file; the export rows carry them.

## What is verified, and against what

`tools/gen_lora_fixtures.py <models root> --training-repo <Lain-Language-Model>`
(training repository, not distributed with this crate) attaches
random non-zero rank-4 adapters (every target the model has) with the reference's own
`attach_lora`, on four tiny models (dense ReLU², BF8 + QK-norm + factorized embedding,
MoE with a shared expert, SwiGLU) and two real models, dumps logits with and without the
adapter in FP32 and in full QAT, and the layer-0 delta of every adapted linear. It then
runs the real `export-lnlr.py` on each state dict. `tools/gen_lora_c_fixture.sh
<Lain-Language-Model/src>` (training repository, not distributed with this crate) compiles
`tools/lora_harness.c` against the real `lain_lora.c`
and records what the cartridge code decodes and computes from each image.
`tests/lora.rs` compares:

- logits with the adapter against the reference. FP32: MAE < 1e-4 and max error < 1e-3
  in logit units at every dumped position (worst MAE 4.7e-6 of the reference's rms). Full
  QAT: prefix-exact in the sense of `tests/parity.rs`, strict at the first position and
  bounded after the first rounding flip. The strict prefix is every dumped position on
  three tiny models and on `A10-R2C-k4-MoE`, 3 of 4 on `A10-R2F-8L-Wide1600` (MAE 4.6e-4
  at the last), and 15 of 40 on the BF8 tiny model, where the base model without an
  adapter holds for 12: the spread is the base model's, not the adapter's;
- `LoraDelta(0, t)` against the reference's `F.linear(F.linear(x, A), B) * alpha / rank`
  for every target, every position;
- a zero-`B` adapter, a zero scale and no adapter: bit-identical, FP32 and N64;
- every LNLR image (FP32, INT8, Q4_0) against the cartridge decoder: all header fields,
  that the cartridge accepts and activates it, `lain_lora_score` on three turns, and
  `lain_lora_apply` for every layer and target (worst 6e-7);
- the FP32 image gives the same logits as the state dict, bit for bit;
- the loader refusals above, and that a refused adapter leaves the session untouched;
- per-session attach, switch, removal, the scale clamp, the mid-turn attach, the delta
  site, and the routing rule (also on the training repo's registry when
  `$LAIN_LORA_REGISTRY` names it).

What the reference could not confirm:

- The cartridge's forward pass with an adapter (`lain_arch.c`) is not run here; only
  `lain_lora_apply` itself is. Whether `lain_arch.c` hands it the same input as the
  reference in BF8 models is a question for the cartridge parity tests.
- A follow-up for the cartridge side, observed while reading and not acted on: the only
  callers of `lain_lora_apply` in `Lain-Language-Model/src` and
  `SeriaLLM-Experiments-LaiN64/src` (external training and cartridge repositories, not
  distributed with this crate) are in `lain_arch.c`, whose FFN is `swiglu()`
  (`497-512`). The reference and the trainer attach `w1` / `w2` on ReLU² models and on the
  MoE shared expert; no cartridge path applying those was found.
- INT8 / Q4_0 adapters have no PyTorch reference (training always exports from FP32
  matrices); they are checked against the C decoder, and their effect on the logits is
  only bounded (INT8 moves the logits by 1 to 4 % of the adapter's whole effect on the
  tiny models, Q4_0 by 17 to 33 %).
- MoE models without a shared expert have no W1 / W2 target in the reference
  (`attach_lora` finds no FFN); such an adapter is refused by the hidden-width check.

## A finding: the scratch limit and all-target adapters

A bank's payload must fit `LAIN_LORA_SCRATCH_MAX` = 262,144 bytes and the exporter refuses
one that does not. A rank-4 adapter on every target of `A10-R2C-k4-MoE` is 167,360 bytes
of payload in INT8 (a 167,520-byte image with its 160-byte header) but over the limit in
FP32 and Q4_0; on `A10-R2F-8L-Wide1600` it is 275,200 bytes of payload even in INT8.
`Adapter::payload_bytes(fmt)` gives the figure before exporting, and `adapter_load` /
`adapters` report it for all three formats beside the limit (`scratch`). The engine itself
has no such limit: a state-dict adapter of any size runs, and the two real-model
fixtures above are state dicts for that reason.
