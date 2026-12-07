# The LAB view

The fifth view of the TUI (`5`, the **LAB** tab, or *Go to Lab* in the F1 menu) is one
generic front end for every operation in `ops::OPS` ([mcp.md](mcp.md)): the eval suite, the
precision suite, bulk generation and distillation, model diff, the checkpoint watcher, the
chat lab, RL, the corpus stager, residual tracing, the neuron steerer, the latent explorer,
the Cart-LoRA adapter ops, the flag ops, and the plain operations (`generate`, `score`,
`bench`, the governor's own ops).

There is no view per tool. The view reads the registry at run time: an op added to
`ops::OPS` is listed, gets a form from its `inputSchema`, runs, and has its result drawn,
without a change here. The view implements no tool logic; it only calls ops.

```
┌ OPS ──────────┐┌ ARGUMENTS trace_lens sync ──┐┌ RESULT ───────────────────────────┐
│ /trace▏       ││▾ arguments {4}              ││ lens  json                        │
│ TRACE         ││    model* tiny-dense  model ││ model … quant FP32                │
│  trace_lens   ││    text   The Wired   text  ││            0 <|… 1 The 2 ·W …     │
│  trace_dla    ││    spec   {"k": 5}    json  ││ embed      …                      │
│  trace_attn   ││    mem_guard enforce 1 of 3 ││ resid_mid.0 …                     │
│  trace_patch  │├ JOBS 1 live / 3 ────────────┤│ …                                 │
│               ││ bench  running ██░░ 2/6  3s ││ embed × 0  -6.74                  │
└───────────────┘└─────────────────────────────┘└───────────────────────────────────┘
 ^R run  ^S save form  ^O load form  ^E raw JSON  ^P open result      MEM enforce · …
```

`Tab` / `Shift-Tab` cycle the four panes (ops, form, result, jobs); a click focuses the pane
under the pointer; the wheel moves what is under it. `1`–`4` go to the other views from any
pane that is not a text box.

## Op browser

Every op, grouped as [mcp.md](mcp.md) groups them: the operations, the wrapped library
tools (split by the tool's doc: eval suite, precision, bulk · distill, model diff · watch,
chat lab, RL, corpus, trace, steer, latent), the Cart-LoRA adapter ops under ADAPTERS
(`adapter_load`, `adapters`, `adapter_unload`, `adapter_route`), and the memory governor.
An op that fits none of the name rules is listed under OTHER TOOLS (today the flag ops
other than `chat_flag`, which the `chat_` rule puts under CHAT LAB). Job ops are tagged
`job`.

Typing filters (lowercase letters and `_`; `Backspace` deletes, `Esc` clears): first by op
name, and by summary when no name matches. `↑ ↓` (PgUp, PgDn, Home, End, the wheel, a
click) select. Selecting an op shows its summary and, in the result panel's `json` tab, the
argument schema the form is built from. `Enter` goes to the form.

## Argument form

Built from `ops::op_schema(op)` every time an op is selected (so it follows the registry),
with what was typed for that op loaded back.

| Schema | Field | Enter / click on the selected row |
|---|---|---|
| `string` | text | edit in the box under the form |
| `string` named `model` / `*_model` | model picker | the model list; the last row types an ID or a directory |
| array of strings named `models` / `*_models` | multi-select model picker | `Space` toggles, `Enter` closes; any number |
| `string` named `path`, `file`, `dir`, `store`, `out_dir`, `ledger`, `*_path`, `*_file`, `*_dir` …, or described as "A path: …" | path | edit; `Tab` completes files and directories from the file system; `b` (or `↓` while typing, or a right click) opens the [directory browser](#directory-browser) |
| `integer`, `number` | number (the range is shown) | edit; an integer stays a JSON integer |
| `boolean` | toggle | flips |
| `enum` (a `null` choice included) | choice | next; `←` or a right click: previous |
| `object` with `properties` | group | folds / unfolds; required fields first |
| `array` | list | folds; `+` adds an item, `Del` removes the selected one |
| `array` of `number` / `integer` | numbers | edit as one line: `-2, 0, 2`, `1 2 3`, or a range with both ends, `-4..4 step 2` (step 1 when left out). `Space` shows the items |
| `array` whose items are an `enum` | choices | steps through every choice, then each choice alone; `←`: the other way. `Space` shows the items; other sets are built item by item with `+` |
| `anyOf` / `oneOf` of objects that share a single-value `enum` property (a tagged union: `kind`, `term`, …) | variant | a group: the tag as a choice, then the fields of the shape it names. Changing the tag swaps the fields; a field both shapes have keeps its value |
| `array` of such variants that each have a numeric `weight` | a-b+c | edit as one line, `token:5 - token:9 + 2*token:12` (see below); each term is a variant group under it as well |
| any other union, a map, `$ref`, `allOf`, an object without `properties` | raw JSON | edit as JSON (a union with `string` takes plain text too) |

- A required field is marked `*`; an empty one is named in the status line and nothing
  runs. An optional field that is not set is left out of the arguments: nothing is sent as
  `null` or `""`. An optional group nobody touched is left out whatever it would require.
- A schema `default` is shown dimmed and is not sent until the field is set. `Del` puts a
  field back to its default (unset). A list is the exception: one whose default has items
  (`quants`, `stop`) is sent with them once the group it is in is sent.
- **Raw JSON fallback.** `Ctrl-E` switches the selected field between its generated form
  and raw JSON; on the first row it switches the whole argument object. Going back parses
  the JSON into the fields; what a field cannot hold stays raw, and a key the schema does
  not list is kept as an extra raw field. This is how a wrapped tool's `spec` is edited
  while its schema is a loose object, and it keeps working when the schema becomes richer.
- The selected row's keys are named in blue over its description when `Enter` is more than
  typing a value.
- **A sweep's scales and modes.** `steer_sweep` takes `spec.scales` (numbers) and
  `spec.quants` (`fp32`, `n64`): the first is a numbers row (`-4..4 step 2`), the second a
  choices row that `Enter` steps through `fp32 + n64` → `fp32` → `n64`. The op has no other
  variant parameter; `steer_apply` and `neuron_edit` have the same `quants` row.
- **`a - b + c`.** `latent_direction` takes `spec.terms`, a list of signed terms. On that
  row `Enter` edits the whole sum as one line: terms joined by `+` and `-`, each a tag and,
  after `:`, the value of the field its shape requires (`token:5`, `row:12`,
  `class_mean:action`, `vector:[0.1, -2]`; `mean` takes none), with an optional weight in
  front (`2*token:5`). A tag may be cut to a prefix no other tag has (`tok:5`). Every term is
  sent with its weight written out: `a - b + c` is weights `1, -1, 1`. A line that cannot be
  read changes nothing: the status line says which term, and the box stays open. The sum
  can go on to the steer ops: `spec.write_vector` (a path field) writes it as the
  steer-vector file `steer_apply` and `steer_sweep` read as `vector_path`.
  The rule is the schema's shape (a list of tagged variants with a `weight`), not the op.
- **Save / load.** `Ctrl-S` writes `{"schema": "lain-eval/lab-form/v1", "op", "arguments"}`
  to the path typed (the box offers a file under the system temp directory); `Ctrl-O` loads
  one, selects its op and fills the form. A bare argument object loads into the current op.

### Directory browser

`b` on a path row (or a right click on it), and `↓` in any box that holds a path (a path
field being typed, the save / load / open boxes), open a list of one directory:

```
┌ BROWSE out_dir ────────────────────────────┐
│…/LainModels/reports                        │
│✓ use this directory                        │
│↑ ../                                       │
│▸ latent/                                   │
│▸ sweeps/                                   │
│  result.json                               │
│Enter open · Space pick · ← up · . dotfiles…│
└────────────────────────────────────────────┘
```

- It opens where the field's value points: that directory, or for a file its directory with
  the file selected, or for a path that does not exist yet the nearest directory above it.
  An empty field opens the models root. A relative value is looked up from the working
  directory when its first part exists there, else from the models root.
- `↑ ↓` PgUp PgDn Home End and the wheel move; `Enter` (`→`, a second click) opens a
  directory or picks a file; the first row picks the directory shown; `Space` picks the
  selected row as it is, a directory too; `←` / `Backspace` go up, with the directory just
  left selected; a letter or digit jumps to the next entry starting with it; `.` lists
  names starting with a dot; `~` returns to the models root; `Esc` (a click outside)
  closes it and changes nothing.
- A pick writes the absolute path into the field. Opened from a box, it fills the box and
  leaves it open (a directory ends in `/`), so a name can be typed after it: that is how an
  `out_dir` that does not exist yet is given.
- **It only reads.** It lists directories (`read_dir`); it creates, renames and removes
  nothing. A directory it cannot read shows the error and can be left by `..`.
- A dataset's `path` is a path row too: `datasets` is a list of variants (`kind`: `builtin`,
  `text`, `jsonl`, …), and the row appears once `kind` names a shape that has one.

## Running, and the jobs panel

`Ctrl-R` (the `^R` button, the title bar's ▶ RUN OP, or *Run the selected op* in the menu)
runs the op with the form's arguments, never on the UI thread:

- a **sync** op runs on a worker thread through `ops::run_op`; its result opens in the
  result panel. While it runs it has a row in the jobs panel.
- a **job** op goes to the job manager (`JobManager::submit_in`), any number at once. Its
  row shows state (`queued`, `running`, `done`, `failed`, `cancelled`), progress
  (`done/total` and the label), `waits: memory <bytes>` while the governor holds it back,
  and the elapsed time. The lab opens the result of the job it submitted last when that
  job finishes.

In the jobs panel: `Enter` (or a double click) opens a finished job's result, from the
copy the job wrote (`artifacts.result` / `artifacts.json`, else
`<out_dir>/<job_id>/result.json`) when there is one, else from memory; `c` (or the `✕` at
the end of a live row) cancels a queued or running job (`job_cancel`). `Ctrl-P` opens any
result file, or a job directory's `result.json`, by path: results of earlier runs reopen
the same way. Nothing is written unless the form names an `out_dir`.

Lab runs are not the view's "busy" state: the other views stay usable, and leaving the lab
does not stop a job.

## Result renderers

The renderer is chosen by the report's `schema` string: `report.schema` for a wrapped tool,
else the result's own `schema`. A result becomes sections (the tabs at the top of the
panel; `[` `]` or a click switch); the last one is always `json`, the result as a tree.

| Widget | Keys and mouse |
|---|---|
| heatmap | arrows or a click move the cell cursor; the selected cell's detail is listed below |
| signed bars with intervals | whiskers are the interval; `o` toggles given order / by size |
| table | `o` sorts by the next column, `O` reverses, a click on a header sorts by it (again: reverses); the selected row's nested values are listed below; `←` `→` scroll the columns |
| braille scatter (ratatui `Canvas`) | arrows walk to the nearest point that way, a click picks the nearest point; `o` changes what the points are coloured by (class, document, layer); `a` adds another site |
| selector line over a table | the table's rows as chips (the selected one lit; a click selects it) and the sections that hold the same rows another way (a click, or `q`, switches, on the same row) |
| token strip | tokens coloured by logprob |
| side-by-side text | the common prefix dimmed, `┆` at the divergence |
| JSON tree | `Enter` (or a click on the selected row) opens / closes a node; nodes below depth 2 start closed |

| Report schema | Sections |
|---|---|
| `lain-eval/trace-lens/v1` | heatmap, layers down and positions across, cell = top-1 piece coloured by the target's logprob; the selected cell lists its top-k, the KL to the final layer, entropy and target rank |
| `lain-eval/trace-dla/v1` | bars per component; sum, logit and residual error in the footer |
| `lain-eval/trace-attn/v1` | heatmap of mean entropy, layer x head; `Enter` opens a head as a query x key heatmap (token labels when the run's `text` is known), the selected query's largest keys as bars; `Backspace` returns |
| `lain-eval/trace-patch/v1` | heatmap site x position, diverging around 0, with the metric and both prompts' token rows above it; a table of the top sites |
| `lain-eval/precision-matrix/v1` | per model: the G-QAT gate strip (pass / fail / inconclusive) over the leave-one-out waterfall with intervals, sum and interaction term in the footer; a table of the plans |
| `lain-eval/precision-whatif/v1` | table, with `nats_per_saved_kib` added and sorted by it |
| `lain-eval/precision-kv/v1` | the KV 2 x 2 as a table with a CE column per position bucket; the KV cost table |
| `lain-eval/precision/v1` | the three above, for the parts the report holds |
| `lain-eval/steer-find/v1` | sortable unit table, the selected unit's top examples as a token strip; dead-unit share per layer and expert share as bars |
| `lain-eval/steer-edit/v1` | per quant: the CE panel (base, edited, delta with interval) over target-logit shift bars; base and edited text side by side |
| `lain-eval/steer-apply/v1` | base and steered text side by side, per quant and prompt |
| `lain-eval/steer-sweep/v1` | one dose-response table per mode in the report (`FP32`, `N64`), a row per scale, the scale first; over it the selector line: the scales as chips and the modes, `q` switching FP32 ↔ N64 on the same scale. The header carries the report's `exact` and `cross_mode` for that mode's rows; the selected row's sample is below. With both modes, `all rows` holds every row in one table |
| `lain-eval/latent-pca/v1` | scatter of PC1 x PC2 with a cursor (its token in context, its layer, and nearest points); `a` adds further sites of the same store, coloured by layer (below); scree bars |
| `lain-eval/latent-stats/v1` | norm by layer as bars; the site table |
| `lain-eval/latent-neighbors/v1` | neighbour table; `Enter` on a row queries again from that row (`latent_neighbors` with the same space, metric and k); `+` / `-` add the row to a direction (below) |
| `lain-eval/latent-direction/v1` | neighbour table (`Enter`: that row's neighbours; `+` / `-`: the row as a term); logit-lens bars; projection histogram |
| `lain-eval/compare/v1` (the `compare` op) | the first two sides' texts side by side; every side's token strip |
| `lain-eval/generate/v1`, `lain-eval/score/v1` | with `per_token`: the token strip |
| anything else | a table for every array of objects in the result (three levels deep), then the tree |

**Colour by layer.** `latent_project` projects one site, and its points carry no layer. So
a layer is a run: `a` on the scatter asks for another site of the same store (the layer
after the last one drawn is offered), runs `latent_project` again with the arguments of the
run on screen and that `spec.site`, and adds its points to the plot. `o` then colours by
class, document or layer (`L3 resid_post.3`; a site without a layer number, `embed`,
`final_norm`, is a group of its own), and the plot switches to layer as soon as it holds
two. **Each site keeps its own PC1 x PC2** (one PCA per site, as the header says once there
are two): the overlay compares shapes, not positions in one space. The same `seed` and
`points` sample the same rows at every site, so a point of one layer has its counterpart
in the others. A site already drawn is not added twice; a site the store does not hold
leaves the plot as it is, with the op's error in the status line. The `json` tab stays the
first run's result. This needs the run's arguments, so it works on a result run from the
lab, not on one opened from a file.

**`a - b + c` from the neighbours.** In a neighbour table (`latent_neighbors`,
`latent_direction`), `+` adds the selected row to the `latent_direction` form as a term
with weight 1, `-` with weight -1: a token in the embedding space, a stored row in a store.
The form becomes the one shown (the result stays), and the status line shows the sum so
far; `Ctrl-R` runs it. A direction form that has no terms yet takes `model`, `store` and
the spec's space, site, metric, k and quant from the result the row is from.

Not there: a projection of several sites on one shared basis (the op has no such
parameter; it would be one PCA over the concatenated rows of the sites).

`x` closes a result and shows the op's summary and schema again.

## Memory guard

Every load and every job passes the memory governor
([resources-policy.md](resources-policy.md)). The TUI's own views load through the same
`ops::Ctx` as the lab: the playground, the arena, the chat and the eval suite call
`Ctx::load_with`, so a model is counted once whichever view loaded it.

**Status line.** `MEM <policy> (<where it comes from>) · <reserved> / <available>` from the
`resources` op: in the lab at the right of the button line, in the other views at the right
of the status line when the message leaves room. A click on it (or `Ctrl-G` in the lab)
walks the until-exit policy: default → `off` → `enforce` → default. `warn` is not in that
cycle; it is set with `LAIN_EVAL_MEM_GUARD=warn`, the `resources_policy` op or a form's
`mem_guard`.

**Warnings.** Under policy `warn` a load, session or job that does not fit goes ahead.
While the TUI runs, the governor's warning is not written to stderr (it would land across
the screen): `tui::run` points the ops layer's warning sink (`guard::set_warning_sink`) at
the app, which shows it on the status line as `memory guard: <what> is short by <bytes>;
going ahead (policy warn), it may swap` (several in one pass: the last one and `(+N
more)`). A worker's progress line (`loading …`, `generating`) does not replace it; any
other status does (a key's feedback, a run finishing or failing). The sink is removed when
the TUI exits, and warnings go to stderr again.

**The dialog.** A refused load, session or job (`error: "resource_refused"`) is not
started, and a refused raise of the chat's context cap leaves the cap as it was. A dialog
shows the governor's message and numbers (needs, available, headroom kept, short by,
pending reservations, the policy and its scope) and four choices; it blocks until answered.
For a cap raise the choices read *Raise anyway* (this change, this session, until exit).

| Choice | Key | Scope it sets | How |
|---|---|---|---|
| Run anyway (this run) | `1` | invocation; for a job op, the job | `mem_guard: "off"` on that one call (stored on the job and shown by `job_status`); for a view's own load, an invocation override on that run's loads. Nothing lasting is set |
| Run anyway (this session) | `2` | the session scope of the view | `resources_policy {scope: "session", policy: "off"}` under the view's own `SessionScope`: the lab tab; the arena, until it is left; playground, chat and eval together |
| Run anyway (until exit) | `3` | process | `resources_policy {scope: "process", policy: "off"}`: every view and every job until the TUI exits |
| Cancel | `Esc` | none | nothing is loaded |

`↑ ↓` and `Enter`, or a click, choose as well. The `resources` op (run it from the lab)
shows each scope: `session.policy`, `status.policy.process`, `effective_policy` and
`effective_scope`. `LAIN_EVAL_MEM_GUARD` is the only persistent setting; the status line
shows what it resolves to.

The arena keeps an optional ask-first budget on top: with `LAIN_EVAL_MEM_LIMIT_MB` set, an
arena run that would load more than that (2x `model.safetensors` per model not yet loaded)
raises the same dialog before the governor is asked. Unset, only the governor decides.

### Limits

- The interactive views reserve their models and their KV caches through the governor: a
  playground or arena run has one `session` reservation per pane while it runs, the chat
  one at its context cap from its first turn until the view is left or another model is
  selected ([resources-policy.md](resources-policy.md) has the table). The eval view
  reserves no session for the variant it scores.
- `mem_guard: "warn"` can be chosen in any op's form; the warning is shown on the status
  line (above) and the result carries `resource_warning`.
- A warning lives on the status line only: there is no list of earlier warnings to go
  back to. For a lab run the full text stays in the result (`resource_warning.message`).
- In the dialog, "this run" covers both the invocation scope (a sync op, a view's load) and
  the job scope (a job op): the TUI starts one run at a time from a form, so the two never
  differ there.

## Keys

The keys of the panes are rows of the keymap table (`src/tui/keymap.rs`), so the hints
line and the `?` overlay list them, and the F1 menu lists those the table gives an entry
(the `Ctrl` keys, `b`, `q`, `a`).

| Where | Keys |
|---|---|
| any pane | `Tab` / `Shift-Tab` next / previous pane · `Ctrl-R` run · `Ctrl-S` / `Ctrl-O` save / load the form · `Ctrl-E` raw JSON for the selected field · `Ctrl-P` open a result file or job directory · `Ctrl-G` memory guard until exit · `1`–`5` views · `?` keys · `F1` menu |
| ops | typing filters · `↑ ↓` PgUp PgDn Home End · `Enter` to the form · `Esc` clears the filter, then leaves the lab |
| form | `↑ ↓` · `Enter` edit (a list of numbers or a sum: as one line), toggle, cycle, pick, fold · `Space` the same, but always folds a list · `←` previous choice · `+` add a list item · `Del` unset / remove · `b` directory browser (path rows) · `Esc` to the ops |
| text box | `Enter` saves · `Esc` cancels · `Tab` completes a path · `↓` directory browser (a path) · paste works |
| directory browser | `↑ ↓` PgUp PgDn Home End · `Enter` / `→` open a directory, pick a file · `Space` pick the selected row · `←` / `Backspace` up · a letter: next entry starting with it · `.` dotfiles · `~` models root · `Esc` close |
| result | arrows · PgUp PgDn Home End · `[` `]` sections · `o` / `O` sort · `Enter` open · `Backspace` back · `x` close · `q` FP32 ↔ N64 (sweep) · `a` add a site (scatter) · `+` / `-` the row as a term (neighbour tables) |
| jobs | `↑ ↓` · `Enter` open the result · `c` cancel |

`b` (form), `↓` (text box), `q` and `a` (result) have rows in the keymap: each is on the
hints line of its pane and in the `?` overlay, and `b`, `q` and `a` are in the F1 menu
(*Browse for a path*, *Sweep: FP32 ↔ N64*, *Projection: add a site to the scatter*). A
menu entry of one pane sends its key in that pane, since in the op browser a letter
filters the ops; the pane then has the focus. The hint is shown for the pane, not for the
row or result under the cursor: `b` on a row that is no path and `a` on a result that is
no projection say so in the status line, and `q` on a result without a selector line does
nothing. `+` / `-` in the
result and the directory browser's own keys have no row: they are named where they apply
(in the browser's last line, in the help line of `q`).

Mouse: ops, form rows (a click selects, a click on the selected row is `Enter`, a right
click steps a choice back and on a path row opens the directory browser), the buttons, job
rows and their `✕`, section tabs, table headers, table / bar / tree rows, heatmap cells,
scatter points, the selector line's chips, the model picker, the directory browser's rows
(a click selects, a second one opens or picks) and the MEM segment are all recorded regions
of the one mouse dispatcher (`Hit::Lab`).

## Tests

`cargo test --bin lain-eval-tui lab_` runs the lab's tests on the hermetic root
(`tests/fixtures/root_tiny`) over a fixed memory probe; they write only under the system
temp directory. `LAIN_EVAL_SHOW=<part of a schema> cargo test --bin lain-eval-tui
lab_renderers -- --nocapture` prints that schema's sections as drawn.

The tests of the form items above are in `src/tui/lab.rs` (`tui::lab::tests`): one per
item, each driving the form by keys to a run, comparing the argument object the registry
was handed with a literal, and reading the drawn result (text and cell colours) from a
`TestBackend` buffer; the directory browser's test works on a temp tree and compares it,
and the models root, before and after. `LAIN_EVAL_SHOW=items cargo test --bin
lain-eval-tui tui::lab::tests -- --nocapture` prints their screens.
