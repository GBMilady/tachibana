# The TUI

`tachibana` with no command opens the terminal UI: six views behind six tabs, a menu bar
that lists everything the app can do, a strip of the view's adjustable values, and a
status row. Anything on screen explains itself: rest the pointer on it, or press `?` with
it focused, and a balloon says what it is, its value, its range and its keys.

```bash
tachibana [--root DIR] [--no-settings | --settings FILE] [--profile NAME]
```

The TUI needs a terminal on standard output; without one it exits with an error and names
`--help`. It reads the user's settings file at start and saves to it from the Settings
tab ([settings.md](settings.md)); `--no-settings` starts on the built-in defaults and
saves nothing. The smallest terminal it draws in is 70x18; below that it shows
`terminal too small (need 70x18)`.

The frames on this page are drawn by the app itself on the test fixture's models root
(two small random-init models, a fixed fake machine for the memory readout), at rest.

<!-- Blocks between "generated:NAME" comments are written by tools/gen_docs.py (make docs)
and checked by tools/check_docs.py (make check-docs). Blocks between "snapshot:NAME"
comments (the frames, the menus, the key tables, the strips) were taken from the app's
action table and from frames it drew when this page was written; no tool in the tree
rewrites them. -->

## The frame

| Row | What it holds | 80x24 | 120x36 | 200x50 |
|---|---|---|---|---|
| menu bar | a lamp (steady at rest, blinking while something runs), `NAVI` (`NAVI tachibana` from 90 columns), the seven menus, the run button, and while a run streams its time and rate | 1 | 1 | 1 |
| tabs | `1 Playground` to `6 Settings`; the memory readout at the right end | 1 | 1 | 1 |
| tab info | one line of state under each tab | 0 | 1 | 1 |
| tab rule | a rule, heavy under the active tab; the top edge of the view | 1 | 1 | 1 |
| body | the view | 19 | 30 | 44 |
| strip | the view's adjustable values and file-level actions | 1 | 1 | 1 |
| status | the last message at the left, the keys of the focused pane at the right | 1 | 1 | 1 |

80x24:

<!-- snapshot:frame-playground-80x24 -->
```
 ● NAVI  Model  Sampling  View  Playground  Flags  Tools  Help   ▸ Run
 1 Playground  2 Arena  3 Chat  4 Eval  5 Lab  6 Settings     enforce  0M / 48G
─━━━━━━━━━━━━━───────────────┬──────────────────────────────────────────────────
 ▸ Models  2                 │  Output
 ▸ Tiny dense (fixtur… Dense │  Pick a model and press Run.
     30.0 tok/s  0.50 MB     │
   Tiny MoE (fixture)    MoE │
     40.0 tok/s  0.60 MB     │
                             │
 ─ Detail ───────────────────┤
   Tiny dense (fixture)      │
   id     tiny-dense         │
   family Dense              │
   stage  fixture_random_ini │
          t                  │
   shape  4L d64 2Q/1KV ·    │
          192 relu2          │
   quant  sliding KV         │
   notes  Random-init test   │
          fixture copied     │
          from tests/fixture ├─ Prompt  raw completion ────────── preset wired ─
          s/tiny/tiny-l1;    │  The Wired is not merely a network of …
 temp 0.7  top-p 0.90  max 128  seed 42  N64-QAT  pace off  heat off
                         Enter run   i prompt   ↑↓ model   F1 menus   ? explain
```
<!-- /snapshot:frame-playground-80x24 -->

120x36:

<!-- snapshot:frame-playground-120x36 -->
```
 ● NAVI tachibana   Model  Sampling  View  Playground  Flags  Tools  Help   ▸ Run
  1 Playground  2 Arena       3 Chat        4 Eval        5 Lab         6 Settings                         Memory guard
    Tiny dense    2 slots       no turns      not run       no jobs       default             enforce  0 MiB / 48.0 GiB
─━━━━━━━━━━━━━━───────────────────────┬─────────────────────────────────────────────────────────────────────────────────
 ▸ Models  2                          │  Output
 ▸ Tiny dense (fixture)         Dense │  Pick a model and press Run.
     30.0 tok/s  0.50 MB  CE 6.200    │
   Tiny MoE (fixture)             MoE │
     40.0 tok/s  0.60 MB  CE 6.200    │
                                      │
 ─ Detail ────────────────────────────┤
   Tiny dense (fixture)               │
   id     tiny-dense                  │
   family Dense                       │
   stage  fixture_random_init         │
   shape  4L d64 2Q/1KV · 192 relu2   │
   quant  sliding KV                  │
   notes  Random-init test fixture    │
          copied from tests/fixtures/ │
          tiny/tiny-l1; numbers are   │
          placeholders.               │
                                      │
                                      │
                                      │
                                      │
                                      │
                                      │
                                      │
                                      │
                                      │
                                      │
                                      ├─ Prompt  raw completion ───────────────────────────────────────── preset wired ─
                                      │  The Wired is not merely a network of computers; it is a second layer of
                                      │  reality where
 temp 0.7   top-p 0.90   max 128   seed 42 fixed   precision N64-QAT   pace off   heat off
                           Enter run   i prompt   ↑↓ model   Space model actions   Tab next pane   F1 menus   ? explain
```
<!-- /snapshot:frame-playground-120x36 -->

200x50 (a third column with the run settings; the strip holds the view's buttons and says
where the sampling values are):

<!-- snapshot:frame-playground-200x50 -->
```
 ● NAVI tachibana   Model  Sampling  View  Playground  Flags  Tools  Help   ▸ Run
  1 Playground      2 Arena           3 Chat            4 Eval            5 Lab             6 Settings                                                                                     Memory guard
    Tiny dense        2 slots           no turns          not run           no jobs           default                                                                         enforce  0 MiB / 48.0 GiB
─━━━━━━━━━━━━━━━━━━────────────────────────────────────────┬────────────────────────────────────────────────────────────────────────────────────────────┬───────────────────────────────────────────────
 ▸ Models  2                                               │  Output                                                                                    │  Run settings
 ▸ Tiny dense (fixture)                              Dense │  Pick a model and press Run.                                                               │  Temperature               0.7          t  T
     30.0 tok/s  0.50 MB  CE 6.200  0.2M params            │                                                                                            │  Top-p                     0.90         p  P
   Tiny MoE (fixture)                                  MoE │                                                                                            │  Max new tokens            128          m  M
     40.0 tok/s  0.60 MB  CE 6.200  0.2M params            │                                                                                            │  Seed                      42           s  S
                                                           │                                                                                            │  Random seed every run     off             z
 ─ Detail ─────────────────────────────────────────────────┤                                                                                            │  Precision                 N64-QAT         q
   Tiny dense (fixture)                                    │                                                                                            │  Pace output at N64 speed  off             n
   id     tiny-dense                                       │                                                                                            │  Colour tokens by log-prob off             h
   family Dense                                            │                                                                                            │
   stage  fixture_random_init                              │                                                                                            ├─ This run ───────────────────────────────────
   shape  4L d64 2Q/1KV · 192 relu2                        │                                                                                            │  nothing has run yet
   quant  sliding KV                                       │                                                                                            │
   notes  Random-init test fixture copied from             │                                                                                            ├─ Log-prob colours  off ──────────────────────
          tests/fixtures/tiny/tiny-l1; numbers are         │                                                                                            │  ■ p above 0.5
          placeholders.                                    │                                                                                            │  ■ 0.1 to 0.5
   ... 25 rows of the body left out ...
                                                           │                                                                                            │
                                                           ├─ Prompt  raw completion ──────────────────────────────────────────────────── preset wired ─┤
                                                           │  The Wired is not merely a network of computers; it is a second layer of reality where     │
 clear output   previous prompt   next prompt   rescan models                                                                                                run settings are in the panel on the right
                                                                                                           Enter run   i prompt   ↑↓ model   Space model actions   Tab next pane   F1 menus   ? explain
```
<!-- /snapshot:frame-playground-200x50 -->

The smallest frame, 70x18:

<!-- snapshot:frame-playground-70x18 -->
```
 ● NAVI  Menu ▾   ▸ Run
 1 Playground  2 Arena  3 Chat  4 Eval  5 Lab  6 Settings    0M / 48G
─━━━━━━━━━━━━━───────────────┬────────────────────────────────────────
 ▸ Models  2                 │  Output
 ▸ Tiny dense (fixtur… Dense │  Pick a model and press Run.
     30.0 tok/s  0.50 MB     │
   Tiny MoE (fixture)    MoE │
                             │
 ─ Detail ───────────────────┤
   Tiny dense (fixture)      │
   id     tiny-dense         │
   family Dense              │
   stage  fixture_random_ini │
          t                  │
   shape  4L d64 2Q/1KV ·    ├─ Prompt  raw completion ───────────────
          192 relu2          │  The Wired is not merely a network o …
 temp 0.7  top-p 0.90  max 128  seed 42  N64-QAT  pace off  …
               Enter run   i prompt   ↑↓ model   F1 menus   ? explain
```
<!-- /snapshot:frame-playground-70x18 -->

**The run button** is the one filled control of the screen. Its label follows the view:
Run, Run both or Run all (the arena), Send, Run eval, Run op; while something runs it is
Stop. It is faint when the view has nothing to run.

**The tab info line** says, per tab: the highlighted model; the number of arena slots; the
number of chat turns; `not run` or the number of eval rows; `no jobs`, `<n> done` or
`<n> running`; the profile in use (`default` with none) or `<n> changed` after saves in
this session. A busy view shows `running`, `replying` or, for the eval suite, its
percentage, so a run in a view that is not in front stays visible. The row exists from 30
rows up, where the terminal is wide enough for six two-line tabs side by side.

**The memory readout** shows the memory guard's policy in force, the bytes reserved and
the bytes available. A click on it does what `Ctrl-G` does
([The memory guard](#the-memory-guard)).

**Width.** A view has a pick column (the model list), a work column and, from 160 columns,
a third column:

| Width | Columns |
|---|---|
| 160 and up | three: pick (37 cells; 58 from 180, in the arena only from 219), work, and a third column: the playground's run settings and the Settings tab's panel (46 cells), the arena's token table, the eval detail, the lab's jobs |
| 100 to 159 | two: pick (37) and work; the strip names every value |
| 70 to 99 | two: pick (28) and work; the strip uses short forms (`N64-QAT` without `precision`, `seed 42`) |

Below 100 columns a view keeps its work column and at most one side column. A second side
column becomes a popup that is up while it has the keyboard: the model list in the arena,
the State panel in chat, the operations list in the lab. That is why both arena slots are
visible at 80 columns.

What gives way as the terminal narrows, in order: the keys of the status row from the
front (`F1 menus` and `? explain` always stay, and a long message has its room first);
the memory readout's policy word, then its long numbers, then the readout; the word
`tachibana` (below 90 columns); the strip's long forms (below 100); the menus, which fold
into one `Menu` button (below 78); controls at the end of the strip, marked `…`.

**Height.** Below 30 rows the tab info line goes. The Detail section under the model list
takes what the list leaves. The prompt shows one row in a short frame and up to three
otherwise.

**Density** (View menu, or Settings, Display): `auto` is the table above; `compact` drops
the tab info line at every height; `roomy` adds a blank row under the menu bar from 40
rows up.

## The menu bar

Seven menus: Model, Sampling, View, one named after the view in front, Flags, Tools, Help.
Every action of the app is an entry of one of them, with its current value and its key.

- Open: click a name, or press `F1` (or `F10`), which opens the view's own menu.
- Inside: `←` `→` the menu before or after, `↑` `↓` the entry, `Enter` chooses, `+` and
  `-` step a value and keep the menu open, a letter jumps to the next entry that starts
  with it, `Esc` (or `F1`, or a click outside) closes. The foot of the menu explains the
  highlighted entry. With the mouse, a right click on an entry steps its value back.
- An entry that does not apply in the current view stays in its place, faint, and its
  foot says where it applies. The bar keeps its shape in every view; only the name of the
  fourth menu changes.
- Below 78 columns the bar is one `Menu` button that opens a list of the seven names.
- View, Theme opens a list of the themes; moving through it shows each theme at once,
  `Enter` keeps it, `Esc` puts the old one back.

The Sampling menu, open:

<!-- snapshot:frame-menu-sampling -->
```
 ● NAVI tachibana   Model  Sampling  View  Playground  Flags  Tools  Help   ▸ Run
  1 Playground  2 Arena   ┌───────────────────────────────────────────────┐ettings                         Memory guard
    Tiny dense    2 slots │ Temperature                0.7           t  T │efault             enforce  0 MiB / 48.0 GiB
─━━━━━━━━━━━━━━───────────│ Top-p                      0.90          p  P │─────────────────────────────────────────────
 ▸ Models  2              │ Max new tokens             128           m  M │
 ▸ Tiny dense (fixture)   ├───────────────────────────────────────────────┤
     30.0 tok/s  0.50 MB  │ Seed                       42            s  S │
   Tiny MoE (fixture)     │ Random seed every run      ○ off            z │
     40.0 tok/s  0.60 MB  ├───────────────────────────────────────────────┤
                          │ Precision                  N64-QAT          q │
 ─ Detail ────────────────│ MoE top-k                  native           k │
   Tiny dense (fixture)   ├───────────────────────────────────────────────┤
   id     tiny-dense      │ Pace output at N64 speed   ○ off            n │
   family Dense           │ Colour tokens by log-prob  ○ off            h │
   stage  fixture_random_i├───────────────────────────────────────────────┤
   shape  4L d64 2Q/1KV · │ Back to my defaults                           │
   quant  sliding KV      │ Save these as my defaults                     │
   notes  Random-init test├───────────────────────────────────────────────┤
          copied from test│ Sampling temperature; 0 is greedy. t raises   │
          tiny/tiny-l1; nu│ it by 0.1, T lowers it.                       │
          placeholders.   │                                               │
                          │                                               │
                          └───────────────────────────────────────────────┘
                                      │
   ... 9 rows of the body left out ...
                                      │  reality where
 temp 0.7   top-p 0.90   max 128   seed 42 fixed   precision N64-QAT   pace off   heat off
                                                   ← → menu   ↑↓ entry   Enter choose   + - step   Esc close   F1 menus
```
<!-- /snapshot:frame-menu-sampling -->

The folded bar at 72 columns, after `F1`:

<!-- snapshot:frame-menu-folded -->
```
 ● NAVI  Menu ▾   ▸ Run
 1 Playg┌────────────┐  3 Chat  4 Eval  5 Lab  6 Settings      0M / 48G
─━━━━━━━│ Model      │───────┬──────────────────────────────────────────
 ▸ Model│ Sampling   │       │  Output
 ▸ Tiny │ View       │ Dense │  Pick a model and press Run.
     30.│ Playground │MB     │
   Tiny │ Flags      │   MoE │
     40.│ Tools      │MB     │
        │ Help       │       │
 ─ Detai└────────────┘───────┤
   ... 10 rows of the body left out ...
```
<!-- /snapshot:frame-menu-folded -->

The menus and the keys below are generated from the action table in `src/ui.rs`, which is
also what the app draws its menus, its strip, its balloons and its key reference from, and
what the web UI draws its own from: a key or a label cannot be in one place and different
in another.

<!-- snapshot:menus -->
### Model

| Entry | Key | Applies to | What the app says about it |
|---|---|---|---|
| Run here |  | playground, arena, chat, eval | Runs the highlighted model: the playground generates, the arena runs it in the focused slot. From another view it opens the playground first. |
| Add to arena |  | playground, arena, chat, eval | Opens the arena and adds the highlighted model as a new slot. |
| Open in chat |  | playground, arena, chat, eval | Opens the chat on the highlighted model. |
| Show config |  | playground, arena, chat, eval | Shows the highlighted model's config.json, with its shape and its directory. |
| Previous model | `[` | chat | The model before this one in the list answers from now on. Memory and transcript stay. |
| Next model | `]` | chat | The next model in the list answers from now on. Memory and transcript stay. |
| Rescan models | `r` | playground, arena, eval | Reads the models root again: models/ and manifest.json. The highlighted model stays highlighted. |
| Model info… |  | every view | Opens the Lab on this operation, with the highlighted model filled in. |
| Check against the reference… |  | every view | Opens the Lab on this operation, with the highlighted model filled in. |
| Loaded models… |  | every view | Opens the Lab on this operation. |
| Unload unused models… |  | every view | Opens the Lab on this operation. |

### Sampling

| Entry | Key | Applies to | What the app says about it |
|---|---|---|---|
| Temperature | `t` `T` | playground, arena, chat | Sampling temperature; 0 is greedy. t raises it by 0.1, T lowers it. |
| Top-p | `p` `P` | playground, arena, chat | Nucleus mass: sample from the smallest set of tokens whose probability adds up to this. p raises it by 0.05, P lowers it. |
| Max new tokens (Reply cap in chat) | `m` `M` | playground, arena, chat | New tokens at most for one generation. m doubles it, M halves it. |
| Seed | `s` `S` | playground, arena, chat | The sampling seed of a run that does not draw one at random. s is the next seed, S the one before. Stepping it pins it: Random seed every run goes off. |
| Random seed every run | `z` | playground, arena, chat | Draw a new seed for every run. A headless run draws one unless a profile sets this to off. The seed that was drawn is shown with each run, so a run can be repeated by pinning it. |
| Precision | `q` | playground, arena, chat | FP32 runs the float weights; N64-QAT the fake-quantized weights, as the cartridge does. Mid-stream, the playground re-primes and continues. |
| MoE top-k | `k` | playground, arena, chat | Experts active per token of a MoE model; native is the model's own. Changing it while a run streams re-primes and continues. |
| Pace output at N64 speed | `n` | playground, arena, chat | Reveal generated tokens at the speed the model runs on the console. The run itself is as fast as ever; only the display waits. |
| Colour tokens by log-prob | `h` | playground, arena | Tint each generated token by how likely the model found it. Plain above p 0.5, then three steps down to below 0.01. |
| Back to my defaults |  | playground, arena, chat | Puts the sampling values of this session back to what your saved settings say. |
| Save these as my defaults |  | playground, arena, chat | Writes this session's sampling values to the Sampling group of your settings file. A run without a settings file writes nothing. |

### View

| Entry | Key | Applies to | What the app says about it |
|---|---|---|---|
| Playground | `1` | every view | One model and one prompt: a completion streams into the output with the sampling values of the strip. |
| Arena | `2` | every view | Two or more models on the same prompt and seed, side by side, and a token table that compares them. |
| Chat | `3` | every view | Multi-turn chat with the agent's memory, the token protocol and the State panel. |
| Eval | `4` | every view | The eval suite: exact cross-entropy and perplexity of every model in FP32 and N64-QAT, over the built-in prompts and your files. |
| Lab | `5` | every view | Every operation of the registry behind one generated form, with its result and the jobs it started. |
| Settings | `6` | every view | Every setting, by group, with where its value comes from. A change there is applied and saved at once. |
| Next pane | `Tab` | every view | Moves the keyboard to the next pane of this view. The pane that has it shows the caret before its title. |
| Previous pane | `Shift-Tab` | every view | Moves the keyboard to the pane before this one. |
| Zoom the focused pane | `Z` | arena | The focused pane fills the grid; again brings the others back. A double click on a pane does the same. |
| Token table: pair or all slots | `y` | arena | The token table compares one pair of slots token by token, or sums up every slot. |
| Raw replies | `v` | chat | Shows replies as the model wrote them, with their tags and control tokens. |
| Context view | `x` | chat | Shows the exact tokens of the last prompt, as they were fed to the model. |
| Theme |  | every view | The colour theme. Enter opens the list. Moving through it shows each theme at once; Esc puts the old one back. |
| Density |  | every view | How much space rows and panels take; auto follows the terminal's size. Enter steps through auto, compact and roomy. |
| Mouse | `F2` | every view | Capture the mouse; off leaves the terminal's own text selection working. F2 turns it back on. |

### The view's own menu

The fourth menu has the name of the view in front.

**Playground**

| Entry | Key | What the app says about it |
|---|---|---|
| Run | `Enter` | Generates from the prompt with the highlighted model and the sampling values of the strip. While it runs this is Stop, and Esc does the same. |
| Edit prompt | `i` | Puts the cursor in the prompt. Enter runs it, Esc leaves it. A click in the prompt does the same. |
| Previous built-in prompt | `[` | Puts the built-in prompt before this one into the prompt (eval_prompts.json of the models root). |
| Next built-in prompt | `]` | Puts the next built-in prompt into the prompt (eval_prompts.json of the models root). |
| Clear output | `Ctrl-L` | Stops the run and empties the output. |

**Arena**

| Entry | Key | What the app says about it |
|---|---|---|
| Run both (Run all with more than two slots) | `Enter` | Runs every slot on the same prompt and seed, in lockstep. While it runs this is Stop, and Esc does the same. |
| Edit prompt | `i` | Puts the cursor in the prompt. Enter runs it, Esc leaves it. A click in the prompt does the same. |
| Model list |  | Gives the model list the keyboard: ↑ ↓ highlight a model, a / b / + put it in a slot. Below 100 columns the list opens over the panes. |
| Highlighted model to slot A | `a` | Puts the highlighted model in slot A. |
| Highlighted model to slot B | `b` | Puts the highlighted model in slot B. |
| Add the highlighted model as a new slot | `+` | Adds the highlighted model as a new slot after the last one. Any number of slots can run side by side. |
| Remove the focused slot | `-` | Removes the focused slot. The arena keeps at least one. |
| Move the focused slot left | `<` | Moves the focused slot one place to the left. |
| Move the focused slot right | `>` | Moves the focused slot one place to the right. |
| Focused slot: precision | `Q` | The focused slot's own precision: auto follows Sampling, Precision; then FP32, then N64-QAT. |
| Focused slot: MoE top-k | `K` | The focused slot's own MoE top-k: auto follows Sampling, MoE top-k. |
| Focused slot is the compare reference | `R` | Makes the focused slot the reference of the pair the token table compares. |
| Clear output | `Ctrl-L` | Stops the run and empties the output. |

**Chat**

| Entry | Key | What the app says about it |
|---|---|---|
| Send | `Enter` | Sends the message. While the reply streams this is Stop, and Esc does the same. |
| Send as assistant (scripted reply) | `Ctrl-Y` | Sends the text as the assistant's reply instead of generating one. It is processed exactly as model output: its tags are executed. |
| Regenerate the last reply | `Ctrl-R` | Generates the last reply again. Memory is first put back to what it was before that turn. |
| Undo the last turn | `Ctrl-Z` | Takes the last turn back and puts its message into the message box. |
| Token palette | `Ctrl-T` | A list of the 32 special tokens and the 26 moods. Enter puts the selected one into the message. |
| State panel | `Tab` | The session's settings, the bond and the agent's memory. ↑ ↓ select, ← → adjust, Enter edits, toggles or folds. Tab walks to it from the message by way of the transcript; this entry goes straight there. Below 100 columns it opens over the transcript. |
| New conversation | `Ctrl-L` | Starts a new conversation. The agent's memory is kept. |

**Eval**

| Entry | Key | What the app says about it |
|---|---|---|
| Run eval | `Enter` | Scores every runnable model in FP32 and N64-QAT, a MoE at each top-k, over the built-in prompts and your files, and writes a report. It keeps running while another view is in front. |
| Add an eval file | `f` | Adds a .txt or .jsonl prompt file to score beside the built-in prompts. |
| Clear eval files | `x` | Takes every file you added off the list. The built-in prompts stay. |
| Sort by the next column | `o` | Sorts the table by the next column; after the last one it is in run order again. A click on a column header sorts by that column. |
| Reverse | `O` | Reverses the direction of the sort. |

**Lab**

| Entry | Key | What the app says about it |
|---|---|---|
| Run the selected op | `Ctrl-R` | Runs the selected operation with the arguments of the form. A job op goes to the Jobs panel and runs there. |
| Operations |  | Gives the list of operations the keyboard: ↑ ↓ pick one, typing filters by name. Below 100 columns the list opens over the form. |
| Save the form… | `Ctrl-S` | Saves the form's arguments as a JSON file. |
| Load a form… | `Ctrl-O` | Loads the arguments of a JSON file into the form. |
| Selected field: form or raw JSON | `Ctrl-E` | Switches the selected field between the generated form and raw JSON. |
| Whole form: form or raw JSON |  | Switches the whole form between its fields and one raw JSON object for all the arguments. |
| Open a result file… | `Ctrl-P` | Opens a result file or a job's directory in the result panel. |
| Browse for a path | `b` | Opens the directory browser on the selected path field of the form. |
| Sweep: FP32 or N64 | `q` | Switches a sweep's result between FP32 and N64, on the same scale. |
| Projection: add a site | `a` | Adds a site of the store (a layer) to a projection's scatter, coloured by layer. |

**Settings**

| Entry | Key | What the app says about it |
|---|---|---|
| Back to the default (this setting) | `Del` | Puts the selected setting back to its built-in default. |
| Browse for a path | `b` | Opens the directory browser on the selected path setting: a directory, or for the list of eval files a file to add. |
| Reset this group |  | Puts every setting of the selected group back to its built-in default. |
| New profile… |  | Makes a profile: a named set of overrides laid over your saved settings. |
| Rename… |  | Gives the selected profile another name. |
| Delete… |  | Deletes the selected profile. Your saved settings stay as they are. |
| Show the settings file |  | Prints the path of the settings file on the status line. |

### Flags

| Entry | Key | Applies to | What the app says about it |
|---|---|---|---|
| Flag good | `F5` | playground, arena, chat | Marks the last reply good and appends it to the flag ledger. g in key mode and the mark under any reply do the same. |
| Flag bad | `F6` | playground, chat | Marks the last reply bad and appends it to the flag ledger. b in key mode and the mark under any reply do the same. |
| Flag with a note… | `F7` | chat | Opens the flag dialog: the reply, a window of turns or the conversation; label, tags, note, rating, a corrected reply, the ledger. |
| Record the replaced reply as a pair | `F3` | chat | After Ctrl-Y replaced a reply: records the pair, the original as rejected and yours as chosen. |
| Export training files | `F8` | every view | Writes the training files of the flag ledger to \<ledger>/export: preference pairs, rejected replies, weighted and plain SFT, sessions. |
| Browse the ledger… |  | every view | Opens the Lab on this operation. |

### Tools

| Entry | Key | Applies to | What the app says about it |
|---|---|---|---|
| Memory guard until exit | `Ctrl-G` | every view | What a load, session or job that does not fit meets until exit: default follows Settings; off checks nothing; enforce refuses. A click on the memory readout steps it too. |
| Resources… |  | every view | Opens the Lab on this operation. |
| Open in a browser |  | every view | Starts the web page of this app, on this machine only, and opens it in a browser: a second window on the same models, runs, jobs and settings. The address is on the status line and opens once; choose this again for another. Leaving the app stops the page. |
| one entry per group of operations: Operations, Eval suite, Precision, Bulk and distill, Model diff and watch, Chat lab, RL, Corpus, Trace, Steer, Latent, Adapters, Other tools, Memory governor, Settings, Runs, Front end, Workflows, Security, Cluster, Harness, Scripting & Scheduler |  | every view | Opens the Lab on the operations of that group. |

### Help

| Entry | Key | Applies to | What the app says about it |
|---|---|---|---|
| Explain this | `?` | every view | Says what the focused thing is, its value, its range and its keys. F9 does the same while typing, where ? is a character. Pressed again: all keys. |
| All keys | `?` `?` | every view | Every key, those of the current view first. ↑ ↓ PgUp PgDn Home End scroll it; Esc or ? closes it. |
| About tachibana |  | every view | The version, the models root and where it came from, the settings file, and how many operations the registry has. |
| Quit | `Ctrl-C` | every view | Stops what is running and leaves. |
<!-- /snapshot:menus -->

An entry whose name ends in `…` opens the Lab on an operation (with the highlighted model
filled in where the operation takes one) or opens a dialog. "Back to my defaults" and
"Save these as my defaults" are about the saved settings
([settings.md](settings.md#in-the-tui)).

## Balloon help

Everything that can be clicked or focused has a balloon: a control of the strip, a tab,
the run button, the memory readout, a model, an operation, a field of a form, a setting, a
column of the eval table, a pane. It says what the thing is and then, where they exist:
`now` (the current value), `choices` or `range`, `key`, `mouse`, and `default` (where in
the Settings tab its saved default is).

- **By mouse**: rest the pointer on the thing. The balloon opens after the balloon delay
  (400 ms by default). Any key, a click, the wheel, or leaving the thing closes it.
- **By key**: `?` opens the balloon of whatever has the focus: the control of the strip,
  the cursor row of a list, else the focused pane. `F9` does the same from anywhere,
  including a text box, where `?` is a character. `?` again opens the key reference.
- Settings, Mouse and keys, "Balloon help" chooses between on hover and on `?`, on `?`
  only, and off (then `?` opens the key reference at once). "Balloon delay" sets the wait.

A balloon opens below its target when there is room, otherwise above, is at most 66
columns wide and 9 rows tall, and never covers its target. `?` on the first control of the
strip:

<!-- snapshot:frame-balloon -->
```
 ● NAVI tachibana   Model  Sampling  View  Playground  Flags  Tools  Help   ▸ Run
  1 Playground  2 Arena       3 Chat        4 Eval        5 Lab         6 Settings                         Memory guard
    Tiny dense    2 slots       no turns      not run       no jobs       default             enforce  0 MiB / 48.0 GiB
─━━━━━━━━━━━━━━───────────────────────┬─────────────────────────────────────────────────────────────────────────────────
   ... 20 rows of the body left out ...
                                      │
 ┌─ Temperature ──────────────────────────────────────────┐
 │ Sampling temperature; 0 is greedy.                     │
 │ t raises it by 0.1, T lowers it.                       │
 │                                                        │
 │ now      0.7    range    a number, 0 to 2              │
 │ key      t T                                           │
 │ mouse    click more, right click less, the wheel steps │tion ───────────────────────────────────────── preset wired ─
 │ default  Settings, Sampling, Temperature               │erely a network of computers; it is a second layer of
 └─▾──────────────────────────────────────────────────────┘
 temp ◂ 0.7 ▸   top-p 0.90   max 128   seed 42 fixed   precision N64-QAT   pace off   heat off
                                           ← → control   ↑↓ change   Enter press   Tab next pane   F1 menus   ? explain
```
<!-- /snapshot:frame-balloon -->

## Focus and panes

`Tab` and `Shift-Tab` move the keyboard between the panes of a view, in every view. They
never leave the view; `1` to `6` do that. The strip joins the ring where it has a control.

<!-- snapshot:panes -->
| View | Panes, in `Tab` order |
|---|---|
| Playground | models, output, prompt (a text box), strip |
| Arena | models, the panes, token table, prompt (a text box), strip |
| Chat | message (a text box), transcript (key mode), State panel, strip |
| Eval | table, detail, strip |
| Lab | operations, arguments, result, jobs, strip |
| Settings | groups, settings list |
<!-- /snapshot:panes -->

The pane that has the keyboard shows a caret `▸` before its title, and the title is bold.
The cursor row of the focused list is filled; the cursor row of every other list is only
raised. Both show without colour. A click on a pane gives it the keyboard.

Text boxes (the prompt, the chat's message, a field being edited) take every character, so
the letter keys below work from the other panes ("key mode"). `Esc` leaves a text box.

In the strip, `←` `→` pick a control, `↑` `↓` or `+` `-` change it, `Enter` flips a toggle
or presses a button.

## The strip

One row above the status row holds the values and actions of the view. A left click on a
value is "more" or "the next one", a right click "less" or "the one before", the wheel
steps a number, and under the pointer or the keyboard a stepper shows its arrows
(`temp ◂ 0.7 ▸`). At rest, on the fixture root:

<!-- snapshot:strips -->
| View | Below 100 columns | 100 to 159 columns | 160 columns and up |
|---|---|---|---|
| Playground | `temp 0.7` `top-p 0.90` `max 128` `seed 42` `N64-QAT` `pace off` `heat off` | `temp 0.7` `top-p 0.90` `max 128` `seed 42 fixed` `precision N64-QAT` `pace off` `heat off` | `clear output` `previous prompt` `next prompt` `rescan models` `run settings are in the panel on the right (right end)` |
| Arena | `temp 0.7` `top-p 0.90` `max 128` `seed 42` `N64-QAT` `top-k native` `pace off` `heat off` | `temp 0.7` `top-p 0.90` `max 128` `seed 42 fixed` `precision N64-QAT` `top-k native` `pace off` `heat off` | `clear output` `rescan models` `run settings are in the panel on the right (right end)` |
| Chat | `temp 0.7` `top-p 0.90` `reply 64` `seed random` `N64-QAT` `pace off` | `temp 0.7` `top-p 0.90` `reply 64` `seed random` `precision N64-QAT` `pace off` | `regenerate` `undo` `new conversation` `run settings are in the panel on the right (right end)` |
| Eval | `files eval_prompts.json` `add file` `clear files` | `files eval_prompts.json` `add file` `clear files` | `files eval_prompts.json` `add file` `clear files` |
| Lab | `run` `save form` `load form` `raw JSON` `open result` `nothing is written unless a path is given (right end)` | `run` `save form` `load form` `raw JSON` `open result` `nothing is written unless a path is given (right end)` | `run` `save form` `load form` `raw JSON` `open result` `nothing is written unless a path is given (right end)` |
| Settings | `profile default` `new profile` `reset this group` `not saved: this run has no settings file (right end)` | `profile default` `new profile` `reset this group` `not saved: this run has no settings file (right end)` | `profile default` `new profile` `reset this group` `not saved: this run has no settings file (right end)` |
<!-- /snapshot:strips -->

`top-k` is on the strip only when a MoE model is involved (the highlighted model, or a
slot of the arena). From 160 columns the sampling values are labelled rows in the body,
the same "Run settings" in the three views (the playground's third column, under the
arena's token table, above the chat's State panel); the strip then holds the view's
buttons and says `run settings are in the panel on the right`. A change made here is for
the session; it is saved only by Sampling, "Save these as my defaults".

## The status row

The left end holds the view's last message: plain, a warning with `!` before it, or an
error with `×`. Every view keeps its own message, so one view's news is not shown under
another. The right end holds up to five keys of the focused pane, the last of them
`Tab next pane` where there is room for it, then `F1 menus` and `? explain` (`F9 explain`
in a text box). The keys give way to a long message, which always keeps at least eight
cells. One that names a single key can be clicked and
does what the key does. Settings, Display, "Keys in the status line" turns the pane's keys
off.

## Keys

Keys that changed with the menu bar, for those who know the earlier ones:

| Key | Does |
|---|---|
| `F1`, `F10` | open the menu bar on the view's own menu (below 78 columns: the list of menus) |
| `?` | explain what has the focus; again: the key reference |
| `F9` | explain what has the focus, from anywhere, also while typing |
| `1` to `6` | open a view; `6` is Settings |
| `Tab`, `Shift-Tab` | next and previous pane of the view (in the playground and the arena `Tab` used to switch between the two; `1` and `2` do that) |
| `Ctrl-G` | the memory guard until exit, in every view |
| in the key reference | `↑` `↓` `PgUp` `PgDn` `Home` `End` scroll it, `Esc` or `?` closes it |

`F2` still turns mouse capture off and on (off: the terminal's own text selection works);
it is View, Mouse now and has no place on the status row.

What the status row offers in each pane (it shows as many as fit, in this order):

<!-- snapshot:pane-keys -->
| View | Pane | Keys, in the order the status row offers them |
|---|---|---|
| Playground | models | `Enter` run · `i` prompt · `↑` `↓` model · `Space` model actions · `[` prev prompt · `]` next prompt · `F5` flag good · `F6` flag bad · `r` rescan · `Esc` stop · `Home` top · `End` latest |
| Playground | output | `Enter` run · `i` prompt · `[` prev prompt · `]` next prompt · `F5` flag good · `F6` flag bad · `r` rescan · `Esc` stop · `Home` top · `End` latest |
| Playground | prompt (a text box) | `Enter` run · `Esc` done · `Ctrl-U` clear · `Ctrl-W` delete word |
| Arena | models | `Enter` run all · `←` `→` slot · `+` `-` add, remove · `Z` zoom · `F5` pick winner · `i` prompt · `↑` `↓` model · `Space` model actions · `a` to slot A · `b` to slot B · `<` move left · `>` move right · `Q` slot precision · `K` slot top-k · `R` reference · `y` pair / all slots · `r` rescan · `Esc` stop · `Home` top · `End` latest |
| Arena | the panes | `Enter` run all · `←` `→` slot · `+` `-` add, remove · `Z` zoom · `F5` pick winner · `i` prompt · `a` to slot A · `b` to slot B · `<` move left · `>` move right · `Q` slot precision · `K` slot top-k · `R` reference · `y` pair / all slots · `r` rescan · `Esc` stop · `Home` top · `End` latest |
| Arena | token table | `Enter` run all · `+` `-` add, remove · `Z` zoom · `F5` pick winner · `i` prompt · `Space` model actions · `a` to slot A · `b` to slot B · `<` move left · `>` move right · `Q` slot precision · `K` slot top-k · `R` reference · `y` pair / all slots · `r` rescan · `Esc` stop · `Home` top · `End` latest |
| Arena | prompt (a text box) | `Enter` run · `Esc` done · `Ctrl-U` clear · `Ctrl-W` delete word |
| Chat | message (a text box) | `Enter` send · `Ctrl-R` regenerate · `Ctrl-Z` undo · `Ctrl-T` tokens · `Ctrl-Y` send as assistant · `F5` flag good · `F6` flag bad · `F7` flag… · `Esc` keys / stop |
| Chat | transcript (key mode) | `i` message · `[` prev model · `]` next model · `v` raw · `x` context · `F5` flag good · `F6` flag bad · `F7` flag… · `Ctrl-L` new chat · `Home` top · `End` latest · `Esc` stop / back |
| Chat | State panel | `↑` `↓` select · `←` less · `→` more · `Enter` edit / toggle · `a` add memory · `d` delete · `p` pin · `s` session to top |
| Eval | table | `Enter` run · `↑` `↓` row · `o` sort · `f` add file · `Space` model actions · `x` clear files · `O` reverse · `r` rescan · `Esc` stop / back |
| Eval | detail | `Enter` run · `o` sort · `f` add file · `x` clear files · `O` reverse · `r` rescan · `Esc` stop / back |
| Lab | operations | a-z filter · `↑` `↓` op · `Enter` form · `Ctrl-R` run |
| Lab | arguments | `↑` `↓` field · `Enter` edit · `Ctrl-R` run · `b` browse · `+` add item · `Del` unset · `←` previous · `Ctrl-E` raw JSON · `Ctrl-S` save form · `Ctrl-O` load form |
| Lab | result | `↑` `↓` `←` `→` cursor · `[` prev section · `]` next section · `Ctrl-R` run · `o` sort · `O` reverse · `Enter` open · `x` close result · `Ctrl-P` open file · `q` FP32 / N64 · `a` add site |
| Lab | jobs | `↑` `↓` job · `Enter` open result · `c` cancel · `Ctrl-R` run · `Ctrl-P` open file |
| Settings | groups | `↑` `↓` group · a-z filter · `Enter` open |
| Settings | settings list | `↑` `↓` setting · `←` `→` change · `Enter` edit · `Del` default · `b` browse |
| every view | strip | `←` `→` control · `↑` `↓` change · `Enter` press |
<!-- /snapshot:pane-keys -->

The sampling keys work from every pane that is not a text box, in the playground, the
arena and the chat: `t` `T` temperature, `p` `P` top-p, `m` `M` max new tokens (chat: the
reply cap), `s` `S` seed, `z` random seed every run, `q` precision, `k` MoE top-k, `n`
pace, `h` log-prob colours (playground and arena).

### The key reference

`?` twice, or Help, "All keys", opens the key reference: the keys of the current view
first, then what each other view adds. It is as wide as the terminal up to 110 columns.
Opened from the playground it lists:

<!-- snapshot:key-reference -->
**Playground**

| Keys | What the key reference says |
|---|---|
| `Enter` | Enter runs: generate / every arena slot / send / eval suite; the run button does the same, and Esc stops |
| `i` | i or / edits the prompt (Enter runs, Esc leaves) |
| `[` | [ ] cycle the built-in prompts from eval_prompts.json |
| `Ctrl-L` | Ctrl-L clears the output |
| `r` | r rescans \<root>/models and manifest.json |
| `Space` | Space (or right click a model): run here / add to arena / open in chat / show config |
| `↑` `↓` | ↑ ↓ select a model (eval view: a result row) |
| `t` `T` | t T temperature +0.1 / -0.1 (0 = greedy) · p P top-p +0.05 / -0.05 |
| `m` `M` | m M max new tokens: twice / half as many (chat: the reply cap, 8 more / fewer) |
| `s` `S` | s S seed +1 / -1 (pins it) · z random seed every run (chat default) |
| `q` | q FP32 / N64-QAT (live in the playground: re-primes and continues) |
| `k` | k MoE top-k: native → 2 → 4 (live in the playground) |
| `n` | n paces the output at the model's N64 speed (n64_tps) |
| `h` | h colours tokens by log-prob |
| `1` | 1 2 3 4 5 6 open a view: playground, arena, chat, eval suite, lab, settings (c and e also open chat and eval) |
| `Tab` | Tab / Shift-Tab move to the next / previous pane of the view |
| `F2` | F2 mouse on / off (off: the terminal's own text selection works) |
| `F5` | playground: F5 / F6 (g / b, or the marks beside the output's title) flag the generation good / bad |
| `F8` | F8 exports the flag ledger to \<ledger>/export: SimPO pairs, rejected, weighted / plain SFT, sessions |
| `Ctrl-G` | Ctrl-G (or a click on the memory readout): the memory guard until exit, default → off → enforce |
|  | Tools, Open in a browser: this app as a page in a browser on this machine (the address is on the status line and opens once; leaving the app stops the page) |
| `?` | ? explains what has the focus (F9 from anywhere, also while typing); ? again opens this key reference |
| `Ctrl-C` | Ctrl-C quits |
| `a` | State panel: a adds a memory (kind:key=value) · d deletes · p pins |
| `s` | State panel: s moves the session section to the top and back |
| `Ctrl-U` | text boxes: Ctrl-U clear · Ctrl-W delete word · Ctrl-A / Ctrl-E ends |
| `Esc` | Esc stops the running job; otherwise back to the playground |
| `Home` | PgUp PgDn scroll the output · Home / End jump to the top / the latest |
| `←` `→` | strip: ← → pick a control · ↑ ↓ or + - change it · Enter flips a toggle or presses a button |
| `←` `→` | menus: ← → the menu before / after · ↑ ↓ the entry · Enter chooses · + - step a value and keep the menu open · a letter jumps to the next entry that starts with it · Esc closes |
|  | memory: a load or job the guard refuses opens a dialog: 1 this run · 2 this session (this view) · 3 until exit · Esc cancel |
| mouse | mouse: click a menu, a tab, a model, the run button, a control of the strip, a key of the status row, a text box, a pane |
|  | controls: left click = more / toggle, right click = less; the wheel steps a number |
|  | the wheel scrolls what is under the pointer; a scrollbar drags |
|  | rest the pointer on anything and a balloon says what it is, its value, its range and its keys |
|  | State panel: a click selects, a click again edits / toggles / folds, a right click = less |
|  | a double click on a model runs it, on a pane zooms it · a click outside a popup closes it |
| `F1` | F1 (or F10) opens the menu bar on the view's own menu; below 78 columns the menus are behind one Menu button |

**Arena** (what the views before it did not list)

| Keys | What the key reference says |
|---|---|
| `←` `→` | arena: ← → (or , .) focus the previous / next slot · \< > move it |
| `a` | arena: a / b put the highlighted model in slot A / B |
| `+` | arena: + adds the highlighted model as a new slot · - removes the focused slot |
| `Q` | arena: Q / K set the focused slot's precision and MoE top-k (auto follows q / k) |
| `R` | arena: R makes the focused slot the reference of the pair · Z zooms its pane · y pair / all-slots table |
| `F5` | arena: F5 (w, or the winner mark of a pane) the focused slot wins: one preference per other slot |

**Chat** (what the views before it did not list)

| Keys | What the key reference says |
|---|---|
| `Ctrl-Y` | chat: Ctrl-Y sends the text as the assistant's reply (scripted; runs the tag protocol) |
| `Ctrl-R` | chat: Ctrl-R regenerates the last reply (memory restored first) |
| `Ctrl-Z` | chat: Ctrl-Z undoes the last turn and puts its message back |
| `Ctrl-T` | chat: Ctrl-T palette of the 32 specials and 26 moods |
| `Tab` | chat: Tab goes from the message to the transcript, then to the State panel (↑↓ select, ← → adjust, Enter edit / toggle / fold) |
| `Ctrl-L` | chat: Ctrl-L starts a new conversation (memory kept) |
| `[` | chat: [ ] previous / next model (memory and transcript stay) |
| `v` | chat: v raw replies with tags and control tokens |
| `x` | chat: x the exact tokens of the last prompt |
| `F5` | chat: F5 / F6 flag the last reply good / bad (g / b in key mode, or the marks under any reply) |
| `F7` | chat: F7 (f in key mode) flag dialog: reply / window / conversation, label, tags, note, rating, corrected reply, ledger |
| `F3` | chat: after Ctrl-Y replaced a reply, F3 records the pair (original = rejected, yours = chosen) |

**Eval** (what the views before it did not list)

| Keys | What the key reference says |
|---|---|
| `f` | eval: f adds a .txt / .jsonl file · x clears the files |
| `o` | eval: o sorts by the next column, O reverses (or click a column header) |

**Lab** (what the views before it did not list)

| Keys | What the key reference says |
|---|---|
| `Ctrl-R` | lab: Ctrl-R runs the selected op with the form's arguments (job ops go to the Jobs panel) |
| `Ctrl-S` | lab: Ctrl-S saves the form as a JSON file · Ctrl-O loads one · Ctrl-P opens a result file or a job directory |
| `Ctrl-E` | lab form: Ctrl-E switches the selected field between the generated form and raw JSON (the whole form: the Lab menu) |
| `b` | lab form: b opens the directory browser on a path field (↓ does while a path is typed) · a list of numbers and a - b + c are typed as one line · Space folds a list |
| `q` | lab result: q switches a sweep between FP32 and N64 on the same scale · a adds a site to a projection's scatter (coloured by layer) · + / - add a neighbour row to a direction as a term |
| a-z | lab: 5 opens it · in the op browser typing filters the ops (Backspace, Esc clears), ↑ ↓ select, Enter goes to the form |
| `↑` `↓` | lab form: Enter edits / toggles / cycles / picks models / folds a group · + adds a list item · Del unsets (or removes the item) |
| `↑` `↓` `←` `→` | lab result: arrows move the cursor · [ ] switch sections · o sorts by the next column (bars: by size; scatter: colouring), O reverses · Enter opens a head / a tree node / re-queries from a row · Backspace returns · x closes the result |
| `↑` `↓` | lab jobs: Enter opens a finished job's result (from its out_dir when it wrote one) · c cancels a queued or running job |
| `Tab` | lab text box: Tab completes a path (a path field, a form file, a result file) from the file system |

**Settings** (what the views before it did not list)

| Keys | What the key reference says |
|---|---|
| `Del` | settings: ↑ ↓ move · ← → change a choice or step a number · Enter edits a number, a text or a path · Del puts the setting back to its default |
| `b` | settings: b opens the directory browser on a path setting (↓ does while a path is typed) |
| `Enter` | settings, groups: Enter goes to the group's settings or puts the profile under the cursor in use · Del asks to delete that profile |
|  | settings: Space flips a switch or takes the next choice · PgUp PgDn Home End move by a page and to the ends |
|  | settings, directory browser: Enter opens a directory or picks the row · Space picks the row as it is · ← up · . dotfiles · ~ where file browsers open · Esc closes |
| `↑` `↓` | settings: in the groups, typing filters the settings by name |
<!-- /snapshot:key-reference -->

## Mouse

Everything on screen that does something can be clicked: a menu, a tab, the run button,
the memory readout, a model, a control of the strip, a key of the status row, a text box
(the click puts the cursor), a pane, a row of a list, a column header. A left click on a
control is "more" or "toggle", a right click "less". The wheel scrolls what is under the
pointer and steps a number; a scrollbar takes a click and a drag. A double click on a
model runs it, on an arena pane zooms it. A right click on a model, or on a row of the
eval table, opens the model's actions. A click outside a popup closes it.

`F2` (View, Mouse) releases the mouse so that the terminal's own selection works;
`TACHIBANA_MOUSE=0` starts that way. Every balloon is still reachable by `?` and `F9`.
A terminal that reports no pointer motion never opens a balloon by hover; `?` works there
too.

## The views

### Playground

One model, one prompt, a completion that streams into the output.

- **Models** (the pick column): a name line with the architecture badge (`Dense`, `MoE`)
  and a line of figures (N64 speed, RDRAM size, validation CE, parameters where there is
  room); under the list, **Detail** for the highlighted model, wrapped, with nothing cut.
  `↑` `↓` select, `Enter` runs, `Space` (or a right click) opens the model's actions: Run
  here, Add to arena, Open in chat, Show config.
- **Output**: a title row with the model and the variant that ran, the text, and a stats
  row: speed on this machine, speed on the N64, tokens, why it stopped, and the prompt's
  timing where there is room. An empty output says `Pick a model and press Run.` After a
  run, `+ good` and `- bad` at the right of the title flag the generation
  ([flag.md](flag.md)).
- **Prompt**: a header rule that names the preset in use, and the prompt wrapped to at
  most three rows. `i` (or `/`, or a click) edits it; `[` and `]` step through the
  built-in prompts.
- From 160 columns a third column: **Run settings** as labelled rows that act like the
  strip's controls (each with its key), the figures of the last run, the legend of the
  log-prob colours, and the flag marks.

`q` and `k` work while a run streams: the KV cache is re-primed from what is on screen
under the new setting and generation continues.

### Arena

Two or more models on the same prompt and seed, in lockstep, with a table that compares
them token by token.

<!-- snapshot:frame-arena-120x36 -->
```
 ● NAVI tachibana   Model  Sampling  View  Arena  Flags  Tools  Help   ▸ Run both
  1 Playground  2 Arena       3 Chat        4 Eval        5 Lab         6 Settings                         Memory guard
    Tiny dense    2 slots       no turns      not run       no jobs       default             enforce  0 MiB / 48.0 GiB
───────────────━━━━━━━━━━━━━━─────────┬─────────────────────────────────────────────────────────────────────────────────
   Models  2                          │▸ A  Tiny dense (fixture)       N64-QAT │  B  Tiny MoE (fixture)     N64-QAT k=2
 ▸ Tiny dense (fixture)       A Dense │  not run yet                           │  not run yet
     30.0 tok/s  0.50 MB  CE 6.200    │                                        │
   Tiny MoE (fixture)           B MoE │                                        │
     40.0 tok/s  0.60 MB  CE 6.200    │                                        │
                                      │                                        │
 ─ Detail ────────────────────────────┤                                        │
   Tiny dense (fixture)               │                                        │
   id     tiny-dense                  │                                        │
   family Dense                       │                                        │
   stage  fixture_random_init         │                                        │
   shape  4L d64 2Q/1KV · 192 relu2   │                                        │
   quant  sliding KV                  │                                        │
   notes  Random-init test fixture    │                                 ◂ ▸  × │                                 ◂ ▸  ×
          copied from tests/fixtures/ ├─ Token compare  in nats ───────────────┴───────────────── pair A/B   all slots ─
          tiny/tiny-l1; numbers are   │  Run the arena to compare the slots token by token.
          placeholders.               │
                                      │
                                      │
                                      │
                                      │
                                      │
                                      │
                                      │
                                      │
                                      │
                                      │
                                      ├─ Prompt  raw completion ───────────────────────────────────────── preset wired ─
                                      │  The Wired is not merely a network of computers; it is a second layer of
                                      │  reality where
 temp 0.7   top-p 0.90   max 128   seed 42 fixed   precision N64-QAT   top-k native   pace off   heat off
                            Enter run all   ← → slot   + - add, remove   Z zoom   F5 pick winner   F1 menus   ? explain
```
<!-- /snapshot:frame-arena-120x36 -->

- **The panes.** The view opens with the keyboard on the panes. Each pane's first row is
  its slot: the letter, the model and the variant it really runs (bold when the slot has a
  precision or top-k of its own); a pane that has not run says `not run yet`. Its foot has
  the speed, the token count, `winner`, and `◂ ▸ ×` to move or remove the slot. `←` `→`
  (or `,` `.`) focus a slot; `a` / `b` put the highlighted model in slot A / B; `+` adds
  it as a new slot, `-` removes the focused one; `<` `>` move it; `Q` / `K` give it its
  own precision / MoE top-k; `Z` zooms its pane.
- **The slot bar** (`A  B  [C]  D  +`) appears above the panes only while some pane is
  hidden: when one is zoomed, or with more slots than the grid holds.
- **Token compare.** `pair A/B` compares two slots position by position (token, log-p and
  entropy for each side, and the difference `B - A`), with one line under it: how many
  tokens are the same, where they first differ, the rows shown. `all slots` has a row per
  slot and the share of positions at which each two slots chose the same token. `y` (or a
  click on the title's two words) switches; `R` makes the focused slot the reference of
  the pair. From 160 columns the table is a column of its own beside the panes, with the
  run settings under it; up to 197 columns two panes then stand one above the other.
- **The model list** is the pick column from 100 columns. Below that it is a popup: it
  opens when `Tab` or Arena, "Model list" brings the keyboard to it, or `↑` / `↓` pick a
  model, and `Esc`, `Enter` (which also runs), `Tab` or a click beside it closes it. A
  model's row shows the letters of the slots it is in.
- **Winner.** `F5` (or `w` with the keyboard on the panes, or a click on `winner` in a
  pane's foot) records that the focused slot won the last run: one preference per other slot ([flag.md](flag.md)). The
  winner's pane then shows `◆ winner`.

The same model in both slots becomes top-k 2 against top-k 4 for a MoE and FP32 against
N64-QAT otherwise.

### Chat

A multi-turn conversation with the agent memory and the token protocol
([README](../README.md#chat)).

<!-- snapshot:frame-chat-120x36 -->
```
 ● NAVI tachibana   Model  Sampling  View  Chat  Flags  Tools  Help   ▸ Send
  1 Playground  2 Arena       3 Chat        4 Eval        5 Lab         6 Settings                         Memory guard
    Tiny dense    2 slots       no turns      not run       no jobs       default             enforce  0 MiB / 48.0 GiB
─────────────────────────────━━━━━━━━━━━━━━───────────────────────────────┬─────────────────────────────────────────────
   Chat  Tiny dense (fixture)  N64-QAT                                    │  State
                                                                          │ ▾ Identity, bond, mood ─────────────────────
   Type a message and press Send.                                         │   name       ? (unknown)
                                                                          │   nick       -
                                                                          │   tier       stranger  (2·aff + trust = 0)
                                                                          │   affinity   +0
                                                                          │   trust      +0
                                                                          │   playful    +0
                                                                          │   wired      0
                                                                          │   mood       idle (1 of 26)
                                                                          │ ▾ Context ──────────────────────────────────
                                                                          │   card for the next turn
                                                                          │   [U:?|B:stranger(a+0,t+0,p+0,w0)]
                                                                          │   no turn yet
                                                                          │ ▾ Memory  0 of 128 ─────────────────────────
                                                                          │   + add      kind:key=value
                                                                          │ ▾ Episodes  0 of 32 ────────────────────────
                                                                          │ ▾ Tools  0 ─────────────────────────────────
                                                                          │ ▸ Session ───────────── 19 settings, folded
                                                                          │ ▸ Tokens ────────────────── 32 rows, folded
                                                                          │ ▸ Not simulated ──────────── 4 rows, folded
                                                                          │ ▸ Log ─────────────────────── 1 row, folded
                                                                          │
                                                                          │
                                                                          │
                                                                          │
                                                                          │
                                                                          │
 ▸ Message ───────────────────────────────────────────────────────────────┤
   ▌ type a message                                                       │
 temp 0.7   top-p 0.90   reply 64   seed random   precision N64-QAT   pace off
             Enter send   Ctrl-R regenerate   Ctrl-Z undo   Ctrl-T tokens   Ctrl-Y send as assistant   F1 menus   F9 explain
```
<!-- /snapshot:frame-chat-120x36 -->

- **Message**: the text box at the bottom has the keyboard when the view opens. `Enter`
  sends; `Ctrl-Y` sends the text as the assistant's reply (scripted: it runs the tag protocol and
  replaces the last reply); `Ctrl-R` regenerates; `Ctrl-Z` undoes the last turn; `Ctrl-T`
  opens the token palette (the 32 specials and the 26 moods). `Esc` stops a reply, or
  gives the transcript the keyboard.
- **Transcript** (key mode): `[` `]` switch the model (memory and transcript stay), `v`
  shows replies raw, `x` shows the exact tokens of the last prompt, `Ctrl-L` starts a new
  conversation, `Home` / `End` jump, `i` goes back to the message. Each reply has one row
  of figures: `+ good` and `- bad`, tokens, speed, seed, why it stopped (a second row
  where one is too short).
- **State panel**: sections that fold (`▾` open, `▸` folded): Identity, bond, mood;
  Context (the memory card for the next turn and one row about the last turn, whose
  balloon has its figures); Memory; Episodes; Tools; Session; Tokens; Not simulated; Log. `↑` `↓` select, `←` `→` adjust, `Enter` edits, toggles or
  folds, `a` adds a memory (`kind:key=value`), `d` deletes, `p` pins, `1` to `9` jump to a
  section, `s` moves Session to the top and back. **Session, Tokens, Not simulated and Log
  start folded.** Session holds the settings of this conversation (context cap, reply cap,
  KV mode, history, stop, card and the switches) and its figures (N64 speed, the
  transcript's size, the last turn's make-up). What a new conversation starts with is
  Settings, Chat.
- Below 100 columns the State panel is a popup that is up while it has the keyboard. From
  160 columns the sampling values are rows at the top of the State column.
- `Tab` walks message, transcript, State panel. Chat, "State panel" goes straight to the
  panel.

The seed is random every turn in chat by default (each reply shows the one it used);
playground and arena default to a fixed seed.

### Eval

The eval suite: every runnable model in FP32 and N64-QAT, a MoE also at its other top-k
values, over the built-in prompts and the files added.

<!-- snapshot:frame-eval-120x36 -->
```
 ● NAVI tachibana   Model  Sampling  View  Eval  Flags  Tools  Help   ▸ Run eval
  1 Playground  2 Arena       3 Chat        4 Eval        5 Lab         6 Settings                         Memory guard
    Tiny dense    2 slots       no turns      not run       no jobs       default             enforce  0 MiB / 48.0 GiB
───────────────────────────────────────────━━━━━━━━━━━━━━───────────────────────────────────────────────────────────────
 ▸ Eval suite  not run  2 models in FP32 and N64-QAT, a MoE also at other top-k
   model                      variant              CE    val CE       PPL   ReLU² %   N64 tok/s   RDRAM MB   Mac tok/s
   Press Run eval to score every model.


 ─ Detail ─────────────────────────────────────────────────────────────────────────────────────────────────────────────
   The figures of the cursor row appear here.
   ... 22 rows of the body left out ...

 files eval_prompts.json   add file   clear files
                                  Enter run   ↑↓ row   o sort   f add file   Space model actions   F1 menus   ? explain
```
<!-- /snapshot:frame-eval-120x36 -->

- **The table** has nine columns: model, variant, CE, val CE, PPL, ReLU² %, N64 tok/s,
  RDRAM MB, Mac tok/s. All nine fit at 120 columns; a narrower terminal drops columns
  from the end and never cuts a model id, and the detail lists what the dropped columns
  said. The lowest CE on the N64 is marked `◆`. `o` sorts by the next column, `O`
  reverses, a click on a header sorts by it; each header has a balloon that defines the
  column.
- **Detail** is about the cursor row: CE by prompt and the model's figures at the left,
  bars at the right (expert load, ReLU² active by layer). From 160 columns it stands
  beside the table. `PgUp` / `PgDn` and the wheel scroll it.
- **Files** are on the strip: `f` (or `add file`) adds a `.txt` or `.jsonl` prompt file,
  `x` clears them. The suite runs as the `eval` operation's job, so its report is what
  that operation writes for every front end: a folder named after the job in the reports
  directory (`<root>/reports` unless Settings, Paths says otherwise) with `report.md`,
  `result.json` and `status.json`. The strip names it.
- The view opens with the table focused. Model actions (`Space`, the Model menu, a right
  click on a row) act on the model of the cursor row.
- The suite keeps running when another view is in front; the Eval tab shows its progress.

### Lab

One generic front end for every operation of the registry: [tui-lab.md](tui-lab.md). For
mechanistic interpretability workflows and external glass-box engines, see
[mechinterp.md](mechinterp.md) and [glassbox-providers.md](glassbox-providers.md).

### Settings

Every setting, by group, with its value, who it applies to and where the value comes
from. What the settings are and who reads them: [settings.md](settings.md).

<!-- snapshot:frame-settings-120x36 -->
```
 ● NAVI tachibana   Model  Sampling  View  Settings  Flags  Tools  Help   ▸ Run
  1 Playground  2 Arena       3 Chat        4 Eval        5 Lab         6 Settings                         Memory guard
    Tiny dense    2 slots       no turns      not run       no jobs       default             enforce  0 MiB / 48.0 GiB
─────────────────────────┬─────────────────────────────────────────────━━━━━━━━━━━━━━───────────────────────────────────
 ▸ Settings              │  Sampling  what a new session starts with
 ▸ Sampling            9 │  setting                       value                 applies to      comes from
   Chat               13 │▸ Temperature                   0.7                   shared          built in               █
   Arena               4 │  Top-p                         0.9                   shared          built in               █
   Eval                3 │  Max new tokens                128                   shared          built in               █
   Paths               4 │  Seed                          42                    profile         built in               █
   Memory guard        3 │  Random seed every run         ○ off                 profile         built in               █
   Threads             1 │  Precision                     N64-QAT               shared          built in               █
   Display             7 │  MoE top-k                     native                shared          built in               │
   Mouse and keys      4 │  Pace output at N64 speed      ○ off                 this app        built in               │
   MCP and profiles    1 │  Colour tokens by log-prob     ○ off                 this app        built in               │
   About                 │                                                                                             │
                         ├─ Chat  what a new conversation starts with ─────────────────────────────────────────────────│
 ─ Profiles ─────────────┤  Context cap                   the model's own       shared          built in               │
   ● default      in use │  Reply cap                     128                   shared          built in               │
                         │  KV mode                       stream                shared          built in               │
   a profile is a named  │  History                       fit                   shared          built in               │
   set of overrides      │  Stop on                       eos+end               shared          built in               │
                         │  Memory card                   verbose               shared          built in               │
                         │  Recall episodes               ● on                  shared          built in               │
                         │  Learn from what the user s…   ● on                  shared          built in               │
                         │  Run tags the model writes …   ● on                  shared          built in               │
                         ├─ Temperature  sampling.temperature ───────────────────────────────────────── setting 1 of 9 ─
                         │  Sampling temperature; 0 is greedy.
                         │  range       0 to 2, in steps of 0.1   built-in default  0.7
                         │  key         t T change it for the session only; this value is what a new session starts
                         │              with
                         │  applies to  this app; a headless run started with --settings shared, or with a profile
                         │  order       the call's argument, the session, a profile, this saved value, the built-in
                         │  headless    a result that was filled from this value lists it under settings.applied
 profile default   new profile   reset this group                              not saved: this run has no settings file
                                              ↑↓ group   a-z filter   Enter open   Tab next pane   F1 menus   ? explain
```
<!-- /snapshot:frame-settings-120x36 -->

- **Groups** (left): the ten groups with the number of their settings, About, and under
  them the profiles (`default` is "no profile"). Typing filters the settings by name
  (`Backspace` deletes, `Esc` clears). `Enter` on a group goes to its settings; `Enter` on
  a profile puts it in use; `Del` on a profile asks before deleting it.
- **The list** (right): one row per setting: `setting / value / applies to / comes from`.
  `↑` `↓` move; `←` `→` step a number or a choice; `Enter` flips a switch, takes the next
  choice, or opens an edit box in the row for a number, a text, a path, a list of files or
  a sort; `Space` flips or steps; `Del` puts the setting back to its built-in default;
  `b` on a path row opens a directory browser (it only reads).
- **The panel** under the list (beside it from 160 columns) is about the cursor row: what
  it is, its range or choices and its built-in default, the key that changes it for a
  session, who it applies to, the order of precedence, and what a headless result reports.
- **A change is applied at once and saved at once**; the status row says
  `saved: <setting> = <value>`. When the environment, a flag, the profile in use or a
  session value outranks the saved value, the row shows the value in force, the saved one
  after it, and names what holds under "comes from".
- **The strip**: `profile <name>` (`default` with none), `new profile`, `reset this group`,
  and at the right the file the tab saves to. The Settings menu also has "Back to the
  default (this setting)", "Browse for a path", "Rename…", "Delete…" and "Show the settings
  file". The scrollbars of the tab take a click and a drag.
- **About** (the last rows of the list) is read only: the version, the models root in
  force and where it comes from, the settings file, the profile, the number of operations
  and models.

A run with no settings file (`--no-settings`, or a file that could not be read) changes
the running app only; every change then says
`not saved: this run has no settings file`.

## Dialogs and popups

A box always means "this floats above the page": a menu, a balloon, a dialog, a popup.
Each has its title on the border.

- **Model actions** (`Space` or a right click on a model): Run here, Add to arena, Open in
  chat, Show config.
- **Config** (Show config): the model's `config.json` with its shape and directory.
- **Token palette** (`Ctrl-T` in chat): `Enter` puts the selected token into the message.
- **Flag** (`F7` in chat): the scope, label, tags, note, rating, corrected reply and
  ledger of a flag, then `Ctrl-S` Save flag, `F8` Export training files, `Esc` Cancel
  ([flag.md](flag.md)).
- **Memory guard**: below.

## The memory guard

Every view loads its models through the memory governor and has its KV caches on the
governor's books ([resources-policy.md](resources-policy.md)): one session per pane of a
playground or arena run while the run lasts, the chat's session at its context cap from
its first turn until the chat view is left or another model is selected, and whatever a
lab op reserves. The eval view's loads are checked too; it reserves no session for the
variant it scores.

- **The readout** at the right of the tabs: `<policy>  <reserved> / <available>`. A click
  on it, `Ctrl-G` in any view, or Tools, "Memory guard until exit" walks the until-exit
  policy: default, off, enforce, default. `default` follows what the settings, the
  environment and the session say; `warn` is not in that cycle (set it in Settings, Memory
  guard, with `TACHIBANA_MEM_GUARD=warn`, with the `resources_policy` op, or as a lab
  form's `mem_guard`).
- **A refusal opens a dialog.** A load, session or job that would not fit is not started,
  and a refused raise of the chat's context cap leaves the cap as it was. The dialog,
  titled `Memory guard`, says first what did not happen, then the governor's numbers, then
  four choices:

  | Choice | Key | Scope it sets |
  |---|---|---|
  | Run anyway (this run) | `1` | that one call; for a job op, the job. Nothing lasting is set |
  | Run anyway (this session) | `2` | the session of the view: the lab tab; the arena until it is left; playground, chat and eval together |
  | Run anyway (until exit) | `3` | the process: every view and every job until the TUI exits |
  | Cancel | `Esc` | none; nothing is loaded |

  `↑` `↓` and `Enter`, or a click, choose as well. For a cap raise the choices read
  "Raise anyway". None of the three is saved: the saved policy is Settings, Memory guard,
  Policy, and it sits below all of them.
- **Under policy `warn`** a run that does not fit goes ahead and the warning is shown on
  the status row (`! memory guard: <what> is short by <bytes>; going ahead (policy warn),
  it may swap`). A worker's progress line does not replace it; any other message does.
- **The arena's ask-first budget.** Settings, Arena, "Ask before loading more than" (or
  `TACHIBANA_MEM_LIMIT_MB`) adds a budget apart from the governor: an arena run that
  would load more than that many MiB (twice the size of `model.safetensors` for each model
  not yet loaded) raises the same dialog before the governor is asked. Off, only the
  governor decides. It applies to the TUI's arena only.

## Themes

Eighteen themes. Pick one in View, Theme (with a live preview) or in Settings, Display,
Theme; the setting is `display.theme` and the default is `tokyo-night`. A theme gives a colour
to each of 22 roles (the page, raised surfaces, the selection, rules, text in three
strengths, the accent, the focus, busy, good / warn / error, FP32, N64, the two
architecture badges, three log-probability steps, bars, text on the run button). The
views ask for roles, never for a hue, so every theme colours every view. Whatever the
theme: N64-side values (N64-QAT, N64 tok/s, RDRAM) have one hue, float-side values (FP32)
another, and the run button is the only filled control.

<!-- generated:themes -->
| Name (the setting's value) | Shown as | Kind | Palette | About |
|---|---|---|---|---|
| `copland` | Copland | dark | tachibana | A sapphire-blue field with ice-blue ink, a cyan accent, amber for the console and lilac for the float reference. |
| `night` | Night | dark | tachibana | The default theme's hues on a near-black field, for a dim room or an OLED panel. |
| `silver` | Silver | light | tachibana | A light theme: a cool silver-grey field with navy ink and darkened data hues. |
| `classic` | Classic | dark | tachibana | The original look: a near-black field with ivory ink, crimson for what is live or wrong, amber for the console and cold blue for the float reference. |
| `dracula` | Dracula | dark | Dracula Theme, MIT | The Dracula palette: a slate-violet field with a cyan accent, orange for the console and purple for the float reference. |
| `catppuccin-mocha` | Catppuccin Mocha | dark | Catppuccin, MIT | Catppuccin's darkest flavour: a soft indigo-grey field with pastel hues and mauve as the accent. |
| `catppuccin-latte` | Catppuccin Latte | light | Catppuccin, MIT | Catppuccin's light flavour: a pale grey-blue field with slate ink; the hues are darkened until they read as text. |
| `solarized-dark` | Solarized Dark | dark | Solarized, MIT | Solarized on its dark teal base, with the accent colours lifted until they read as text. |
| `solarized-light` | Solarized Light | light | Solarized, MIT | Solarized on its cream base, with the accent colours darkened until they read as text. |
| `nord` | Nord | dark | Nord, MIT | Nord: a Polar Night field, Frost blues for the accent and the float reference, Aurora colours for status and the console. |
| `gruvbox-dark` | Gruvbox Dark | dark | Gruvbox, MIT/X11 | Gruvbox dark at medium contrast: a warm charcoal field with cream ink and an orange accent. |
| `gruvbox-light` | Gruvbox Light | light | Gruvbox, MIT/X11 | Gruvbox light at medium contrast: a cream field with dark brown ink and an orange accent. |
| `tokyo-night` | Tokyo Night | dark | Tokyo Night, MIT | The default: Tokyo Night in its darker Night variant, an ink-blue field with a blue accent, sand yellow for the console and purple for the float reference. |
| `rose-pine` | Rose Pine | dark | Rose Pine, MIT | The main Rose Pine variant: a dusky aubergine field with soft ink, iris as the accent, rose for the console and pine for the float reference. |
| `minimal` | Minimal | dark | tachibana | Neutral greys with a single blue accent; the data hues are kept soft so the screen stays close to monochrome. |
| `cyberpunk` | Cyberpunk | dark | tachibana | Deep blue-black with a magenta accent and cyan for focus and live things; acid yellow marks the console. |
| `ocean` | Ocean | dark | tachibana | A deep sea-blue field with pale blue ink and a seafoam accent; sand and coral carry the warm data. |
| `retro` | Retro | dark | tachibana | An amber phosphor terminal: brown-black field and amber ink in three strengths, with tinted phosphors for the data. |
<!-- /generated:themes -->

The community themes use colours from the following palettes, with thanks to their
authors: Dracula (Dracula Theme, MIT), Catppuccin Mocha and Latte (Catppuccin, MIT),
Solarized (Ethan Schoonover, MIT), Nord (Sven Greb, MIT), Gruvbox (morhetz, MIT/X11),
Tokyo Night (Enkia, MIT) and Rosé Pine (Rosé Pine, MIT). Which colour plays which role,
the derived in-between steps, and the lightness adjustments that bring some colours up to
the contrast floors are tachibana's own; the palettes' authors have not reviewed or
endorsed them. Copland, Night, Silver, Classic, Minimal, Cyberpunk, Ocean and Retro are
original to tachibana.

`tools/themes.json` holds every theme's values (a 24-bit colour and a 256-colour index
per role) with its source and licence; `tools/gen_themes.py` writes the table of
`src/themes.rs` from it, which the terminal and the web UI both read, and the theme tests
hold every theme to the same contrast and distinctness checks.

## Colour depth, `NO_COLOR` and characters

The depth is found once at start: `NO_COLOR` set (to anything) means no colour;
`COLORTERM` containing `truecolor` or `24bit` means 24-bit; otherwise 256 colours.
Settings, Display, "Colour depth" forces any of the three (`auto`, `24-bit`, `256`,
`none`); `NO_COLOR` outranks the saved value. In 256 colours every role has its own
hand-picked index, so the roles stay apart.

Colour is never the only carrier of a state. Without colour the frame is drawn with
attributes and words:

| What | Without colour |
|---|---|
| labels, units, placeholders, entries that do not apply | dim |
| the focused pane's title and caret, the accent, warnings and errors | bold; the caret `▸` is still there |
| the cursor row of the focused list, the open menu, the run button | reversed |
| FP32 / N64-QAT, Dense / MoE | the words themselves are always printed |
| good, warning, error | a `+`, `!` or `×` before the text |
| a switch | `● on` / `○ off` |
| the four log-probability steps | plain, underlined, bold and underlined, reversed |

Every cell of the frame holds one character of width one; beyond that the TUI draws with
whatever Unicode it needs (box drawing, block elements, arrows, the braille of the lab's
scatter). A control character in a model's text is shown as its control picture (`␛` for
an escape; in a one-line cell a line feed is `¶`), so it never reaches the terminal and
cannot move the cursor. Settings, Display,
"Glyphs" set to ASCII rewrites the frame's own box-drawing and symbol characters in plain
ASCII for a font without them; the characters of data (a model's text, the plots of the
lab's results) stay as they are.

## Tests

The TUI's tests draw through ratatui's `TestBackend` and are in `src/tui/tests/`, one file
per area: `cargo test --bin tachibana` runs them, `cargo test --bin tachibana lab_` the
lab's. They build the app on the built-in settings with no settings file, so nothing on
the developer's machine reaches them.
