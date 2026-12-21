# Settings

A setting is a named value that outlives one run: a sampling default, what a new chat
starts with, where reports go, the memory guard's policy, the theme. One table in the code
defines every setting (`settings::DEFS` in `src/settings.rs`): its key, its name, its type
and range, its built-in default, who reads it, and which environment variable or flag also
sets it. The Settings tab of the TUI, the validation of a settings file, the
`settings_get` operation, the balloon of a setting and the table at the end of this page
all come from that one table.

The TUI reads and writes a settings file. A headless run (a CLI command, `call`, the MCP
server) reads none unless its own command line asks for it.

## Who reads the settings

| Front end | By default | When asked |
|---|---|---|
| TUI | reads the user's settings file and saves to it from the Settings tab | `--no-settings`: built-in defaults only, nothing read or saved. `--settings FILE`: that file instead of the user's. `--profile NAME`: that profile of the file |
| CLI | reads nothing | `--settings shared` or `--settings FILE`, `--profile NAME` |
| MCP server | reads nothing | the same flags, in the server's `args` |

No environment variable selects a settings file or a profile. A pipeline or a test that
starts the binary without those flags gets the built-in defaults whatever the machine's
owner has saved, and its results carry no `settings` block: they are what they were before
settings existed.

Every setting has one of three scopes, shown in the Settings tab as "applies to":

- **this app**: read by the TUI only.
- **shared**: read by the TUI, and by a headless run started with `--settings` or a profile.
- **profile**: read by the TUI; a headless run reads it only from a profile that sets it.
  The TUI's own saved value is not passed on. The two seeds and the chat's system prompt
  are of this kind: a saved seed must not quietly make an agent's runs deterministic.

<!-- generated:settings-scopes -->
| Applies to | Settings |
|---|---|
| shared (21) | `sampling.temperature`, `sampling.top_p`, `sampling.max_tokens`, `sampling.precision`, `sampling.top_k`, `chat.ctx_cap`, `chat.reply_cap`, `chat.kv_mode`, `chat.history`, `chat.stop`, `chat.card`, `chat.episodes`, `chat.heuristics`, `chat.exec_tags`, `chat.sim_tools`, `chat.auto_episode`, `paths.models_root`, `memory.policy`, `memory.headroom_mb`, `memory.safety`, `threads.default` |
| profile (4) | `sampling.seed`, `sampling.seed_random`, `chat.seed_random`, `chat.system` |
| this app (24) | `tui.pace`, `tui.heat`, `arena.start_slots`, `arena.table`, `arena.table_rows`, `memory.arena_limit_mb`, `eval.builtin`, `eval.files`, `eval.sort`, `paths.reports`, `paths.flags`, `paths.browse`, `display.theme`, `display.depth`, `display.density`, `display.glyphs`, `display.measure`, `display.start_view`, `display.hints`, `mouse.capture`, `mouse.balloons`, `mouse.dwell_ms`, `mouse.double_ms`, `tui.profile` |
<!-- /generated:settings-scopes -->

## The file

One file, `settings.json`, in a directory named `tachibana` under the user's configuration
directory: `$XDG_CONFIG_HOME` when it is set to an absolute path, else `.config` under
`$HOME` (on macOS too), else `%APPDATA%` on Windows. This page writes it as
`<config>/tachibana/settings.json`. It is outside the repository and outside the models
root, and no path is compiled into the binary. Help, About in the TUI and `settings_get`
show the file a run uses.

```json
{
  "schema": "tachibana/settings/v1",
  "values": {
    "sampling.temperature": 0.3,
    "sampling.precision": "fp32",
    "memory.policy": "warn",
    "display.theme": "night"
  },
  "profiles": {
    "agent-eval": {
      "extends": "builtin",
      "values": { "sampling.temperature": 0.0, "sampling.seed": 42, "sampling.seed_random": false }
    },
    "n64-strict": {
      "extends": "shared",
      "values": { "sampling.precision": "n64-qat", "memory.policy": "enforce" }
    }
  },
  "tui": { "profile": null, "last_view": "playground" }
}
```

- `values` holds the saved settings by key. Only a value that differs from the built-in
  default is stored, so an empty `values` means "all defaults".
- `profiles` holds the named profiles (next section).
- `tui` holds what belongs to the app alone: the profile it uses (`profile`), and what it
  remembers between runs when a setting asks for it (the last view, the last arena slots,
  the last directory browsed). `tui.profile` is valid only here: inside `values` or a
  profile it is reported as unreadable.
- A key this version does not know is not used, reported, and kept when the file is
  rewritten (the TUI on its status line, a headless run on stderr; the run goes on).
- A value of the wrong type or out of range is ignored for that key and kept when the file
  is rewritten. The TUI reports it on its status line (`! settings: ...`) and uses the
  default; a headless run that was asked to read the file stops with a usage error (exit
  code 2) that names the key and the range.
- A file that is not JSON, has no `schema`, or has another schema version is refused whole
  and never rewritten. A headless run stops with exit code 2. The TUI starts on the
  built-in defaults with **no save target** and says why on the status line: a save would
  replace the file that could not be read.
- A save goes through a temporary file beside the target and a rename. Two writers of one
  file (the TUI, and a server started with `--settings-write`) do not merge: the last one
  to save writes the whole file.

## Profiles

A profile is a named set of overrides. It `extends` one of two things, which say where a
key it does not set comes from:

- `"builtin"`: the built-in defaults. The saved `values` are not read at all, so the
  profile means the same on every machine.
- `"shared"`: the saved `values` of the file (for a headless run: the shared ones), then
  the built-in defaults.

A profile is selected for one run with `--profile NAME`. The TUI can also store the choice
(`tui.profile`, the setting "Profile this app uses"). A profile name is at most 64
characters, has no control characters and no blank at either end, and is not `shared` or
`builtin`.

In the Settings tab a profile is made from what is set now (it then extends the saved
settings and takes the shared and profile-scope values in force that differ from the
built-in defaults), renamed, deleted and put in use; the tab does not edit a profile's own
values one by one. A profile file for an agent's project is written with `settings_write`
or by hand.

## The flags

```
--settings shared|FILE   read the user's settings file (shared) or FILE
--profile NAME           use that profile of the file (the user's file unless --settings FILE)
--no-settings            built-in defaults only: nothing is read, nothing is saved
--settings-write         a headless run may write the settings file the TUI reads
```

They go **before** the command (`tachibana --profile agent-eval generate ...`). For `mcp`
they may also follow it (`tachibana mcp --settings shared`). After any other command
`--settings` and `--profile` are that operation's own arguments, and a misplaced flag is a
usage error that says where it goes.

- `--settings shared` with no file yet is no saved values: nothing is filled, and nothing
  fails. `--settings FILE` with no such file is a usage error.
- `--profile NAME` without `--settings` looks in the user's file. A profile the file does
  not have is a usage error that lists the ones it has. (The TUI, given a profile that
  does not exist, starts on the built-in defaults with no save target and says so.)
- `--no-settings` excludes `--settings` and `--profile`.
- `--settings-write` is for a headless run; the TUI writes its own file and refuses the
  flag.

## The three MCP modes

An agent's harness picks a mode by how it starts the server, in its `.mcp.json`
(`<binary>` is the built `tachibana`):

```json
{
  "mcpServers": {
    "tachibana":         { "command": "<binary>", "args": ["mcp"] },
    "tachibana-shared":  { "command": "<binary>", "args": ["mcp", "--settings", "shared"] },
    "tachibana-profile": { "command": "<binary>", "args": ["mcp", "--profile", "agent-eval"] },
    "tachibana-project": { "command": "<binary>", "args": ["mcp", "--settings", "./tachibana.settings.json", "--profile", "agent-eval"] }
  }
}
```

| Mode | The server reads | An argument the caller leaves out is filled from | Meant for |
|---|---|---|---|
| **defaults** (`mcp`) | nothing | nothing: the operation's own default applies, as always | pipelines that must not depend on a person's machine |
| **shared** (`--settings shared`, or `--settings FILE`) | the file's saved values of scope shared | those values | an agent working beside the owner, on the owner's defaults |
| **profile** (`--profile NAME`, with the user's file or `--settings FILE`) | that profile | the profile's values; then, if it extends `shared`, the saved shared values | a named, repeatable workflow; a file kept with the agent's project |

`settings_get` reports the mode as `builtin`, `shared` or `profile`. In every mode:

- `tools/list` is the same: schemas and their defaults are the registry's. Settings never
  rewrite a schema.
- The server's `instructions` say that defaults for arguments left out may come from a
  settings profile, that `settings_get` shows which, and that every result that used one
  says so.
- A value is filled only when somebody set it: the session (`settings_set`), the profile
  or the file. A built-in default of the settings table is never pushed into an
  operation, because operations have their own defaults (`recall` samples at temperature
  0, not 0.7).

## What a result reports

Before an operation runs, the settings supply values **only for arguments the caller left
out**. The result echoes a filled argument as it echoes any argument, and carries one more
block:

```json
"settings": {
  "mode": "profile",
  "profile": "agent-eval",
  "file": "<the settings file>",
  "sha256": "<SHA-256 of that file>",
  "applied": { "temperature": 0.0, "max_tokens": 4, "seed": 42 }
}
```

- `applied` lists what the settings changed for this call compared with a run without
  them. A filled argument is listed under the argument's name and in the argument's shape
  (`"variant": {"quant": "fp32"}`, `"config": {"kv_mode": "reset"}`), so `applied` can be
  sent back as arguments. A setting that is not an argument but is in force for the run is
  listed by its key: `threads.default`, `memory.policy`, `memory.headroom_mb`,
  `memory.safety`, `paths.models_root`, each only when the settings' value is the one that
  holds (an environment variable or a flag that outranks it takes it off the list).
- `mode`, `profile`, `file`, `sha256` and `applied` are always there; `profile`, `file`
  and `sha256` are `null` where there is none. A value that came from `settings_set` adds
  `"session": [names]`.
- An argument the caller gave wins and is not listed.
- A call that nothing touched has no `settings` block. In defaults mode that is every
  call.
- Under a profile or file that sets one of the five keys above, every result carries the
  block, the small ones included (`models`, `tokenize`, each polled `job_status`).

With the block a result can be reproduced from what the caller sent plus the named file at
that hash, or, without the file, by sending the `applied` arguments.

## Which argument a setting fills

The rule is the same for every operation and is driven by the table, not by operation
names:

<!-- generated:settings-fill -->
| Setting | Fills |
|---|---|
| `sampling.temperature` | `temperature` |
| `sampling.top_p` | `top_p` |
| `sampling.max_tokens` | `max_tokens` |
| `sampling.seed` | `seed`, only when the "random seed" switch that applies is set to off |
| `sampling.precision` | `quant` inside the top-level `variant` object |
| `sampling.top_k` | `top_k` inside the top-level `variant` object |
| `chat.ctx_cap` | `ctx_cap` inside `config` of `chat_open` and `chat_script` |
| `chat.reply_cap` | `reply_cap` inside `config` of `chat_open` and `chat_script` |
| `chat.kv_mode` | `kv_mode` inside `config` of `chat_open` and `chat_script` |
| `chat.history` | `history` inside `config` of `chat_open` and `chat_script` |
| `chat.stop` | `stop` inside `config` of `chat_open` and `chat_script` |
| `chat.card` | `card` inside `config` of `chat_open` and `chat_script` |
| `chat.episodes` | `episodes` inside `config` of `chat_open` and `chat_script` |
| `chat.heuristics` | `heuristics` inside `config` of `chat_open` and `chat_script` |
| `chat.exec_tags` | `exec_tags` inside `config` of `chat_open` and `chat_script` |
| `chat.sim_tools` | `sim_tools` inside `config` of `chat_open` and `chat_script` |
| `chat.auto_episode` | `auto_episode` inside `config` of `chat_open` and `chat_script` |
| `chat.system` | `system` inside `config` of `chat_open` and `chat_script` |
| `threads.default` | `threads` or `workers` (the first one the op's schema declares) |
<!-- /generated:settings-fill -->

- A setting fills an argument only if the operation's own input schema declares a property
  of that name at the top level, and the caller did not send it. Nothing is written inside
  a wrapped tool's `spec`, inside `sides` / `models` entries, or into an operation that
  does not declare the argument.
- `sampling.precision` and `sampling.top_k` fill `variant` only when the caller sent
  neither `variant` nor `models` / `sides`.
- Seeds. A seed left out is drawn at random and returned, as always, unless the switch
  that applies is set to off: `chat.seed_random` for the operations that start a
  conversation (`chat_open`, `chat_script`, `chat_load`), `sampling.seed_random` for every
  other operation with a `seed`. Then `seed` is filled with `sampling.seed`. Both switches
  are of scope profile, so a headless run fixes its seeds only from a profile (or from
  `settings_set`).
- An operation that addresses a session that already exists (it takes `session_id` or
  `env_id`) is never filled: the session's own configuration holds there.
- `threads.default` would fill a top-level `threads` or `workers`. No operation has one
  today (every thread count is inside a `spec`), so the setting acts as the run's default
  thread count, which every wrapped tool asks for, and is listed in `applied` by key.
- The memory-guard settings and the models root are not arguments. They configure the
  governor and the root when the run starts.

## The settings operations

Three operations, all sync, in the group "Settings" ([mcp.md](mcp.md#settings) has the
argument and result fields):

- **`settings_get`** takes no arguments. It returns the mode, the profile, the file and
  its SHA-256, whether this run may write the user's file (`write_allowed`), the session
  values, the profile names, the problems found in the file, and one row per setting:
  the columns of the table below plus `value` (in force), `source` and `from` (where it
  comes from), `read` (this run reads it from the file or profile it was started with),
  `settable` (`settings_set` takes it) and `saved` (the file's own value when something
  outranks it).
- **`settings_set {values, scope: "session"}`** changes values for this connection or
  process only, in memory. `null` clears a key. Results then list the argument under
  `session`. It takes the settings a headless run reads, and refuses three kinds with a
  message that says what to use instead: `memory.policy` (use `resources_policy`, the one
  path of the memory guard); `memory.headroom_mb`, `memory.safety` and
  `paths.models_root` (they configure the run when it starts); and every setting of scope
  this app.
- **`settings_write {path, values?, profile?, extends?, from?}`** writes a settings file
  at an **explicit path**; it never picks a location. `profile` writes the values into
  that profile (created when missing; `extends` says what it extends, `builtin` for a new
  one). `from: "effective"` starts from what is in force for this run now (the session
  values, the profile, the saved values it reads). An existing settings file is updated
  and the rest of it kept; anything else at that path is refused and left alone. Writing
  the file the TUI reads is refused, however the path is spelled and in every mode, unless
  the run was started with `--settings-write`.

So an agent can change what applies to itself (the session), can prepare a profile file
for its project (an explicit path), and cannot change the owner's saved settings unless
the owner's harness configuration allows it.

## Precedence

The most specific wins. There is one chain for every setting, and a setting uses the links
that exist for it:

1. **The call**: an operation's argument; a CLI flag after the command; `--root`; a
   control or key in a TUI view used for one run.
2. **The job**: `mem_guard` stored on a job (the memory policy only).
3. **The session**: the current values of a TUI session (the strip, the menus, "this
   session" in the memory dialog); `settings_set`; `resources_policy {scope: "session"}`;
   a chat session's own configuration.
4. **The process**: `resources_policy {scope: "process"}`; "until exit" in the TUI (the
   memory policy only).
5. **The environment**: the variable in the table, where one exists.
6. **The profile** selected for the run.
7. **The saved settings** (`values`), for a run that reads the file.
8. **The built-in default.**

Saved settings and profiles therefore sit below the environment and above the built-in
default, for every setting, the memory guard included
([resources-policy.md](resources-policy.md#the-override-scopes)). In the Settings tab the
column "comes from" names the link that holds: `built in`, `saved`, `profile <name>`,
`environment`, `command line` or `session`.

| Setting | Call | Session | Environment | Profile and saved settings |
|---|---|---|---|---|
| Temperature, Top-p, Max new tokens, Precision, MoE top-k | the argument (`temperature`, `top_p`, `max_tokens`, `variant`) | the TUI's strip and keys; `settings_set` | none | read by the TUI and by a headless run that was asked to |
| Seed, Random seed every run, Random seed every turn | the argument `seed` | the TUI's strip; `settings_set` | none | the TUI reads both; a headless run reads them from a profile only |
| The Chat group | the `config` of `chat_open` / `chat_script` | the conversation's Session rows in the TUI; `chat_edit` | none | as the first row (System prompt: as the seeds) |
| Memory guard policy | `mem_guard`; `--mem-guard` after the command (a job op: the job) | `resources_policy` session; `--mem-guard` before the command; the dialog's "this session". Process: `resources_policy` process, the dialog's "until exit", `Ctrl-G` | `TACHIBANA_MEM_GUARD` | as the first row |
| Headroom kept free, Safety factor | none | none | `TACHIBANA_MEM_HEADROOM_MB`, `TACHIBANA_MEM_SAFETY` | as the first row |
| Threads for a job that does not say | the tool's own thread count in its `spec` | `settings_set` | none | as the first row |
| Models root | `--root` | none | `LAIN_MODELS_ROOT` | as the first row |
| Ask before loading more than (arena) | none | none | `TACHIBANA_MEM_LIMIT_MB` | the TUI only |
| Reports, flag ledger and browse directories | a path typed in the TUI | none | none | the TUI only. An MCP call never uses them: a path there is always explicit |
| Mouse | none | `F2` | `TACHIBANA_MOUSE=0` | the TUI only |
| Colour depth | none | none | `NO_COLOR` forces none; `COLORTERM` is how auto detects 24-bit | the TUI only |
| Pace, log-prob colours, Arena, Eval, Display, balloons, the profile in use | none | the control or menu entry in the view | none | the TUI only |

## In the TUI

The Settings tab (`6`) lists every setting by group, with its value, who it applies to and
where the value comes from ([tui.md](tui.md#settings)). Two rules are worth knowing before
opening it:

- **A change in the Settings tab is applied at once and saved at once.** There is no Apply
  button. The status line says `saved: <setting> = <value>`. When something outranks the
  saved value (the environment, a flag, the profile in use), the row keeps showing the
  value in force with the saved one after it, and the status line says what stays in
  force.
- **A control in a view changes the session only and saves nothing.** A key such as `t`,
  a control of the strip or an entry of the Sampling menu is a session value; the Settings
  tab then shows that row as coming from `session`. Sampling, "Save these as my defaults"
  writes the session's sampling values to the file; "Back to my defaults" drops them.

A run without a settings file (`--no-settings`, or a file that was refused) saves nothing,
and every place that would save says `not saved: this run has no settings file`.

`TACHIBANA_REQUIRE_ROOT` is deliberately not a setting. It configures the test suite (a
test that would skip for a missing models root fails instead), and a saved setting must
never reach a test. The About rows of the Settings tab show its state.

## Tests and pipelines

- The CLI and MCP tests (`tests/cli.rs`, `tests/mcp.rs`, `tests/helpers.rs`) start the
  binary without a settings flag, so no saved setting and no variable in a developer's
  shell can reach them.
- The TUI's in-process tests build the app on `Settings::builtin()`, which reads nothing
  and has no save target. The file is read only at the binary's TUI entry and handed to
  the app as a value.
- `tests/settings.rs` holds the proof: a run with no file, a run under a hostile file
  (every setting at another value, unreadable values, an unknown key) and a run under a
  file that is not JSON return the same results with no `settings` block, and touch no
  file. The same file loaded on purpose does change the results. It also has one test per
  row of the precedence table.
- A test that wants to see a save passes a temporary path as the save target.

## The table

`tachibana settings_get --json` prints these rows for the run it is given (add
`--settings` or `--profile` to see values and sources under a file). The tables below, the
two short tables above (scopes, fills) and the list of themes in [tui.md](tui.md#themes)
are written from that output by `tools/gen_docs.py` (`make docs`), and
`tools/check_docs.py` (`make check-docs`) fails when they are out of date. "Stored value"
is what the file holds; the Settings tab shows a switch as on / off and a choice by its
label.

<!-- generated:settings-table -->
### Sampling

| Setting | Key | Stored value | Default | Applies to | Also set by | What it is |
|---|---|---|---|---|---|---|
| Temperature | `sampling.temperature` | a number, 0 to 2 | `0.7` | shared |  | Sampling temperature; 0 is greedy. |
| Top-p | `sampling.top_p` | a number, 0.05 to 1 | `0.9` | shared |  | Nucleus mass: sample from the smallest set of tokens whose probability adds up to this. |
| Max new tokens | `sampling.max_tokens` | a whole number, 1 to 4096 | `128` | shared |  | New tokens at most for one generation. |
| Seed | `sampling.seed` | a whole number, 0 to 999999999 | `42` | profile |  | The sampling seed of a run that does not draw one at random. |
| Random seed every run | `sampling.seed_random` | true or false | `false` (off) | profile |  | Draw a new seed for every run. A headless run draws one unless a profile sets this to off. |
| Precision | `sampling.precision` | one of fp32, n64-qat | `"n64-qat"` | shared |  | FP32 runs the float weights; N64-QAT the fake-quantized weights, as the cartridge does. |
| MoE top-k | `sampling.top_k` | native, or one of 2, 4 | `"native"` | shared |  | Experts active per token of a MoE model; native is the model's own. |
| Pace output at N64 speed | `tui.pace` | true or false | `false` (off) | this app |  | Reveal generated tokens at the speed the model runs on the console. |
| Colour tokens by log-prob | `tui.heat` | true or false | `false` (off) | this app |  | Tint each generated token by how likely the model found it. |

### Chat

| Setting | Key | Stored value | Default | Applies to | Also set by | What it is |
|---|---|---|---|---|---|---|
| Context cap | `chat.ctx_cap` | model, or a whole number 64 to 65536 | `"model"` | shared |  | Context cap of a new conversation, in tokens; the model's own is its sequence length. |
| Reply cap | `chat.reply_cap` | a whole number, 1 to 4096 | `128` | shared |  | New tokens at most per reply. |
| KV mode | `chat.kv_mode` | one of reset, prefix, stream | `"stream"` | shared |  | How the KV cache is kept between turns: refilled, reused up to the common prefix, or fed on and folded when full. |
| History | `chat.history` | fit, all, or a whole number 0 to 4096 | `"fit"` | shared |  | Past turns placed in the prompt: as many as fit, all of them, or a number. |
| Stop on | `chat.stop` | one of eos, eos+end, eos+end+roles | `"eos+end"` | shared |  | The tokens that end a reply. |
| Memory card | `chat.card` | one of verbose, compact, off | `"verbose"` | shared |  | The memory card placed in the system turn. |
| Recall episodes | `chat.episodes` | true or false | `true` (on) | shared |  | Include episode recall in the memory card. |
| Learn from what the user says (path A) | `chat.heuristics` | true or false | `true` (on) | shared |  | Extract the user's name, likes and notes from user turns. |
| Run tags the model writes (path B) | `chat.exec_tags` | true or false | `true` (on) | shared |  | Execute and strip the memory, bond, mood and episode tags in replies. |
| Simulate tools | `chat.sim_tools` | true or false | `true` (on) | shared |  | Record tool tags as tool state. |
| Close episodes automatically | `chat.auto_episode` | true or false | `true` (on) | shared |  | Add the extractive episode at the end of a turn that wrote none. |
| Random seed every turn | `chat.seed_random` | true or false | `true` (on) | profile |  | Draw a new seed for every chat turn. Off: a conversation uses the sampling seed for every turn. |
| System prompt | `chat.system` | text | `""` | profile |  | Free text placed before the memory card in the system turn. |

### Arena

| Setting | Key | Stored value | Default | Applies to | Also set by | What it is |
|---|---|---|---|---|---|---|
| Slots when the arena opens | `arena.start_slots` | one of first-two, last-used | `"first-two"` | this app |  | Which models the arena starts with. |
| Token table | `arena.table` | one of auto, pair, all | `"auto"` | this app |  | What the token table compares: a pair for two slots and all slots for more, always a pair, or always all slots. |
| Token table height | `arena.table_rows` | auto, or a whole number 4 to 40 | `"auto"` | this app |  | Rows of the token table; auto is a third of the body. |
| Ask before loading more than | `memory.arena_limit_mb` | off, or a whole number 1 to 1048576 | `"off"` | this app | `TACHIBANA_MEM_LIMIT_MB` | Ask first when an arena run would load more than this many MiB; off leaves it to the memory guard. |

### Eval

| Setting | Key | Stored value | Default | Applies to | Also set by | What it is |
|---|---|---|---|---|---|---|
| Include the built-in prompts | `eval.builtin` | true or false | `true` (on) | this app |  | Score the built-in eval prompts of the models root. |
| Extra eval files | `eval.files` | a list of paths | `[]` (none) | this app |  | Prompt files scored beside the built-in prompts. |
| Sort results by | `eval.sort` | "run", or a column and a direction such as "ce asc" | `"run"` | this app |  | Run order, or a column and a direction. |

### Paths

| Setting | Key | Stored value | Default | Applies to | Also set by | What it is |
|---|---|---|---|---|---|---|
| Models root | `paths.models_root` | a directory, or null for the default place | `null` (found beside the binary (library/)) | shared | `LAIN_MODELS_ROOT`, `--root` | The directory that holds manifest.json, models/ and tokenizers/. |
| Reports directory | `paths.reports` | a directory, or null for the default place | `null` (`<root>/reports`) | this app |  | Where the eval view writes its reports. |
| Flag ledger directory | `paths.flags` | a directory, or null for the default place | `null` (`<root>/flags`) | this app |  | Where flags made in the TUI are appended. |
| Where file browsers open | `paths.browse` | a directory, last, or null for the default place | `null` (the models root) | this app |  | The directory a file browser starts in. |

### Memory guard

| Setting | Key | Stored value | Default | Applies to | Also set by | What it is |
|---|---|---|---|---|---|---|
| Policy | `memory.policy` | one of enforce, warn, off | `"enforce"` | shared | `TACHIBANA_MEM_GUARD`, `--mem-guard` | What happens to a load, session or job that does not fit in free memory: refused, let through with a warning, or not checked. |
| Headroom kept free | `memory.headroom_mb` | auto, or a whole number 0 to 1048576 | `"auto"` | shared | `TACHIBANA_MEM_HEADROOM_MB` | Memory the guard keeps free, in MiB; auto is the larger of 2 GiB and 10 % of RAM. |
| Safety factor | `memory.safety` | a number, 1 to 2 | `1.1` | shared | `TACHIBANA_MEM_SAFETY` | Multiplier on every memory estimate before it is compared with what is free. |

### Threads

| Setting | Key | Stored value | Default | Applies to | Also set by | What it is |
|---|---|---|---|---|---|---|
| Threads for a job that does not say | `threads.default` | auto, all, or a whole number 1 to 1024 | `"auto"` | shared |  | Worker threads of a job that gives no count; auto is the cores divided among the jobs running. |

### Display

| Setting | Key | Stored value | Default | Applies to | Also set by | What it is |
|---|---|---|---|---|---|---|
| Theme | `display.theme` | one of the 18 theme names ([tui.md](tui.md#themes)) | `"tokyo-night"` | this app |  | The colour theme. |
| Colour depth | `display.depth` | one of auto, 24-bit, 256, none | `"auto"` | this app | `NO_COLOR`, `COLORTERM` | How many colours are drawn; auto asks the terminal. |
| Density | `display.density` | one of auto, compact, roomy | `"auto"` | this app |  | How much space rows and panels take; auto follows the terminal's size. |
| Glyphs | `display.glyphs` | one of full, ascii | `"full"` | this app |  | Box-drawing and symbol characters, or plain ASCII for a font without them. |
| Longest output line | `display.measure` | pane, or a whole number 60 to 200 | `100` | this app |  | Columns at which generated text wraps. |
| Open on | `display.start_view` | one of playground, last | `"playground"` | this app |  | The view shown when the app starts. |
| Keys in the status line | `display.hints` | true or false | `true` (on) | this app |  | Show the keys of the focused pane at the right end of the status line. |

### Mouse and keys

| Setting | Key | Stored value | Default | Applies to | Also set by | What it is |
|---|---|---|---|---|---|---|
| Mouse | `mouse.capture` | true or false | `true` (on) | this app | `TACHIBANA_MOUSE` | Capture the mouse; off leaves the terminal's own text selection working. |
| Balloon help | `mouse.balloons` | one of hover, key, off | `"hover"` | this app |  | When balloon help is shown. |
| Balloon delay | `mouse.dwell_ms` | a whole number, 150 to 2000 | `400` | this app |  | Milliseconds the pointer rests before a balloon opens. |
| Double-click time | `mouse.double_ms` | a whole number, 200 to 800 | `400` | this app |  | Milliseconds within which two clicks are a double click. |

### MCP and profiles

| Setting | Key | Stored value | Default | Applies to | Also set by | What it is |
|---|---|---|---|---|---|---|
| Profile this app uses | `tui.profile` | null, or the name of a profile | `null` (none) | this app | `--profile` | A named set of overrides laid over the saved settings; none uses the saved settings as they are. |

49 settings in 10 groups (Sampling 9, Chat 13, Arena 4, Eval 3, Paths 4, Memory guard 3, Threads 1, Display 7, Mouse and keys 4, MCP and profiles 1).
<!-- /generated:settings-table -->

With the profiles themselves that is everything the Settings tab holds. Its About rows are
read only: the version, the models root in force and where it comes from, the settings
file, the profile, and the number of operations and models.
