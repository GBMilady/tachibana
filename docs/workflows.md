# Lab Workflows, TachibanaScript Notebooks & Scheduler

Tachibana's Lab (`5 Lab`) is a 4-mode research studio:
1. **Form** — generated schema form for all 128 operations.
2. **Compositor (DAG)** — visual node-graph canvas where users and agents assemble, wire, execute, save, and export directed acyclic graphs (`WorkflowGraph`).
3. **Notebook (Script)** — Jupyter-style multi-cell IDE running **TachibanaScript** with persistent kernel variables and bi-directional DAG compilation.
4. **Schedules & Timers** — cron, interval, and one-shot timer scheduler for both workflows and scripts.

## Visual DAG Workflow Compositor (`src/workflow.rs`)

A `WorkflowGraph` (`schema: "tachibana/workflow/v1"`) consists of typed `nodes` and data-shuttling `edges`:

- **Node Kinds**:
  - `input` — parameter and literal source (overrideable at run time via `workflow_run {inputs}`).
  - `op` — invokes any of the 128 registered Tachibana operations locally or on a cluster peer (`node: "local" | "auto" | "<peer>"`).
  - `transform` — pure JSON dataflow node (`extract`, `merge`, `template`, `math`, `filter`, `sort_top`, `diff_json`, `switch`).
  - `fanout` — parallel map of an op over an input array (`items`, `item_arg`, `base_arguments`).
  - `output` — named output sink that automatically registers a `tachibana://artifact/<id>` record.
- **Wired Data Shuttling (`edges`)**:
  - In the Web Compositor, click and drag from a node's **right output socket** to any downstream node's **left input socket**.
  - Click any wire to configure `from_path` (JSON Pointer or dot-path, e.g. `text`, `ids`, `report.summary`, or empty for the whole result) and `to_arg` (downstream dot-path argument, e.g. `prompt`, `spec.prompt`, `model`).
- **Execution Engine**: Kahn topological validation (`workflow_validate`) rejects cycles and groups independent nodes into parallel execution waves (`workflow_run`), emitting live `workflow:<run_id>` bus events.
- **Starter Templates & Portability**: Ships with built-in templates (`tpl-circuit-observatory`, `tpl-ab-prompt-compare`, `tpl-cluster-fanout`), persists custom graphs via `workflow_save` / `workflow_load`, and exports/imports portable JSON bundles.

## Standalone Dataflow Operations

- `data_transform` — pure JSON shaping (`extract`, `merge`, `template`, `math`, `filter`, `sort_top`, `diff_json`, `switch`).
- `prompt_template` — `{{key}}` rendering with optional `sweep_key` × `sweep_values` batch expansion.
- `batch_fanout` — parallel map of any op across an array of prompts, models, seeds, or layers (locally or on a cluster peer).

## TachibanaScript & Jupyter-Style Notebooks (`src/script.rs`)

TachibanaScript is a concise, sandboxed DSL tailored for interpretability experiments:

```text
let model = "tiny-dense"
let prompts = ["Present day, present time.", "The Wired is everywhere."]
let rows = []
for p in prompts {
    let tok = @tokenize(text: p, bos: true)
    let gen = @generate@auto(model: model, prompt: p, max_new: 16, seed: 42)
    rows = push(rows, {prompt: p, tokens: len(tok.ids), text: gen.text})
}
emit("Ran ${len(rows)} prompts")
artifact("sweep_results", rows)
```

- **Language features**: `let` bindings, reassignment, `if / else`, `for x in arr`, arithmetic & boolean operators, `${expr}` string interpolation, pipeline `|>`, `@op(key: val)`, inline cluster routing `@op@peer(...)`, and built-ins (`len`, `keys`, `values`, `str`, `num`, `json`, `range`, `push`, `min`, `max`, `abs`, `round`, `join`, `split`, `emit`, `print`, `artifact`).
- **Stateful Jupyter Kernels**: Pass `kernel_id` to `script_run` to keep variables alive across notebook cells (`reset: true` clears scope). Save/load multi-cell notebooks via `notebook_save` / `notebook_load` / `notebook_list`.
- **Bi-directional Graph Compilation (`script_compile`)**:
  - Click **→ Visual Graph** in Notebook mode to compile `TachibanaScript` into a wired `WorkflowGraph` DAG.
  - Click **→ Script** in Compositor mode to decompile any visual DAG into clean `TachibanaScript` cells.

## Cron, Interval & One-Shot Scheduler (`src/scheduler.rs`)

Any visual workflow, TachibanaScript/notebook, autonomous harness playbook, or single op can be scheduled via `schedule_create`, listed via `schedule_list`, and controlled (`enable`, `disable`, `run_now`, `delete`) via `schedule_control`:

- **Recurring interval**: `every_s` (minimum 5 seconds).
- **One-shot timer**: `delay_s` (seconds from now) or `trigger: {type: "once", run_at_utc: "..."}`.
- **5-field UTC cron**: `cron: "*/15 * * * *"` (`min hour dom month dow`).
- Scheduled runs execute under the creator's RBAC `Principal`, index their outputs as `tachibana://artifact/<id>`, publish `scheduler` bus events, and persist to `schedules.json`.
