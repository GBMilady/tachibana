# Lab Workflows, TachibanaScript Notebooks & Scheduler

Tachibana's Lab (`5 Lab`) is a four-mode research studio:
1. **Form** — generated schema form for all 141 operations.
2. **Compositor (DAG)** — visual node-graph canvas where users and agents assemble, wire, auto-layout, execute, save, and export directed acyclic graphs (`WorkflowGraph`).
3. **Notebook (Script)** — Jupyter-style multi-cell IDE running **TachibanaScript** with CodeMirror 6 editing, persistent kernel variables, and bidirectional DAG compilation.
4. **Schedules & Timers** — cron, interval, and one-shot timer scheduler for workflows, scripts/notebooks, harness playbooks, and single operations.

See [technical-reference.md](technical-reference.md#8-workflow-dag-execution-model) for schema constants and runtime limits.

## Visual DAG Workflow Compositor (`src/workflow.rs`)

A `WorkflowGraph` (`schema: "tachibana/workflow/v1"`) consists of typed `nodes` and data-shuttling `edges`.

### All Seven Node Kinds

| Kind | Role & Configuration |
|---|---|
| `input` | Typed parameter and literal source; runtime values override via `workflow_run {inputs}` (matched by node ID or top-level key). |
| `op` | Invokes any of the 141 registered Tachibana operations locally or on a cluster peer (`node: "local" \| "auto" \| "<peer>"`); finished job ops auto-unwrap their `result`. |
| `transform` | Pure JSON dataflow node (`extract`, `merge`, `template`, `math`, `filter`, `sort_top`, `diff_json`, `switch`). |
| `fanout` | Parallel map of an operation over an input array (`items`, `item_arg`, `base_arguments`, optional `node` target; capped at 512 items and 16 concurrent workers). |
| `script` | Evaluates inline TachibanaScript with incoming wired edges bound directly as scope variables (`vars`). |
| `branch` | Conditional gate and router comparing `value` against `compare_to` (`truthy`, `eq`, `ne`, `gt`, `gte`, `lt`, `lte`, `contains`) and routing outputs to `true_out` / `false_out`. |
| `output` | Named output sink that collects its wired payload and automatically registers a `tachibana://artifact/<id>` record. |

### Typed Port Catalog (`op_output_ports`), Wire Shuttling & Dagre Auto-Layout

- **Typed Port Catalog (`node_catalog` & `op_output_ports`)**: Every flow-control node and registered operation publishes typed input `PortDescriptor`s (derived automatically from live JSON Schema) and typed output `PortDescriptor`s (mapped in `op_output_ports`) across socket types `model`, `string`, `number`, `boolean`, `array`, `object`, `json`, and `any`. The Web Compositor validates wire compatibility against these descriptors.
- **JSON-Pointer Wire Shuttling (`edges`)**:
  - Click and drag from an upstream node's **right output socket** to a downstream node's **left input socket**.
  - Click any wire to edit `from_path` (RFC-6901 JSON Pointer like `/report/summary/ce`, dot-path like `report.summary.ce`, or empty / `/` for the whole upstream result) and `to_arg` (downstream dot-path argument like `prompt`, `spec.prompt`, or `values.a`; empty merges an object into root arguments or writes under `value`).
- **Dagre Auto-Layout (`LR` / `TB`)**: The Web Compositor integrates `@dagrejs/dagre` hierarchical auto-layout in both left-to-right (`LR`) and top-to-bottom (`TB`) orientations (`web/src/lab/dagLayout.ts`). Node bounding boxes are estimated from visible port counts so multi-wave graphs arrange cleanly with zero overlap while preserving all node IDs, edges, and arguments.

### Validation, Parallel Wave Execution & DAG Persistence

- **Validation (`workflow_validate`)**: Verifies unique node IDs, valid op names, edge endpoints, absence of self-loops and cycles, and computes Kahn topological execution waves. Nested workflow invocations are capped at depth 4.
- **Execution (`workflow_run`, `workflow_status`, `workflow_cancel`)**: Runs topological waves in order, spawning every node inside a wave concurrently on its own thread and streaming live progress on `workflow:<run_id>`. A node failure aborts downstream waves unless `continue_on_error: true` is set on the node.
- **Persistence & Starter Templates**: Ships with built-in starter graphs (`tpl-circuit-observatory`, `tpl-ab-prompt-compare`, `tpl-cluster-fanout`), persists custom graphs to `workflows/*.json` via `workflow_save` / `workflow_load` / `workflow_list` / `workflow_delete`, and imports/exports portable `tachibana/workflow/v1` JSON bundles.

## Standalone Dataflow Operations

- `data_transform` — pure JSON shaping (`extract`, `merge`, `template`, `math`, `filter`, `sort_top`, `diff_json`, `switch`).
- `prompt_template` — `{{key}}` rendering with optional `sweep_key` x `sweep_values` batch expansion.
- `batch_fanout` — parallel map of any operation across an array of prompts, models, seeds, or layers (locally or on a cluster peer).

## TachibanaScript, Notebooks & CodeMirror 6 IDE (`src/script.rs`)

TachibanaScript is a concise, sandboxed DSL tailored for interpretability experiments (execution capped at 20,000 steps per invocation):

```text
let model = "tiny-dense"
let prompts = [
    "Explain how residual streams propagate features across layers.",
    "Summarize rotary positional embeddings in one paragraph."
]
let rows = []
for p in prompts {
    let tok = @tokenize(text: p, bos: true)
    let gen = @generate@auto(model: model, prompt: p, max_new: 16, seed: 42)
    rows = push(rows, {prompt: p, tokens: len(tok.ids), text: gen.text})
}
emit("Ran ${len(rows)} prompts")
artifact("sweep_results", rows)
```

- **Language features**: `let` bindings, reassignment, `if / else`, `for x in arr`, arithmetic & boolean operators, `${expr}` string interpolation, pipeline `|>`, `@op(key: val)`, inline cluster routing `@op@peer(...)` / `@op@auto(...)`, and built-ins (`len`, `keys`, `values`, `str`, `num`, `json`, `range`, `push`, `min`, `max`, `abs`, `round`, `join`, `split`, `get`, `merge`, `contains`, `lower`, `upper`, `slice`, `sum`, `emit`, `print`, `artifact`).
- **Stateful Jupyter Kernels**: Pass `kernel_id` to `script_run` to keep variables alive across notebook cells (`reset: true` clears scope; up to 64 kernels retained per daemon, oldest evicted). Save and load multi-cell `.tnb.json` notebooks via `notebook_save` / `notebook_load` / `notebook_list`.
- **Bidirectional Graph Compilation (`script_compile`)**:
  - **Script -> DAG**: Pass `source` (or click **-> Visual Graph** in Notebook mode) to compile TachibanaScript into a wired `WorkflowGraph` DAG.
  - **DAG -> Script**: Pass `graph` (or click **-> Script** in Compositor mode) to decompile any visual DAG into clean TachibanaScript cells.
- **CodeMirror 6 Editor Features (Web Lab)**: Lazy-loaded CodeMirror 6 editor (`web/src/components/ui/CodeMirrorEditor.tsx`) supporting TachibanaScript, JSON, and GitHub-Flavored Markdown cells with:
  - Per-request CSP style nonce (`EditorView.cspNonce`) and full 18-theme CSS-variable styling.
  - Custom TachibanaScript `StreamLanguage` syntax highlighting (`@op`, keywords, built-ins, comments, strings, numbers).
  - Live `@op` autocomplete backed directly by the typed operation registry.
  - Real-time `@codemirror/lint` diagnostics (`linter` + `lintGutter`) for TachibanaScript and JSON.
  - Bracket matching, auto-closing brackets, code folding, `Tab` indentation, `Mod+F` search, and `Shift+Enter` / `Cmd+Enter` cell execution.

## Cron, Interval & One-Shot Scheduler (`src/scheduler.rs`)

Any visual workflow, TachibanaScript or notebook, autonomous harness playbook, or single operation can be scheduled via `schedule_create`, listed via `schedule_list`, and controlled (`enable`, `disable`, `run_now`, `delete`) via `schedule_control`:

- **Recurring interval**: `every_s` (minimum 5 seconds).
- **One-shot timer**: `delay_s` (seconds from now) or `trigger: {type: "once", run_at_utc: "..."}`.
- **5-field UTC cron**: `cron: "*/15 * * * *"` (`min hour dom month dow`).
- **Optional bounds**: `enabled` (start paused when `false`) and `max_runs` (automatically disables after N runs).
- Scheduled runs execute under the creator's RBAC `Principal`, index their outputs as `tachibana://artifact/<id>`, publish `scheduler` bus events, and persist to `schedules.json`.
