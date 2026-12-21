# Autonomous Agent Harness & MCP Integration

Tachibana is designed to be operated end-to-end by external AI coding and research agents over MCP as well as by its own built-in declarative playbook runner (`src/harness.rs`).

## Dual MCP Transports & Protocol Versions

Tachibana implements dual-era MCP (`src/mcp/mod.rs`; full wire details in [mcp.md](mcp.md)):
- **Modern stateless (`2026-07-28`)**: `server/discover` plus per-request `params._meta` (`io.modelcontextprotocol/protocolVersion` and `clientCapabilities`).
- **Legacy handshake-based (`2025-11-25`, `2025-06-18`, `2025-03-26`, `2024-11-05`)**: negotiated via `initialize`, after which requests without per-request metadata are served for the session.

Two transports expose the exact same operation registry and bus:

1. **Streamable HTTP MCP (`POST /mcp`, `GET /mcp`)** on `tachibana serve`:
   - Authenticated with `Authorization: Bearer tch_<token>`.
   - `GET /mcp` opens a tenant-filtered SSE stream for live bus notifications (`job:*`, `run:*`, `harness:*`, `workflow:*`, `scheduler`).
2. **Stdio MCP (`tachibana mcp`)**:
   - Local direct mode (`tachibana mcp --root DIR`) or transparent remote bridge (`tachibana mcp --connect https://host:7164 --token tch_...`).

Example agent client configuration (`.mcp.json`):

```json
{
  "mcpServers": {
    "tachibana": {
      "type": "http",
      "url": "https://tachibana.lab.internal/mcp",
      "headers": {
        "Authorization": "Bearer tch_YOUR_SCOPED_API_KEY"
      }
    }
  }
}
```

## Tool Safety Annotations & MCP Artifact Resources

- **Principal-Filtered Tools & Annotations**: `tools/list` returns only operations the authenticated principal is allowed to invoke, attaching MCP `annotations` (`readOnlyHint`, `destructiveHint`, `idempotentHint`, `openWorldHint`) derived directly from `src/auth.rs`.
- **Artifact Indexing (`tachibana://artifact/<id>`)**: Completed harness steps, workflow `output` sinks, TachibanaScript `artifact(...)` calls, and scheduled runs are indexed in the Artifact Registry (up to 512 artifacts retained in memory; `resources/list` returns the newest 200) and exposed over both:
  - Operations: `artifacts_list`, `artifact_read`
  - MCP Resources: `resources/list`, `resources/read` (`mimeType: "application/json"`)
- **Resource Authorization**: Every `resources/list` call enforces `artifacts_list` RBAC and returns only artifacts owned by the calling principal (plus unowned artifacts). Every `resources/read` call enforces `artifact_read` RBAC and verifies `owner_id`, denying cross-principal reads with JSON-RPC `-32003` (`forbidden`). `admin` principals may list and read artifacts across all principals. Every resource call is wall-time metered and recorded in `audit.jsonl`.

## Autonomous Playbook Engine (`src/harness.rs`)

Use `harness_run` to execute multi-step autonomous research loops with templating, conditional branching, budgets, and human-in-the-loop approval gates.

### Built-in Recipes, Workflows & Notebooks

- **Built-in Recipes (`template`)**:
  - `circuit_discovery` — `probe_sites` -> `trace_lens` -> `trace_dla` -> `trace_flow` (3D capture) -> summary artifact.
  - `steering_calibration` — `probe_sites` -> positive/negative `score` -> `trace_flow` -> summary artifact.
  - `cluster_eval_matrix` — `cluster_nodes` -> `cluster_broadcast` across online cluster peers -> comparison artifact.
- **DAG Workflows (`workflow_id`)**: Materializes any saved or built-in Lab DAG workflow into gated playbook steps (DAGs containing `fanout` or `branch` control-flow nodes execute as a gated `workflow_run` step).
- **Notebooks (`notebook_id`)**: Executes any saved or built-in TachibanaScript notebook cell-by-cell inside a dedicated stateful kernel (`hrn-nb-<run_id>`) under harness gates.

### `$steps` Templating & Conditional Branching

Custom playbooks (`steps`) pass results downstream using `$steps.<step_id>.<pointer>` references:

- **Typed exact substitution**: When an entire argument string is `"$steps.<step_id>.<path>"` (dot-path like `report.summary.ce` or RFC-6901 JSON Pointer like `/report/summary/ce`), the resolved JSON value preserves its original type (number, array, object, boolean, or string). `"$steps.<step_id>"` or `"$steps.<step_id>.result"` substitutes the entire upstream step output.
- **Inline string interpolation**: When `$steps.<step_id>.<path>` appears inside a larger string (e.g. `"Baseline CE was $steps.eval_base.ce"`), it is formatted inline into the string.
- **Conditional execution (`when`)**: Attach `when: {step, pointer, op, value}` to skip a step unless the condition holds. Supported comparators: `exists`, `eq`, `ne`, `gt`, `gte`, `lt`, `lte`.
- **Per-step routing & fault tolerance**: Set `node: "local" | "auto" | "<peer>"` to dispatch individual steps across cluster peers, and `continue_on_error: true` to record a step failure without aborting downstream steps.

### Execution Budgets

Specify `budget: {max_calls, max_wall_s}` on `harness_run` to bound autonomous spend independently of (and strictly inside) the caller's API-key `max_calls` / `max_wall_ms` limits:
- Before each step runs, the harness checks `calls_used < max_calls` and `elapsed_s <= max_wall_s`.
- Exceeding either ceiling transitions the run to `failed` immediately and emits a final event on `harness:<run_id>`.

### Approval-Gate State Machine

Three `approval_policy` modes govern when a playbook pauses for human review:
- `"auto"` — runs unattended, pausing only on steps that explicitly set `approval_required: true`.
- `"gate_destructive"` (default) — pauses before any step whose op carries `destructiveHint: true` (or explicit `approval_required: true`).
- `"gate_each"` — pauses before every step.

Run states move cleanly through the following state machine:

```text
  running ──(gate hit)──> waiting_approval ──(approve: operator+)──> running
     │                           │
     │                     (reject: operator+)
     │                           ▼
     ├──(pause: owner/admin)──> paused ──(resume: owner/admin)──> running
     │                           │
     ├──(cancel: owner/admin)────┴──────────────────────────────> cancelled
     ├──(step/budget error)─────────────────────────────────────> failed
     └──(all steps complete)────────────────────────────────────> done
```

| Action (`harness_control`) | Required Permission | Valid From | Resulting State |
|---|---|---|---|
| `approve` | `operator` or `admin` | `waiting_approval` | `running` (clears `pending_approval` and executes step) |
| `reject` | `operator` or `admin` | `waiting_approval` | `cancelled` (sets error `"step rejected by operator"`) |
| `pause` | Run owner or `admin` | `running` | `paused` (holds before next step) |
| `resume` | Run owner or `admin` | `paused` | `running` |
| `cancel` | Run owner or `admin` | `running`, `waiting_approval`, `paused` | `cancelled` |

Inspect active runs via `harness_status` / `harness_list` or in the Web **`9 Harness`** console, where pending step payloads can be reviewed before approving or rejecting.

## Integrating `steer_guard` & `interocept` into Autonomous Research Loops

Autonomous agents that run activation edits or live steering sweeps should pair the harness approval gate with `steer_guard` and `interocept` (see [mechinterp.md](mechinterp.md) and [security.md](security.md#steering-guard-consent-leases-and-emergency-kill-switch)):

1. **Pre-flight status check**: Call `steer_guard {action: "status"}` to verify `steering_mutation_enabled: true`, `session_latched_tier4: false`, and capture the current `steering_epoch` (and check `gpu_guard_status` when coordinating with local GPU providers).
2. **Gated lease engagement**: Place `steer_guard {action: "engage", ...}` behind `approval_policy: "gate_destructive"` or `approval_required: true`, passing `offline_eval: true` (or `consent_opt_in: true`), bounded `ttl_secs`, `single_turn: true`, safe `rel_norm` (within `[0.01, 0.15]`), and `expected_epoch: "$steps.preflight.status.steering_epoch"` for CAS safety.
3. **Guarded intervention & telemetry loop**: Execute `steer_apply`, `steer_sweep`, `trace_patch`, `trace_flow`, `neuron_edit`, or `prefix_splice_eval` (all six edit/patch operations enforce `steer_guard` fail-closed). Feed per-token metrics via `steer_guard {action: "observe_token"}` and read outlier-resistant, dual-labeled summaries (`measurement_label` vs. `interpretation_label`) via `interocept`.
4. **Deterministic teardown & latch handling**: Close the loop with `steer_guard {action: "end_turn"}` or `disarm`. If the 4-tier relief valve escalates to Tier 4 (`SessionLatch`), all subsequent edit/patch steps fail closed immediately; the agent stops safely and alerts an `admin` to review the hash-chained audit log (`steer_guard {action: "verify_audit"}`) before calling `steer_guard {action: "admin_reset_tier4"}`.
