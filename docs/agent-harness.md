# Autonomous Agent Harness & MCP Integration

Tachibana is designed to be operated end-to-end by external AI coding/research agents as well as its own built-in declarative playbook runner.

## Dual MCP Transports

1. **Streamable HTTP MCP (`POST /mcp`, `GET /mcp`)** on `tachibana serve`:
   - Authenticated with `Authorization: Bearer tch_<token>`.
   - Supports dual-era MCP (`2026-07-28` and legacy `2025-11-25` handshake).
   - `GET /mcp` opens an authenticated SSE stream for live bus notifications (`job:*`, `run:*`, `harness:*`, `workflow:*`, `scheduler`).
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

## Tool Safety Annotations & Artifact Resources

- Every tool in `tools/list` includes MCP `annotations` (`readOnlyHint`, `destructiveHint`, `idempotentHint`, `openWorldHint`) derived directly from `src/auth.rs`.
- Completed harness steps, workflow outputs, script `artifact(...)` calls, and scheduled runs are indexed under stable URIs (`tachibana://artifact/<id>`) and exposed over both:
  - Ops: `artifacts_list`, `artifact_read`
  - MCP Resources: `resources/list`, `resources/read`

## Autonomous Playbook Engine (`src/harness.rs`)

Use `harness_run` to launch multi-step autonomous research loops with guardrails:

- **Built-in Recipes (`template`)**:
  - `circuit_discovery` — `probe_sites` → `trace_lens` → `trace_dla` → `trace_flow` (3D capture) → summary artifact.
  - `steering_calibration` — `probe_sites` → positive/negative `score` → `trace_flow` → summary artifact.
  - `cluster_eval_matrix` — `cluster_nodes` → `cluster_broadcast` across online cluster peers → comparison artifact.
- **Custom Step DAGs (`steps`)**:
  - Reference earlier step results with `$steps.<step_id>.<json_pointer>`.
  - Conditional execution via `when: {step, pointer, op, value}` (`exists`, `eq`, `ne`, `gt`, `gte`, `lt`, `lte`).
  - Route individual steps to any cluster peer (`node: "auto" | "<peer>"`).
- **Budgets & Human-in-the-Loop Approval Gates**:
  - `budget: {max_calls, max_wall_s}` caps autonomous spend.
  - `approval_policy`: `"auto"` | `"gate_destructive"` (pauses whenever a step calls an op marked `destructiveHint: true`) | `"gate_each"`.
  - When paused in `waiting_approval`, an `operator` or `admin` reviews the step payload in the Web **`9 Harness`** console (or via CLI/MCP) and calls `harness_control {run_id, action: "approve" | "reject"}` (also supports `pause`, `resume`, `cancel`).
