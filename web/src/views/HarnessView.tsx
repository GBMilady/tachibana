// 9 Harness: Autonomous Agent Research Playbooks, Human-in-the-Loop Approval Gates,
// Structured Artifact Registry (`tachibana://artifact/<id>`), and Remote MCP Config Snippets.

import { useEffect, useState } from "react";
import { call } from "../bus/client";
import { errorText } from "../bus/errors";
import { OP } from "../gen/ids";
import { models } from "../store/models";
import { status, useStore } from "../store/store";

interface PendingApproval {
  step_id: string;
  op: string;
  node: string;
  reason: string;
  arguments: unknown;
}

interface HarnessRun {
  run_id: string;
  name: string;
  goal: string;
  state: string;
  owner: string;
  steps_done: number;
  steps_total: number;
  calls_used: number;
  elapsed_ms: number;
  pending_approval?: PendingApproval | null;
  artifacts: string[];
  error?: string | null;
}

interface ArtifactMeta {
  id: string;
  uri: string;
  kind: string;
  title: string;
  op: string;
  created_utc: string;
  summary?: string | null;
}

export function HarnessView() {
  const modelList = useStore(models, (m) => m.list);
  const [runs, setRuns] = useState<HarnessRun[]>([]);
  const [artifacts, setArtifacts] = useState<ArtifactMeta[]>([]);
  const [selectedArt, setSelectedArt] = useState<unknown>(null);

  // Launch form
  const [template, setTemplate] = useState<"circuit_discovery" | "steering_calibration" | "cluster_eval_matrix">("circuit_discovery");
  const [model, setModel] = useState(modelList[0]?.id ?? "tiny-dense");
  const [prompt, setPrompt] = useState("Present day, present time. Who is Lain?");
  const [policy, setPolicy] = useState<"auto" | "gate_destructive" | "gate_each">("gate_destructive");
  const [maxCalls, setMaxCalls] = useState("20");
  const [launching, setLaunching] = useState(false);

  useEffect(() => {
    void refresh();
  }, []);

  async function refresh(): Promise<void> {
    try {
      const [hr, ar] = await Promise.all([
        call(OP.harness_list, {}) as Promise<{ runs?: HarnessRun[] }>,
        call(OP.artifacts_list, { limit: 40 }) as Promise<{ artifacts?: ArtifactMeta[] }>,
      ]);
      setRuns(hr.runs ?? []);
      setArtifacts(ar.artifacts ?? []);
    } catch (e) {
      status(`Harness load failed: ${errorText(e)}`, "error");
    }
  }

  async function launch(): Promise<void> {
    setLaunching(true);
    try {
      await call(OP.harness_run, {
        template,
        model: model || undefined,
        prompt,
        approval_policy: policy,
        budget: { max_calls: Math.max(1, Number(maxCalls) || 20) },
        wait_ms: 1500,
      });
      await refresh();
      status(`Launched autonomous playbook: ${template}`);
    } catch (e) {
      status(`Launch failed: ${errorText(e)}`, "error");
    } finally {
      setLaunching(false);
    }
  }

  async function control(runId: string, action: "approve" | "reject" | "pause" | "resume" | "cancel"): Promise<void> {
    try {
      await call(OP.harness_control, { run_id: runId, action });
      await refresh();
      status(`Harness ${runId}: ${action}`);
    } catch (e) {
      status(`Control failed: ${errorText(e)}`, "error");
    }
  }

  async function inspectArtifact(uri: string): Promise<void> {
    try {
      const res = (await call(OP.artifact_read, { id: uri })) as unknown as { artifact: unknown };
      setSelectedArt(res.artifact);
    } catch (e) {
      status(`Artifact read failed: ${errorText(e)}`, "error");
    }
  }

  const origin = typeof location !== "undefined" ? location.origin : "https://your-tachibana-host:7164";
  const mcpHttpSnippet = JSON.stringify(
    {
      mcpServers: {
        tachibana: {
          type: "http",
          url: `${origin}/mcp`,
          headers: { Authorization: "Bearer tch_YOUR_SCOPED_API_KEY" },
        },
      },
    },
    null,
    2,
  );
  const mcpStdioSnippet = JSON.stringify(
    {
      mcpServers: {
        tachibana: {
          command: "tachibana",
          args: ["mcp", "--connect", origin, "--token", "tch_YOUR_SCOPED_API_KEY"],
        },
      },
    },
    null,
    2,
  );

  return (
    <div className="plat-view">
      <div className="plat-head">
        <div>
          <div className="plat-title">Autonomous Agent Harness &amp; MCP Control Plane</div>
          <div className="plat-sub">
            Launch self-driving research playbooks with budgets &amp; approval gates, inspect `tachibana://artifact/*` outputs, and connect external AI agents via Streamable HTTP `/mcp`.
          </div>
        </div>
        <button type="button" className="plat-btn" onClick={() => void refresh()}>Refresh</button>
      </div>

      <div className="plat-card">
        <div className="plat-title">Launch Autonomous Research Playbook</div>
        <div className="plat-form-row">
          <label className="login-field">
            <span>Recipe Template</span>
            <select className="plat-select" value={template} onChange={(e) => setTemplate(e.target.value as typeof template)}>
              <option value="circuit_discovery">Circuit Discovery + 3D Flow</option>
              <option value="steering_calibration">Steering Calibration + 3D Flow</option>
              <option value="cluster_eval_matrix">Cluster-Wide Eval Matrix</option>
            </select>
          </label>
          <label className="login-field">
            <span>Model</span>
            <input className="plat-input" value={model} onChange={(e) => setModel(e.target.value)} />
          </label>
          <label className="login-field">
            <span>Approval Policy</span>
            <select className="plat-select" value={policy} onChange={(e) => setPolicy(e.target.value as typeof policy)}>
              <option value="gate_destructive">Gate Destructive Ops</option>
              <option value="gate_each">Gate Every Step</option>
              <option value="auto">Fully Autonomous</option>
            </select>
          </label>
          <label className="login-field">
            <span>Call Budget</span>
            <input className="plat-input" type="number" min={1} value={maxCalls} onChange={(e) => setMaxCalls(e.target.value)} />
          </label>
          <button type="button" className="plat-btn primary" disabled={launching} onClick={() => void launch()}>
            {launching ? "Starting…" : "▶ Launch Playbook"}
          </button>
        </div>
        <label className="login-field">
          <span>Research Prompt</span>
          <input className="plat-input" value={prompt} onChange={(e) => setPrompt(e.target.value)} />
        </label>
      </div>

      <div className="plat-two">
        <div className="plat-card">
          <div className="plat-title">Playbook Runs ({runs.length})</div>
          {runs.length === 0 ? (
            <div className="plat-sub">No autonomous runs yet. Launch a recipe above or via MCP `harness_run`.</div>
          ) : (
            runs.map((r) => (
              <div key={r.run_id} className="plat-card">
                <div className="plat-card-head">
                  <strong>{r.name} ({r.run_id})</strong>
                  <span className={`plat-badge ${r.state}`}>{r.state}</span>
                </div>
                <div className="plat-sub">
                  {r.steps_done}/{r.steps_total} steps · {r.calls_used} calls · {r.elapsed_ms} ms · owner: {r.owner}
                </div>
                {r.pending_approval && (
                  <div className="plat-gate-banner">
                    <div>
                      <strong>Approval Gate:</strong> step <code>{r.pending_approval.step_id}</code> (<code>{r.pending_approval.op}</code> on {r.pending_approval.node}) — {r.pending_approval.reason}
                    </div>
                    <div className="plat-actions">
                      <button type="button" className="plat-btn good" onClick={() => void control(r.run_id, "approve")}>Approve Step</button>
                      <button type="button" className="plat-btn danger" onClick={() => void control(r.run_id, "reject")}>Reject &amp; Stop</button>
                    </div>
                  </div>
                )}
                {r.error && <div className="login-error">{r.error}</div>}
                <div className="plat-actions">
                  {r.state === "running" && <button type="button" className="plat-btn" onClick={() => void control(r.run_id, "pause")}>Pause</button>}
                  {r.state === "paused" && <button type="button" className="plat-btn" onClick={() => void control(r.run_id, "resume")}>Resume</button>}
                  {(r.state === "running" || r.state === "paused" || r.state === "waiting_approval") && (
                    <button type="button" className="plat-btn danger" onClick={() => void control(r.run_id, "cancel")}>Cancel</button>
                  )}
                </div>
              </div>
            ))
          )}
        </div>

        <div className="plat-card">
          <div className="plat-title">Structured Artifacts ({artifacts.length})</div>
          <table className="plat-table">
            <thead>
              <tr>
                <th>URI</th>
                <th>Op</th>
                <th>Action</th>
              </tr>
            </thead>
            <tbody>
              {artifacts.map((a) => (
                <tr key={a.id}>
                  <td>{a.uri}</td>
                  <td>{a.op}</td>
                  <td>
                    <button type="button" className="plat-btn" onClick={() => void inspectArtifact(a.uri)}>Inspect</button>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
          {selectedArt !== null && <pre className="plat-pre">{JSON.stringify(selectedArt, null, 2)}</pre>}
        </div>
      </div>

      <div className="plat-two">
        <div className="plat-card">
          <div className="plat-title">Streamable HTTP MCP Config (Remote Agents)</div>
          <pre className="plat-pre">{mcpHttpSnippet}</pre>
        </div>
        <div className="plat-card">
          <div className="plat-title">Stdio-to-Remote MCP Bridge Config</div>
          <pre className="plat-pre">{mcpStdioSnippet}</pre>
        </div>
      </div>
    </div>
  );
}
